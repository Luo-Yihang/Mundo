"""Proxy-conditioned video rendering of one camera trajectory through a scene.

  prepare   per chunk: context views, proxy video, prompt and model conditions       1 GPU
  sample    conditions -> video (sampler.py, tensor parallel)                         the GPUs the weights are sliced for

`render` writes proxy.mp4 and video.mp4 to the output folder, and contexts.json when it selected the context views.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .. import CHUNK, CONTEXTS, H, STEP, W, config, workspace
from ..proxy.video import encode_lossless, encode_preview, open_sky, render_frames
from .caption import camera_beats
from .contexts import Selector, given, sharpness
from .prompt import chunk_prompt, path_summary, system_prompt

REPO = Path(__file__).resolve().parents[2]


def reference_image(path):
    """A reference image at the renderer's frame size: the whole picture, scaled to fit and centred on white."""
    im = Image.open(path).convert("RGB")
    scale = min(W / im.width, H / im.height)
    size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(im.resize(size, Image.LANCZOS), ((W - size[0]) // 2, (H - size[1]) // 2))
    return canvas


def write_chunks(scene, selections, prompts, frames, out, references=()):
    """Write the chunk folders of a request; `frames` are the proxy frames of the whole trajectory."""
    prompts = list(prompts)
    if len(prompts) != len(selections):
        raise ValueError(f"expected {len(selections)} chunk prompts, got {len(prompts)}")
    (out / "contexts").mkdir(parents=True, exist_ok=True)
    pictures = []
    for k, source in enumerate(references):
        (out / "references").mkdir(exist_ok=True)
        pictures.append(f"references/{k:02d}.png")
        reference_image(source).save(out / pictures[-1])
    for i in sorted({i for s in selections for i in s["context_index"]}):
        scene.context_image(i).save(out / "contexts" / f"{i:04d}.png")
    folders = []
    for k, (selection, prompt) in enumerate(zip(selections, prompts)):
        if not selection["context_index"]:
            raise ValueError(f"chunk {k} has no context view: nothing the context views show is in sight")
        folder = out / f"chunk_{k:02d}"
        folder.mkdir(exist_ok=True)
        encode_lossless(frames[STEP * k : STEP * k + CHUNK], folder / "proxy.mp4")
        (folder / "chunk.json").write_text(
            json.dumps(
                dict(
                    proxy="proxy.mp4",
                    contexts=[f"contexts/{i:04d}.png" for i in selection["context_index"]],
                    references=pictures,
                    prompt=prompt,
                    system_prompt=system_prompt(),
                ),
                indent=1,
            )
        )
        folders.append(folder)
    return folders


def prepare(
    scene, c2w, K, out, models, *, contexts=None, frames=None, write=None, references=(), subject=None, device="cuda:0"
):
    """Prepare a request in the folder `out`: choose the context views of every chunk, render the proxy video, write
    the prompts and encode the model conditions. Returns the request record.

    models: paths of `captioner`, `text_encoder`, `processor` and `video_vae`.
    contexts: the context views of every chunk, chosen by hand (contexts.given); selected along the cameras otherwise.
    references, subject: reference images of an inserted subject and the text that names and describes it; they take
    places among the CONTEXTS pictures of a chunk.
    frames, write: for a scene in which things move (simulate/), the proxy frames of the simulation and
    `write(selections)`, which returns the prompt of every chunk."""
    import torch

    from .caption import Captioner
    from .conditions import ConditionEncoder

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c2w, K = np.asarray(c2w, float), np.asarray(K, float)
    chunks, extra = divmod(len(c2w) - CHUNK, STEP)
    if len(c2w) < CHUNK or extra:
        raise ValueError(f"a trajectory has {CHUNK} + {STEP} * (chunks - 1) cameras, got {len(c2w)}")
    chunks += 1
    references = [str(r) for r in references]
    if contexts is None:
        selections = Selector(scene, sharpness(scene)).select(c2w, K, chunks, CONTEXTS - len(references))
    else:
        selections = given(contexts, chunks, len(scene), CONTEXTS - len(references))
    if frames is None:
        frames = render_frames(scene.proxy, c2w, K, open_sky(scene.proxy, c2w))
    elif len(frames) != len(c2w):
        raise ValueError(f"expected {len(c2w)} proxy frames, got {len(frames)}")
    encode_preview(frames, out / "proxy.mp4")

    if write is not None:
        prompts = write(selections)
    else:
        captioner = Captioner(models["captioner"], device)
        descriptions, texts = captioner.describe_chunks(scene, c2w, K, selections, frames, chunks)
        summary = path_summary([camera_beats(c2w[STEP * k : STEP * k + CHUNK], max_beats=1)[0] for k in range(chunks)])
        reference = dict(subject=subject, count=len(references)) if references else None
        prompts = [
            chunk_prompt(
                descriptions[k],
                summary,
                k,
                chunks,
                len(selections[k]["context_index"]),
                texts[k]["timeline"],
                texts[k]["details"],
                reference,
            )
            for k in range(chunks)
        ]
        del captioner
        gc.collect()
        torch.cuda.empty_cache()

    folders = write_chunks(scene, selections, prompts, frames, out, references)
    encoder = ConditionEncoder(models["text_encoder"], models["processor"], models["video_vae"], device)
    for folder in folders:
        torch.save(encoder.encode(folder), folder / "conditions.pt")
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    return dict(chunks=chunks, frames=len(c2w), contexts=[s["context_index"] for s in selections], prompts=prompts)


def sample(out, models, gpus, steps=32, seed=42):
    """Sample a prepared request on `gpus` (a list of GPU indices as many as the weights are sliced for) -> out/video.mp4."""
    out = Path(out)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=config.visible(gpus),
        OMP_NUM_THREADS="4",
        PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])),
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={len(gpus)}",
        "-m",
        "mundo.render.sampler",
        "--weights",
        str(models["weights"]),
        "--video-vae",
        str(models["video_vae"]),
        "--audio-vae",
        str(models["audio_vae"]),
        "--request",
        str(out),
        "--steps",
        str(steps),
        "--seed",
        str(seed),
    ]
    with (out / "sampler.log").open("w") as log:
        code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if code or not (out / "video.mp4").exists():
        raise RuntimeError(f"sampling failed (exit {code}); see {out / 'sampler.log'}")
    return out / "video.mp4"


def render(scene, c2w, K, out, models, gpus, *, steps=32, seed=42, **request):
    """Render the scene along a camera trajectory: prepare + sample. Returns the video file."""
    out = Path(out)
    if not gpus:
        raise ValueError("renderer.gpus must contain at least one GPU index")
    metadata = Path(models["weights"]) / "meta.json"
    prepared_gpus = json.loads(metadata.read_text(encoding="utf-8"))["gpus"]
    if prepared_gpus != len(gpus):
        raise ValueError(
            f"the weights are sliced for {prepared_gpus} GPUs, but renderer.gpus lists {len(gpus)}; "
            "prepare weights with a matching --gpus count"
        )
    with workspace(out) as work:
        record = prepare(scene, c2w, K, work, models, device=f"cuda:{gpus[0]}", **request)
        sample(work, models, gpus, steps, seed)
        for name in ("proxy.mp4", "video.mp4"):
            shutil.move(work / name, out / name)
    if request.get("contexts") is None:
        (out / "contexts.json").write_text(json.dumps(record["contexts"]))
    return out / "video.mp4"
