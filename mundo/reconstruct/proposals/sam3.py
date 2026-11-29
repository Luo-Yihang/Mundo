"""SAM 3: instance masks of the plan's categories in every view.

A view is encoded once and decoded for all categories together. The process starts before the plan exists: it
loads the model, then waits for the plan file, so that loading overlaps the planning call and the geometry model.

Runs as a process of its own:
    python -m mundo.reconstruct.proposals.sam3 --input <manifest> --plan <plan json> --output <folder>
        --config <json: checkpoint, threshold>
and writes <folder>/masks.npz, one row per mask: frames, label_ids, scores, masks (packed bits, see lifting.py), with
shape (H, W), labels and structural (per label: the enclosing surfaces, which give no box proposals).
"""

from pathlib import Path
import argparse
import time

import numpy as np

from ..io import read_json, save_arrays
from ..views import image_paths
from .lifting import pack_masks

STRUCTURE = ("floor", "wall", "ceiling")
MIN_MASK_PIXELS = 64  # smaller masks are dropped
PLAN_WAIT_SECONDS = 900  # how long to wait for the plan once the model is loaded


def _expand(value, n):
    """Repeat one image's vision features for a batch of n prompts without copying memory."""
    import torch

    if torch.is_tensor(value):
        return value.expand(n, *value.shape[1:]) if value.shape[0] == 1 else value
    if isinstance(value, tuple):
        return tuple(_expand(v, n) for v in value)
    if isinstance(value, list):
        return [_expand(v, n) for v in value]
    if hasattr(value, "keys"):
        return type(value)(**{k: _expand(value[k], n) for k in value.keys()})
    return value


def wait_for_plan(plan):
    """The object categories of the plan, once the planning call has written it."""
    plan, failed, start = Path(plan), Path(str(plan) + ".failed"), time.monotonic()
    while not plan.exists():
        if failed.exists() or time.monotonic() - start > PLAN_WAIT_SECONDS:
            raise SystemExit("No vocabulary: the planning call failed or timed out")
        time.sleep(0.1)
    return [c for c in read_json(plan)["categories"] if c.lower() not in STRUCTURE]


def run(manifest, plan, output, config):
    """Segment the categories of the plan, and the enclosing surfaces, in the views of the manifest."""
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    checkpoint = str(Path(config["checkpoint"]).resolve())
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = Sam3Model.from_pretrained(checkpoint, local_files_only=True).eval().to("cuda")
    processor = Sam3Processor.from_pretrained(checkpoint, local_files_only=True)
    labels, paths = wait_for_plan(plan) + list(STRUCTURE), image_paths(manifest)
    text = processor(text=labels, padding=True, return_tensors="pt").to("cuda")
    frames, label_ids, scores, masks = [], [], [], []
    for frame, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        pixels = processor(images=image, return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = model.get_vision_features(pixels.pixel_values)
            prediction = model(vision_embeds=_expand(features, len(labels)), **text)
        results = processor.post_process_instance_segmentation(
            prediction,
            threshold=float(config["threshold"]),
            mask_threshold=0.5,
            target_sizes=[(image.height, image.width)] * len(labels),
        )
        for label_id, result in enumerate(results):
            keep = result["masks"].flatten(1).sum(1) >= MIN_MASK_PIXELS if len(result["masks"]) else []
            for score, mask in zip(
                result["scores"][keep].float().cpu().numpy(), result["masks"][keep].cpu().numpy().astype(bool)
            ):
                frames.append(frame)
                label_ids.append(label_id)
                scores.append(float(score))
                masks.append(mask)
    print(f"[masks] {len(masks)} masks of {len(labels)} categories in {len(paths)} views", flush=True)
    return save_arrays(
        Path(output) / "masks.npz",
        dict(
            frames=np.asarray(frames, np.int32),
            label_ids=np.asarray(label_ids, np.int32),
            scores=np.asarray(scores, np.float32),
            masks=pack_masks(masks),
            shape=np.asarray([image.height, image.width]),
            labels=np.asarray(labels),
            structural=np.asarray([l in STRUCTURE for l in labels]),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    for k in ("input", "plan", "output", "config"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    run(a.input, a.plan, a.output, read_json(a.config))


if __name__ == "__main__":
    main()
