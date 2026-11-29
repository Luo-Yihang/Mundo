"""Model conditions of one chunk: the joint text/vision features of its prompt and pictures (the H3 text encoder) and
the VAE latents of its proxy video, context views and reference images."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from .. import CHUNK, FPS, H, W
from .h3.media import H3Record, H3Reference, audio_latent_frames, video_latent_frames
from .h3.packing import H3ReferenceGeometry, H3VideoGeometry, build_h3_layout
from .h3.text_encoder import (
    H3TextVisual,
    build_presentation,
    encode_h3_presentation,
    load_h3_processor,
    load_h3_text_encoder,
)
from .h3.video_vae import encode_video_condition, load_video_vae

TEXT_FRAME_STRIDE = 12  # the text encoder reads the proxy video at 2 fps


def chat(processor, presentation, system_prompt):
    """The presentation's text as a system + user chat, the form the text encoder reads."""
    user = presentation.processor_text or presentation.text
    text = processor.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=False,
    )
    return replace(presentation, processor_text=text)


def pixels(frames):
    """(F, H, W, 3) uint8 frames as the (1, 3, F, H, W) tensor in [-1, 1] the VAE encodes."""
    return frames.float().div(127.5).sub(1.0).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def read(reference):
    if reference.type == "image":
        frames = torch.from_numpy(np.array(Image.open(reference.path).convert("RGB")))[None]
    else:
        with av.open(str(reference.path)) as container:
            frames = torch.from_numpy(np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)]))
    if tuple(frames.shape[1:3]) != (H, W):
        raise ValueError(f"{reference.path} is {tuple(frames.shape[1:3])}, expected {(H, W)}")
    return frames


class ConditionEncoder:
    def __init__(self, text_encoder, processor, video_vae, device="cuda:0"):
        """text_encoder, video_vae: weight files; processor: the folder of the text encoder's processor."""
        self.device = torch.device(device)
        self.processor = load_h3_processor(str(processor))
        self.text_encoder = load_h3_text_encoder(
            str(text_encoder), processor_path=str(processor), device=self.device, dtype=torch.bfloat16
        )
        self.vae = load_video_vae(str(video_vae), device=self.device, dtype=torch.float16)
        self._latents = {}  # a context view shown to several chunks is encoded once

    def _latent(self, reference, frames):
        if reference.type == "video":
            return encode_video_condition(self.vae, pixels(frames).to(self.device, torch.float16)).cpu().float()
        if reference.path not in self._latents:
            self._latents[reference.path] = (
                encode_video_condition(self.vae, pixels(frames).to(self.device, torch.float16)).cpu().float()
            )
        return self._latents[reference.path]

    @torch.no_grad()
    def encode(self, folder):
        """The conditions of one chunk folder (pipeline.py), as the sampler reads them; all tensors on the CPU."""
        folder = Path(folder)
        chunk = json.loads((folder / "chunk.json").read_text())
        proxy = H3Reference("video", folder / chunk["proxy"])
        pictures = [H3Reference("image", folder.parent / p) for p in chunk["contexts"] + chunk["references"]]
        record = H3Record(proxy.path, chunk["prompt"], None, (proxy, *pictures), 1)
        raw = {ref.path: read(ref) for ref in record.references}
        seen = {
            ref.path: H3TextVisual(raw[ref.path])
            if ref.type == "image"
            else H3TextVisual(
                raw[ref.path][::TEXT_FRAME_STRIDE],
                tuple(i / FPS for i in range(0, len(raw[ref.path]), TEXT_FRAME_STRIDE)),
            )
            for ref in record.references
        }
        presentation = chat(self.processor, build_presentation(record, "ref2va", seen), chunk["system_prompt"])
        hidden, tags = encode_h3_presentation(self.processor, self.text_encoder, presentation)
        latents = [self._latent(ref, raw[ref.path]) for ref in record.references]
        geometries = tuple(
            H3ReferenceGeometry(ref.type, video=H3VideoGeometry(*z.shape[2:]))
            for ref, z in zip(record.references, latents)
        )
        layout = build_h3_layout(
            task="ref2va",
            text_length=hidden.shape[0],
            target_video=H3VideoGeometry(video_latent_frames(CHUNK), H // 16, W // 16),
            target_audio_frames=audio_latent_frames(CHUNK),
            references=geometries,
        )
        return dict(
            frame_count=CHUNK,
            layout=layout,
            visual=tuple(latents),
            roles=["proxy"] + ["context"] * len(chunk["contexts"]) + ["reference"] * len(chunk["references"]),
            hidden=hidden.cpu().to(torch.bfloat16).unsqueeze(0),
            tags=tags.cpu().unsqueeze(0),
        )
