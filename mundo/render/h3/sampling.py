# Copyright 2025 The MiniMax authors and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for Musubi from Hugging Face Diffusers PR #14355 at commit
# abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc
# (schedulers/scheduling_minimax_h3.py and modular_pipelines/minimax_h3/denoise.py).
# ComfyUI is used only as an independent numerical reference.

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class H3SigmaSchedule:
    base: torch.Tensor
    video: torch.Tensor
    audio: torch.Tensor


def _validate_shift(value: float, label: str) -> float:
    value = float(value)
    if not 0.01 <= value <= 100.0:
        raise ValueError(f"MiniMax-H3 {label} shift must be in [0.01,100.0], got {value}")
    return value


def _shift(base: torch.Tensor, value: float) -> torch.Tensor:
    return value * base / (1.0 + (value - 1.0) * base)


def build_shifted_schedule(
    steps: int,
    *,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    device: torch.device | str | None = None,
) -> H3SigmaSchedule:
    if not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"MiniMax-H3 sampling steps must be a positive integer, got {steps}")
    video_shift = _validate_shift(video_shift, "video")
    audio_shift = _validate_shift(audio_shift, "audio")
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64, device=device)
    return H3SigmaSchedule(base=base, video=_shift(base, video_shift), audio=_shift(base, audio_shift))


def initialize_target_latents(
    *,
    video_shape: Sequence[int],
    audio_shape: Sequence[int],
    seed: int,
    device: torch.device | str,
    video_dtype: torch.dtype = torch.float16,
    audio_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    video_shape = tuple(int(value) for value in video_shape)
    audio_shape = tuple(int(value) for value in audio_shape)
    if len(video_shape) != 5 or video_shape[1] != 24:
        raise ValueError(f"MiniMax-H3 target video noise shape must be [B,24,F,H,W], got {video_shape}")
    if len(audio_shape) != 4 or audio_shape[1:3] != (32, 2) or audio_shape[0] != video_shape[0]:
        raise ValueError(f"MiniMax-H3 target audio noise shape must be [B,32,2,A], got {audio_shape}")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    video = torch.randn(video_shape, generator=generator, dtype=torch.float32, device="cpu").to(
        device=device, dtype=video_dtype
    )
    audio = torch.randn(audio_shape, generator=generator, dtype=torch.float32, device="cpu").to(
        device=device, dtype=audio_dtype
    )
    return video, audio


def _augment_condition_group(
    tensors: Sequence[torch.Tensor],
    *,
    seed: int,
    clean: float,
    device: torch.device | str,
) -> tuple[torch.Tensor, ...]:
    moved = tuple(tensor.to(device) for tensor in tensors)
    if clean == 1.0:
        return moved
    augmented = []
    for tensor in moved:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(tuple(tensor.shape), generator=generator, dtype=torch.float32, device="cpu").to(
            device=tensor.device, dtype=tensor.dtype
        )
        augmented.append(clean * tensor + (1.0 - clean) * noise)
    return tuple(augmented)


def augment_condition_latents(
    visual_conditions: Sequence[torch.Tensor],
    audio_conditions: Sequence[torch.Tensor],
    *,
    seed: int,
    visual_clean: float = 0.999,
    audio_clean: float = 1.0,
    device: torch.device | str,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    if not 0.0 <= visual_clean <= 1.0:
        raise ValueError(f"MiniMax-H3 visual condition clean coefficient must be in [0,1], got {visual_clean}")
    if not 0.0 <= audio_clean <= 1.0:
        raise ValueError(f"MiniMax-H3 audio condition clean coefficient must be in [0,1], got {audio_clean}")
    return (
        _augment_condition_group(visual_conditions, seed=seed, clean=visual_clean, device=device),
        _augment_condition_group(audio_conditions, seed=seed + 1, clean=audio_clean, device=device),
    )
