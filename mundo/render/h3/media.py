from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


H3Task = Literal["t2va", "fl2va", "ref2va"]
H3ReferenceType = Literal["image", "video", "audio"]


@dataclass(frozen=True)
class H3AudioSource:
    path: Path
    embedded: bool


@dataclass(frozen=True)
class H3Reference:
    type: H3ReferenceType
    path: Path
    audio: Optional[H3AudioSource] = None
    duration_seconds: Optional[float] = None


@dataclass(frozen=True)
class H3Record:
    video_path: Path
    caption: str
    target_audio: Optional[H3AudioSource]
    references: tuple[H3Reference, ...]
    jsonl_line: int


def _validate_frame_count(frame_count: int) -> None:
    if frame_count < 5 or (frame_count - 5) % 17 != 0:
        raise ValueError(f"Invalid MiniMax-H3 frame count {frame_count}; expected 17*n+5")


def video_latent_frames(frame_count: int) -> int:
    _validate_frame_count(frame_count)
    return 5 * ((frame_count - 5) // 17) + 2


def audio_latent_frames(frame_count: int) -> int:
    _validate_frame_count(frame_count)
    return (10 * frame_count + 3) // 6
