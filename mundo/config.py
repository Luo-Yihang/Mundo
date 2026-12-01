"""Settings: one JSON file names the models, the agent and the GPUs (configs/mundo.json).

  renderer         weights folder (render/weights.py), VAEs, text encoder and its processor, captioner, GPUs
  reconstruction   Pi3X, SAM 3 and Boxer checkpoints, GPU
  agent            backend ("codex" or "claude"), model, reasoning effort

Paths in the file are relative to the file's folder.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "configs/mundo.json"
PATHS = {"weights", "video_vae", "audio_vae", "text_encoder", "processor", "captioner", "source", "checkpoint"}


def load(path=None) -> dict:
    """The settings of `path` (default: $MUNDO_CONFIG, then configs/mundo.json) with absolute paths."""
    path = Path(path or os.environ.get("MUNDO_CONFIG") or DEFAULT).resolve()

    def resolve(value, key=None):
        if isinstance(value, dict):
            return {k: resolve(v, k) for k, v in value.items()}
        if key in PATHS and isinstance(value, str) and not os.path.isabs(value):
            return str(path.parent / value)
        return value

    return resolve(json.loads(path.read_text()))


def visible(gpus) -> str:
    """CUDA_VISIBLE_DEVICES of a child process that runs on `gpus`, which index the devices this process sees."""
    seen = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = None
    if seen is not None:
        devices = []
        for device in seen.split(","):
            if not device or device.startswith("-"):
                break
            devices.append(device)

    selected = []
    for gpu in gpus:
        if type(gpu) is not int or gpu < 0 or (devices is not None and gpu >= len(devices)):
            raise ValueError(f"GPU index {gpu} is not available with CUDA_VISIBLE_DEVICES={seen!r}")
        selected.append(str(gpu) if devices is None else devices[gpu])
    return ",".join(selected)
