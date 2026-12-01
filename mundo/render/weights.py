"""Prepare the renderer weights: merge the Mundo LoRA into the MiniMax-H3 base model and slice the result for
tensor-parallel sampling.

  python -m mundo.render.weights --base minimax_h3_ref2va_bf16.safetensors --lora mundo_lora.safetensors --out weights/mundo [--gpus 8]

The output folder is what `engine.load` reads:

  shared.safetensors        everything every GPU holds in full (embeddings, norms, final layer, reference-view embedding)
  rank{r}of{n}.safetensors  one GPU's slice of every attention and MLP matrix
  adaln.safetensors         the timestep embedder and the per-block modulation projections
  meta.json                 model config, number of GPUs n, the sliced matrices

Attention heads and MLP channels are split evenly over the GPUs, so n is 1, 2, 4 or 8.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ADALN = ("time_embedder.", ".adaln_proj.")
# matrix name suffix -> (dimension that is split, number of equal groups along it, each split on its own)
SLICED = {
    ".attn.qkv_proj.weight": (0, 3),
    ".attn.out_proj.weight": (1, 1),
    ".mlp.fc1.weight": (0, 2),
    ".mlp.fc2.weight": (1, 1),
}
EMBEDDING = "reference_view_embedding"


def merge_lora(state, lora):
    """Add every low-rank update of `lora` to its matrix in `state`, in place."""
    for name in sorted(k.removesuffix(".lora_down.weight") for k in lora if k.endswith(".lora_down.weight")):
        down, up = lora[f"{name}.lora_down.weight"].float(), lora[f"{name}.lora_up.weight"].float()
        block, module, layer = name.removeprefix("lora_unet_blocks_").split("_", 2)
        key = f"blocks.{block}.{module}.{layer}.weight"
        scale = float(lora[f"{name}.alpha"]) / down.shape[0]
        state[key] = (state[key].float() + scale * (up @ down)).to(state[key].dtype)


def piece(weight, dim, rank, gpus, groups):
    return torch.cat([group.chunk(gpus, dim)[rank] for group in weight.chunk(groups, dim)], dim).contiguous()


def prepare(base, lora, out, gpus=8):
    if type(gpus) is not int or gpus not in (1, 2, 4, 8):
        raise ValueError(f"renderer weights support 1, 2, 4 or 8 GPU shards, got {gpus}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(str(base), "pt") as handle:
        config = handle.metadata()
    state, update = load_file(str(base)), load_file(str(lora))
    merge_lora(state, update)
    state[EMBEDDING] = update[EMBEDDING]
    sliced = [(key, *SLICED[suffix]) for key in state for suffix in SLICED if key.endswith(suffix)]
    names = {key for key, _, _ in sliced}
    if any(state[key].shape[dim] % (groups * gpus) for key, dim, groups in sliced):
        raise SystemExit(f"the model cannot be split evenly over {gpus} GPUs; use 1, 2, 4 or 8")
    save_file({k: v for k, v in state.items() if any(a in k for a in ADALN)}, str(out / "adaln.safetensors"))
    save_file(
        {k: v for k, v in state.items() if k not in names and not any(a in k for a in ADALN)},
        str(out / "shared.safetensors"),
    )
    for rank in range(gpus):
        save_file(
            {key: piece(state[key], dim, rank, gpus, groups) for key, dim, groups in sliced},
            str(out / f"rank{rank}of{gpus}.safetensors"),
        )
        print(f"wrote the slice of GPU {rank + 1}/{gpus}", flush=True)
    (out / "meta.json").write_text(json.dumps(dict(config=config, gpus=gpus, sliced=sliced), indent=1))
    print(f"renderer weights for {gpus} GPUs -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="MiniMax-H3 Ref2VA transformer (bf16 safetensors)")
    p.add_argument("--lora", required=True, help="Mundo LoRA")
    p.add_argument("--out", required=True, help="folder to write")
    p.add_argument("--gpus", type=int, default=8, help="number of GPUs the renderer samples on")
    args = p.parse_args()
    prepare(args.base, args.lora, args.out, args.gpus)


if __name__ == "__main__":
    main()
