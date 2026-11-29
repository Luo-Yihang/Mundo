"""The H3 transformer of one tensor-parallel rank, built from a weights folder:

  shared.safetensors        everything every rank holds in full (embeddings, norms, final layer, reference-view embedding)
  rank{r}of{n}.safetensors  this rank's slice of every attention and MLP matrix
  adaln.safetensors         the timestep embedder and the per-block modulation projections
  meta.json                 model config, number of GPUs n, the sliced matrices
  tables/                   modulation tables per sampling schedule (written on first use)

Each rank reads only what it holds. The modulation projections depend on the timestep only, so no rank loads them:
their outputs for the timesteps of a sampling schedule are read from tables/ (computed once from adaln.safetensors
when a schedule is used for the first time, which needs write access to the folder).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .h3.model import Attention, MiniMaxH3Model, TimeEmbedder, parse_h3_transformer_config
from .h3.sampling import build_shifted_schedule


class TableTime(nn.Module):
    """Stands in for the timestep embedder: maps model times to their rows in the loaded modulation tables."""

    def __init__(self):
        super().__init__()
        self.timesteps = None

    def forward(self, timesteps):
        t = timesteps.to(self.timesteps)
        distance, rows = (t[:, None] - self.timesteps[None]).abs().min(1)
        if float(distance.max()) > 1e-6:  # the schedule is rebuilt on another device: allow the last bit, nothing more
            raise KeyError(f"model times {t.tolist()} are not in the loaded modulation table")
        return rows


class TableAdaln(nn.Module):
    """Stands in for a modulation projection: returns its precomputed output for the given table rows."""

    def __init__(self, expand, modalities, hidden_size):
        super().__init__()
        self.expand, self.modalities, self.hidden_size, self.table = expand, modalities, hidden_size, None

    def forward(self, rows):
        projected = self.table[rows.long()]
        return projected.reshape(projected.shape[0] * self.modalities, self.expand * self.hidden_size).chunk(
            self.expand, dim=-1
        )


def _shard(layer, weight, reduce):
    layer.weight = nn.Parameter(weight, requires_grad=False)
    layer.out_features, layer.in_features = weight.shape

    def forward(x):
        out = F.linear(x, layer.weight)
        if reduce:  # this rank's share of the output: the sum over ranks is the layer's output
            dist.all_reduce(out)
        return out

    layer.forward = forward


def load(folder, rank, world, device):
    """This rank's model, on `device`, without modulation tables (see use_table)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if meta["gpus"] != world:
        raise ValueError(f"the weights are sliced for {meta['gpus']} GPUs, not {world}")
    model = MiniMaxH3Model(
        parse_h3_transformer_config(meta["config"]),
        attn_mode="flash",
        split_attn=False,
        dtype=torch.bfloat16,
        device="meta",
    )
    # added to the tokens of appearance reference images, which marks them as showing an inserted subject
    model.reference_view_embedding = nn.Parameter(
        torch.zeros(model.config.hidden_size, dtype=torch.float32, device="meta")
    )
    model.time_embedder = TableTime()
    for block in list(model.blocks) + [model.final_layer]:
        old = block.adaln_proj
        block.adaln_proj = TableAdaln(old.expand, old.modalities, old.hidden_size)
    shared = load_file(str(folder / "shared.safetensors"), device=str(device))
    result = model.load_state_dict(shared, strict=False, assign=True)
    slices = load_file(str(folder / f"rank{rank}of{world}.safetensors"), device=str(device))
    if result.unexpected_keys or set(result.missing_keys) != set(slices):
        raise RuntimeError(
            f"the weights do not match the model: {result.unexpected_keys[:3]} {sorted(set(result.missing_keys) ^ set(slices))[:3]}"
        )
    for name, dim, _ in meta["sliced"]:
        _shard(model.get_submodule(name.removesuffix(".weight")), slices[name], reduce=dim == 1 and world > 1)
    for module in model.modules():
        if isinstance(module, Attention):
            module.num_heads //= world
            module.inner_dim //= world
    model._execution_device = torch.device(device)
    return model.eval().requires_grad_(False)


def use_table(model, folder, steps, video_shift=12.0, audio_shift=3.0, *, rank=0, barrier=None):
    """Point the model at the modulation table of a schedule, computing and storing it first if it is not there yet
    (rank 0 does that on its GPU from adaln.safetensors while the others wait at `barrier`)."""
    key = table_key(steps, video_shift, audio_shift)
    if getattr(model, "_table_key", None) == key:
        return
    path = Path(folder) / "tables" / f"{key}.safetensors"
    if rank == 0 and not path.exists():
        table(folder, steps, video_shift, audio_shift, device=model._execution_device)
        torch.cuda.empty_cache()
    if barrier is not None:
        barrier()
    data = load_file(str(path), device=str(model._execution_device))
    model.time_embedder.timesteps = data["timesteps"]
    for name, module in [(f"blocks.{i}.adaln_proj", b.adaln_proj) for i, b in enumerate(model.blocks)] + [
        ("final_layer.adaln_proj", model.final_layer.adaln_proj)
    ]:
        module.table = data[name]
    model._table_key = key


def schedule_timesteps(steps, video_shift=12.0, audio_shift=3.0):
    """Every model time a schedule can show to the modulation: video and audio times of each step, and the clean ones."""
    s = build_shifted_schedule(steps, video_shift=video_shift, audio_shift=audio_shift)
    values = torch.cat(
        [
            1.0 - s.video[:-1].to(torch.float32),
            1.0 - s.audio[:-1].to(torch.float32),
            torch.tensor([0.999, 1.0], dtype=torch.float32),
        ]
    )
    return torch.unique(values, sorted=True)


def table_key(steps, video_shift=12.0, audio_shift=3.0):
    return f"steps{steps}_v{video_shift:g}_a{audio_shift:g}"


@torch.no_grad()
def table(folder, steps, video_shift=12.0, audio_shift=3.0, device="cuda"):
    """Write tables/<key>.safetensors: for each timestep of the schedule, what every block's modulation projection and
    the final layer's return. Rows are indexed by `timesteps`; a block entry is [timesteps, modalities * 6 * hidden]."""
    folder = Path(folder)
    state = load_file(str(folder / "adaln.safetensors"), device=str(device))
    values = schedule_timesteps(steps, video_shift, audio_shift).to(device)
    embedder = TimeEmbedder(
        state["time_embedder.proj_in.weight"].shape[1],
        state["time_embedder.proj_in.weight"].shape[0],
        state["time_embedder.proj_out.weight"].shape[0],
        device=device,
    )
    embedder.load_state_dict(
        {k.removeprefix("time_embedder."): v for k, v in state.items() if k.startswith("time_embedder.")}
    )
    dtype = state["blocks.0.adaln_proj.linear.weight"].dtype
    temb = embedder(values).to(dtype)
    out = {"timesteps": values.cpu(), "embedding": temb.cpu()}
    for name in sorted({k.rsplit(".linear.", 1)[0] for k in state if ".adaln_proj.linear." in k}):
        out[name] = F.linear(F.silu(temb), state[name + ".linear.weight"], state[name + ".linear.bias"]).cpu()
    path = folder / "tables" / f"{table_key(steps, video_shift, audio_shift)}.safetensors"
    path.parent.mkdir(exist_ok=True)
    save_file(out, str(path))
    return path
