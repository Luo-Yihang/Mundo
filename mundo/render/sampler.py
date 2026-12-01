"""Tensor-parallel sampling of a prepared request: conditions of every chunk -> video.

  python -m torch.distributed.run --standalone --nproc_per_node=8 -m mundo.render.sampler \
      --weights WEIGHTS_DIR --video-vae VAE --audio-vae AVAE --request DIR [--steps 32] [--seed 42]

Reads DIR/chunk_XX/conditions.pt (written by pipeline.py) and writes DIR/video.mp4. One process runs per GPU; each
holds its slice of the transformer (engine.py), and the first also holds the VAEs. Chunks are sampled in order: a later
chunk starts from the last OVERLAP frames of the one before it, which are kept fixed while the rest is denoised.
"""

from __future__ import annotations

import argparse
import os
import re
import time
import traceback
from datetime import timedelta
from pathlib import Path

import av
import torch
import torch.distributed as dist
from flash_attn import flash_attn_func

from .. import CHUNK, FPS, OVERLAP
from . import engine
from .h3.audio_vae import load_audio_vae
from .h3.model import _apply_rope_split_half, _mod_gate, _mod_scale_shift
from .h3.packing import build_timestep_rows, pack_audio_rows, pack_video_rows, unpack_targets
from .h3.sampling import augment_condition_latents, build_shifted_schedule, initialize_target_latents
from .h3.video_vae import load_video_vae

AUDIO_RATE = 32000  # samples per second of the audio latents' waveform
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
CLEAN = 0.999  # model time of the context tokens


class Chunk:
    """The transformer on one chunk. Text tokens and the tokens of the proxy video, context views and reference images
    do not change between denoising steps and are embedded once."""

    def __init__(self, model, condition, visual):
        m = self.m = model
        layout = self.layout = condition["layout"]
        dev, dt = self.dev, self.dt = m.video_patch_proj.weight.device, m.dtype
        self.tags = condition["tags"]
        self.text = m.token_refiner(m.condition_proj(condition["hidden"].to(dev, dt)))
        segments = [s for s in layout.segments if s.kind == "visual_condition"]
        rows = torch.cat([pack_video_rows(z.to(dev)) for z in visual], 1)
        cond = m.video_patch_proj(rows.to(torch.float32)).to(dt)
        marks = torch.cat(
            [
                torch.full((s.row_count,), role == "reference", device=dev)
                for role, s in zip(condition["roles"], segments)
            ]
        )
        self.cond = cond + marks[None, :, None] * m.reference_view_embedding.to(cond)
        self.rot = m._cached_rotation_table(layout, device=dev, dtype=dt)
        self.video_mask = self.audio_mask = None

    def _attention(self, attn, hidden):
        b, n, _ = hidden.shape
        q, k, v = attn.qkv_proj(hidden).split(attn.inner_dim, dim=-1)
        q = _apply_rope_split_half(attn.q_norm(q.reshape(b, n, attn.num_heads, attn.head_dim)), self.rot)
        k = _apply_rope_split_half(attn.k_norm(k.reshape(b, n, attn.num_heads, attn.head_dim)), self.rot)
        v = v.reshape(b, n, attn.num_heads, attn.head_dim)
        return attn.out_proj(flash_attn_func(q, k, v).reshape(b, n, attn.inner_dim))

    def _block(self, block, hidden, temb, segments):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)
        hidden = _mod_gate(
            hidden,
            self._attention(block.attn, _mod_scale_shift(block.norm1(hidden), shift_msa, scale_msa, segments)),
            gate_msa,
            segments,
        )
        return _mod_gate(
            hidden, block.mlp(_mod_scale_shift(block.norm2(hidden), shift_mlp, scale_mlp, segments)), gate_mlp, segments
        )

    @torch.no_grad()
    def __call__(self, video, audio, t_video, t_audio):
        """Velocity prediction for the target video and audio latents at model times t_video, t_audio."""
        m, layout = self.m, self.layout
        video, audio = video.to(self.dev), audio.to(self.dev)
        tv = m.video_patch_proj(pack_video_rows(video).to(torch.float32)).to(self.dt)
        ta = m.audio_patch_proj(pack_audio_rows(audio).to(torch.float32)).to(self.dt)
        vrows = m._target_denoise_rows(self.video_mask, video, pack_video_rows, label="video denoise mask")
        arows = m._target_denoise_rows(self.audio_mask, audio, pack_audio_rows, label="audio denoise mask")
        rows = build_timestep_rows(
            layout,
            text_token_tags=self.tags,
            model_t_video=t_video,
            model_t_audio=t_audio,
            visual_condition_clean=CLEAN,
            audio_condition_clean=1.0,
            target_video_denoise_rows=vrows,
            target_audio_denoise_rows=arows,
        )
        temb = m.time_embedder(rows.unique_timesteps.to(self.dev))
        final = dict(video_timestep_index=rows.video_timestep_index, audio_timestep_index=rows.audio_timestep_index)
        if vrows is not None or arows is not None:
            final.update(
                video_timestep_indices=rows.video_timestep_indices, audio_timestep_indices=rows.audio_timestep_indices
            )
        parts, offset = [], 0
        for s in layout.segments:
            if s.kind == "text":
                parts.append(self.text)
            elif s.kind == "visual_condition":
                parts.append(self.cond[:, offset : offset + s.row_count])
                offset += s.row_count
            else:
                parts.append(tv if s.kind == "target_video" else ta)
        hidden = torch.cat(parts, 1)
        for block in m.blocks:
            hidden = self._block(block, hidden, temb, rows.block_segments)
        vr, ar = m.final_layer(
            hidden,
            temb,
            video_slice=layout.target_video_segment.row_slice,
            audio_slice=layout.target_audio_segment.row_slice,
            **final,
        )
        v, a = unpack_targets(layout, vr, ar)
        return v.to(video.dtype), a.to(audio.dtype)


def _advance(x, pred, sigma, i, history, denoise=None):
    """One DPM-Solver++(2M) update of x from sigma[i] to sigma[i+1]; pred is the model's velocity (x0 = x + sigma * pred).
    The first two steps and the last one are Euler steps."""
    s, s_next = sigma[i].to(x), sigma[i + 1].to(x)
    euler = x + (sigma[i] - sigma[i + 1]).to(x) * pred
    out = euler
    if len(history) >= 2 and float(s_next) > 0:
        x0, (s_prev, x0_prev) = x + s * pred, history[-1]
        lam = lambda v: torch.log((1 - v) / v)
        h, h_prev = lam(s_next) - lam(s), lam(s) - lam(s_prev)
        out = (s_next / s) * x + (1 - s_next / s) * (x0 + (h / (2 * h_prev)) * (x0 - x0_prev))
    history.append((s, x + s * pred))
    del history[:-2]
    return (
        out if denoise is None else torch.where(denoise, out, euler)
    )  # latents held to the previous chunk follow their exact line


@torch.no_grad()
def sample(
    chunk,
    video,
    audio,
    steps,
    *,
    input_video_latents=None,
    video_denoise_mask=None,
    input_audio_latents=None,
    audio_denoise_mask=None,
):
    """Denoise one chunk from noise; the `input_*` latents are kept wherever their mask is False."""
    schedule = build_shifted_schedule(steps, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT, device=video.device)
    chunk.video_mask, chunk.audio_mask = video_denoise_mask, audio_denoise_mask
    hv, ha = [], []
    for i in range(steps):
        sv, sa = schedule.video[i].to(torch.float32), schedule.audio[i].to(torch.float32)
        mv = video if video_denoise_mask is None else torch.where(video_denoise_mask, video, input_video_latents)
        ma = audio if audio_denoise_mask is None else torch.where(audio_denoise_mask, audio, input_audio_latents)
        pv, pa = chunk(mv, ma, 1.0 - sv, 1.0 - sa)
        if video_denoise_mask is not None:
            pv = torch.where(video_denoise_mask, pv, (input_video_latents - video) / sv.to(video))
        if audio_denoise_mask is not None:
            pa = torch.where(audio_denoise_mask, pa, (input_audio_latents - audio) / sa.to(audio))
        video = _advance(video, pv, schedule.video, i, hv, video_denoise_mask)
        audio = _advance(audio, pa, schedule.audio, i, ha, audio_denoise_mask)
    return video, audio


def carry_over(previous, video_vae, audio_vae, device):
    """What a chunk inherits from the one before it: its last OVERLAP frames (and their audio) as fixed latents at the
    start of the new chunk, with the masks that keep them from being denoised."""
    rgb = video_vae.decode(previous["video"].to(device, torch.float16))[:, :, :CHUNK]
    tail = rgb[:, :, -OVERLAP:]
    clean = video_vae.encode(
        torch.cat((tail, tail[:, :, -1:].repeat(1, 1, CHUNK - OVERLAP, 1, 1)), 2).to(torch.float16)
    ).float()
    mask = torch.ones_like(clean, dtype=torch.bool)
    mask[:, :, :10] = False  # the latent frames of the 34 inherited frames
    waveform = audio_vae.decode(previous["audio"].to(device))[:, :, : round(CHUNK * AUDIO_RATE / FPS)]
    prefix = audio_vae.encode(waveform[:, :, -round(OVERLAP * AUDIO_RATE / FPS) :].float()).float()
    audio = torch.cat((prefix, prefix[..., -1:].repeat(1, 1, 1, previous["audio"].shape[-1] - prefix.shape[-1])), -1)
    audio_mask = torch.ones_like(audio, dtype=torch.bool)
    audio_mask[..., : prefix.shape[-1]] = False
    return dict(
        input_video_latents=clean, video_denoise_mask=mask, input_audio_latents=audio, audio_denoise_mask=audio_mask
    )


def write_video(rgb, path):
    frames = ((rgb[0].permute(1, 2, 3, 0).float().clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def prepared_chunks(request):
    """Find numbered chunk folders in playback order and reject incomplete requests."""
    indexed = sorted(
        (int(folder.name.removeprefix("chunk_")), folder)
        for folder in request.glob("chunk_*")
        if folder.is_dir() and re.fullmatch(r"chunk_[0-9]+", folder.name)
    )
    for expected, (index, folder) in enumerate(indexed):
        if index != expected:
            raise ValueError(f"expected chunk {expected}, found {folder.name}; chunk numbers must be consecutive")
        if not (folder / "conditions.pt").is_file():
            raise ValueError(f"chunk {index} has no conditions.pt: {folder}")
    return [folder for _, folder in indexed]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--weights", "--video-vae", "--audio-vae", "--request"):
        p.add_argument(name, required=True)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=42, help="chunk k is sampled with seed + k")
    args = p.parse_args()
    request = Path(args.request)
    folders = prepared_chunks(request)
    if not folders:
        raise SystemExit(f"{request} has no prepared chunks")
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    cpu_group = None
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=12), device_id=device)
        cpu_group = dist.new_group(backend="gloo", timeout=timedelta(hours=12))

    def share(work):
        """Run `work` on the first process and hand its result to all of them."""
        objects = [work() if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(objects, src=0, group=cpu_group)
        return objects[0]

    tick = time.perf_counter()
    model = engine.load(args.weights, rank, world, device)
    engine.use_table(
        model,
        args.weights,
        args.steps,
        VIDEO_SHIFT,
        AUDIO_SHIFT,
        rank=rank,
        barrier=dist.barrier if world > 1 else None,
    )
    video_vae = load_video_vae(args.video_vae, device=device, dtype=torch.float16) if rank == 0 else None
    audio_vae = load_audio_vae(args.audio_vae, device=device, dtype=torch.float32) if rank == 0 else None
    if rank == 0:
        print(f"renderer loaded on {world} GPUs in {time.perf_counter() - tick:.0f}s", flush=True)
    previous, pixels = None, []
    for k, folder in enumerate(folders):
        tick = time.perf_counter()
        condition = share(lambda: torch.load(folder / "conditions.pt", map_location="cpu", weights_only=False))
        layout = condition["layout"]
        video, audio = initialize_target_latents(
            video_shape=(1, 24, layout.target_video.frames, layout.target_video.height, layout.target_video.width),
            audio_shape=(1, 32, 2, layout.target_audio_frames),
            seed=args.seed + k,
            device=device,
            video_dtype=torch.float32,
            audio_dtype=torch.float32,
        )
        visual, _ = augment_condition_latents(
            condition["visual"], (), seed=args.seed + k, visual_clean=CLEAN, audio_clean=1.0, device=device
        )
        inherited = {}
        if k:
            inherited = share(
                lambda: {name: v.cpu() for name, v in carry_over(previous, video_vae, audio_vae, device).items()}
            )
            inherited = {name: v.to(device) for name, v in inherited.items()}
        video, audio = sample(Chunk(model, condition, visual), video, audio, args.steps, **inherited)
        if rank == 0:
            previous = dict(video=video.cpu(), audio=audio.cpu())
            rgb = video_vae.decode(video.to(device, torch.float16))[:, :, : condition["frame_count"]].cpu()
            pixels.append(rgb[:, :, OVERLAP:] if k else rgb)
            print(f"chunk {k + 1}/{len(folders)} sampled in {time.perf_counter() - tick:.0f}s", flush=True)
        del condition, visual, inherited, video, audio
        torch.cuda.empty_cache()
    if rank == 0:
        write_video(torch.cat(pixels, dim=2), request / "video.mp4")
        print(f"video -> {request / 'video.mp4'}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # leave at once: the launcher then ends the processes on the other GPUs
        traceback.print_exc()
        os._exit(1)
