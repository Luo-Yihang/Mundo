"""Pi3X: cameras and dense depth of the context views, from the images alone.

The model sees the views at the nearest size below theirs that is a multiple of its 14-pixel patches; depth and
confidence are brought back to the size of the views and the intrinsics rescaled to it. The world frame is the first
camera (OpenCV: x right, y down, z forward) and the scale is the model's estimate, not measured metres.

Runs as a process of its own:
    python -m mundo.reconstruct.geometry.pi3x --input <manifest> --output <folder>
        --config <json: source, checkpoint>
and writes <folder>/geometry.npz (see geometry/store.py).
"""

import argparse
import functools
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from ..io import load_safetensors, no_weight_init, read_json, save_arrays
from ..views import image_paths

DEVICE = "cuda:0"
PATCH = 14  # pixels: the model takes images whose sides are multiples of this
MIN_CONFIDENCE = 0.1  # depth with less confidence is not valid
HEAD_CHUNK = 4  # views that the convolutional heads decode at once, which bounds the GPU memory


def load_model(source, checkpoint):
    """Pi3X from its source tree, with the weights read straight onto the GPU."""
    import torch

    sys.path.insert(0, str(Path(source).resolve()))
    from pi3.models.pi3x import Pi3X

    torch.set_num_threads(4)
    torch.manual_seed(0)
    # Pi3X finds the camera rotations by an SVD of float32 products; with TF32 they are not exact enough to be rigid.
    torch.backends.cuda.matmul.allow_tf32 = False
    with no_weight_init():  # the strict load overwrites every parameter
        model = Pi3X()
    model.load_state_dict(load_safetensors(Path(checkpoint).resolve(), DEVICE), strict=True, assign=True)
    model.disable_multimodal()
    model = model.eval().requires_grad_(False).to(DEVICE)
    model._chunked_conv_head = functools.partial(model._chunked_conv_head, chunk_size=HEAD_CHUNK)
    return model


def predict(model, images):
    """Run Pi3X on the views (N, H, W, 3) uint8. Returns the intrinsics K (N, 3, 3) and the camera poses (N, 4, 4)
    as predicted, and depth and confidence (N, H, W) at the size of the views."""
    import torch
    import torch.nn.functional as F
    from pi3.utils.geometry import recover_intrinsic_from_rays_d

    _, height, width, _ = images.shape
    mh, mw = height // PATCH * PATCH, width // PATCH * PATCH
    pixels = torch.from_numpy(images).permute(0, 3, 1, 2).to(DEVICE, torch.float32) / 255
    pixels = F.interpolate(pixels, (mh, mw), mode="bicubic", align_corners=False).clamp_(0, 1)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(pixels[None])
    with torch.inference_mode():
        K = recover_intrinsic_from_rays_d(pred["rays"].float(), force_center_principal_point=True)[0].cpu().numpy()

        def upsample(value):
            return (
                F.interpolate(
                    value[0].float().permute(0, 3, 1, 2), (height, width), mode="bilinear", align_corners=False
                )
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )

        depth = upsample(pred["local_points"])[..., 2]
        confidence = upsample(torch.sigmoid(pred["conf"]))[..., 0]
        poses = pred["camera_poses"][0].float().cpu().numpy()
    # the intrinsics are those of the model's image: bring them to the pixels of the views
    resize = np.array([[width / mw, 0, (width / mw - 1) / 2], [0, height / mh, (height / mh - 1) / 2], [0, 0, 1]])
    return (resize @ K).astype(np.float32), poses, depth, confidence


def rigid_poses(poses):
    """The predicted camera-to-world poses with exact rotations (the nearest rotation to each predicted matrix),
    in the frame of the first camera."""
    error = float(np.abs(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3] - np.eye(3)).max())
    if error > 0.01:
        raise ValueError(f"Camera output is substantially non-rigid: {error}")
    rigid = poses.astype(np.float64)
    u, _, vt = np.linalg.svd(rigid[:, :3, :3])
    sign = np.linalg.det(u @ vt)
    u[:, :, -1] *= sign[:, None]
    rigid[:, :3, :3] = u @ vt
    return (np.linalg.inv(rigid[0]) @ rigid).astype(np.float32)


def reconstruct(manifest_path, output, *, source, checkpoint):
    """Cameras and depth of the views of a manifest -> output/geometry.npz."""
    model = load_model(source, checkpoint)
    images = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in image_paths(manifest_path)])
    K, poses, depth, confidence = predict(model, images)
    return save_arrays(
        Path(output) / "geometry.npz",
        dict(
            K=K,
            c2w=rigid_poses(poses),
            depth=depth,
            confidence=confidence,
            valid=np.isfinite(depth) & (depth > 0) & (confidence > MIN_CONFIDENCE),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    for k in ("input", "output", "config"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    config = read_json(a.config)
    reconstruct(a.input, a.output, source=config["source"], checkpoint=config["checkpoint"])


if __name__ == "__main__":
    main()
