"""Boxer: 3D boxes of the plan's categories, from the views with their cameras and depth.

Boxer's own runner (run_boxer.py in its source tree) does the work unchanged: OWLv2 detects the categories in each
view, BoxerNet lifts the detections to 3D boxes, and the boxes of all views are fused into instances. This module
only stands at the runner's two ends: it gives the runner the views as its data loader and takes the fused instances
as proposals. Like the mask stage, the process starts before its inputs exist and loads the models meanwhile.

Runs as a process of its own:
    python -m mundo.reconstruct.proposals.boxer --input <manifest> --geometry <geometry.npz in the scene frame>
        --plan <plan json> --output <folder> --config <json: source, checkpoint>
and writes the boxes to <folder>/scene.json; the runner's own files go to <folder>/native.
"""

from pathlib import Path
import argparse
import sys
import time
import types

import numpy as np

from ..io import load_arrays, read_json, write_json
from ..views import image_paths

INPUT_WAIT_SECONDS = 900  # how long to wait for the geometry and the plan once the models are loaded


def load_models(checkpoint):
    """Build the detector and BoxerNet, and make the runner use them.

    The runner builds both inside main(), which needs the inputs. Here they are built ahead, with the runner's default
    arguments, and the two constructors the runner calls are replaced by functions that return them; the detector
    receives the categories at that point.
    """
    import torch
    from boxernet.boxernet import BoxerNet
    from owl import owl_wrapper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = owl_wrapper.OwlWrapper(device, text_prompts=["object"], min_confidence=0.25, precision=None)
    lifter = BoxerNet.load_from_checkpoint(checkpoint, device=device)

    def loaded_detector(device, text_prompts=None, **options):
        detector.set_text_prompts(text_prompts)
        return detector

    owl_wrapper.OwlWrapper = loaded_detector
    BoxerNet.load_from_checkpoint = classmethod(lambda cls, path, device="cuda": lifter)


def wait_for_inputs(geometry, plan):
    """Block until the geometry and the plan, which other stages write meanwhile, both exist."""
    geometry, plan = Path(geometry), Path(plan)
    geometry_failed = geometry.with_name(geometry.name + ".failed")
    start = time.monotonic()
    while not (geometry.exists() and plan.exists()):
        if geometry_failed.exists():
            raise SystemExit("Inputs never arrived: geometry preparation failed")
        if Path(str(plan) + ".failed").exists() or time.monotonic() - start > INPUT_WAIT_SECONDS:
            raise SystemExit("Inputs never arrived: geometry or vocabulary is missing")
        time.sleep(0.1)


def view_loader(paths, geometry):
    """A data loader of the runner's kind over the views: image, pinhole camera, pose, and world points sampled from
    the depth, which BoxerNet takes in place of the sparse points of a SLAM system."""
    import cv2
    import torch
    from loaders.base_loader import BaseLoader
    from utils.tw.obb import ObbTW
    from utils.tw.pose import PoseTW

    class ViewLoader(BaseLoader):
        camera = "rgb_pinhole"
        device_name = "predicted_RGBD"
        resize = None  # the runner sets BoxerNet's image size here once the model is loaded, then starts the prefetch

        def __init__(self, *args, **kwargs):  # the runner's arguments describe an Aria recording
            self.length = len(paths)
            self.index = 0
            self._prefetch_thread = None
            self._prefetch_result = None

        def load(self, idx):
            img = cv2.cvtColor(cv2.imread(str(paths[idx])), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            K = geometry["K"][idx].astype(np.float32).copy()
            T = geometry["c2w"][idx].astype(np.float32)
            depth = geometry["depth"][idx].astype(np.float32).copy()
            depth[~geometry["valid"][idx] | ~np.isfinite(depth) | (depth <= 0)] = 0
            np.random.seed(idx)  # sdp_from_depth draws its sample with numpy's global generator
            points = self.sdp_from_depth(depth, K[0, 0], K[1, 1], K[0, 2], K[1, 2], T[:3, :3], T[:3, 3])
            if self.resize:
                size = int(self.resize)
                img = cv2.resize(img, (size, size))
                K[0] *= size / w
                K[1] *= size / h
                w = h = size
            cam = self.pinhole_from_K(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], valid_radius=(w, h))
            return dict(
                img0=self.img_to_tensor(img),
                cam0=cam.float(),
                T_world_rig0=PoseTW(torch.from_numpy(np.r_[T[:3, :3].ravel(), T[:3, 3]])),
                sdp_w=points,
                time_ns0=idx * 1000000000,
                bb2d0=torch.zeros(0, 4),
                obbs=ObbTW(torch.zeros(0, 165)),
            )

    return ViewLoader


def run_official(loader, labels, views, checkpoint, output):
    """Run Boxer's runner on the views and return the instances its fusion gives.

    The runner reads its own datasets only, and an input name that is none of them goes to its Aria loader: the
    module of that loader is replaced by one that holds ours. The runner fuses the boxes with fuse_obbs_from_csv and
    drops what it returns: that function is wrapped to keep the instances, and to lower the number of detections an
    instance needs, since the default of four can never be reached with a few views.
    """
    module = types.ModuleType("loaders.aria_loader")
    module.AriaLoader = loader
    sys.modules["loaders.aria_loader"] = module
    from utils import fuse_3d_boxes

    fuse, fused = fuse_3d_boxes.fuse_obbs_from_csv, []
    min_detections = 4 if views >= 8 else max(1, views // 2)

    def fuse_and_keep(*args, **kwargs):
        result = fuse(*args, **{**kwargs, "min_detections": min_detections})
        fused.extend(result)
        return result

    fuse_3d_boxes.fuse_obbs_from_csv = fuse_and_keep
    import run_boxer

    arguments = ["--input", "context_views", "--start_n", "0", "--max_n", str(views), "--labels", ",".join(labels)]
    sys.argv = ["run_boxer", *arguments, "--fuse", "--skip_viz", "--output_dir", str(output), "--ckpt", checkpoint]
    run_boxer.main()
    return fused


def run(manifest, geometry, plan, output, config):
    """Detect the categories of the plan as 3D boxes in the views of the manifest; writes output/scene.json."""
    import cv2
    import torch

    from ...program.mesh import matrix_quaternion

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(config["source"]).resolve()))
    from utils import demo_utils

    # where Boxer looks for the weights of its backbone, beside the checkpoint; read when the model code is first imported
    demo_utils.CKPT_PATH = str(Path(config["checkpoint"]).parent.resolve())
    load_models(config["checkpoint"])
    wait_for_inputs(geometry, plan)
    paths, labels = image_paths(manifest), read_json(plan)["categories"]
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    loader = view_loader(paths, load_arrays(geometry))
    objects = []
    for i, instance in enumerate(run_official(loader, labels, len(paths), config["checkpoint"], output / "native")):
        obb = instance.obb.cpu()
        objects.append(
            dict(
                id=f"boxer_{i:04d}",
                translation=obb.bb3_center_world.numpy().tolist(),
                rotation=matrix_quaternion(obb.T_world_object.R.numpy()),
                scale=obb.bb3_diagonal.numpy().tolist(),
                confidence=float(obb.prob.item()),
                category=obb.text_string(),
                label=obb.text_string(),
                representation="box",
                orientation_mode="free",
            )
        )
    write_json(output / "scene.json", dict(objects=objects))


def main():
    p = argparse.ArgumentParser()
    for k in ("input", "geometry", "plan", "output", "config"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    run(a.input, a.geometry, a.plan, a.output, read_json(a.config))


if __name__ == "__main__":
    main()
