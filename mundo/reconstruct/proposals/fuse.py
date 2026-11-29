"""The box proposals of a scene: the masks lifted to 3D, then merged with the boxes of the 3D detector.

Both steps write proposals/scene.json: the proposals as boxes in the scene frame and, for each, the rows of the mask
archive (masks.npz) that show it, which the refinement measures the boxes against.
"""

from pathlib import Path

import numpy as np

from ..geometry.store import load_geometry
from ..io import load_arrays, read_json, write_json
from .lifting import merge_boxes, propose, unpack_masks


def lift_masks(folder, geometry_path, scene_id):
    """Lift the masks of folder/masks.npz to boxes with the geometry of the scene frame; writes folder/scene.json."""
    folder = Path(folder)
    d = load_arrays(folder / "masks.npz")
    rows = np.nonzero(~d["structural"][d["label_ids"]])[0]  # the masks of objects, not of floor, walls and ceiling
    objects, groups = propose(
        d["frames"][rows],
        d["label_ids"][rows],
        d["scores"][rows],
        unpack_masks(d["masks"][rows], d["shape"]),
        [str(x) for x in d["labels"]],
        load_geometry(geometry_path),
    )
    scene = dict(
        scene_id=scene_id,
        units="estimated",
        objects=objects,
        scene_frame=dict(up=[0, 0, 1], floor_plane=dict(normal=[0, 0, 1], offset=0)),
        mask_rows={o["id"]: [int(rows[i]) for i in group] for o, group in zip(objects, groups)},
    )
    write_json(folder / "scene.json", scene)
    print(f"[proposals] {len(objects)} boxes from {len(rows)} masks", flush=True)
    return scene


def add_detector_boxes(folder, detector_path):
    """Add the boxes of the 3D detector (the scene file at detector_path) to folder/scene.json: every detected box,
    and the lifted masks that none of them covers."""
    folder = Path(folder)
    lifted, detected = read_json(folder / "scene.json"), read_json(detector_path)["objects"]
    objects, rows = merge_boxes(detected, lifted["objects"], [lifted["mask_rows"][o["id"]] for o in lifted["objects"]])
    scene = dict(lifted, objects=objects, mask_rows=rows)
    write_json(folder / "scene.json", scene)
    print(f"[proposals] {len(detected)} from the detector + {len(objects) - len(detected)} from masks", flush=True)
    return scene
