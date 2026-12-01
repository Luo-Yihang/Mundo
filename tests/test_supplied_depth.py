from pathlib import Path
import tempfile
import unittest

import numpy as np

from mundo.reconstruct.io import load_arrays, write_json
from mundo.reconstruct.pipeline import supplied_geometry


class SuppliedDepthTest(unittest.TestCase):
    def test_nonfinite_depth_remains_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "input.json"
            write_json(manifest, {"frames": [{
                "source_frame": 0,
                "pixel_transform": np.eye(3),
                "size": [3, 2],
            }]})
            cameras = root / "cameras.npz"
            np.savez(
                cameras,
                K=np.eye(3)[None],
                c2w=np.eye(4)[None],
                depth=np.array([[[2, np.inf, np.nan], [0, -np.inf, -1]]], dtype=np.float32),
            )
            data = load_arrays(supplied_geometry(cameras, manifest, root / "out"))
            self.assertEqual(data["valid"].tolist(), [[[True, False, False], [False, False, False]]])
            self.assertEqual(data["depth"][0, 0, 0], 2)
            self.assertTrue(np.isfinite(data["depth"]).all())
