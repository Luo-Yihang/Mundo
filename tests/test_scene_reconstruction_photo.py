import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from mundo.scene import Scene


class SceneReconstructionPhoto(unittest.TestCase):
    def test_uses_prepared_frame_when_original_photo_is_unreadable(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "input").mkdir()
            (run / "scene").mkdir()
            original = run / "original.png"
            original.write_text("No longer an image")
            Image.new("RGB", (4, 3), (15, 20, 25)).save(run / "input/frame.png")
            manifest = {
                "source": {"source_files": [str(original)]},
                "frames": [{"source_size": [4, 3], "size": [4, 3], "pixel_transform": np.eye(3).tolist()}],
                "image_paths": ["frame.png"],
            }
            (run / "input/input.json").write_text(json.dumps(manifest))
            (run / "scene/scene.json").write_text("{}")
            np.savez(
                run / "scene/geometry.npz",
                K=np.eye(3)[None],
                c2w=np.eye(4)[None],
                depth=np.ones((1, 3, 4)),
            )
            scene = Scene.from_reconstruction(run)
            self.assertEqual(scene.images, [run / "input/frame.png"])
            self.assertEqual(scene.context_image(0).getpixel((0, 0)), (15, 20, 25))


if __name__ == "__main__":
    unittest.main()
