import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from mundo.scene import Scene


class SceneSaveInPlace(unittest.TestCase):
    def test_editing_standalone_bundle_in_place_reuses_copied_photos(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / "photo.png"
            Image.new("RGB", (4, 3), (15, 20, 25)).save(original)
            scene = Scene({"objects": []}, [original], np.eye(4)[None], np.eye(3)[None], np.array([[4, 3]]))
            bundle = root / "world"
            scene.save(bundle, copy_images=True)
            editing = Scene.load(bundle)
            editing.proxy["objects"].append({"id": "crate"})
            editing.save(bundle, copy_images=True)
            result = Scene.load(bundle)
            self.assertEqual(result.proxy["objects"], [{"id": "crate"}])
            self.assertEqual(result.context_image(0).getpixel((0, 0)), (15, 20, 25))


if __name__ == "__main__":
    unittest.main()
