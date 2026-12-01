import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from mundo.scene import Scene


class SceneImageReferences(unittest.TestCase):
    def test_default_save_retains_source_when_bundle_moves_to_another_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            previous = Path.cwd()
            try:
                os.chdir(root)
                Image.new("RGB", (4, 3), (40, 20, 10)).save("photo.png")
                scene = Scene({}, [Path("photo.png")], np.eye(4)[None], np.eye(3)[None], np.array([[4, 3]]))
                scene.save("output/world")
                copy = Scene.load("output/world")
                self.assertEqual(copy.context_image(0).getpixel((0, 0)), (40, 20, 10))
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
