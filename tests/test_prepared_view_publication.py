from pathlib import Path
import tempfile
import unittest

from PIL import Image

from mundo.reconstruct.views import prepare_input


class PreparedViewPublicationTest(unittest.TestCase):
    def test_invalid_view_sizes_keep_the_previous_prepared_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second, output = (root / name for name in ("first", "second", "out"))
            first.mkdir()
            second.mkdir()
            for i in range(2):
                Image.new("RGB", (8, 6), "red").save(first / f"{i}.png")
            manifest = prepare_input(first, output, max_frames=2, long_edge=16)
            previous_paths = [manifest, *sorted((output / "images").glob("*.jpg"))]
            previous_bytes = {path: path.read_bytes() for path in previous_paths}

            Image.new("RGB", (8, 6), "blue").save(second / "0.png")
            Image.new("RGB", (8, 8), "blue").save(second / "1.png")
            with self.assertRaisesRegex(ValueError, "differing aspect ratios"):
                prepare_input(second, output, max_frames=2, long_edge=16)
            for path in previous_paths:
                self.assertEqual(path.read_bytes(), previous_bytes[path])
            self.assertEqual(set(output.iterdir()), {manifest, output / "images"})
