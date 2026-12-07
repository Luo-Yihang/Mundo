import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from mundo import H, W
from mundo.proxy.video import read_video


@unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
class ReadProxyVideo(unittest.TestCase):
    def test_variable_rate_input_preserves_the_number_of_frames(self):
        ffmpeg = shutil.which("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for index, color in enumerate(("red", "green", "blue", "yellow")):
                Image.new("RGB", (32, 32), color).save(folder / f"{index}.png")
            manifest = folder / "frames.txt"
            manifest.write_text("file 0.png\nduration 0.04\nfile 1.png\nduration 0.4\nfile 2.png\nduration 0.04\nfile 3.png\n")
            video = folder / "proxy.mkv"
            subprocess.run(
                [ffmpeg, "-v", "error", "-f", "concat", "-i", str(manifest),
                 "-fps_mode", "vfr", "-c:v", "ffv1", str(video)],
                check=True,
            )
            self.assertEqual(read_video(video, ffmpeg=ffmpeg).shape, (4, H, W, 3))


if __name__ == "__main__":
    unittest.main()
