import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mundo.proxy.video import encode_lossless, encode_preview


class ProxyVideoOutput(unittest.TestCase):
    def test_both_encoders_keep_existing_video_if_ffmpeg_fails(self):
        for encode in (encode_lossless, encode_preview):
            with self.subTest(encode=encode.__name__), tempfile.TemporaryDirectory() as temp:
                out = Path(temp) / "proxy.mp4"
                out.write_bytes(b"existing video")

                def fail(cmd, **kwargs):
                    Path(cmd[-1]).write_bytes(b"partial output")
                    raise subprocess.CalledProcessError(1, cmd)

                with patch("mundo.proxy.video.subprocess.run", side_effect=fail):
                    with self.assertRaises(subprocess.CalledProcessError):
                        encode(np.zeros((1, 2, 2, 3), dtype=np.uint8), out, ffmpeg="fixture-ffmpeg")
                self.assertEqual(out.read_bytes(), b"existing video")
                self.assertEqual(list(Path(temp).iterdir()), [out])

    def test_successful_encoder_publishes_output_and_cleans_scratch_files(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "proxy.mp4"
            out.write_bytes(b"existing video")

            def succeed(cmd, **kwargs):
                staged = Path(cmd[-1])
                self.assertEqual(staged.suffix, out.suffix)
                staged.write_bytes(b"new video")

            with patch("mundo.proxy.video.subprocess.run", side_effect=succeed):
                encode_preview(np.zeros((1, 2, 2, 3), dtype=np.uint8), out, ffmpeg="fixture-ffmpeg")
            self.assertEqual(out.read_bytes(), b"new video")
            self.assertEqual(list(Path(temp).iterdir()), [out])


if __name__ == "__main__":
    unittest.main()
