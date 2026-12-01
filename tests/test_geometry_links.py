from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mundo.reconstruct.io import link_or_copy


class GeometryLinkTest(unittest.TestCase):
    def test_same_file_is_left_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "geometry.npz"
            source.write_bytes(b"geometry")
            self.assertEqual(link_or_copy(source, source), source)
            self.assertEqual(source.read_bytes(), b"geometry")

    def test_missing_source_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "missing.npz"
            target = Path(tmp) / "geometry.npz"
            target.write_bytes(b"prior geometry")
            with self.assertRaises(FileNotFoundError):
                link_or_copy(source, target)
            self.assertEqual(target.read_bytes(), b"prior geometry")

    def test_copy_failure_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.npz"
            target = Path(tmp) / "geometry.npz"
            source.write_bytes(b"new geometry")
            target.write_bytes(b"prior geometry")

            def fail(source, target):
                Path(target).write_bytes(b"partial")
                raise OSError("storage error")

            with patch("os.link", side_effect=OSError("cross-device")), patch("shutil.copyfile", fail):
                with self.assertRaisesRegex(OSError, "storage error"):
                    link_or_copy(source, target)
            self.assertEqual(target.read_bytes(), b"prior geometry")
            self.assertEqual(set(Path(tmp).iterdir()), {source, target})

    def test_successful_copy_replaces_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.npz"
            target = Path(tmp) / "geometry.npz"
            source.write_bytes(b"new geometry")
            target.write_bytes(b"prior geometry")
            with patch("os.link", side_effect=OSError("cross-device")):
                self.assertEqual(link_or_copy(source, target), target)
            self.assertEqual(target.read_bytes(), b"new geometry")
            self.assertEqual(set(Path(tmp).iterdir()), {source, target})
