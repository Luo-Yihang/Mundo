from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from mundo.reconstruct.io import load_arrays, save_arrays


class ArrayWritesTest(unittest.TestCase):
    def test_concurrent_writes_publish_complete_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "geometry.npz"
            stage = threading.Barrier(2, timeout=5)
            file_lock = threading.Lock()
            real_savez = np.savez

            def synchronized_save(path, **arrays):
                with file_lock:
                    real_savez(path, **arrays)
                stage.wait()

            with patch("mundo.reconstruct.io.np.savez", synchronized_save):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(save_arrays, target, {"depth": np.full(8, value)}) for value in (1, 2)]
                    self.assertEqual([f.result(timeout=10) for f in futures], [target, target])

            depth = load_arrays(target)["depth"]
            self.assertIn(depth[0], (1, 2))
            self.assertTrue(np.all(depth == depth[0]))
            self.assertEqual(list(Path(tmp).iterdir()), [target])

    def test_failed_save_keeps_previous_archive_and_removes_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "geometry.npz"
            save_arrays(target, {"depth": np.array([1])})

            def fail(path, **arrays):
                Path(path).write_bytes(b"incomplete")
                raise OSError("storage error")

            with patch("mundo.reconstruct.io.np.savez", fail):
                with self.assertRaisesRegex(OSError, "storage error"):
                    save_arrays(target, {"depth": np.array([2])})

            self.assertEqual(load_arrays(target)["depth"].tolist(), [1])
            self.assertEqual(list(Path(tmp).iterdir()), [target])
