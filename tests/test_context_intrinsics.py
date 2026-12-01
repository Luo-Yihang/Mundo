import unittest

import numpy as np

from mundo import H, W
from mundo.scene import crop_4x3, model_K


class ContextIntrinsics(unittest.TestCase):
    def test_rounded_crop_uses_independent_scales_for_each_axis(self):
        width, height = 101, 81
        x, y, cropped_width, cropped_height = crop_4x3(width, height)
        cx, cy = 41.5, 38.0
        original = np.array([[73, 0, cx], [0, 74, cy], [0, 0, 1]])
        result = model_K(original, width, height)
        sx, sy = W / cropped_width, H / cropped_height
        expected = np.array(
            [
                [73 * sx, 0, (cx - x + 0.5) * sx - 0.5],
                [0, 74 * sy, (cy - y + 0.5) * sy - 0.5],
                [0, 0, 1],
            ]
        )
        np.testing.assert_allclose(result, expected)


if __name__ == "__main__":
    unittest.main()
