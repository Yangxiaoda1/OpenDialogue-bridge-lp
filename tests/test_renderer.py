"""Run with the release checkpoint and the two official LivePortrait weights."""
import unittest

import numpy as np
from PIL import Image
import torch

from bridge_lp import BridgeLPRenderer
from bridge_lp.weights import WEIGHT_SHA, paths


class TestRenderer(unittest.TestCase):
    def test_joint_render_and_reset(self):
        _, folder = paths()
        if any(not (folder / name).is_file() for name in WEIGHT_SHA):
            self.skipTest('Run python -m bridge_lp.weights --download to test rendering')
        torch.set_num_threads(4)
        ref = Image.new('RGB', (512, 512), (153, 124, 110))
        x = np.zeros((1, 1, 512), dtype=np.float32)
        renderer = BridgeLPRenderer(ref, anchor=x, device='cpu')
        first = renderer.render(x)
        self.assertEqual(first.shape, (1, 512, 512, 3))
        self.assertEqual(first.dtype, np.uint8)
        self.assertGreater(first.std(), 1)
        renderer.reset()
        np.testing.assert_array_equal(renderer.render(x), first)
