"""Tests for the frozen data split and training schedule. No user media required."""

import collections
import importlib.util
import math
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("av"), "Install training dependencies")
class TrainingData(unittest.TestCase):
    def test_release_split(self):
        from training.prepare import original

        rows = list(original())
        self.assertEqual(len(set(r[0] for r in rows)), 150079)
        self.assertEqual(
            collections.Counter(r[2] for r in rows),
            dict(train=149823, val=128, test=128),
        )
        self.assertEqual(sum(n for _, n, tag in rows if tag == "train"), 31530783)
        windows = [
            sum(math.ceil((n - 1) / 32) for _, n, tag in rows[i::8] if tag == "train")
            for i in range(8)
        ]
        self.assertEqual(sum(windows), 1040661)
        self.assertEqual(math.ceil(max(windows) / 64), 2039)

    def test_joint_lanes_and_tail(self):
        from training.dataset import Batches

        for world, batch, n in ((8, 32, 8192 * 2 + 31), (1, 1, 35), (2, 5, 87)):
            ranks = [Batches([dict(n=n)], i, world, batch) for i in range(world)]
            positions = np.concatenate(
                [
                    rank.positions(step)
                    for step in range(ranks[0].steps)
                    for rank in ranks
                ]
            )
            np.testing.assert_array_equal(
                np.sort(positions),
                np.arange(
                    n
                    if n % (world * batch) >= world
                    else n // (world * batch) * world * batch
                ),
            )

    def test_first_frame_history(self):
        from training.dataset import sample

        v = np.arange(10)
        np.testing.assert_array_equal(sample((v, v, v), 2)[3], [0, 0, 0, 0, 1, 2])
        self.assertFalse(sample((v, v, v), 0)[-1])
        np.testing.assert_array_equal(sample((v, v, v), 8)[3], [3, 4, 5, 6, 7, 8])
