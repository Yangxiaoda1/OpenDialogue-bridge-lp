import unittest
from contextlib import contextmanager

import numpy as np
import torch

from bridge_lp.listener import RoleGate, level_user
from bridge_lp.weights import LISTENER_SHA, check, listener_path


class Probe:
    enabled = False

    @contextmanager
    def listening(self, enabled):
        self.enabled = enabled
        try:
            yield
        finally:
            self.enabled = False


class ListenerTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Probe()
        self.gate = RoleGate(self.adapter, 640)

    def read(self, n):
        values = []
        for _ in range(n):
            with self.gate.next_frame():
                values.append(self.adapter.enabled)
            self.assertFalse(self.adapter.enabled)
        return values

    def test_hops_and_lag(self):
        self.gate.feed("USER_SPEAKING", 3200)
        self.assertEqual(self.read(3), [True] * 3)
        self.gate.feed("ASSISTANT_ACTIVE", 3200)
        self.assertEqual(self.read(5), [True, True, False, False, False])
        self.gate.feed("IDLE_NO_USER", 640)
        self.assertEqual(self.read(3), [False] * 3)

    def test_interrupt_pending_and_fragment(self):
        self.gate.feed("USER_SPEAKING", 3200)
        self.gate.reset(1280)
        self.gate.feed("USER_SPEAKING", 320)
        self.gate.feed("ASSISTANT_TAIL", 960)
        self.assertEqual(self.read(4), [False, False, True, False])
        with self.assertRaises(RuntimeError):
            self.gate.next_frame()

    def test_restore_on_exception(self):
        self.gate.feed("USER_SPEAKING", 640)
        with self.assertRaises(ValueError):
            with self.gate.next_frame():
                self.assertTrue(self.adapter.enabled)
                raise ValueError()
        self.assertFalse(self.adapter.enabled)

    def test_level_no_amplification(self):
        x = np.r_[np.full(3200, 0.01), np.full(3200, 0.3), np.zeros(3200)].astype(
            "float32"
        )
        y = level_user(x)
        self.assertTrue((np.abs(y) <= np.abs(x)).all())
        self.assertLess(y[6399], x[6399])
        np.testing.assert_array_equal(y[:3200], x[:3200])

    def test_release(self):
        path = listener_path()
        if not path.is_file():
            self.skipTest("Install hf/step_001500.pt to verify the adapter")
        check(path, LISTENER_SHA)
        ck = torch.load(path, weights_only=True, map_location="cpu")
        self.assertEqual(ck["step"], 1500)
        self.assertEqual(ck["contract"]["base_weights"], "EMA")
        self.assertEqual(ck["adapter"]["down"].shape, (8, 768))
        self.assertEqual(ck["adapter"]["up"].shape, (768, 8))
        self.assertTrue(ck["adapter"]["up"].abs().sum() > 0)
