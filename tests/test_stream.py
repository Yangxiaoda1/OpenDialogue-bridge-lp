import unittest
from queue import Queue

import numpy as np
import torch

from bridge_lp.model import MotionStream
from bridge_lp.weights import paths
from bridge_lp.worker import RenderStream, _put_latest


class TestMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.stream = MotionStream(paths()[0], torch.zeros(512), torch.zeros(1, 69))

    def setUp(self):
        self.stream.reset()
        self.x = torch.randn(1, 17, 512, generator=torch.Generator().manual_seed(7))

    def test_chunking_and_reset(self):
        whole = self.stream(self.x)
        self.assertEqual(tuple(whole.shape), (1, 17, 69))
        self.assertTrue(whole.isfinite().all())
        for batch in (1, 3, 5, 12):
            self.stream.reset()
            parts = [self.stream(x) for x in self.x.split(batch, dim=1)]
            torch.testing.assert_close(whole, torch.cat(parts, dim=1), rtol=0, atol=0)
            self.assertEqual(self.stream.history.shape[1], 4)
        self.stream.reset()
        torch.testing.assert_close(self.stream(self.x[0, 0]), whole[:, :1])

    def test_invalid_input(self):
        for bad in [torch.zeros(0, 512), torch.zeros(2, 3, 512),
                    torch.zeros(1, 69), torch.full((512,), float('nan'))]:
            with self.assertRaises(ValueError):
                self.stream(bad)
        self.assertIsNone(self.stream.history)


class Recorder:
    def reset(self):
        self.seen = []

    def render(self, motion, *, offsets):
        self.seen.extend(motion[0, :, 0].tolist())
        return motion[0, offsets, 0]


def item(start, n, generation=0):
    x = np.zeros((1, n, 512))
    x[0, :, 0] = np.arange(start, start + n)
    return dict(motion_np=x, generation=generation, produced_start=start,
                produced_end=start + n, turn_id=7, visible=True, mode='USER_SPEAKING')


class TestWorker(unittest.TestCase):
    def test_stride_and_metadata(self):
        stream = RenderStream(Recorder(), stride=2)
        frames = stream.consume(item(0, 3)) + stream.consume(item(3, 1)) + stream.consume(item(4, 2))
        self.assertEqual([r['frame'] for r in frames], [0, 0, 2, 2, 4, 4])
        self.assertEqual(stream.renderer.seen, list(range(6)))
        self.assertEqual([r['frame_idx'] for r in frames], list(range(6)))
        self.assertEqual(frames[-1]['mode'], 'USER_SPEAKING')
        self.assertTrue(frames[-1]['visible'])
        self.assertEqual(frames[-1]['turn_id'], 7)

    def test_reset_and_stale_messages(self):
        stream = RenderStream(Recorder(), stride=3)
        stream.consume(item(0, 2))
        stream.consume(dict(type='reset', generation=2))
        self.assertEqual(stream.consume(item(1, 1, 1)), [])
        self.assertEqual(stream.consume(item(8, 1, 2))[0]['frame'], 8)
        stream.consume(dict(type='reset', generation=1))
        self.assertEqual(stream.renderer.seen, [8])
        stream.consume(item(10, 1, 3))
        self.assertEqual(stream.renderer.seen, [10])
        stream.consume(dict(type='reset', generation=3))
        self.assertEqual(stream.renderer.seen, [])

    def test_backpressure(self):
        q = Queue(1)
        _put_latest(q, 1)
        _put_latest(q, 2)
        self.assertEqual(q.get(), 2)
