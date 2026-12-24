import math
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from bridge_lp.infer import predict


class AudioTiming(unittest.TestCase):
    def test_partial_last_frame_and_prefix(self):
        class Dummy:
            cfg = SimpleNamespace(pose_fps=25, audio_fps=16000, cbh_window_length=96)
            inpainting_length = 94

            def inference(self, wave, **kwargs):
                self.wave = wave
                return kwargs["init_motion"][:, :-1]

        model = Dummy()
        app = SimpleNamespace(
            _dystream_model=model, DEVICE="cpu", _noise_scheduler=None
        )
        for samples in (1, 639, 640, 641, 3200):
            out = predict(app, torch.ones(512), np.ones(samples, np.float32))
            self.assertEqual(out.shape, (1, math.ceil(samples / 640), 512))
            self.assertTrue((model.wave[:, : 94 * 640] == 0).all())
            self.assertEqual(model.wave.sum().item(), samples)
