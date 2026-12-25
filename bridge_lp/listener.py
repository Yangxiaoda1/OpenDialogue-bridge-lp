"""Role-aware DyStream listener for the Joint 20K pipeline."""

from collections import deque
from pathlib import Path

import numpy as np
import torch

from .weights import check, listener_path, LISTENER_SHA


def install_listener(app, checkpoint=None):
    """Use the original adapter loader included in the pinned GPT-Live checkout."""
    from research.listener.step1500.openva1500 import inference

    expected = (
        Path(app.__file__).resolve().parent
        / "research/listener/step1500/openva1500/inference.py"
    )
    if Path(inference.__file__).resolve() != expected.resolve():
        raise ImportError("RGLA and app.py must come from the same GPT-Live checkout")
    path = listener_path(checkpoint)
    check(path, LISTENER_SHA)
    model = app._dystream_model
    if getattr(model, "_openva1500_adapter", None) is not None:
        raise RuntimeError(
            "RGLA is already installed. Disable the legacy always-on loader."
        )
    adapter = inference.install_loaded_app(app, path)
    adapter.eval().requires_grad_(False)
    adapter.enabled = False
    print("[Bridge LP] RGLA 1500 ready (USER_SPEAKING only)", flush=True)
    return adapter


class RoleGate:
    """Track unconsumed audio by role independently of DyStream's history compaction."""

    def __init__(self, adapter, samples_per_frame):
        self.adapter = adapter
        self.spf = samples_per_frame
        self.runs = deque()

    def feed(self, mode, samples):
        if samples <= 0:
            return
        enabled = mode == "USER_SPEAKING"
        if self.runs and self.runs[-1][0] == enabled:
            self.runs[-1][1] += samples
        else:
            self.runs.append([enabled, samples])

    def reset(self, queued_samples):
        self.runs.clear()
        # Host drops pending chunks but keeps already encoded context across interrupts.
        self.feed("IDLE_NO_USER", queued_samples)

    def next_frame(self):
        """Use the first sample of the output frame, not the last received hop."""
        if not self.runs:
            raise RuntimeError("Missing role for motion frame")
        enabled = self.runs[0][0]
        remaining = self.spf
        while remaining:
            if not self.runs:
                raise RuntimeError("Incomplete audio frame in listener queue")
            n = min(remaining, self.runs[0][1])
            self.runs[0][1] -= n
            remaining -= n
            if not self.runs[0][1]:
                self.runs.popleft()
        return self.adapter.listening(enabled)


def level_user(samples):
    """Downward-only RMS control for the offline user channel, in 200 ms hops."""
    x = samples.copy()
    prev = 1.0
    for start in range(0, len(x), 3200):
        hop = x[start : start + 3200]
        rms = np.sqrt(np.mean(hop**2) + 1e-12)
        gain = min(1.0, (0.05 / rms) ** 0.75)
        hop *= np.linspace(prev, gain, len(hop), dtype=np.float32)
        prev = gain
    return x


@torch.inference_mode()
def predict_listener(app, anchor, samples, *, enabled=True, steps=1):
    """Replay one user utterance on the live CUDA sampler with an idle pre-roll."""
    if not torch.cuda.is_available():
        raise RuntimeError("Listener replay needs the GPT-Live CUDA sampler")
    model = app._dystream_model
    if (
        model.cfg.pose_fps,
        model.cfg.audio_fps,
        model.inpainting_length,
        model.cfg.cbh_window_length,
    ) != (25, 16000, 94, 96):
        raise ValueError(
            "Expected 25 fps, 16 kHz, 94-frame history and a 96-frame window"
        )
    adapter = install_listener(app) if enabled else None
    model.setup_cuda_graphs(num_inference_steps=steps)
    torch.cuda.manual_seed(2600)
    h = 94
    warm = 50
    n = (len(samples) + 639) // 640
    length = warm + n
    # The sampler consumes two additional frames (window and feature lag).
    end = h + ((length + 2 + 4) // 5) * 5
    other = np.zeros(end * 640, dtype=np.float32)
    start = (h + warm) * 640
    other[start : start + len(samples)] = level_user(samples)
    other = torch.from_numpy(other).to(app.DEVICE)[None]
    silent = torch.zeros_like(other)
    ref = torch.as_tensor(anchor, dtype=torch.float32, device=other.device).reshape(
        1, 1, 512
    )
    past = ref.repeat(1, h, 1)
    frames = []
    idx = 0
    from contextlib import nullcontext

    for stop in range(h + 5, end + 1, 5):
        feats = model.get_audio2face_fea(silent[:, : stop * 640], None, stop)
        other_feats = model.get_audio2face_fea_other(other[:, : stop * 640], None, stop)
        while idx < min(length, stop - 96):
            sl = slice(idx, idx + 96)
            aud = slice(idx * 640, (idx + 96) * 640)
            with (
                adapter.listening(idx >= warm) if adapter is not None else nullcontext()
            ):
                out = model.one_clip_only_inference_cuda_graph(
                    per_compute_audio_feature=feats[:, sl],
                    per_compute_audio_other_feature=other_feats[:, sl],
                    audio_self=silent[:, aud],
                    audio_other=other[:, aud],
                    past_audio_self=None,
                    past_audio_other=None,
                    anchor_latent=ref,
                    past_motion=past,
                    gen_frames=1,
                    noise_scheduler=app._noise_scheduler,
                    num_inference_steps=steps,
                )
            past = torch.cat((past, out), dim=1)[:, -h:]
            if idx >= warm:
                frames.append(out)
            idx += 1
    z = torch.cat(frames, dim=1)
    if z.shape != (1, n, 512) or not z.isfinite().all():
        raise RuntimeError("Unexpected listener motion")
    alpha = (1 - torch.cos(torch.linspace(0, np.pi, 20, device=z.device))) / 2
    z[:, :20] = torch.lerp(ref, z[:, :20], alpha[None, :n, None])
    return z
