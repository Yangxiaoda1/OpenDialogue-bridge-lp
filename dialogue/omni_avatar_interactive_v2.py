"""DyStream worker manager for the embedded WebRTC runtime."""
import os
import queue
import threading
import multiprocessing as mp
from types import SimpleNamespace
import numpy as np
import dual_gpu_mic_realtime_ui_v8_playbuffer as base


def extract_frame(item):
    if isinstance(item, dict):
        frame = item.get("frame")
    else:
        frame = item

    if frame is None:
        return None

    return np.asarray(frame, dtype=np.uint8).copy()


def _run_renderer(target, args, anchor_q, motion_q, frame_q):
    # There is no consumer for pending video frames after the engine stops.
    frame_q.cancel_join_thread()
    target(args, anchor_q, motion_q, frame_q)


class DyStreamWorkerManager:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.ctx = mp.get_context("spawn")
        self.anchor_q = None
        self.audio_q = None
        self.motion_q = None
        self.frame_q = None
        self.motion_p = None
        self.render_p = None
        self.generation = 0

    def _worker_args(self):
        return SimpleNamespace(
            sample=self.args.sample,
            hop_ms=self.args.hop_ms,
            denoising_steps=self.args.denoising_steps,
            motion_gpu=self.args.motion_gpu,
            render_gpu=self.args.render_gpu,
            feature_lag_frames=self.args.feature_lag_frames,
            ui_start_buffer_frames=0,
            flush_silence_sec=self.args.flush_silence_sec,
            save_timeout_sec=self.args.save_timeout_sec,
            port=self.args.port,
        )

    def start(self):
        with self.lock:
            self._start_locked()

    def _start_locked(self):
        self.anchor_q = self.ctx.Queue(maxsize=8)
        self.audio_q = self.ctx.Queue(maxsize=int(os.getenv("DYSTREAM_AUDIO_Q", "8")))
        self.motion_q = self.ctx.Queue(maxsize=int(os.getenv("DYSTREAM_MOTION_Q", "4")))
        self.frame_q = self.ctx.Queue(maxsize=int(os.getenv("DYSTREAM_FRAME_Q", "20")))

        wa = self._worker_args()

        render_target = base.render_worker
        if os.getenv("OPENVA_BRIDGE_LP") == "1":
            from bridge_lp.worker import render_worker as render_target

        self.render_p = self.ctx.Process(
            target=_run_renderer,
            args=(render_target, wa, self.anchor_q, self.motion_q, self.frame_q),
            daemon=True,
        )
        self.motion_p = self.ctx.Process(
            target=base.motion_worker,
            args=(wa, self.anchor_q, self.audio_q, self.motion_q),
            daemon=True,
        )

        self.render_p.start()
        self.motion_p.start()
        self.generation += 1
        print(f"[DYSTREAM] started workers generation={self.generation}", flush=True)

    def stop(self):
        with self.lock:
            self._stop_locked()

    def _stop_locked(self):
        # Stop producers first so the renderer can consume queued motion.
        for process, inbox in ((self.motion_p, self.audio_q), (self.render_p, self.motion_q)):
            if process is None or not process.is_alive():
                continue
            try:
                inbox.put(None, timeout=0.5)
                process.join(timeout=5)
            except (queue.Full, BrokenPipeError, OSError):
                pass
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
        for channel in (self.anchor_q, self.audio_q, self.motion_q, self.frame_q):
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()

        self.anchor_q = None
        self.audio_q = None
        self.motion_q = None
        self.frame_q = None
        self.motion_p = None
        self.render_p = None

    def restart(self):
        with self.lock:
            print("[DYSTREAM] restarting workers to clear state...", flush=True)
            self._stop_locked()
            self._start_locked()

    def queues(self):
        with self.lock:
            if self.audio_q is None or self.frame_q is None:
                raise RuntimeError("DyStream workers not started")
            return self.audio_q, self.frame_q, self.generation

    def health(self):
        with self.lock:
            return {
                "generation": self.generation,
                "motion_alive": bool(self.motion_p is not None and self.motion_p.is_alive()),
                "render_alive": bool(self.render_p is not None and self.render_p.is_alive()),
                "motion_exitcode": None if self.motion_p is None else self.motion_p.exitcode,
                "render_exitcode": None if self.render_p is None else self.render_p.exitcode,
            }
