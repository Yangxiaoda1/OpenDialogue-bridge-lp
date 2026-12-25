import argparse
import audioop
import asyncio
import json
import math
import os
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional, Set

import aiohttp
from aiohttp import web
import numpy as np
from PIL import Image
import soundfile as sf

from scipy.signal import resample_poly
import websockets

import omni_avatar_interactive_v2 as omni

ENGINE_VERSION = "OpenDialogue-1.2"

class RealtimeMSEEngine:
    WARMUP_IDLE = "WARMUP_IDLE"
    ASSISTANT_ACTIVE = "ASSISTANT_ACTIVE"
    ASSISTANT_TAIL = "ASSISTANT_TAIL"

    def __init__(self, args, loop: asyncio.AbstractEventLoop):
        self.args = args
        self.loop = loop
        self.log_clients: Set[asyncio.Queue] = set()
        self.media_clients: Set[Any] = set()
        self._client_seq = 0
        self.running = threading.Event()
        self.running.set()

        self.listener_audio_enabled = os.getenv(
            "ENGINE_LISTENER_AUDIO",
            "0",
        ).lower() not in ("0", "false", "no", "off")
        self._listener_virtual_audio = np.zeros(0, dtype=np.float32)
        self._listener_virtual_cursor = 0
        self._listener_virtual_path = ""
        self._listener_other_source = "zero"
        self._listener_transition_samples = max(
            1,
            min(int(args.hop_ms * 16), int(0.08 * 16000)),
        )
        self._listener_mic_target_rms = max(
            0.0,
            float(os.getenv("ENGINE_LISTENER_MIC_TARGET_RMS", "0.0")),
        )
        self._listener_mic_gain = 1.0
        self._listener_self_loop_target_samples = max(
            0,
            int(round(float(os.getenv("ENGINE_LISTENER_SELF_LOOP_SEC", "0.0")) * 16000)),
        )
        self._listener_self_loop_min_samples = min(
            self._listener_self_loop_target_samples,
            int(round(1.6 * 16000)),
        )
        self._listener_self_loop_raw = np.zeros(0, dtype=np.float32)
        self._listener_self_loop_locked = False
        self._listener_self_loop_was_speaking = False
        self._listener_self_loop_xfade = max(1, int(args.hop_ms * 16))
        if self.listener_audio_enabled:
            virtual_path = os.getenv(
                "ENGINE_LISTENER_VIRTUAL_AUDIO",
                "",
            ).strip()
            if virtual_path:
                loop_crossfade_samples = max(1, int(args.hop_ms * 16))
                self._listener_virtual_audio = self._load_listener_virtual_audio(
                    virtual_path,
                    loop_crossfade_samples,
                )
                self._listener_virtual_path = str(
                    Path(virtual_path).expanduser().resolve()
                )

        self.worker_args = SimpleNamespace(
            sample=args.sample,
            hop_ms=args.hop_ms,
            denoising_steps=args.denoising_steps,
            motion_gpu=args.motion_gpu,
            render_gpu=args.render_gpu,
            feature_lag_frames=args.feature_lag_frames,
            flush_silence_sec=0.5,
            save_timeout_sec=10.0,
            port=args.port,
        )
        self.manager = omni.DyStreamWorkerManager(self.worker_args)
        self.manager.start()
        self.audio_q, self.frame_q, _ = self.manager.queues()

        self._assistant_lock = threading.Lock()
        self._speaker_chunks = deque()
        self._speaker_head_offset = 0
        self._speaker_samples = 0
        self._feed_audio_buf_samples = 0
        self._feed_audio_q_depth = 0
        self._feed_motion_q_depth = 0
        self._feed_frame_q_depth = 0
        self._user_chunks = deque()
        self._user_head_offset = 0
        self._user_samples = 0
        self._last_user_audio_ts = 0.0
        self._last_user_voice_ts = 0.0
        self._user_last_rms = 0.0
        self._state = self.WARMUP_IDLE
        self._turn_id = 0
        self._stream_generation = 0
        self._last_tts_audio_ts = 0.0
        self._tail_samples_remaining = 0
        self._interrupt_bridge_audio = np.zeros(0, dtype=np.float32)
        self._interrupt_bridge_generation = -1
        self._interrupt_grace_active = False
        self._tts_reset_requested = threading.Event()
        self._assistant_turn_preempt = threading.Event()
        self._assistant_turn_started_at = 0.0
        self._first_motion_submit_turn = -1
        self._first_rendered_frame_turn = -1
        self.assistant_media_drain_sec = max(
            0.0,
            float(os.getenv("ENGINE_ASSISTANT_MEDIA_DRAIN_SEC", "1.2")),
        )
        self._assistant_media_pending_until = 0.0
        self._media_control_seq = 0
        self.max_audio_buf_samples = int(float(os.getenv("ENGINE_MAX_AUDIO_BUF_SEC", "2.0")) * 16000)
        hop_samples_hint = max(1, int(args.hop_ms * 16))
        requested_high_water = int(
            float(os.getenv("ENGINE_AUDIO_INFLIGHT_HIGH_WATER_SEC", "1.0")) * 16000
        )
        max_high_water = max(
            hop_samples_hint,
            self.max_audio_buf_samples - hop_samples_hint,
        )
        self.audio_inflight_high_water_samples = min(
            max(requested_high_water, hop_samples_hint),
            max_high_water,
        )
        seg_frames_hint, _ = self._segment_frames_aligned_to_pipe_stride(
            int(args.segment_frames)
        )
        seg_samples_hint = seg_frames_hint * 640
        idle_high_water_floor = hop_samples_hint + (
            seg_samples_hint - math.gcd(hop_samples_hint, seg_samples_hint)
        )
        requested_idle_high_water = int(
            float(os.getenv("ENGINE_IDLE_INFLIGHT_HIGH_WATER_SEC", "0.32")) * 16000
        )
        self.idle_audio_inflight_high_water_samples = min(
            max(requested_idle_high_water, idle_high_water_floor),
            self.audio_inflight_high_water_samples,
        )
        self.idle_audio_inflight_floor_samples = idle_high_water_floor
        self.idle_audio_q_max = max(
            0,
            int(os.getenv("ENGINE_IDLE_AUDIO_Q_MAX", "1")),
        )
        self.idle_motion_q_max = max(
            0,
            int(os.getenv("ENGINE_IDLE_MOTION_Q_MAX", "1")),
        )
        self.idle_frame_q_max = max(
            0,
            int(os.getenv("ENGINE_IDLE_FRAME_Q_MAX", "8")),
        )
        self.max_frame_buf_frames = int(float(os.getenv("ENGINE_MAX_FRAME_BUF_SEC", "2.0")) * 25)
        self.max_user_audio_buf_samples = int(float(os.getenv("ENGINE_MAX_USER_AUDIO_BUF_SEC", "1.0")) * 16000)
        self.user_speaking_rms = float(os.getenv("ENGINE_USER_SPEAKING_RMS", "0.006"))
        self.user_speaking_hold_sec = float(os.getenv("ENGINE_USER_SPEAKING_HOLD_SEC", "0.6"))
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_seq = 0
        self.latest_frame_at = 0.0
        self.latest_visible_frame_seq = 0
        self.latest_visible_frame_at = 0.0
        capture_enabled = os.getenv("TURN_FRAME_CAPTURE", "1").strip() != "0"
        self._turn_capture_lock = threading.Lock()
        self._turn_capture_active_key: Optional[tuple[int, int]] = None
        self._turn_capture_last_frame: Optional[np.ndarray] = None
        self._turn_capture_write_q: queue.Queue = queue.Queue(maxsize=32)
        self.turn_frame_capture_dir: Optional[Path] = None
        if capture_enabled:
            capture_root = os.getenv("TURN_FRAME_CAPTURE_DIR", "").strip()
            root = (
                Path(capture_root).resolve()
                if capture_root
                else Path(__file__).resolve().parent / "logs" / "turn_frames"
            )
            run_name = time.strftime("run-%Y%m%d-%H%M%S") + f"-p{os.getpid()}"
            self.turn_frame_capture_dir = root / run_name
            self.turn_frame_capture_dir.mkdir(parents=True, exist_ok=True)
            threading.Thread(
                target=self._turn_capture_writer_loop,
                name="turn-frame-writer",
                daemon=True,
            ).start()
        compare_dir = os.getenv("AUDIO_COMPARE_DIR", "").strip()
        self.audio_compare_dir = Path(compare_dir).resolve() if compare_dir else None
        self._debug_tts_turn: Optional[int] = None
        self._debug_tts_chunks = []
        if self.audio_compare_dir is not None:
            self.audio_compare_dir.mkdir(parents=True, exist_ok=True)
            self.log(f"[AUDIO_COMPARE] enabled dir={self.audio_compare_dir}")

        self.log(f"[ENGINE VERSION] {ENGINE_VERSION}")
        if self.listener_audio_enabled:
            if len(self._listener_virtual_audio) > 0:
                virtual_rms = float(
                    np.sqrt(
                        np.mean(self._listener_virtual_audio.astype(np.float32) ** 2)
                        + 1e-12
                    )
                )
                self.log(
                    "[ENGINE VIRTUAL OTHER] loaded "
                    f"path={self._listener_virtual_path} "
                    f"samples={len(self._listener_virtual_audio)} "
                    f"seconds={len(self._listener_virtual_audio) / 16000.0:.3f} "
                    f"rms={virtual_rms:.6f} "
                    f"transition_ms={self._listener_transition_samples / 16.0:.1f} "
                    f"mic_target_rms={self._listener_mic_target_rms:.4f}"
                )
            else:
                mode_desc = (
                    f"self-voice loop target={self._listener_self_loop_target_samples / 16000.0:.2f}s"
                    if self._listener_self_loop_target_samples > 0
                    else "mic+silence only"
                )
                self.log(
                    f"[ENGINE VIRTUAL OTHER] static_disabled ({mode_desc}) "
                    f"transition_ms={self._listener_transition_samples / 16.0:.1f} "
                    f"mic_target_rms={self._listener_mic_target_rms:.4f}"
                )
        if self.turn_frame_capture_dir is not None:
            self.log(f"[TURN CAPTURE] dir={self.turn_frame_capture_dir}")
        self.feed_thread = threading.Thread(target=self._feed_and_collect_loop, daemon=True)
        self.feed_thread.start()

    def log(self, msg: str):
        now = time.time()
        ts = time.strftime("%H:%M:%S", time.localtime(now))
        line = f"[{ts}.{int(now % 1 * 1000):03d}] {msg}"
        print(line, flush=True)
        for q in list(self.log_clients):
            try:
                asyncio.run_coroutine_threadsafe(q.put({"type": "log", "message": line}), self.loop)
            except Exception:
                pass
        for client in list(self.media_clients):
            try:
                client.put_text(json.dumps({"type": "log", "message": line}, ensure_ascii=False))
            except Exception:
                pass

    def _broadcast_media_control(self, payload: Dict[str, Any]):
        with self._assistant_lock:
            self._media_control_seq += 1
            event_seq = self._media_control_seq
        message = dict(payload)
        message.setdefault("event_seq", event_seq)
        encoded = json.dumps(message, ensure_ascii=False)
        for client in list(self.media_clients):
            try:
                client.put_text(encoded)
            except Exception:
                pass

    def _turn_capture_path(
        self,
        key: tuple[int, int],
        position: str,
    ) -> Path:
        generation, turn_id = key
        return self.turn_frame_capture_dir / (
            f"turn-{turn_id:04d}-g{generation:04d}-{position}.png"
        )

    def _queue_turn_capture_write(
        self,
        key: tuple[int, int],
        position: str,
        frame: np.ndarray,
    ):
        if getattr(self, "turn_frame_capture_dir", None) is None:
            return
        job = (
            self._turn_capture_path(key, position),
            np.ascontiguousarray(frame, dtype=np.uint8),
        )
        try:
            self._turn_capture_write_q.put_nowait(job)
        except queue.Full:
            self.log(
                f"[TURN CAPTURE] writer queue full; dropped "
                f"turn={key[1]} position={position}"
            )

    def _turn_capture_writer_loop(self):
        while self.running.is_set():
            try:
                path, frame = self._turn_capture_write_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                Image.fromarray(frame).save(
                    path,
                    format="PNG",
                    compress_level=1,
                )
                self.log(f"[TURN CAPTURE] wrote {path}")
            except Exception as exc:
                self.log(f"[TURN CAPTURE] write failed: {exc!r}")

    def _capture_assistant_frame(
        self,
        generation: int,
        turn_id: int,
        frame: np.ndarray,
    ):
        if getattr(self, "turn_frame_capture_dir", None) is None or turn_id < 0:
            return
        key = (int(generation), int(turn_id))
        current = np.ascontiguousarray(frame, dtype=np.uint8).copy()
        writes = []
        with self._turn_capture_lock:
            if self._turn_capture_active_key != key:
                if (
                    self._turn_capture_active_key is not None
                    and self._turn_capture_last_frame is not None
                ):
                    writes.append((
                        self._turn_capture_active_key,
                        "last",
                        self._turn_capture_last_frame,
                    ))
                self._turn_capture_active_key = key
                writes.append((key, "first", current))
            self._turn_capture_last_frame = current
        for write_key, position, write_frame in writes:
            self._queue_turn_capture_write(write_key, position, write_frame)

    def _finish_assistant_frame_capture(self, reason: str):
        if getattr(self, "turn_frame_capture_dir", None) is None:
            return
        with self._turn_capture_lock:
            key = self._turn_capture_active_key
            frame = self._turn_capture_last_frame
            self._turn_capture_active_key = None
            self._turn_capture_last_frame = None
        if key is None or frame is None:
            return
        self._queue_turn_capture_write(key, "last", frame)
        self.log(f"[TURN CAPTURE] finalized turn={key[1]} reason={reason}")

    def _debug_begin_tts_dump(self, turn_id: int):
        if getattr(self, "audio_compare_dir", None) is None:
            return
        self._debug_tts_turn = turn_id
        self._debug_tts_chunks = []
        self.log(f"[AUDIO_COMPARE] begin turn={turn_id}")

    def _debug_append_tts_dump(self, turn_id: int, x16: np.ndarray):
        if getattr(self, "audio_compare_dir", None) is None:
            return
        if self._debug_tts_turn != turn_id:
            self._debug_begin_tts_dump(turn_id)
        self._debug_tts_chunks.append(np.asarray(x16, dtype=np.float32).copy())

    def _debug_write_tts_dump(self, turn_id: int):
        if getattr(self, "audio_compare_dir", None) is None or self._debug_tts_turn != turn_id:
            return
        if not self._debug_tts_chunks:
            self.log(f"[AUDIO_COMPARE] no tts chunks turn={turn_id}")
            return
        audio = np.concatenate(self._debug_tts_chunks).astype(np.float32)
        path = self.audio_compare_dir / f"turn_{turn_id:04d}_doubao_tts_16k.wav"
        sf.write(path, audio, 16000)
        self.log(f"[AUDIO_COMPARE] wrote {path} samples={len(audio)} sec={len(audio)/16000:.3f}")

    def begin_assistant_turn(self):
        with self._assistant_lock:
            self._turn_id += 1
            self._state = self.ASSISTANT_ACTIVE
            self._interrupt_grace_active = False
            self._speaker_chunks.clear()
            self._speaker_head_offset = 0
            self._speaker_samples = 0
            self._clear_user_audio_locked()
            self._tail_samples_remaining = 0
            turn_id = self._turn_id
            stream_generation = self._stream_generation
            self._assistant_turn_started_at = time.monotonic()
            self._assistant_turn_preempt.set()
        self._broadcast_media_control(
            {
                "type": "assistant_turn_started",
                "generation": stream_generation,
                "turn_id": turn_id,
            }
        )
        self.log(f"[ENGINE STATE] {self.ASSISTANT_ACTIVE} turn={turn_id}")
        self._debug_begin_tts_dump(turn_id)
        return turn_id

    def queued_audio_snapshot(self) -> Dict[str, int | float]:
        with self._assistant_lock:
            speaker_samples = int(self._speaker_samples)
        feed_samples = int(self._feed_audio_buf_samples)
        audio_q_depth = int(self._feed_audio_q_depth)
        motion_q_depth = int(self._feed_motion_q_depth)
        frame_q_depth = int(self._feed_frame_q_depth)
        hop_samples = max(1, int(self.args.hop_ms * 16))
        audio_q_samples = audio_q_depth * hop_samples
        total_samples = speaker_samples + feed_samples + audio_q_samples
        return {
            "speaker_samples": speaker_samples,
            "feed_audio_buf_samples": feed_samples,
            "audio_q_depth": audio_q_depth,
            "audio_q_samples": audio_q_samples,
            "motion_q_depth": motion_q_depth,
            "frame_q_depth": frame_q_depth,
            "total_audio_samples": total_samples,
            "total_audio_ms": total_samples * 1000.0 / 16000.0,
        }

    def clear_client_pipe_backlogs(self) -> int:
        dropped = 0
        for client in list(self.media_clients):
            dropped += int(client.clear_backlog())
        return dropped

    def enqueue_speaker_audio(self, x16: np.ndarray):
        x16 = np.asarray(x16, dtype=np.float32)
        if len(x16) == 0:
            return
        fallback_turn = None
        fallback_generation = None
        debug_turn = None
        with self._assistant_lock:
            if self._state == self.WARMUP_IDLE:
                self._turn_id += 1
                self._state = self.ASSISTANT_ACTIVE
                self._clear_user_audio_locked()
                fallback_turn = self._turn_id
                fallback_generation = self._stream_generation
                self._assistant_turn_started_at = time.monotonic()
                self._assistant_turn_preempt.set()
            debug_turn = self._turn_id
            self._speaker_chunks.append(x16.copy())
            self._speaker_samples += len(x16)
            self._last_tts_audio_ts = time.time()
        if fallback_turn is not None:
            self._broadcast_media_control(
                {
                    "type": "assistant_turn_started",
                    "generation": fallback_generation,
                    "turn_id": fallback_turn,
                }
            )
            self.log(f"[ENGINE STATE] fallback {self.ASSISTANT_ACTIVE} turn={fallback_turn}")
            self._debug_begin_tts_dump(fallback_turn)
        if debug_turn is not None:
            self._debug_append_tts_dump(debug_turn, x16)

    def end_assistant_turn(self):
        with self._assistant_lock:
            if self._state == self.WARMUP_IDLE:
                return
            self._state = self.ASSISTANT_TAIL
            self._interrupt_grace_active = False
            self._tail_samples_remaining = int(
                float(os.getenv("ENGINE_TTS_TAIL_SEC", "0.4")) * 16000
            )
            turn_id = self._turn_id
        self.log(f"[ENGINE STATE] {self.ASSISTANT_TAIL} turn={turn_id}")
        self._debug_write_tts_dump(turn_id)

    def clear_assistant_audio(self) -> int:
        with self._assistant_lock:
            dropped = len(self._speaker_chunks)
            self._speaker_chunks.clear()
            self._speaker_head_offset = 0
            self._speaker_samples = 0
            self._tail_samples_remaining = 0
            self._interrupt_bridge_audio = np.zeros(0, dtype=np.float32)
            self._interrupt_bridge_generation = -1
            self._interrupt_grace_active = False
        return dropped

    def _speaker_prefix_locked(self, n: int) -> np.ndarray:
        pieces = []
        remaining = max(0, int(n))
        for index, chunk in enumerate(self._speaker_chunks):
            if remaining <= 0:
                break
            start = self._speaker_head_offset if index == 0 else 0
            available = max(0, len(chunk) - start)
            take = min(remaining, available)
            if take:
                pieces.append(chunk[start:start + take])
                remaining -= take
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(pieces).astype(np.float32, copy=False)

    @staticmethod
    def _half_cosine_fade_to_zero(
        source: np.ndarray,
        output_samples: int,
    ) -> np.ndarray:
        output_samples = max(1, int(output_samples))
        source = np.asarray(source, dtype=np.float32).reshape(-1)
        take = min(len(source), output_samples)
        out = np.zeros(output_samples, dtype=np.float32)
        if take <= 0:
            return out
        if take == 1:
            envelope = np.ones(1, dtype=np.float32)
        else:
            phase = np.linspace(0.0, np.pi, take, dtype=np.float32)
            envelope = 0.5 * (1.0 + np.cos(phase))
        out[:take] = source[:take] * envelope
        return out

    def interrupt_assistant(self) -> int:
        with self._assistant_lock:
            dropped = len(self._speaker_chunks)
            hop_samples = max(1, int(self.args.hop_ms * 16))
            grace_sec = max(
                0.0,
                float(
                    os.getenv(
                        "ENGINE_INTERRUPT_GRACE_SEC",
                        os.getenv("ENGINE_INTERRUPT_BRIDGE_SEC", "0.40"),
                    )
                ),
            )
            grace_samples = int(math.ceil(grace_sec * 16000 / hop_samples)) * hop_samples
            grace_source = self._speaker_prefix_locked(grace_samples)
            grace_audio = (
                self._half_cosine_fade_to_zero(
                    grace_source,
                    grace_samples,
                )
                if grace_samples > 0
                else np.zeros(0, dtype=np.float32)
            )
            self._speaker_chunks.clear()
            self._speaker_head_offset = 0
            if len(grace_audio) > 0:
                self._speaker_chunks.append(grace_audio)
            self._speaker_samples = len(grace_audio)
            self._tail_samples_remaining = 0
            self._state = self.ASSISTANT_TAIL
            self._interrupt_grace_active = True
            turn_id = self._turn_id
            stream_generation = self._stream_generation
            self._interrupt_bridge_audio = np.zeros(0, dtype=np.float32)
            self._interrupt_bridge_generation = -1
            self._assistant_turn_started_at = 0.0
        grace_rms = float(
            np.sqrt(
                np.mean(
                    grace_audio.astype(np.float32) ** 2
                )
                + 1e-12
            )
        ) if len(grace_audio) else 0.0
        self._broadcast_media_control(
            {
                "type": "assistant_interrupted",
                "generation": stream_generation,
                "turn_id": turn_id,
                "graceful": True,
                "grace_samples": len(grace_audio),
                "grace_sec": len(grace_audio) / 16000.0,
            }
        )
        self.log(
            f"[ENGINE STATE] interrupt -> {self.ASSISTANT_TAIL} "
            f"turn={turn_id} generation={stream_generation} "
            f"grace_samples={len(grace_audio)} "
            f"grace_source_samples={len(grace_source)} "
            f"grace_rms={grace_rms:.6f} "
            "generation_preserved=1 reset=0"
        )
        return dropped

    def _pop_interrupt_bridge(
        self,
        n: int,
        generation: int,
    ) -> Optional[np.ndarray]:
        with self._assistant_lock:
            if self._tts_reset_requested.is_set():
                return None
            if self._interrupt_bridge_generation != generation:
                if self._interrupt_bridge_generation < generation:
                    self._interrupt_bridge_audio = np.zeros(
                        0,
                        dtype=np.float32,
                    )
                    self._interrupt_bridge_generation = -1
                return None
            bridge = self._interrupt_bridge_audio
            self._interrupt_bridge_audio = np.zeros(0, dtype=np.float32)
            self._interrupt_bridge_generation = -1
        if len(bridge) < n:
            bridge = np.pad(bridge, (0, n - len(bridge)))
        elif len(bridge) > n:
            bridge = bridge[:n]
        return np.asarray(bridge, dtype=np.float32)

    def _mark_pipeline_milestone(self, turn_id: int, milestone: str):
        marker_attr = {
            "motion_submit": "_first_motion_submit_turn",
            "rendered_frame": "_first_rendered_frame_turn",
        }.get(milestone)
        if marker_attr is None:
            raise ValueError(f"unknown pipeline milestone: {milestone}")
        with self._assistant_lock:
            if (
                turn_id != self._turn_id
                or self._assistant_turn_started_at <= 0.0
                or getattr(self, marker_attr) == turn_id
            ):
                return
            setattr(self, marker_attr, turn_id)
            elapsed_ms = (
                time.monotonic() - self._assistant_turn_started_at
            ) * 1000.0
        self.log(
            f"[PIPELINE LATENCY] turn={turn_id} milestone={milestone} "
            f"after_engine_pcm_ms={elapsed_ms:.1f}"
        )

    def register_log_client(self, q: asyncio.Queue):
        self.log_clients.add(q)

    def unregister_log_client(self, q: asyncio.Queue):
        self.log_clients.discard(q)

    def _state_snapshot(self):
        with self._assistant_lock:
            return (
                self._state,
                self._turn_id,
                self._stream_generation,
                self._speaker_samples,
                self._tail_samples_remaining,
            )

    def assistant_turn_control_snapshot(self) -> Optional[Dict[str, Any]]:
        """Return the in-flight turn needed to re-arm a replacement MSE epoch."""
        with self._assistant_lock:
            if self._state == self.WARMUP_IDLE:
                return None
            return {
                "type": "assistant_turn_started",
                "generation": self._stream_generation,
                "turn_id": self._turn_id,
            }

    def _mark_assistant_media_pending(self):
        deadline = time.monotonic() + self.assistant_media_drain_sec
        with self._assistant_lock:
            self._assistant_media_pending_until = max(
                self._assistant_media_pending_until,
                deadline,
            )

    def assistant_output_pending(self) -> bool:
        """Return whether an interruption still needs to invalidate local media."""
        now = time.monotonic()
        with self._assistant_lock:
            return (
                self._state != self.WARMUP_IDLE
                or self._speaker_samples > 0
                or self._tail_samples_remaining > 0
                or now < self._assistant_media_pending_until
            )

    def _pop_speaker_samples(self, n: int, pad: bool) -> np.ndarray:
        pieces = []
        need = n
        with self._assistant_lock:
            while need > 0 and self._speaker_chunks:
                head = self._speaker_chunks[0]
                available = len(head) - self._speaker_head_offset
                take = min(need, available)
                start = self._speaker_head_offset
                pieces.append(head[start:start + take])
                self._speaker_head_offset += take
                self._speaker_samples -= take
                need -= take
                if self._speaker_head_offset >= len(head):
                    self._speaker_chunks.popleft()
                    self._speaker_head_offset = 0
        if pieces:
            out = np.concatenate(pieces).astype(np.float32, copy=False)
        else:
            out = np.zeros(0, dtype=np.float32)
        if pad and len(out) < n:
            out = np.pad(out, (0, n - len(out)))
        return out

    @staticmethod
    def _pcm16le_to_float16k(pcm16: bytes) -> np.ndarray:
        if not pcm16:
            return np.zeros(0, dtype=np.float32)
        usable = len(pcm16) - (len(pcm16) % 2)
        if usable <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0

    @staticmethod
    def _load_listener_virtual_audio(
        path_value: str,
        loop_crossfade_samples: int,
    ) -> np.ndarray:
        path = Path(path_value).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f"missing Listener virtual audio: {path}")

        try:
            audio, sample_rate = sf.read(
                str(path),
                dtype="float32",
                always_2d=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"failed to read Listener virtual audio {path}: {exc}"
            ) from exc

        if sample_rate <= 0 or audio.shape[0] == 0:
            raise RuntimeError(f"empty Listener virtual audio: {path}")
        audio = np.mean(audio, axis=1, dtype=np.float32)
        if sample_rate != 16000:
            divisor = math.gcd(int(sample_rate), 16000)
            audio = resample_poly(
                audio,
                16000 // divisor,
                int(sample_rate) // divisor,
            ).astype(np.float32, copy=False)

        audio = np.nan_to_num(
            audio,
            copy=False,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)

        # The verified source WAV contains a short speech region followed by
        # several seconds of zero padding. Trim only leading/trailing silence
        # so the virtual other channel cannot spend most of each loop at 0/0.
        analysis_frame = 320  # 20 ms at 16 kHz
        frame_count = len(audio) // analysis_frame
        if frame_count <= 0:
            raise RuntimeError(f"Listener virtual audio is too short: {path}")
        framed = audio[:frame_count * analysis_frame].reshape(
            frame_count,
            analysis_frame,
        )
        frame_rms = np.sqrt(
            np.mean(framed.astype(np.float32) ** 2, axis=1) + 1e-12
        )
        active_frames = np.flatnonzero(frame_rms >= 0.003)
        if len(active_frames) == 0:
            raise RuntimeError(
                f"Listener virtual audio contains no usable speech: {path}"
            )
        edge_padding_frames = 4  # retain 80 ms of natural speech boundary
        active_start = max(
            0,
            (int(active_frames[0]) - edge_padding_frames) * analysis_frame,
        )
        active_end = min(
            len(audio),
            (int(active_frames[-1]) + 1 + edge_padding_frames) * analysis_frame,
        )
        audio = audio[active_start:active_end]

        crossfade = min(
            max(1, int(loop_crossfade_samples)),
            max(1, len(audio) // 4),
        )
        if len(audio) <= crossfade * 2:
            raise RuntimeError(
                "Listener virtual audio must be longer than two model hops: "
                f"path={path} samples={len(audio)}"
            )
        fade_in = np.linspace(0.0, 1.0, crossfade, dtype=np.float32)
        loop_bridge = (
            audio[-crossfade:] * (1.0 - fade_in)
            + audio[:crossfade] * fade_in
        )
        audio = np.concatenate(
            [audio[crossfade:-crossfade], loop_bridge]
        ).astype(np.float32, copy=False)
        if len(audio) < loop_crossfade_samples:
            raise RuntimeError(
                "Listener virtual audio is shorter than one model hop after "
                f"loop preparation: path={path} samples={len(audio)}"
            )
        return np.ascontiguousarray(audio, dtype=np.float32)

    def _next_virtual_listener_hop(self, n: int) -> np.ndarray:
        audio = self._listener_virtual_audio
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        if len(audio) < n:
            raise RuntimeError(
                "Listener virtual audio is unavailable or shorter than one hop"
            )
        start = self._listener_virtual_cursor
        end = start + n
        if end <= len(audio):
            out = audio[start:end].copy()
        else:
            split = len(audio) - start
            out = np.concatenate([audio[start:], audio[:n - split]])
        self._listener_virtual_cursor = end % len(audio)
        return np.ascontiguousarray(out, dtype=np.float32)

    def _clear_user_audio_locked(self):
        self._user_chunks.clear()
        self._user_head_offset = 0
        self._user_samples = 0
        self._last_user_voice_ts = 0.0
        self._user_last_rms = 0.0

    def _pop_user_samples_locked(self, n: int, pad: bool) -> np.ndarray:
        pieces = []
        need = n
        while need > 0 and self._user_chunks:
            head = self._user_chunks[0]
            available = len(head) - self._user_head_offset
            take = min(need, available)
            start = self._user_head_offset
            pieces.append(head[start:start + take])
            self._user_head_offset += take
            self._user_samples -= take
            need -= take
            if self._user_head_offset >= len(head):
                self._user_chunks.popleft()
                self._user_head_offset = 0
        if pieces:
            out = np.concatenate(pieces).astype(np.float32, copy=False)
        else:
            out = np.zeros(0, dtype=np.float32)
        if pad and len(out) < n:
            out = np.pad(out, (0, n - len(out)))
        return out

    def enqueue_user_audio(self, pcm16: bytes):
        x16 = self._pcm16le_to_float16k(pcm16)
        if len(x16) == 0:
            return
        rms = float(np.sqrt(np.mean(x16.astype(np.float32) ** 2) + 1e-12))
        now = time.time()
        with self._assistant_lock:
            self._user_chunks.append(x16.copy())
            self._user_samples += len(x16)
            self._last_user_audio_ts = now
            self._user_last_rms = rms
            if rms >= self.user_speaking_rms:
                self._last_user_voice_ts = now
            excess = self._user_samples - self.max_user_audio_buf_samples
            if excess > 0:
                self._pop_user_samples_locked(excess, pad=False)

    def _pop_user_hop(
        self,
        n: int,
    ) -> tuple[np.ndarray, bool, float, int, int]:
        with self._assistant_lock:
            # This channel controls the current avatar motion, so stale mic
            # samples are worse than dropped samples. Keep only the freshest
            # model hop after render/backpressure pauses.
            stale = max(0, self._user_samples - n)
            if stale:
                self._pop_user_samples_locked(stale, pad=False)
            available = min(n, self._user_samples)
            out = self._pop_user_samples_locked(n, pad=True)
            remaining = self._user_samples
        hop_rms = float(np.sqrt(np.mean(out.astype(np.float32) ** 2) + 1e-12)) if len(out) else 0.0
        # Voice hold is useful for dialogue turn detection, but it must not
        # suppress virtual Listener conditioning with a padded/quiet mic hop.
        speaking = available > 0 and hop_rms >= self.user_speaking_rms
        return out, speaking, hop_rms, remaining, available

    def _level_user_mic_hop(self, hop: np.ndarray, hop_rms: float) -> np.ndarray:
        target = self._listener_mic_target_rms
        if target <= 0.0 or len(hop) == 0:
            return hop
        # Soft-knee downward leveling only (never amplifies quiet/noise hops):
        # preserves natural prosody while taming 0.15-0.27 bluetooth AGC spikes.
        if hop_rms > target:
            desired_gain = max(0.15, min(1.0, (target / hop_rms) ** 0.75))
        else:
            desired_gain = 1.0
        prev_gain = self._listener_mic_gain
        alpha = 0.65 if desired_gain < prev_gain else 0.25
        next_gain = prev_gain + alpha * (desired_gain - prev_gain)
        self._listener_mic_gain = next_gain
        if prev_gain == 1.0 and next_gain == 1.0:
            return hop
        gain_env = np.linspace(prev_gain, next_gain, len(hop), dtype=np.float32)
        return np.clip(hop * gain_env, -0.95, 0.95).astype(np.float32, copy=False)

    @staticmethod
    def _build_seamless_loop(raw: np.ndarray, crossfade: int) -> np.ndarray:
        xf = max(1, min(int(crossfade), len(raw) // 3))
        w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        bridge = raw[-xf:] * (1.0 - w) + raw[:xf] * w
        return np.ascontiguousarray(
            np.concatenate([raw[xf:-xf], bridge]),
            dtype=np.float32,
        )

    def reset_listener_self_loop(self):
        if self._listener_virtual_path:
            return
        with self._assistant_lock:
            had_loop = len(self._listener_virtual_audio) > 0 or len(self._listener_self_loop_raw) > 0
            self._listener_virtual_audio = np.zeros(0, dtype=np.float32)
            self._listener_virtual_cursor = 0
            self._listener_self_loop_raw = np.zeros(0, dtype=np.float32)
            self._listener_self_loop_locked = False
            self._listener_self_loop_was_speaking = False
            if self._listener_other_source == "self_loop":
                self._listener_other_source = "zero"
        if had_loop:
            self.log("[ENGINE SELF LOOP] reset for next session")

    def _record_self_loop_hop(
        self,
        leveled_hop: np.ndarray,
        user_available: int,
        hop_samples: int,
    ):
        if (
            self._listener_virtual_path
            or self._listener_self_loop_locked
            or self._listener_self_loop_target_samples <= 0
        ):
            return
        if user_available < int(0.8 * hop_samples):
            return
        rms = float(np.sqrt(np.mean(leveled_hop.astype(np.float32) ** 2) + 1e-12))
        if rms < max(self.user_speaking_rms * 1.5, 0.012):
            return
        raw = self._listener_self_loop_raw
        if len(raw) == 0:
            raw = leveled_hop.copy()
        elif self._listener_self_loop_was_speaking:
            raw = np.concatenate([raw, leveled_hop])
        else:
            # Smoothly splice across pauses so the recorded loop stays click-free.
            sf = min(640, len(raw), len(leveled_hop))
            w = np.linspace(0.0, 1.0, sf, dtype=np.float32)
            blended = leveled_hop.copy()
            blended[:sf] = raw[-sf:] * (1.0 - w) + leveled_hop[:sf] * w
            raw = np.concatenate([raw, blended])
        self._listener_self_loop_raw = raw

        if len(raw) >= self._listener_self_loop_target_samples:
            loop_audio = self._build_seamless_loop(
                raw[:self._listener_self_loop_target_samples],
                self._listener_self_loop_xfade,
            )
            self._listener_virtual_audio = loop_audio
            self._listener_virtual_cursor = 0
            self._listener_self_loop_locked = True
            self._listener_self_loop_raw = np.zeros(0, dtype=np.float32)
            loop_rms = float(np.sqrt(np.mean(loop_audio ** 2) + 1e-12))
            self.log(
                f"[ENGINE SELF LOOP] ready samples={len(loop_audio)} "
                f"seconds={len(loop_audio) / 16000.0:.2f} rms={loop_rms:.5f}"
            )
        elif (
            len(self._listener_virtual_audio) == 0
            and self._listener_self_loop_min_samples > 0
            and len(raw) >= self._listener_self_loop_min_samples
        ):
            loop_audio = self._build_seamless_loop(
                raw,
                self._listener_self_loop_xfade,
            )
            self._listener_virtual_audio = loop_audio
            self._listener_virtual_cursor = 0
            loop_rms = float(np.sqrt(np.mean(loop_audio ** 2) + 1e-12))
            self.log(
                f"[ENGINE SELF LOOP] provisional samples={len(loop_audio)} "
                f"seconds={len(loop_audio) / 16000.0:.2f} rms={loop_rms:.5f}"
            )

    def _pop_listener_other_hop(
        self,
        n: int,
    ) -> tuple[np.ndarray, str, float]:
        (
            user_hop,
            user_speaking,
            user_rms,
            _,
            user_available,
        ) = self._pop_user_hop(n)
        has_loop = len(self._listener_virtual_audio) > 0
        loop_source = "virtual" if self._listener_virtual_path else "self_loop"
        loop_mode = "LISTENER_VIRTUAL" if self._listener_virtual_path else "LISTENER_SELF_LOOP"
        loop_hop = self._next_virtual_listener_hop(n) if has_loop else None

        if user_speaking and user_available > 0:
            desired = self._level_user_mic_hop(user_hop, user_rms)
            self._record_self_loop_hop(desired, user_available, n)
            self._listener_self_loop_was_speaking = True
            source = "mic"
            mode = "USER_SPEAKING"
        elif has_loop:
            self._listener_self_loop_was_speaking = False
            self._listener_mic_gain += 0.25 * (1.0 - self._listener_mic_gain)
            desired = loop_hop
            source = loop_source
            mode = loop_mode
        else:
            self._listener_self_loop_was_speaking = False
            self._listener_mic_gain += 0.25 * (1.0 - self._listener_mic_gain)
            desired = np.zeros(n, dtype=np.float32)
            source = "zero"
            mode = "IDLE_NO_USER"

        previous_source = self._listener_other_source
        if previous_source != source:
            fade_count = min(self._listener_transition_samples, n)
            fade_in = np.linspace(0.0, 1.0, fade_count, dtype=np.float32)
            if previous_source in ("virtual", "self_loop") and loop_hop is not None:
                previous = loop_hop
            elif previous_source == "mic" and user_available > 0:
                previous = user_hop * self._listener_mic_gain
            else:
                previous = np.zeros(n, dtype=np.float32)
            desired = desired.copy()
            desired[:fade_count] = (
                previous[:fade_count] * (1.0 - fade_in)
                + desired[:fade_count] * fade_in
            )
            self.log(
                "[ENGINE VIRTUAL OTHER] "
                f"transition={previous_source}->{source} "
                f"fade_ms={fade_count / 16.0:.1f}"
            )
        self._listener_other_source = source
        other_rms = float(
            np.sqrt(np.mean(desired.astype(np.float32) ** 2) + 1e-12)
        )
        return np.ascontiguousarray(desired, dtype=np.float32), mode, other_rms

    def _route_partial_speaker_hop_other(
        self,
        hop_samples: int,
        real_speaker_samples: int,
    ) -> np.ndarray:
        """Switch from self to other at the last real speaker sample."""
        real = max(0, min(int(real_speaker_samples), int(hop_samples)))
        out = np.zeros(hop_samples, dtype=np.float32)
        padding = hop_samples - real
        if padding <= 0:
            return out
        if len(self._listener_virtual_audio) == 0:
            self._listener_other_source = "zero"
            return out
        loop_source = "virtual" if self._listener_virtual_path else "self_loop"
        listener_tail = self._next_virtual_listener_hop(padding)
        if self._listener_other_source != loop_source:
            self.log(
                "[ENGINE VIRTUAL OTHER] "
                f"transition={self._listener_other_source}->{loop_source} "
                "strict_branch_handoff=1"
            )
        self._listener_other_source = loop_source
        out[real:] = listener_tail
        return np.ascontiguousarray(out, dtype=np.float32)

    def _consume_tail_silence(self, n: int) -> np.ndarray:
        with self._assistant_lock:
            take = min(n, self._tail_samples_remaining)
            self._tail_samples_remaining -= take
        return np.zeros(n, dtype=np.float32)

    def _finish_tail_if_ready(self):
        with self._assistant_lock:
            if (
                self._state == self.ASSISTANT_TAIL
                and self._speaker_samples == 0
                and self._tail_samples_remaining == 0
            ):
                self._state = self.WARMUP_IDLE
                self._interrupt_grace_active = False
                turn_id = self._turn_id
            else:
                return
        self.log(f"[ENGINE STATE] {self.WARMUP_IDLE} turn={turn_id}")

    def _drain_any_queue(self, q, max_items: int = 4096) -> int:
        if q is None:
            return 0
        n = 0
        while n < max_items:
            try:
                q.get_nowait()
                n += 1
            except Exception:
                break
        return n

    @staticmethod
    def _queue_size(q) -> int:
        if q is None:
            return 0
        try:
            return max(0, int(q.qsize()))
        except (AttributeError, NotImplementedError, OSError):
            return 0

    @staticmethod
    def _segment_frames_aligned_to_pipe_stride(requested_frames: int) -> tuple[int, int]:
        seg_frames = max(1, int(requested_frames))
        try:
            pipe_stride = max(1, int(os.getenv("PIPE_FRAME_STRIDE", "2")))
        except ValueError:
            pipe_stride = 2
        if pipe_stride > 1 and seg_frames % pipe_stride != 0:
            seg_frames = max(pipe_stride, (seg_frames // pipe_stride) * pipe_stride)
        return seg_frames, pipe_stride

    def _apply_live_reset(
        self,
        audio_buf: np.ndarray,
        audio_frame_meta_buf: list,
        frames_buf: list,
    ):
        dropped_audio = int(len(audio_buf))
        dropped_audio_meta = int(len(audio_frame_meta_buf))
        dropped_frames = int(len(frames_buf))
        audio_buf = np.zeros(0, dtype=np.float32)
        audio_frame_meta_buf.clear()
        frames_buf.clear()

        drained_audio_q = self._drain_any_queue(self.audio_q)
        drained_frame_q = self._drain_any_queue(self.frame_q)
        drained_motion_q = self._drain_any_queue(getattr(self.manager, "motion_q", None))
        _, _, stream_generation, _, _ = self._state_snapshot()
        try:
            self.audio_q.put_nowait(
                {"type": "reset", "generation": stream_generation}
            )
        except Exception as e:
            self.log(f"[ENGINE WARN] worker reset enqueue failed: {repr(e)}")

        reset_client_stream = os.getenv(
            "ENGINE_TTS_STREAM_RESET",
            "0",
        ).lower() in ("1", "true", "yes", "on")
        dropped_clients = 0
        for client in list(self.media_clients):
            try:
                dropped_clients += int(
                    client.advance_generation(stream_generation)
                )
                if reset_client_stream:
                    dropped_clients += int(client.request_stream_reset())
            except Exception:
                pass

        self.log(
            f"[ENGINE LIVE] reset applied dropped_audio_buf={dropped_audio} "
            f"dropped_audio_meta={dropped_audio_meta} "
            f"dropped_frames_buf={dropped_frames} drained_audio_q={drained_audio_q} "
            f"drained_motion_q={drained_motion_q} drained_frame_q={drained_frame_q} "
            f"dropped_client_q={dropped_clients} "
            f"client_stream_reset={int(reset_client_stream)} "
            f"generation={stream_generation}"
        )
        return audio_buf, audio_frame_meta_buf, frames_buf

    def _feed_and_collect_loop(self):
        hop_samples = int(16000 * self.args.hop_ms / 1000)
        if hop_samples <= 0:
            hop_samples = 3200

        requested_seg_frames = max(1, int(self.args.segment_frames))
        seg_frames, pipe_stride = self._segment_frames_aligned_to_pipe_stride(requested_seg_frames)
        seg_samples = seg_frames * 640  # source DyStream grid is 25fps

        feed_idle = os.getenv("ENGINE_FEED_IDLE", "1").lower() not in ("0", "false", "no", "off")
        idle_warmup_segments = max(0, int(os.getenv("ENGINE_IDLE_WARMUP_SEGMENTS", "16")))
        idle_continuous = os.getenv("ENGINE_IDLE_CONTINUOUS", "1").lower() not in ("0", "false", "no", "off")
        idle_visible = os.getenv("ENGINE_IDLE_VISIBLE", "1").lower() not in ("0", "false", "no", "off")
        idle_only_with_client = os.getenv("ENGINE_IDLE_ONLY_WITH_CLIENT", "1").lower() not in ("0", "false", "no", "off")
        idle_compact_segments = max(
            0,
            int(os.getenv("ENGINE_IDLE_COMPACT_SEGMENTS", "40")),
        )
        listener_audio = self.listener_audio_enabled

        audio_buf = np.zeros(0, dtype=np.float32)
        audio_frame_meta_buf = []
        frames_buf = []
        next_feed_time = time.time()
        seg_idx = 0
        idle_segments_sent = 0
        idle_segments_since_compact = 0
        last_drop_log = 0.0
        last_backpressure_log = 0.0
        last_idle_backpressure_log = 0.0
        last_listener_log = 0.0
        last_listener_mode = None

        self.log(
            f"[ENGINE] feed loop started hop_samples={hop_samples} segment_frames={seg_frames} "
            f"requested_segment_frames={requested_seg_frames} pipe_frame_stride={pipe_stride} "
            f"feed_idle={int(feed_idle)} idle_warmup_segments={idle_warmup_segments} "
            f"idle_continuous={int(idle_continuous)} idle_visible={int(idle_visible)} "
            f"idle_compact_segments={idle_compact_segments} "
            f"listener_audio={int(listener_audio)} user_rms={self.user_speaking_rms:.4f} "
            f"max_audio_buf={self.max_audio_buf_samples} "
            f"audio_inflight_high_water={self.audio_inflight_high_water_samples} "
            f"idle_inflight_high_water={self.idle_audio_inflight_high_water_samples} "
            f"idle_inflight_floor={self.idle_audio_inflight_floor_samples} "
            f"idle_queue_max={self.idle_audio_q_max}/"
            f"{self.idle_motion_q_max}/{self.idle_frame_q_max} "
            f"max_frame_buf={self.max_frame_buf_frames}"
        )
        if seg_frames != requested_seg_frames:
            self.log(
                f"[ENGINE AUDIO] adjusted segment_frames {requested_seg_frames}->{seg_frames} "
                f"to avoid padding silence with PIPE_FRAME_STRIDE={pipe_stride}"
            )

        while self.running.is_set():
            now = time.time()

            if self._tts_reset_requested.is_set():
                self._tts_reset_requested.clear()
                (
                    audio_buf,
                    audio_frame_meta_buf,
                    frames_buf,
                ) = self._apply_live_reset(
                    audio_buf,
                    audio_frame_meta_buf,
                    frames_buf,
                )
                next_feed_time = now

            if self._assistant_turn_preempt.is_set() and now < next_feed_time:
                st_p, _, _, spk_p, _ = self._state_snapshot()
                if (
                    st_p == self.ASSISTANT_ACTIVE
                    and spk_p >= hop_samples
                    and len(audio_buf) + hop_samples <= self.audio_inflight_high_water_samples
                ):
                    self._assistant_turn_preempt.clear()
                    next_feed_time = now
                elif st_p != self.ASSISTANT_ACTIVE:
                    self._assistant_turn_preempt.clear()

            if now >= next_feed_time:
                (
                    state,
                    turn_id,
                    stream_generation,
                    speaker_samples,
                    tail_samples,
                ) = self._state_snapshot()
                chunk = None
                media_chunk = None
                chunk_other = None
                idle_candidate = False
                visible = False
                mode = "IDLE_NO_USER"
                assistant_feed_allowed = (
                    len(audio_buf) + hop_samples
                    <= self.audio_inflight_high_water_samples
                )
                idle_audio_q_depth = self._queue_size(self.audio_q)
                idle_motion_q_depth = self._queue_size(
                    getattr(self.manager, "motion_q", None)
                )
                idle_frame_q_depth = self._queue_size(self.frame_q)
                self._feed_audio_buf_samples = len(audio_buf)
                self._feed_audio_q_depth = idle_audio_q_depth
                self._feed_motion_q_depth = idle_motion_q_depth
                self._feed_frame_q_depth = idle_frame_q_depth
                idle_backlog_allowed = (
                    len(audio_buf) + hop_samples
                    <= self.idle_audio_inflight_high_water_samples
                    and idle_audio_q_depth < max(1, self.idle_audio_q_max)
                    and idle_motion_q_depth < max(1, self.idle_motion_q_max)
                    and idle_frame_q_depth < max(1, self.idle_frame_q_max)
                )

                interrupt_bridge = self._pop_interrupt_bridge(
                    hop_samples,
                    stream_generation,
                )
                if interrupt_bridge is not None:
                    chunk = interrupt_bridge
                    media_chunk = np.zeros_like(
                        interrupt_bridge,
                        dtype=np.float32,
                    )
                    if listener_audio:
                        chunk_other, _, _ = self._pop_listener_other_hop(
                            hop_samples,
                        )
                    visible = len(self.media_clients) > 0
                    mode = "INTERRUPT_BRIDGE"
                    idle_segments_since_compact = 0
                    self.log(
                        f"[ENGINE BRIDGE] generation={stream_generation} "
                        f"turn={turn_id} motion_rms="
                        f"{float(np.sqrt(np.mean(chunk ** 2) + 1e-12)):.6f} "
                        "media_rms=0.000000"
                    )
                elif state == self.WARMUP_IDLE:
                    has_client = len(self.media_clients) > 0
                    would_be_visible = bool(idle_visible and has_client)
                    # The first model hop may produce only one frame. Let one
                    # extra hop through before the first complete media segment
                    # so the 200 ms model grid cannot deadlock on the 160 ms
                    # output grid.
                    idle_bootstrap_allowed = (
                        would_be_visible
                        and seg_idx == 0
                        and len(frames_buf) < seg_frames
                    )
                    idle_feed_allowed = (
                        not would_be_visible
                        or idle_bootstrap_allowed
                        or idle_backlog_allowed
                    )
                    should_feed_idle = (
                        idle_segments_sent < idle_warmup_segments
                        or (
                            idle_continuous
                            and (has_client or not idle_only_with_client)
                        )
                    )
                    if feed_idle and should_feed_idle and idle_feed_allowed:
                        if (
                            idle_compact_segments
                            and idle_segments_since_compact >= idle_compact_segments
                        ):
                            try:
                                self.audio_q.put_nowait(
                                    {
                                        "type": "compact",
                                        "generation": stream_generation,
                                    }
                                )
                            except Exception as e:
                                self.log(
                                    f"[ENGINE WARN] idle compact enqueue failed: {repr(e)}"
                                )
                            idle_segments_since_compact = 0
                            self.log(
                                f"[ENGINE IDLE] audio history compact requested "
                                f"turn={turn_id}"
                            )
                        chunk = np.zeros(hop_samples, dtype=np.float32)
                        idle_candidate = True
                        if listener_audio:
                            chunk_other, mode, _ = self._pop_listener_other_hop(
                                hop_samples,
                            )
                        visible = would_be_visible
                        idle_segments_sent += 1
                        idle_segments_since_compact += 1
                    elif (
                        feed_idle
                        and should_feed_idle
                        and not idle_feed_allowed
                        and now - last_idle_backpressure_log > 1.0
                    ):
                        self.log(
                            "[ENGINE IDLE] backpressure "
                            f"audio_inflight={len(audio_buf)} "
                            f"high_water={self.idle_audio_inflight_high_water_samples} "
                            f"queues={idle_audio_q_depth}/"
                            f"{idle_motion_q_depth}/{idle_frame_q_depth}"
                        )
                        last_idle_backpressure_log = now
                elif state == self.ASSISTANT_ACTIVE:
                    idle_segments_since_compact = 0
                    # Do not turn websocket packet jitter into audible zero gaps.
                    # Wait until a complete model hop is available.
                    if speaker_samples >= hop_samples and assistant_feed_allowed:
                        chunk = self._pop_speaker_samples(hop_samples, pad=False)
                        if listener_audio:
                            self._listener_other_source = "zero"
                        visible = True
                        mode = "ASSISTANT_ACTIVE"
                elif state == self.ASSISTANT_TAIL:
                    idle_segments_since_compact = 0
                    with self._assistant_lock:
                        interrupt_grace_active = self._interrupt_grace_active
                    if speaker_samples >= hop_samples and assistant_feed_allowed:
                        chunk = self._pop_speaker_samples(hop_samples, pad=False)
                        if listener_audio:
                            if interrupt_grace_active:
                                chunk_other, _, _ = self._pop_listener_other_hop(
                                    hop_samples,
                                )
                            else:
                                self._listener_other_source = "zero"
                        visible = True
                        mode = (
                            "ASSISTANT_INTERRUPT_TAIL"
                            if interrupt_grace_active
                            else "ASSISTANT_TAIL"
                        )
                    elif speaker_samples > 0 and assistant_feed_allowed:
                        real_speaker_samples = min(speaker_samples, hop_samples)
                        chunk = self._pop_speaker_samples(hop_samples, pad=True)
                        if listener_audio:
                            if interrupt_grace_active:
                                chunk_other, _, _ = self._pop_listener_other_hop(
                                    hop_samples,
                                )
                            else:
                                chunk_other = self._route_partial_speaker_hop_other(
                                    hop_samples,
                                    real_speaker_samples,
                                )
                                self.log(
                                    "[ENGINE LISTENER] "
                                    "transition=speaker->listener "
                                    f"speaker_samples={real_speaker_samples} "
                                    "padding_samples="
                                    f"{hop_samples - real_speaker_samples} "
                                    "strict_branch_handoff=1"
                                )
                        visible = True
                        mode = (
                            "ASSISTANT_INTERRUPT_TAIL"
                            if interrupt_grace_active
                            else "ASSISTANT_TAIL"
                        )
                    elif tail_samples > 0 and assistant_feed_allowed:
                        chunk = self._consume_tail_silence(hop_samples)
                        if listener_audio:
                            chunk_other, _, _ = self._pop_listener_other_hop(
                                hop_samples,
                            )
                        visible = True
                        mode = "ASSISTANT_TAIL"
                    else:
                        self._finish_tail_if_ready()

                if (
                    state in (self.ASSISTANT_ACTIVE, self.ASSISTANT_TAIL)
                    and not assistant_feed_allowed
                    and now - last_backpressure_log > 1.0
                ):
                    self.log(
                        "[ENGINE LIVE] render backpressure "
                        f"audio_inflight={len(audio_buf)} "
                        f"high_water={self.audio_inflight_high_water_samples} "
                        f"speaker_pending={speaker_samples}"
                    )
                    last_backpressure_log = now

                if chunk is not None:
                    if media_chunk is None:
                        media_chunk = chunk
                    if chunk_other is None:
                        chunk_other = np.zeros_like(chunk, dtype=np.float32)
                    elif len(chunk_other) != len(chunk):
                        if len(chunk_other) < len(chunk):
                            chunk_other = np.pad(chunk_other, (0, len(chunk) - len(chunk_other)))
                        else:
                            chunk_other = chunk_other[:len(chunk)]
                    chunk_other = np.ascontiguousarray(
                        chunk_other,
                        dtype=np.float32,
                    )
                    if listener_audio and (mode != last_listener_mode or now - last_listener_log > 2.0):
                        self_rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2) + 1e-12))
                        other_rms = float(np.sqrt(np.mean(chunk_other.astype(np.float32) ** 2) + 1e-12))
                        self.log(
                            f"[ENGINE LISTENER] mode={mode} "
                            f"self_rms={self_rms:.5f} other_rms={other_rms:.5f} "
                            f"other_source={self._listener_other_source}"
                        )
                        last_listener_mode = mode
                        last_listener_log = now
                    item = {
                        "type": "audio",
                        "samples": chunk,
                        "samples_other": chunk_other,
                        "mode": mode,
                        "turn_id": turn_id,
                        "generation": stream_generation,
                        "visible": visible,
                    }
                    queued = False
                    stale_idle = False
                    put_error = None
                    if idle_candidate:
                        # Serialize the final idle revalidation and enqueue
                        # with begin_assistant_turn(). This prevents a stale
                        # 200 ms Listener hop from landing ahead of first TTS.
                        with self._assistant_lock:
                            stale_idle = not (
                                self._state == self.WARMUP_IDLE
                                and self._turn_id == turn_id
                                and self._stream_generation == stream_generation
                            )
                            if not stale_idle:
                                try:
                                    self.audio_q.put_nowait(item)
                                    queued = True
                                except Exception as e:
                                    put_error = e
                    else:
                        try:
                            self.audio_q.put_nowait(item)
                            queued = True
                        except Exception as e:
                            put_error = e
                    if put_error is not None and visible:
                        self.log(
                            f"[ENGINE WARN] audio_q put failed: {repr(put_error)}"
                        )
                    if stale_idle:
                        idle_segments_sent = max(0, idle_segments_sent - 1)
                        idle_segments_since_compact = max(
                            0,
                            idle_segments_since_compact - 1,
                        )
                        self.log(
                            "[ENGINE IDLE] stale hop skipped before assistant "
                            f"snapshot_turn={turn_id} "
                            f"snapshot_generation={stream_generation}"
                        )
                    if visible and queued:
                        audio_buf = np.concatenate(
                            [audio_buf, media_chunk]
                        ).astype(np.float32)
                        source_audio_frames = int(
                            np.ceil(len(media_chunk) / 640.0)
                        )
                        audio_frame_meta_buf.extend(
                            {
                                "generation": stream_generation,
                                "turn_id": turn_id,
                                "mode": mode,
                            }
                            for _ in range(source_audio_frames)
                        )
                    if queued and mode.startswith("ASSISTANT"):
                        self._mark_assistant_media_pending()
                        self._mark_pipeline_milestone(
                            turn_id,
                            "motion_submit",
                        )

                    next_feed_time += self.args.hop_ms / 1000.0
                    if next_feed_time < now - 0.2:
                        next_feed_time = now
                else:
                    next_feed_time = now + 0.005

            got_frames = []
            while True:
                try:
                    item = self.frame_q.get_nowait()
                except queue.Empty:
                    break
                except Exception:
                    break
                frame_generation = item.get("generation", -1) if isinstance(item, dict) else -1
                frame_visible = bool(item.get("visible", False)) if isinstance(item, dict) else False
                frame_mode = str(item.get("mode", "")) if isinstance(item, dict) else ""
                frame_turn_id = int(item.get("turn_id", -1)) if isinstance(item, dict) else -1
                frame = omni.extract_frame(item)
                _, _, current_generation, _, _ = self._state_snapshot()
                if frame is not None:
                    self.latest_frame = frame
                    self.latest_frame_seq += 1
                    self.latest_frame_at = time.monotonic()
                    if (
                        frame_visible
                        and frame_generation == current_generation
                    ):
                        self.latest_visible_frame_seq += 1
                        self.latest_visible_frame_at = time.monotonic()
                        got_frames.append(frame)
                        if frame_mode.startswith("ASSISTANT"):
                            self._capture_assistant_frame(
                                frame_generation,
                                frame_turn_id,
                                frame,
                            )
                            self._mark_assistant_media_pending()
                            self._mark_pipeline_milestone(
                                frame_turn_id,
                                "rendered_frame",
                            )
                        else:
                            self._finish_assistant_frame_capture(
                                "assistant-media-ended"
                            )
            if got_frames:
                frames_buf.extend(got_frames)

            if (
                len(frames_buf) > self.max_frame_buf_frames
                or len(audio_buf) > self.max_audio_buf_samples
            ):
                dropped_frames = len(frames_buf)
                dropped_audio = len(audio_buf)
                frames_buf.clear()
                audio_buf = np.zeros(0, dtype=np.float32)
                audio_frame_meta_buf.clear()
                for client in list(self.media_clients):
                    client.request_stream_reset()
                if now - last_drop_log > 1.0:
                    self.log(
                        f"[ENGINE LIVE] visible backlog reset frames={dropped_frames} "
                        f"audio_samples={dropped_audio}"
                    )
                    last_drop_log = now

            while len(frames_buf) >= seg_frames and len(audio_buf) >= seg_samples:
                seg_f = np.stack(frames_buf[:seg_frames], axis=0).astype(np.uint8)
                seg_a = audio_buf[:seg_samples].astype(np.float32)
                seg_meta = list(audio_frame_meta_buf[:seg_frames])
                del frames_buf[:seg_frames]
                audio_buf = audio_buf[seg_samples:]
                del audio_frame_meta_buf[:seg_frames]

                clients = list(self.media_clients)
                segment_generation = (
                    int(seg_meta[0].get("generation", stream_generation))
                    if seg_meta
                    else stream_generation
                )
                for client in clients:
                    client.push_segment(
                        seg_f,
                        seg_a,
                        generation=segment_generation,
                        audio_frame_meta=seg_meta,
                    )

                seg_idx += 1
                if seg_idx <= 3 or seg_idx % 25 == 0:
                    self.log(
                        f"[ENGINE] produced raw segment={seg_idx} clients={len(clients)} "
                        f"frames_buf={len(frames_buf)} audio_buf={len(audio_buf)} "
                        f"audio_meta_buf={len(audio_frame_meta_buf)} "
                        f"generation={segment_generation}"
                    )

            time.sleep(0.005)

    def shutdown(self):
        self.running.clear()
        self.feed_thread.join(timeout=2)
        for client in list(self.media_clients):
            self.unregister_media_client(client)
        self.manager.stop()
        self.audio_q = self.frame_q = None

    def health_snapshot(self):
        (
            state,
            turn_id,
            stream_generation,
            speaker_samples,
            tail_samples,
        ) = self._state_snapshot()
        workers = self.manager.health()
        frame_ready = self.latest_frame is not None
        now = time.monotonic()
        latest_frame_age_sec = (
            max(0.0, now - self.latest_frame_at)
            if self.latest_frame_at > 0.0
            else None
        )
        latest_visible_frame_age_sec = (
            max(0.0, now - self.latest_visible_frame_at)
            if self.latest_visible_frame_at > 0.0
            else None
        )
        healthy = (
            self.feed_thread.is_alive()
            and workers["motion_alive"]
            and workers["render_alive"]
            and frame_ready
        )
        return {
            "status": "ok" if healthy else "degraded",
            "engine_version": ENGINE_VERSION,
            "launch_ready": healthy,
            "feed_thread_alive": self.feed_thread.is_alive(),
            "frame_ready": frame_ready,
            "latest_frame_seq": self.latest_frame_seq,
            "latest_frame_age_sec": latest_frame_age_sec,
            "latest_visible_frame_seq": self.latest_visible_frame_seq,
            "latest_visible_frame_age_sec": latest_visible_frame_age_sec,
            "state": state,
            "turn_id": turn_id,
            "stream_generation": stream_generation,
            "speaker_samples": speaker_samples,
            "tail_samples": tail_samples,
            "queued_audio": self.queued_audio_snapshot(),
            "user_samples": self._user_samples,
            "listener_audio_enabled": self.listener_audio_enabled,
            "listener_virtual_samples": len(self._listener_virtual_audio),
            "listener_other_source": self._listener_other_source,
            "media_clients": len(self.media_clients),
            "workers": workers,
            "time": time.time(),
        }
