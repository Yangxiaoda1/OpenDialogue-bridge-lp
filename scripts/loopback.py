"""Local WebRTC smoke test. Run against an isolated server with a loopback GPT endpoint."""

import argparse
import asyncio
import base64
import json
import subprocess
from pathlib import Path

import aiohttp
import numpy as np
import websockets
from aiortc import (
    AudioStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError


async def run(port, mock_port, sample):
    base = f"http://127.0.0.1:{port}"
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(sample.resolve()),
            "-t",
            "6",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-f",
            "s16le",
            "-",
        ]
    )
    if len(pcm) < 96000:
        raise ValueError("Use at least two seconds of clear speech")
    mic = np.frombuffer(pcm, dtype="<i2")[::3].copy()
    pcm = (pcm * 4)[: 24000 * 2 * 5]
    local = asyncio.Event()
    second = asyncio.Event()
    interrupted = asyncio.Event()
    stats = dict(mic=0, uplink=0, audio=0, video=0, voiced=0, changes=0)

    class Microphone(AudioStreamTrack):
        async def recv(self):
            frame = await super().recv()
            pos = stats["mic"] - (12800 if second.is_set() else 0)
            if local.is_set() and pos < min(len(mic), 12800):
                values = np.zeros(frame.samples, dtype="<i2")
                part = mic[pos : pos + frame.samples]
                values[: len(part)] = part
                frame.planes[0].update(values.tobytes())
                stats["mic"] += frame.samples
            return frame

    async def reply(ws, again=False):
        if again:
            for _ in range(36):
                await ws.send(
                    json.dumps(
                        dict(
                            type="session.output_audio.delta",
                            delta=base64.b64encode(bytes(1920)).decode(),
                        )
                    )
                )
                await asyncio.sleep(0.04)
        for i in range(0, len(pcm), 1920):
            if interrupted.is_set() and not again:
                return
            await ws.send(
                json.dumps(
                    dict(
                        type="session.output_audio.delta",
                        delta=base64.b64encode(pcm[i : i + 1920]).decode(),
                    )
                )
            )
            await asyncio.sleep(0.04)

    async def endpoint(ws):
        assert ws.request.path == "/v1/live/sessions"
        start = json.loads(await ws.recv())
        assert start["type"] == "session.start"
        assert start["session"]["audio"]["format"]["rate"] == 24000
        await ws.send(
            json.dumps(dict(type="session.started", session=dict(id="loopback")))
        )
        local.set()
        task = None
        try:
            async for msg in ws:
                event = json.loads(msg)
                if event["type"] == "session.input_audio.append":
                    samples = np.frombuffer(
                        base64.b64decode(event["audio"]), dtype="<i2"
                    )
                    if np.max(np.abs(samples)) > 200:
                        stats["uplink"] += 1
                    if stats["mic"] >= 12800 and task is None:
                        task = asyncio.create_task(reply(ws))
                elif event["type"] == "session.instructions.append":
                    if not interrupted.is_set():
                        interrupted.set()
                        second.set()
                        await task
                        task = asyncio.create_task(reply(ws, again=True))
        finally:
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def consume(track):
        prev = None
        try:
            while True:
                frame = await track.recv()
                stats[track.kind] += 1
                if track.kind == "video":
                    rgb = frame.to_ndarray(format="rgb24")
                    assert rgb.shape == (512, 512, 3)
                    if prev is not None and not np.array_equal(prev, rgb):
                        stats["changes"] += 1
                    prev = rgb
                elif np.max(np.abs(frame.to_ndarray())) > 200:
                    stats["voiced"] += 1
        except MediaStreamError:
            pass

    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    tasks = []

    @pc.on("track")
    def on_track(track):
        tasks.append(asyncio.create_task(consume(track)))

    pc.addTrack(Microphone())
    pc.addTransceiver("video", direction="recvonly")
    pc.createDataChannel("events")
    async with websockets.serve(
        endpoint, "127.0.0.1", mock_port
    ), aiohttp.ClientSession(base_url=base) as client:
        try:
            health = await (await client.get("/health")).json()
            assert health["status"] == "ok" and health["loopback"]
            await pc.setLocalDescription(await pc.createOffer())
            resp = await client.post("/api/offer", json=vars(pc.localDescription))
            body = await resp.json()
            assert resp.ok and local.is_set(), body.get("detail", "Expected local mock")
            await pc.setRemoteDescription(RTCSessionDescription(**body))
            for _ in range(120):
                await asyncio.sleep(0.1)
                if stats["voiced"] > 30 and stats["changes"] > 15:
                    break
            health = await (await client.get("/health")).json()
            print(
                health["renderer"], health["rgla"], health["turn_id"], stats, flush=True
            )
            assert health["dialog_session"]["ready"] and health["turn_id"] >= 1
            assert (
                stats["voiced"] > 30 and stats["changes"] > 15 and stats["uplink"] > 0
            )
            before = stats["video"]
            resp = await client.post("/api/interrupt")
            assert resp.ok
            print("interrupt", await resp.json())
            await asyncio.wait_for(interrupted.wait(), 3)
            await asyncio.sleep(1.2)
            silence = stats["voiced"]
            for _ in range(100):
                await asyncio.sleep(0.1)
                if stats["voiced"] >= silence + 30:
                    break
            state = await (await client.get("/health")).json()
            counters = state["dialog_session"]["metrics"]["counters"]
            print(
                "turns",
                counters["turns_started"],
                "interrupts",
                counters["bargein_manual_count"],
            )
            assert (
                counters["turns_started"] >= 2 and counters["bargein_manual_count"] == 1
            )
            assert stats["video"] > before + 25 and stats["voiced"] >= silence + 30
            assert stats["mic"] == 25600
            print("PASS", stats)
        finally:
            await pc.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--mock-port", type=int, default=18171)
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(run(args.port, args.mock_port, args.sample), 40))
