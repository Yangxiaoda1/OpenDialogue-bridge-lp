"""Mode 3 configuration, local VoxCPM2 service and one Pipecat session per call."""

import asyncio
import os
from pathlib import Path
import sys
import socket
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def configure(env, assets):
    """Resolve paths before the launcher changes to dialogue/."""
    from dotenv import dotenv_values

    preset = dotenv_values(ROOT / "configs/infra_20786.env.example")
    for key, value in preset.items():
        if key != "PIPECAT_LLM_ENABLE_THINKING":
            env.setdefault(key, value)
    if "dashscope.aliyuncs.com" in env.get("PIPECAT_LLM_BASE_URL", ""):
        env.setdefault("PIPECAT_LLM_ENABLE_THINKING", "false")
    env.update(
        PIPECAT_MSE_DIALOG_MODE="custom_cascade",
        PIPECAT_ASR_DEVICE="cpu",
        PIPECAT_TTS_MODEL="VoxCPM2",
        ENGINE_LISTENER_AUDIO="1",
    )
    env.setdefault("PIPECAT_ASR_MODEL", str(assets / "paraformer-zh-streaming"))
    env.setdefault("PIPECAT_ASR_HUB", "ms")
    env.setdefault("VOXCPM2_MODEL_PATH", str(assets / "VoxCPM2"))
    env.setdefault("VOXCPM2_OFFICIAL_OPTIMIZE", "0")
    env.setdefault("PIPECAT_STARTUP_TIMEOUT_SEC", "240")
    for key in (
        "PIPECAT_ASR_MODEL",
        "VOXCPM2_MODEL_PATH",
        "VOXCPM2_PROMPT_WAV",
        "VOXCPM2_OFFICIAL_SOURCE",
        "OPENVA_HD_LIA_CKPT",
        "VOXCPM_PYTHON",
    ):
        if env.get(key):
            env[key] = str(Path(env[key]).expanduser().resolve())
    if not env.get("PIPECAT_TTS_BRIDGE_URI"):
        port = int(env.get("VOXCPM2_BRIDGE_PORT", "8770"))
        if not 1 <= port <= 65535:
            raise ValueError("Invalid VOXCPM2_BRIDGE_PORT")
        env["PIPECAT_TTS_BRIDGE_URI"] = f"ws://127.0.0.1:{port}"
        env["VOXCPM2_BACKEND"] = "official_prompt_cache"
        env["OPENVA_START_TTS"] = "1"
    else:
        env["OPENVA_START_TTS"] = "0"
    env.setdefault("PIPECAT_TTS_VOICE", "cloned")
    env.setdefault("VOXCPM2_OFFICIAL_DEVICE", "cuda:" + env.get("MOTION_GPU", "0"))


def validate(env, check_only):
    for key, files in (
        ("PIPECAT_ASR_MODEL", ["config.yaml", "model.pt", "am.mvn", "tokens.json"]),
        (
            "VOXCPM2_MODEL_PATH",
            ["model.safetensors", "config.json", "audiovae.pth", "tokenizer.json"],
        ),
    ):
        if key == "VOXCPM2_MODEL_PATH" and env["OPENVA_START_TTS"] == "0":
            continue
        for name in files:
            path = Path(env[key]) / name
            if not path.is_file():
                raise ValueError(
                    f"Missing {path}. Run python dialogue/scripts/setup_cascade.py"
                )
    if env["OPENVA_START_TTS"] == "1":
        if not Path(env.get("VOXCPM2_PROMPT_WAV", "")).is_file():
            raise ValueError(
                "Set VOXCPM2_PROMPT_WAV to an authorized voice reference WAV"
            )
        if env.get("VOXCPM_PYTHON") and not Path(env["VOXCPM_PYTHON"]).is_file():
            raise ValueError("Invalid VOXCPM_PYTHON")
    if env.get("OPENVA_HD_LIA_CKPT") and not Path(env["OPENVA_HD_LIA_CKPT"]).is_file():
        raise ValueError("Invalid OPENVA_HD_LIA_CKPT")
    base = urlsplit(env.get("PIPECAT_LLM_BASE_URL", ""))
    if not check_only and (not base.hostname or base.scheme not in ("http", "https")):
        raise ValueError(
            "Set PIPECAT_LLM_BASE_URL to the OpenAI-compatible endpoint including /v1"
        )
    if not check_only and not env.get("PIPECAT_LLM_MODEL", "").strip():
        raise ValueError("Set PIPECAT_LLM_MODEL")


def tts_environment():
    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "GPT_LIVE_API_KEY", "PIPECAT_LLM_API_KEY"):
        env.pop(name, None)
    if env.get("VOXCPM_PYTHON"):
        env["PYTHONPATH"] = str(ROOT)
    return env


class CascadeRuntime:
    def __init__(self):
        self.tts = None
        self.provider = None

    async def start(self):
        if os.environ["OPENVA_START_TTS"] == "1":
            port = int(os.environ.get("VOXCPM2_BRIDGE_PORT", "8770"))
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError as exc:
                    raise RuntimeError(f"VoxCPM2 port {port} is already occupied") from exc
            self.tts = await asyncio.create_subprocess_exec(
                os.getenv("VOXCPM_PYTHON") or sys.executable,
                "-m",
                "voice_service.voxcpm2_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                cwd=ROOT,
                env=tts_environment(),
            )
        from pipecat_dystream.funasr_streaming import FunASRAutoModelProvider

        self.provider = await asyncio.to_thread(
            FunASRAutoModelProvider,
            model=os.environ["PIPECAT_ASR_MODEL"],
            device="cpu",
            hub=os.environ["PIPECAT_ASR_HUB"],
        )
        from pipecat_dystream import custom_cascade, mse_session  # Check imports before serving.

        if self.tts is not None:
            from websockets.asyncio.client import connect

            async with asyncio.timeout(
                float(os.environ["PIPECAT_STARTUP_TIMEOUT_SEC"])
            ):
                while True:
                    if self.tts.returncode is not None:
                        raise RuntimeError(
                            "Local VoxCPM2 failed to start. See the TTS log above."
                        )
                    try:
                        async with connect(
                            os.environ["PIPECAT_TTS_BRIDGE_URI"], open_timeout=2
                        ):
                            break
                    except (OSError, TimeoutError):
                        await asyncio.sleep(0.5)

    async def close(self):
        if self.tts is None or self.tts.returncode is not None:
            return
        try:
            self.tts.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(self.tts.wait(), 10)
        except TimeoutError:
            self.tts.kill()
            await self.tts.wait()

    def session(self, engine):
        from pipecat_dystream.mse_session import PipecatMSESession

        return PipecatMSESession(engine, engine.log, stt_provider=self.provider)
