"""Launch one integrated OpenDialogue real-time pipeline from this checkout."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
HOST = ROOT / "dialogue"
MODES = {
    "1": "GPT-Live + DyStream/LIA",
    "2": "GPT-Live + DyStream + Bridge/LivePortrait",
    "3": "Paraformer + Silero + LLM + VoxCPM2 + DyStream",
}


def settings(mode, listener=None):
    bridge = mode == "2"
    if mode not in MODES:
        raise ValueError("Unknown mode")
    if listener is None:
        listener = mode != "1"
    return {
        "OPENVA_MODE": mode,
        "OPENVA_BRIDGE_LP": str(int(bridge)),
        "OPENVA_RGLA": str(int(listener)),
        "DYSTREAM_FOLD_EMA": "1",
        "DYSTREAM_SINGLE_GPU": "1",
        "ENGINE_LISTENER_AUDIO": "1",
        "DYSTREAM_LISTENING_FACE_CONTROL": "0",
        "DYSTREAM_LISTENING_CONTROLLER": "0",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="2",
        help=" | ".join(k + " " + v for k, v in MODES.items()),
    )
    parser.add_argument(
        "--image", type=Path, help="Reference portrait, overrides DYSTREAM_REF_IMAGE"
    )
    parser.add_argument(
        "--listener",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="RGLA (default on for modes 2 and 3)",
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate assets and imports, without making a dialogue request",
    )
    args = parser.parse_args()
    config = settings(args.mode, args.listener)
    cascade = args.mode == "3"
    sys.path.insert(0, str(HOST))
    from dotenv import load_dotenv

    load_dotenv(args.env, override=False)
    os.environ.update(config)
    if cascade:
        from cascade_runtime import configure, validate

        try:
            configure(os.environ, ROOT.parent / "hf")
            validate(os.environ, args.check)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        os.environ.pop("OPENVA_HD_LIA_CKPT", None)
    for name, value in dict(
        WEBRTC_H264_ENCODER="libx264",
        WEBRTC_UDP_RELAY_URL="",
        GPT_LIVE_METRICS_PATH="",
        PIPE_FRAME_STRIDE="1",
        TURN_FRAME_CAPTURE="0",
        HOP_MS="200",
        FEATURE_LAG_FRAMES="1",
        DENOISING_STEPS="1",
        ENGINE_LISTENER_MIC_TARGET_RMS="0.05",
        DYSTREAM_AUDIO_HISTORY_MAX_SEC="16",
        WEBRTC_AUDIO_SYNC_DELAY_MS="80",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    ).items():
        os.environ.setdefault(name, value)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(HOST)]
        + ([os.environ["PYTHONPATH"]] if os.getenv("PYTHONPATH") else [])
    )
    image = (
        Path(args.image or os.getenv("DYSTREAM_REF_IMAGE", "")).expanduser().resolve()
    )
    if not image.is_file():
        parser.error("Provide --image portrait.jpg or DYSTREAM_REF_IMAGE")
    from PIL import Image

    with Image.open(image) as f:
        f.verify()
    os.environ["DYSTREAM_REF_IMAGE"] = str(image)
    for name in (
        "RGLA_CKPT",
        "BRIDGE_CKPT",
        "LP_WEIGHTS",
        "GPT_LIVE_VC_ROOT",
        "GPT_LIVE_VC_SPK_EMB_PATH",
    ):
        if os.getenv(name):
            os.environ[name] = str(Path(os.environ[name]).expanduser().resolve())
    key_name = "PIPECAT_LLM_API_KEY" if cascade else "GPT_LIVE_API_KEY"
    key = bool(os.getenv(key_name, "").strip())
    if not cascade:
        key = key or bool(os.getenv("OPENAI_API_KEY", "").strip())
    if not args.check and not key:
        parser.error(f"Set {key_name} in .env")
    import subprocess

    for name in (
        "tools/visualization_0416/configs/audio_head_animator.yaml",
        "tools/visualization_0416/configs/head_animator_best_0506.yaml",
        "tools/visualization_0416/utils/face_landmarker.task",
        "configs/motion_gen/sample.yaml",
        "static/gptlive_webrtc.html",
    ):
        if not (HOST / name).is_file():
            parser.error(
                f"Missing bundled asset: {name}. Restore the dialogue directory."
            )
    if subprocess.run(
        [sys.executable, str(HOST / "scripts/setup_weights.py"), "verify"]
    ).returncode:
        parser.error("Run python dialogue/scripts/setup_weights.py download")
    import torch

    if not torch.cuda.is_available():
        parser.error("The real-time runtime requires CUDA")
    for name in ("MOTION_GPU", "RENDER_GPU"):
        if not 0 <= int(os.getenv(name, "0")) < torch.cuda.device_count():
            parser.error(f"Invalid {name} for CUDA_VISIBLE_DEVICES")
    from bridge_lp.weights import (
        paths,
        check,
        BRIDGE_SHA,
        WEIGHT_SHA,
        listener_path,
        LISTENER_SHA,
    )

    if config["OPENVA_BRIDGE_LP"] == "1":
        ck, folder = paths()
        check(ck, BRIDGE_SHA)
        for name, digest in WEIGHT_SHA.items():
            check(folder / name, digest)
    if config["OPENVA_RGLA"] == "1":
        check(listener_path(), LISTENER_SHA)
    port = args.port if args.port is not None else int(os.getenv("PORT", "7862"))
    if not 1 <= port <= 65535:
        parser.error("Invalid port")
    print(MODES[args.mode], "RGLA", config["OPENVA_RGLA"], flush=True)
    os.chdir(HOST)
    if args.check:
        import gptlive_webrtc_server

        if cascade:
            import pipecat_dystream.mse_session
            import pipecat_dystream.custom_cascade
            import funasr
            from cascade_runtime import tts_environment

            if os.environ["OPENVA_START_TTS"] == "1":
                subprocess.run(
                    [
                        os.getenv("VOXCPM_PYTHON") or sys.executable,
                        "-c",
                        "from voxcpm import VoxCPM",
                    ],
                    env=tts_environment(),
                    check=True,
                )
            if os.getenv("OPENVA_HD_LIA_CKPT"):
                from hd_lia import generator_state

                generator_state(os.environ["OPENVA_HD_LIA_CKPT"])
        else:
            from pipecat_dystream.gpt_live.speech_gate import build_silero_scorer

            build_silero_scorer()
        print(
            "CUDA, assets and imports OK.",
            key_name,
            "configured" if key else "absent",
            "(no network test)",
        )
        return
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-u",
            str(HOST / "gptlive_webrtc_server.py"),
            "--host",
            args.host,
            "--port",
            str(port),
        ],
    )


if __name__ == "__main__":
    main()
