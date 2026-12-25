"""Render a portrait and a speech recording as a 25 fps MP4, without a GPT session."""

import argparse
import os
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
import torch

from .host import load_host
from .renderer import BridgeLPRenderer


def read_audio(path):
    data = sp.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    wav = np.frombuffer(data, dtype="<f4")
    if not wav.size or not np.isfinite(wav).all():
        raise ValueError("Expected a non-empty, finite audio stream")
    return wav


@torch.no_grad()
def predict(app, anchor, samples, steps=10):
    model = app._dystream_model
    model.cfg_audio, model.cfg_audio_other, model.cfg_anchor, model.cfg_all = (
        0.5,
        0.5,
        0.0,
        1.0,
    )
    if (model.cfg.pose_fps, model.cfg.audio_fps) != (25, 16000):
        raise ValueError("DyStream must run at 25 fps with 16 kHz input")
    n = (len(samples) + 639) // 640
    h = model.inpainting_length
    length = n + model.cfg.cbh_window_length - 1
    if h >= model.cfg.cbh_window_length:
        raise ValueError("Invalid DyStream history length")
    wave = np.zeros(length * 640, np.float32)
    wave[h * 640 : h * 640 + len(samples)] = samples
    wave = torch.from_numpy(wave).to(app.DEVICE)[None]
    ref = torch.as_tensor(anchor, dtype=torch.float32, device=wave.device).reshape(
        1, 1, 512
    )
    seq = ref.repeat(1, length, 1)
    fn = model.inference_cuda_graph if wave.is_cuda else model.inference
    motion = fn(
        wave,
        audio_other=torch.zeros_like(wave),
        init_motion=seq,
        cond_motion=seq,
        anchor_motion=ref,
        noise_scheduler=app._noise_scheduler,
        num_inference_steps=steps,
    )[:, h:].float()
    if motion.shape != (1, n, 512) or not motion.isfinite().all():
        raise RuntimeError(f"Invalid motion {motion.shape}, expected [1,{n},512]")
    return motion


def encode(renderer, motion, audio, output, chunk):
    output.parent.mkdir(parents=True, exist_ok=True)
    n = motion.shape[1]
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / "video.mp4"
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "512x512",
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            "apad",
            "-t",
            str(n / 25),
            "-c:a",
            "aac",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "14",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        with sp.Popen(cmd, stdin=sp.PIPE) as writer:
            for part in motion.split(chunk, dim=1):
                frames = renderer.render(part)
                if (
                    frames.shape != (part.shape[1], 512, 512, 3)
                    or frames.dtype != np.uint8
                ):
                    raise RuntimeError("Unexpected renderer output")
                writer.stdin.write(frames.tobytes())
        if writer.returncode:
            raise sp.CalledProcessError(writer.returncode, cmd)
        tmp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host",
        default=os.getenv("DYSTREAM_ROOT")
        or str(Path(__file__).resolve().parents[1] / "dialogue"),
        help="GPT-Live checkout",
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cropped", action="store_true", help="Use an aligned 512x512 crop directly"
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Treat the audio as the other speaker (CUDA)",
    )
    parser.add_argument(
        "--no-rgla", action="store_true", help="Run --listen without the adapter"
    )
    parser.add_argument(
        "--steps", type=int, help="Defaults to 10 for speech and 1 for listening"
    )
    parser.add_argument("--chunk", type=int, default=5)
    parser.add_argument(
        "--trained", type=Path, help="Use a local Joint checkpoint from training.joint"
    )
    args = parser.parse_args()
    if args.no_rgla and not args.listen:
        parser.error("--no-rgla requires --listen")
    if args.steps is None:
        args.steps = 1 if args.listen else 10
    if not args.host or min(args.steps, args.chunk) < 1:
        parser.error("Set DYSTREAM_ROOT or --host and use positive --steps and --chunk")
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        parser.error("Choose a new .mp4 output path")
    samples = read_audio(args.audio)
    with Image.open(args.image) as f:
        image = ImageOps.exif_transpose(f).convert("RGB")
    if args.cropped and image.size != (512, 512):
        parser.error("--cropped requires a 512x512 portrait")
    app = load_host(args.host, audio=True)
    if args.cropped:
        x = app._vis_ctx["transform"](image)[None].to(app.DEVICE)
        with torch.no_grad():
            anchor = app._vis_ctx["motion_encoder"](x)[0].reshape(1, 512)
    else:
        image, _, anchor = app.process_image(image)
    if args.listen:
        from .listener import predict_listener

        torch.manual_seed(2600)
        motion = predict_listener(
            app, anchor, samples, enabled=not args.no_rgla, steps=args.steps
        )
    else:
        motion = predict(app, anchor, samples, args.steps)
    renderer = BridgeLPRenderer(image, anchor=anchor, trained=args.trained)
    encode(renderer, motion, args.audio, args.output, args.chunk)
    print(f"{args.output}  {motion.shape[1]} frames at 25 fps")


if __name__ == "__main__":
    main()
