"""Index aligned clips, then extract LIA/LP targets and MediaPipe regions."""

import argparse, gzip, hashlib, json, os, random
from pathlib import Path
import av
import numpy as np
import torch
import torch.nn.functional as F
from bridge_lp.weights import paths, check, TRAIN_SHA
from bridge_lp.host import load_host
from .dataset import directory, plan, read, load, cache_path
from .native import NativeTeacher, motion_info
from . import landmarks


def original():
    with gzip.open(Path(__file__).with_name("hq_order.tsv.gz"), "rt") as stream:
        for line in stream:
            sha, n, split = line.strip().split("\t")
            yield sha, int(n), split


def index(args):
    root = directory("DATA_ROOT")
    work = directory("TRAIN_DIR")
    work.mkdir(parents=True, exist_ok=True)
    out = work / "plan.json"
    files = {}
    wanted = {} if args.custom else {sha: n for sha, n, _ in original()}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".mp4" or not path.is_file():
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha in files or (not args.custom and sha not in wanted):
            continue
        with av.open(str(path)) as c:
            v = c.streams.video[0]
            n = v.frames or sum(1 for _ in c.decode(video=0))
            if (v.codec_context.width, v.codec_context.height, v.average_rate) != (
                512,
                512,
                25,
            ) or n < args.min_frames:
                raise ValueError(
                    f"Expected aligned 512x512, 25 fps, >= {args.min_frames} frames: {path}"
                )
        if not args.custom and n != wanted[sha]:
            raise ValueError(f"Frame count mismatch: {path}")
        files[sha] = dict(path=str(path.relative_to(root)), sha=sha, n=n)
        if len(files) % 5000 == 0:
            print("Indexed", len(files), flush=True)
    if args.custom:
        rows = [files[k] for k in sorted(files)]
        if len(rows) <= args.holdout * 2:
            raise ValueError("Need at least 2*holdout+1 distinct clips")
        random.Random(2600).shuffle(rows)
        for i, row in enumerate(rows):
            row["split"] = (
                "val"
                if i < args.holdout
                else "test" if i < 2 * args.holdout else "train"
            )
    else:
        if len(files) != len(wanted):
            raise ValueError(
                f"Missing {len(wanted)-len(files)} HQ files. For different data use --custom."
            )
        rows = [dict(files[k], split=split) for k, n, split in original()]
    raw = json.dumps(rows, ensure_ascii=False)
    if out.exists() and out.read_text() != raw:
        raise FileExistsError("Dataset changed. Use a fresh TRAIN_DIR.")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(raw)
    tmp.replace(out)
    for tag in ("train", "val", "test"):
        ns = [r["n"] for r in rows if r["split"] == tag]
        print(tag, len(ns), "clips", sum(ns), "frames")


def save(r, kind, a):
    p = cache_path(r, kind)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite targets for {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, a)
    tmp.replace(p)


@torch.no_grad()
def extract(args):
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    rows = plan()[rank::world]
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    weights = paths()[1]
    p = weights / "face_landmarker.task"
    check(p, TRAIN_SHA[p.name])
    landmarks.setup(p)
    app = load_host(
        os.getenv("DYSTREAM_ROOT") or Path(__file__).resolve().parents[1] / "dialogue"
    )
    encoder = app._vis_ctx["motion_encoder"].eval().requires_grad_(False)
    teacher = NativeTeacher(weights).to(app.DEVICE)
    fast = None
    checked = False
    if torch.cuda.is_available() and not args.reference:
        from .fast_lia import FastLIA

        fast = FastLIA(encoder.to(memory_format=torch.channels_last))
    for i, r in enumerate(rows, 1):
        todo = []
        for kind in ("pairs", "boxes"):
            if cache_path(r, kind).exists():
                load(r, kind)
            else:
                todo.append(kind)
        if not todo:
            continue
        frames = read(r)
        if "pairs" in todo:
            parts = []
            for raw in torch.from_numpy(frames).split(args.chunk):
                rgb = raw.to(app.DEVICE).permute(0, 3, 1, 2).float()
                x = rgb / 127.5 - 1
                if fast is None or not checked:
                    base = encoder(x)[0].reshape(len(x), 512)
                z = fast(x) if fast is not None else base
                if fast is not None and not checked:
                    if (
                        F.cosine_similarity(z, base).min() <= 0.99999
                        or (z - base).norm() / base.norm() >= 0.004
                    ):
                        raise RuntimeError(
                            "Fast LIA verification failed; use --reference with a fresh TRAIN_DIR"
                        )
                    checked = True
                info = motion_info(teacher.M(F.avg_pool2d(rgb, 2).round() / 255))
                lp = torch.cat(
                    [
                        info["exp"].flatten(1),
                        info["pitch"],
                        info["yaw"],
                        info["roll"],
                        info["t"][:, :2],
                        info["scale"].reshape(-1, 1),
                    ],
                    1,
                )
                parts.append(torch.cat([z, lp], 1).half().cpu().numpy())
            save(r, "pairs", np.concatenate(parts))
        if "boxes" in todo:
            save(r, "boxes", landmarks.detect(frames))
        if i == 1 or i % 100 == 0 or i == len(rows):
            print(rank, i, len(rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("index")
    a.add_argument("--custom", action="store_true")
    a.add_argument(
        "--holdout",
        type=int,
        default=1,
        help="Clips per validation/test split for custom data",
    )
    a.add_argument("--min-frames", type=int, default=96)
    a.set_defaults(fn=index)
    b = sub.add_parser("extract")
    b.add_argument(
        "--reference", action="store_true", help="Use the original LIA encoder"
    )
    b.add_argument("--chunk", type=int, default=96)
    b.set_defaults(fn=extract)
    args = p.parse_args()
    if (
        getattr(args, "min_frames", 3) < 3
        or getattr(args, "holdout", 1) < 1
        or getattr(args, "chunk", 1) < 1
    ):
        p.error("Invalid size")
    args.fn(args)


if __name__ == "__main__":
    main()
