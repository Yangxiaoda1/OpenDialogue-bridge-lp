"""Content-addressed video, motion and region cache."""

import os, json, hashlib, io
from pathlib import Path
import numpy as np
import av


def directory(name):
    if not os.getenv(name):
        raise ValueError(f"Set {name} first")
    return Path(os.environ[name]).expanduser().resolve()


def plan():
    return json.loads((directory("TRAIN_DIR") / "plan.json").read_text())


def read(r):
    raw = (directory("DATA_ROOT") / r["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["sha"]:
        raise ValueError(r["path"])
    with av.open(io.BytesIO(raw)) as c:
        c.streams.video[0].codec_context.thread_count = 1
        frames = np.stack([x.to_ndarray(format="rgb24") for x in c.decode(video=0)])
    if frames.shape != (r["n"], 512, 512, 3):
        raise ValueError(
            f"Decoded {frames.shape} for {r['path']}, expected {r['n']} frames at 512x512"
        )
    return frames


def cache_path(r, kind):
    return directory("TRAIN_DIR") / kind / r["sha"][:2] / (r["sha"] + ".npy")


def load(r, kind):
    p = cache_path(r, kind)
    if not p.is_file():
        raise FileNotFoundError(f"Run training.prepare extract first: {p}")
    a = np.load(p, allow_pickle=False)
    dim, dtype = {"pairs": (581, np.float16), "boxes": (20, np.float32)}[kind]
    if a.shape != (r["n"], dim) or a.dtype != dtype or not np.isfinite(a).all():
        raise ValueError(f"Invalid cache: {p}")
    return a


def sample(video, j):
    frames, pair, boxes = video
    hist = pair[np.maximum(0, j + np.arange(-5, 1))]
    return frames[0], frames[j], pair[0], hist, boxes[0], boxes[j], j > 0


def video(r):
    return read(r), load(r, "pairs"), load(r, "boxes")


class Batches:
    def __init__(self, rows, rank, world, batch, start=0):
        self.rows = rows
        self.rank, self.world, self.batch = rank, world, batch
        self.size = world * batch
        self.start = start
        self.edges = np.cumsum([0] + [r["n"] for r in rows])
        self.total = int(self.edges[-1])
        # Discard a tail smaller than world size so every rank has a real sample.
        self.steps = self.total // self.size + int(self.total % self.size >= world)
        self.cache = {}

    def __len__(self):
        return self.steps - self.start

    def positions(self, step):
        start = step // 32 * 8192
        if self.world == 8 and self.batch == 32 and start + 8192 <= self.total:
            # Original layout: four lanes of eight consecutive frames per GPU.
            return (
                start
                + (np.arange(4) * 8 + self.rank)[:, None] * 256
                + (step % 32) * 8
                + np.arange(8)
            ).flatten()
        return np.arange(
            step * self.size + self.rank,
            min(self.total, (step + 1) * self.size),
            self.world,
        )

    def __getitem__(self, index):
        pos = self.positions(index + self.start)
        ids = np.searchsorted(self.edges, pos, side="right") - 1
        batch = []
        for i, j in zip(ids, pos - self.edges[ids]):
            if i not in self.cache:
                if len(self.cache) >= 16:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[i] = video(self.rows[i])
            batch.append(sample(self.cache[i], j))
        return tuple(np.stack(v) for v in zip(*batch))
