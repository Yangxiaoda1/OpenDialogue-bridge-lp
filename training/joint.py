"""Fine-tune Bridge and LivePortrait W/G together on aligned video frames."""

import argparse, random, json, time
from pathlib import Path
import torch
import numpy as np
from bridge_lp.weights import paths
from .dataset import directory, plan, Batches, read, load
from .networks import Joint, Critics, objectives, update, source_features, lp
from .native import NativeTeacher
from .runtime import setup, save, config
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from concurrent.futures import ThreadPoolExecutor


def prefetch(ds, limit, cuda):
    def prepare(i):
        return tuple(
            torch.from_numpy(v).pin_memory() if cuda else torch.from_numpy(v)
            for v in ds[i]
        )

    with ThreadPoolExecutor(1) as pool:
        if not limit:
            return
        ready = pool.submit(prepare, 0)
        for i in range(limit):
            batch = ready.result()
            if i + 1 < limit:
                ready = pool.submit(prepare, i + 1)
            yield batch


names = "loss l1 full_lpips face_lpips mouth eye id adv d motion velocity grad_bridge grad_w grad_g grad_d landmarks".split()


@torch.no_grad()
def validate(net, teacher, metric, rows, step, rank, world, run):
    device = net.mean.device
    totals = torch.zeros(5, device=device, dtype=torch.float64)

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    def rgb(a):
        return tensor(a).permute(0, 3, 1, 2) / 255

    for r in rows[rank::world]:
        frames = read(r)
        pair = load(r, "pairs")
        ids = np.linspace(1, len(frames) - 1, 8).astype(int)
        h = tensor(pair[np.maximum(0, ids[:, None] + np.arange(-5, 1))])
        feat, canonical, source = source_features(teacher, rgb(frames[:1]))
        pred, err = net(
            feat.expand(8, -1, -1, -1, -1),
            canonical,
            source.expand(8, -1, -1),
            tensor(pair[:1]).expand(8, -1),
            h,
        )
        gt = rgb(frames[ids])
        totals[:4] += torch.stack(
            [
                err[:, -1].abs().mean(),
                err.diff(dim=1).abs().mean(),
                (
                    -10
                    * torch.log10((pred - gt).square().mean((1, 2, 3)).clamp_min(1e-12))
                ).mean(),
                lp(metric, pred, gt).mean(),
            ]
        )
        totals[4] += 1
    dist.all_reduce(totals)
    if rank == 0:
        rec = dict(
            zip(
                ["motion_mae", "velocity_mae", "psnr", "lpips"],
                (totals[:4] / totals[4]).tolist(),
            ),
            clips=len(rows),
            frames=8 * len(rows),
            step=step,
        )
        line = json.dumps(rec, allow_nan=False)
        print("Validation", line, flush=True)
        (run / f"val{step:06}.json").write_text(line)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--bridge",
        type=Path,
        help="Stage 1 checkpoint (default TRAIN_DIR/bridge/a2600.pt)",
    )
    args = p.parse_args()
    if min(args.steps, args.batch) < 1:
        p.error("Need positive steps and batch")
    rank, world, device = setup(2600)
    cuda = device.type == "cuda"
    work = directory("TRAIN_DIR")
    weights = paths()[1]
    baseline = args.bridge or work / "bridge/a2600.pt"
    run = work / "joint"
    run.mkdir(exist_ok=True)
    cfg = config(world, args.batch)
    last = run / "last.pt"
    ck = (
        torch.load(last, map_location="cpu", weights_only=True)
        if last.exists()
        else None
    )
    start = ck["step"] if ck else 0
    if ck and ck["config"] != cfg:
        raise ValueError("Resume requires unchanged plan, batch and world size")
    rows = plan()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    random.Random(2600).shuffle(train)
    ds = Batches(train, rank, world, args.batch, start)
    end = min(args.steps, ds.steps)
    if start >= end:
        raise ValueError(
            f"At step {start}, requested end {end}. Check batch size or use a fresh TRAIN_DIR."
        )
    it = prefetch(ds, end - start, cuda)
    teacher = NativeTeacher(weights).to(device)
    net = Joint(baseline, weights).to(device)
    d = Critics().to(device)
    identity, metric = objectives(weights, device)
    opt = torch.optim.AdamW(
        [
            dict(params=m.parameters(), lr=lr)
            for m, lr in zip([net.bridge, net.wg.W, net.wg.G], [1e-5, 2e-5, 5e-5])
        ],
        betas=(0.9, 0.999),
        weight_decay=0.0,
        fused=cuda,
    )
    dopt = torch.optim.Adam(d.parameters(), lr=1e-4, betas=(0.5, 0.999), fused=cuda)
    if ck:
        for key, obj in [("model", net), ("d", d), ("opt", opt), ("dopt", dopt)]:
            obj.load_state_dict(ck[key])
        del ck
    net = DDP(
        net,
        device_ids=[device.index] if cuda else None,
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
    )
    d = DDP(
        d, device_ids=[device.index] if cuda else None, gradient_as_bucket_view=True
    )
    if not rank:
        print("READY", ds.total, ds.steps, start, flush=True)
    begin = time.time()
    for step, batch in enumerate(it, start + 1):
        vals = update(
            batch,
            teacher,
            net,
            d,
            identity,
            metric,
            opt,
            dopt,
            step,
            world / min(ds.size, ds.total - ds.size * (step - 1)),
        )
        if step <= 5 or step % 20 == 0 or step == end:
            dist.all_reduce(vals)
            if rank == 0:
                rec = dict(zip(names, (vals / world).tolist()))
                rec.update(
                    step=step,
                    total=end,
                    frames=min(step * ds.size, ds.total),
                    timestamp=time.time(),
                    fps=ds.size * (step - start) / (time.time() - begin),
                    peak_GiB=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
                )
                line = json.dumps(rec, allow_nan=False)
                print(line, flush=True)
                with (run / "metrics.jsonl").open("a") as f:
                    print(line, file=f)
        if step % 500 == 0 or step == end or step == 20:
            if rank == 0:
                save(
                    dict(
                        step=step,
                        model=net.module.state_dict(),
                        d=d.module.state_dict(),
                        opt=opt.state_dict(),
                        dopt=dopt.state_dict(),
                        config=cfg,
                    ),
                    last,
                )
                if step % 5000 == 0 or step == end:
                    path = run / f"step{step:06}.pt"
                    save(dict(step=step, model=net.module.state_dict()), path)
            dist.barrier()
        if step % 5000 == 0 or step == end:
            validate(net.module, teacher, metric, val, step, rank, world, run)
            dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
