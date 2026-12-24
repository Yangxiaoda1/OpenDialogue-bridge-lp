"""Train the 4.8M causal Bridge from random initialization."""

import argparse, math
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from bridge_lp.model import Bridge
from .dataset import plan, load, directory
from .runtime import setup, save, config


def inputs(rank, world, device):
    rows = plan()[rank::world]
    total = sum(r["n"] for r in rows)
    data = torch.empty(total, 581, dtype=torch.float16, device=device)
    parts = {"train": [], "val": [], "test": []}
    offset = 0
    for r in rows:
        n = r["n"]
        data[offset : offset + n].copy_(torch.from_numpy(load(r, "pairs")))
        for j in range(1, n, 32):
            parts[r["split"]].append((offset, j, min(32, n - j)))
        offset += n
    parts = {
        k: torch.tensor(v, dtype=torch.long, device=device).reshape(-1, 3)
        for k, v in parts.items()
    }
    minimum = torch.tensor(len(parts["train"]), device=device)
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    if not minimum.item():
        raise ValueError("Empty training rank. Reduce --nproc-per-node.")
    # Get shared, train-only statistics, sampling one frame from each 32-frame interval.
    start, j, n = parts["train"].T
    sample = data[start + j + n // 2].float()
    local = torch.cat(
        (sample.sum(0), sample.square().sum(0), sample.new_tensor([len(sample)]))
    )
    dist.all_reduce(local)
    mean = local[:581] / local[-1]
    std = (local[581:-1] / local[-1] - mean.square()).clamp_min(1e-10).sqrt()
    if not torch.isfinite(std).all():
        raise ValueError("Nonfinite motion statistics")
    return data, parts, mean, std


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2600)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("Need positive steps and batch")
    R, world, device = setup(20261221)
    cuda = device.type == "cuda"
    B = args.batch
    dest = directory("TRAIN_DIR") / "bridge"
    dest.mkdir(exist_ok=True)
    data, parts, mean, std = inputs(R, world, device)
    train = parts["train"]
    maxcount = torch.tensor(len(train), device=device)
    dist.all_reduce(maxcount, op=dist.ReduceOp.MAX)
    steps = math.ceil(maxcount.item() / B)
    net = Bridge().to(device)
    if R == 0:
        print(
            "params",
            sum(t.numel() for t in net.parameters()),
            "steps/epoch",
            steps,
            flush=True,
        )
    ddp = DistributedDataParallel(
        net, device_ids=[device.index] if cuda else None, gradient_as_bucket_view=True
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, fused=cuda)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * 12, eta_min=2e-5)
    if args.steps > steps * 12:
        raise ValueError(f"12 epochs allow at most {steps*12} steps on these data")
    first = 0
    last = dest / "last.pt"
    cfg = config(world, B)
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["config"] != cfg:
            raise ValueError("Resume requires unchanged plan, batch and world size")
        first = ck["step"]
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if first >= args.steps:
            raise ValueError(f"Already at step {first}")
    offsets = torch.arange(-4, 32, device=device)

    def batch(idx):
        start, j, n = idx.T
        seq = start[:, None] + (j[:, None] + offsets).clamp_min(0).minimum(
            (j + n - 1)[:, None]
        )
        x = (data[seq].float() - mean) / std
        ref = (data[start[:, None]].float() - mean) / std
        return (
            x[:, :, :512],
            ref,
            x[:, 4:, 512:],
            (offsets[4:] < n[:, None])[:, :, None],
        )

    @torch.no_grad()
    def evaluate(tag):
        net.eval()
        totals = torch.zeros(4, device=device, dtype=torch.float64)
        for idx in parts[tag].split(B):
            if not len(idx):
                continue
            z, ref, y, mask = batch(idx)
            diff = net(z, ref)[:, 4:] - y
            totals += torch.stack(
                (
                    (diff.abs() * mask).sum(),
                    (diff.diff(dim=1).abs() * mask[:, 1:]).sum(),
                    mask.sum() * 69,
                    mask[:, 1:].sum() * 69,
                )
            )
        dist.all_reduce(totals)
        net.train()
        return (totals[:2] / totals[2:].clamp_min(1)).tolist()

    for epoch in range(first // steps + 1, 13):
        perm = torch.randperm(
            len(train),
            device=device,
            generator=torch.Generator(device=device).manual_seed(
                222 + epoch * world + R
            ),
        )
        # Repeat a few windows to equalize the number of DDP steps across ranks.
        indices = perm.repeat(math.ceil(steps * B / len(train)))[: steps * B]

        for i, idx in enumerate(indices.split(B), 1):
            step = (epoch - 1) * steps + i
            if step <= first:
                continue
            z, ref, y, mask = batch(train[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                pred = ddp(z, ref)
            e = pred[:, 4:].float() - y
            base = F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.1, reduction="none")
            loss = (base * mask).sum() / (mask.sum() * 69) + 0.35 * (
                e.diff(dim=1).abs() * mask[:, 1:]
            ).sum() / (mask[:, 1:].sum() * 69).clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()

            if step == 1 or step % 100 == 0 or step == args.steps:
                if R == 0:
                    print("step", step, "loss (rank 0)", loss.item(), flush=True)
            if step % 200 == 0 or step == args.steps:
                val = evaluate("val")
                if R == 0:
                    print("val motion MAE, velocity MAE", val, flush=True)
                    rec = dict(
                        step=step,
                        epoch=epoch,
                        variant=7,
                        width=512,
                        depth=4,
                        val=val,
                        model=net.state_dict(),
                        mean=mean,
                        std=std,
                    )
                    save(rec, dest / f"a{step:04}.pt")
                    save(
                        dict(
                            **rec,
                            opt=opt.state_dict(),
                            sched=sched.state_dict(),
                            config=cfg,
                        ),
                        last,
                    )
                dist.barrier()
            if step == args.steps:
                dist.destroy_process_group()
                return


if __name__ == "__main__":
    main()
