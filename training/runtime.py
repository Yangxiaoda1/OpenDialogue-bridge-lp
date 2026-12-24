import datetime, os, hashlib
import torch
import torch.distributed as dist
from .dataset import directory


def setup(seed):
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError(
            "Launch via torchrun --standalone --nproc-per-node=1 (or more)"
        )
    local = int(os.environ["LOCAL_RANK"])
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    dist.init_process_group(
        "nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=90)
    )
    torch.manual_seed(seed)
    if cuda:
        torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    return (
        dist.get_rank(),
        dist.get_world_size(),
        torch.device("cuda", local) if cuda else torch.device("cpu"),
    )


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def config(world, batch):
    return dict(
        plan_sha=hashlib.sha256(
            (directory("TRAIN_DIR") / "plan.json").read_bytes()
        ).hexdigest(),
        world=world,
        batch=batch,
    )
