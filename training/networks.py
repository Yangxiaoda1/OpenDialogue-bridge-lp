import torch
from torch import nn
import torch.nn.functional as F

from .native import NativeTeacher, NativeWG, motion_info, points
from bridge_lp.model import Bridge
from bridge_lp.weights import check, TRAIN_SHA
from facenet_pytorch import InceptionResnetV1
import lpips


class Joint(nn.Module):
    def __init__(self, baseline, weights):
        super().__init__()
        ck = torch.load(baseline, map_location="cpu", weights_only=True)
        if (
            ck.get("variant") != 7
            or not all(
                ck[k].shape == (581,) and torch.isfinite(ck[k]).all()
                for k in ("mean", "std")
            )
            or not (ck["std"] > 0).all()
        ):
            raise ValueError(
                "Expected a Stage 1 Bridge 7 checkpoint with normalization statistics"
            )
        self.bridge = Bridge()
        self.bridge.load_state_dict(ck["model"])
        self.register_buffer("mean", ck["mean"])
        self.register_buffer("std", ck["std"])
        self.wg = NativeWG("B", weights)
        # Preserve the source distribution of official running statistics.
        self.wg.eval()

    def forward(self, feat, canonical, source, ref, history):
        cond = ((ref - self.mean) / self.std)[:, None]
        seq = (history - self.mean) / self.std
        y = self.bridge(seq[:, :, :512], cond)[:, -2:]
        err = y - seq[:, -2:, 512:]
        p = y[:, -1] * self.std[512:] + self.mean[512:]
        driving = points(
            canonical,
            dict(
                exp=p[:, :63].reshape(-1, 21, 3),
                pitch=p[:, 63:64],
                yaw=p[:, 64:65],
                roll=p[:, 65:66],
                t=p[:, 66:68],
                scale=p[:, 68:69],
            ),
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=feat.is_cuda):
            rgb = self.wg(feat, source, driving)
        return rgb.float(), err


@torch.no_grad()
def source_features(teacher, ref):
    tiny = F.avg_pool2d(ref * 255, 2).round() / 255
    info = motion_info(teacher.M(tiny))
    return teacher.F(tiny), info["kp"], points(info["kp"], info)


def crop(img, b, h, w):
    c = b[:, :2] * 2 - 1
    size = b[:, 2:4]
    gy, gx = torch.meshgrid(
        (torch.arange(h, device=b.device) + 0.5) * 2 / h - 1,
        (torch.arange(w, device=b.device) + 0.5) * 2 / w - 1,
        indexing="ij",
    )
    grid = torch.stack((gx, gy), -1)[None] * size[:, None, None] + c[:, None, None]
    return F.grid_sample(img, grid, align_corners=False, padding_mode="border")


def regions(x, b):
    face = crop(x, b[:, :4], 256, 256)
    lip = crop(x, b[:, 4:8], 96, 128)
    eyes = torch.cat([crop(x, b[:, j : j + 4], 64, 96) for j in (8, 12)])
    return face, lip, eyes


def critic():
    layers = []
    prev = 3
    for width in (32, 64, 128, 256):
        layers.extend(
            [nn.utils.spectral_norm(nn.Conv2d(prev, width, 4, 2, 1)), nn.LeakyReLU(0.2)]
        )
        prev = width
    return nn.Sequential(
        *layers, nn.utils.spectral_norm(nn.Conv2d(prev, 1, 3, padding=1))
    )


class Critics(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([critic() for _ in range(3)])

    def forward(self, images):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images[0].is_cuda):
            return [m(x * 2 - 1).float() for m, x in zip(self.heads, images)]


def avg(x):
    return x.flatten(1).mean(1)


def lp(model, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return model(x, y, normalize=True).flatten().float()


def embed(model, x):
    return model(
        (
            F.interpolate(x, (160, 160), mode="bilinear", align_corners=False) * 255
            - 127.5
        )
        / 128.0
    )


def objectives(weights, device):
    check(weights / "vggface2.pt", TRAIN_SHA["vggface2.pt"])
    identity = InceptionResnetV1(classify=True, num_classes=8631)
    identity.load_state_dict(
        torch.load(weights / "vggface2.pt", weights_only=True, map_location="cpu")
    )
    identity.classify = False
    metric = lpips.LPIPS(net="vgg")
    return [m.eval().requires_grad_(False).to(device) for m in (identity, metric)]


def update(batch, teacher, net, disc, identity, metric, opt, dopt, step, factor):
    ref, gt, anchor, hist, b0, b, valid = [
        v.to(net.module.mean.device, non_blocking=True) for v in batch
    ]
    ref, gt = [x.permute(0, 3, 1, 2).float() / 255 for x in (ref, gt)]

    # All terms are per-frame. Correct DDP averaging on the last unequal batch.
    def reduce(x):
        return x.sum() * factor

    opt.zero_grad(set_to_none=True)
    dopt.zero_grad(set_to_none=True)
    fake, err = net(*source_features(teacher, ref), anchor.float(), hist.float())
    real_face, real_lip, real_eyes = regions(gt, b)
    face, lip, eyes = regions(fake, b)
    real = (gt, real_face, real_lip)
    pred = (fake, face, lip)
    mask = b[:, 19]
    masks = [torch.ones_like(mask), mask, mask]
    logits = disc([torch.cat((t, p.detach())) for t, p in zip(real, pred)])
    dloss = 0.0
    for output, m in zip(logits, masks):
        pos, neg = output.chunk(2)
        dloss = dloss + reduce((avg(F.relu(1 - pos)) + avg(F.relu(1 + neg))) * m) / 3
    dloss.backward()
    dnorm = nn.utils.clip_grad_norm_(disc.parameters(), 5.0, error_if_nonfinite=True)
    dopt.step()
    disc.module.eval().requires_grad_(False)
    adv = sum(reduce(-avg(y) * m) for y, m in zip(disc.module(pred), masks)) / 3
    with torch.no_grad():
        # Bright, low-chroma pixels in the mouth center are a proxy for visible teeth.
        center = real_lip[:, :, 37:59, 36:92]
        white = (
            ((center.amin(1) > 0.58) & ((center.amax(1) - center.amin(1)) < 0.20))
            .float()
            .mean((1, 2))
        )
        wide = (b[:, 16] > 0.15) | ((b[:, 16] > 0.035) & (white > 0.06))
        mw = torch.where(wide, 1.5, torch.where(b[:, 16] < 0.015, 1.3, 1.0))
        ew = torch.where(b[:, 17:19].T.reshape(-1) < 0.16, 1.3, 1.0)
        target_id = embed(identity, crop(ref, b0[:, :4], 256, 256))
    fid = reduce(
        (1 - F.cosine_similarity(embed(identity, face), target_id)) * mask * b0[:, 19]
    )
    pix = reduce(avg((fake - gt).abs()))
    percept = reduce(lp(metric, fake, gt))
    fl = reduce(lp(metric, face, real_face) * mask)
    ml = reduce(
        (lp(metric, lip, real_lip) + 0.5 * avg((lip - real_lip).abs())) * mask * mw
    )
    el = (
        reduce(
            (lp(metric, eyes, real_eyes) + 0.5 * avg((eyes - real_eyes).abs()))
            * ew
            * mask.repeat(2)
        )
        * 0.5
    )
    motion = reduce(
        F.smooth_l1_loss(
            err[:, 1], torch.zeros_like(err[:, 1]), beta=0.1, reduction="none"
        ).mean(1)
    )
    velocity = reduce((err[:, 1] - err[:, 0]).abs().mean(1) * valid)
    loss = (
        pix
        + percept
        + 0.5 * fl
        + 0.5 * ml
        + 0.2 * el
        + 0.1 * fid
        + 0.01 * min(step / 1000, 1) * adv
        + motion
        + 0.35 * velocity
    )
    loss.backward()
    norms = [
        nn.utils.clip_grad_norm_(g["params"], 1.0, error_if_nonfinite=True)
        for g in opt.param_groups
    ]
    opt.step()
    disc.module.train().requires_grad_(True)
    return torch.stack(
        [
            loss,
            pix,
            percept,
            fl,
            ml,
            el,
            fid,
            adv,
            dloss,
            motion,
            velocity,
            *norms,
            dnorm,
            reduce(mask),
        ]
    ).detach()
