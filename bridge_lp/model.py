"""Causal Bridge 7, width 512, four residual blocks."""
import torch
from torch import nn
from torch.nn import functional as F

from .weights import BRIDGE_SHA, BRIDGE_STEP, check


class Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(512 + 581, 512)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 1024), nn.SiLU(),
                          nn.Linear(1024, 512)) for _ in range(4)
        )
        self.conv = nn.Conv1d(512, 512, 5, groups=512)
        self.out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 69))

    def forward(self, z, ref):
        x = self.inp(torch.cat([z, ref.expand(-1, z.shape[1], -1)], dim=-1))
        padded = F.pad(x.transpose(1, 2), (4, 0), mode='replicate')
        x = x + self.conv(padded).transpose(1, 2)
        for block in self.layers:
            x = x + block(x)
        return self.out(x) + ref[:, :, 512:]


class MotionStream:
    """Map one avatar's LIA motion to native LP motion, carrying four past inputs."""
    def __init__(self, checkpoint, anchor, lp_reference, *, loaded=None, local=False):
        if loaded is None:
            check(checkpoint, BRIDGE_SHA)
            loaded = torch.load(checkpoint, map_location='cpu', weights_only=True)
        ck = loaded
        if local and (not isinstance(ck.get('step'), int) or ck['step'] < 1):
            raise ValueError('Expected a local Joint training checkpoint')
        if not local and ck.get('step') != BRIDGE_STEP:
            raise ValueError(f'Expected Bridge + LivePortrait joint checkpoint step {BRIDGE_STEP}')
        state = ck['model']
        bridge_state = {k.removeprefix('bridge.'): v for k, v in state.items() if k.startswith('bridge.')}
        if 'inp.weight' not in bridge_state or 'mean' not in state or 'std' not in state:
            raise ValueError('Checkpoint must contain Bridge, mean, and std')
        net = Bridge()
        net.load_state_dict(bridge_state, strict=True)
        self.net = net.to(lp_reference.device).eval().requires_grad_(False)
        self.mean, self.std = [state[k].float().to(lp_reference.device) for k in ('mean', 'std')]
        if self.mean.shape != (581,) or self.std.shape != (581,) or not torch.isfinite(
                self.mean + self.std).all() or not (self.std > 0).all():
            raise ValueError('Invalid Joint normalization statistics')
        src = torch.as_tensor(anchor, device=lp_reference.device, dtype=torch.float32)
        if src.shape not in ((512,), (1, 512), (1, 1, 512)) or not src.isfinite().all():
            raise ValueError('anchor must be one finite 512-D LIA vector')
        ref = torch.cat([src.reshape(1, 512), lp_reference.reshape(1, 69)], dim=-1)
        self.condition = ((ref - self.mean) / self.std)[None]
        self.reset()

    def reset(self):
        self.history = None

    @torch.inference_mode()
    def __call__(self, motion):
        x = torch.as_tensor(motion, device=self.mean.device, dtype=torch.float32)
        if x.ndim == 1:
            x = x[None, None]
        elif x.ndim == 2:
            x = x[None]
        if x.ndim != 3 or x.shape[0] != 1 or not x.shape[1] or x.shape[-1] != 512:
            raise ValueError('Expected [512], [T,512] or [1,T,512] with T > 0')
        if not x.isfinite().all():
            raise ValueError('Non-finite DyStream motion')
        n = x.shape[1]
        x = (x - self.mean[:512]) / self.std[:512]
        if self.history is not None:
            x = torch.cat((self.history, x), dim=1)
        # Match the released replay exactly, including the first four short windows.
        y = torch.cat([
            self.net(x[:, max(0, i - 4):i + 1], self.condition)[:, -1:]
            for i in range(x.shape[1] - n, x.shape[1])
        ], dim=1)
        self.history = x[:, -4:].clone()
        return y * self.std[512:] + self.mean[512:]
