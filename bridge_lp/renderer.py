"""Per-avatar renderer for DyStream motion chunks."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .liveportrait.modules.appearance_feature_extractor import AppearanceFeatureExtractor
from .liveportrait.modules.motion_extractor import MotionExtractor
from .liveportrait.modules.spade_generator import SPADEDecoder
from .liveportrait.modules.warping_network import WarpingNetwork
from .liveportrait.utils.camera import get_rotation_matrix, headpose_pred_to_degree
from .model import MotionStream
from .weights import BRIDGE_SHA, WEIGHT_SHA, check, paths


def _points(kp, motion):
    rotation = get_rotation_matrix(*(motion[:, i:i + 1] for i in (63, 64, 65)))
    offset = F.pad(motion[:, 66:68], (0, 1))[:, None]
    exp = motion[:, :63].reshape(-1, 21, 3)
    return motion[:, 68:69, None] * (kp @ rotation + exp) + offset


def _image(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as src:
            return src.convert('RGB')
    if isinstance(image, Image.Image):
        return image.convert('RGB')
    raise TypeError('Expected an image path or PIL.Image')


class BridgeLPRenderer:
    """Use one instance per stream. Pass anchor for an already cropped reference."""

    @torch.inference_mode()
    def __init__(self, reference_image, *, anchor=None, bridge=None, lp_dir=None,
                 device=None, batch_size=8, trained=None):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        self.batch_size = batch_size
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if trained is not None and bridge is not None:
            raise ValueError("Choose the release bridge or a locally trained checkpoint")
        bridge, lp_dir = paths(bridge, lp_dir)
        if trained is None:
            check(bridge, BRIDGE_SHA)
        else:
            bridge = Path(trained).expanduser()
        checkpoint = torch.load(bridge, weights_only=True, map_location='cpu')
        ref = _image(reference_image)
        if anchor is None:
            import app  # Openva-Dialogue-GPT-Live, loaded only in host mode.
            app.load_visualization_model()
            ref, _, anchor = app.process_image(ref)
        if ref.size != (512, 512):
            raise ValueError('Pass the clean 512x512 crop from app.process_image and its anchor')
        self.anchor = torch.as_tensor(anchor).detach().float().cpu().numpy().copy()

        def load(module, name):
            path = lp_dir / name
            check(path, WEIGHT_SHA[name])
            module.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            return module.eval().requires_grad_(False).to(self.device)

        image = torch.tensor(np.array(ref), device=self.device).permute(2, 0, 1)[None].float()
        image = F.avg_pool2d(image, 2).round() / 255
        appearance = load(AppearanceFeatureExtractor(
            image_channel=3, block_expansion=64, num_down_blocks=2, max_features=512,
            reshape_channel=32, reshape_depth=16, num_resblocks=6), 'appearance_feature_extractor.pth')
        self.feature = appearance(image)
        extractor = load(MotionExtractor(num_kp=21, backbone='convnextv2_tiny'), 'motion_extractor.pth')
        raw = extractor(image)
        angles = [headpose_pred_to_degree(raw[k]).reshape(1, 1) for k in ('pitch', 'yaw', 'roll')]
        lp_ref = torch.cat([raw['exp'].flatten(1), *angles, raw['t'][:, :2],
                            raw['scale'].reshape(1, 1)], dim=1)
        self.kp = raw['kp'].reshape(1, 21, 3)
        self.source = _points(self.kp, lp_ref)
        del appearance, extractor
        self.motion = MotionStream(bridge, self.anchor, lp_ref, loaded=checkpoint, local=trained is not None)

        def load_joint(module, prefix):
            state = {key.removeprefix(prefix): value
                     for key, value in checkpoint['model'].items() if key.startswith(prefix)}
            module.load_state_dict(state, strict=True)
            return module.eval().requires_grad_(False).to(self.device)

        self.warp = load_joint(WarpingNetwork(
            num_kp=21, block_expansion=64, max_features=512, num_down_blocks=2,
            reshape_channel=32, estimate_occlusion_map=True,
            dense_motion_params=dict(block_expansion=32, max_features=1024, num_blocks=5,
                                     reshape_depth=16, compress=4)), 'wg.W.')
        self.decoder = load_joint(SPADEDecoder(upscale=2, block_expansion=64, max_features=512,
                                         num_down_blocks=2), 'wg.G.')

    def reset(self):
        """Clear motion history, keeping the same reference and weights."""
        self.motion.reset()

    def _decode(self, x):
        driving = _points(self.kp, x)
        warped = self.warp(self.feature.expand(len(x), -1, -1, -1, -1),
                           kp_source=self.source.expand(len(x), -1, -1), kp_driving=driving)
        rgb = self.decoder(warped['out'])
        return rgb.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).contiguous()

    @torch.inference_mode()
    def render(self, motion_512, *, offsets=None):
        """Advance every input frame. Optionally decode only selected local offsets."""
        history = self.motion.history
        try:
            x = self.motion(motion_512)[0]
            if offsets is not None:
                x = x[list(offsets)]
            if not len(x):
                return np.empty((0, 512, 512, 3), dtype=np.uint8)
            frames = [self._decode(part).cpu() for part in x.split(self.batch_size)]
            return torch.cat(frames).numpy()
        except Exception:
            self.motion.history = history
            raise
