"""Official LP F/M/W/G coordinates. No LIA, anchors, or latent adapter here."""

from pathlib import Path

import torch
from torch import nn

from bridge_lp.liveportrait.modules.appearance_feature_extractor import (
    AppearanceFeatureExtractor,
)
from bridge_lp.liveportrait.modules.motion_extractor import MotionExtractor
from bridge_lp.liveportrait.modules.warping_network import WarpingNetwork
from bridge_lp.liveportrait.modules.spade_generator import SPADEDecoder
from bridge_lp.liveportrait.utils.camera import (
    get_rotation_matrix,
    headpose_pred_to_degree,
)
from bridge_lp.weights import check, WEIGHT_SHA, TRAIN_SHA


def checked_load(weights, name):
    path = Path(weights) / name
    check(path, (WEIGHT_SHA | TRAIN_SHA)[name])
    return torch.load(path, map_location="cpu", weights_only=True)


def motion_info(raw):
    result = dict(raw)
    for key in ["pitch", "yaw", "roll"]:
        result[key] = headpose_pred_to_degree(raw[key]).reshape(-1, 1)
    result["kp"] = raw["kp"].reshape(-1, 21, 3)
    result["exp"] = raw["exp"].reshape(-1, 21, 3)
    return result


def points(canonical, info):
    rotation = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
    xy = info["t"][:, :2]
    translation = torch.cat([xy, torch.zeros_like(xy[:, :1])], dim=1)
    return (
        info["scale"].reshape(-1, 1, 1) * (canonical @ rotation + info["exp"])
        + translation[:, None]
    )


class NativeTeacher(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.F = AppearanceFeatureExtractor(
            image_channel=3,
            block_expansion=64,
            num_down_blocks=2,
            max_features=512,
            reshape_channel=32,
            reshape_depth=16,
            num_resblocks=6,
        )
        self.M = MotionExtractor(num_kp=21, backbone="convnextv2_tiny")
        self.F.load_state_dict(
            checked_load(weights, "appearance_feature_extractor.pth"), strict=True
        )
        self.M.load_state_dict(
            checked_load(weights, "motion_extractor.pth"), strict=True
        )
        self.eval().requires_grad_(False)


class NativeWG(nn.Module):
    def __init__(self, variant, weights):
        super().__init__()
        if variant not in ["A", "B"]:
            raise ValueError("Variant must be A or B")
        self.W = WarpingNetwork(
            num_kp=21,
            block_expansion=64,
            max_features=512,
            num_down_blocks=2,
            reshape_channel=32,
            estimate_occlusion_map=True,
            dense_motion_params=dict(
                block_expansion=32,
                max_features=1024,
                num_blocks=5,
                reshape_depth=16,
                compress=4,
            ),
        )
        self.G = SPADEDecoder(
            upscale=2, block_expansion=64, max_features=512, num_down_blocks=2
        )
        if variant == "B":
            self.W.load_state_dict(
                checked_load(weights, "warping_module.pth"), strict=True
            )
            self.G.load_state_dict(
                checked_load(weights, "spade_generator.pth"), strict=True
            )

    def forward(self, feature, source, driving):
        return self.G(self.W(feature, kp_source=source, kp_driving=driving)["out"])
