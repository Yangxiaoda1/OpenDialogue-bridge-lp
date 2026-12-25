"""Optional authorized generator-only HD-LIA weights for the cascade renderer."""

from pathlib import Path
from collections.abc import Mapping


def generator_state(path):
    import torch

    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and "generator" in state:
        state = state["generator"]
    if not isinstance(state, Mapping) or len(state) != 227:
        raise ValueError("HD-LIA requires a state dict with 227 face_generator tensors")
    if not all(torch.is_tensor(t) for t in state.values()):
        raise ValueError("Unexpected HD-LIA payload")
    return state


def load_generator(generator, path):
    generator.load_state_dict(generator_state(path), strict=True)
    print("[Visualization] HD-LIA face_generator loaded (227/227)", flush=True)
