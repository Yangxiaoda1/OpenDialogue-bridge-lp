"""Load the upstream DyStream runtime from an explicitly selected checkout."""

from pathlib import Path
import os
import sys
import types
import importlib
import importlib.util


def load_host(root, *, audio=False):
    root = Path(root).expanduser().resolve()
    required = ["app.py", "tools/pretrained_model/epoch=0-step=312000.ckpt"]
    if audio:
        required.append("checkpoints/last.ckpt")
    for relative in required:
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)
    os.environ["DYSTREAM_SINGLE_GPU"] = "1"
    os.environ["DYSTREAM_FOLD_EMA"] = "1"
    sys.path.insert(0, str(root))
    # The host uses gradio.Progress in default arguments, even for headless inference.
    headless = (
        "gradio" not in sys.modules and importlib.util.find_spec("gradio") is None
    )
    if headless:
        sys.modules["gradio"] = types.SimpleNamespace(
            Progress=lambda **kw: None, Error=ValueError
        )
    try:
        app = importlib.import_module("app")
    finally:
        if headless:
            sys.modules.pop("gradio", None)
    if Path(app.__file__).resolve() != (root / "app.py").resolve():
        raise ImportError(
            "A different app.py is already imported. Start a fresh process."
        )
    app.load_visualization_model()
    if audio:
        app.load_dystream_model()
        if app._dystream_ema is not None:
            raise RuntimeError(
                "Use the documented GPT-Live version with DYSTREAM_FOLD_EMA support"
            )
    return app
