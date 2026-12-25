"""Release checksums and an explicit, optional LivePortrait downloader."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

BRIDGE_FILE = "bridge_lp_joint_step20000.pt"
BRIDGE_STEP = 20000
LISTENER_FILE = "step_001500.pt"
LISTENER_SHA = "c6e9d2e7cc82ff84a419d78d0c7ae85d56adb2540f147de24e5ec44209afc466"
BRIDGE_SHA = "df9395830bdb06752a2c1f6f20b853b790f24b10a72c330b661854700ee18472"
LP_REV = "82a4fa6735ca58432b6ce39301b4b9ee066dea47"
LP_URL = f"https://huggingface.co/KlingTeam/LivePortrait/resolve/{LP_REV}/liveportrait/base_models/"
WEIGHT_SHA = {
    "appearance_feature_extractor.pth": "5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5",
    "motion_extractor.pth": "251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5",
}


TRAIN_SHA = {
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "vggface2.pt": "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b",
    "warping_module.pth": "2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282",
    "spade_generator.pth": "4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee",
}
EXTRA_URL = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "vggface2.pt": "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
}


def check(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(
            f"Unexpected SHA256 for {path}. Check the release and download."
        )


def paths(bridge=None, lp_dir=None):
    package_root = Path(__file__).resolve().parents[1]
    default_hf = package_root.parent / "hf"
    bridge = bridge or os.getenv("BRIDGE_CKPT", str(default_hf / BRIDGE_FILE))
    lp_dir = lp_dir or os.getenv("LP_WEIGHTS", str(default_hf / "liveportrait"))
    return Path(bridge).expanduser(), Path(lp_dir).expanduser()


def listener_path(path=None):
    default = Path(__file__).resolve().parents[2] / "hf" / LISTENER_FILE
    return Path(path or os.getenv("RGLA_CKPT") or default).expanduser()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true", help="Fetch missing assets")
    cli.add_argument(
        "--training",
        action="store_true",
        help="Prepare training assets instead of checking Joint 20K",
    )
    cli.add_argument("--listener", action="store_true", help="Also verify RGLA 1500")
    cli.add_argument("--lp-dir")
    cli.add_argument("--bridge")
    args = cli.parse_args()
    bridge, folder = paths(args.bridge, args.lp_dir)
    if args.download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, digest in (WEIGHT_SHA | (TRAIN_SHA if args.training else {})).items():
        path = folder / name
        if args.download and not path.exists():
            print("Downloading", name, flush=True)
            with NamedTemporaryFile(dir=folder, delete=False) as stream:
                tmp = Path(stream.name)
            try:
                with (
                    urlopen(
                        EXTRA_URL.get(name, LP_URL + name), timeout=120
                    ) as response,
                    tmp.open("wb") as f,
                ):
                    shutil.copyfileobj(response, f)
                check(tmp, digest)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        check(path, digest)
        print("OK", path)
    if args.listener:
        check(listener_path(), LISTENER_SHA)
        print("OK", listener_path(), "(RGLA 1500)")
    if args.training:
        return
    check(bridge, BRIDGE_SHA)
    print("OK", bridge, f"(step {BRIDGE_STEP})")


if __name__ == "__main__":
    main()
