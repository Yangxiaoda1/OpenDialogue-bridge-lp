"""Download mode 3 ASR and official TTS assets from pinned upstream revisions."""

import argparse
from pathlib import Path

MODELS = (
    ("funasr/paraformer-zh-streaming", "609a2e83fe06c4db306c117e908b7bccbfade6f6"),
    ("openbmb/VoxCPM2", "32279effe8c19989596f05d353d1447f51d9e915"),
)

if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3] / "hf"
    )
    parser.add_argument("--asr-only", action="store_true")
    args = parser.parse_args()
    for repo, revision in MODELS[:1] if args.asr_only else MODELS:
        snapshot_download(
            repo,
            revision=revision,
            local_dir=args.root / repo.split("/")[-1],
            ignore_patterns=["example/*", "fig/*"],
        )
