"""Fetch third-party pieces that are not stored in the repo.

    python scripts/setup_third_party.py             # TripoSR code + weights
    python scripts/setup_third_party.py --prefetch  # also download rembg + Point-E weights now

Without TripoSR the demo falls back to Point-E; rembg and Point-E weights are otherwise
downloaded automatically on first use (into ckpts/rembg and ckpts/point_e).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRIPOSR_REPO = "https://github.com/VAST-AI-Research/TripoSR"
TRIPOSR_COMMIT = "107cefdc244c39106fa830359024f6a2f1c78871"
TRIPOSR_DIR = ROOT / "third_party" / "TripoSR"
TRIPOSR_CKPT = ROOT / "ckpts" / "triposr"


def setup_triposr_code() -> None:
    if (TRIPOSR_DIR / "tsr" / "system.py").is_file():
        print(f"[ok] TripoSR code: {TRIPOSR_DIR}")
        return
    TRIPOSR_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"[..] cloning {TRIPOSR_REPO} @ {TRIPOSR_COMMIT[:7]}")
    subprocess.run(["git", "clone", TRIPOSR_REPO, str(TRIPOSR_DIR)], check=True)
    subprocess.run(["git", "-C", str(TRIPOSR_DIR), "checkout", "-q", TRIPOSR_COMMIT], check=True)


def setup_triposr_weights() -> None:
    from huggingface_hub import hf_hub_download

    for name in ("config.yaml", "model.ckpt"):
        if (TRIPOSR_CKPT / name).is_file():
            print(f"[ok] {TRIPOSR_CKPT / name}")
            continue
        print(f"[..] downloading stabilityai/TripoSR/{name}")
        hf_hub_download("stabilityai/TripoSR", name, local_dir=str(TRIPOSR_CKPT))


def prefetch_other_weights() -> None:
    from utils.image_to_3d import DEFAULT_REMBG, _rembg_session

    for model in (DEFAULT_REMBG, "u2net_human_seg"):
        print(f"[..] rembg {model}")
        _rembg_session(model)

    import torch
    from point_e.models.download import load_checkpoint

    for name in ("base40M", "upsample"):
        print(f"[..] Point-E {name}")
        load_checkpoint(name, torch.device("cpu"), cache_dir=str(ROOT / "ckpts" / "point_e"))
    import clip

    print("[..] CLIP ViT-L/14")
    clip.load("ViT-L/14", device="cpu", download_root=str(ROOT / "ckpts" / "point_e"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-triposr", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="also download rembg + Point-E weights")
    args = ap.parse_args()
    if not args.skip_triposr:
        setup_triposr_code()
        setup_triposr_weights()
    if args.prefetch:
        prefetch_other_weights()
    from utils.image_to_3d import triposr_available

    print(f"TripoSR available: {triposr_available()}")


if __name__ == "__main__":
    main()
