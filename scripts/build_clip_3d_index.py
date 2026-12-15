"""Build the Multi-View CLIP 3D Shape Retrieval index from clean PIAD point clouds.

Usage:
    python scripts/build_clip_3d_index.py --max-per-class 40 --output ckpts/clip_3d_index.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.clip_3d_retrieval import (  # noqa: E402
    DEFAULT_CLIP_MODEL,
    DEFAULT_YAW_ANGLES,
    build_retrieval_index,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CLIP multi-view 3D retrieval index for PIAD")
    parser.add_argument("--split-dir", default="Data/Seen/Point/Train", help="Gallery point cloud root relative to repo")
    parser.add_argument("--max-per-class", type=int, default=40, help="Maximum 3D shapes indexed per object class")
    parser.add_argument("--output", default="ckpts/clip_3d_index.npz", help="Output .npz index file")
    parser.add_argument("--model", default=DEFAULT_CLIP_MODEL, help="CLIP vision backbone name")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu or cuda)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    parser.add_argument(
        "--yaw-angles",
        type=float,
        nargs="+",
        default=list(DEFAULT_YAW_ANGLES),
        help="Yaw angles (deg) around +Y for multi-view rendering",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    index = build_retrieval_index(
        root_dir=ROOT,
        output_path=out_path,
        split_dir=args.split_dir,
        max_per_class=args.max_per_class,
        yaw_angles=tuple(args.yaw_angles),
        model_name=args.model,
        device=args.device,
        seed=args.seed,
        verbose=True,
    )
    print(
        f"Index verified: {len(index['paths'])} shapes, "
        f"{index['view_embs'].shape[1]} views/shape, "
        f"{len(index['class_names'])} classes.",
        flush=True,
    )


if __name__ == "__main__":
    main()
