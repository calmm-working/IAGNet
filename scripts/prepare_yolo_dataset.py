"""Convert PIAD LabelMe boxes into an Ultralytics YOLO dataset (2 classes: subject, object).

Usage:
    python scripts/prepare_yolo_dataset.py --setting seen|unseen|combined
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = {"subject": 0, "object": 1}
MIN_BOX_PX = 2.0


def labelme_to_yolo_lines(data: dict, width: int, height: int) -> tuple[list[str], dict[str, int]]:
    """Return YOLO label lines and per-class counts for one LabelMe JSON dict."""
    lines: list[str] = []
    stats = {"subject": 0, "object": 0, "skipped": 0}
    W, H = float(width), float(height)
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        pts = shape.get("points") or []
        if label not in CLASS_MAP or shape.get("shape_type", "rectangle") != "rectangle" or len(pts) < 2:
            stats["skipped"] += 1
            continue
        (x1, y1), (x2, y2) = pts[0][:2], pts[1][:2]
        x_min, x_max = max(0.0, min(x1, x2)), min(W, max(x1, x2))
        y_min, y_max = max(0.0, min(y1, y2)), min(H, max(y1, y2))
        if x_max - x_min < MIN_BOX_PX or y_max - y_min < MIN_BOX_PX:
            stats["skipped"] += 1
            continue
        xc, yc = (x_min + x_max) / 2.0 / W, (y_min + y_max) / 2.0 / H
        bw, bh = (x_max - x_min) / W, (y_max - y_min) / H
        lines.append(f"{CLASS_MAP[label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        stats[label] += 1
    return lines, stats


SETTINGS = {
    "seen": (["Seen"], ["Seen"]),
    "unseen": (["Unseen"], ["Unseen"]),
    "combined": (["Seen", "Unseen"], ["Seen", "Unseen"]),
}


Key = tuple[str, str, str]  # (setting, split, lower-cased stem)


def select_split_stems(setting: str, list_stems: Callable[[str, str], list[str]]) -> tuple[list[Key], list[Key]]:
    """Return ordered (train, val) keys ``(setting, split, stem)``.

    Keys are per setting on purpose: in PIAD the same stem in Seen and Unseen is a different
    image in 82 of 83 cases, so stems must never be merged across settings.
    """
    train_settings, val_settings = SETTINGS[setting]
    train = list(dict.fromkeys((st, "Train", s) for st in train_settings for s in list_stems(st, "Train")))
    val = list(dict.fromkeys((st, "Test", s) for st in val_settings for s in list_stems(st, "Test")))
    return train, val


def dest_stem(setting: str, src_setting: str, stem: str) -> str:
    """Output file stem; ``combined`` prefixes the source setting so same-named images don't collide."""
    return f"{src_setting}_{stem}" if setting == "combined" else stem


def _read_lines(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_pair_index(root: Path) -> dict[tuple[str, str], dict[str, tuple[Path, Path]]]:
    """Map (setting, split) -> {stem: (img_path, json_path)} matched by lower-cased stem."""
    index: dict[tuple[str, str], dict[str, tuple[Path, Path]]] = {}
    for setting in ("Seen", "Unseen"):
        for split in ("Train", "Test"):
            base = root / "Data" / setting
            imgs = _read_lines(base / f"Img_{split}.txt")
            boxes = {Path(b).stem.lower(): b for b in _read_lines(base / f"Box_{split}.txt")}
            pairs = {}
            for img in imgs:
                stem = Path(img).stem.lower()
                if stem in boxes:
                    pairs[stem] = (root / img, root / boxes[stem])
            index[(setting, split)] = pairs
    return index


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return
        raise FileExistsError(f"Stem collision with different content: {dst}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_split(name: str, keys: list[Key], index: dict[tuple[str, str], dict[str, tuple[Path, Path]]],
                out: Path, setting: str) -> dict[str, int]:
    img_dir, lbl_dir = out / "images" / name, out / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    totals = {"images": 0, "subject": 0, "object": 0, "no_subject": 0, "empty": 0, "skipped": 0}
    for src_setting, split, stem in keys:
        img_path, json_path = index[(src_setting, split)][stem]
        out_stem = dest_stem(setting, src_setting, img_path.stem)
        with Image.open(img_path) as im:
            w, h = im.size
        data = json.loads(json_path.read_text(encoding="utf-8"))
        lines, st = labelme_to_yolo_lines(data, w, h)
        _link_or_copy(img_path, img_dir / f"{out_stem}{img_path.suffix}")
        (lbl_dir / f"{out_stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        totals["images"] += 1
        totals["subject"] += st["subject"]
        totals["object"] += st["object"]
        totals["skipped"] += st["skipped"]
        totals["no_subject"] += int(st["subject"] == 0)
        totals["empty"] += int(not lines)
    return totals


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setting", choices=sorted(SETTINGS), default="seen")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    out = (args.out or ROOT / "datasets" / f"piad_yolo_{args.setting}").resolve()
    index = build_pair_index(ROOT)
    train, val = select_split_stems(args.setting, lambda st, sp: list(index[(st, sp)].keys()))
    train_files = {index[(st, sp)][k][0].resolve() for st, sp, k in train}
    val_files = {index[(st, sp)][k][0].resolve() for st, sp, k in val}
    assert not train_files & val_files, "train/val share an image file"

    stats = {"train": write_split("train", train, index, out, args.setting),
             "val": write_split("val", val, index, out, args.setting)}
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: subject\n  1: object\n",
        encoding="utf-8",
    )
    for name, st in stats.items():
        print(f"[{name}] " + ", ".join(f"{k}={v}" for k, v in st.items()))
    print(f"data.yaml -> {out / 'data.yaml'}")
    bad = sum(s["empty"] for s in stats.values())
    if bad:
        print(f"ERROR: {bad} empty label files", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
