"""Quantitative ablation benchmark for IAG-Net CV improvements (1, 3, and 4).

Evaluates:
1. Auto-Orientation Alignment (Improvement 1) under random Y-axis rotations on PIAD.
2. Occlusion-Aware 2D Inpainting (Improvement 3) on controlled object occlusions (PSNR / SSIM)
   and optional real rembg human-occlusion coverage.
3. Multi-Image Affordance Aggregation (Improvement 4) comparing K=1 vs K=3 vs K=5 on PIAD.

Usage:
    python scripts/eval_improvements.py --setting seen --task all --limit 30 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_yolo_iag_pipeline import (  # noqa: E402
    METRIC_KEYS,
    delta_metrics,
    image_meta,
    match_by_stem,
    mean_metrics,
)
from utils import demo_backend as db  # noqa: E402
from utils.affordance_enhancements import (  # noqa: E402
    fuse_multi_image_predictions,
    run_auto_rotation_inference,
)
from utils.image_to_3d import (  # noqa: E402
    inpaint_occluded_rgba,
    occlusion_ratio,
    preprocess_object_with_info,
    rotate_points,
)


def _read_lines(path: Path) -> list[str]:
    return [ln.strip().replace("\\", "/") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _evenly_spaced_indices(total: int, limit: int) -> list[int]:
    if limit <= 0 or limit >= total:
        return list(range(total))
    return [int(i) for i in np.linspace(0, total - 1, limit, dtype=int)]


def _load_split(setting: str) -> tuple[list[str], list[str], list[str]]:
    data_dir = ROOT / "Data" / setting.capitalize()
    imgs = _read_lines(data_dir / "Img_Test.txt")
    boxes = match_by_stem(imgs, _read_lines(data_dir / "Box_Test.txt"))
    points = _read_lines(data_dir / "Point_Test.txt")
    assert len(imgs) == len(points), "Img/Point test lists must be index-aligned"
    return imgs, boxes, points


def _load_pc_cached(pc_cache: dict[str, dict[str, Any]], pp: str) -> dict[str, Any]:
    if pp not in pc_cache:
        pc_cache[pp] = db.parse_point_cloud((ROOT / pp).read_bytes(), pp)
    return pc_cache[pp]


def _fmt(val: float | None, pct: bool = False) -> str:
    if val is None:
        return "   n/a"
    return f"{val * 100:6.2f}%" if pct else f"{val:7.4f}"


def eval_rotation(
    model: Any,
    device: str,
    imgs: list[str],
    boxes: list[str],
    points: list[str],
    indices: list[int],
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark Improvement 1: recover canonical Y orientation on randomly rotated point clouds."""
    rng = np.random.default_rng(seed)
    pc_cache: dict[str, dict[str, Any]] = {}
    rows_canon: list[dict[str, float | None]] = []
    rows_rot: list[dict[str, float | None]] = []
    rows_auto: list[dict[str, float | None]] = []
    recovered = 0

    t0 = time.perf_counter()
    for step, idx in enumerate(indices, start=1):
        ip, bp, pp = imgs[idx], boxes[idx], points[idx]
        img = Image.open(ROOT / ip).convert("RGB")
        gt_obj, gt_sub, gt_has = db.parse_labelme_json((ROOT / bp).read_bytes(), *img.size)
        _, aff = image_meta(ip)
        pc = _load_pc_cached(pc_cache, pp)
        gt_scores = pc["gt_matrix"][:, db.AFFORDANCE_LABELS.index(aff)]

        applied_rot = float(rng.choice([90.0, 180.0, 270.0]))
        rot_coords = rotate_points(pc["coords"], 0.0, applied_rot, 0.0)

        sc_c, _, _ = db.run_iag_inference(model, device, img, pc["coords"], gt_obj, gt_sub, gt_has)
        sc_r, _, _ = db.run_iag_inference(model, device, img, rot_coords, gt_obj, gt_sub, gt_has)
        auto_res = run_auto_rotation_inference(
            model, device, img, rot_coords, gt_obj, gt_sub, gt_has, strategy="max_prob"
        )

        rows_canon.append(db.compute_grounding_metrics(sc_c, gt_scores))
        rows_rot.append(db.compute_grounding_metrics(sc_r, gt_scores))
        rows_auto.append(db.compute_grounding_metrics(auto_res["pred_scores"], gt_scores))
        if (int(round(applied_rot + auto_res["best_angle"])) % 360) == 0:
            recovered += 1

        if step % 10 == 0 or step == len(indices):
            print(f"  [rotation {step}/{len(indices)}] {time.perf_counter() - t0:.1f}s", flush=True)

    m_canon = mean_metrics(rows_canon)
    m_rot = mean_metrics(rows_rot)
    m_auto = mean_metrics(rows_auto)
    return {
        "n_samples": len(indices),
        "angle_recovery_rate": float(recovered / max(1, len(indices))),
        "canonical_0deg": m_canon,
        "rotated_baseline": m_rot,
        "rotated_auto_rot_max_prob": m_auto,
        "delta_auto_minus_rotated": delta_metrics(m_rot, m_auto),
    }


def eval_multi_image(
    model: Any,
    device: str,
    imgs: list[str],
    boxes: list[str],
    points: list[str],
    indices: list[int],
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark Improvement 4: K=1 vs K=3 (mean / consensus) vs K=5 (consensus)."""
    groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for ip, bp in zip(imgs, boxes):
        groups[image_meta(ip)].append((ip, bp))

    pc_cache: dict[str, dict[str, Any]] = {}
    modes = ("k1_baseline", "k3_mean", "k3_consensus_weighted", "k5_consensus_weighted")
    rows: dict[str, list[dict[str, float | None]]] = {m: [] for m in modes}
    cls_hits: dict[str, int] = {m: 0 for m in modes}

    t0 = time.perf_counter()
    for step, idx in enumerate(indices, start=1):
        ip, bp, pp = imgs[idx], boxes[idx], points[idx]
        cls_name, aff = image_meta(ip)
        aff_idx = db.AFFORDANCE_LABELS.index(aff)
        pc = _load_pc_cached(pc_cache, pp)
        gt_scores = pc["gt_matrix"][:, aff_idx]

        pool = [pair for pair in groups[(cls_name, aff)] if pair[0] != ip]
        rng = np.random.default_rng(seed + idx)
        if pool:
            take = min(4, len(pool))
            chosen = [pool[int(j)] for j in rng.choice(len(pool), size=take, replace=False)]
        else:
            chosen = []

        sample_pairs = [(ip, bp), *chosen]
        scores_list: list[np.ndarray] = []
        probs_list: list[np.ndarray] = []
        for sip, sbp in sample_pairs:
            im = Image.open(ROOT / sip).convert("RGB")
            ob, sb, hs = db.parse_labelme_json((ROOT / sbp).read_bytes(), *im.size)
            sc, pr, _ = db.run_iag_inference(model, device, im, pc["coords"], ob, sb, hs)
            scores_list.append(sc)
            probs_list.append(pr)

        k3_n = min(3, len(scores_list))
        f_k3_mean = fuse_multi_image_predictions(scores_list[:k3_n], probs_list[:k3_n], strategy="mean")
        f_k3_w = fuse_multi_image_predictions(
            scores_list[:k3_n], probs_list[:k3_n], strategy="consensus_weighted"
        )
        f_k5_w = fuse_multi_image_predictions(scores_list, probs_list, strategy="consensus_weighted")

        mode_outputs = {
            "k1_baseline": (scores_list[0], probs_list[0]),
            "k3_mean": (f_k3_mean["pred_scores"], f_k3_mean["aff_probs"]),
            "k3_consensus_weighted": (f_k3_w["pred_scores"], f_k3_w["aff_probs"]),
            "k5_consensus_weighted": (f_k5_w["pred_scores"], f_k5_w["aff_probs"]),
        }
        for mname, (sc, pr) in mode_outputs.items():
            rows[mname].append(db.compute_grounding_metrics(sc, gt_scores))
            if int(np.argmax(pr)) == aff_idx:
                cls_hits[mname] += 1

        if step % 10 == 0 or step == len(indices):
            print(f"  [multi_image {step}/{len(indices)}] {time.perf_counter() - t0:.1f}s", flush=True)

    summary = {
        m: {
            **mean_metrics(rows[m]),
            "cls_acc": float(cls_hits[m] / max(1, len(indices))),
        }
        for m in modes
    }
    return {
        "n_samples": len(indices),
        **summary,
        "delta_k3_weighted_minus_k1": delta_metrics(summary["k1_baseline"], summary["k3_consensus_weighted"]),
        "delta_k5_weighted_minus_k1": delta_metrics(summary["k1_baseline"], summary["k5_consensus_weighted"]),
    }


def eval_inpainting(
    imgs: list[str],
    boxes: list[str],
    indices: list[int],
    real_rembg: bool = False,
) -> dict[str, Any]:
    """Benchmark Improvement 3: PSNR & SSIM reconstruction of occluded object interiors."""
    import cv2
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    psnrs: dict[str, list[float]] = {"no_inpaint_hole": [], "inpaint_telea": [], "inpaint_ns": []}
    ssims: dict[str, list[float]] = {"no_inpaint_hole": [], "inpaint_telea": [], "inpaint_ns": []}
    occ_fracs: list[float] = []

    for idx in indices:
        ip, bp = imgs[idx], boxes[idx]
        img = Image.open(ROOT / ip).convert("RGB")
        gt_obj, _, _ = db.parse_labelme_json((ROOT / bp).read_bytes(), *img.size)
        crop = img.crop(tuple(gt_obj))
        cw, ch = crop.size
        if cw < 32 or ch < 32:
            continue

        # Synthetic central ellipse occlusion (~15% of object box interior) where GT RGB is known.
        mask = np.zeros((ch, cw), dtype=np.uint8)
        cv2.ellipse(
            mask,
            (cw // 2, ch // 2),
            (max(4, int(cw * 0.22)), max(4, int(ch * 0.22))),
            0,
            0,
            360,
            255,
            -1,
        )
        occ_fracs.append(float((mask > 0).mean()))
        human_img = Image.fromarray(mask, "L")
        gt_rgb = np.asarray(crop, dtype=np.uint8)
        rgba = Image.fromarray(np.dstack([gt_rgb, np.full((ch, cw), 255, dtype=np.uint8)]), "RGBA")

        hole_rgb = gt_rgb.copy()
        hole_rgb[mask > 0] = 255  # white fill after subtract_mask + square_pad_rgba

        telea_rgba, _ = inpaint_occluded_rgba(rgba, human_img, method="telea", radius=5, dilate_px=0)
        ns_rgba, _ = inpaint_occluded_rgba(rgba, human_img, method="ns", radius=5, dilate_px=0)
        variants = {
            "no_inpaint_hole": hole_rgb,
            "inpaint_telea": np.asarray(telea_rgba)[..., :3],
            "inpaint_ns": np.asarray(ns_rgba)[..., :3],
        }
        for name, rec in variants.items():
            psnrs[name].append(float(peak_signal_noise_ratio(gt_rgb, rec, data_range=255)))
            ssims[name].append(float(structural_similarity(gt_rgb, rec, channel_axis=2, data_range=255)))

    report: dict[str, Any] = {
        "n_samples": len(occ_fracs),
        "mean_synthetic_occlusion_ratio": float(np.mean(occ_fracs)) if occ_fracs else 0.0,
        "methods": {
            name: {
                "psnr_db": float(np.mean(psnrs[name])) if psnrs[name] else None,
                "ssim": float(np.mean(ssims[name])) if ssims[name] else None,
            }
            for name in ("no_inpaint_hole", "inpaint_telea", "inpaint_ns")
        },
    }

    if real_rembg:
        real_records = []
        for idx in indices:
            ip, bp = imgs[idx], boxes[idx]
            img = Image.open(ROOT / ip).convert("RGB")
            gt_obj, gt_sub, gt_has = db.parse_labelme_json((ROOT / bp).read_bytes(), *img.size)
            if occlusion_ratio(gt_obj, gt_sub, gt_has) < 0.20:
                continue
            _, info = preprocess_object_with_info(
                img, gt_obj, remove_human=True, inpaint_occlusion=True, inpaint_method="telea"
            )
            real_records.append(
                {
                    "img": ip,
                    "inpainted_pixels": info.get("inpainted_pixels", 0),
                    "occluded_ratio_fg": info.get("occluded_ratio_fg", 0.0),
                }
            )
            if len(real_records) >= 10:
                break
        report["real_rembg_samples"] = len(real_records)
        report["real_mean_inpainted_pixels"] = (
            float(np.mean([r["inpainted_pixels"] for r in real_records])) if real_records else 0.0
        )
        report["real_mean_occluded_ratio_fg"] = (
            float(np.mean([r["occluded_ratio_fg"] for r in real_records])) if real_records else 0.0
        )
    return report


def _print_metric_table(title: str, rows: list[tuple[str, dict[str, float | None]]]) -> None:
    print(f"\n=== {title} ===")
    extra = "cls_acc" if any("cls_acc" in r for _, r in rows) else ""
    print(f"{'Variant':26s}" + "".join(f"{k:>10s}" for k in METRIC_KEYS) + (f"{extra:>10s}" if extra else ""))
    for label, row in rows:
        line = f"{label:26s}" + "".join(f"{_fmt(row.get(k)):>10s}" for k in METRIC_KEYS)
        if extra:
            line += f"{_fmt(row.get('cls_acc'), pct=True):>10s}"
        print(line)


def run(args: argparse.Namespace) -> dict[str, Any]:
    imgs, boxes, points = _load_split(args.setting)
    indices = _evenly_spaced_indices(len(imgs), args.limit)
    iag_path = Path(args.iag) if args.iag else ROOT / "ckpts" / f"IAG_{args.setting.capitalize()}.pt"
    out_path = Path(args.out) if args.out else ROOT / "runs" / f"eval_improvements_{args.setting}.json"

    need_iag = args.task in ("rotation", "multi_image", "all")
    model = db.load_iag_model(str(iag_path), args.device) if need_iag else None

    report: dict[str, Any] = {
        "setting": args.setting,
        "task": args.task,
        "n_samples": len(indices),
        "seed": args.seed,
        "device": args.device,
    }
    print(f"setting={args.setting} task={args.task} samples={len(indices)}/{len(imgs)} device={args.device}")

    if args.task in ("rotation", "all"):
        rot_res = eval_rotation(model, args.device, imgs, boxes, points, indices, seed=args.seed)
        report["rotation"] = rot_res
        _print_metric_table(
            f"Improvement 1: Auto-Rotation (recovery={rot_res['angle_recovery_rate'] * 100:.1f}%)",
            [
                ("canonical_0deg", rot_res["canonical_0deg"]),
                ("rotated_baseline", rot_res["rotated_baseline"]),
                ("auto_rot_max_prob", rot_res["rotated_auto_rot_max_prob"]),
                ("delta (auto - rotated)", rot_res["delta_auto_minus_rotated"]),
            ],
        )

    if args.task in ("multi_image", "all"):
        mi_res = eval_multi_image(model, args.device, imgs, boxes, points, indices, seed=args.seed)
        report["multi_image"] = mi_res
        _print_metric_table(
            "Improvement 4: Multi-Image Aggregation",
            [
                ("K=1 (baseline)", mi_res["k1_baseline"]),
                ("K=3 (mean)", mi_res["k3_mean"]),
                ("K=3 (consensus_weighted)", mi_res["k3_consensus_weighted"]),
                ("K=5 (consensus_weighted)", mi_res["k5_consensus_weighted"]),
                ("delta (K3_w - K1)", mi_res["delta_k3_weighted_minus_k1"]),
                ("delta (K5_w - K1)", mi_res["delta_k5_weighted_minus_k1"]),
            ],
        )

    if args.task in ("inpainting", "all"):
        inp_res = eval_inpainting(imgs, boxes, indices, real_rembg=args.real_rembg)
        report["inpainting"] = inp_res
        print(
            f"\n=== Improvement 3: Occlusion-Aware 2D Inpainting "
            f"(n={inp_res['n_samples']}, mask={inp_res['mean_synthetic_occlusion_ratio'] * 100:.1f}%) ==="
        )
        print(f"{'Method':22s}{'PSNR (dB)':>12s}{'SSIM':>10s}")
        for mname, vals in inp_res["methods"].items():
            psnr = f"{vals['psnr_db']:.2f}" if vals["psnr_db"] is not None else "n/a"
            ssim = f"{vals['ssim']:.4f}" if vals["ssim"] is not None else "n/a"
            print(f"{mname:22s}{psnr:>12s}{ssim:>10s}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {out_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=["seen", "unseen"], default="seen")
    ap.add_argument("--task", choices=["rotation", "multi_image", "inpainting", "all"], default="all")
    ap.add_argument("--limit", type=int, default=30, help="0 = all images")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iag", default=None)
    ap.add_argument("--real-rembg", action="store_true", help="also evaluate real rembg human-mask occlusion coverage")
    ap.add_argument("--out", default=None)
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
