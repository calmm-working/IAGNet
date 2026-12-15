"""Quantitative evaluation for Multi-View CLIP 3D Shape Retrieval on PIAD.

Measures:
1. Retrieval accuracy & geometry alignment on Data/Seen/Test (zero leakage vs Train index):
   - Top-1 / Top-3 / Top-5 Object Class Accuracy
   - Mean Reciprocal Rank (MRR@5)
   - Mean Symmetric Chamfer Distance (Retrieved Top-1 vs Ground-Truth 3D)
   - Average Query Latency (ms)
   - Ablation across alpha_semantic (0.0 Pure Visual vs 0.5 Hybrid Visual+Semantic)
2. Downstream IAG-Net 3D Affordance Grounding comparison:
   - Ground-Truth 3D vs Retrieved Top-1 3D (plus optional YOLO auto-boxes)

Usage:
    python scripts/eval_clip_3d_retrieval.py --limit 60 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_yolo_iag_pipeline import (  # noqa: E402
    delta_metrics,
    image_meta,
    match_by_stem,
    mean_metrics,
)
from utils import demo_backend as db  # noqa: E402
from utils.clip_3d_retrieval import (  # noqa: E402
    _normalize_unit_sphere,
    chamfer_distance_np,
    encode_images_clip,
    load_retrieval_index,
    prepare_query_crop,
    retrieve_3d_point_clouds,
)


def _read_lines(path: Path) -> list[str]:
    return [ln.strip().replace("\\", "/") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _evenly_spaced_indices(total: int, limit: int) -> list[int]:
    if limit <= 0 or limit >= total:
        return list(range(total))
    return [int(i) for i in np.linspace(0, total - 1, limit, dtype=int)]


def _load_seen_test() -> tuple[list[str], list[str], list[str]]:
    data_dir = ROOT / "Data" / "Seen"
    imgs = _read_lines(data_dir / "Img_Test.txt")
    boxes = match_by_stem(imgs, _read_lines(data_dir / "Box_Test.txt"))
    points = _read_lines(data_dir / "Point_Test.txt")
    assert len(imgs) == len(points), "Img/Point test lists must be index-aligned"
    return imgs, boxes, points


def _load_pc_cached(pc_cache: dict[str, dict[str, Any]], rel_path: str) -> dict[str, Any]:
    if rel_path not in pc_cache:
        pc_cache[rel_path] = db.parse_point_cloud((ROOT / rel_path).read_bytes(), rel_path)
    return pc_cache[rel_path]


def _transfer_gt_nn(ret_coords: np.ndarray, gt_coords: np.ndarray, gt_scores: np.ndarray) -> np.ndarray:
    """Transfer GT affordance labels onto retrieved 3D coordinates via 3D NN."""
    ret_norm = _normalize_unit_sphere(ret_coords)
    gt_norm = _normalize_unit_sphere(gt_coords)
    _, nn_idx = cKDTree(gt_norm).query(ret_norm, k=1)
    return gt_scores[nn_idx]


def evaluate_retrieval(
    index: dict[str, Any],
    imgs: list[str],
    boxes: list[str],
    points: list[str],
    indices: list[int],
    alphas: tuple[float, ...] = (0.0, 0.5),
    device: str = "cpu",
    iag_ckpt: Path | None = None,
) -> dict[str, Any]:
    pc_cache: dict[str, dict[str, Any]] = {}

    # Pre-encode query crops once after timing un-cached queries for alpha=0.5
    query_embs: dict[int, np.ndarray] = {}
    retrieval_by_alpha: dict[str, dict[str, Any]] = {}
    top1_paths_main: dict[int, str] = {}

    for alpha in alphas:
        top1_hits = 0
        top3_hits = 0
        top5_hits = 0
        rr_sum = 0.0
        cds: list[float] = []
        latencies_ms: list[float] = []

        for idx in indices:
            ip, bp, pp = imgs[idx], boxes[idx], points[idx]
            cls_name, _ = image_meta(ip)
            im = Image.open(ROOT / ip).convert("RGB")
            gt_obj, _, _ = db.parse_labelme_json((ROOT / bp).read_bytes(), *im.size)
            gt_pc = _load_pc_cached(pc_cache, pp)

            if idx not in query_embs:
                # Measure full query latency (CLIP encode + similarity ranking)
                res = retrieve_3d_point_clouds(
                    im, gt_obj, index, top_k=5, alpha_semantic=alpha, device=device
                )
                query_crop = prepare_query_crop(im, gt_obj)
                query_embs[idx] = encode_images_clip(
                    [query_crop], model_name=index["model_name"], device=device, batch_size=1
                )[0]
            else:
                res = retrieve_3d_point_clouds(
                    im,
                    gt_obj,
                    index,
                    top_k=5,
                    alpha_semantic=alpha,
                    device=device,
                    query_emb=query_embs[idx],
                )

            latencies_ms.append(res["elapsed_ms"])
            results = res["results"]
            cand_classes = [r["object_cls"] for r in results]

            if cand_classes and cand_classes[0] == cls_name:
                top1_hits += 1
            if cls_name in cand_classes[:3]:
                top3_hits += 1
            if cls_name in cand_classes[:5]:
                top5_hits += 1
            for rank_i, c in enumerate(cand_classes[:5], start=1):
                if c == cls_name:
                    rr_sum += 1.0 / rank_i
                    break

            top1_path = results[0]["path"]
            if abs(alpha - 0.5) < 1e-6 or not top1_paths_main:
                top1_paths_main[idx] = top1_path
            ret_pc = _load_pc_cached(pc_cache, top1_path)
            cds.append(chamfer_distance_np(ret_pc["coords"], gt_pc["coords"]))

        n = max(1, len(indices))
        retrieval_by_alpha[f"alpha_{alpha:.1f}"] = {
            "alpha_semantic": float(alpha),
            "n_samples": len(indices),
            "top1_cls_acc": float(top1_hits / n),
            "top3_cls_acc": float(top3_hits / n),
            "top5_cls_acc": float(top5_hits / n),
            "mrr_at_5": float(rr_sum / n),
            "mean_chamfer_distance": float(np.mean(cds)) if cds else None,
            "avg_query_ms": float(np.mean(latencies_ms)) if latencies_ms else None,
        }

    report: dict[str, Any] = {
        "setting": "seen",
        "gallery_size": len(index["paths"]),
        "gallery_views": int(index["view_embs"].shape[1]),
        "n_samples": len(indices),
        "retrieval": retrieval_by_alpha,
    }

    if iag_ckpt is not None and iag_ckpt.is_file():
        model = db.load_iag_model(str(iag_ckpt), device)
        rows_gt: list[dict[str, float | None]] = []
        rows_ret: list[dict[str, float | None]] = []
        cls_hits_gt = 0
        cls_hits_ret = 0

        for idx in indices:
            ip, bp, pp = imgs[idx], boxes[idx], points[idx]
            _, aff = image_meta(ip)
            aff_idx = db.AFFORDANCE_LABELS.index(aff)
            im = Image.open(ROOT / ip).convert("RGB")
            gt_obj, gt_sub, gt_has = db.parse_labelme_json((ROOT / bp).read_bytes(), *im.size)

            gt_pc = _load_pc_cached(pc_cache, pp)
            gt_scores = gt_pc["gt_matrix"][:, aff_idx]
            sc_gt, pr_gt, _ = db.run_iag_inference(model, device, im, gt_pc["coords"], gt_obj, gt_sub, gt_has)
            rows_gt.append(db.compute_grounding_metrics(sc_gt, gt_scores))
            if int(np.argmax(pr_gt)) == aff_idx:
                cls_hits_gt += 1

            ret_pc = _load_pc_cached(pc_cache, top1_paths_main[idx])
            sc_ret, pr_ret, _ = db.run_iag_inference(model, device, im, ret_pc["coords"], gt_obj, gt_sub, gt_has)
            transferred_gt = _transfer_gt_nn(ret_pc["coords"], gt_pc["coords"], gt_scores)
            rows_ret.append(db.compute_grounding_metrics(sc_ret, transferred_gt))
            if int(np.argmax(pr_ret)) == aff_idx:
                cls_hits_ret += 1

        n = max(1, len(indices))
        m_gt = {**mean_metrics(rows_gt), "cls_acc": float(cls_hits_gt / n)}
        m_ret = {**mean_metrics(rows_ret), "cls_acc": float(cls_hits_ret / n)}
        report["downstream_iag"] = {
            "gt_label_transfer": "3D unit-sphere nearest neighbor from GT 3D",
            "ground_truth_3d": m_gt,
            "retrieved_top1_3d": m_ret,
            "delta_ret_minus_gt": {**delta_metrics(m_gt, m_ret), "cls_acc": float(m_ret["cls_acc"] - m_gt["cls_acc"])},
        }

    return report


def _fmt(v: float | None, pct: bool = False) -> str:
    if v is None:
        return "   n/a"
    return f"{v * 100:6.2f}%" if pct else f"{v:7.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Multi-View CLIP 3D Retrieval on PIAD")
    parser.add_argument("--index", default="ckpts/clip_3d_index.npz")
    parser.add_argument("--ckpt", default="ckpts/IAG_Seen.pt")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="runs/eval_clip_3d_retrieval.json")
    args = parser.parse_args()

    idx_path = ROOT / args.index
    if not idx_path.is_file():
        raise FileNotFoundError(f"Index not found: {idx_path}. Run scripts/build_clip_3d_index.py first.")

    t0 = time.perf_counter()
    index = load_retrieval_index(idx_path)
    imgs, boxes, points = _load_seen_test()
    indices = _evenly_spaced_indices(len(imgs), args.limit)
    ckpt_path = ROOT / args.ckpt
    report = evaluate_retrieval(
        index=index,
        imgs=imgs,
        boxes=boxes,
        points=points,
        indices=indices,
        alphas=(0.0, 0.5),
        device=args.device,
        iag_ckpt=ckpt_path if ckpt_path.is_file() else None,
    )
    report["total_eval_s"] = round(time.perf_counter() - t0, 2)

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== CLIP Multi-View 3D Retrieval (PIAD Seen/Test) ===")
    for k, m in report["retrieval"].items():
        print(
            f"{k:<10} | Top1={_fmt(m['top1_cls_acc'], True)} | Top3={_fmt(m['top3_cls_acc'], True)} "
            f"| Top5={_fmt(m['top5_cls_acc'], True)} | MRR@5={_fmt(m['mrr_at_5'])} "
            f"| CD={_fmt(m['mean_chamfer_distance'])} | Query={m['avg_query_ms']:.1f}ms"
        )
    if "downstream_iag" in report:
        print("\n=== Downstream IAG-Net (GT 3D vs Retrieved Top-1 3D) ===")
        for label in ("ground_truth_3d", "retrieved_top1_3d"):
            m = report["downstream_iag"][label]
            print(
                f"{label:<20} | AUC={_fmt(m['AUC'], True)} | aIOU={_fmt(m['aIOU'], True)} "
                f"| SIM={_fmt(m['SIM'])} | MAE={_fmt(m['MAE'])} | cls_acc={_fmt(m['cls_acc'], True)}"
            )
    print(f"\nSaved report -> {out_path} ({report['total_eval_s']}s)")


if __name__ == "__main__":
    main()
