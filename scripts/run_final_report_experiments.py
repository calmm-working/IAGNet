"""Comprehensive 100% PIAD Full-Test evaluation exporting all report tables to one CSV.

Evaluates Multi-View CLIP 3D Shape Retrieval + YOLO + IAG-Net across 100% of
Data/Seen (1,012 test samples) and Data/Unseen (968 test samples), writing:
  - runs/final_report_experiments.csv   (single unified table grouped by `experiment_group`)
  - runs/final_report_experiments.json  (structured backup metadata)

Experiment groups included:
  1_retrieval_ablation   : Seen / Unseen / Overall across alpha_semantic in {0.0, 0.25, 0.5, 0.75, 1.0}
  2_occlusion_analysis   : Retrieval accuracy & Chamfer Distance by human occlusion bin (<20%, 20-40%, >=40%)
  3_per_class_retrieval  : Per-object-class Top-1/3/5, MRR@5, Chamfer Distance (Seen: 23, Unseen: 6)
  4_yolo_detection       : YOLO subject/object Recall@0.5 & Mean IoU (yolo_piad_seen / yolo_piad_unseen)
  5_downstream_iagnet    : GT Box + GT 3D vs GT Box + CLIP 3D vs YOLO Auto-Box + CLIP 3D
                           (All, Top-1 Class Hit, and occlusion breakdown)

Usage:
    python scripts/run_final_report_experiments.py --output runs/final_report_experiments.csv
    python scripts/run_final_report_experiments.py --limit 8 --output runs/smoke_final_report.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_yolo_iag_pipeline import (  # noqa: E402
    METRIC_KEYS,
    aggregate_detection,
    image_meta,
    match_by_stem,
    mean_metrics,
)
from utils import demo_backend as db  # noqa: E402
from utils.clip_3d_retrieval import (  # noqa: E402
    _normalize_unit_sphere,
    _softmax,
    encode_images_clip,
    load_clip_model,
    load_retrieval_index,
    prepare_query_crop,
    retrieve_3d_point_clouds,
)
from utils.image_to_3d import occlusion_ratio  # noqa: E402
from utils.yolo_detector import detect, load_yolo  # noqa: E402

CSV_COLUMNS: tuple[str, ...] = (
    "experiment_group",
    "setting",
    "method",
    "subset",
    "n_samples",
    "top1_cls_acc",
    "top3_cls_acc",
    "top5_cls_acc",
    "mrr_at_5",
    "mean_chamfer_dist",
    "avg_query_ms",
    "yolo_obj_recall50",
    "yolo_obj_miou",
    "yolo_sub_recall50",
    "yolo_sub_miou",
    "AUC",
    "aIOU",
    "SIM",
    "MAE",
    "aff_cls_acc",
    "notes",
)

ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
OCCLUSION_BINS: tuple[str, ...] = ("Low (<20%)", "Medium (20-40%)", "High (>=40%)")


def _read_lines(path: Path) -> list[str]:
    return [ln.strip().replace("\\", "/") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _evenly_spaced_indices(total: int, limit: int) -> list[int]:
    if limit <= 0 or limit >= total:
        return list(range(total))
    return [int(i) for i in np.linspace(0, total - 1, limit, dtype=int)]


def _occlusion_bin(occ: float) -> str:
    if occ < 0.20:
        return "Low (<20%)"
    if occ < 0.40:
        return "Medium (20-40%)"
    return "High (>=40%)"


def _alpha_label(alpha: float) -> str:
    if abs(alpha) < 1e-6:
        return "alpha_semantic=0.00 (Visual Only)"
    if abs(alpha - 0.5) < 1e-6:
        return "alpha_semantic=0.50 (Hybrid Default)"
    if abs(alpha - 1.0) < 1e-6:
        return "alpha_semantic=1.00 (Semantic Only)"
    return f"alpha_semantic={alpha:.2f}"


def _scale_box(box: Sequence[int | float], w: int, h: int, target: int = 224) -> list[float]:
    sx = target / float(w)
    sy = target / float(h)
    return [float(box[0]) * sx, float(box[1]) * sy, float(box[2]) * sx, float(box[3]) * sy]


def run_iag_batched(
    model: Any,
    device_str: str,
    samples: Sequence[dict[str, Any]],
    batch_size: int = 16,
    log_prefix: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched IAG-Net inference matching ``utils.demo_backend.run_iag_inference`` exactly."""
    device = torch.device(device_str)
    n = len(samples)
    all_scores = np.empty((n, 2048), dtype=np.float32)
    all_probs = np.empty((n, len(db.AFFORDANCE_LABELS)), dtype=np.float32)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch = samples[start : start + batch_size]
            bs = len(batch)
            imgs_np = np.empty((bs, 3, 224, 224), dtype=np.float32)
            pts_np = np.empty((bs, 3, 2048), dtype=np.float32)
            sub_boxes = np.empty((bs, 4), dtype=np.float32)
            obj_boxes = np.empty((bs, 4), dtype=np.float32)

            for i, item in enumerate(batch):
                with Image.open(ROOT / item["img_path"]) as raw_im:
                    im = raw_im.convert("RGB")
                    w, h = im.size
                    resized = im.resize((224, 224))
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                arr = (arr - db.IMAGENET_MEAN) / db.IMAGENET_STD
                imgs_np[i] = np.transpose(arr, (2, 0, 1))
                pts_np[i] = item["norm_pc_T"]
                obj_boxes[i] = _scale_box(item["obj_box"], w, h, 224)
                sub_boxes[i] = _scale_box(item["sub_box"], w, h, 224) if item["has_subject"] else [0.0, 0.0, 0.0, 0.0]

            img_t = torch.from_numpy(imgs_np).to(device)
            pts_t = torch.from_numpy(pts_np).to(device)
            sub_t = torch.from_numpy(sub_boxes).to(device)
            obj_t = torch.from_numpy(obj_boxes).to(device)

            pred_3d, logits, _ = model(img_t, pts_t, sub_t, obj_t)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            scores = pred_3d.squeeze(-1).cpu().numpy()
            all_scores[start : start + bs] = scores.astype(np.float32)
            all_probs[start : start + bs] = probs.astype(np.float32)

            done = start + bs
            if log_prefix and (done % (batch_size * 10) == 0 or done == n):
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-6)
                eta = (n - done) / max(rate, 1e-6)
                print(f"    {log_prefix}: {done}/{n} ({dt:.1f}s elapsed, ETA {eta:.1f}s)", flush=True)

    return all_scores, all_probs


class _ShapeGeoCache:
    """Caches parsed point clouds, normalized arrays, Chamfer Distances, and 3D NN mappings."""

    def __init__(self) -> None:
        self.raw_pc: dict[str, dict[str, Any]] = {}
        self.unit_coords: dict[str, np.ndarray] = {}
        self.norm_pc_T: dict[str, np.ndarray] = {}
        self.kd_trees: dict[str, cKDTree] = {}
        self.cd_cache: dict[tuple[str, str], float] = {}
        self.nn_cache: dict[tuple[str, str], np.ndarray] = {}

    def get_pc(self, rel_path: str) -> dict[str, Any]:
        if rel_path not in self.raw_pc:
            pc = db.parse_point_cloud((ROOT / rel_path).read_bytes(), rel_path)
            self.raw_pc[rel_path] = pc
            self.unit_coords[rel_path] = _normalize_unit_sphere(pc["coords"])
            self.norm_pc_T[rel_path] = db.normalize_point_cloud(pc["coords"]).T.astype(np.float32)
        return self.raw_pc[rel_path]

    def get_tree(self, rel_path: str) -> cKDTree:
        if rel_path not in self.kd_trees:
            self.get_pc(rel_path)
            self.kd_trees[rel_path] = cKDTree(self.unit_coords[rel_path])
        return self.kd_trees[rel_path]

    def chamfer_and_nn(self, ret_path: str, gt_path: str) -> tuple[float, np.ndarray]:
        """Return ``(symmetric_chamfer_distance, nn_idx_in_gt_for_each_ret_point)``."""
        key = (ret_path, gt_path)
        if key not in self.cd_cache:
            t_gt = self.get_tree(gt_path)
            t_ret = self.get_tree(ret_path)
            p_ret = self.unit_coords[ret_path]
            p_gt = self.unit_coords[gt_path]
            d_ret_to_gt, nn_idx = t_gt.query(p_ret, k=1)
            d_gt_to_ret, _ = t_ret.query(p_gt, k=1)
            cd = float(np.mean(np.square(d_ret_to_gt)) + np.mean(np.square(d_gt_to_ret)))
            self.cd_cache[key] = cd
            self.nn_cache[key] = nn_idx.astype(np.int64)
        return self.cd_cache[key], self.nn_cache[key]


def _make_row(
    *,
    experiment_group: str,
    setting: str,
    method: str,
    subset: str,
    n_samples: int,
    top1_cls_acc: float | None = None,
    top3_cls_acc: float | None = None,
    top5_cls_acc: float | None = None,
    mrr_at_5: float | None = None,
    mean_chamfer_dist: float | None = None,
    avg_query_ms: float | None = None,
    yolo_obj_recall50: float | None = None,
    yolo_obj_miou: float | None = None,
    yolo_sub_recall50: float | None = None,
    yolo_sub_miou: float | None = None,
    AUC: float | None = None,
    aIOU: float | None = None,
    SIM: float | None = None,
    MAE: float | None = None,
    aff_cls_acc: float | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "experiment_group": experiment_group,
        "setting": setting,
        "method": method,
        "subset": subset,
        "n_samples": int(n_samples),
        "top1_cls_acc": top1_cls_acc,
        "top3_cls_acc": top3_cls_acc,
        "top5_cls_acc": top5_cls_acc,
        "mrr_at_5": mrr_at_5,
        "mean_chamfer_dist": mean_chamfer_dist,
        "avg_query_ms": avg_query_ms,
        "yolo_obj_recall50": yolo_obj_recall50,
        "yolo_obj_miou": yolo_obj_miou,
        "yolo_sub_recall50": yolo_sub_recall50,
        "yolo_sub_miou": yolo_sub_miou,
        "AUC": AUC,
        "aIOU": aIOU,
        "SIM": SIM,
        "MAE": MAE,
        "aff_cls_acc": aff_cls_acc,
        "notes": notes,
    }


def _aggregate_retrieval_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0, "top1": None, "top3": None, "top5": None, "mrr5": None, "cd": None}
    return {
        "n": n,
        "top1": float(np.mean([r["top1"] for r in records])),
        "top3": float(np.mean([r["top3"] for r in records])),
        "top5": float(np.mean([r["top5"] for r in records])),
        "mrr5": float(np.mean([r["rr5"] for r in records])),
        "cd": float(np.mean([r["cd"] for r in records])),
    }


def _aggregate_iag_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0, "AUC": None, "aIOU": None, "SIM": None, "MAE": None, "aff_cls_acc": None}
    m = mean_metrics(records)
    acc = float(np.mean([r["cls_hit"] for r in records]))
    return {"n": len(records), **m, "aff_cls_acc": acc}


def _rank_from_embeddings(
    query_embs: np.ndarray,
    index: dict[str, Any],
    alpha_semantic: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized identical match to ``retrieve_3d_point_clouds`` across N queries.

    Returns ``(top5_idx (N, 5), vis_and_cls_scores (optional unused))``.
    """
    view_embs = np.asarray(index["view_embs"], dtype=np.float32)  # (G, M, D)
    text_embs = np.asarray(index["text_embs"], dtype=np.float32)  # (C, D)
    class_names = index["class_names"]
    cls_to_id = {c: i for i, c in enumerate(class_names)}
    shape_cls_ids = np.asarray([cls_to_id[c] for c in index["classes"]], dtype=np.int64)

    # vis_all: (N, G, M) -> max over M views -> (N, G)
    vis_all = np.einsum("nd,gmd->ngm", query_embs, view_embs)
    vis_sim = vis_all.max(axis=2)

    cls_cos = query_embs @ text_embs.T  # (N, C)
    cls_probs = np.vstack([_softmax(25.0 * row) for row in cls_cos])  # (N, C)
    cls_sim = cls_probs[:, shape_cls_ids]  # (N, G)

    alpha = float(np.clip(alpha_semantic, 0.0, 1.0))
    combined = (1.0 - alpha) * vis_sim + alpha * cls_sim
    # Use mergesort / neg argsort consistent with 1D retrieve_3d_point_clouds
    top5_idx = np.empty((len(query_embs), 5), dtype=np.int64)
    for i in range(len(query_embs)):
        top5_idx[i] = np.argsort(-combined[i])[:5]
    return top5_idx, combined


def _write_csv(rows: Sequence[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            clean = {}
            for col in CSV_COLUMNS:
                val = row.get(col)
                if val is None:
                    clean[col] = ""
                elif isinstance(val, float):
                    clean[col] = f"{val:.6f}" if col != "avg_query_ms" else f"{val:.2f}"
                else:
                    clean[col] = val
            writer.writerow(clean)


def evaluate_setting(
    setting_name: str,
    index: dict[str, Any],
    geo: _ShapeGeoCache,
    device: str,
    limit: int = 0,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run all 5 experiment groups for one PIAD setting (``Seen`` or ``Unseen``)."""
    torch.manual_seed(42)
    t_setting = time.perf_counter()
    data_dir = ROOT / "Data" / setting_name
    imgs_all = _read_lines(data_dir / "Img_Test.txt")
    boxes_all = match_by_stem(imgs_all, _read_lines(data_dir / "Box_Test.txt"))
    pts_all = _read_lines(data_dir / "Point_Test.txt")
    assert len(imgs_all) == len(pts_all), f"{setting_name} Img/Point mismatch"

    indices = _evenly_spaced_indices(len(imgs_all), limit)
    n = len(indices)
    print(f"\n[{setting_name}] Starting evaluation on {n}/{len(imgs_all)} test samples...", flush=True)

    yolo_ckpt = ROOT / "ckpts" / f"yolo_piad_{setting_name.lower()}.pt"
    iag_ckpt = ROOT / "ckpts" / f"IAG_{setting_name}.pt"
    yolo_model = load_yolo(str(yolo_ckpt))

    # ---- Step A: Load metadata, run YOLO detection, encode CLIP crops in batches ----
    sample_meta: list[dict[str, Any]] = []
    det_records: list[dict[str, Any]] = []
    gt_crops: list[Image.Image] = []
    yolo_crops: list[Image.Image] = []
    gt_embs_parts: list[np.ndarray] = []
    yolo_embs_parts: list[np.ndarray] = []

    t0 = time.perf_counter()
    for pos, idx in enumerate(indices, start=1):
        ip, bp, pp = imgs_all[idx], boxes_all[idx], pts_all[idx]
        obj_cls, aff = image_meta(ip)
        aff_idx = db.AFFORDANCE_LABELS.index(aff)
        with Image.open(ROOT / ip) as raw_im:
            im = raw_im.convert("RGB")
            w, h = im.size
            gt_obj, gt_sub, gt_has = db.parse_labelme_json((ROOT / bp).read_bytes(), w, h)
            occ = occlusion_ratio(gt_obj, gt_sub, gt_has)

            _, det_res = detect(yolo_model, im, conf_thres=0.25, device="cpu")
            if det_res and det_res.get("pairs"):
                top = det_res["pairs"][0]
                p_obj = list(top["obj_box"])
                p_has = bool(top["has_subject"])
                p_sub = list(top["sub_box"]) if p_has else [0, 0, 0, 0]
                det_pred = (p_obj, p_sub, p_has)
                y_obj, y_sub, y_has = p_obj, (p_sub if p_has else db.default_boxes(w, h)[1]), p_has
            else:
                det_pred = None
                y_obj, y_sub, y_has = db.default_boxes(w, h)

            gt_crops.append(prepare_query_crop(im, gt_obj))
            yolo_crops.append(prepare_query_crop(im, y_obj))

        det_records.append(
            {"gt_obj": gt_obj, "gt_sub": gt_sub, "gt_has_subject": bool(gt_has), "pred": det_pred}
        )
        geo.get_pc(pp)
        sample_meta.append(
            {
                "img_path": ip,
                "point_path": pp,
                "object_cls": obj_cls,
                "affordance": aff,
                "aff_idx": aff_idx,
                "gt_obj": gt_obj,
                "gt_sub": gt_sub,
                "gt_has": bool(gt_has),
                "yolo_obj": y_obj,
                "yolo_sub": y_sub,
                "yolo_has": bool(y_has),
                "occ_ratio": float(occ),
                "occ_bin": _occlusion_bin(float(occ)),
            }
        )

        if len(gt_crops) == 64 or pos == n:
            gt_embs_parts.append(encode_images_clip(gt_crops, model_name=index["model_name"], device="cpu", batch_size=64))
            yolo_embs_parts.append(
                encode_images_clip(yolo_crops, model_name=index["model_name"], device="cpu", batch_size=64)
            )
            gt_crops.clear()
            yolo_crops.clear()
        if pos % 200 == 0 or pos == n:
            print(f"  [{setting_name}] YOLO + CLIP crop encode: {pos}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)

    gt_embs = np.concatenate(gt_embs_parts, axis=0)
    yolo_embs = np.concatenate(yolo_embs_parts, axis=0)

    # ---- Step B: Realistic single-query CLIP timing probe (30 samples after warmup) ----
    probe_ids = _evenly_spaced_indices(n, min(30, n))
    with Image.open(ROOT / sample_meta[0]["img_path"]) as warm_im:
        retrieve_3d_point_clouds(
            warm_im.convert("RGB"), sample_meta[0]["gt_obj"], index, top_k=5, alpha_semantic=0.5, device="cpu"
        )
    probe_latencies: list[float] = []
    for pid in probe_ids:
        sm = sample_meta[pid]
        with Image.open(ROOT / sm["img_path"]) as pim:
            r_probe = retrieve_3d_point_clouds(
                pim.convert("RGB"), sm["gt_obj"], index, top_k=5, alpha_semantic=0.5, device="cpu"
            )
        probe_latencies.append(float(r_probe["elapsed_ms"]))
    avg_query_ms = float(np.mean(probe_latencies))
    print(f"  [{setting_name}] Avg real single-query latency (30-sample probe): {avg_query_ms:.1f} ms", flush=True)

    # ---- Step C: Retrieval records across alphas + occlusion bins + per-class ----
    index_paths = index["paths"]
    index_classes = index["classes"]

    ret_records_by_alpha: dict[float, list[dict[str, Any]]] = {}
    top1_paths_gt_a05: list[str] = []
    top1_hits_gt_a05: list[bool] = []

    for alpha in ALPHAS:
        top5_idx, _ = _rank_from_embeddings(gt_embs, index, alpha_semantic=alpha)
        recs: list[dict[str, Any]] = []
        for i, sm in enumerate(sample_meta):
            cands = top5_idx[i]
            cand_classes = [index_classes[int(j)] for j in cands]
            true_cls = sm["object_cls"]
            t1 = int(cand_classes[0] == true_cls)
            t3 = int(true_cls in cand_classes[:3])
            t5 = int(true_cls in cand_classes[:5])
            rr5 = 0.0
            for rk, cc in enumerate(cand_classes[:5], start=1):
                if cc == true_cls:
                    rr5 = 1.0 / rk
                    break
            top1_path = index_paths[int(cands[0])]
            cd, _ = geo.chamfer_and_nn(top1_path, sm["point_path"])
            recs.append(
                {
                    "top1": t1,
                    "top3": t3,
                    "top5": t5,
                    "rr5": rr5,
                    "cd": cd,
                    "occ_bin": sm["occ_bin"],
                    "object_cls": true_cls,
                    "top1_path": top1_path,
                }
            )
            if abs(alpha - 0.5) < 1e-6:
                top1_paths_gt_a05.append(top1_path)
                top1_hits_gt_a05.append(bool(t1))
        ret_records_by_alpha[alpha] = recs

    # YOLO crop retrieval at alpha=0.5 for end-to-end pipeline
    top5_yolo_a05, _ = _rank_from_embeddings(yolo_embs, index, alpha_semantic=0.5)
    top1_paths_yolo_a05 = [index_paths[int(row[0])] for row in top5_yolo_a05]
    top1_hits_yolo_a05 = [index_classes[int(row[0])] == sample_meta[i]["object_cls"] for i, row in enumerate(top5_yolo_a05)]

    # Verify NN + chamfer cache populated for yolo retrieved too
    for i, sm in enumerate(sample_meta):
        geo.chamfer_and_nn(top1_paths_yolo_a05[i], sm["point_path"])

    # ---- Step D: Run batched IAG-Net across all 3 pipelines ----
    iag_model = db.load_iag_model(str(iag_ckpt), device)

    inputs_gt_gt3d = [
        {
            "img_path": sm["img_path"],
            "obj_box": sm["gt_obj"],
            "sub_box": sm["gt_sub"],
            "has_subject": sm["gt_has"],
            "norm_pc_T": geo.norm_pc_T[sm["point_path"]],
        }
        for sm in sample_meta
    ]
    inputs_gt_clip3d = [
        {
            "img_path": sm["img_path"],
            "obj_box": sm["gt_obj"],
            "sub_box": sm["gt_sub"],
            "has_subject": sm["gt_has"],
            "norm_pc_T": geo.norm_pc_T[top1_paths_gt_a05[i]],
        }
        for i, sm in enumerate(sample_meta)
    ]
    inputs_yolo_clip3d = [
        {
            "img_path": sm["img_path"],
            "obj_box": sm["yolo_obj"],
            "sub_box": sm["yolo_sub"],
            "has_subject": sm["yolo_has"],
            "norm_pc_T": geo.norm_pc_T[top1_paths_yolo_a05[i]],
        }
        for i, sm in enumerate(sample_meta)
    ]

    print(f"  [{setting_name}] Running IAG-Net ({iag_ckpt.name}) across 3 pipelines (batch_size={batch_size})...", flush=True)
    sc_gt_gt, pr_gt_gt = run_iag_batched(iag_model, device, inputs_gt_gt3d, batch_size=batch_size, log_prefix="Pipe1 GT+GT3D")
    sc_gt_ret, pr_gt_ret = run_iag_batched(
        iag_model, device, inputs_gt_clip3d, batch_size=batch_size, log_prefix="Pipe2 GT+CLIP3D"
    )
    sc_yolo_ret, pr_yolo_ret = run_iag_batched(
        iag_model, device, inputs_yolo_clip3d, batch_size=batch_size, log_prefix="Pipe3 YOLO+CLIP3D"
    )

    iag_records: dict[str, list[dict[str, Any]]] = {
        "GT Box + GT 3D (Baseline)": [],
        "GT Box + CLIP Retrieved 3D": [],
        "YOLO Auto-Box + CLIP Retrieved 3D (End-to-End)": [],
    }
    for i, sm in enumerate(sample_meta):
        aff_idx = sm["aff_idx"]
        gt_pc = geo.get_pc(sm["point_path"])
        gt_scores = gt_pc["gt_matrix"][:, aff_idx]

        m1 = db.compute_grounding_metrics(sc_gt_gt[i], gt_scores)
        iag_records["GT Box + GT 3D (Baseline)"].append(
            {**m1, "cls_hit": int(np.argmax(pr_gt_gt[i])) == aff_idx, "occ_bin": sm["occ_bin"], "top1_hit": True}
        )

        _, nn_gt_ret = geo.chamfer_and_nn(top1_paths_gt_a05[i], sm["point_path"])
        m2 = db.compute_grounding_metrics(sc_gt_ret[i], gt_scores[nn_gt_ret])
        iag_records["GT Box + CLIP Retrieved 3D"].append(
            {
                **m2,
                "cls_hit": int(np.argmax(pr_gt_ret[i])) == aff_idx,
                "occ_bin": sm["occ_bin"],
                "top1_hit": top1_hits_gt_a05[i],
            }
        )

        _, nn_yolo_ret = geo.chamfer_and_nn(top1_paths_yolo_a05[i], sm["point_path"])
        m3 = db.compute_grounding_metrics(sc_yolo_ret[i], gt_scores[nn_yolo_ret])
        iag_records["YOLO Auto-Box + CLIP Retrieved 3D (End-to-End)"].append(
            {
                **m3,
                "cls_hit": int(np.argmax(pr_yolo_ret[i])) == aff_idx,
                "occ_bin": sm["occ_bin"],
                "top1_hit": top1_hits_yolo_a05[i],
            }
        )

    det_summary = aggregate_detection(det_records)
    print(f"[{setting_name}] Finished in {time.perf_counter() - t_setting:.1f}s", flush=True)
    return {
        "setting": setting_name,
        "n_samples": n,
        "avg_query_ms": avg_query_ms,
        "yolo_ckpt": yolo_ckpt.name,
        "iag_ckpt": iag_ckpt.name,
        "det_records": det_records,
        "det_summary": det_summary,
        "ret_records_by_alpha": ret_records_by_alpha,
        "iag_records": iag_records,
    }


def build_csv_rows(setting_bundles: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert per-setting evaluation bundles into ordered rows matching ``CSV_COLUMNS``."""
    rows: list[dict[str, Any]] = []
    has_overall = len(setting_bundles) > 1

    # ---- Group 1: 1_retrieval_ablation ----
    for b in setting_bundles:
        s_name = b["setting"]
        for alpha in ALPHAS:
            agg = _aggregate_retrieval_records(b["ret_records_by_alpha"][alpha])
            rows.append(
                _make_row(
                    experiment_group="1_retrieval_ablation",
                    setting=s_name,
                    method=_alpha_label(alpha),
                    subset="All",
                    n_samples=agg["n"],
                    top1_cls_acc=agg["top1"],
                    top3_cls_acc=agg["top3"],
                    top5_cls_acc=agg["top5"],
                    mrr_at_5=agg["mrr5"],
                    mean_chamfer_dist=agg["cd"],
                    avg_query_ms=b["avg_query_ms"],
                    notes="CLIP ViT-B/32 multi-view (6 yaws); gallery=920 Seen/Train shapes",
                )
            )
    if has_overall:
        overall_qms = float(
            np.average([b["avg_query_ms"] for b in setting_bundles], weights=[b["n_samples"] for b in setting_bundles])
        )
        for alpha in ALPHAS:
            all_recs = [r for b in setting_bundles for r in b["ret_records_by_alpha"][alpha]]
            agg = _aggregate_retrieval_records(all_recs)
            rows.append(
                _make_row(
                    experiment_group="1_retrieval_ablation",
                    setting="Overall",
                    method=_alpha_label(alpha),
                    subset="All",
                    n_samples=agg["n"],
                    top1_cls_acc=agg["top1"],
                    top3_cls_acc=agg["top3"],
                    top5_cls_acc=agg["top5"],
                    mrr_at_5=agg["mrr5"],
                    mean_chamfer_dist=agg["cd"],
                    avg_query_ms=overall_qms,
                    notes="Combined Seen + Unseen test sets",
                )
            )

    # ---- Group 2: 2_occlusion_analysis ----
    for alpha in (0.5, 0.0):
        for b in setting_bundles:
            s_name = b["setting"]
            recs = b["ret_records_by_alpha"][alpha]
            for occ_bin in OCCLUSION_BINS:
                sub = [r for r in recs if r["occ_bin"] == occ_bin]
                agg = _aggregate_retrieval_records(sub)
                rows.append(
                    _make_row(
                        experiment_group="2_occlusion_analysis",
                        setting=s_name,
                        method=_alpha_label(alpha),
                        subset=occ_bin,
                        n_samples=agg["n"],
                        top1_cls_acc=agg["top1"],
                        top3_cls_acc=agg["top3"],
                        top5_cls_acc=agg["top5"],
                        mrr_at_5=agg["mrr5"],
                        mean_chamfer_dist=agg["cd"],
                        notes="Stratified by subject-object bounding box overlap ratio",
                    )
                )
        if has_overall:
            all_recs = [r for b in setting_bundles for r in b["ret_records_by_alpha"][alpha]]
            for occ_bin in OCCLUSION_BINS:
                sub = [r for r in all_recs if r["occ_bin"] == occ_bin]
                agg = _aggregate_retrieval_records(sub)
                rows.append(
                    _make_row(
                        experiment_group="2_occlusion_analysis",
                        setting="Overall",
                        method=_alpha_label(alpha),
                        subset=occ_bin,
                        n_samples=agg["n"],
                        top1_cls_acc=agg["top1"],
                        top3_cls_acc=agg["top3"],
                        top5_cls_acc=agg["top5"],
                        mrr_at_5=agg["mrr5"],
                        mean_chamfer_dist=agg["cd"],
                        notes="Combined Seen + Unseen occlusion stratification",
                    )
                )

    # ---- Group 3: 3_per_class_retrieval ----
    for b in setting_bundles:
        s_name = b["setting"]
        by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in b["ret_records_by_alpha"][0.5]:
            by_cls[r["object_cls"]].append(r)
        for cls_name in sorted(by_cls):
            agg = _aggregate_retrieval_records(by_cls[cls_name])
            rows.append(
                _make_row(
                    experiment_group="3_per_class_retrieval",
                    setting=s_name,
                    method=_alpha_label(0.5),
                    subset=cls_name,
                    n_samples=agg["n"],
                    top1_cls_acc=agg["top1"],
                    top3_cls_acc=agg["top3"],
                    top5_cls_acc=agg["top5"],
                    mrr_at_5=agg["mrr5"],
                    mean_chamfer_dist=agg["cd"],
                    notes="Per-class breakdown on hybrid CLIP retrieval",
                )
            )

    # ---- Group 4: 4_yolo_detection ----
    for b in setting_bundles:
        ds = b["det_summary"]
        rows.append(
            _make_row(
                experiment_group="4_yolo_detection",
                setting=b["setting"],
                method=b["yolo_ckpt"],
                subset="All",
                n_samples=ds["n_images"],
                yolo_obj_recall50=ds["object"]["recall@0.5"],
                yolo_obj_miou=ds["object"]["mean_iou"],
                yolo_sub_recall50=ds["subject"]["recall@0.5"],
                yolo_sub_miou=ds["subject"]["mean_iou"],
                notes=(
                    f"no_object_found={ds['no_object_found']}; "
                    f"has_subject_agreement={ds['has_subject_agreement']:.4f}"
                    if ds["has_subject_agreement"] is not None
                    else f"no_object_found={ds['no_object_found']}"
                ),
            )
        )
    if has_overall:
        all_det = [r for b in setting_bundles for r in b["det_records"]]
        ds_all = aggregate_detection(all_det)
        rows.append(
            _make_row(
                experiment_group="4_yolo_detection",
                setting="Overall",
                method="yolo_piad_seen + yolo_piad_unseen",
                subset="All",
                n_samples=ds_all["n_images"],
                yolo_obj_recall50=ds_all["object"]["recall@0.5"],
                yolo_obj_miou=ds_all["object"]["mean_iou"],
                yolo_sub_recall50=ds_all["subject"]["recall@0.5"],
                yolo_sub_miou=ds_all["subject"]["mean_iou"],
                notes=(
                    f"no_object_found={ds_all['no_object_found']}; "
                    f"has_subject_agreement={ds_all['has_subject_agreement']:.4f}"
                    if ds_all["has_subject_agreement"] is not None
                    else f"no_object_found={ds_all['no_object_found']}"
                ),
            )
        )

    # ---- Group 5: 5_downstream_iagnet ----
    pipeline_specs = [
        ("GT Box + GT 3D (Baseline)", ["All"], "Exact GT 3D labels"),
        (
            "GT Box + CLIP Retrieved 3D",
            ["All", "Top-1 Class Hit", *OCCLUSION_BINS],
            "GT labels transferred via 3D unit-sphere NN; aff_cls_acc is exact",
        ),
        (
            "YOLO Auto-Box + CLIP Retrieved 3D (End-to-End)",
            ["All", "Top-1 Class Hit"],
            "End-to-end auto detection + CLIP 3D retrieval; GT via 3D NN",
        ),
    ]
    for b in setting_bundles:
        s_name = b["setting"]
        for method, subsets, note in pipeline_specs:
            recs = b["iag_records"][method]
            for sub_name in subsets:
                if sub_name == "All":
                    filtered = recs
                elif sub_name == "Top-1 Class Hit":
                    filtered = [r for r in recs if r["top1_hit"]]
                else:
                    filtered = [r for r in recs if r["occ_bin"] == sub_name]
                agg = _aggregate_iag_records(filtered)
                rows.append(
                    _make_row(
                        experiment_group="5_downstream_iagnet",
                        setting=s_name,
                        method=method,
                        subset=sub_name,
                        n_samples=agg["n"],
                        AUC=agg["AUC"],
                        aIOU=agg["aIOU"],
                        SIM=agg["SIM"],
                        MAE=agg["MAE"],
                        aff_cls_acc=agg["aff_cls_acc"],
                        notes=f"{b['iag_ckpt']}; {note}",
                    )
                )
    if has_overall:
        for method, subsets, note in pipeline_specs:
            recs = [r for b in setting_bundles for r in b["iag_records"][method]]
            for sub_name in subsets:
                if sub_name == "All":
                    filtered = recs
                elif sub_name == "Top-1 Class Hit":
                    filtered = [r for r in recs if r["top1_hit"]]
                else:
                    filtered = [r for r in recs if r["occ_bin"] == sub_name]
                agg = _aggregate_iag_records(filtered)
                rows.append(
                    _make_row(
                        experiment_group="5_downstream_iagnet",
                        setting="Overall",
                        method=method,
                        subset=sub_name,
                        n_samples=agg["n"],
                        AUC=agg["AUC"],
                        aIOU=agg["aIOU"],
                        SIM=agg["SIM"],
                        MAE=agg["MAE"],
                        aff_cls_acc=agg["aff_cls_acc"],
                        notes=f"Combined IAG_Seen + IAG_Unseen; {note}",
                    )
                )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PIAD experiments and export unified CSV")
    parser.add_argument("--index", default="ckpts/clip_3d_index.npz")
    parser.add_argument("--output", default="runs/final_report_experiments.csv")
    parser.add_argument("--limit", type=int, default=0, help="0 = 100% full test split; >0 for smoke subset")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    t_start = time.perf_counter()
    idx_path = ROOT / args.index
    if not idx_path.is_file():
        raise FileNotFoundError(f"Index not found: {idx_path}")
    index = load_retrieval_index(idx_path)
    load_clip_model(model_name=index["model_name"], device="cpu")
    geo = _ShapeGeoCache()

    out_csv = Path(args.output)
    if not out_csv.is_absolute():
        out_csv = ROOT / out_csv
    out_json = out_csv.with_suffix(".json")

    bundles: list[dict[str, Any]] = []
    for setting_name in ("Seen", "Unseen"):
        bundle = evaluate_setting(
            setting_name=setting_name,
            index=index,
            geo=geo,
            device=args.device,
            limit=args.limit,
            batch_size=args.batch_size,
        )
        bundles.append(bundle)
        # Write incremental progress after Seen finishes
        inc_rows = build_csv_rows(bundles)
        _write_csv(inc_rows, out_csv)
        print(f"Incremental CSV written ({len(inc_rows)} rows) -> {out_csv}", flush=True)

    final_rows = build_csv_rows(bundles)
    _write_csv(final_rows, out_csv)

    summary_payload = {
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "limit": args.limit,
        "batch_size": args.batch_size,
        "n_csv_rows": len(final_rows),
        "rows": final_rows,
    }
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nDONE! Exported {len(final_rows)} rows -> {out_csv} (total {summary_payload['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
