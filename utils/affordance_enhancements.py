"""Inference-time Computer Vision enhancements for IAG-Net:
1. Auto-Orientation Alignment (Test-Time Rotation Selection around +Y).
2. Multi-Image Affordance Aggregation (MIFAG-style Consensus Fusion).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from utils.demo_backend import AFFORDANCE_LABELS, run_iag_inference
from utils.image_to_3d import rotate_points

DEFAULT_YAW_ANGLES: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
FUSION_STRATEGIES: tuple[str, ...] = (
    "consensus_weighted",
    "confidence_weighted",
    "mean",
    "median",
)
ROTATION_STRATEGIES: tuple[str, ...] = ("max_prob", "neg_entropy")


def rotation_candidate_score(
    pred_scores: np.ndarray,
    aff_probs: np.ndarray,
    strategy: str = "max_prob",
) -> float:
    """Score one candidate 3D orientation without ground truth."""
    if strategy == "max_prob":
        return float(np.max(aff_probs))
    if strategy == "neg_entropy":
        p = np.clip(np.asarray(pred_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        entropy = -np.mean(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        return float(-entropy)
    raise ValueError(f"Unknown rotation strategy {strategy!r}; expected one of {ROTATION_STRATEGIES}")


def select_best_rotation(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select candidate dict with highest score (ties broken by smallest |angle|)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    return max(candidates, key=lambda c: (float(c["score"]), -abs(float(c["angle"]))))


def run_auto_rotation_inference(
    model: Any,
    device_str: str,
    pil_img: Any,
    coords: np.ndarray,
    obj_box: list[int],
    sub_box: list[int],
    has_subject: bool,
    angles: Sequence[float] = DEFAULT_YAW_ANGLES,
    strategy: str = "max_prob",
) -> dict[str, Any]:
    """Evaluate candidate Y-axis rotations and return the best-aligned prediction."""
    if not angles:
        raise ValueError("angles must be non-empty")
    if strategy not in ROTATION_STRATEGIES:
        raise ValueError(f"Unknown rotation strategy {strategy!r}; expected one of {ROTATION_STRATEGIES}")

    base_coords = np.asarray(coords, dtype=np.float32)
    candidates: list[dict[str, Any]] = []
    payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for ry in angles:
        angle = float(ry)
        rot_coords = rotate_points(base_coords, 0.0, angle, 0.0) if angle != 0.0 else base_coords.copy()
        pred_scores, aff_probs, elapsed_ms = run_iag_inference(
            model, device_str, pil_img, rot_coords, obj_box, sub_box, has_subject
        )
        score = rotation_candidate_score(pred_scores, aff_probs, strategy=strategy)
        top_idx = int(np.argmax(aff_probs))
        candidates.append(
            {
                "index": len(candidates),
                "angle": angle,
                "score": score,
                "top_label": AFFORDANCE_LABELS[top_idx],
                "top_conf": float(aff_probs[top_idx]),
                "elapsed_ms": float(elapsed_ms),
            }
        )
        payloads.append((rot_coords, pred_scores, aff_probs))

    winner = select_best_rotation(candidates)
    best_coords, best_scores, best_probs = payloads[winner["index"]]
    total_ms = float(sum(c["elapsed_ms"] for c in candidates))
    clean_candidates = [{k: v for k, v in c.items() if k != "index"} for c in candidates]

    return {
        "best_angle": float(winner["angle"]),
        "best_coords": best_coords.astype(np.float32),
        "pred_scores": best_scores.astype(np.float32),
        "aff_probs": best_probs.astype(np.float32),
        "elapsed_ms": total_ms,
        "candidates": clean_candidates,
    }


def _normalize_weights(raw_w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(raw_w, dtype=np.float64), 0.0, None)
    total = float(w.sum())
    if total <= 1e-8:
        return np.full(len(w), 1.0 / len(w), dtype=np.float32)
    return (w / total).astype(np.float32)


def fuse_multi_image_predictions(
    pred_scores_list: Sequence[np.ndarray],
    aff_probs_list: Sequence[np.ndarray],
    strategy: str = "consensus_weighted",
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Fuse K per-image 3D affordance predictions into one consensus prediction."""
    if len(pred_scores_list) == 0 or len(pred_scores_list) != len(aff_probs_list):
        raise ValueError("pred_scores_list and aff_probs_list must have equal non-zero length")
    if strategy not in FUSION_STRATEGIES:
        raise ValueError(f"Unknown fusion strategy {strategy!r}; expected one of {FUSION_STRATEGIES}")

    S = np.stack([np.asarray(x, dtype=np.float32).reshape(-1) for x in pred_scores_list], axis=0)
    P = np.stack([np.asarray(x, dtype=np.float32).reshape(-1) for x in aff_probs_list], axis=0)
    k = S.shape[0]
    consensus_idx = int(np.argmax(P.mean(axis=0)))
    agreement_rate = float(np.mean(np.argmax(P, axis=1) == consensus_idx))

    if strategy == "consensus_weighted":
        power = 1.0 / max(float(temperature), 1e-3)
        weights = _normalize_weights(np.power(np.clip(P[:, consensus_idx], 0.0, 1.0), power))
        fused_scores = np.sum(S * weights[:, None], axis=0)
        fused_probs = np.sum(P * weights[:, None], axis=0)
    elif strategy == "confidence_weighted":
        weights = _normalize_weights(P.max(axis=1))
        fused_scores = np.sum(S * weights[:, None], axis=0)
        fused_probs = np.sum(P * weights[:, None], axis=0)
    elif strategy == "mean":
        weights = np.full(k, 1.0 / k, dtype=np.float32)
        fused_scores = np.mean(S, axis=0)
        fused_probs = np.mean(P, axis=0)
    else:  # "median"
        weights = np.full(k, 1.0 / k, dtype=np.float32)
        fused_scores = np.median(S, axis=0)
        fused_probs = np.median(P, axis=0)
        prob_sum = float(fused_probs.sum())
        if prob_sum > 1e-8:
            fused_probs = fused_probs / prob_sum

    return {
        "pred_scores": fused_scores.astype(np.float32),
        "aff_probs": fused_probs.astype(np.float32),
        "weights": weights.astype(np.float32),
        "consensus_idx": consensus_idx,
        "agreement_rate": agreement_rate,
        "strategy": strategy,
    }


def run_multi_image_inference(
    model: Any,
    device_str: str,
    image_items: Sequence[dict[str, Any]],
    coords: np.ndarray,
    strategy: str = "consensus_weighted",
    auto_rotate: bool = False,
    angles: Sequence[float] = DEFAULT_YAW_ANGLES,
    rot_strategy: str = "max_prob",
) -> dict[str, Any]:
    """Run IAG-Net over K interaction images and fuse their 3D predictions.

    When ``auto_rotate=True``, orientation selection runs once on the primary image
    and the aligned point cloud is reused for the remaining K - 1 images.
    """
    if not image_items:
        raise ValueError("image_items must be non-empty")

    pred_scores_list: list[np.ndarray] = []
    aff_probs_list: list[np.ndarray] = []
    item_times: list[float] = []

    if auto_rotate:
        primary = image_items[0]
        rot_res = run_auto_rotation_inference(
            model,
            device_str,
            primary["pil_img"],
            coords,
            primary["obj_box"],
            primary["sub_box"],
            bool(primary["has_subject"]),
            angles=angles,
            strategy=rot_strategy,
        )
        used_coords = rot_res["best_coords"]
        rotation_info: dict[str, Any] | None = rot_res
        pred_scores_list.append(rot_res["pred_scores"])
        aff_probs_list.append(rot_res["aff_probs"])
        item_times.append(float(rot_res["elapsed_ms"]))
        remaining = image_items[1:]
    else:
        used_coords = np.asarray(coords, dtype=np.float32)
        rotation_info = None
        remaining = image_items

    for item in remaining:
        sc, pr, dt_ms = run_iag_inference(
            model,
            device_str,
            item["pil_img"],
            used_coords,
            item["obj_box"],
            item["sub_box"],
            bool(item["has_subject"]),
        )
        pred_scores_list.append(sc)
        aff_probs_list.append(pr)
        item_times.append(float(dt_ms))

    fused = fuse_multi_image_predictions(pred_scores_list, aff_probs_list, strategy=strategy)
    consensus_idx = int(fused["consensus_idx"])

    per_image: list[dict[str, Any]] = []
    for idx, item in enumerate(image_items):
        probs = aff_probs_list[idx]
        top_idx = int(np.argmax(probs))
        per_image.append(
            {
                "name": str(item.get("name", f"image_{idx + 1}")),
                "top_label": AFFORDANCE_LABELS[top_idx],
                "top_conf": float(probs[top_idx]),
                "consensus_prob": float(probs[consensus_idx]),
                "weight": float(fused["weights"][idx]),
                "elapsed_ms": float(item_times[idx]),
            }
        )

    return {
        "pred_scores": fused["pred_scores"],
        "aff_probs": fused["aff_probs"],
        "weights": fused["weights"],
        "consensus_idx": consensus_idx,
        "agreement_rate": fused["agreement_rate"],
        "strategy": strategy,
        "coords": used_coords,
        "rotation_info": rotation_info,
        "elapsed_ms": float(sum(item_times)),
        "per_image": per_image,
        "single_image_scores": pred_scores_list[0].astype(np.float32),
        "single_image_probs": aff_probs_list[0].astype(np.float32),
    }


def _norm_rel(path_str: str) -> str:
    return str(path_str).replace("\\", "/").strip().lower()


def find_reference_entries(
    dataset_index: dict[str, Any],
    split_name: str,
    object_cls: str,
    affordance: str,
    exclude_img_rel: str,
    max_k: int = 4,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Deterministically pick up to ``max_k`` sibling PIAD entries with matching object & affordance."""
    if max_k <= 0:
        return []
    entries = dataset_index.get("splits", {}).get(split_name, [])
    target_cls = object_cls.strip().lower()
    target_aff = affordance.strip().lower()
    excluded = _norm_rel(exclude_img_rel)

    candidates = [
        e
        for e in entries
        if str(e.get("object_cls", "")).strip().lower() == target_cls
        and str(e.get("affordance", "")).strip().lower() == target_aff
        and _norm_rel(e.get("img_rel", "")) != excluded
    ]
    candidates.sort(key=lambda e: _norm_rel(e.get("img_rel", "")))
    if len(candidates) <= max_k:
        return candidates

    rng = np.random.default_rng(seed)
    chosen_idx = sorted(int(i) for i in rng.choice(len(candidates), size=max_k, replace=False))
    return [candidates[i] for i in chosen_idx]
