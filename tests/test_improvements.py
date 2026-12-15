"""Unit & integration tests for IAG-Net CV improvements 1 (Auto-Rotation) and 4 (Multi-Image Fusion)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.affordance_enhancements import (  # noqa: E402
    find_reference_entries,
    fuse_multi_image_predictions,
    rotation_candidate_score,
    run_multi_image_inference,
    select_best_rotation,
)


def test_rotation_candidate_score_and_validation():
    probs = np.array([0.1, 0.85, 0.05], dtype=np.float32)
    sharp = np.array([0.01, 0.99, 0.02, 0.98], dtype=np.float32)
    flat = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)

    assert rotation_candidate_score(sharp, probs, "max_prob") == pytest.approx(0.85)
    assert rotation_candidate_score(sharp, probs, "neg_entropy") > rotation_candidate_score(flat, probs, "neg_entropy")

    with pytest.raises(ValueError, match="Unknown rotation strategy"):
        rotation_candidate_score(sharp, probs, "bad_strategy")


def test_select_best_rotation_picks_highest_and_breaks_ties_by_smallest_angle():
    cands = [
        {"angle": 180.0, "score": 0.90},
        {"angle": 90.0, "score": 0.90},
        {"angle": 0.0, "score": 0.70},
        {"angle": 270.0, "score": 0.85},
    ]
    best = select_best_rotation(cands)
    assert best["angle"] == 90.0

    with pytest.raises(ValueError, match="non-empty"):
        select_best_rotation([])


def test_fuse_multi_image_predictions_all_strategies():
    s1 = np.array([0.9, 0.9, 0.1, 0.1], dtype=np.float32)
    s2 = np.array([0.8, 0.8, 0.2, 0.2], dtype=np.float32)
    # Outlier image predicts wrong affordance class and noisy heatmap
    s3_outlier = np.array([0.0, 0.0, 0.9, 0.9], dtype=np.float32)

    p1 = np.array([0.9, 0.1, 0.0], dtype=np.float32)
    p2 = np.array([0.85, 0.1, 0.05], dtype=np.float32)
    p3_outlier = np.array([0.05, 0.9, 0.05], dtype=np.float32)

    res_mean = fuse_multi_image_predictions([s1, s2, s3_outlier], [p1, p2, p3_outlier], strategy="mean")
    res_cons = fuse_multi_image_predictions([s1, s2, s3_outlier], [p1, p2, p3_outlier], strategy="consensus_weighted")
    res_conf = fuse_multi_image_predictions([s1, s2, s3_outlier], [p1, p2, p3_outlier], strategy="confidence_weighted")
    res_med = fuse_multi_image_predictions([s1, s2, s3_outlier], [p1, p2, p3_outlier], strategy="median")

    assert res_cons["consensus_idx"] == 0
    assert res_cons["agreement_rate"] == pytest.approx(2 / 3)
    # consensus_weighted downweights outlier (p3[0]=0.05) vs uniform mean
    assert res_cons["weights"][2] < 0.05
    assert res_cons["pred_scores"][0] > res_mean["pred_scores"][0]
    assert res_conf["weights"].sum() == pytest.approx(1.0)
    np.testing.assert_allclose(res_med["pred_scores"], [0.8, 0.8, 0.2, 0.2], atol=1e-5)

    with pytest.raises(ValueError, match="equal non-zero"):
        fuse_multi_image_predictions([], [])
    with pytest.raises(ValueError, match="Unknown fusion strategy"):
        fuse_multi_image_predictions([s1], [p1], strategy="invalid")


def test_run_multi_image_inference_combined_avoids_cartesian_explosion():
    # Canonical coords have first point at +z = (0, 0, 1).
    # Rotate input by +90 deg about Y -> first point becomes (1, 0, 0).
    # Auto-rotation should discover angle=270 deg recovers (0, 0, 1) and run K-1 passes for rest.
    input_coords = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    calls: list[tuple[str, np.ndarray]] = []

    def fake_infer(model, device_str, pil_img, coords, obj_box, sub_box, has_subject):
        tag = obj_box[0]  # encode which item was called via obj_box[0]
        calls.append((str(tag), coords.copy()))
        is_aligned = coords[0, 2] > 0.9  # recovered +z
        probs = np.zeros(17, dtype=np.float32)
        probs[0] = 0.92 if is_aligned else 0.35
        probs[1] = 1.0 - probs[0]
        scores = np.array([0.9, 0.1], dtype=np.float32) if is_aligned else np.array([0.2, 0.2], dtype=np.float32)
        return scores, probs, 5.0

    dummy_img = Image.new("RGB", (32, 32))
    items = [
        {"pil_img": dummy_img, "obj_box": [1, 1, 10, 10], "sub_box": [0, 0, 5, 5], "has_subject": True, "name": "a.jpg"},
        {"pil_img": dummy_img, "obj_box": [2, 1, 10, 10], "sub_box": [0, 0, 5, 5], "has_subject": True, "name": "b.jpg"},
        {"pil_img": dummy_img, "obj_box": [3, 1, 10, 10], "sub_box": [0, 0, 5, 5], "has_subject": True, "name": "c.jpg"},
    ]

    with patch("utils.affordance_enhancements.run_iag_inference", side_effect=fake_infer):
        out = run_multi_image_inference(
            model=None,
            device_str="cpu",
            image_items=items,
            coords=input_coords,
            strategy="consensus_weighted",
            auto_rotate=True,
        )

    # 4 rotations on image 1 + 1 pass each on images 2 & 3 = 6 calls (NOT 4 * 3 = 12)
    assert len(calls) == 6
    assert out["rotation_info"]["best_angle"] == 270.0
    assert out["coords"][0, 2] == pytest.approx(1.0, abs=1e-5)
    # Images 2 and 3 received the aligned coords
    np.testing.assert_allclose(calls[4][1], out["coords"], atol=1e-6)
    np.testing.assert_allclose(calls[5][1], out["coords"], atol=1e-6)


def test_find_reference_entries_filters_normalizes_and_is_deterministic():
    ds = {
        "splits": {
            "Seen / Test": [
                {"img_rel": "Data\\Seen\\Img\\Chair\\sit\\a.jpg", "object_cls": "Chair", "affordance": "sit"},
                {"img_rel": "Data/Seen/Img/Chair/sit/b.jpg", "object_cls": "Chair", "affordance": "sit"},
                {"img_rel": "Data/Seen/Img/Chair/sit/c.jpg", "object_cls": "Chair", "affordance": "sit"},
                {"img_rel": "Data/Seen/Img/Chair/lift/d.jpg", "object_cls": "Chair", "affordance": "lift"},
                {"img_rel": "Data/Seen/Img/Bag/sit/e.jpg", "object_cls": "Bag", "affordance": "sit"},
            ]
        }
    }
    res1 = find_reference_entries(
        ds, "Seen / Test", "Chair", "sit", exclude_img_rel="Data/Seen/Img/Chair/sit/a.jpg", max_k=2, seed=42
    )
    res2 = find_reference_entries(
        ds, "Seen / Test", "Chair", "sit", exclude_img_rel="Data/Seen/Img/Chair/sit/a.jpg", max_k=2, seed=42
    )
    assert res1 == res2
    assert len(res1) == 2
    assert all(r["object_cls"] == "Chair" and r["affordance"] == "sit" for r in res1)
    assert all("a.jpg" not in r["img_rel"] for r in res1)
