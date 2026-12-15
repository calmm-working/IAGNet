"""Unit tests for utils/clip_3d_retrieval.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.clip_3d_retrieval import (  # noqa: E402
    CLASS_PROMPTS,
    chamfer_distance_np,
    prepare_query_crop,
    render_point_cloud_views,
    retrieve_3d_point_clouds,
)
from utils.demo_backend import OBJECT_CLASSES  # noqa: E402


def _synthetic_chair_pc(n: int = 512) -> np.ndarray:
    rng = np.random.default_rng(7)
    seat = rng.uniform([-0.4, -0.05, -0.4], [0.4, 0.05, 0.4], size=(n // 2, 3))
    back = rng.uniform([-0.4, 0.05, -0.4], [0.4, 0.9, -0.32], size=(n - n // 2, 3))
    return np.concatenate([seat, back], axis=0).astype(np.float32)


def test_class_prompts_cover_all_piad_classes():
    for cls_name in OBJECT_CLASSES:
        assert cls_name in CLASS_PROMPTS
        assert isinstance(CLASS_PROMPTS[cls_name], str) and CLASS_PROMPTS[cls_name].strip()


def test_render_point_cloud_views_shape_foreground_and_determinism():
    pc = _synthetic_chair_pc()
    views1 = render_point_cloud_views(pc, yaw_angles=(0.0, 90.0, 180.0), img_size=128)
    views2 = render_point_cloud_views(pc, yaw_angles=(0.0, 90.0, 180.0), img_size=128)
    assert len(views1) == 3
    for v1, v2 in zip(views1, views2):
        assert v1.size == (128, 128)
        assert v1.mode == "RGB"
        arr = np.asarray(v1)
        assert arr.min() < 200  # non-blank dark object pixels
        assert arr.max() == 255  # white background
        assert np.array_equal(arr, np.asarray(v2))


def test_prepare_query_crop_square_canvas():
    img = Image.new("RGB", (400, 200), (10, 20, 30))
    crop = prepare_query_crop(img, [50, 20, 250, 100], pad_ratio=0.05)
    assert crop.size[0] == crop.size[1]
    assert crop.mode == "RGB"
    arr = np.asarray(crop)
    # White letterbox borders exist on top/bottom because crop is wide
    assert tuple(arr[0, 0]) == (255, 255, 255)


def test_chamfer_distance_identity_and_symmetry():
    pc1 = _synthetic_chair_pc(256)
    pc2 = pc1 + np.array([2.0, -1.0, 0.5], dtype=np.float32)
    assert chamfer_distance_np(pc1, pc1) < 1e-8
    assert chamfer_distance_np(pc1, pc2) < 1e-6  # translation-invariant
    stretched = pc1.copy()
    stretched[:, 1] *= 2.5
    cd_ab = chamfer_distance_np(pc1, stretched)
    cd_ba = chamfer_distance_np(stretched, pc1)
    assert cd_ab > 1e-4
    assert abs(cd_ab - cd_ba) < 1e-6


def test_retrieve_3d_point_clouds_ranking_and_class_filter():
    dim = 16
    # 3 shapes across 2 classes, 2 views each
    view_embs = np.zeros((3, 2, dim), dtype=np.float32)
    view_embs[0, 0, 0] = 1.0  # Bag view 0 -> aligns strongly with query e0
    view_embs[0, 1, 1] = 1.0
    view_embs[1, 0, 2] = 1.0  # Chair orthogonal to e0
    view_embs[1, 1, 0] = 0.6
    view_embs[1, 1, 2] = 0.8
    view_embs[2, 0, 0] = 0.4  # Bottle view 0 moderately aligns
    view_embs[2, 0, 3] = np.sqrt(1.0 - 0.16)
    view_embs[2, 1, 3] = 1.0

    text_embs = np.zeros((3, dim), dtype=np.float32)
    text_embs[0, 0] = 1.0  # Bag
    text_embs[1, 2] = 1.0  # Chair
    text_embs[2, 3] = 1.0  # Bottle

    index = {
        "view_embs": view_embs,
        "paths": ["p/bag.txt", "p/chair.txt", "p/bottle.txt"],
        "classes": ["Bag", "Chair", "Bottle"],
        "class_names": ["Bag", "Chair", "Bottle"],
        "text_embs": text_embs,
        "yaw_angles": [0.0, 180.0],
        "model_name": "ViT-B/32",
    }

    q = np.zeros(dim, dtype=np.float32)
    q[0] = 1.0

    img = Image.new("RGB", (64, 64), (128, 128, 128))
    out = retrieve_3d_point_clouds(img, [0, 0, 64, 64], index, top_k=3, alpha_semantic=0.5, query_emb=q)
    assert len(out["results"]) == 3
    assert out["results"][0]["path"] == "p/bag.txt"
    assert out["results"][0]["object_cls"] == "Bag"
    assert out["results"][0]["best_view_deg"] == 0.0
    assert out["results"][0]["score"] >= out["results"][1]["score"] >= out["results"][2]["score"]
    assert out["pred_classes"][0][0] == "Bag"

    filtered = retrieve_3d_point_clouds(
        img, [0, 0, 64, 64], index, top_k=5, alpha_semantic=0.0, class_filter="Chair", query_emb=q
    )
    assert len(filtered["results"]) == 1
    assert filtered["results"][0]["object_cls"] == "Chair"
    assert filtered["results"][0]["best_view_deg"] == 180.0


def test_real_clip_3d_index_smoke():
    idx_path = ROOT / "ckpts" / "clip_3d_index.npz"
    if not idx_path.is_file():
        return
    from utils.clip_3d_retrieval import load_retrieval_index  # noqa: WPS433

    index = load_retrieval_index(idx_path)
    assert len(index["paths"]) >= 23
    assert index["view_embs"].ndim == 3
    assert len(index["class_names"]) == 23
