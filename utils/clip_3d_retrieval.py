"""Multi-View CLIP 3D Shape Retrieval (PointCLIP V2-style) for PIAD clean point clouds.

Indexes PIAD 3D point clouds by rendering multi-view depth-shaded projections and
encoding both projected views and natural-language class prompts with CLIP. At query
time, an interaction image's detected object region is matched against the clean 3D
gallery using hybrid visual + semantic similarity so heavy human occlusion never
corrupts the returned 3D geometry.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from utils.demo_backend import OBJECT_CLASSES, parse_point_cloud
from utils.image_to_3d import rotate_points

DEFAULT_YAW_ANGLES: tuple[float, ...] = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
DEFAULT_CLIP_MODEL = "ViT-B/32"

CLASS_PROMPTS: dict[str, str] = {
    "Bag": "handbag, backpack, or tote bag",
    "Bed": "bed with mattress and frame",
    "Bottle": "bottle",
    "Bowl": "bowl",
    "Chair": "chair",
    "Clock": "clock",
    "Dishwasher": "dishwasher kitchen appliance",
    "Display": "computer monitor or television screen",
    "Door": "door with handle",
    "Earphone": "headphones or earphones",
    "Faucet": "sink faucet or water tap",
    "Hat": "hat or baseball cap",
    "Keyboard": "computer keyboard",
    "Knife": "knife with blade and handle",
    "Laptop": "open laptop computer",
    "Microwave": "microwave oven",
    "Mug": "coffee mug or cup with handle",
    "Refrigerator": "refrigerator fridge",
    "Scissors": "pair of scissors",
    "StorageFurniture": "cabinet, wardrobe, or storage chest of drawers",
    "Table": "table or desk",
    "TrashCan": "trash can or garbage bin",
    "Vase": "vase",
}

_CLIP_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _normalize_unit_sphere(coords: np.ndarray) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float32)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        raise ValueError("Point cloud contains no finite points")
    centered = pts - pts.mean(axis=0, keepdims=True)
    max_norm = float(np.linalg.norm(centered, axis=1).max())
    if max_norm > 1e-8:
        centered = centered / max_norm
    return centered.astype(np.float32)


def render_point_cloud_views(
    coords: np.ndarray,
    yaw_angles: Sequence[float] = DEFAULT_YAW_ANGLES,
    elev_deg: float = 20.0,
    img_size: int = 224,
    point_radius: int = 3,
) -> list[Image.Image]:
    """Render depth-shaded multi-view projections of a Y-up 3D point cloud.

    Points are centered and scaled to the unit sphere. For each yaw angle around ``+Y``
    and fixed camera elevation around ``+X``, points are sorted back-to-front by depth
    and rasterized as shaded disks on a white canvas.
    """
    norm_pts = _normalize_unit_sphere(coords)
    margin = 0.82
    half = (img_size - 1) * 0.5
    views: list[Image.Image] = []

    for yaw in yaw_angles:
        pts_yaw = rotate_points(norm_pts, 0.0, float(yaw), 0.0) if float(yaw) != 0.0 else norm_pts
        pts_cam = rotate_points(pts_yaw, float(elev_deg), 0.0, 0.0) if float(elev_deg) != 0.0 else pts_yaw

        x = pts_cam[:, 0]
        y = pts_cam[:, 1]
        z = pts_cam[:, 2]

        px = np.clip(np.round((x * margin + 1.0) * half), 0, img_size - 1).astype(np.int32)
        py = np.clip(np.round((1.0 - y * margin) * half), 0, img_size - 1).astype(np.int32)

        order = np.argsort(z)  # back-to-front (smaller z first, larger z closer on top)
        z_min = float(z.min())
        z_span = max(float(z.max()) - z_min, 1e-6)
        z_norm = (z - z_min) / z_span  # 0 = farthest, 1 = closest
        shades = np.clip(np.round(175.0 - 140.0 * z_norm), 35, 175).astype(np.uint8)

        canvas = np.full((img_size, img_size, 3), 255, dtype=np.uint8)
        for idx in order:
            v = int(shades[idx])
            cv2.circle(canvas, (int(px[idx]), int(py[idx])), int(point_radius), (v, v, v), -1, lineType=cv2.LINE_AA)

        views.append(Image.fromarray(canvas, mode="RGB"))

    return views


def load_clip_model(model_name: str = DEFAULT_CLIP_MODEL, device: str = "cpu") -> tuple[Any, Any]:
    """Load and cache CLIP ``(model, preprocess)`` for the given backbone and device."""
    key = (model_name, str(device))
    if key not in _CLIP_CACHE:
        import clip  # noqa: WPS433

        model, preprocess = clip.load(model_name, device=device, jit=False)
        model.eval()
        _CLIP_CACHE[key] = (model, preprocess)
    return _CLIP_CACHE[key]


def encode_images_clip(
    images: Sequence[Image.Image],
    model_name: str = DEFAULT_CLIP_MODEL,
    device: str = "cpu",
    batch_size: int = 32,
) -> np.ndarray:
    """Encode PIL images into L2-normalized CLIP embeddings ``(N, D)`` float32."""
    import torch  # noqa: WPS433

    if not images:
        raise ValueError("images must be non-empty")

    model, preprocess = load_clip_model(model_name=model_name, device=device)
    feats: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch_imgs = images[start : start + batch_size]
            tensors = torch.stack([preprocess(im.convert("RGB")) for im in batch_imgs]).to(device)
            emb = model.encode_image(tensors).float()
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            feats.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def encode_class_prompts(
    class_names: Sequence[str] = OBJECT_CLASSES,
    model_name: str = DEFAULT_CLIP_MODEL,
    device: str = "cpu",
) -> np.ndarray:
    """Compute ensemble L2-normalized CLIP text embeddings ``(C, D)`` for PIAD object classes."""
    import clip  # noqa: WPS433
    import torch  # noqa: WPS433

    model, _ = load_clip_model(model_name=model_name, device=device)
    templates = (
        "a photo of a {}",
        "a 3D model of a {}",
        "a {} object",
    )
    all_embs: list[np.ndarray] = []
    with torch.no_grad():
        for cls_name in class_names:
            desc = CLASS_PROMPTS.get(cls_name, cls_name.lower())
            texts = [tpl.format(desc) for tpl in templates]
            tokens = clip.tokenize(texts).to(device)
            t_emb = model.encode_text(tokens).float()
            t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            mean_emb = t_emb.mean(dim=0)
            mean_emb = mean_emb / mean_emb.norm().clamp(min=1e-8)
            all_embs.append(mean_emb.cpu().numpy().astype(np.float32))
    return np.stack(all_embs, axis=0)


def _load_xyz_fast(path: Path) -> np.ndarray:
    """Fast loader for PIAD ``.txt`` or fallback ``parse_point_cloud`` coordinates."""
    if path.suffix.lower() == ".txt":
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if lines:
            toks0 = lines[0].split()
            if len(toks0) >= 5:
                try:
                    float(toks0[1])
                except ValueError:
                    arr = np.asarray([[float(x) for x in ln.split()[2:5]] for ln in lines], dtype=np.float32)
                    return arr
    return parse_point_cloud(path.read_bytes(), path.name)["coords"]


def build_retrieval_index(
    root_dir: Path | str,
    output_path: Path | str,
    split_dir: str = "Data/Seen/Point/Train",
    max_per_class: int = 40,
    yaw_angles: Sequence[float] = DEFAULT_YAW_ANGLES,
    elev_deg: float = 20.0,
    model_name: str = DEFAULT_CLIP_MODEL,
    device: str = "cpu",
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Build and save a compressed CLIP multi-view retrieval index from PIAD 3D shapes."""
    root = Path(root_dir).resolve()
    gallery_dir = root / split_dir
    if not gallery_dir.is_dir():
        raise FileNotFoundError(f"Gallery directory not found: {gallery_dir}")

    rng = np.random.default_rng(seed)
    selected_paths: list[str] = []
    selected_classes: list[str] = []

    class_dirs = sorted(p for p in gallery_dir.iterdir() if p.is_dir())
    for cdir in class_dirs:
        files = sorted(cdir.glob("*.txt"))
        if not files:
            continue
        if max_per_class > 0 and len(files) > max_per_class:
            pick_idx = sorted(int(i) for i in rng.choice(len(files), size=max_per_class, replace=False))
            files = [files[i] for i in pick_idx]
        for fpath in files:
            selected_paths.append(fpath.relative_to(root).as_posix())
            selected_classes.append(cdir.name)

    if not selected_paths:
        raise RuntimeError(f"No .txt point clouds found in {gallery_dir}")

    n_shapes = len(selected_paths)
    n_views = len(yaw_angles)
    if verbose:
        print(
            f"[CLIP-3D Index] Rendering {n_shapes} shapes × {n_views} views across {len(class_dirs)} classes...",
            flush=True,
        )

    t0 = time.perf_counter()
    all_view_imgs: list[Image.Image] = []
    for i, rel_p in enumerate(selected_paths, start=1):
        coords = _load_xyz_fast(root / rel_p)
        views = render_point_cloud_views(coords, yaw_angles=yaw_angles, elev_deg=elev_deg)
        all_view_imgs.extend(views)
        if verbose and (i % 150 == 0 or i == n_shapes):
            print(f"  rendered {i}/{n_shapes} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if verbose:
        print(f"[CLIP-3D Index] Encoding {len(all_view_imgs)} rendered views with CLIP ({model_name})...", flush=True)
    t_enc = time.perf_counter()
    flat_embs = encode_images_clip(all_view_imgs, model_name=model_name, device=device, batch_size=64)
    view_embs = flat_embs.reshape(n_shapes, n_views, -1).astype(np.float16)

    class_names = [c for c in OBJECT_CLASSES if c in set(selected_classes)] + sorted(
        set(selected_classes) - set(OBJECT_CLASSES)
    )
    text_embs = encode_class_prompts(class_names=class_names, model_name=model_name, device=device)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        view_embs=view_embs,
        paths=np.asarray(selected_paths),
        classes=np.asarray(selected_classes),
        class_names=np.asarray(class_names),
        text_embs=text_embs.astype(np.float32),
        yaw_angles=np.asarray([float(a) for a in yaw_angles], dtype=np.float32),
        model_name=np.asarray(model_name),
        elev_deg=np.asarray(float(elev_deg), dtype=np.float32),
    )

    if verbose:
        size_mb = out_file.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[CLIP-3D Index] Saved {out_file} ({size_mb:.2f} MB) | encode time: {time.perf_counter() - t_enc:.1f}s",
            flush=True,
        )

    return load_retrieval_index(out_file)


def load_retrieval_index(index_path: Path | str) -> dict[str, Any]:
    """Load compressed CLIP 3D index ``.npz`` into memory."""
    with np.load(Path(index_path), allow_pickle=False) as data:
        return {
            "view_embs": np.asarray(data["view_embs"], dtype=np.float32),
            "paths": [str(x) for x in data["paths"].tolist()],
            "classes": [str(x) for x in data["classes"].tolist()],
            "class_names": [str(x) for x in data["class_names"].tolist()],
            "text_embs": np.asarray(data["text_embs"], dtype=np.float32),
            "yaw_angles": [float(a) for a in data["yaw_angles"].tolist()],
            "model_name": str(data["model_name"].item()) if hasattr(data["model_name"], "item") else str(data["model_name"]),
            "elev_deg": float(data["elev_deg"].item()) if "elev_deg" in data else 20.0,
        }


def prepare_query_crop(
    pil_img: Image.Image,
    obj_box: Sequence[int | float],
    pad_ratio: float = 0.08,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Crop ``obj_box`` with slight padding and letterbox onto a white square canvas."""
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = [float(v) for v in obj_box]
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = 0.0, 0.0, float(w), float(h)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * float(pad_ratio)
    py = bh * float(pad_ratio)
    cx1 = int(max(0, round(x1 - px)))
    cy1 = int(max(0, round(y1 - py)))
    cx2 = int(min(w, round(x2 + px)))
    cy2 = int(min(h, round(y2 + py)))
    crop = rgb.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)))

    cw, ch = crop.size
    side = max(cw, ch)
    canvas = Image.new("RGB", (side, side), bg_color)
    canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2))
    return canvas


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp_x = np.exp(shifted)
    return exp_x / np.maximum(np.sum(exp_x), 1e-8)


def retrieve_3d_point_clouds(
    pil_img: Image.Image,
    obj_box: Sequence[int | float],
    index: dict[str, Any],
    top_k: int = 5,
    alpha_semantic: float = 0.5,
    class_filter: str | None = None,
    device: str = "cpu",
    query_emb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Retrieve the top-K clean 3D point clouds matching the 2D object crop.

    Combines max-view CLIP visual cosine similarity (``1 - alpha_semantic``) with
    zero-shot CLIP class probability (``alpha_semantic``).
    """
    t0 = time.perf_counter()
    query_crop = prepare_query_crop(pil_img, obj_box)
    if query_emb is None:
        q = encode_images_clip(
            [query_crop], model_name=index.get("model_name", DEFAULT_CLIP_MODEL), device=device, batch_size=1
        )[0]
    else:
        q = np.asarray(query_emb, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-8:
            q = q / q_norm

    view_embs = np.asarray(index["view_embs"], dtype=np.float32)  # (N, M, D)
    vis_all = np.einsum("nmd,d->nm", view_embs, q)
    best_view_idx = np.argmax(vis_all, axis=1)
    vis_sim = vis_all[np.arange(len(vis_all)), best_view_idx]

    class_names: list[str] = index["class_names"]
    text_embs = np.asarray(index["text_embs"], dtype=np.float32)  # (C, D)
    cls_cos = text_embs @ q
    cls_probs = _softmax(25.0 * cls_cos)
    cls_prob_map = {cname: float(prob) for cname, prob in zip(class_names, cls_probs.tolist())}
    pred_classes = sorted(cls_prob_map.items(), key=lambda kv: kv[1], reverse=True)[:5]

    shape_classes: list[str] = index["classes"]
    cls_sim = np.asarray([cls_prob_map.get(c, 0.0) for c in shape_classes], dtype=np.float32)

    alpha = float(np.clip(alpha_semantic, 0.0, 1.0))
    combined = (1.0 - alpha) * vis_sim + alpha * cls_sim

    if class_filter and class_filter != "Tự động (CLIP)":
        mask = np.asarray([c.lower() == class_filter.lower() for c in shape_classes], dtype=bool)
        candidate_indices = np.flatnonzero(mask)
    else:
        candidate_indices = np.arange(len(shape_classes), dtype=np.int64)

    ranked_local = candidate_indices[np.argsort(-combined[candidate_indices])]
    k = min(max(1, int(top_k)), len(ranked_local)) if len(ranked_local) > 0 else 0
    yaw_angles = index.get("yaw_angles", list(DEFAULT_YAW_ANGLES))

    results: list[dict[str, Any]] = []
    for rank, idx_val in enumerate(ranked_local[:k], start=1):
        idx_i = int(idx_val)
        v_idx = int(best_view_idx[idx_i])
        results.append(
            {
                "rank": rank,
                "path": index["paths"][idx_i],
                "object_cls": shape_classes[idx_i],
                "score": float(combined[idx_i]),
                "vis_sim": float(vis_sim[idx_i]),
                "cls_sim": float(cls_sim[idx_i]),
                "best_view_deg": float(yaw_angles[v_idx]) if v_idx < len(yaw_angles) else 0.0,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "results": results,
        "pred_classes": pred_classes,
        "query_crop": query_crop,
        "elapsed_ms": float(elapsed_ms),
    }


def chamfer_distance_np(pc1: np.ndarray, pc2: np.ndarray) -> float:
    """Symmetric squared Chamfer Distance between two unit-sphere-normalized point clouds."""
    p1 = _normalize_unit_sphere(pc1)
    p2 = _normalize_unit_sphere(pc2)
    d1, _ = cKDTree(p2).query(p1, k=1)
    d2, _ = cKDTree(p1).query(p2, k=1)
    return float(np.mean(np.square(d1)) + np.mean(np.square(d2)))
