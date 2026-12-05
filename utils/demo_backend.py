"""Backend utilities for the interactive IAG-Net Streamlit demo."""

from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

AFFORDANCE_LABELS = [
    "grasp", "contain", "lift", "open",
    "lay", "sit", "support", "wrapgrasp", "pour", "move", "display",
    "push", "listen", "wear", "press", "cut", "stab",
]

OBJECT_CLASSES = [
    "Bag", "Bed", "Bottle", "Bowl", "Chair", "Clock", "Dishwasher",
    "Display", "Door", "Earphone", "Faucet", "Hat", "Keyboard", "Knife",
    "Laptop", "Microwave", "Mug", "Refrigerator", "Scissors",
    "StorageFurniture", "Table", "TrashCan", "Vase",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

COLORSCALES: dict[str, Any] = {
    "IAG Red-Gray": [[0.0, "rgb(190, 190, 190)"], [1.0, "rgb(255, 0, 0)"]],
    "Turbo": "Turbo",
    "Plasma": "Plasma",
    "Viridis": "Viridis",
}

_PLY_SCALAR_STRUCT = {
    "char": ("b", 1), "int8": ("b", 1),
    "uchar": ("B", 1), "uint8": ("B", 1),
    "short": ("h", 2), "int16": ("h", 2),
    "ushort": ("H", 2), "uint16": ("H", 2),
    "int": ("i", 4), "int32": ("i", 4),
    "uint": ("I", 4), "uint32": ("I", 4),
    "float": ("f", 4), "float32": ("f", 4),
    "double": ("d", 8), "float64": ("d", 8),
}


def discover_demo_assets(demo_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return sorted demo images and point cloud files inside ``demo_dir``."""
    if not demo_dir.exists():
        return [], []
    imgs = sorted(
        p for p in demo_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    points = sorted(
        p for p in demo_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".ply", ".xyz", ".npy"}
    )
    return imgs, points


def detect_object_class(filename: str) -> str | None:
    """Infer PIAD object class from an image or point-cloud filename."""
    stem = Path(filename).stem
    lower_stem = stem.lower()
    tokens = {tok.lower() for tok in stem.split("_")}
    for cls_name in sorted(OBJECT_CLASSES, key=len, reverse=True):
        if cls_name.lower() in tokens:
            return cls_name
    for cls_name in sorted(OBJECT_CLASSES, key=len, reverse=True):
        if cls_name.lower() in lower_stem:
            return cls_name
    return None


def _read_nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]


def build_dataset_index(root_dir: Path) -> dict[str, Any]:
    """Index ``Data/Seen``, ``Data/Unseen``, and ``Demo/`` for one-click paired loading."""
    splits: dict[str, list[dict[str, str]]] = {}
    by_stem: dict[str, dict[str, str]] = {}
    points_by_cls: dict[str, list[str]] = {}

    def _add_point(cls_name: str, rel_path: str) -> None:
        key = cls_name.lower()
        lst = points_by_cls.setdefault(key, [])
        if rel_path not in lst:
            lst.append(rel_path)

    # Index Demo/ assets first (Data/ Test will override stem priority if duplicated)
    demo_imgs, demo_pts = discover_demo_assets(root_dir / "Demo")
    demo_pts_by_cls: dict[str, str] = {}
    for p in demo_pts:
        cls_name = detect_object_class(p.name)
        if cls_name:
            rel = str(p.relative_to(root_dir)).replace("\\", "/")
            demo_pts_by_cls.setdefault(cls_name.lower(), rel)
            _add_point(cls_name, rel)

    for img_p in demo_imgs:
        cls_name = detect_object_class(img_p.name) or "Unknown"
        aff = infer_affordance_from_name(img_p.name) or "unknown"
        box_p = img_p.with_suffix(".json")
        pt_rel = demo_pts_by_cls.get(cls_name.lower(), "")
        entry = {
            "setting": "Demo",
            "split": "Demo",
            "filename": img_p.name,
            "img_rel": str(img_p.relative_to(root_dir)).replace("\\", "/"),
            "box_rel": str(box_p.relative_to(root_dir)).replace("\\", "/") if box_p.is_file() else "",
            "point_rel": pt_rel,
            "object_cls": cls_name,
            "affordance": aff,
        }
        by_stem[img_p.stem.lower()] = entry

    data_dir = root_dir / "Data"
    for setting in ("Seen", "Unseen"):
        for split in ("Test", "Train"):
            base = data_dir / setting
            img_lines = _read_nonempty_lines(base / f"Img_{split}.txt")
            box_lines = _read_nonempty_lines(base / f"Box_{split}.txt")
            pt_lines = _read_nonempty_lines(base / f"Point_{split}.txt")
            if not img_lines:
                continue

            box_by_stem = {Path(b).stem.lower(): b for b in box_lines}
            split_pts_by_cls: dict[str, list[str]] = {}
            for pt_rel in pt_lines:
                pt_parts = Path(pt_rel).parts
                pt_cls = pt_parts[-2] if len(pt_parts) >= 2 else (detect_object_class(pt_rel) or "")
                if pt_cls:
                    split_pts_by_cls.setdefault(pt_cls.lower(), []).append(pt_rel)
                    _add_point(pt_cls, pt_rel)

            entries: list[dict[str, str]] = []
            for idx, img_rel in enumerate(img_lines):
                p = Path(img_rel)
                obj_cls = p.parts[-3] if len(p.parts) >= 3 else (detect_object_class(p.name) or "Unknown")
                aff = p.parts[-2] if len(p.parts) >= 2 else (infer_affordance_from_name(p.name) or "unknown")
                box_rel = box_by_stem.get(p.stem.lower(), "")
                if split == "Test" and idx < len(pt_lines):
                    point_rel = pt_lines[idx]
                else:
                    cls_pts = split_pts_by_cls.get(obj_cls.lower(), [])
                    point_rel = cls_pts[idx % len(cls_pts)] if cls_pts else ""

                entry = {
                    "setting": setting,
                    "split": split,
                    "filename": p.name,
                    "img_rel": img_rel,
                    "box_rel": box_rel,
                    "point_rel": point_rel,
                    "object_cls": obj_cls,
                    "affordance": aff,
                }
                entries.append(entry)
                if split == "Test" or p.stem.lower() not in by_stem:
                    by_stem[p.stem.lower()] = entry

            splits[f"{setting} / {split}"] = entries

    return {"splits": splits, "by_stem": by_stem, "points_by_cls": points_by_cls}


def auto_resolve_from_image(
    filename: str,
    root_dir: Path,
    dataset_index: dict[str, Any],
    override_cls: str | None = None,
) -> dict[str, Any]:
    """Resolve matching LabelMe box JSON and 3D point cloud from a single image filename."""
    stem_key = _clean_stem(filename)
    exact = dataset_index.get("by_stem", {}).get(stem_key)
    points_by_cls = dataset_index.get("points_by_cls", {})

    if exact and (override_cls is None or override_cls.lower() == exact["object_cls"].lower()):
        box_path = root_dir / exact["box_rel"] if exact["box_rel"] else None
        point_path = root_dir / exact["point_rel"] if exact["point_rel"] else None
        if box_path and not box_path.is_file():
            box_path = None
        if point_path and not point_path.is_file():
            point_path = None
        cls_pts = points_by_cls.get(exact["object_cls"].lower(), [])
        return {
            "match_type": "exact",
            "source_tag": f"{exact['setting']} / {exact['split']}",
            "object_cls": exact["object_cls"],
            "affordance": exact["affordance"],
            "box_path": box_path,
            "point_path": point_path,
            "class_points": cls_pts,
        }

    detected_cls = override_cls or detect_object_class(filename)
    cls_pts = points_by_cls.get(detected_cls.lower(), []) if detected_cls else []
    point_path = (root_dir / cls_pts[0]) if cls_pts else None
    if point_path and not point_path.is_file():
        point_path = None

    return {
        "match_type": "class" if point_path else "none",
        "source_tag": detected_cls or "",
        "object_cls": detected_cls,
        "affordance": infer_affordance_from_name(filename),
        "box_path": None,
        "point_path": point_path,
        "class_points": cls_pts,
    }


def discover_checkpoints(root_dir: Path) -> list[Path]:
    """Scan ``ckpts/`` and ``runs/`` for IAG-Net checkpoint files."""
    candidates: list[Path] = []
    for folder_name in ("ckpts", "runs"):
        folder = root_dir / folder_name
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*.pt")) + sorted(folder.rglob("*.pth")):
            dirs = [s.lower() for s in p.relative_to(root_dir).parts[:-1]]
            name = p.name.lower()
            # Skip backbone weights and non-IAG models (YOLO detectors, Point-E diffusion weights).
            if (name == "resnet18.pth" or name.startswith(("yolo_piad_", "yolov", "yolo11"))
                    or any(d.startswith("yolo") or d == "point_e" for d in dirs)):
                continue
            candidates.append(p)
    return candidates


def _clean_stem(name: str) -> str:
    """Normalize stem by stripping duplicate download suffixes like `` (1)``."""
    import re
    return re.sub(r"\s*\(\d+\)$", "", Path(name).stem).strip().lower()


def infer_affordance_from_name(name: str) -> str | None:
    """Extract PIAD affordance label from filename like ``Img_Test_Bag_lift_1.jpg``."""
    parts = _clean_stem(name).split("_")
    if len(parts) >= 2 and parts[-2] in AFFORDANCE_LABELS:
        return parts[-2]
    return None


def _clamp_box(box: list[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = box
    x_min = max(0, min(int(round(min(x1, x2))), width - 1))
    x_max = max(x_min + 1, min(int(round(max(x1, x2))), width))
    y_min = max(0, min(int(round(min(y1, y2))), height - 1))
    y_max = max(y_min + 1, min(int(round(max(y1, y2))), height))
    return [x_min, y_min, x_max, y_max]


def default_boxes(width: int, height: int) -> tuple[list[int], list[int], bool]:
    """Return sensible fallback boxes for an unannotated image."""
    obj_box = [int(width * 0.25), int(height * 0.30), int(width * 0.75), int(height * 0.85)]
    sub_box = [int(width * 0.15), int(height * 0.10), int(width * 0.85), int(height * 0.90)]
    return obj_box, sub_box, True


def parse_labelme_json(
    raw_bytes: bytes, img_width: int, img_height: int
) -> tuple[list[int], list[int], bool]:
    """Parse ``object`` and ``subject`` rectangles from LabelMe JSON bytes."""
    data = json.loads(raw_bytes.decode("utf-8"))
    obj_pts = None
    sub_pts = None
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        pts = shape.get("points", [])
        if len(pts) >= 2:
            flat = [pts[0][0], pts[0][1], pts[1][0], pts[1][1]]
            if label == "object":
                obj_pts = flat
            elif label == "subject":
                sub_pts = flat

    def_obj, def_sub, _ = default_boxes(img_width, img_height)
    obj_box = _clamp_box(obj_pts, img_width, img_height) if obj_pts else def_obj
    if sub_pts is not None:
        sub_box = _clamp_box(sub_pts, img_width, img_height)
        has_subject = True
    else:
        sub_box = def_sub
        has_subject = False
    return obj_box, sub_box, has_subject


def build_labelme_json(
    image_name: str,
    img_width: int,
    img_height: int,
    obj_box: list[int],
    sub_box: list[int],
    has_subject: bool,
) -> bytes:
    """Serialize bounding boxes into LabelMe JSON compatible with PIAD."""
    shapes = [
        {
            "label": "object",
            "line_color": None,
            "fill_color": None,
            "points": [[float(obj_box[0]), float(obj_box[1])], [float(obj_box[2]), float(obj_box[3])]],
            "shape_type": "rectangle",
            "flags": {},
        }
    ]
    if has_subject:
        shapes.insert(
            0,
            {
                "label": "subject",
                "line_color": None,
                "fill_color": None,
                "points": [[float(sub_box[0]), float(sub_box[1])], [float(sub_box[2]), float(sub_box[3])]],
                "shape_type": "rectangle",
                "flags": {},
            },
        )
    payload = {
        "version": "3.16.7",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageHeight": img_height,
        "imageWidth": img_width,
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def _parse_ply_bytes(raw_bytes: bytes) -> np.ndarray:
    """Parse ASCII or little-endian binary PLY vertex coordinates into ``(N, 3)``."""
    header_end = raw_bytes.find(b"end_header")
    if header_end == -1:
        raise ValueError("Invalid PLY file: missing 'end_header'.")
    line_end = raw_bytes.find(b"\n", header_end)
    body_start = line_end + 1 if line_end != -1 else header_end + len(b"end_header")
    header_lines = raw_bytes[:header_end].decode("ascii", errors="ignore").splitlines()

    fmt = "ascii"
    vertex_count = 0
    in_vertex = False
    props: list[tuple[str, str]] = []
    for line in header_lines:
        tokens = line.strip().split()
        if not tokens:
            continue
        if tokens[0] == "format" and len(tokens) >= 2:
            fmt = tokens[1]
        elif tokens[0] == "element":
            in_vertex = len(tokens) >= 3 and tokens[1] == "vertex"
            if in_vertex:
                vertex_count = int(tokens[2])
        elif tokens[0] == "property" and in_vertex:
            if tokens[1] == "list":
                raise ValueError("Unsupported list property in PLY vertex section.")
            props.append((tokens[1], tokens[2]))

    prop_names = [name for _, name in props]
    if not all(axis in prop_names for axis in ("x", "y", "z")):
        raise ValueError("PLY file does not contain x, y, z vertex properties.")
    ix, iy, iz = prop_names.index("x"), prop_names.index("y"), prop_names.index("z")

    if fmt == "ascii":
        text_lines = raw_bytes[body_start:].decode("ascii", errors="ignore").splitlines()
        rows = []
        for line in text_lines:
            parts = line.strip().split()
            if len(parts) >= len(props):
                rows.append([float(parts[ix]), float(parts[iy]), float(parts[iz])])
            if len(rows) == vertex_count:
                break
        return np.asarray(rows, dtype=np.float32)

    if fmt != "binary_little_endian":
        raise ValueError(f"Unsupported PLY format '{fmt}' (supports ascii and binary_little_endian).")

    fmt_str = "<" + "".join(_PLY_SCALAR_STRUCT[ptype][0] for ptype, _ in props)
    stride = struct.calcsize(fmt_str)
    body = raw_bytes[body_start:]
    coords = np.empty((vertex_count, 3), dtype=np.float32)
    for i in range(vertex_count):
        vals = struct.unpack_from(fmt_str, body, i * stride)
        coords[i, 0] = vals[ix]
        coords[i, 1] = vals[iy]
        coords[i, 2] = vals[iz]
    return coords


def _parse_text_points(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Parse PIAD-annotated ``.txt`` or generic numeric ``.txt/.xyz/.csv``."""
    lines = [ln.strip() for ln in raw_bytes.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Point cloud text file is empty.")

    first_tokens = lines[0].replace(",", " ").split()
    is_piad = False
    if len(first_tokens) >= 5:
        try:
            float(first_tokens[1])
        except ValueError:
            is_piad = True

    if is_piad:
        shape_id = first_tokens[0]
        object_cls = first_tokens[1]
        numeric_rows = []
        for ln in lines:
            toks = ln.split()
            numeric_rows.append([float(x) for x in toks[2:]])
        arr = np.asarray(numeric_rows, dtype=np.float32)
        coords = arr[:, :3]
        gt_matrix = arr[:, 3:] if arr.shape[1] >= 3 + len(AFFORDANCE_LABELS) else None
        return coords, gt_matrix, {"shape_id": shape_id, "object_cls": object_cls}

    numeric_rows = []
    for ln in lines:
        toks = ln.replace(",", " ").split()
        if toks[0].startswith("#"):
            continue
        numeric_rows.append([float(x) for x in toks[:3]])
    arr = np.asarray(numeric_rows, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("Point cloud text file must contain at least 3 numeric columns (x, y, z).")
    return arr[:, :3], None, {}


def parse_point_cloud(
    raw_bytes: bytes, filename: str, target_points: int = 2048
) -> dict[str, Any]:
    """Load a point cloud (PIAD ``.txt``, ``.xyz``, ``.npy``, ``.ply``) and normalize to ``target_points``."""
    ext = Path(filename).suffix.lower()
    meta: dict[str, Any] = {}
    gt_matrix: np.ndarray | None = None

    if ext == ".npy":
        import io
        arr = np.load(io.BytesIO(raw_bytes))
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError("NumPy point cloud must have shape (N, >=3).")
        coords = arr[:, :3].astype(np.float32)
    elif ext == ".ply":
        coords = _parse_ply_bytes(raw_bytes)
    else:
        coords, gt_matrix, meta = _parse_text_points(raw_bytes)

    orig_count = int(coords.shape[0])
    if orig_count == 0:
        raise ValueError("Point cloud contains zero points.")

    if orig_count != target_points:
        rng = np.random.default_rng(42)
        replace = orig_count < target_points
        indices = rng.choice(orig_count, size=target_points, replace=replace)
        coords = coords[indices]
        if gt_matrix is not None:
            gt_matrix = gt_matrix[indices]

    return {
        "coords": coords.astype(np.float32),
        "gt_matrix": gt_matrix,
        "orig_count": orig_count,
        "shape_id": meta.get("shape_id"),
        "object_cls": meta.get("object_cls"),
    }


def normalize_point_cloud(coords: np.ndarray) -> np.ndarray:
    """Center at origin and scale to unit sphere, matching ``PIAD`` / ``inference.py``."""
    centroid = np.mean(coords, axis=0)
    pc = coords - centroid
    max_norm = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    if max_norm > 1e-8:
        pc = pc / max_norm
    return pc.astype(np.float32)


def draw_boxes_on_image(
    pil_img: Image.Image,
    obj_box: list[int],
    sub_box: list[int],
    has_subject: bool,
) -> Image.Image:
    """Draw labeled ``object`` (red) and ``subject`` (amber) boxes on a copy of ``pil_img``."""
    canvas = pil_img.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    stroke = max(2, int(round(min(w, h) / 140)))
    font = ImageFont.load_default()

    boxes_to_draw: list[tuple[str, list[int], tuple[int, int, int]]] = []
    if has_subject:
        boxes_to_draw.append(("subject", sub_box, (245, 158, 11)))
    boxes_to_draw.append(("object", obj_box, (239, 68, 68)))

    for name, box, color in boxes_to_draw:
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)
        label_pad = max(3, stroke)
        text_bbox = draw.textbbox((0, 0), name, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        ty1 = max(0, y1 - th - label_pad * 2)
        draw.rectangle([x1, ty1, x1 + tw + label_pad * 2, ty1 + th + label_pad * 2], fill=color)
        draw.text((x1 + label_pad, ty1 + label_pad), name, fill=(255, 255, 255), font=font)

    return canvas


def check_torch_environment() -> dict[str, Any]:
    """Check whether PyTorch and CUDA are available in the active Python environment."""
    try:
        import torch  # noqa: WPS433
    except Exception as exc:
        return {"torch_available": False, "cuda_available": False, "device_name": None, "error": str(exc)}

    cuda_ok = bool(torch.cuda.is_available())
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    return {
        "torch_available": True,
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "device_name": dev_name,
        "error": None,
    }


def load_iag_model(ckpt_path: str, device_str: str):
    """Instantiate ``IAG`` (17 affordance classes) and load checkpoint weights."""
    import torch  # noqa: WPS433
    from model.IAGNet import get_IAGNet  # noqa: WPS433

    device = torch.device(device_str)
    model = get_IAGNet(pre_train=False, num_affordance=len(AFFORDANCE_LABELS))
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint

    cleaned = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned)
    model = model.to(device)
    model.eval()
    return model


def _scale_box(box: list[int], orig_w: int, orig_h: int, target_size: int = 224) -> list[float]:
    sx = target_size / float(orig_w)
    sy = target_size / float(orig_h)
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def run_iag_inference(
    model: Any,
    device_str: str,
    pil_img: Image.Image,
    coords: np.ndarray,
    obj_box: list[int],
    sub_box: list[int],
    has_subject: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run IAG-Net forward pass and return ``(point_scores, affordance_probs, elapsed_ms)``."""
    import torch  # noqa: WPS433

    orig_w, orig_h = pil_img.size
    scaled_obj = _scale_box(obj_box, orig_w, orig_h, 224)
    scaled_sub = _scale_box(sub_box, orig_w, orig_h, 224) if has_subject else [0.0, 0.0, 0.0, 0.0]

    resized = pil_img.convert("RGB").resize((224, 224))
    img_np = np.asarray(resized, dtype=np.float32) / 255.0
    img_np = (img_np - IMAGENET_MEAN) / IMAGENET_STD
    img_np = np.transpose(img_np, (2, 0, 1))

    norm_pc = normalize_point_cloud(coords).T  # (3, 2048)

    device = torch.device(device_str)
    img_t = torch.from_numpy(img_np).unsqueeze(0).to(device)
    pts_t = torch.from_numpy(norm_pc).unsqueeze(0).to(device)
    sub_t = torch.tensor(scaled_sub, dtype=torch.float32, device=device).unsqueeze(0)
    obj_t = torch.tensor(scaled_obj, dtype=torch.float32, device=device).unsqueeze(0)

    t0 = time.perf_counter()
    with torch.no_grad():
        pred_3d, logits, _ = model(img_t, pts_t, sub_t, obj_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        scores = pred_3d.squeeze().cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return scores.astype(np.float32), probs.astype(np.float32), elapsed_ms


def compute_grounding_metrics(pred_scores: np.ndarray, gt_scores: np.ndarray) -> dict[str, float | None]:
    """Compute ``AUC``, ``aIOU``, ``SIM``, and ``MAE`` against ground-truth affordance scores."""
    mae = float(np.mean(np.abs(pred_scores - gt_scores)))
    eps = 1e-12
    p_norm = pred_scores / (pred_scores.sum() + eps)
    g_norm = gt_scores / (gt_scores.sum() + eps)
    sim = float(np.sum(np.minimum(p_norm, g_norm)))
    gt_bin = (gt_scores >= 0.5).astype(int)

    if np.sum(gt_bin) == 0 or np.sum(gt_bin) == len(gt_bin):
        return {"AUC": None, "aIOU": None, "SIM": sim, "MAE": mae}

    auc = float(roc_auc_score(gt_bin, pred_scores))
    ious = []
    for thre in np.linspace(0.0, 1.0, 20):
        pred_mask = (pred_scores >= thre).astype(int)
        inter = np.sum(pred_mask & gt_bin)
        union = np.sum(pred_mask | gt_bin)
        ious.append(float(inter) / float(union) if union > 0 else 0.0)
    return {"AUC": auc, "aIOU": float(np.mean(ious)), "SIM": sim, "MAE": mae}


def build_ply_bytes(coords: np.ndarray, scores: np.ndarray | None = None) -> bytes:
    """Export point cloud coordinates with IAG red-gray RGB colors to ASCII PLY bytes."""
    n = coords.shape[0]
    if scores is None:
        rgb = np.full((n, 3), 190, dtype=np.uint8)
    else:
        s = np.clip(scores, 0.0, 1.0)[:, None]
        ref = np.array([[255.0, 0.0, 0.0]])
        bg = np.array([[190.0, 190.0, 190.0]])
        rgb = np.clip((ref - bg) * s + bg, 0, 255).astype(np.uint8)

    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    lines = [
        f"{coords[i, 0]:.6f} {coords[i, 1]:.6f} {coords[i, 2]:.6f} {rgb[i, 0]} {rgb[i, 1]} {rgb[i, 2]}"
        for i in range(n)
    ]
    return (header + "\n".join(lines) + "\n").encode("ascii")


def build_3d_point_figure(
    coords: np.ndarray,
    scores: np.ndarray | None,
    title: str,
    threshold: float = 0.0,
    point_size: float = 3.5,
    colorscale_name: str = "IAG Red-Gray",
    height: int = 500,
) -> go.Figure:
    """Create an interactive Plotly 3D scatter figure for a point cloud."""
    fig = go.Figure()

    if scores is None:
        fig.add_trace(
            go.Scatter3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                mode="markers",
                marker=dict(size=point_size, color="rgb(155, 165, 180)", opacity=0.9),
                hovertemplate="x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<extra></extra>",
                showlegend=False,
            )
        )
    else:
        active = scores >= threshold
        inactive = ~active

        if np.any(inactive):
            fig.add_trace(
                go.Scatter3d(
                    x=coords[inactive, 0],
                    y=coords[inactive, 1],
                    z=coords[inactive, 2],
                    mode="markers",
                    name=f"< {threshold:.2f}",
                    marker=dict(size=max(1.5, point_size * 0.75), color="rgb(205, 208, 214)", opacity=0.35),
                    customdata=scores[inactive],
                    hovertemplate="Score: %{customdata:.3f}<br>x: %{x:.3f}, y: %{y:.3f}, z: %{z:.3f}<extra></extra>",
                )
            )

        if np.any(active):
            fig.add_trace(
                go.Scatter3d(
                    x=coords[active, 0],
                    y=coords[active, 1],
                    z=coords[active, 2],
                    mode="markers",
                    name=f">= {threshold:.2f}",
                    marker=dict(
                        size=point_size,
                        color=scores[active],
                        colorscale=COLORSCALES.get(colorscale_name, COLORSCALES["IAG Red-Gray"]),
                        cmin=0.0,
                        cmax=1.0,
                        colorbar=dict(title="Score", thickness=14, len=0.7),
                        opacity=0.95,
                    ),
                    customdata=scores[active],
                    hovertemplate="Score: %{customdata:.3f}<br>x: %{x:.3f}, y: %{y:.3f}, z: %{z:.3f}<extra></extra>",
                )
            )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=height,
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(
            aspectmode="data",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(up=dict(x=0, y=1, z=0), eye=dict(x=1.4, y=0.85, z=1.65)),
        ),
        showlegend=False,
    )
    return fig


def build_affordance_bar_figure(probs: np.ndarray, top_k: int = 8) -> go.Figure:
    """Create a horizontal bar chart of the top-K predicted affordance classes."""
    idx = np.argsort(probs)[-top_k:]
    labels = [AFFORDANCE_LABELS[i] for i in idx]
    values = [float(probs[i]) * 100.0 for i in idx]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=values,
                colorscale=[[0.0, "#94a3b8"], [1.0, "#ef4444"]],
            ),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Dự đoán loại Affordance (Top-K)",
        height=300,
        margin=dict(l=10, r=40, t=40, b=20),
        xaxis=dict(title="Xác suất (%)", range=[0, min(105.0, max(values) * 1.25 + 5.0)]),
        yaxis=dict(title=""),
    )
    return fig
