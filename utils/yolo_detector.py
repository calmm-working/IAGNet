"""YOLO subject/object detection with interaction-aware (subject, object) pairing.

All boxes are ``[x1, y1, x2, y2]`` in ORIGINAL image pixels. ``run_iag_inference`` scales
them to 224x224 itself, so callers must not rescale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

SUBJECT, OBJECT = 0, 1


@dataclass
class Detection:
    cls: int
    conf: float
    box: list[int] = field(default_factory=list)


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _center_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0)


def pair_detections(dets: list[Detection], width: int, height: int) -> dict[str, Any] | None:
    """Rank candidate (subject, object) pairs. Returns ``None`` when no object is found.

    Result: ``{"pairs": [...sorted by score desc], "detections": dets}``; each pair has
    ``obj_box``, ``sub_box``, ``has_subject``, ``score``, ``obj_conf``, ``sub_conf``.
    """
    subjects = [d for d in dets if d.cls == SUBJECT]
    objects = [d for d in dets if d.cls == OBJECT]
    if not objects:
        return None

    pairs: list[dict[str, Any]] = []
    if not subjects:
        for o in objects:
            pairs.append({"obj_box": list(o.box), "sub_box": [0, 0, 0, 0], "has_subject": False,
                          "score": float(o.conf), "obj_conf": float(o.conf), "sub_conf": 0.0})
    else:
        diag = math.hypot(width, height) or 1.0
        for s in subjects:
            for o in objects:
                iou = bbox_iou(s.box, o.box)
                dist = _center_distance(s.box, o.box) / diag
                score = (s.conf * o.conf) * (1.0 + 2.0 * iou) * math.exp(-2.5 * dist)
                pairs.append({"obj_box": list(o.box), "sub_box": list(s.box), "has_subject": True,
                              "score": float(score), "obj_conf": float(o.conf), "sub_conf": float(s.conf)})
    pairs.sort(key=lambda p: p["score"], reverse=True)
    return {"pairs": pairs, "detections": dets}


def select_pairs(dets: list[Detection], width: int, height: int,
                 conf_thres: float = 0.25) -> dict[str, Any] | None:
    """Pair detections above ``conf_thres``; if no object clears it, fall back to the best object.

    ``dets`` should come from a low-confidence prediction (e.g. conf=0.01). Fallback keeps only the
    highest-confidence object, paired with confident subjects (or the best low-confidence subject).
    Result has ``fallback`` = True when the fallback was used; ``None`` if there is no object at all.
    """
    confident = [d for d in dets if d.conf >= conf_thres]
    if any(d.cls == OBJECT for d in confident):
        res = pair_detections(confident, width, height)
        res["fallback"] = False
        return res
    objects = [d for d in dets if d.cls == OBJECT]
    if not objects:
        return None
    best_obj = max(objects, key=lambda d: d.conf)
    subjects = [d for d in confident if d.cls == SUBJECT]
    if not subjects:
        low_subjects = [d for d in dets if d.cls == SUBJECT]
        subjects = [max(low_subjects, key=lambda d: d.conf)] if low_subjects else []
    res = pair_detections([best_obj, *subjects], width, height)
    res["pairs"] = res["pairs"][:1]
    res["fallback"] = True
    return res


def _clamp(box: list[float], w: int, h: int) -> list[int]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((min(max(x1, 0.0), w), min(max(x2, 0.0), w)))
    y1, y2 = sorted((min(max(y1, 0.0), h), min(max(y2, 0.0), h)))
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def find_yolo_checkpoint(root: Path) -> Path | None:
    for name in ("yolo_piad_seen.pt", "yolo_piad_combined.pt", "yolo_piad_unseen.pt"):
        p = root / "ckpts" / name
        if p.is_file():
            return p
    return None


YOLO_CHOICES = {
    "Combined": "yolo_piad_combined.pt",
    "Seen": "yolo_piad_seen.pt",
    "Unseen": "yolo_piad_unseen.pt",
}


def available_yolo_checkpoints(root: Path) -> dict[str, Path]:
    """``{label: path}`` for the trained PIAD YOLO weights present in ``root/ckpts``."""
    out = {}
    for label, name in YOLO_CHOICES.items():
        p = Path(root) / "ckpts" / name
        if p.is_file():
            out[label] = p
    return out


def yolo_choice_for_iag(iag_ckpt: str | Path | None, available: Sequence[str]) -> str | None:
    """YOLO setting matching an IAG checkpoint name (``IAG_Unseen.pt`` -> ``Unseen``).

    Names mentioning neither setting map to ``Combined``; falls back to the first available label.
    """
    if not available:
        return None
    name = Path(iag_ckpt).stem.lower() if iag_ckpt else ""
    want = "Unseen" if "unseen" in name else "Seen" if "seen" in name else "Combined"
    return want if want in available else next(iter(available))


def load_yolo(weights: str | Path):
    from ultralytics import YOLO

    return YOLO(str(weights))


FALLBACK_CONF = 0.01


def detect(model: Any, pil_img, conf_thres: float = 0.25, device: str | int = 0,
           imgsz: int = 640, fallback: bool = True) -> tuple[list[Detection], dict[str, Any] | None]:
    """Run YOLO once on a PIL image; return ``(detections, pair_result)``.

    With ``fallback`` the model is run at ``FALLBACK_CONF`` and :func:`select_pairs` decides,
    so an image whose object scores below ``conf_thres`` still gets its best object box.
    """
    img = pil_img.convert("RGB")
    w, h = img.size
    run_conf = min(conf_thres, FALLBACK_CONF) if fallback else conf_thres
    res = model.predict(img, conf=run_conf, iou=0.45, imgsz=imgsz, device=device, verbose=False)[0]
    dets: list[Detection] = []
    if res.boxes is not None:
        for xyxy, c, k in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist(),
                              res.boxes.cls.cpu().tolist()):
            dets.append(Detection(int(k), float(c), _clamp(xyxy, w, h)))
    if not fallback:
        out = pair_detections(dets, w, h)
        if out is not None:
            out["fallback"] = False
        return dets, out
    out = select_pairs(dets, w, h, conf_thres)
    if out is not None:  # report only confident boxes (plus the fallback ones actually used)
        used = {tuple(b) for p in out["pairs"] for b in (p["obj_box"], p["sub_box"])}
        out["detections"] = [d for d in dets if d.conf >= conf_thres or tuple(d.box) in used]
    return dets, out
