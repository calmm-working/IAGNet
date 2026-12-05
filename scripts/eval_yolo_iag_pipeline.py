"""Benchmark a fine-tuned 2-class YOLO (0=subject, 1=object) against PIAD ground truth and
measure how IAG-Net affordance-grounding metrics change when GT boxes are replaced by YOLO boxes.

Usage:
    python scripts/eval_yolo_iag_pipeline.py --setting seen --limit 20

Image <-> point-cloud pairing (mirrors ``data_utils/dataset_PIAD.py``, ``run_type='val'``):
    the Test split is paired BY INDEX, i.e. line i of ``Img_Test.txt`` goes with line i of
    ``Box_Test.txt`` and ``Point_Test.txt`` (``self.point_files[index]``). The files are
    pre-aligned (object class of image == class of point cloud on every line, verified for both
    Seen and Unseen). Boxes are additionally matched to images by lower-cased stem, which is
    equivalent to by-index for these lists but is robust to reordering. GT affordance per point is
    the column of the point cloud's GT matrix that corresponds to the image's affordance label.

Detection report (YOLO's top-ranked pair vs LabelMe GT):
    * object: recall@IoU0.5 and mean IoU over ALL images. Images where YOLO found no object count
      as a miss (IoU 0).
    * subject: over images whose GT has a subject. A prediction only counts when the top pair has
      ``has_subject``; otherwise it is a miss (IoU 0).
    * has_subject agreement: fraction of images with a detection where predicted == GT has_subject.

IAG report: metrics averaged over images (None values skipped) with GT boxes vs YOLO boxes. When
YOLO finds no object, ``default_boxes(w, h)`` is used for the YOLO-box run (and counted).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.yolo_detector import bbox_iou  # noqa: E402

METRIC_KEYS = ("AUC", "aIOU", "SIM", "MAE")
IOU_THRES = 0.5


# --------------------------------------------------------------------------- pure helpers
def stem_key(path: str | Path) -> str:
    return Path(str(path).replace("\\", "/")).stem.lower()


def match_by_stem(img_paths: Sequence[str], box_paths: Sequence[str]) -> list[str]:
    """For each image path return the box path with the same lower-cased stem."""
    lookup = {stem_key(b): b for b in box_paths}
    out = []
    for p in img_paths:
        k = stem_key(p)
        if k not in lookup:
            raise KeyError(f"no box file for image stem {k!r}")
        out.append(lookup[k])
    return out


def image_meta(img_path: str | Path) -> tuple[str, str]:
    """(object class, affordance) from ``.../<Object>/<affordance>/Img_*.jpg``."""
    parts = str(img_path).replace("\\", "/").split("/")
    return parts[-3], parts[-2]


def _ratio(num: float, den: int) -> float | None:
    return num / den if den else None


def aggregate_detection(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-image detection records.

    Record keys: ``gt_obj`` box, ``gt_sub`` box, ``gt_has_subject`` bool, and ``pred`` =
    ``(obj_box, sub_box, has_subject)`` of the top pair, or ``None`` if YOLO found no object.
    """
    n = len(records)
    obj_ious: list[float] = []
    sub_ious: list[float] = []
    no_obj = 0
    agree = 0
    with_det = 0
    for r in records:
        pred = r["pred"]
        if pred is None:
            no_obj += 1
            obj_ious.append(0.0)
            if r["gt_has_subject"]:
                sub_ious.append(0.0)
            continue
        p_obj, p_sub, p_has = pred
        with_det += 1
        obj_ious.append(bbox_iou(r["gt_obj"], p_obj))
        if r["gt_has_subject"]:
            sub_ious.append(bbox_iou(r["gt_sub"], p_sub) if p_has else 0.0)
        agree += int(bool(p_has) == bool(r["gt_has_subject"]))

    def summary(ious: list[float]) -> dict[str, Any]:
        hits = sum(1 for v in ious if v >= IOU_THRES)
        return {"n_gt": len(ious), "recall@0.5": _ratio(hits, len(ious)),
                "mean_iou": _ratio(sum(ious), len(ious))}

    return {
        "n_images": n,
        "no_object_found": no_obj,
        "object": summary(obj_ious),
        "subject": summary(sub_ious),
        "has_subject_agreement": _ratio(agree, with_det),
    }


def mean_metrics(rows: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    """Mean of each metric across rows, skipping ``None`` values."""
    out: dict[str, float | None] = {}
    for k in METRIC_KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(vals) / len(vals) if vals else None
    return out


def delta_metrics(gt: dict[str, float | None], pred: dict[str, float | None]) -> dict[str, float | None]:
    """``pred - gt`` per metric (None if either is missing)."""
    return {k: (pred[k] - gt[k]) if gt.get(k) is not None and pred.get(k) is not None else None
            for k in sorted(set(gt) | set(pred))}


# --------------------------------------------------------------------------- pipeline
def _read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _fmt(v: float | None, pct: bool = False) -> str:
    if v is None:
        return "  n/a"
    return f"{v * 100:6.2f}%" if pct else f"{v:7.4f}"


def run(args: argparse.Namespace) -> dict[str, Any]:
    from PIL import Image

    from utils import demo_backend as db
    from utils.yolo_detector import detect, find_yolo_checkpoint, load_yolo

    setting = args.setting.capitalize()
    data_dir = ROOT / "Data" / setting
    imgs = _read_lines(data_dir / "Img_Test.txt")
    boxes = match_by_stem(imgs, _read_lines(data_dir / "Box_Test.txt"))
    points = _read_lines(data_dir / "Point_Test.txt")
    assert len(imgs) == len(points), "Img/Point test lists must be index-aligned"
    if args.limit and args.limit > 0:
        imgs, boxes, points = imgs[:args.limit], boxes[:args.limit], points[:args.limit]

    own = ROOT / "ckpts" / f"yolo_piad_{args.setting}.pt"
    if args.yolo:
        yolo_path = Path(args.yolo)
    elif own.is_file():
        yolo_path = own
    else:
        yolo_path = find_yolo_checkpoint(ROOT)
        print(f"WARNING: {own.name} not found; using {yolo_path} (trained on another setting)")
    if yolo_path is None or not Path(yolo_path).is_file():
        raise SystemExit("YOLO checkpoint not found; pass --yolo")
    iag_path = Path(args.iag) if args.iag else ROOT / "ckpts" / f"IAG_{setting}.pt"
    out_path = Path(args.out) if args.out else ROOT / "runs" / f"eval_pipeline_{args.setting}.json"

    print(f"setting={args.setting} images={len(imgs)} yolo={yolo_path} iag={iag_path}")
    yolo = load_yolo(yolo_path)
    iag = db.load_iag_model(str(iag_path), args.device)

    pc_cache: dict[str, dict[str, Any]] = {}
    det_records: list[dict[str, Any]] = []
    rows_gt: list[dict] = []
    rows_yolo: list[dict] = []
    per_image: list[dict[str, Any]] = []
    fallback_default = 0
    low_conf_fallback = 0
    t_start = time.perf_counter()

    for i, (ip, bp, pp) in enumerate(zip(imgs, boxes, points)):
        img = Image.open(ROOT / ip).convert("RGB")
        w, h = img.size
        gt_obj, gt_sub, gt_has = db.parse_labelme_json((ROOT / bp).read_bytes(), w, h)
        _, aff = image_meta(ip)

        if pp not in pc_cache:
            pc_cache[pp] = db.parse_point_cloud((ROOT / pp).read_bytes(), pp)
        pc = pc_cache[pp]
        if pc["gt_matrix"] is None:
            raise SystemExit(f"{pp} has no GT affordance matrix")
        gt_scores = pc["gt_matrix"][:, db.AFFORDANCE_LABELS.index(aff)]

        _, pair_result = detect(yolo, img, args.conf, args.device)
        if pair_result is None:
            pred = None
            fallback_default += 1
            y_obj, y_sub, y_has = db.default_boxes(w, h)
        else:
            low_conf_fallback += int(bool(pair_result.get("fallback")))
            top = pair_result["pairs"][0]
            y_obj, y_sub, y_has = top["obj_box"], top["sub_box"], bool(top["has_subject"])
            pred = (y_obj, y_sub, y_has)
        det_records.append({"gt_obj": gt_obj, "gt_sub": gt_sub, "gt_has_subject": gt_has, "pred": pred})

        m = {}
        for tag, (ob, sb, hs) in (("gt", (gt_obj, gt_sub, gt_has)), ("yolo", (y_obj, y_sub, y_has))):
            scores, _, _ = db.run_iag_inference(iag, args.device, img, pc["coords"], ob, sb, hs)
            m[tag] = db.compute_grounding_metrics(scores, gt_scores)
        rows_gt.append(m["gt"])
        rows_yolo.append(m["yolo"])
        per_image.append({"img": ip, "affordance": aff, "yolo_found_object": pred is not None,
                          "gt_metrics": m["gt"], "yolo_metrics": m["yolo"]})
        if (i + 1) % 25 == 0 or i + 1 == len(imgs):
            print(f"  [{i + 1}/{len(imgs)}] {time.perf_counter() - t_start:.0f}s", flush=True)

    det = aggregate_detection(det_records)
    mg, my = mean_metrics(rows_gt), mean_metrics(rows_yolo)
    report = {
        "setting": args.setting, "n_images": len(imgs), "conf": args.conf,
        "yolo": str(yolo_path), "iag": str(iag_path),
        "note": "Test split is also YOLO's val set (best.pt chosen on it): detection numbers are optimistic.",
        "detection": det,
        "iag_default_box_fallbacks": fallback_default,
        "low_conf_object_fallbacks": low_conf_fallback,
        "iag_gt_boxes": mg, "iag_yolo_boxes": my, "iag_delta_yolo_minus_gt": delta_metrics(mg, my),
        "per_image": per_image,
    }

    print("\n=== Detection (top-ranked pair vs GT) ===")
    print(f"images: {det['n_images']}   YOLO found no object: {det['no_object_found']}   "
          f"low-confidence object fallbacks: {low_conf_fallback}")
    for name in ("object", "subject"):
        d = det[name]
        print(f"{name:8s} n_gt={d['n_gt']:4d}  recall@0.5={_fmt(d['recall@0.5'], True)}  "
              f"mean IoU={_fmt(d['mean_iou'])}")
    print(f"has_subject agreement (images with detection): {_fmt(det['has_subject_agreement'], True)}")
    print(f"\n=== IAG-Net metrics (mean over {len(imgs)} images; default-box fallbacks: {fallback_default}) ===")
    print(f"{'':12s}" + "".join(f"{k:>10s}" for k in METRIC_KEYS))
    for label, row in (("GT boxes", mg), ("YOLO boxes", my), ("delta", report["iag_delta_yolo_minus_gt"])):
        print(f"{label:12s}" + "".join(f"{_fmt(row[k]):>10s}" for k in METRIC_KEYS))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {out_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=["seen", "unseen"], default="seen")
    ap.add_argument("--yolo", default=None, help="YOLO weights (default: find_yolo_checkpoint)")
    ap.add_argument("--iag", default=None, help="IAG-Net checkpoint (default: ckpts/IAG_<Setting>.pt)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="0 = all images")
    ap.add_argument("--out", default=None, help="default: runs/eval_pipeline_<setting>.json")
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
