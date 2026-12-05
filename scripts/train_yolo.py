"""Fine-tune a 2-class (subject, object) YOLO detector on PIAD.

Usage:
    python scripts/train_yolo.py --setting seen --model yolov8n.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setting", choices=["seen", "unseen", "combined"], default="seen")
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt or yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="16 used 1.95 GB VRAM on a 4 GB RTX 3050")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=1, help="each worker ~0.8 GB RAM; val uses 2x")
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true", help="resume from runs/yolo/<name>/weights/last.pt")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    data_yaml = ROOT / "datasets" / f"piad_yolo_{args.setting}" / "data.yaml"
    if not data_yaml.is_file():
        raise SystemExit(f"Missing {data_yaml}; run scripts/prepare_yolo_dataset.py --setting {args.setting}")

    model_stem = Path(args.model).stem
    weights_dir = ROOT / "ckpts" / "yolo_base"
    weights_dir.mkdir(parents=True, exist_ok=True)
    base = weights_dir / args.model
    run_name = f"piad_{args.setting}_{model_stem}"
    last = ROOT / "runs" / "yolo" / run_name / "weights" / "last.pt"
    if args.resume:
        if not last.is_file():
            raise SystemExit(f"--resume: {last} not found")
        model = YOLO(str(last))
        model.train(resume=str(last), workers=args.workers, batch=args.batch)
    else:
        model = YOLO(str(base) if base.is_file() else args.model)
        _train(model, args, data_yaml, run_name)
    _finish(model, args, data_yaml)
    return 0


def _train(model, args, data_yaml: Path, run_name: str) -> None:
    model.train(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
        amp=True,
        workers=args.workers,
        project=str(ROOT / "runs" / "yolo"),
        name=run_name,
        exist_ok=True,
        plots=True,
    )


def _finish(model, args, data_yaml: Path) -> None:
    from ultralytics import YOLO

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    best_model = YOLO(str(best))
    metrics = best_model.val(data=str(data_yaml), imgsz=args.imgsz, batch=args.batch, device=args.device,
                             workers=args.workers, plots=False)

    names = best_model.names
    report = {
        "setting": args.setting,
        "model": args.model,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "per_class": {
            names[int(c)]: {"mAP50": float(metrics.box.ap50[i]), "mAP50_95": float(metrics.box.ap[i])}
            for i, c in enumerate(metrics.box.ap_class_index)
        },
    }
    print(json.dumps(report, indent=2))

    dst = ROOT / "ckpts" / f"yolo_piad_{args.setting}.pt"
    shutil.copy2(best, dst)
    (ROOT / "ckpts" / f"yolo_piad_{args.setting}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {dst}")


if __name__ == "__main__":
    raise SystemExit(main())
