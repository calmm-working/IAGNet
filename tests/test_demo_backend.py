import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.demo_backend import discover_checkpoints  # noqa: E402


def test_discover_checkpoints_excludes_yolo_and_point_e(tmp_path):
    for rel in [
        "ckpts/IAG_Seen.pt",
        "ckpts/IAG_yolo_boxes_finetune.pt",
        "ckpts/yolo_piad_seen.pt",
        "ckpts/yolo_base/yolov8n.pt",
        "ckpts/point_e/base40M.pt",
        "runs/yolo/piad_seen_yolov8n/weights/best.pt",
        "runs/exp1/best_model.pt",
    ]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    found = sorted(p.relative_to(tmp_path).as_posix() for p in discover_checkpoints(tmp_path))
    assert found == ["ckpts/IAG_Seen.pt", "ckpts/IAG_yolo_boxes_finetune.pt", "runs/exp1/best_model.pt"]
