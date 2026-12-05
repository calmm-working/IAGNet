import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.yolo_detector import Detection, bbox_iou, pair_detections  # noqa: E402


def test_bbox_iou():
    assert bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert bbox_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]) - 50 / 150) < 1e-9


def test_no_object_returns_none():
    res = pair_detections([Detection(0, 0.9, [0, 0, 10, 10])], 100, 100)
    assert res is None


def test_object_without_subject_picks_best_object():
    dets = [Detection(1, 0.4, [0, 0, 10, 10]), Detection(1, 0.8, [50, 50, 60, 60])]
    res = pair_detections(dets, 100, 100)
    best = res["pairs"][0]
    assert best["obj_box"] == [50, 50, 60, 60]
    assert best["has_subject"] is False and best["sub_box"] == [0, 0, 0, 0]


def test_interacting_object_beats_distant_higher_conf_object():
    person = Detection(0, 0.9, [40, 10, 70, 90])
    near_chair = Detection(1, 0.6, [45, 50, 75, 95])   # overlaps the person
    far_chair = Detection(1, 0.7, [850, 850, 990, 990])
    res = pair_detections([far_chair, person, near_chair], 1000, 1000)
    assert res["pairs"][0]["obj_box"] == near_chair.box
    assert res["pairs"][0]["has_subject"] is True
    assert len(res["pairs"]) == 2
    scores = [p["score"] for p in res["pairs"]]
    assert scores == sorted(scores, reverse=True)
    assert len(res["detections"]) == 3


def test_select_uses_threshold_when_object_is_confident():
    from utils.yolo_detector import select_pairs

    dets = [Detection(1, 0.9, [0, 0, 10, 10]), Detection(1, 0.05, [50, 50, 60, 60]),
            Detection(0, 0.8, [0, 0, 12, 12]), Detection(0, 0.03, [70, 70, 80, 80])]
    res = select_pairs(dets, 100, 100, conf_thres=0.25)
    assert res["fallback"] is False
    assert len(res["pairs"]) == 1                      # low-conf boxes ignored
    assert res["pairs"][0]["obj_box"] == [0, 0, 10, 10]


def test_select_falls_back_to_best_low_conf_object():
    from utils.yolo_detector import select_pairs

    dets = [Detection(1, 0.12, [0, 0, 10, 10]), Detection(1, 0.20, [40, 40, 60, 60]),
            Detection(0, 0.70, [35, 30, 65, 70])]
    res = select_pairs(dets, 100, 100, conf_thres=0.25)
    assert res["fallback"] is True
    assert len(res["pairs"]) == 1
    p = res["pairs"][0]
    assert p["obj_box"] == [40, 40, 60, 60] and p["has_subject"] is True
    assert p["sub_box"] == [35, 30, 65, 70]


def test_fallback_uses_best_low_conf_subject_when_none_confident():
    from utils.yolo_detector import select_pairs

    dets = [Detection(1, 0.15, [40, 40, 60, 60]), Detection(0, 0.10, [0, 0, 5, 5]),
            Detection(0, 0.18, [30, 30, 70, 70])]
    res = select_pairs(dets, 100, 100, conf_thres=0.25)
    assert res["fallback"] is True and res["pairs"][0]["sub_box"] == [30, 30, 70, 70]


def test_select_returns_none_without_any_object():
    from utils.yolo_detector import select_pairs

    assert select_pairs([Detection(0, 0.9, [0, 0, 5, 5])], 100, 100, conf_thres=0.25) is None


def test_yolo_choice_follows_iag_checkpoint():
    from utils.yolo_detector import yolo_choice_for_iag

    allv = ["Combined", "Seen", "Unseen"]
    assert yolo_choice_for_iag("ckpts/IAG_Unseen.pt", allv) == "Unseen"
    assert yolo_choice_for_iag(r"D:\x\ckpts\IAG_Seen.pt", allv) == "Seen"
    assert yolo_choice_for_iag("runs/my_model.pt", allv) == "Combined"
    assert yolo_choice_for_iag(None, allv) == "Combined"
    assert yolo_choice_for_iag("IAG_Unseen.pt", ["Combined", "Seen"]) == "Combined"
    assert yolo_choice_for_iag("IAG_Seen.pt", []) is None


def test_available_yolo_checkpoints(tmp_path):
    from utils.yolo_detector import available_yolo_checkpoints

    (tmp_path / "ckpts").mkdir()
    (tmp_path / "ckpts" / "yolo_piad_unseen.pt").write_bytes(b"x")
    assert list(available_yolo_checkpoints(tmp_path)) == ["Unseen"]
