import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_yolo_iag_pipeline import (  # noqa: E402
    aggregate_detection,
    delta_metrics,
    image_meta,
    mean_metrics,
    match_by_stem,
    stem_key,
)


def test_stem_key_lowercases_and_strips_ext():
    assert stem_key("Data/Seen/Img/Test/Chair/sit/Img_Test_Chair_sit_1.jpg") == "img_test_chair_sit_1"
    assert stem_key("Data/Seen/Bounding_Box/Test/Chair/Img_Test_Chair_sit_1.json") == "img_test_chair_sit_1"


def test_match_by_stem_pairs_regardless_of_order_and_case():
    imgs = ["a/Img_Test_Bag_lift_1.jpg", "a/Img_Test_Bag_lift_2.jpg"]
    boxes = ["b/IMG_TEST_BAG_LIFT_2.json", "b/img_test_bag_lift_1.json"]
    assert match_by_stem(imgs, boxes) == [boxes[1], boxes[0]]


def test_match_by_stem_missing_raises():
    with pytest.raises(KeyError):
        match_by_stem(["a/x_1.jpg"], ["b/y_1.json"])


def test_image_meta():
    assert image_meta("Data/Seen/Img/Test/Chair/sit/Img_Test_Chair_sit_1.jpg") == ("Chair", "sit")


def _rec(gt_obj, gt_sub, gt_has, pred=None):
    """pred = (obj_box, sub_box, has_subject) or None for 'no object found'."""
    return {"gt_obj": gt_obj, "gt_sub": gt_sub, "gt_has_subject": gt_has, "pred": pred}


def test_aggregate_detection_basic():
    box = [0, 0, 10, 10]
    recs = [
        # perfect object + subject
        _rec(box, box, True, (box, box, True)),
        # object IoU 1/3 (<0.5): miss; subject missed (pred has_subject False)
        _rec(box, box, True, ([5, 0, 15, 10], [0, 0, 0, 0], False)),
        # no object found at all
        _rec(box, box, True, None),
        # GT has no subject, YOLO agrees
        _rec(box, [0, 0, 0, 0], False, (box, [0, 0, 0, 0], False)),
    ]
    out = aggregate_detection(recs)
    assert out["n_images"] == 4
    assert out["no_object_found"] == 1
    # object: hits=2 (img 1 & 4) of 4 images
    assert out["object"]["recall@0.5"] == pytest.approx(2 / 4)
    assert out["object"]["mean_iou"] == pytest.approx((1 + 1 / 3 + 0 + 1) / 4)
    # subject: only images with GT subject (3); hit only on img 1
    assert out["subject"]["n_gt"] == 3
    assert out["subject"]["recall@0.5"] == pytest.approx(1 / 3)
    assert out["subject"]["mean_iou"] == pytest.approx(1 / 3)
    # has_subject agreement over images with a detection (3): img1 yes, img2 no, img4 yes
    assert out["has_subject_agreement"] == pytest.approx(2 / 3)


def test_aggregate_detection_empty():
    out = aggregate_detection([])
    assert out["n_images"] == 0
    assert out["object"]["recall@0.5"] is None


def test_mean_metrics_skips_none():
    rows = [
        {"AUC": 0.8, "aIOU": 0.4, "SIM": 0.5, "MAE": 0.1},
        {"AUC": None, "aIOU": None, "SIM": 0.7, "MAE": 0.3},
    ]
    m = mean_metrics(rows)
    assert m["AUC"] == pytest.approx(0.8)
    assert m["aIOU"] == pytest.approx(0.4)
    assert m["SIM"] == pytest.approx(0.6)
    assert m["MAE"] == pytest.approx(0.2)


def test_mean_metrics_all_none_is_none():
    assert mean_metrics([{"AUC": None, "SIM": 1.0}])["AUC"] is None
    assert mean_metrics([])["AUC"] is None


def test_delta_metrics():
    d = delta_metrics({"AUC": 0.8, "SIM": 0.5, "MAE": None}, {"AUC": 0.7, "SIM": 0.6, "MAE": 0.1})
    assert d["AUC"] == pytest.approx(-0.1)
    assert d["SIM"] == pytest.approx(0.1)
    assert d["MAE"] is None
