import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_yolo_dataset import (  # noqa: E402
    labelme_to_yolo_lines,
    select_split_stems,
)


def _shape(label, pts, shape_type="rectangle"):
    return {"label": label, "points": pts, "shape_type": shape_type}


def test_basic_conversion_normalized():
    data = {"shapes": [_shape("subject", [[0, 0], [50, 100]]), _shape("object", [[100, 50], [50, 150]])]}
    lines, stats = labelme_to_yolo_lines(data, 200, 200)
    assert lines[0] == "0 0.125000 0.250000 0.250000 0.500000"
    # object points reversed -> min/max normalisation
    assert lines[1] == "1 0.375000 0.500000 0.250000 0.500000"
    assert stats == {"subject": 1, "object": 1, "skipped": 0}


def test_clamps_out_of_image_coordinates():
    data = {"shapes": [_shape("object", [[-10, -10], [250, 120]])]}
    lines, _ = labelme_to_yolo_lines(data, 200, 100)
    cls, xc, yc, bw, bh = lines[0].split()
    assert cls == "1"
    assert all(0.0 <= float(v) <= 1.0 for v in (xc, yc, bw, bh))
    assert float(bw) == pytest.approx(1.0) and float(bh) == pytest.approx(1.0)


def test_no_subject_does_not_emit_zero_box():
    data = {"shapes": [_shape("object", [[10, 10], [60, 60]])]}
    lines, stats = labelme_to_yolo_lines(data, 100, 100)
    assert len(lines) == 1 and lines[0].startswith("1 ")
    assert stats["subject"] == 0


def test_degenerate_and_unknown_and_nonrect_are_skipped():
    data = {"shapes": [
        _shape("object", [[10, 10], [11, 60]]),          # width < 2
        _shape("hand", [[10, 10], [60, 60]]),            # unknown label
        _shape("object", [[10, 10], [60, 60]], "polygon"),
        _shape(" Subject ", [[10, 10], [60, 60]]),       # whitespace/case tolerant
    ]}
    lines, stats = labelme_to_yolo_lines(data, 100, 100)
    assert len(lines) == 1 and lines[0].startswith("0 ")
    assert stats["skipped"] == 3


def test_combined_split_keeps_same_stem_from_both_settings():
    # Same stem in Seen and Unseen is (almost always) a DIFFERENT image in PIAD -> keep both.
    splits = {
        ("Seen", "Train"): ["a", "shared"],
        ("Unseen", "Train"): ["shared", "c"],
        ("Seen", "Test"): ["t1", "both"],
        ("Unseen", "Test"): ["both"],
    }
    train, val = select_split_stems("combined", lambda s, sp: splits[(s, sp)])
    assert train == [("Seen", "Train", "a"), ("Seen", "Train", "shared"),
                     ("Unseen", "Train", "shared"), ("Unseen", "Train", "c")]
    assert val == [("Seen", "Test", "t1"), ("Seen", "Test", "both"), ("Unseen", "Test", "both")]


def test_unseen_split_uses_only_unseen_lists():
    splits = {("Unseen", "Train"): ["x"], ("Unseen", "Test"): ["y"]}
    train, val = select_split_stems("unseen", lambda s, sp: splits[(s, sp)])
    assert (train, val) == ([("Unseen", "Train", "x")], [("Unseen", "Test", "y")])


def test_dest_name_prefixes_setting_only_for_combined():
    from scripts.prepare_yolo_dataset import dest_stem

    assert dest_stem("seen", "Seen", "Img_Train_Bag_1") == "Img_Train_Bag_1"
    assert dest_stem("combined", "Unseen", "Img_Train_Bag_1") == "Unseen_Img_Train_Bag_1"
