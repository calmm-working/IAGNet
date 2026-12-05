"""End-to-end Streamlit AppTest for demo_ui.py (needs Data/, Demo/ and ckpts/IAG_Seen.pt)."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / "ckpts" / "IAG_Seen.pt").is_file(), reason="needs IAG checkpoint")

APP = str(ROOT / "demo_ui.py")


def _app():
    os.chdir(ROOT)
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    return at


def _mode_radio(at):
    return next(r for r in at.radio if "Nguồn dữ liệu" in r.label)


def _assert_inference_ran(at):
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any(m.label == "Affordance dự đoán" for m in at.metric)


@pytest.mark.parametrize("mode_prefix", ["Duyệt Dataset", "Mẫu Demo nhanh"])
def test_existing_modes_run_inference(mode_prefix):
    at = _app()
    radio = _mode_radio(at)
    if not any(o.startswith(mode_prefix) for o in radio.options):
        pytest.skip(f"'{mode_prefix}' mode hidden (PIAD Data/ not present)")
    radio.set_value(next(o for o in radio.options if o.startswith(mode_prefix))).run()
    _assert_inference_ran(at)


def test_auto_mode_generate_pending_then_data_source():
    at = _app()
    radio = _mode_radio(at)
    radio.set_value(next(o for o in radio.options if o.startswith("Ảnh bất kỳ"))).run()
    assert not at.exception, at.exception
    # Point-E is the default source; nothing is generated until the button is pressed.
    assert any(b.label.startswith("✨ Sinh 3D") for b in at.button)
    assert any("Sinh 3D từ ảnh" in i.value for i in at.info)
    if (ROOT / "ckpts" / "yolo_piad_seen.pt").is_file():
        assert any(s.value.startswith("YOLO") for s in at.success), [w.value for w in at.warning]

    src = next(r for r in at.radio if r.label == "Nguồn Point Cloud 3D")
    src.set_value(next(o for o in src.options if o.startswith("Tự lấy mẫu"))).run()
    _assert_inference_ran(at)


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="slow (GPU Image-to-3D); set RUN_SLOW=1")
@pytest.mark.parametrize("backend", ["Point-E", "TripoSR"])
def test_auto_mode_image_to_3d_generation_then_inference(backend):
    at = _app()
    radio = _mode_radio(at)
    radio.set_value(next(o for o in radio.options if o.startswith("Ảnh bất kỳ"))).run()
    demo = next(s for s in at.selectbox if "Demo/" in s.label)
    demo.set_value(next(o for o in demo.options if "Bag" in o)).run()
    be = next(r for r in at.radio if r.label == "Backend")
    if backend not in be.options:
        pytest.skip(f"{backend} not installed")
    be.set_value(backend).run()
    next(b for b in at.button if b.label.startswith("✨ Sinh 3D")).click().run(timeout=600)
    _assert_inference_ran(at)
    assert any(d.label.startswith("Tải point cloud (.txt)") for d in at.get("download_button"))


def test_auto_mode_defaults_to_triposr_when_installed():
    from utils.image_to_3d import triposr_available

    at = _app()
    radio = _mode_radio(at)
    radio.set_value(next(o for o in radio.options if o.startswith("Ảnh bất kỳ"))).run()
    be = next(r for r in at.radio if r.label == "Backend")
    assert be.value == ("TripoSR" if triposr_available() else "Point-E")


@pytest.mark.skipif(not (ROOT / "ckpts" / "IAG_Unseen.pt").is_file()
                    or not (ROOT / "ckpts" / "yolo_piad_unseen.pt").is_file(), reason="needs Unseen ckpts")
def test_auto_mode_yolo_follows_iag_checkpoint():
    at = _app()
    radio = _mode_radio(at)
    radio.set_value(next(o for o in radio.options if o.startswith("Ảnh bất kỳ"))).run()
    ckpt = next(s for s in at.selectbox if s.label == "Chọn checkpoint tìm thấy")
    yolo = lambda: next(s for s in at.selectbox if s.label == "YOLO model")  # noqa: E731

    ckpt.set_value(next(o for o in ckpt.options if "IAG_Seen" in o)).run()
    assert yolo().value == "Seen"
    yolo().set_value("Combined").run()  # manual pick sticks while the IAG ckpt is unchanged
    assert not at.exception, at.exception
    assert yolo().value == "Combined"

    ckpt = next(s for s in at.selectbox if s.label == "Chọn checkpoint tìm thấy")
    ckpt.set_value(next(o for o in ckpt.options if "IAG_Unseen" in o)).run()
    assert not at.exception, at.exception
    assert yolo().value == "Unseen"
    assert any(s.value.startswith("YOLO") for s in at.success), [w.value for w in at.warning]
