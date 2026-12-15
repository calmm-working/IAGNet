"""Unit & notebook validation tests for the Kaggle remote Image-to-3D backend."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.remote_3d_client import (  # noqa: E402
    check_remote_backend,
    normalize_base_url,
    remote_image_to_point_cloud,
)


def _pil_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_normalize_base_url():
    assert normalize_base_url("  https://demo.trycloudflare.com/// ") == "https://demo.trycloudflare.com"
    assert normalize_base_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    for bad in ("", "   ", "ftp://example.com", "demo.trycloudflare.com"):
        with pytest.raises(ValueError, match="URL"):
            normalize_base_url(bad)


def test_check_remote_backend_success_and_errors():
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {
        "status": "ok",
        "device": "cuda",
        "gpu_name": "Tesla T4",
        "backends": ["TripoSR", "Point-E"],
    }
    with patch("utils.remote_3d_client.requests.get", return_value=ok_resp) as mock_get:
        out = check_remote_backend("https://x.trycloudflare.com/", api_key="secret-key")
    assert out["gpu_name"] == "Tesla T4"
    mock_get.assert_called_once_with(
        "https://x.trycloudflare.com/health",
        headers={
            "ngrok-skip-browser-warning": "true",
            "Bypass-Tunnel-Reminder": "true",
            "X-API-Key": "secret-key",
        },
        timeout=15.0,
    )

    err_resp = MagicMock(status_code=401, text="Unauthorized")
    err_resp.json.return_value = {"detail": "Invalid X-API-Key"}
    with patch("utils.remote_3d_client.requests.get", return_value=err_resp):
        with pytest.raises(RuntimeError, match="Invalid X-API-Key"):
            check_remote_backend("https://x.trycloudflare.com")

    with patch(
        "utils.remote_3d_client.requests.get",
        side_effect=requests.ConnectionError("refused"),
    ):
        with pytest.raises(RuntimeError, match="Không kết nối được"):
            check_remote_backend("https://x.trycloudflare.com")


def test_remote_image_to_point_cloud_decodes_payload_and_inpaint_info():
    coords = np.random.default_rng(0).uniform(-0.5, 0.5, size=(2048, 3)).astype(np.float32)
    raw_yup = np.random.default_rng(1).uniform(-0.8, 0.8, size=(3000, 3)).astype(np.float32)
    preview_img = Image.new("RGB", (64, 64), (128, 128, 128))
    prev_no_inp = Image.new("RGB", (64, 64), (255, 255, 255))
    inp_mask = Image.new("L", (40, 40), 255)

    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {
        "coords": coords.tolist(),
        "raw_yup": raw_yup.tolist(),
        "preview_b64": _pil_b64(preview_img),
        "inpaint_info": {
            "preview_without_inpaint_b64": _pil_b64(prev_no_inp),
            "inpaint_mask_b64": _pil_b64(inp_mask),
            "inpainted_pixels": 312,
            "occluded_ratio_fg": 0.18,
            "inpaint_method": "ns",
        },
        "backend": "TripoSR",
        "device": "cuda",
        "elapsed_s": 3.45,
    }

    src_img = Image.new("RGB", (100, 80), (10, 20, 30))
    with patch("utils.remote_3d_client.requests.post", return_value=ok_resp) as mock_post:
        res = remote_image_to_point_cloud(
            "https://x.trycloudflare.com/",
            src_img,
            [10, 20, 90, 70],
            backend_name="TripoSR",
            seed=7,
            remove_human=True,
            inpaint_occlusion=True,
            inpaint_method="ns",
            api_key="tok",
        )

    assert mock_post.call_count == 1
    _, kwargs = mock_post.call_args
    assert kwargs["headers"] == {
        "ngrok-skip-browser-warning": "true",
        "Bypass-Tunnel-Reminder": "true",
        "X-API-Key": "tok",
    }
    assert kwargs["data"]["obj_box"] == "[10, 20, 90, 70]"
    assert kwargs["data"]["backend"] == "TripoSR"
    assert kwargs["data"]["inpaint_occlusion"] == "true"
    assert kwargs["data"]["inpaint_method"] == "ns"

    assert res["coords"].shape == (2048, 3) and res["coords"].dtype == np.float32
    assert res["raw_yup"].shape == (3000, 3) and res["raw_yup"].dtype == np.float32
    assert res["preview"].size == (64, 64) and res["preview"].mode == "RGB"
    assert res["device"] == "kaggle:cuda"
    assert res["elapsed_s"] == pytest.approx(3.45)
    assert res["inpaint_info"]["inpainted_pixels"] == 312
    assert res["inpaint_info"]["inpaint_method"] == "ns"
    assert res["inpaint_info"]["preview_without_inpaint"].size == (64, 64)
    assert res["inpaint_info"]["inpaint_mask"].mode == "L"


def test_remote_image_to_point_cloud_async_job_polling():
    coords = np.random.default_rng(2).uniform(-0.5, 0.5, size=(2048, 3)).astype(np.float32)
    preview_img = Image.new("RGB", (64, 64), (255, 255, 255))
    done_result = {
        "coords": coords.tolist(),
        "raw_yup": coords.tolist(),
        "preview_b64": _pil_b64(preview_img),
        "inpaint_info": {},
        "backend": "Point-E",
        "device": "cuda",
        "elapsed_s": 12.34,
    }
    src_img = Image.new("RGB", (100, 80), (10, 20, 30))

    post_job = MagicMock(status_code=200)
    post_job.json.return_value = {"job_id": "job123", "status": "running"}

    poll_running = MagicMock(status_code=200)
    poll_running.json.return_value = {"job_id": "job123", "status": "running", "elapsed_s": 2.0}

    poll_done = MagicMock(status_code=200)
    poll_done.json.return_value = {"job_id": "job123", "status": "done", "elapsed_s": 12.34, "result": done_result}

    with (
        patch("utils.remote_3d_client.requests.post", return_value=post_job) as mock_post,
        patch("utils.remote_3d_client.requests.get", side_effect=[poll_running, poll_done]) as mock_get,
    ):
        res = remote_image_to_point_cloud(
            "https://x.serveousercontent.com/",
            src_img,
            [5, 10, 95, 75],
            backend_name="Point-E",
            poll_interval=0.0,
        )

    assert mock_post.call_count == 1
    assert mock_post.call_args.args[0] == "https://x.serveousercontent.com/jobs"
    assert mock_get.call_count == 2
    assert mock_get.call_args_list[0].args[0] == "https://x.serveousercontent.com/jobs/job123"
    assert res["backend"] == "Point-E"
    assert res["coords"].shape == (2048, 3)
    assert res["elapsed_s"] == pytest.approx(12.34)

    not_found = MagicMock(status_code=404, text="Not Found")
    fallback_ok = MagicMock(status_code=200)
    fallback_ok.json.return_value = done_result

    with patch("utils.remote_3d_client.requests.post", side_effect=[not_found, fallback_ok]) as mock_fb_post:
        res_fb = remote_image_to_point_cloud(
            "https://x.serveousercontent.com",
            src_img,
            [5, 10, 95, 75],
            backend_name="Point-E",
            poll_interval=0.0,
        )

    assert mock_fb_post.call_count == 2
    assert mock_fb_post.call_args_list[0].args[0] == "https://x.serveousercontent.com/jobs"
    assert mock_fb_post.call_args_list[1].args[0] == "https://x.serveousercontent.com/image-to-3d"
    assert res_fb["coords"].shape == (2048, 3)


def test_kaggle_notebook_valid_json_and_python_syntax():
    nb_path = ROOT / "notebooks" / "kaggle_image_to_3d_backend.ipynb"
    assert nb_path.is_file(), f"Missing {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] >= 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5

    for idx, cell in enumerate(code_cells):
        src_lines = [
            ln for ln in "".join(cell.get("source", [])).splitlines()
            if not ln.lstrip().startswith(("!", "%"))
        ]
        compile("\n".join(src_lines), f"{nb_path.name}:cell_{idx}", "exec")
