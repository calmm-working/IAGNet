"""HTTP client for offloading Image-to-3D generation to a remote Kaggle GPU backend."""

from __future__ import annotations

import base64
import io
import json
import time
from typing import Any
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image


def normalize_base_url(url: str) -> str:
    """Validate and normalize a base URL (strips whitespace and trailing slashes)."""
    cleaned = str(url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"URL không hợp lệ: {url!r} (cần dạng https://xxxx.trycloudflare.com)")
    return cleaned


def _headers(api_key: str = "") -> dict[str, str]:
    headers = {
        "ngrok-skip-browser-warning": "true",
        "Bypass-Tunnel-Reminder": "true",
    }
    key = str(api_key or "").strip()
    if key:
        headers["X-API-Key"] = key
    return headers


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _b64_to_pil(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str.encode("ascii"))
    with Image.open(io.BytesIO(raw)) as im:
        return im.copy()


def _extract_error_detail(resp: requests.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return (resp.text or f"HTTP {resp.status_code}")[:300]


def check_remote_backend(base_url: str, api_key: str = "", timeout: float = 15.0) -> dict[str, Any]:
    """Verify connectivity to the remote Kaggle GPU backend via ``GET /health``."""
    url = normalize_base_url(base_url)
    try:
        resp = requests.get(f"{url}/health", headers=_headers(api_key), timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"Không kết nối được tới Kaggle backend ({url}): {exc}") from exc

    if resp.status_code >= 400:
        detail = _extract_error_detail(resp)
        raise RuntimeError(f"Kaggle backend báo lỗi HTTP {resp.status_code}: {detail}")

    try:
        return dict(resp.json())
    except ValueError as exc:
        raise RuntimeError(f"Phản hồi /health không phải JSON hợp lệ: {exc}") from exc


def remote_image_to_point_cloud(
    base_url: str,
    img: Image.Image,
    obj_box: list[int],
    backend_name: str = "TripoSR",
    seed: int = 0,
    remove_human: bool = False,
    inpaint_occlusion: bool = False,
    inpaint_method: str = "telea",
    inpaint_radius: int = 5,
    api_key: str = "",
    timeout: float = 240.0,
    poll_interval: float = 1.0,
) -> dict[str, Any]:
    """Send image + object box to the Kaggle GPU backend and decode the 3D point cloud response."""
    url = normalize_base_url(base_url)
    png_bytes = _pil_to_png_bytes(img)
    form_data = {
        "obj_box": json.dumps([int(v) for v in obj_box]),
        "backend": str(backend_name),
        "seed": str(int(seed)),
        "remove_human": "true" if remove_human else "false",
        "inpaint_occlusion": "true" if inpaint_occlusion else "false",
        "inpaint_method": str(inpaint_method),
        "inpaint_radius": str(int(inpaint_radius)),
    }
    req_headers = _headers(api_key)
    deadline = time.monotonic() + max(0.1, float(timeout))

    try:
        resp = requests.post(
            f"{url}/jobs",
            files={"image": ("input.png", png_bytes, "image/png")},
            data=form_data,
            headers=req_headers,
            timeout=min(30.0, timeout),
        )
        if resp.status_code in (404, 405):
            resp = requests.post(
                f"{url}/image-to-3d",
                files={"image": ("input.png", png_bytes, "image/png")},
                data=form_data,
                headers=req_headers,
                timeout=timeout,
            )
    except requests.RequestException as exc:
        raise RuntimeError(f"Lỗi mạng khi gọi Kaggle backend ({url}): {exc}") from exc

    if resp.status_code >= 400:
        detail = _extract_error_detail(resp)
        raise RuntimeError(f"Kaggle backend lỗi HTTP {resp.status_code}: {detail}")

    data = resp.json()
    if "job_id" in data and "coords" not in data:
        job_id = str(data["job_id"])
        while time.monotonic() < deadline:
            try:
                poll_resp = requests.get(
                    f"{url}/jobs/{job_id}",
                    headers=req_headers,
                    timeout=min(15.0, timeout),
                )
            except requests.RequestException as exc:
                raise RuntimeError(f"Lỗi mạng khi kiểm tra tiến độ Kaggle backend ({url}): {exc}") from exc

            if poll_resp.status_code >= 400:
                detail = _extract_error_detail(poll_resp)
                raise RuntimeError(f"Kaggle backend lỗi HTTP {poll_resp.status_code}: {detail}")

            st = poll_resp.json()
            status = st.get("status")
            if status == "done":
                payload = st["result"]
                break
            if status == "error":
                raise RuntimeError(f"Kaggle backend lỗi: {st.get('detail', 'unknown error')}")
            time.sleep(poll_interval)
        else:
            raise RuntimeError(f"Kaggle backend hết thời gian chờ ({timeout:.0f}s)")
    else:
        payload = data
    coords = np.asarray(payload["coords"], dtype=np.float32).reshape(-1, 3)
    raw_yup_src = payload.get("raw_yup")
    raw_yup = (
        np.asarray(raw_yup_src, dtype=np.float32).reshape(-1, 3)
        if raw_yup_src is not None
        else coords.copy()
    )
    preview = _b64_to_pil(payload["preview_b64"]).convert("RGB")

    raw_inp = payload.get("inpaint_info") or {}
    if raw_inp:
        prev_no = (
            _b64_to_pil(raw_inp["preview_without_inpaint_b64"]).convert("RGB")
            if raw_inp.get("preview_without_inpaint_b64")
            else None
        )
        inp_mask = (
            _b64_to_pil(raw_inp["inpaint_mask_b64"]).convert("L")
            if raw_inp.get("inpaint_mask_b64")
            else None
        )
        inpaint_info: dict[str, Any] = {
            "preview_without_inpaint": prev_no,
            "inpaint_mask": inp_mask,
            "inpainted_pixels": int(raw_inp.get("inpainted_pixels", 0)),
            "occluded_ratio_fg": float(raw_inp.get("occluded_ratio_fg", 0.0)),
            "inpaint_method": str(raw_inp.get("inpaint_method", inpaint_method)),
        }
    else:
        inpaint_info = {}

    return {
        "coords": coords,
        "raw_yup": raw_yup,
        "raw_full": raw_yup,
        "preview": preview,
        "inpaint_info": inpaint_info,
        "device": f"kaggle:{payload.get('device', 'cuda')}",
        "backend": str(payload.get("backend", backend_name)),
        "elapsed_s": float(payload.get("elapsed_s", 0.0)),
    }
