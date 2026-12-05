"""Interactive Streamlit + Plotly 3D Demo for IAG-Net."""

from __future__ import annotations

from pathlib import Path
import io
import random

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from utils.demo_backend import (
    AFFORDANCE_LABELS,
    COLORSCALES,
    OBJECT_CLASSES,
    auto_resolve_from_image,
    build_3d_point_figure,
    build_affordance_bar_figure,
    build_dataset_index,
    build_labelme_json,
    build_ply_bytes,
    check_torch_environment,
    compute_grounding_metrics,
    default_boxes,
    discover_checkpoints,
    discover_demo_assets,
    draw_boxes_on_image,
    infer_affordance_from_name,
    load_iag_model,
    parse_labelme_json,
    parse_point_cloud,
    run_iag_inference,
)
from utils.gpu_memory import gpu_exclusive
from utils.image_to_3d import (
    BACKENDS,
    finalize_points,
    image_to_point_cloud,
    occlusion_ratio,
    triposr_available,
)
from utils.yolo_detector import available_yolo_checkpoints, detect, load_yolo, yolo_choice_for_iag

ROOT_DIR = Path(__file__).resolve().parent
DEMO_DIR = ROOT_DIR / "Demo"
CKPTS_DIR = ROOT_DIR / "ckpts"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
POINT_EXTS = {".txt", ".xyz", ".pts", ".csv", ".ply", ".npy"}

AUTO_MODE = "Ảnh bất kỳ (Auto YOLO + Auto 3D)"
GEN_PC_NAME = "__generate__"
PC_SRC_GEN = "Tự sinh 3D từ ảnh (Image-to-3D: TripoSR / Point-E)"
PC_SRC_DATA = "Tự lấy mẫu 3D cùng loại từ Data/"
ROT_STEPS = [0, 90, 180, 270]


@st.cache_resource(show_spinner="Đang tải model IAG-Net vào bộ nhớ...")
def get_cached_model(ckpt_path: str, device_str: str):
    """Cache loaded ``IAG`` model per checkpoint path and target device."""
    return load_iag_model(ckpt_path, device_str)


@st.cache_resource(show_spinner="Đang tải YOLO (subject/object)...")
def get_cached_yolo(weights: str, mtime: float):
    """Cache the fine-tuned 2-class YOLO detector (``mtime`` reloads it after retraining)."""
    return load_yolo(weights)


@st.cache_data(show_spinner="Đang lập chỉ mục Data/...")
def get_dataset_index() -> dict:
    """Cache indexed dataset splits and stem lookup maps."""
    return build_dataset_index(ROOT_DIR)


def _sync_box_state(
    sig: tuple,
    obj_box: list[int],
    sub_box: list[int],
    has_subject: bool,
    force: bool = False,
) -> None:
    """Reset interactive box slider values when switching images or pressing reset."""
    if force or st.session_state.get("_box_sig") != sig:
        st.session_state["_box_sig"] = sig
        st.session_state["obj_x"] = (int(obj_box[0]), int(obj_box[2]))
        st.session_state["obj_y"] = (int(obj_box[1]), int(obj_box[3]))
        st.session_state["sub_x"] = (int(sub_box[0]), int(sub_box[2]))
        st.session_state["sub_y"] = (int(sub_box[1]), int(sub_box[3]))
        st.session_state["has_subject"] = bool(has_subject)


def _render_sidebar(torch_info: dict) -> tuple[str | None, str, float, float, str, bool]:
    """Render environment, checkpoint, and 3D display settings in the sidebar."""
    st.sidebar.header("Cấu hình & Model")

    if torch_info["torch_available"]:
        if torch_info["cuda_available"]:
            st.sidebar.success(
                f"PyTorch {torch_info['torch_version']} | GPU: {torch_info['device_name']}"
            )
            device_choice = st.sidebar.radio("Thiết bị suy luận", ["cuda:0", "cpu"], index=0, horizontal=True)
        else:
            st.sidebar.warning(f"PyTorch {torch_info['torch_version']} (chỉ có CPU)")
            device_choice = "cpu"
    else:
        st.sidebar.error("Chưa phát hiện PyTorch trong môi trường hiện tại.")
        device_choice = "cpu"

    st.sidebar.subheader("Checkpoint (.pt)")
    discovered = discover_checkpoints(ROOT_DIR)
    ckpt_options = [str(p.relative_to(ROOT_DIR)) for p in discovered]

    selected_ckpt: str | None = None
    if ckpt_options:
        chosen_rel = st.sidebar.selectbox("Chọn checkpoint tìm thấy", ckpt_options)
        selected_ckpt = str(ROOT_DIR / chosen_rel)
    else:
        st.sidebar.info(
            "Chưa có file `.pt` trong `ckpts/` hoặc `runs/`.\n\n"
            "Tải `IAG_Seen.pt` / `IAG_Unseen.pt` từ Google Drive (trong `README.md`) "
            f"rồi đặt vào `{CKPTS_DIR}`."
        )

    custom_ckpt = st.sidebar.text_input(
        "Hoặc nhập đường dẫn checkpoint tùy chọn",
        value="",
        placeholder=r"ckpts\IAG_Seen.pt",
    ).strip()
    if custom_ckpt:
        candidate = Path(custom_ckpt)
        if not candidate.is_absolute():
            candidate = ROOT_DIR / candidate
        if candidate.is_file():
            selected_ckpt = str(candidate)
        else:
            st.sidebar.error(f"Không tìm thấy file: {candidate}")
            selected_ckpt = None

    st.sidebar.divider()
    st.sidebar.subheader("Hiển thị Point Cloud 3D")
    threshold = st.sidebar.slider(
        "Ngưỡng lọc Affordance (Threshold)",
        min_value=0.0,
        max_value=0.95,
        value=0.0,
        step=0.05,
        help="Điểm có xác suất nhỏ hơn ngưỡng sẽ được làm mờ để nổi bật vùng tương tác.",
    )
    point_size = st.sidebar.slider("Kích thước điểm", min_value=1.5, max_value=8.0, value=3.5, step=0.5)
    colorscale_name = st.sidebar.selectbox("Bảng màu Heatmap", list(COLORSCALES.keys()), index=0)
    auto_run = st.sidebar.checkbox("Tự động chạy inference khi chỉnh box/input", value=True)

    return selected_ckpt, device_choice, threshold, point_size, colorscale_name, auto_run


def _load_sample_from_dataset(dataset_index: dict) -> tuple | None:
    """One-click dataset browser: pick 1 image and auto-load its Box JSON + 3D Point Cloud."""
    splits = dataset_index.get("splits", {})
    split_names = list(splits.keys())
    split_choice = st.selectbox("Bộ dữ liệu", split_names, index=0)
    entries = splits[split_choice]

    objs = ["Tất cả"] + sorted({e["object_cls"] for e in entries})
    affs = ["Tất cả"] + sorted({e["affordance"] for e in entries})
    f1, f2, f3 = st.columns([1.2, 1.2, 0.9])
    with f1:
        sel_obj = st.selectbox("Lọc Object", objs, key="ds_obj_filter")
    with f2:
        sel_aff = st.selectbox("Lọc Affordance", affs, key="ds_aff_filter")

    filtered = [
        e for e in entries
        if (sel_obj == "Tất cả" or e["object_cls"] == sel_obj)
        and (sel_aff == "Tất cả" or e["affordance"] == sel_aff)
    ]
    if not filtered:
        st.warning("Không có ảnh nào khớp bộ lọc hiện tại.")
        return None

    labels = [f"{e['object_cls']} | {e['affordance']} | {e['filename']}" for e in filtered]
    if st.session_state.pop("_ds_pick_random", False):
        st.session_state["ds_selected_label"] = random.choice(labels)
    elif st.session_state.get("ds_selected_label") not in labels:
        st.session_state["ds_selected_label"] = labels[0]

    with f3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if st.button("🎲 Ngẫu nhiên", width="stretch"):
            st.session_state["_ds_pick_random"] = True
            st.rerun()

    sel_label = st.selectbox(
        f"Chọn 1 ảnh ({len(filtered)} ảnh — tự lôi Box & 3D)",
        labels,
        key="ds_selected_label",
    )
    entry = filtered[labels.index(sel_label)]

    img_path = ROOT_DIR / entry["img_rel"]
    pil_img = Image.open(img_path).convert("RGB")
    img_w, img_h = pil_img.size

    box_path = ROOT_DIR / entry["box_rel"] if entry["box_rel"] else None
    if box_path and box_path.is_file():
        init_obj, init_sub, init_has_sub = parse_labelme_json(box_path.read_bytes(), img_w, img_h)
    else:
        init_obj, init_sub, init_has_sub = default_boxes(img_w, img_h)

    pt_rel = entry["point_rel"]
    cls_pts = dataset_index.get("points_by_cls", {}).get(entry["object_cls"].lower(), [])
    if cls_pts:
        with st.expander("Đổi sang Point Cloud 3D khác (tùy chọn)", expanded=False):
            pt_options = cls_pts[:300]
            if pt_rel and pt_rel not in pt_options:
                pt_options = [pt_rel] + pt_options[:299]
            default_pt_idx = pt_options.index(pt_rel) if pt_rel in pt_options else 0
            pt_rel = st.selectbox(
                f"Point Cloud của `{entry['object_cls']}` ({len(cls_pts)} mẫu)",
                pt_options,
                index=default_pt_idx,
                key=f"ds_pt_{split_choice}_{entry['filename']}",
            )

    pt_path = ROOT_DIR / pt_rel
    pc_data = parse_point_cloud(pt_path.read_bytes(), pt_path.name)
    st.caption(
        f"Đã tự nạp: Box `{box_path.name if box_path else 'mặc định'}` | 3D `{pt_path.name}`"
    )
    img_sig = ("dataset", entry["img_rel"])
    return pil_img, entry["filename"], init_obj, init_sub, init_has_sub, img_sig, pc_data, pt_path.name


def _load_sample_from_demo(dataset_index: dict) -> tuple | None:
    """One-click Demo/ selector: pick 1 image and auto-load its Box JSON + 3D Point Cloud."""
    demo_imgs, demo_points = discover_demo_assets(DEMO_DIR)
    if not demo_imgs or not demo_points:
        st.error(f"Không tìm thấy dữ liệu mẫu trong {DEMO_DIR}.")
        return None

    img_labels = [p.name for p in demo_imgs]
    sel_img_name = st.selectbox(
        "Chọn 1 ảnh trong `Demo/` (tự lôi Box & 3D tương ứng)",
        img_labels,
        index=0,
    )
    img_path = DEMO_DIR / sel_img_name
    pil_img = Image.open(img_path).convert("RGB")
    img_w, img_h = pil_img.size

    resolved = auto_resolve_from_image(sel_img_name, ROOT_DIR, dataset_index)
    box_path = resolved["box_path"] or (img_path.with_suffix(".json") if img_path.with_suffix(".json").is_file() else None)
    if box_path and box_path.is_file():
        init_obj, init_sub, init_has_sub = parse_labelme_json(box_path.read_bytes(), img_w, img_h)
    else:
        init_obj, init_sub, init_has_sub = default_boxes(img_w, img_h)

    pt_labels = [p.name for p in demo_points]
    default_pt = resolved["point_path"].name if resolved["point_path"] else pt_labels[0]
    default_pt_idx = pt_labels.index(default_pt) if default_pt in pt_labels else 0

    with st.expander("Ghép chéo Point Cloud 3D khác trong `Demo/` (tùy chọn)", expanded=False):
        sel_pt_name = st.selectbox("Point Cloud 3D", pt_labels, index=default_pt_idx)

    pt_path = DEMO_DIR / sel_pt_name
    pc_data = parse_point_cloud(pt_path.read_bytes(), pt_path.name)
    st.caption(
        f"Đã tự nạp: Box `{box_path.name if box_path else 'mặc định'}` | 3D `{pt_path.name}`"
    )
    img_sig = ("demo", sel_img_name, box_path.stat().st_mtime if box_path else None)
    return pil_img, sel_img_name, init_obj, init_sub, init_has_sub, img_sig, pc_data, pt_path.name


def _load_sample_from_upload(dataset_index: dict) -> tuple | None:
    """Single-dropzone uploader: drop 1 image and auto-resolve Box JSON + 3D Point Cloud."""
    uploaded_files = st.file_uploader(
        "Chọn hoặc kéo-thả 1 ảnh (hệ thống tự tìm Box & Point Cloud 3D đi kèm)",
        type=["jpg", "jpeg", "png", "webp", "json", "txt", "xyz", "pts", "csv", "ply", "npy"],
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.info(
            "Chỉ cần bấm **Browse files** và chọn **đúng 1 ảnh** (từ `Data/`, `Demo/`, hoặc ảnh ngoài máy) — "
            "hệ thống sẽ tự kéo file Box `.json` và Point Cloud `.txt` tương ứng ra cho bạn."
        )
        return None

    up_imgs = [f for f in uploaded_files if Path(f.name).suffix.lower() in IMAGE_EXTS]
    up_jsons = [f for f in uploaded_files if Path(f.name).suffix.lower() == ".json"]
    up_pcs = [f for f in uploaded_files if Path(f.name).suffix.lower() in POINT_EXTS]

    if not up_imgs:
        st.warning("Hãy chọn ít nhất 1 file ảnh (`.jpg`, `.png`, `.webp`).")
        return None

    up_img = up_imgs[-1]
    pil_img = Image.open(up_img).convert("RGB")
    img_w, img_h = pil_img.size

    auto_info = auto_resolve_from_image(up_img.name, ROOT_DIR, dataset_index)
    up_sig = (up_img.name, up_img.size)
    if st.session_state.get("_up_cls_sig") != up_sig:
        st.session_state["_up_cls_sig"] = up_sig
        st.session_state["up_obj_cls"] = auto_info["object_cls"] or "Chair"

    # Decide bounding boxes (explicit JSON > auto-matched JSON > default box)
    up_json = up_jsons[-1] if up_jsons else None
    box_source_label = "Box mặc định (kéo slider để chỉnh)"
    if up_json is not None:
        try:
            init_obj, init_sub, init_has_sub = parse_labelme_json(up_json.getvalue(), img_w, img_h)
            box_source_label = f"Upload `{up_json.name}`"
        except Exception as exc:
            st.warning(f"Không đọc được `{up_json.name}` ({exc}); dùng box mặc định.")
            init_obj, init_sub, init_has_sub = default_boxes(img_w, img_h)
    elif auto_info["box_path"] is not None:
        init_obj, init_sub, init_has_sub = parse_labelme_json(auto_info["box_path"].read_bytes(), img_w, img_h)
        box_source_label = f"Tự tìm `{auto_info['box_path'].name}`"
    else:
        init_obj, init_sub, init_has_sub = default_boxes(img_w, img_h)

    # Decide 3D point cloud (explicit upload > auto-matched pair > class representative)
    pc_data = None
    pc_name = ""
    pc_source_label = ""
    if up_pcs:
        up_pc = up_pcs[-1]
        try:
            pc_data = parse_point_cloud(up_pc.getvalue(), up_pc.name)
            pc_name = up_pc.name
            pc_source_label = f"Upload `{up_pc.name}`"
        except Exception as exc:
            st.error(f"Lỗi đọc Point Cloud `{up_pc.name}`: {exc}")
            return None
    else:
        if auto_info["match_type"] == "exact" and auto_info["point_path"] is not None:
            chosen_pt_path = auto_info["point_path"]
            pc_data = parse_point_cloud(chosen_pt_path.read_bytes(), chosen_pt_path.name)
            pc_name = chosen_pt_path.name
            pc_source_label = f"Tự tìm `{chosen_pt_path.name}` ({auto_info['source_tag']})"
        else:
            sel_cls = st.selectbox(
                "Loại vật thể 3D (tự chọn Point Cloud đại diện từ Data/)",
                OBJECT_CLASSES,
                key="up_obj_cls",
            )
            cls_info = auto_resolve_from_image(up_img.name, ROOT_DIR, dataset_index, override_cls=sel_cls)
            if cls_info["point_path"] is None:
                st.error(f"Không tìm thấy Point Cloud mẫu cho `{sel_cls}`. Hãy thả thêm file 3D.")
                return None
            chosen_pt_path = cls_info["point_path"]
            pc_data = parse_point_cloud(chosen_pt_path.read_bytes(), chosen_pt_path.name)
            pc_name = chosen_pt_path.name
            pc_source_label = f"Mẫu `{sel_cls}` -> `{chosen_pt_path.name}`"

        class_pts = auto_info["class_points"] if auto_info["match_type"] == "exact" else cls_info["class_points"]
        if len(class_pts) > 1:
            with st.expander("Đổi Point Cloud 3D khác cùng loại (tùy chọn)", expanded=False):
                cur_rel = str(chosen_pt_path.relative_to(ROOT_DIR)).replace("\\", "/")
                pt_options = class_pts[:200]
                if cur_rel and cur_rel not in pt_options:
                    pt_options = [cur_rel] + pt_options[:199]
                cur_idx = pt_options.index(cur_rel) if cur_rel in pt_options else 0
                alt_rel = st.selectbox(
                    "Chọn Point Cloud khác",
                    pt_options,
                    index=cur_idx,
                    key=f"up_alt_pt_{up_img.name}_{up_img.size}",
                )
                alt_path = ROOT_DIR / alt_rel
                if alt_path != chosen_pt_path and alt_path.is_file():
                    pc_data = parse_point_cloud(alt_path.read_bytes(), alt_path.name)
                    pc_name = alt_path.name
                    pc_source_label = f"Đã đổi sang `{alt_path.name}`"

    st.success(f"Box: {box_source_label} | 3D: {pc_source_label}")
    img_sig = ("upload", up_img.name, up_img.size, up_json.name if up_json else box_source_label)
    return pil_img, up_img.name, init_obj, init_sub, init_has_sub, img_sig, pc_data, pc_name


def _open_rgb(src) -> Image.Image:
    """Open an image upright (EXIF orientation) as RGB; transparent pixels become white."""
    img = ImageOps.exif_transpose(Image.open(src))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def _load_sample_auto(dataset_index: dict, device_choice: str, ckpt_path: str | None = None) -> tuple | None:
    """Any image: YOLO auto-boxes (interaction-aware pair) + Point-E or class-sampled 3D."""
    up = st.file_uploader(
        "Chọn 1 ảnh bất kỳ (không cần JSON, không cần file 3D)",
        type=["jpg", "jpeg", "png", "webp"],
        key="auto_upload",
    )
    if up is not None:
        pil_img = _open_rgb(up)
        img_name = up.name
        base_sig = ("auto-upload", up.name, up.size)
    else:
        demo_imgs, _ = discover_demo_assets(DEMO_DIR)
        if not demo_imgs:
            st.info("Hãy upload 1 ảnh.")
            return None
        img_name = st.selectbox("…hoặc thử nhanh với ảnh trong `Demo/`", [p.name for p in demo_imgs],
                                key="auto_demo_img")
        pil_img = _open_rgb(DEMO_DIR / img_name)
        base_sig = ("auto-demo", img_name)
    img_w, img_h = pil_img.size

    # ---- Step 1: YOLO auto-box -------------------------------------------------
    yolo_avail = available_yolo_checkpoints(ROOT_DIR)
    yolo_ckpt = None
    if yolo_avail:
        # Follow the IAG checkpoint (IAG_Seen -> Seen, IAG_Unseen -> Unseen, other -> Combined)
        # whenever it changes; a manual pick sticks until the IAG checkpoint changes again.
        if st.session_state.get("_auto_yolo_for_ckpt") != ckpt_path or                 st.session_state.get("auto_yolo") not in yolo_avail:
            st.session_state["auto_yolo"] = yolo_choice_for_iag(ckpt_path, list(yolo_avail))
            st.session_state["_auto_yolo_for_ckpt"] = ckpt_path
        yolo_label = st.selectbox(
            "YOLO model", list(yolo_avail), key="auto_yolo",
            help="Tự đổi theo checkpoint IAG (Seen ↔ Seen, Unseen ↔ Unseen, khác → Combined). "
                 "Ảnh ngoài dataset: Combined thường tốt nhất.",
        )
        yolo_ckpt = yolo_avail[yolo_label]
    conf = st.slider("Ngưỡng confidence YOLO", 0.05, 0.90, 0.25, 0.05, key="auto_conf")
    result = None
    yolo_failed = False
    run_key = (base_sig, conf, str(yolo_ckpt), yolo_ckpt.stat().st_mtime if yolo_ckpt else None)
    if yolo_ckpt is None:
        st.warning("Chưa có `ckpts/yolo_piad_{combined,seen,unseen}.pt` (chạy `scripts/train_yolo.py`). "
                   "Đang dùng box mặc định.")
    else:
        if st.session_state.get("_yolo_key") != run_key:
            try:
                with st.spinner("YOLO đang khoanh vùng subject / object..."):
                    yolo = get_cached_yolo(str(yolo_ckpt), yolo_ckpt.stat().st_mtime)
                    dev = 0 if device_choice.startswith("cuda") else "cpu"
                    _, res = detect(yolo, pil_img, conf_thres=conf, device=dev)
                st.session_state["_yolo_key"] = run_key
                st.session_state["_yolo_result"] = res
                st.session_state["auto_pair"] = 0
            except Exception as exc:
                st.error(f"Lỗi YOLO: {exc} — đang dùng box mặc định (sẽ thử lại ở lần tương tác sau).")
                st.session_state.pop("_yolo_key", None)
                st.session_state["_yolo_result"] = None
                yolo_failed = True
        result = st.session_state.get("_yolo_result")

    pair_idx = 0
    if result is None:
        init_obj, init_sub, init_has_sub = default_boxes(img_w, img_h)
        if yolo_ckpt is not None and not yolo_failed:
            st.warning("YOLO không tìm thấy `object` — dùng box mặc định, hãy chỉnh tay trong mục chỉnh box.")
    else:
        pairs = result["pairs"][:10]
        n_sub = sum(d.cls == 0 for d in result["detections"])
        n_obj = sum(d.cls == 1 for d in result["detections"])
        if len(pairs) > 1:
            labels = [
                f"#{i + 1} | score {p['score']:.3f} | object {p['obj_conf']:.2f}"
                + (f" | subject {p['sub_conf']:.2f}" if p["has_subject"] else " | không subject")
                for i, p in enumerate(pairs)
            ]
            pair_idx = st.selectbox("Chọn cặp tương tác", list(range(len(pairs))),
                                    format_func=lambda i: labels[i], key="auto_pair")
        p = pairs[pair_idx]
        init_obj = list(p["obj_box"])
        init_has_sub = bool(p["has_subject"])
        init_sub = list(p["sub_box"]) if init_has_sub else default_boxes(img_w, img_h)[1]
        st.success(f"YOLO `{yolo_ckpt.name}`: {n_sub} subject, {n_obj} object → dùng cặp #{pair_idx + 1}")
        if result.get("fallback"):
            st.warning(f"Không có object nào đạt ngưỡng {conf:.2f} — đang dùng box object tốt nhất "
                       f"(confidence {p['obj_conf']:.2f}). Hãy kiểm tra và chỉnh tay nếu lệch.")

    # ---- Step 2: point cloud source ---------------------------------------------
    src = st.radio("Nguồn Point Cloud 3D", [PC_SRC_GEN, PC_SRC_DATA], key="auto_pc_src", horizontal=True)
    if src == PC_SRC_DATA:
        if st.session_state.get("_auto_cls_sig") != base_sig:
            st.session_state["_auto_cls_sig"] = base_sig
            guess = auto_resolve_from_image(img_name, ROOT_DIR, dataset_index)["object_cls"]
            st.session_state["auto_obj_cls"] = guess if guess in OBJECT_CLASSES else "Chair"
        sel_cls = st.selectbox("Loại vật thể 3D", OBJECT_CLASSES, key="auto_obj_cls")
        info = auto_resolve_from_image(img_name, ROOT_DIR, dataset_index, override_cls=sel_cls)
        if info["point_path"] is None:
            st.error(f"Không tìm thấy Point Cloud mẫu cho `{sel_cls}`.")
            return None
        pc_data = parse_point_cloud(info["point_path"].read_bytes(), info["point_path"].name)
        pc_name = info["point_path"].name
    else:
        pc_data, pc_name = None, GEN_PC_NAME
        st.session_state.pop("_auto_cls_sig", None)  # widget key is dropped while hidden -> re-init on return

    img_sig = ("auto", base_sig, conf, pair_idx)
    return pil_img, img_name, init_obj, init_sub, init_has_sub, img_sig, pc_data, pc_name


def _points_txt_bytes(coords: np.ndarray) -> bytes:
    buf = io.StringIO()
    np.savetxt(buf, coords, fmt="%.6f")
    return buf.getvalue().encode("utf-8")


def _generated_point_cloud(
    pil_img: Image.Image,
    img_name: str,
    img_sig: tuple,
    obj_box: list[int],
    sub_box: list[int],
    has_subject: bool,
    device_choice: str,
    ckpt_path: str | None,
) -> tuple[dict | None, str]:
    """Image-to-3D UI (Point-E / TripoSR). Output is cached per (image, object box, seed, options, backend)."""
    st.markdown("**Image-to-3D** — sinh point cloud đầy đủ mặt sau từ vùng `object`")
    backends = (["TripoSR"] if triposr_available() else []) + ["Point-E"]  # TripoSR is the default
    backend_name = st.radio(
        "Backend", backends, horizontal=True, key="gen_backend",
        help="TripoSR (mặc định): mesh rồi lấy mẫu bề mặt, ~20 giây, ~1.8 GB VRAM, hình rõ hơn. "
             "Point-E: point cloud trực tiếp, ~1.5 phút, ~2.4 GB VRAM.",
    )
    occ = occlusion_ratio(obj_box, sub_box, has_subject)
    if occ > 0.3:
        st.warning(
            f"Subject đang che ~{occ * 100:.0f}% vùng object: Image-to-3D từ 1 ảnh sẽ dựng lẫn cả người "
            "(vd. người đang ngồi trên ghế). Thử bật **Xoá phần người**, hoặc chọn nguồn "
            f"**{PC_SRC_DATA}** để có hình 3D chuẩn."
        )
    g1, g2 = st.columns(2)
    seed = int(g1.number_input("Seed", min_value=0, max_value=9999, value=0, step=1, key="gen_seed"))
    remove_human = g2.checkbox("Xoá phần người (human-seg)", value=False, key="gen_remove_human",
                               help="Trừ mask người khỏi vùng object trước khi sinh 3D. Có thể xoá nhầm "
                                    "vật thể đang cầm sát người (vd. túi xách).")
    gen_key = (img_sig[1], tuple(obj_box), seed, remove_human, backend_name)
    cache: dict = st.session_state.setdefault("_gen_cache", {})

    if st.button(f"✨ Sinh 3D từ ảnh ({backend_name})", type="primary", width="stretch", key="gen_btn"):
        use_cuda = device_choice.startswith("cuda")
        prog = st.progress(0.0, text="Đang tách nền + sinh point cloud...")
        try:
            iag = get_cached_model(ckpt_path, device_choice) if (ckpt_path and use_cuda) else None
            with gpu_exclusive(iag):
                backend = BACKENDS[backend_name](device="cuda" if use_cuda else "cpu")
                res = image_to_point_cloud(
                    pil_img, obj_box, backend=backend, seed=seed, remove_human=remove_human,
                    progress=lambda f: prog.progress(f, text=f"{backend_name} {f * 100:.0f}%"),
                )
        except Exception as exc:
            prog.empty()
            st.error(f"Lỗi Image-to-3D: {exc}")
            return None, ""
        prog.empty()
        if use_cuda and res["device"] == "cpu":
            st.warning(f"GPU hết VRAM → đã tự chuyển sang chạy {backend_name} trên CPU.")
        cache[gen_key] = {"raw_yup": res["raw_yup"], "preview": res["preview"]}
        while len(cache) > 4:
            cache.pop(next(iter(cache)))

    entry = cache.get(gen_key)
    if entry is None:
        st.info("Bấm **Sinh 3D từ ảnh** (lần đầu nạp weights mất thêm thời gian, ~1–2 phút). "
                "Box `object` đổi thì phải sinh lại.")
        return None, ""

    st.image(entry["preview"], caption=f"Object đã tách nền (rembg) — đầu vào {backend_name}", width=200)
    st.caption("Xoay chỉnh hướng nếu vật thể bị nghiêng (trục đứng chuẩn PIAD là +Y):")
    r1, r2, r3 = st.columns(3)
    rx = r1.selectbox("Xoay X (°)", ROT_STEPS, key="gen_rx")
    ry = r2.selectbox("Xoay Y (°)", ROT_STEPS, key="gen_ry")
    rz = r3.selectbox("Xoay Z (°)", ROT_STEPS, key="gen_rz")
    coords = finalize_points(entry["raw_yup"], rotation=(rx, ry, rz), seed=seed)

    stem = Path(img_name).stem
    tag = backend_name.lower().replace("-", "")
    d1, d2 = st.columns(2)
    d1.download_button("Tải point cloud (.txt)", _points_txt_bytes(coords), f"{stem}_{tag}.txt",
                       mime="text/plain", width="stretch")
    d2.download_button("Tải point cloud (.ply)", build_ply_bytes(coords, None), f"{stem}_{tag}.ply",
                       mime="application/octet-stream", width="stretch")

    pc_name = f"{stem}_{tag}_s{seed}_r{rx}-{ry}-{rz}_{abs(hash(gen_key)) % 10**8}.txt"
    pc_data = {"coords": coords, "gt_matrix": None, "orig_count": len(entry["raw_yup"]),
               "object_cls": None, "shape_id": None}
    return pc_data, pc_name


def main() -> None:
    st.set_page_config(
        page_title="IAG-Net Interactive Demo",
        page_icon="🎯",
        layout="wide",
    )

    st.title("IAG-Net: Grounding 3D Object Affordance (Interactive Demo)")
    st.caption(
        "Chỉ cần chọn 1 ảnh (từ Dataset, Demo hoặc Upload) — hệ thống tự động nạp Box `subject`/`object` "
        "và Point Cloud 3D tương ứng để suy luận và hiển thị vùng affordance."
    )

    CKPTS_DIR.mkdir(parents=True, exist_ok=True)
    torch_info = check_torch_environment()
    dataset_index = get_dataset_index()
    ckpt_path, device_choice, threshold, point_size, colorscale_name, auto_run = _render_sidebar(torch_info)

    col_in, col_out = st.columns([1.0, 1.35], gap="large")

    # ------------------------------------------------------------------
    # Left Column: Single-Image Selection & Bounding Box Editor
    # ------------------------------------------------------------------
    with col_in:
        st.subheader("1. Chọn ảnh 2D (tự động nạp Box & 3D)")
        modes = ["Upload 1 ảnh (tự kéo Box & 3D)", "Mẫu Demo nhanh (Demo/)", AUTO_MODE]
        if dataset_index.get("splits"):
            modes.insert(0, "Duyệt Dataset (Seen / Unseen)")

        source_mode = st.radio("Nguồn dữ liệu", modes, horizontal=True)

        if source_mode == "Duyệt Dataset (Seen / Unseen)":
            loaded = _load_sample_from_dataset(dataset_index)
        elif source_mode == "Mẫu Demo nhanh (Demo/)":
            loaded = _load_sample_from_demo(dataset_index)
        elif source_mode == AUTO_MODE:
            loaded = _load_sample_auto(dataset_index, device_choice, ckpt_path)
        else:
            loaded = _load_sample_from_upload(dataset_index)

        if loaded is None:
            return

        pil_img, img_name, init_obj, init_sub, init_has_sub, img_sig, pc_data, pc_name = loaded
        img_w, img_h = pil_img.size
        _sync_box_state(img_sig, init_obj, init_sub, init_has_sub, force=False)

        ox1, ox2 = st.session_state["obj_x"]
        oy1, oy2 = st.session_state["obj_y"]
        sx1, sx2 = st.session_state["sub_x"]
        sy1, sy2 = st.session_state["sub_y"]
        cur_obj_box = [ox1, oy1, max(ox1 + 1, ox2), max(oy1 + 1, oy2)]
        cur_sub_box = [sx1, sy1, max(sx1 + 1, sx2), max(sy1 + 1, sy2)]
        cur_has_sub = st.session_state["has_subject"]

        preview_img = draw_boxes_on_image(pil_img, cur_obj_box, cur_sub_box, cur_has_sub)
        st.image(
            preview_img,
            caption=f"{img_name} ({img_w}×{img_h} px) — Đỏ: Object | Cam: Subject",
            width="stretch",
        )

        with st.expander("Chỉnh chi tiết tọa độ Object & Subject Box", expanded=False):
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                st.markdown("🟥 **Object Box**")
                obj_x = st.slider("Object X [trái, phải]", 0, img_w, key="obj_x")
                obj_y = st.slider("Object Y [trên, dưới]", 0, img_h, key="obj_y")
            with b_col2:
                has_subject = st.checkbox("🟧 Có Subject Box (người/tay tương tác)", key="has_subject")
                sub_x = st.slider("Subject X [trái, phải]", 0, img_w, key="sub_x", disabled=not has_subject)
                sub_y = st.slider("Subject Y [trên, dưới]", 0, img_h, key="sub_y", disabled=not has_subject)

            cur_obj_box = [obj_x[0], obj_y[0], max(obj_x[0] + 1, obj_x[1]), max(obj_y[0] + 1, obj_y[1])]
            cur_sub_box = [sub_x[0], sub_y[0], max(sub_x[0] + 1, sub_x[1]), max(sub_y[0] + 1, sub_y[1])]

            act_c1, act_c2 = st.columns(2)
            with act_c1:
                if st.button("Khôi phục Box gốc", width="stretch"):
                    _sync_box_state(img_sig, init_obj, init_sub, init_has_sub, force=True)
                    st.rerun()
            with act_c2:
                json_bytes = build_labelme_json(
                    img_name, img_w, img_h, cur_obj_box, cur_sub_box, has_subject
                )
                st.download_button(
                    "Tải Box JSON (LabelMe)",
                    data=json_bytes,
                    file_name=f"{Path(img_name).stem}.json",
                    mime="application/json",
                    width="stretch",
                )

        if pc_name == GEN_PC_NAME:
            pc_data, pc_name = _generated_point_cloud(
                pil_img, img_name, img_sig, cur_obj_box, cur_sub_box, cur_has_sub, device_choice, ckpt_path
            )
            if pc_data is None:
                return

    # ------------------------------------------------------------------
    # Right Column: Model Inference, 3D Interactive View & Metrics
    # ------------------------------------------------------------------
    with col_out:
        st.subheader("2. Kết quả 3D Affordance Grounding")

        coords = pc_data["coords"]
        gt_matrix = pc_data["gt_matrix"]
        guessed_aff = infer_affordance_from_name(img_name)

        meta_parts = [f"Point Cloud: `{pc_name}` ({pc_data['orig_count']} điểm -> {len(coords)})"]
        if pc_data.get("object_cls"):
            meta_parts.append(f"Class: `{pc_data['object_cls']}`")
        if guessed_aff:
            meta_parts.append(f"Affordance từ tên ảnh: `{guessed_aff}`")
        st.caption(" | ".join(meta_parts))

        gt_scores = None
        selected_gt_aff = None
        if gt_matrix is not None:
            active_affs = [
                AFFORDANCE_LABELS[i]
                for i in range(len(AFFORDANCE_LABELS))
                if float(gt_matrix[:, i].max()) > 0
            ]
            default_aff = (
                guessed_aff
                if guessed_aff in AFFORDANCE_LABELS
                else (active_affs[0] if active_affs else AFFORDANCE_LABELS[0])
            )
            gt_sig = (img_sig, pc_name)
            if st.session_state.get("_gt_aff_sig") != gt_sig:
                st.session_state["_gt_aff_sig"] = gt_sig
                st.session_state["gt_aff_select"] = default_aff
            selected_gt_aff = st.selectbox(
                "Nhãn Ground Truth trong file PIAD để đối chiếu / xem trước",
                AFFORDANCE_LABELS,
                key="gt_aff_select",
            )
            gt_scores = gt_matrix[:, AFFORDANCE_LABELS.index(selected_gt_aff)]

        model_ready = bool(torch_info["torch_available"] and ckpt_path is not None)

        if model_ready:
            should_run = auto_run or st.button("Chạy suy luận IAG-Net", type="primary", width="stretch")
            cache_key = (
                ckpt_path,
                device_choice,
                img_sig,
                pc_name,
                tuple(cur_obj_box),
                tuple(cur_sub_box),
                bool(cur_has_sub),
            )
            if should_run or st.session_state.get("_last_infer_key") == cache_key:
                try:
                    model = get_cached_model(ckpt_path, device_choice)
                    if st.session_state.get("_last_infer_key") != cache_key:
                        pred_scores, aff_probs, elapsed_ms = run_iag_inference(
                            model,
                            device_choice,
                            pil_img,
                            coords,
                            cur_obj_box,
                            cur_sub_box,
                            cur_has_sub,
                        )
                        st.session_state["_last_infer_key"] = cache_key
                        st.session_state["_last_infer_res"] = (pred_scores, aff_probs, elapsed_ms)
                    else:
                        pred_scores, aff_probs, elapsed_ms = st.session_state["_last_infer_res"]
                except Exception as exc:
                    st.error(f"Lỗi khi chạy inference: {exc}")
                    return

                top_idx = int(aff_probs.argmax())
                top_label = AFFORDANCE_LABELS[top_idx]
                top_conf = float(aff_probs[top_idx]) * 100.0

                m1, m2, m3 = st.columns(3)
                m1.metric("Affordance dự đoán", top_label, f"{top_conf:.1f}%")
                m2.metric("Điểm >= ngưỡng", f"{int((pred_scores >= threshold).sum())} / {len(pred_scores)}")
                m3.metric("Thời gian chạy", f"{elapsed_ms:.1f} ms", device_choice)

                if gt_scores is not None:
                    metrics = compute_grounding_metrics(pred_scores, gt_scores)
                    g1, g2, g3, g4 = st.columns(4)
                    g1.metric("AUC", f"{metrics['AUC'] * 100:.2f}%" if metrics["AUC"] is not None else "N/A")
                    g2.metric("aIOU", f"{metrics['aIOU'] * 100:.2f}%" if metrics["aIOU"] is not None else "N/A")
                    g3.metric("SIM", f"{metrics['SIM']:.4f}")
                    g4.metric("MAE", f"{metrics['MAE']:.4f}")

                    fig_col1, fig_col2 = st.columns(2)
                    with fig_col1:
                        fig_pred = build_3d_point_figure(
                            coords, pred_scores, f"Dự đoán IAG-Net ({top_label})",
                            threshold=threshold, point_size=point_size, colorscale_name=colorscale_name,
                        )
                        st.plotly_chart(fig_pred, width="stretch")
                    with fig_col2:
                        fig_gt = build_3d_point_figure(
                            coords, gt_scores, f"Ground Truth ({selected_gt_aff})",
                            threshold=threshold, point_size=point_size, colorscale_name=colorscale_name,
                        )
                        st.plotly_chart(fig_gt, width="stretch")
                else:
                    fig_pred = build_3d_point_figure(
                        coords, pred_scores, f"Dự đoán IAG-Net ({top_label})",
                        threshold=threshold, point_size=point_size, colorscale_name=colorscale_name, height=540,
                    )
                    st.plotly_chart(fig_pred, width="stretch")

                st.plotly_chart(build_affordance_bar_figure(aff_probs), width="stretch")

                ply_bytes = build_ply_bytes(coords, pred_scores)
                st.download_button(
                    "Tải xuống Point Cloud kết quả (.ply)",
                    data=ply_bytes,
                    file_name=f"{Path(pc_name).stem}_{top_label}_Pred.ply",
                    mime="application/octet-stream",
                    width="stretch",
                )
        else:
            st.warning(
                "**Chế độ xem trước (chưa có checkpoint `.pt`):** Hiện tại chưa tải file weights nên chưa chạy dự đoán mới. "
                f"Sau khi tải `IAG_Seen.pt` từ Google Drive và đặt vào `{CKPTS_DIR / 'IAG_Seen.pt'}`, "
                "bạn chỉ cần reload trang (F5) để bật suy luận thực tế."
            )
            if gt_scores is not None:
                fig_preview = build_3d_point_figure(
                    coords,
                    gt_scores,
                    f"Ground Truth 3D Preview — `{selected_gt_aff}`",
                    threshold=threshold,
                    point_size=point_size,
                    colorscale_name=colorscale_name,
                    height=540,
                )
                st.plotly_chart(fig_preview, width="stretch")
                st.download_button(
                    f"Tải xuống Ground Truth (.ply) — {selected_gt_aff}",
                    data=build_ply_bytes(coords, gt_scores),
                    file_name=f"{Path(pc_name).stem}_{selected_gt_aff}_GT.ply",
                    mime="application/octet-stream",
                    width="stretch",
                )
            else:
                fig_raw = build_3d_point_figure(
                    coords,
                    None,
                    f"Hình học Point Cloud 3D ({pc_name})",
                    point_size=point_size,
                    height=540,
                )
                st.plotly_chart(fig_raw, width="stretch")


if __name__ == "__main__":
    main()
