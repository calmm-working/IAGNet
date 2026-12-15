"""Single-image -> full-shape point cloud (2048 pts, Y-up, unit sphere) for IAG-Net.

Pipeline: crop object box (+padding) -> rembg background removal (CPU/ONNX) ->
square pad -> backend (default TripoSR if installed, else Point-E) -> outlier removal ->
resample to 2048 (FPS) -> PIAD frame (Y-up, front +z) -> optional user rotation ->
centre + unit-sphere normalisation.

CLI sanity check:
    python utils/image_to_3d.py Demo/Img_Test_Chair_sit_1.jpg [--backend TripoSR|Point-E] [--box x1 y1 x2 y2]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python utils/image_to_3d.py`
    sys.path.insert(0, str(ROOT))

from utils.gpu_memory import free_cuda  # noqa: E402

POINT_E_CACHE = ROOT / "ckpts" / "point_e"
REMBG_HOME = ROOT / "ckpts" / "rembg"
N_POINTS = 2048


# --------------------------------------------------------------------------- preprocessing
def crop_with_padding(img: Image.Image, box: list[int], pad_ratio: float = 0.12) -> tuple[Image.Image, list[int]]:
    """Crop ``box`` grown by ``pad_ratio`` of its size on each side, clamped to the image."""
    w, h = img.size
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    cb = [int(max(0, round(x1 - px))), int(max(0, round(y1 - py))),
          int(min(w, round(x2 + px))), int(min(h, round(y2 + py)))]
    return img.crop(tuple(cb)), cb


def square_pad_rgba(rgba: Image.Image, size: int = 256, fg_ratio: float = 0.8,
                    alpha_threshold: int = 128,
                    background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Centre the alpha foreground on a square ``background`` so it spans ``fg_ratio`` of the side.

    Point-E expects white, TripoSR grey (128). Alpha is binarised at ``alpha_threshold``: rembg
    leaves faint, semi-transparent ghosts of hands and arms that would become extra geometry.
    """
    arr = np.asarray(rgba.convert("RGBA")).copy()
    arr[..., 3] = np.where(arr[..., 3] >= alpha_threshold, 255, 0).astype(np.uint8)
    rgba = Image.fromarray(arr, "RGBA")
    alpha = arr[..., 3]
    ys, xs = np.nonzero(alpha > 0)
    if not len(xs):
        raise ValueError("Background removal left no foreground: check the object box or the rembg model")
    rgba = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    fw, fh = rgba.size
    scale = fg_ratio * size / max(fw, fh)
    nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
    rgba = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (*background, 255))
    canvas.alpha_composite(rgba, ((size - nw) // 2, (size - nh) // 2))
    return canvas.convert("RGB")


_REMBG_SESSIONS: dict[str, Any] = {}


DEFAULT_REMBG = "isnet-general-use"  # cleaner object masks than u2netp on PIAD crops
HUMAN_SEG_MODEL = "u2net_human_seg"


def _rembg_session(model_name: str):
    os.environ.setdefault("U2NET_HOME", str(REMBG_HOME))
    from rembg import new_session

    if model_name not in _REMBG_SESSIONS:
        _REMBG_SESSIONS[model_name] = new_session(model_name, providers=["CPUExecutionProvider"])
    return _REMBG_SESSIONS[model_name]


def remove_background(img: Image.Image, model_name: str = DEFAULT_REMBG) -> Image.Image:
    """Return RGBA with background removed (rembg, CPU ONNX - no VRAM)."""
    from rembg import remove

    return remove(img.convert("RGB"), session=_rembg_session(model_name))


def subtract_mask(rgba: Image.Image, mask: Image.Image) -> Image.Image:
    """Lower the alpha of ``rgba`` by ``mask`` (L, 0-255), e.g. to erase the person from the object."""
    arr = np.asarray(rgba.convert("RGBA")).copy()
    m = np.asarray(mask.convert("L").resize(rgba.size), dtype=np.int16)
    arr[..., 3] = np.clip(arr[..., 3].astype(np.int16) - m, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def occlusion_ratio(obj_box: list[int], sub_box: list[int], has_subject: bool) -> float:
    """Fraction of the object box covered by the subject box (0 when there is no subject)."""
    if not has_subject:
        return 0.0
    ix = max(0, min(obj_box[2], sub_box[2]) - max(obj_box[0], sub_box[0]))
    iy = max(0, min(obj_box[3], sub_box[3]) - max(obj_box[1], sub_box[1]))
    area = max(1, (obj_box[2] - obj_box[0]) * (obj_box[3] - obj_box[1]))
    return float(ix * iy / area)


def inpaint_occluded_rgba(
    rgba: Image.Image,
    human_mask: Image.Image,
    method: str = "telea",
    radius: int = 5,
    dilate_px: int = 3,
    alpha_threshold: int = 128,
) -> tuple[Image.Image, dict[str, Any]]:
    """Subtract ``human_mask`` from ``rgba`` and inpaint interior occlusion holes.

    Only pixels falling inside the visible object's convex hull (and foreground) are
    inpainted so overhanging body parts outside the object stay transparent.
    """
    if method not in {"telea", "ns"}:
        raise ValueError(f"Unsupported inpainting method {method!r}; expected 'telea' or 'ns'")

    import cv2

    arr = np.asarray(rgba.convert("RGBA")).copy()
    h, w = arr.shape[:2]
    m = np.asarray(human_mask.convert("L").resize(rgba.size), dtype=np.uint8)

    fg_mask = arr[..., 3] >= alpha_threshold
    hum_mask = m >= alpha_threshold
    obj_visible = fg_mask & (~hum_mask)

    sub_arr = arr.copy()
    sub_arr[..., 3] = np.clip(arr[..., 3].astype(np.int16) - m.astype(np.int16), 0, 255).astype(np.uint8)

    empty_mask = Image.fromarray(np.zeros((h, w), dtype=np.uint8), "L")
    if int(obj_visible.sum()) < 16:
        return Image.fromarray(sub_arr, "RGBA"), {
            "inpainted_pixels": 0,
            "occluded_ratio_fg": 0.0,
            "mask_preview": empty_mask,
            "method": method,
        }

    ys, xs = np.nonzero(obj_visible)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    obj_hull = np.zeros((h, w), dtype=np.uint8)
    if len(pts) >= 3:
        hull = cv2.convexHull(pts).reshape(-1, 2)
        cv2.fillConvexPoly(obj_hull, hull, 255)

    fg_hull = fg_mask & (obj_hull > 0)
    hole_mask = (hum_mask & fg_hull).astype(np.uint8) * 255
    if dilate_px > 0 and hole_mask.any():
        ksize = 2 * int(dilate_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        hole_mask = cv2.dilate(hole_mask, kernel)
        hole_mask = np.where(fg_hull, hole_mask, 0).astype(np.uint8)

    if not hole_mask.any():
        return Image.fromarray(sub_arr, "RGBA"), {
            "inpainted_pixels": 0,
            "occluded_ratio_fg": 0.0,
            "mask_preview": empty_mask,
            "method": method,
        }

    hole_bool = hole_mask > 0
    known_obj = obj_visible & (~hole_bool)
    if not known_obj.any():
        known_obj = obj_visible

    # Fill outside visible object pixels with object mean RGB to avoid background color bleed.
    mean_rgb = arr[known_obj, :3].mean(axis=0).round().astype(np.uint8)
    work_rgb = np.empty((h, w, 3), dtype=np.uint8)
    work_rgb[:] = mean_rgb
    work_rgb[known_obj] = arr[known_obj, :3]

    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    inpainted_bgr = cv2.inpaint(cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR), hole_mask, float(radius), flag)
    inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

    out_arr = sub_arr.copy()
    out_arr[hole_bool, :3] = inpainted_rgb[hole_bool]
    out_arr[hole_bool, 3] = 255

    fg_total = max(1, int(fg_mask.sum()))
    inpainted_pixels = int(hole_bool.sum())
    return Image.fromarray(out_arr, "RGBA"), {
        "inpainted_pixels": inpainted_pixels,
        "occluded_ratio_fg": float(inpainted_pixels / fg_total),
        "mask_preview": Image.fromarray(hole_mask, "L"),
        "method": method,
    }


def preprocess_object_with_info(
    img: Image.Image,
    obj_box: list[int],
    size: int = 256,
    fg_ratio: float = 0.8,
    rembg_model: str = DEFAULT_REMBG,
    remove_human: bool = False,
    inpaint_occlusion: bool = False,
    inpaint_method: str = "telea",
    inpaint_radius: int = 5,
    background: tuple[int, int, int] = (255, 255, 255),
) -> tuple[Image.Image, dict[str, Any]]:
    """Crop + background removal (+ optional person removal & occlusion inpainting) + square pad."""
    from rembg import remove

    crop, _ = crop_with_padding(img.convert("RGB"), obj_box)
    rgba = remove_background(crop, rembg_model)
    info: dict[str, Any] = {}
    if remove_human or inpaint_occlusion:
        human = remove(crop, session=_rembg_session(HUMAN_SEG_MODEL), only_mask=True)
        rgba_sub = subtract_mask(rgba, human)
        if inpaint_occlusion:
            rgba, inp_info = inpaint_occluded_rgba(
                rgba, human, method=inpaint_method, radius=inpaint_radius
            )
            try:
                preview_no_inp = square_pad_rgba(
                    rgba_sub, size=size, fg_ratio=fg_ratio, background=background
                )
            except ValueError:
                preview_no_inp = None
            info = {
                "preview_without_inpaint": preview_no_inp,
                "inpaint_mask": inp_info["mask_preview"],
                "inpainted_pixels": inp_info["inpainted_pixels"],
                "occluded_ratio_fg": inp_info["occluded_ratio_fg"],
                "inpaint_method": inpaint_method,
            }
        else:
            rgba = rgba_sub
    return square_pad_rgba(rgba, size=size, fg_ratio=fg_ratio, background=background), info


def preprocess_object(img: Image.Image, obj_box: list[int], size: int = 256, fg_ratio: float = 0.8,
                      rembg_model: str = DEFAULT_REMBG, remove_human: bool = False,
                      inpaint_occlusion: bool = False, inpaint_method: str = "telea",
                      inpaint_radius: int = 5,
                      background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Crop + background removal (+ optional person removal / occlusion inpainting) + square pad."""
    preview, _ = preprocess_object_with_info(
        img,
        obj_box,
        size=size,
        fg_ratio=fg_ratio,
        rembg_model=rembg_model,
        remove_human=remove_human,
        inpaint_occlusion=inpaint_occlusion,
        inpaint_method=inpaint_method,
        inpaint_radius=inpaint_radius,
        background=background,
    )
    return preview


# --------------------------------------------------------------------------- geometry
def density_to_surface_points(density: np.ndarray, radius: float, threshold: float,
                              n_points: int = 10000, seed: int = 0) -> np.ndarray:
    """Iso-surface of a cubic density grid spanning ``[-radius, radius]^3`` -> uniform surface points.

    Uses scikit-image marching cubes on CPU (no torchmcubes / CUDA build needed on Windows).
    """
    import trimesh
    from skimage.measure import marching_cubes

    density = np.asarray(density, dtype=np.float32)
    if not (density.min() < threshold < density.max()):
        raise ValueError("Density grid has no iso-surface at this threshold (empty or full volume)")
    res = density.shape[0]
    verts, faces, _, _ = marching_cubes(density, level=threshold)
    verts = verts / (res - 1) * (2 * radius) - radius
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, n_points, seed=seed)
    return np.asarray(pts, dtype=np.float32)


def remove_outliers(pts: np.ndarray, k: int = 16, std_ratio: float = 1.0, min_keep: int = N_POINTS) -> np.ndarray:
    """Statistical outlier removal: drop points whose mean k-NN distance > mean + std_ratio * std.

    Point-E scatters sparse noise points; FPS picks far points first and would oversample them.
    Never returns fewer than ``min_keep`` points (keeps the densest ones instead).
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) <= k + 1:
        return pts
    d, _ = cKDTree(pts).query(pts, k=k + 1)
    mean_d = d[:, 1:].mean(axis=1)
    keep = mean_d <= mean_d.mean() + std_ratio * mean_d.std()
    if keep.sum() < min(min_keep, len(pts)):
        keep = np.zeros(len(pts), dtype=bool)
        keep[np.argsort(mean_d)[:min(min_keep, len(pts))]] = True
    return pts[keep]


def farthest_point_sample_np(pts: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = len(pts)
    idx = np.empty(n, dtype=np.int64)
    dist = np.full(N, np.inf)
    far = int(rng.integers(N))
    for i in range(n):
        idx[i] = far
        dist = np.minimum(dist, np.sum((pts - pts[far]) ** 2, axis=1))
        far = int(np.argmax(dist))
    return idx


def resample_points(pts: np.ndarray, n: int = N_POINTS, seed: int = 0) -> np.ndarray:
    """Exactly ``n`` points: FPS when there are more, repeat + tiny jitter when fewer."""
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) == n:
        return pts.copy()
    if len(pts) > n:
        return pts[farthest_point_sample_np(pts, n, seed)]
    rng = np.random.default_rng(seed)
    extra = pts[rng.integers(len(pts), size=n - len(pts))]
    scale = 5e-4 * float(np.linalg.norm(pts.max(0) - pts.min(0)) or 1.0)
    extra = extra + rng.normal(scale=scale / 3, size=extra.shape).clip(-scale, scale).astype(np.float32)
    return np.concatenate([pts, extra.astype(np.float32)], axis=0)


def zup_to_yup(pts: np.ndarray) -> np.ndarray:
    """(x, y, z) -> (x, z, -y): rotation of -90 deg about X (det = +1)."""
    pts = np.asarray(pts, dtype=np.float32)
    return np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=1)


def rotate_points(pts: np.ndarray, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    """Rotate by Euler angles in degrees, applied X then Y then Z (right-handed)."""
    ax, ay, az = np.deg2rad([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    return (np.asarray(pts, dtype=np.float64) @ R.T).astype(np.float32)


def finalize_points(pts: np.ndarray, n_points: int = N_POINTS, rotation: tuple[float, float, float] = (0, 0, 0),
                    seed: int = 0) -> np.ndarray:
    """Resample, rotate, centre at origin and scale to the unit sphere (float32, (n, 3))."""
    pts = np.asarray(pts, dtype=np.float32)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        raise ValueError("Point cloud has no finite points")
    pts = resample_points(pts, n_points, seed)
    if any(rotation):
        pts = rotate_points(pts, *rotation)
    pts = pts - pts.mean(axis=0)
    r = float(np.linalg.norm(pts, axis=1).max())
    if r > 1e-8:
        pts = pts / r
    return pts.astype(np.float32)


# --------------------------------------------------------------------------- backends
class PointEBackend:
    """OpenAI Point-E image-conditioned base40M (1024 pts) + upsampler (-> 4096 pts). FP32."""

    name = "Point-E"
    input_size = 256
    fg_ratio = 0.8
    background = (255, 255, 255)
    extra_rotation = (0.0, 0.0, 0.0)  # after Z-up -> Y-up (verified on Demo bag: width along x)

    def __init__(self, device: str = "cuda", karras_steps: tuple[int, int] = (64, 64), guidance: float = 3.0):
        self.device_str = device
        self.karras_steps = karras_steps
        self.guidance = guidance
        self._sampler = None
        self._models: list[Any] = []

    def _build(self, device):
        from point_e.diffusion.configs import DIFFUSION_CONFIGS, diffusion_from_config
        from point_e.diffusion.sampler import PointCloudSampler
        from point_e.models.configs import MODEL_CONFIGS, model_from_config
        from point_e.models.download import load_checkpoint

        import torch

        POINT_E_CACHE.mkdir(parents=True, exist_ok=True)
        cache = str(POINT_E_CACHE)
        base = model_from_config({**MODEL_CONFIGS["base40M"], "cache_dir": cache}, device)
        base.eval()
        base.load_state_dict(load_checkpoint("base40M", device, cache_dir=cache))
        # Both models embed the image with an identical frozen CLIP ViT-L/14 (~0.86 GB fp16 on GPU).
        # Build the upsampler on CPU, give it the base model's CLIP, then move only its own
        # weights to the GPU: one CLIP copy instead of two keeps peak VRAM well under 4 GB.
        cpu = torch.device("cpu")
        up = model_from_config({**MODEL_CONFIGS["upsample"], "cache_dir": cache}, cpu)
        up.load_state_dict(load_checkpoint("upsample", cpu, cache_dir=cache))
        up.clip = base.clip
        up.to(device)
        up.eval()
        free_cuda()
        self._models = [base, up]
        self._sampler = PointCloudSampler(
            device=device,
            models=[base, up],
            diffusions=[diffusion_from_config(DIFFUSION_CONFIGS["base40M"]),
                        diffusion_from_config(DIFFUSION_CONFIGS["upsample"])],
            num_points=[1024, 4096 - 1024],
            aux_channels=["R", "G", "B"],
            guidance_scale=[self.guidance, 0.0],
            karras_steps=list(self.karras_steps),
        )

    def unload(self) -> None:
        self._sampler = None
        self._models = []
        free_cuda()

    def generate(self, rgb_square: Image.Image, seed: int = 0,
                 progress: Callable[[float], None] | None = None) -> np.ndarray:
        """Return raw (4096, 3) points in Point-E's frame (Z-up)."""
        import torch

        device = torch.device(self.device_str if torch.cuda.is_available() else "cpu")
        if self._sampler is None:
            self._build(device)
        torch.manual_seed(seed)
        total = sum(self.karras_steps)
        samples = None
        with torch.no_grad():
            for i, x in enumerate(self._sampler.sample_batch_progressive(
                    batch_size=1, model_kwargs=dict(images=[rgb_square]))):
                samples = x
                if progress:
                    progress(min(1.0, (i + 1) / total))
        pc = self._sampler.output_to_point_clouds(samples)[0]
        return np.asarray(pc.coords, dtype=np.float32)


TRIPOSR_DIR = ROOT / "third_party" / "TripoSR"
TRIPOSR_CKPT = ROOT / "ckpts" / "triposr"


def triposr_available() -> bool:
    return (TRIPOSR_DIR / "tsr" / "system.py").is_file() and (TRIPOSR_CKPT / "model.ckpt").is_file()


class TripoSRBackend:
    """Stability/VAST TripoSR (feed-forward triplane NeRF) -> iso-surface -> surface points.

    Tuned for a 4 GB GPU: small renderer chunk, modest marching-cubes grid, marching cubes on CPU
    via scikit-image (``torchmcubes`` is not needed). Output frame is Z-up (x back, y right).
    """

    name = "TripoSR"
    input_size = 512
    fg_ratio = 0.85
    background = (128, 128, 128)
    # Input camera sits on +x: rotate -90 deg about Y so the visible front faces +z like PIAD.
    extra_rotation = (0.0, -90.0, 0.0)

    def __init__(self, device: str = "cuda", chunk_size: int = 2048, mc_resolution: int = 160,
                 threshold: float = 25.0, n_surface: int = 10000):
        self.device_str = device
        self.chunk_size = chunk_size
        self.mc_resolution = mc_resolution
        self.threshold = threshold
        self.n_surface = n_surface
        self._model = None

    def _build(self, device):
        import types

        if not triposr_available():
            raise RuntimeError("TripoSR chưa cài: cần third_party/TripoSR và ckpts/triposr/model.ckpt "
                               "(xem UPGRADE_GUIDE.md).")
        if "torchmcubes" not in sys.modules:  # imported by tsr.models.isosurface, unused here
            stub = types.ModuleType("torchmcubes")
            stub.marching_cubes = None
            sys.modules["torchmcubes"] = stub
        os.environ.setdefault("HF_HOME", str(ROOT / "ckpts" / "hf"))
        if str(TRIPOSR_DIR) not in sys.path:
            sys.path.insert(0, str(TRIPOSR_DIR))
        from tsr.system import TSR

        model = TSR.from_pretrained(str(TRIPOSR_CKPT), config_name="config.yaml", weight_name="model.ckpt")
        model.renderer.set_chunk_size(self.chunk_size)
        self._model = model.to(device).eval()

    def unload(self) -> None:
        self._model = None
        free_cuda()

    def generate(self, rgb_square: Image.Image, seed: int = 0,
                 progress: Callable[[float], None] | None = None) -> np.ndarray:
        """Return (n_surface, 3) surface points in TripoSR's frame (Z-up)."""
        import torch

        device = torch.device(self.device_str if torch.cuda.is_available() else "cpu")
        if self._model is None:
            self._build(device)
        torch.manual_seed(seed)
        m, res = self._model, self.mc_resolution
        radius = float(m.renderer.cfg.radius)
        with torch.no_grad():
            scene_code = m([rgb_square], device=str(device))[0]
            if progress:
                progress(0.3)
            lin = torch.linspace(-radius, radius, res, device=device)
            density = torch.empty(res, res, res, dtype=torch.float32)
            for i in range(res):  # one x-slice at a time keeps the query footprint tiny
                gy, gz = torch.meshgrid(lin, lin, indexing="ij")
                pos = torch.stack([lin[i].expand_as(gy), gy, gz], dim=-1).reshape(-1, 3)
                density[i] = m.renderer.query_triplane(m.decoder, pos, scene_code)["density_act"] \
                    .reshape(res, res).float().cpu()
                if progress and i % 8 == 0:
                    progress(0.3 + 0.6 * (i + 1) / res)
        pts = density_to_surface_points(density.numpy(), radius, self.threshold, self.n_surface, seed)
        if progress:
            progress(1.0)
        return pts


BACKENDS = {"Point-E": PointEBackend, "TripoSR": TripoSRBackend}


def default_backend_name() -> str:
    """TripoSR when installed (faster, lighter, cleaner shapes on a 4 GB GPU), else Point-E."""
    return "TripoSR" if triposr_available() else "Point-E"


def to_piad_frame(pts: np.ndarray, backend: Any) -> np.ndarray:
    """Backend output (Z-up) -> PIAD frame (Y-up, front facing +z)."""
    out = zup_to_yup(pts)
    rot = getattr(backend, "extra_rotation", (0.0, 0.0, 0.0))
    return rotate_points(out, *rot) if any(rot) else out


def image_to_point_cloud(img: Image.Image, obj_box: list[int], backend: Any | None = None, seed: int = 0,
                         rotation: tuple[float, float, float] = (0, 0, 0), rembg_model: str = DEFAULT_REMBG,
                         remove_human: bool = False, inpaint_occlusion: bool = False,
                         inpaint_method: str = "telea", inpaint_radius: int = 5,
                         device: str = "cuda", progress: Callable[[float], None] | None = None,
                         unload: bool = True) -> dict[str, Any]:
    """Full pipeline. Returns ``{"coords": (2048,3) float32 Y-up, "raw_yup": ..., "preview": PIL, ...}``.

    Falls back to CPU on CUDA OOM.
    """
    import torch

    owned = backend is None
    backend = backend or BACKENDS[default_backend_name()](device=device)
    preview, inpaint_info = preprocess_object_with_info(
        img,
        obj_box,
        size=backend.input_size,
        fg_ratio=backend.fg_ratio,
        rembg_model=rembg_model,
        remove_human=remove_human,
        inpaint_occlusion=inpaint_occlusion,
        inpaint_method=inpaint_method,
        inpaint_radius=inpaint_radius,
        background=backend.background,
    )
    free_cuda()
    used_device = backend.device_str
    try:
        raw = backend.generate(preview, seed=seed, progress=progress)
    except torch.cuda.OutOfMemoryError:
        backend.unload()
        backend.device_str = "cpu"
        used_device = "cpu"
        raw = backend.generate(preview, seed=seed, progress=progress)
    finally:
        if unload or owned:
            backend.unload()
    clean = remove_outliers(raw)
    raw_yup = to_piad_frame(clean, backend)
    coords = finalize_points(raw_yup, N_POINTS, rotation=rotation, seed=seed)
    # "raw_yup" = denoised points already in the PIAD frame - re-finalize it after a user rotation.
    return {"coords": coords, "raw_yup": raw_yup, "raw_full": raw, "preview": preview,
            "inpaint_info": inpaint_info, "device": used_device, "backend": backend.name}


def _main() -> int:
    import argparse
    import json
    import time

    ap = argparse.ArgumentParser(description="Image -> 2048-pt point cloud sanity check")
    ap.add_argument("image", type=Path)
    ap.add_argument("--box", type=int, nargs=4, default=None, help="object box x1 y1 x2 y2 (default: LabelMe JSON)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--remove-human", action="store_true")
    ap.add_argument("--backend", choices=sorted(BACKENDS), default=default_backend_name())
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    box = args.box
    if box is None:
        js = args.image.with_suffix(".json")
        shapes = json.loads(js.read_text(encoding="utf-8"))["shapes"]
        pts = next(s["points"] for s in shapes if s["label"].strip().lower() == "object")
        box = [int(min(pts[0][0], pts[1][0])), int(min(pts[0][1], pts[1][1])),
               int(max(pts[0][0], pts[1][0])), int(max(pts[0][1], pts[1][1]))]
    t0 = time.time()
    res = image_to_point_cloud(img, box, backend=BACKENDS[args.backend](), remove_human=args.remove_human)
    c = res["coords"]
    import torch

    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"shape={c.shape} dtype={c.dtype} finite={bool(np.isfinite(c).all())} "
          f"extent(x,y,z)={np.ptp(c, axis=0).round(3).tolist()} device={res['device']} "
          f"time={time.time() - t0:.1f}s peak_vram={peak:.2f}GB")
    out = args.out or ROOT / "runs" / "image_to_3d" / f"{args.image.stem}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, c, fmt="%.6f")
    res["preview"].save(out.with_suffix(".png"))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
