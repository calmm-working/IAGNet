import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.image_to_3d import (  # noqa: E402
    crop_with_padding,
    finalize_points,
    resample_points,
    rotate_points,
    square_pad_rgba,
    zup_to_yup,
)


def test_crop_with_padding_clamps():
    img = Image.new("RGB", (100, 80))
    crop, box = crop_with_padding(img, [10, 10, 50, 40], pad_ratio=0.15)
    assert box == [4, 6, 56, 44]
    assert crop.size == (52, 38)
    _, box2 = crop_with_padding(img, [0, 0, 100, 80], pad_ratio=0.15)
    assert box2 == [0, 0, 100, 80]


def test_square_pad_centers_foreground_with_ratio():
    rgba = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    rgba.paste((255, 0, 0, 255), (50, 25, 150, 75))  # 100x50 opaque block
    out = square_pad_rgba(rgba, size=256, fg_ratio=0.8)
    assert out.size == (256, 256) and out.mode == "RGB"
    arr = np.asarray(out)
    red = (arr[..., 0] > 200) & (arr[..., 1] < 60)
    ys, xs = np.nonzero(red)
    assert xs.max() - xs.min() + 1 == pytest.approx(0.8 * 256, abs=3)
    assert (xs.min() + xs.max()) / 2 == pytest.approx(127.5, abs=2)
    assert (ys.min() + ys.max()) / 2 == pytest.approx(127.5, abs=2)
    assert tuple(arr[0, 0]) == (255, 255, 255)


def test_square_pad_drops_semi_transparent_pixels():
    rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    rgba.paste((0, 0, 255, 255), (40, 40, 60, 60))   # solid object
    rgba.paste((255, 0, 0, 90), (0, 0, 20, 100))     # faint arm (alpha 90)
    arr = np.asarray(square_pad_rgba(rgba, size=100, fg_ratio=0.8))
    red = (arr[..., 0] > 150) & (arr[..., 2] < 150)
    assert not red.any()
    blue = (arr[..., 2] > 150) & (arr[..., 0] < 100)
    assert blue.sum() > 0.5 * 80 * 80   # solid object re-centred and scaled to 80%


def test_subtract_mask_clears_human_pixels_only():
    from utils.image_to_3d import subtract_mask

    rgba = Image.new("RGBA", (4, 1), (10, 20, 30, 255))
    human = Image.fromarray(np.array([[0, 255, 128, 0]], dtype=np.uint8))
    out = np.asarray(subtract_mask(rgba, human))
    assert out[..., 3].tolist() == [[255, 0, 127, 255]]
    assert out[0, 0, :3].tolist() == [10, 20, 30]


def test_occlusion_ratio():
    from utils.image_to_3d import occlusion_ratio

    assert occlusion_ratio([0, 0, 10, 10], [0, 0, 10, 10], True) == 1.0
    assert occlusion_ratio([0, 0, 10, 10], [5, 0, 15, 10], True) == 0.5
    assert occlusion_ratio([0, 0, 10, 10], [0, 0, 10, 10], False) == 0.0


def test_zup_to_yup_maps_axes():
    p = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    out = zup_to_yup(p)
    np.testing.assert_allclose(out, [[0, 1, 0], [0, 0, -1]], atol=1e-6)


def test_rotate_points_90_about_y():
    p = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(rotate_points(p, 0, 90, 0), [[0, 0, -1]], atol=1e-6)
    np.testing.assert_allclose(rotate_points(p, 0, 0, 0), p, atol=1e-6)


@pytest.mark.parametrize("n_in", [4096, 2048, 1000])
def test_resample_points_exact_count(n_in):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(n_in, 3)).astype(np.float32)
    out = resample_points(pts, 2048, seed=0)
    assert out.shape == (2048, 3)
    # every output point comes from the input set (up to small jitter when upsampling)
    d = np.min(np.linalg.norm(out[:, None, :] - pts[None, :, :], axis=-1), axis=1)
    assert np.isfinite(out).all() and d.max() < 1e-2
    if n_in >= 2048:
        assert len(np.unique(out, axis=0)) == 2048


def test_remove_outliers_drops_sparse_noise_keeps_surface():
    from utils.image_to_3d import remove_outliers

    rng = np.random.default_rng(0)
    surface = rng.normal(scale=0.05, size=(3800, 3))
    noise = rng.uniform(-1, 1, size=(296, 3))
    pts = np.concatenate([surface, noise]).astype(np.float32)
    out = remove_outliers(pts, k=16, std_ratio=1.0)
    kept_surface = np.isin(out, surface.astype(np.float32)).all(axis=1).sum()
    kept_noise = len(out) - kept_surface
    assert kept_surface > 0.9 * len(surface)
    assert kept_noise < 0.2 * len(noise)


def test_finalize_points_shape_dtype_norm():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-5, 5, size=(4096, 3)) + 10.0
    out = finalize_points(pts, n_points=2048)
    assert out.shape == (2048, 3) and out.dtype == np.float32
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out.mean(0), 0.0, atol=1e-5)
    assert np.linalg.norm(out, axis=1).max() == pytest.approx(1.0, abs=1e-5)


def test_square_pad_raises_on_empty_mask():
    rgba = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="foreground"):
        square_pad_rgba(rgba)


def test_density_to_surface_points_recovers_sphere():
    from utils.image_to_3d import density_to_surface_points

    res, r = 48, 0.87
    lin = np.linspace(-r, r, res)
    x, y, z = np.meshgrid(lin, lin, lin, indexing="ij")
    density = 50.0 * (np.sqrt(x**2 + y**2 + z**2) < 0.5)       # solid ball of radius 0.5
    pts = density_to_surface_points(density, radius=r, threshold=25.0, n_points=3000, seed=0)
    assert pts.shape == (3000, 3) and pts.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 0.5, atol=0.05)


def test_density_to_surface_points_raises_when_empty():
    from utils.image_to_3d import density_to_surface_points

    with pytest.raises(ValueError, match="surface"):
        density_to_surface_points(np.zeros((16, 16, 16)), radius=0.87, threshold=25.0)


def test_square_pad_background_color():
    rgba = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    rgba.paste((0, 0, 255, 255), (10, 10, 30, 30))
    out = np.asarray(square_pad_rgba(rgba, size=64, background=(128, 128, 128)))
    assert tuple(out[0, 0]) == (128, 128, 128)


def test_backend_frame_alignment():
    from utils.image_to_3d import PointEBackend, TripoSRBackend, to_piad_frame

    # TripoSR: input camera on +x (z up) -> object front must end up facing +z, up = +y.
    np.testing.assert_allclose(to_piad_frame(np.array([[1.0, 0, 0], [0, 0, 1.0]]), TripoSRBackend),
                               [[0, 0, 1], [0, 1, 0]], atol=1e-6)
    # Point-E: plain Z-up -> Y-up.
    np.testing.assert_allclose(to_piad_frame(np.array([[0, 0, 1.0]]), PointEBackend), [[0, 1, 0]], atol=1e-6)


def test_default_backend_prefers_triposr_when_installed():
    from utils.image_to_3d import default_backend_name, triposr_available

    assert default_backend_name() == ("TripoSR" if triposr_available() else "Point-E")


def test_inpaint_occluded_rgba_fills_interior_hole_and_keeps_exterior_transparent():
    from utils.image_to_3d import inpaint_occluded_rgba

    # 100x100 canvas: green background (alpha 0), solid red object [20:80, 20:80],
    # plus a vertical human strip [0:100, 45:55] crossing the object and sticking out top/bottom.
    arr = np.zeros((100, 100, 4), dtype=np.uint8)
    arr[..., :3] = (0, 220, 0)  # noisy green background with alpha 0
    arr[20:80, 20:80] = (230, 20, 20, 255)  # red object
    arr[:, 45:55] = (20, 20, 220, 255)  # blue human arm crossing object + overhanging top/bottom
    rgba = Image.fromarray(arr, "RGBA")

    human_mask = np.zeros((100, 100), dtype=np.uint8)
    human_mask[:, 45:55] = 255
    human_img = Image.fromarray(human_mask, "L")

    out_img, info = inpaint_occluded_rgba(rgba, human_img, method="telea", radius=5, dilate_px=2)
    out = np.asarray(out_img)

    # Interior occlusion hole inside the red square must be restored to solid red with alpha=255
    assert info["inpainted_pixels"] > 0
    assert info["occluded_ratio_fg"] > 0.0
    interior_hole = out[30:70, 47:53]
    assert np.all(interior_hole[..., 3] == 255)
    assert interior_hole[..., 0].mean() > 200
    assert interior_hole[..., 1].mean() < 50  # no green background bleed
    assert interior_hole[..., 2].mean() < 50  # no blue human residue

    # Overhanging exterior human top/bottom must remain erased (alpha=0)
    assert np.all(out[0:15, 45:55, 3] == 0)
    assert np.all(out[85:100, 45:55, 3] == 0)


def test_inpaint_occluded_rgba_handles_no_overlap_and_full_occlusion():
    from utils.image_to_3d import inpaint_occluded_rgba

    rgba = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    arr = np.asarray(rgba).copy()
    arr[15:45, 15:45] = (100, 150, 200, 255)
    obj_img = Image.fromarray(arr, "RGBA")

    # Zero overlap
    empty_human = Image.new("L", (60, 60), 0)
    out0, info0 = inpaint_occluded_rgba(obj_img, empty_human)
    assert info0["inpainted_pixels"] == 0
    assert np.asarray(out0)[30, 30, 3] == 255

    # Full occlusion (100% covered) -> falls back gracefully without crash
    full_human = Image.new("L", (60, 60), 255)
    out1, info1 = inpaint_occluded_rgba(obj_img, full_human)
    assert info1["inpainted_pixels"] == 0
    assert np.all(np.asarray(out1)[..., 3] == 0)


def test_inpaint_occluded_rgba_ns_method_and_invalid_method():
    from utils.image_to_3d import inpaint_occluded_rgba

    arr = np.zeros((60, 60, 4), dtype=np.uint8)
    arr[10:50, 10:50] = (200, 100, 50, 255)
    rgba = Image.fromarray(arr, "RGBA")
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[25:35, 25:35] = 255
    mask_img = Image.fromarray(mask, "L")

    out_ns, info_ns = inpaint_occluded_rgba(rgba, mask_img, method="ns")
    assert info_ns["method"] == "ns"
    assert info_ns["inpainted_pixels"] > 0
    assert np.asarray(out_ns)[30, 30, 3] == 255

    with pytest.raises(ValueError, match="Unsupported"):
        inpaint_occluded_rgba(rgba, mask_img, method="invalid")
