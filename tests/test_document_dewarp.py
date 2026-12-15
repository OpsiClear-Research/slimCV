"""Tests for document deskew, quad rectification, and curved page dewarp."""
import inspect
import numpy as np
import pytest
import slimcv


def _make_skewed_text_block(
    h: int,
    w: int,
    angle_deg: float,
    dtype=np.uint8,
    channels: int | None = None,
    dark_on_light: bool = True,
) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)
    dx = xx - cx
    dy = yy - cy
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    # Inverse rotation for +angle_deg clockwise skew (dy/dx = +tan(angle))
    u = dx * c + dy * s
    v = -dx * s + dy * c

    inside = (np.abs(u) < 0.36 * w) & (np.abs(v) < 0.36 * h)
    lines = (np.mod(v + 500.0, 22.0) < 5.0) & (np.mod(u + 500.0, 28.0) < 21.0)
    mask = inside & lines

    if np.issubdtype(dtype, np.integer):
        bg, fg = (255.0, 10.0) if dark_on_light else (0.0, 245.0)
    else:
        bg, fg = (1.0, 0.05) if dark_on_light else (0.0, 0.95)

    gray = np.where(mask, fg, bg)
    if channels is None:
        return gray.astype(dtype)
    rgb = np.stack([gray, gray * 0.95, gray * 0.9], axis=-1)
    return rgb.astype(dtype)


def _point_in_quad(x: np.ndarray, y: np.ndarray, quad: np.ndarray) -> np.ndarray:
    inside = np.ones(x.shape, dtype=bool)
    signs = []
    for i in range(4):
        ax, ay = quad[i]
        bx, by = quad[(i + 1) % 4]
        cr = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        signs.append(cr)
    pos = np.all(np.stack([s >= 0 for s in signs], axis=0), axis=0)
    neg = np.all(np.stack([s <= 0 for s in signs], axis=0), axis=0)
    return inside & (pos | neg)


def test_signatures_exposed():
    for name in (
        "estimate_skew_angle",
        "deskew_document",
        "detect_document_quad",
        "warp_document_quad",
        "dewarp_page",
    ):
        fn = getattr(slimcv.transform, name)
        sig = inspect.signature(fn)
        assert len(sig.parameters) >= 2


@pytest.mark.parametrize("angle_deg", [-11.6, -4.3, 0.0, 6.85, 13.4])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
@pytest.mark.parametrize("channels", [None, 3])
def test_estimate_skew_and_deskew_accuracy(angle_deg, dtype, channels):
    img = _make_skewed_text_block(240, 320, angle_deg, dtype=dtype, channels=channels)
    est = slimcv.transform.estimate_skew_angle(img, max_angle=45.0, coarse_step=1.0, fine_step=0.1)
    assert isinstance(est, float)
    assert abs(est - angle_deg) < 0.1

    cval = 255.0 if dtype == np.uint8 else 1.0
    deskewed = slimcv.transform.deskew_document(img, border_mode="constant", cval=cval)
    assert deskewed.shape == img.shape
    assert deskewed.dtype == img.dtype

    residual = slimcv.transform.estimate_skew_angle(deskewed)
    assert abs(residual) < 0.15

    # Explicit angle consistency
    deskewed_explicit = slimcv.transform.deskew_document(img, angle=angle_deg, cval=cval)
    residual_explicit = slimcv.transform.estimate_skew_angle(deskewed_explicit)
    assert abs(residual_explicit) < 0.15


def test_estimate_skew_bright_on_dark_and_blank():
    img = _make_skewed_text_block(220, 300, -7.2, dtype=np.uint8, dark_on_light=False)
    est = slimcv.transform.estimate_skew_angle(img)
    assert abs(est - (-7.2)) < 0.1

    blank = np.full((64, 64), 128, dtype=np.uint8)
    assert slimcv.transform.estimate_skew_angle(blank) == 0.0


@pytest.mark.parametrize("bright_page", [True, False])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_detect_and_warp_document_quad(bright_page, dtype):
    h, w = 240, 320
    gt_quad = np.array(
        [[48.0, 32.0], [268.0, 44.0], [288.0, 206.0], [34.0, 194.0]],
        dtype=np.float64,
    )
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    in_page = _point_in_quad(xx, yy, gt_quad)

    if dtype == np.uint8:
        bg_val, page_val, line_val = (20.0, 240.0, 30.0) if bright_page else (240.0, 20.0, 225.0)
    else:
        bg_val, page_val, line_val = (0.05, 0.95, 0.1) if bright_page else (0.95, 0.05, 0.9)

    img_f = np.where(in_page, page_val, bg_val)
    # Add interior horizontal bars inside the document
    for r0 in range(80, 165, 20):
        img_f[r0 : r0 + 3, 95:225] = line_val
    img = img_f.astype(dtype)

    detected = slimcv.transform.detect_document_quad(img, min_area_ratio=0.1)
    assert detected.shape == (4, 2)
    assert detected.dtype == np.float64
    corner_errs = np.linalg.norm(detected - gt_quad, axis=1)
    assert np.max(corner_errs) < 3.5

    rectified = slimcv.transform.warp_document_quad(img, detected, order=1)
    assert rectified.dtype == img.dtype
    assert rectified.ndim == 2
    assert rectified.shape[0] > 140 and rectified.shape[1] > 200

    # Explicit output_shape and RGB preservation
    rgb = np.stack([img, img, img], axis=-1)
    rect_rgb = slimcv.transform.warp_document_quad(
        rgb, detected, output_shape=(160, 240), order="linear", border_mode="nearest"
    )
    assert rect_rgb.shape == (160, 240, 3)
    assert rect_rgb.dtype == rgb.dtype
    if bright_page:
        assert np.mean(rect_rgb[5:15, 5:15]) > (200.0 if dtype == np.uint8 else 0.8)
    else:
        assert np.mean(rect_rgb[5:15, 5:15]) < (60.0 if dtype == np.uint8 else 0.25)


def test_dewarp_page_sinusoidal_collinearity():
    h, w = 200, 320
    y0s = [40.0, 80.0, 120.0, 160.0]
    amp = 14.0

    img = np.full((h, w), 255, dtype=np.uint8)
    baselines = []
    xs_curve = np.linspace(20.0, w - 20.0, 41)
    for y0 in y0s:
        ys_curve = y0 + amp * np.sin(2.0 * np.pi * xs_curve / w)
        baselines.append(np.column_stack([xs_curve, ys_curve]))
        for x in range(20, w - 20):
            yc = int(round(y0 + amp * np.sin(2.0 * np.pi * x / w)))
            img[max(0, yc - 1) : min(h, yc + 2), x] = 0

    def max_line_y_std(out_img: np.ndarray) -> float:
        worst = 0.0
        for y0 in y0s:
            r0 = max(0, int(y0) - 10)
            r1 = min(h, int(y0) + 11)
            ys = []
            for x in range(40, w - 40):
                col = 255.0 - out_img[r0:r1, x].astype(np.float64)
                mask = col > 64.0
                if np.any(mask):
                    rows = np.arange(r0, r1, dtype=np.float64)[mask]
                    ys.append(float(np.sum(rows * col[mask]) / np.sum(col[mask])))
            assert len(ys) > 100
            worst = max(worst, float(np.std(ys)))
        return worst

    # Explicit baselines
    out_explicit = slimcv.transform.dewarp_page(
        img, baselines=baselines, num_cols=16, num_rows=16, cval=255.0
    )
    assert out_explicit.shape == img.shape
    assert out_explicit.dtype == img.dtype
    assert max_line_y_std(out_explicit) < 0.75

    # Auto-detected baselines (baselines=None) on RGB float32
    rgb_f32 = np.stack([img, img, img], axis=-1).astype(np.float32) / 255.0
    out_auto = slimcv.transform.dewarp_page(
        rgb_f32, baselines=None, num_cols=16, num_rows=16, cval=1.0
    )
    assert out_auto.shape == rgb_f32.shape
    assert out_auto.dtype == np.float32
    out_u8 = np.clip(np.round(out_auto[..., 0] * 255.0), 0, 255).astype(np.uint8)
    assert max_line_y_std(out_u8) < 1.25


def test_document_dewarp_error_handling():
    img = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        slimcv.transform.estimate_skew_angle(img, max_angle=100.0)
    with pytest.raises(ValueError):
        slimcv.transform.estimate_skew_angle(img, coarse_step=0.0)
    with pytest.raises(ValueError):
        slimcv.transform.deskew_document(img, border_mode="invalid_mode")
    with pytest.raises(RuntimeError):
        slimcv.transform.detect_document_quad(img, min_area_ratio=0.1)
    with pytest.raises(ValueError):
        slimcv.transform.detect_document_quad(img, min_area_ratio=0.0)
    with pytest.raises(ValueError):
        bad_quad = np.array([[0, 0], [10, 0], [20, 0], [30, 0]], dtype=np.float64)
        slimcv.transform.warp_document_quad(img, bad_quad)
    with pytest.raises(ValueError):
        slimcv.transform.dewarp_page(img, num_cols=1)
    with pytest.raises(ValueError):
        slimcv.transform.dewarp_page(img, baselines=[])
