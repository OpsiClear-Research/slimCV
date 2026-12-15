"""Tests for slimcv.vision3d analytical differentiable 3D Gaussian Splatting."""

import inspect
import numpy as np
import pytest
import slimcv


def _make_viewmat(yaw: float = 0.25, pitch: float = -0.18, tx: float = 0.15, ty: float = -0.1, tz: float = 3.2):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    r_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    vm = np.eye(4, dtype=np.float64)
    vm[:3, :3] = r_y @ r_x
    vm[:3, 3] = [tx, ty, tz]
    return vm


def test_exports_and_signatures():
    v3d = slimcv.vision3d
    for name in ("rasterize_gaussians_3d", "rasterize_gaussians_3d_backward"):
        assert hasattr(v3d, name), f"Missing vision3d.{name}"

    sig_fwd = inspect.signature(v3d.rasterize_gaussians_3d)
    assert list(sig_fwd.parameters.keys()) == [
        "means",
        "scales",
        "quats",
        "opacities",
        "colors",
        "viewmat",
        "K",
        "height",
        "width",
        "bg_color",
        "near_plane",
        "eps2d",
    ]
    assert sig_fwd.parameters["bg_color"].default == (0.0, 0.0, 0.0)
    assert sig_fwd.parameters["near_plane"].default == pytest.approx(0.05)
    assert sig_fwd.parameters["eps2d"].default == pytest.approx(0.3)

    sig_bwd = inspect.signature(v3d.rasterize_gaussians_3d_backward)
    assert list(sig_bwd.parameters.keys()) == [
        "means",
        "scales",
        "quats",
        "opacities",
        "colors",
        "viewmat",
        "K",
        "height",
        "width",
        "d_image",
        "d_depth",
        "d_alpha",
        "bg_color",
        "near_plane",
        "eps2d",
    ]
    assert sig_bwd.parameters["d_depth"].default is None
    assert sig_bwd.parameters["d_alpha"].default is None
    assert sig_bwd.parameters["bg_color"].default == (0.0, 0.0, 0.0)
    assert sig_bwd.parameters["near_plane"].default == pytest.approx(0.05)
    assert sig_bwd.parameters["eps2d"].default == pytest.approx(0.3)


def test_empty_and_culling():
    v3d = slimcv.vision3d
    vm = np.eye(4, dtype=np.float64)
    K = np.array([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    bg = (0.1, 0.2, 0.3)

    img, depth, alpha, radii = v3d.rasterize_gaussians_3d(
        np.zeros((0, 3)),
        np.zeros((0, 3)),
        np.zeros((0, 4)),
        np.zeros((0,)),
        np.zeros((0, 3)),
        vm,
        K,
        32,
        32,
        bg_color=bg,
    )
    assert img.shape == (32, 32, 3) and img.dtype == np.float64
    assert depth.shape == (32, 32) and depth.dtype == np.float64
    assert alpha.shape == (32, 32) and alpha.dtype == np.float64
    assert radii.shape == (0,) and radii.dtype == np.int64
    assert np.allclose(img, np.array(bg)[None, None, :])
    assert np.all(depth == 0.0) and np.all(alpha == 0.0)

    # Behind near plane + off-screen
    means = np.array([[0.0, 0.0, -1.0], [200.0, 200.0, 2.0]], dtype=np.float32)
    scales = np.full((2, 3), 0.2, dtype=np.float32)
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32)
    opacities = np.array([0.8, 0.8], dtype=np.float32)
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    img2, depth2, alpha2, radii2 = v3d.rasterize_gaussians_3d(
        means, scales, quats, opacities, colors, vm, K, 32, 32, bg_color=bg
    )
    assert np.array_equal(radii2, np.array([0, 0], dtype=np.int64))
    assert np.allclose(img2, np.array(bg)[None, None, :])
    assert np.all(depth2 == 0.0) and np.all(alpha2 == 0.0)


def test_forward_compositing_and_anisotropy():
    v3d = slimcv.vision3d
    vm = np.eye(4, dtype=np.float64)
    K = np.array([[60.0, 0.0, 16.0], [0.0, 60.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    bg = np.array([0.1, 0.2, 0.3], dtype=np.float64)

    # Back Gaussian first, front Gaussian second to verify depth sorting.
    means = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    scales = np.array([[0.3, 0.3, 0.3], [0.4, 0.1, 0.2]], dtype=np.float64)
    quats = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    opacities = np.array([0.7, 0.5], dtype=np.float64)
    colors = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)

    img, depth, alpha, radii = v3d.rasterize_gaussians_3d(
        means, scales, quats, opacities, colors, vm, K, 33, 33, bg_color=bg
    )
    assert np.all(radii > 0)

    exp_c = 0.5 * np.array([1.0, 0.0, 0.0]) + 0.5 * 0.7 * np.array([0.0, 0.0, 1.0]) + 0.5 * 0.3 * bg
    exp_d = 0.5 * 2.0 + 0.5 * 0.7 * 4.0
    exp_a = 1.0 - 0.5 * 0.3

    assert np.allclose(img[16, 16], exp_c, atol=1e-12)
    assert depth[16, 16] == pytest.approx(exp_d, abs=1e-12)
    assert alpha[16, 16] == pytest.approx(exp_a, abs=1e-12)
    assert alpha[16, 22] > alpha[22, 16]


def test_finite_difference_gradient_parity():
    v3d = slimcv.vision3d
    rng = np.random.default_rng(42)

    H, W = 32, 40
    vm = _make_viewmat()
    K = np.array([[48.0, 0.0, 19.3], [0.0, 52.0, 15.7], [0.0, 0.0, 1.0]], dtype=np.float64)
    bg = (0.12, 0.24, 0.36)

    # Overlapping rotated anisotropic Gaussians with non-unit quaternions.
    means = np.array(
        [
            [-0.18, 0.14, 0.10],
            [-0.05, -0.10, -0.35],
            [0.22, 0.08, 0.45],
            [1.35, -0.30, -0.15],
        ],
        dtype=np.float64,
    )
    scales = np.array(
        [
            [0.38, 0.16, 0.24],
            [0.25, 0.42, 0.18],
            [0.30, 0.22, 0.45],
            [0.45, 0.28, 0.35],
        ],
        dtype=np.float64,
    )
    quats = np.array(
        [
            [1.40, 0.35, -0.52, 0.27],
            [0.85, -0.40, 0.25, 0.65],
            [1.10, 0.60, 0.15, -0.45],
            [0.90, -0.25, 0.50, 0.30],
        ],
        dtype=np.float64,
    )
    opacities = np.array([0.62, 0.48, 0.73, 0.55], dtype=np.float64)
    colors = np.array(
        [
            [0.85, 0.25, 0.15],
            [0.20, 0.75, 0.40],
            [0.15, 0.35, 0.90],
            [0.70, 0.65, 0.20],
        ],
        dtype=np.float64,
    )

    d_image = rng.normal(0.0, 0.5, size=(H, W, 3))
    d_depth = rng.normal(0.0, 0.4, size=(H, W))
    d_alpha = rng.normal(0.0, 0.5, size=(H, W))

    d_means, d_scales, d_quats, d_opacities, d_colors = v3d.rasterize_gaussians_3d_backward(
        means,
        scales,
        quats,
        opacities,
        colors,
        vm,
        K,
        H,
        W,
        d_image,
        d_depth=d_depth,
        d_alpha=d_alpha,
        bg_color=bg,
        near_plane=0.05,
        eps2d=0.3,
    )

    for g_arr, expected_shape in (
        (d_means, means.shape),
        (d_scales, scales.shape),
        (d_quats, quats.shape),
        (d_opacities, opacities.shape),
        (d_colors, colors.shape),
    ):
        assert g_arr.dtype == np.float64
        assert g_arr.shape == expected_shape
        assert np.all(np.isfinite(g_arr))

    def eval_loss():
        im, dp, al, _ = v3d.rasterize_gaussians_3d(
            means, scales, quats, opacities, colors, vm, K, H, W, bg_color=bg, near_plane=0.05, eps2d=0.3
        )
        return float(np.sum(im * d_image) + np.sum(dp * d_depth) + np.sum(al * d_alpha))

    eps = 1e-6
    for name, arr, grad in (
        ("d_means", means, d_means),
        ("d_scales", scales, d_scales),
        ("d_quats", quats, d_quats),
        ("d_opacities", opacities, d_opacities),
        ("d_colors", colors, d_colors),
    ):
        flat = arr.reshape(-1)
        g_flat = grad.reshape(-1)
        for idx in range(flat.size):
            orig = flat[idx]
            flat[idx] = orig + eps
            lp = eval_loss()
            flat[idx] = orig - eps
            lm = eval_loss()
            flat[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            np.testing.assert_allclose(g_flat[idx], fd, rtol=1e-4, atol=1e-5, err_msg=f"{name}[{idx}]")

    # Also test depth-only and alpha-only backward paths separately.
    b_d = v3d.rasterize_gaussians_3d_backward(
        means, scales, quats, opacities, colors, vm, K, H, W,
        np.zeros((H, W, 3)), d_depth=d_depth, d_alpha=None, bg_color=bg
    )
    assert np.all(b_d[4] == 0.0)
    assert np.max(np.abs(b_d[0])) > 1e-4

    b_a = v3d.rasterize_gaussians_3d_backward(
        means, scales, quats, opacities, colors, vm, K, H, W,
        np.zeros((H, W, 3)), d_depth=None, d_alpha=d_alpha, bg_color=bg
    )
    assert np.all(b_a[4] == 0.0)
    assert np.max(np.abs(b_a[0])) > 1e-4


def test_validation():
    v3d = slimcv.vision3d
    vm = np.eye(4, dtype=np.float64)
    K = np.array([[40.0, 0.0, 8.0], [0.0, 40.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    means = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
    scales = np.array([[0.2, 0.2, 0.2]], dtype=np.float64)
    quats = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    opacities = np.array([0.5], dtype=np.float64)
    colors = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)

    with pytest.raises(ValueError):
        v3d.rasterize_gaussians_3d(means, scales, quats, opacities, colors, vm, K, 0, 16)
    with pytest.raises(ValueError):
        v3d.rasterize_gaussians_3d(means, np.zeros_like(scales), quats, opacities, colors, vm, K, 16, 16)
    with pytest.raises(ValueError):
        v3d.rasterize_gaussians_3d(means, scales, np.zeros_like(quats), opacities, colors, vm, K, 16, 16)
    with pytest.raises(ValueError):
        v3d.rasterize_gaussians_3d(means, scales, quats, opacities.reshape(1, 1), colors, vm, K, 16, 16)
    with pytest.raises(ValueError):
        v3d.rasterize_gaussians_3d(means, scales, quats, opacities, colors, vm, K, 16, 16, near_plane=-0.1)
    with pytest.raises(TypeError):
        v3d.rasterize_gaussians_3d(means.astype(np.complex128), scales, quats, opacities, colors, vm, K, 16, 16)
