"""Tests for MOT tracking and video stabilization / flow warping APIs in slimcv.tracking."""
import inspect
import numpy as np
import pytest

import slimcv.tracking as tr
import slimcv.registration as reg


def _eval_texture(x, y):
    return (
        0.5
        + 0.22 * np.sin(0.17 * x) * np.cos(0.15 * y)
        + 0.16 * np.cos(0.29 * x + 0.21 * y)
        + 0.10 * np.sin(0.37 * x - 0.31 * y)
    )


def _make_jitter_sequence(t_count=16, h=96, w=96, rgb=False, seed=42):
    rng = np.random.default_rng(seed)
    dx = np.zeros(t_count, dtype=np.float64)
    dy = np.zeros(t_count, dtype=np.float64)
    theta = np.zeros(t_count, dtype=np.float64)
    dx[1:] = rng.uniform(-3.5, 3.5, size=t_count - 1)
    dy[1:] = rng.uniform(-3.5, 3.5, size=t_count - 1)
    theta[1:] = rng.uniform(-0.025, 0.025, size=t_count - 1)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    frames = []
    for t in range(t_count):
        ct, st = np.cos(theta[t]), np.sin(theta[t])
        rx = xx - dx[t] - cx
        ry = yy - dy[t] - cy
        sx = ct * rx + st * ry + cx
        sy = -st * rx + ct * ry + cy
        gray = _eval_texture(sx, sy)
        if rgb:
            f = np.stack([gray, 0.85 * gray, 0.7 * gray], axis=-1)
            frames.append(np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8))
        else:
            frames.append(gray.astype(np.float32))
    return np.stack(frames, axis=0), dx, dy, theta


def test_exports_and_signatures():
    for name in (
        "MultiObjectTracker",
        "estimate_camera_trajectory",
        "smooth_camera_trajectory",
        "stabilize_frame_sequence",
        "warp_flow",
        "interpolate_frame_flow",
    ):
        assert hasattr(tr, name)
        assert name in tr.__all__

    sig_est = inspect.signature(tr.estimate_camera_trajectory)
    assert list(sig_est.parameters.keys()) == ["frames", "motion_model", "max_corners", "ransac_thresh"]
    sig_sm = inspect.signature(tr.smooth_camera_trajectory)
    assert list(sig_sm.parameters.keys()) == ["transforms", "radius", "mode", "sigma"]
    sig_stab = inspect.signature(tr.stabilize_frame_sequence)
    assert list(sig_stab.parameters.keys()) == ["frames", "radius", "motion_model", "border_mode", "crop_ratio"]
    sig_warp = inspect.signature(tr.warp_flow)
    assert list(sig_warp.parameters.keys()) == ["image", "flow", "border_mode", "cval"]
    sig_interp = inspect.signature(tr.interpolate_frame_flow)
    assert list(sig_interp.parameters.keys()) == ["frame0", "frame1", "flow01", "flow10", "t"]


def test_mot_crossing_occlusion_and_bytetrack_recovery():
    tracker = tr.MultiObjectTracker(
        max_age=10,
        min_hits=2,
        iou_threshold=0.25,
        high_thresh=0.5,
        low_thresh=0.1,
        appearance_weight=0.0,
        gate_mahalanobis=9.488,
    )
    assert tracker.frame_count == 0
    assert tracker.next_id == 1
    assert tracker.max_age == 10
    assert tracker.min_hits == 2

    id_a = None
    id_b = None
    w, h = 30.0, 40.0

    for t in range(20):
        cx_a = 40.0 + 6.0 * t
        cx_b = 160.0 - 6.0 * t
        cy = 60.0
        dets = [[cx_a - w / 2, cy - h / 2, cx_a + w / 2, cy + h / 2]]
        scores = [0.9]
        # Occlude B at crossing frames t=9,10, then drop B to low-confidence ByteTrack band t=11..13
        if t not in (9, 10):
            dets.append([cx_b - w / 2, cy - h / 2, cx_b + w / 2, cy + h / 2])
            scores.append(0.25 if 11 <= t <= 13 else 0.92)

        out = tracker.update(np.array(dets, dtype=np.float64), scores=np.array(scores, dtype=np.float64))
        assert out.dtype == np.float64
        assert out.ndim == 2 and out.shape[1] == 6

        if t == 1:
            assert out.shape[0] == 2
            for row in out:
                cx = 0.5 * (row[0] + row[2])
                if abs(cx - cx_a) < 10.0:
                    id_a = int(row[4])
                elif abs(cx - cx_b) < 10.0:
                    id_b = int(row[4])
            assert id_a is not None and id_b is not None and id_a != id_b
        elif t >= 11:
            assert out.shape[0] == 2
            seen = {}
            for row in out:
                cx = 0.5 * (row[0] + row[2])
                if abs(cx - cx_a) < abs(cx - cx_b) and abs(cx - cx_a) < 12.0:
                    seen["a"] = int(row[4])
                elif abs(cx - cx_b) < 12.0:
                    seen["b"] = int(row[4])
            assert seen == {"a": id_a, "b": id_b}

    assert tracker.frame_count == 20
    active = tracker.active_tracks()
    assert active.shape == (2, 6)

    tracker.reset()
    assert tracker.frame_count == 0
    assert tracker.next_id == 1
    assert tracker.active_tracks().shape == (0, 6)


def test_mot_appearance_class_ids_and_validation():
    tracker = tr.MultiObjectTracker(max_age=3, min_hits=1, iou_threshold=0.1, appearance_weight=2.0, gate_mahalanobis=25.0)
    dets0 = np.array([[10, 10, 50, 50], [15, 10, 55, 50]], dtype=np.float64)
    emb0 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    cls0 = np.array([1, 2], dtype=np.int64)
    r0 = tracker.update(dets0, embeddings=emb0, class_ids=cls0)
    assert r0.shape == (2, 6)

    # Swap order in detections; appearance + class_ids should keep IDs bound to right objects
    dets1 = np.array([[15, 10, 55, 50], [10, 10, 50, 50]], dtype=np.float64)
    emb1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    cls1 = np.array([2, 1], dtype=np.int64)
    r1 = tracker.update(dets1, embeddings=emb1, class_ids=cls1)
    assert r1.shape == (2, 6)
    np.testing.assert_allclose(r1[:, 4], r0[:, 4])

    # Empty detections
    r_empty = tracker.update(np.zeros((0, 4), dtype=np.float64))
    assert r_empty.shape == (0, 6)

    with pytest.raises(ValueError):
        tr.MultiObjectTracker(max_age=-1)
    with pytest.raises(ValueError):
        tr.MultiObjectTracker(min_hits=0)
    with pytest.raises(ValueError):
        tr.MultiObjectTracker(high_thresh=0.2, low_thresh=0.4)
    with pytest.raises(ValueError):
        tracker.update(np.zeros((2, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        tracker.update(np.array([[20, 10, 10, 50]], dtype=np.float64))


@pytest.mark.parametrize("motion_model", ["translation", "rigid", "affine", "homography"])
def test_estimate_camera_trajectory_models(motion_model):
    frames, dx, dy, _ = _make_jitter_sequence(t_count=6, h=80, w=80, rgb=False, seed=11)
    traj = tr.estimate_camera_trajectory(frames, motion_model=motion_model, max_corners=250, ransac_thresh=2.5)
    assert traj.shape == (6, 3, 3)
    assert traj.dtype == np.float64
    np.testing.assert_allclose(traj[0], np.eye(3), atol=1e-12)

    cx, cy = 39.5, 39.5
    for t in range(1, 6):
        p = traj[t] @ np.array([cx, cy, 1.0])
        p /= p[2]
        assert abs((p[0] - cx) - dx[t]) < 0.6
        assert abs((p[1] - cy) - dy[t]) < 0.6

    # Also accepts list of frames
    traj_list = tr.estimate_camera_trajectory(list(frames), motion_model=motion_model, max_corners=250, ransac_thresh=2.5)
    np.testing.assert_allclose(traj_list, traj, atol=1e-12)


def test_smooth_camera_trajectory_modes_and_angle_wrap():
    t_count = 25
    angles = np.pi - 0.15 + 0.03 * np.arange(t_count)
    # Add small high-frequency jitter
    angles_jit = angles + 0.1 * ((-1.0) ** np.arange(t_count))
    transforms = np.zeros((t_count, 3, 3), dtype=np.float64)
    for t in range(t_count):
        c, s = np.cos(angles_jit[t]), np.sin(angles_jit[t])
        transforms[t] = [[c, -s, 5.0 + 0.5 * ((-1) ** t)], [s, c, -3.0], [0.0, 0.0, 1.0]]

    sm_gauss = tr.smooth_camera_trajectory(transforms, radius=5, mode="gaussian")
    sm_box = tr.smooth_camera_trajectory(transforms, radius=5, mode="box")
    sm_zero = tr.smooth_camera_trajectory(transforms, radius=0)
    assert sm_gauss.shape == transforms.shape
    assert sm_box.shape == transforms.shape
    np.testing.assert_allclose(sm_zero, transforms, atol=1e-12)

    # Verify smoothed rotation matrices remain orthonormal with det=+1 and reduced translation jitter
    for t in range(t_count):
        R = sm_gauss[t, :2, :2]
        np.testing.assert_allclose(R.T @ R, np.eye(2), atol=1e-10)
        assert abs(np.linalg.det(R) - 1.0) < 1e-10
    assert np.var(sm_gauss[:, 0, 2]) < 0.2 * np.var(transforms[:, 0, 2])
    assert np.var(sm_box[:, 0, 2]) < 0.2 * np.var(transforms[:, 0, 2])

    with pytest.raises(ValueError):
        tr.smooth_camera_trajectory(transforms, radius=-1)
    with pytest.raises(ValueError):
        tr.smooth_camera_trajectory(transforms, mode="invalid")


@pytest.mark.parametrize("mode", ["gaussian", "box"])
@pytest.mark.parametrize("projective", [False, True])
def test_smooth_camera_trajectory_repeated_reflections(mode, projective):
    t = np.arange(7, dtype=np.float64)
    log_zoom = 0.08 * t - 0.2
    params = np.zeros((8, t.size))
    params[:5] = [t**2, -t, 2.8 + 2.2 * t, log_zoom, log_zoom]
    if projective:
        # A single general transform must retain shear, unequal scales and perspective.
        params[4:, -1] = [-0.13, 0.15, 0.002, -0.003]

    def matrices(values):
        x, y, angle, log_sx, log_sy, shear, h20, h21 = values
        c, s = np.cos(angle), np.sin(angle)
        sx, sy = np.exp(log_sx), np.exp(log_sy)
        return np.stack((c * sx, c * shear - s * sy, x,
                         s * sx, s * shear + c * sy, y,
                         h20, h21, np.ones_like(x)), axis=-1).reshape(-1, 3, 3)

    poses = matrices(params) * np.where(t % 2 == 0, 2.0, -3.0)[:, None, None]
    radius, sigma = 14, 5.0
    if mode == "gaussian":
        weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    else:
        weights = np.ones(2 * radius + 1)
    weights /= weights.sum()
    expected = matrices([np.convolve(np.pad(row, radius, mode="reflect"), weights, "valid")
                         for row in params])
    actual = tr.smooth_camera_trajectory(poses, radius=radius, mode=mode, sigma=sigma)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("rgb", [False, True])
def test_stabilize_frame_sequence_reduces_mse(rgb):
    frames, _, _, _ = _make_jitter_sequence(t_count=15, h=96, w=96, rgb=rgb, seed=19)
    stab = tr.stabilize_frame_sequence(frames, radius=7, motion_model="affine", border_mode="reflect", crop_ratio=0.0)
    assert stab.shape == frames.shape
    assert stab.dtype == frames.dtype

    sl = slice(14, -14)
    raw_f = frames.astype(np.float64)
    stab_f = stab.astype(np.float64)
    raw_mse = float(np.mean((raw_f[1:, sl, sl] - raw_f[0:1, sl, sl]) ** 2))
    stab_mse = float(np.mean((stab_f[1:, sl, sl] - stab_f[0:1, sl, sl]) ** 2))
    assert stab_mse < 0.08 * raw_mse

    # With crop_ratio > 0
    stab_crop = tr.stabilize_frame_sequence(frames, radius=7, crop_ratio=0.1)
    assert stab_crop.shape == frames.shape


def test_warp_flow_formats_and_interpolation():
    h, w = 80, 80
    dx, dy = 2.75, -1.6
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    f0 = _eval_texture(xx, yy).astype(np.float32)
    f1 = _eval_texture(xx - dx, yy - dy).astype(np.float32)
    f_mid_gt = _eval_texture(xx - 0.5 * dx, yy - 0.5 * dy).astype(np.float32)
    f_qtr_gt = _eval_texture(xx - 0.25 * dx, yy - 0.25 * dy).astype(np.float32)

    flow_chw = np.zeros((2, h, w), dtype=np.float32)
    flow_chw[0] = dy
    flow_chw[1] = dx
    flow_hwc = np.moveaxis(flow_chw, 0, -1)

    warped_chw = tr.warp_flow(f1, flow_chw, border_mode="nearest")
    warped_hwc = tr.warp_flow(f1, flow_hwc, border_mode="nearest")
    assert warped_chw.shape == f1.shape and warped_chw.dtype == f1.dtype
    np.testing.assert_allclose(warped_chw, warped_hwc, atol=1e-6)
    assert float(np.mean(np.abs(warped_chw[8:-8, 8:-8] - f0[8:-8, 8:-8]))) < 0.01

    # Border constant cval
    warped_const = tr.warp_flow(np.ones((16, 16), dtype=np.float32), np.full((2, 16, 16), 20.0), border_mode="constant", cval=-3.0)
    np.testing.assert_allclose(warped_const, -3.0, atol=1e-6)

    # Frame interpolation with automatic DIS flow
    mid_auto = tr.interpolate_frame_flow(f0, f1, t=0.5)
    qtr_auto = tr.interpolate_frame_flow(f0, f1, t=0.25)
    assert mid_auto.shape == f0.shape and mid_auto.dtype == f0.dtype
    np.testing.assert_allclose(tr.interpolate_frame_flow(f0, f1, t=0.0), f0, atol=1e-6)
    np.testing.assert_allclose(tr.interpolate_frame_flow(f0, f1, t=1.0), f1, atol=1e-6)

    mae_mid = float(np.mean(np.abs(mid_auto[12:-12, 12:-12] - f_mid_gt[12:-12, 12:-12])))
    mae_qtr = float(np.mean(np.abs(qtr_auto[12:-12, 12:-12] - f_qtr_gt[12:-12, 12:-12])))
    mae_blend = float(np.mean(np.abs(0.5 * (f0 + f1)[12:-12, 12:-12] - f_mid_gt[12:-12, 12:-12])))
    assert mae_mid < 0.2 * mae_blend
    assert mae_qtr < 0.25 * mae_blend

    # Explicit bidirectional flows in (H, W, 2) + occlusion-aware moving square
    f01 = reg.optical_flow_dis(f0, f1)
    f10 = reg.optical_flow_dis(f1, f0)
    mid_exp = tr.interpolate_frame_flow(f0, f1, flow01=np.moveaxis(f01, 0, -1), flow10=np.moveaxis(f10, 0, -1), t=0.5)
    np.testing.assert_allclose(mid_exp, mid_auto, atol=1e-5)

    with pytest.raises(ValueError):
        tr.interpolate_frame_flow(f0, f1, t=-0.1)
    with pytest.raises(ValueError):
        tr.interpolate_frame_flow(f0, f1[:-1], t=0.5)
    with pytest.raises(ValueError):
        tr.warp_flow(f0, np.zeros((3, h, w), dtype=np.float32))
