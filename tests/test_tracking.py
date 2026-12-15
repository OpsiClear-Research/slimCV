import numpy as np
import pytest
import scipy.optimize as sp_opt

import slimcv


def test_kalman_filter_riccati_and_views():
    kf = slimcv.tracking.KalmanFilter(2, 1)
    assert kf.dim_x == 2
    assert kf.dim_z == 1

    # Verify in-place mutation on writable property views
    kf.F[0, 1] = 1.0
    kf.H[0, 0] = 1.0
    kf.Q[:] = np.eye(2) * 0.01
    kf.R[:] = [[1.0]]
    kf.P[:] = np.eye(2) * 100.0
    kf.x[:] = [0.0, 0.0]

    for t in range(1, 201):
        x_pred = kf.predict()
        assert x_pred.shape == (2,)
        x_post = kf.update([2.0 + 0.5 * t])
        assert x_post.shape == (2,)

    np.testing.assert_allclose(kf.x, [2.0 + 0.5 * 200, 0.5], atol=0.15)
    np.testing.assert_allclose(kf.P, kf.P.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(kf.P)
    assert np.all(eigvals > 0.0)

    # DARE steady-state identity
    P_pred = kf.F @ kf.P @ kf.F.T + kf.Q
    S = kf.H @ P_pred @ kf.H.T + kf.R
    K = P_pred @ kf.H.T @ np.linalg.inv(S)
    P_dare = (np.eye(2) - K @ kf.H) @ P_pred
    np.testing.assert_allclose(kf.P, P_dare, atol=1e-10)


def test_extended_kalman_filter_arrays_and_callbacks():
    dt = 0.1
    F = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    def hx(x):
        r = np.hypot(x[0], x[1])
        return np.array([r, np.arctan2(x[1], x[0])])

    def H_jac(x):
        px, py = x[0], x[1]
        r2 = px * px + py * py
        r = np.sqrt(r2)
        return np.array([[px / r, py / r, 0.0, 0.0], [-py / r2, px / r2, 0.0, 0.0]])

    ekf_arr = slimcv.tracking.ExtendedKalmanFilter(4, 2)
    ekf_cb = slimcv.tracking.ExtendedKalmanFilter(4, 2)
    for ekf in (ekf_arr, ekf_cb):
        ekf.x[:] = [10.0, 5.0, 1.0, -0.5]
        ekf.P[:] = np.diag([2.0, 2.0, 1.0, 1.0])
        ekf.Q[:] = np.eye(4) * 1e-3
        ekf.R[:] = np.diag([0.02, 0.002])

    tx, ty, tvx, tvy = 10.5, 4.5, 1.2, -0.3
    for _ in range(80):
        tx += tvx * dt
        ty += tvy * dt
        z = np.array([np.hypot(tx, ty), np.arctan2(ty, tx)])

        ekf_arr.predict(F @ ekf_arr.x, F)
        ekf_arr.update(z, hx(ekf_arr.x), H_jac(ekf_arr.x))

        ekf_cb.predict(lambda x: F @ x, F)
        ekf_cb.update(z, hx, H_jac)

    np.testing.assert_allclose(ekf_arr.x, [tx, ty, tvx, tvy], atol=0.05)
    np.testing.assert_allclose(ekf_cb.x, ekf_arr.x, atol=1e-12)
    np.testing.assert_allclose(ekf_cb.P, ekf_arr.P, atol=1e-12)


def test_unscented_kalman_filter_linear_parity_and_nonlinear():
    kf = slimcv.tracking.KalmanFilter(2, 1)
    ukf = slimcv.tracking.UnscentedKalmanFilter(2, 1, alpha=0.5, beta=2.0, kappa=0.0)

    F = np.array([[1.0, 0.5], [0.0, 1.0]])
    H = np.array([[1.0, 0.2]])
    kf.F[:] = F
    kf.H[:] = H
    kf.Q[:] = np.eye(2) * 0.05
    kf.R[:] = [[0.5]]
    kf.P[:] = [[3.0, 0.2], [0.2, 1.5]]
    kf.x[:] = [1.0, 0.5]

    ukf.Q[:] = kf.Q
    ukf.R[:] = kf.R
    ukf.P[:] = kf.P
    ukf.x[:] = kf.x

    for step in range(15):
        z = [1.0 + 0.3 * step]
        kf.predict()
        kf.update(z)
        ukf.predict(lambda x: F @ x)
        ukf.update(z, lambda x: H @ x)

    np.testing.assert_allclose(ukf.x, kf.x, atol=1e-9)
    np.testing.assert_allclose(ukf.P, kf.P, atol=1e-9)

    # Low-level sigma-point API check
    sig = ukf.sigma_points()
    assert sig.shape == (5, 2)
    ukf.predict_from_sigma_points(sig @ F.T)
    sig2 = ukf.sigma_points()
    ukf.update_from_sigma_points([6.0], sig2 @ H.T)
    assert np.all(np.linalg.eigvalsh(ukf.P) > 0.0)


@pytest.mark.parametrize("channels", [1, 3])
def test_background_subtractors_mog2_and_knn(channels):
    h, w = 48, 48
    if channels == 1:
        bg = np.full((h, w), 120, dtype=np.uint8)
    else:
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        bg[..., 0] = 100
        bg[..., 1] = 140
        bg[..., 2] = 180

    mog2 = slimcv.tracking.BackgroundSubtractorMOG2(history=100, var_threshold=16.0, detect_shadows=True)
    knn = slimcv.tracking.BackgroundSubtractorKNN(
        history=100, dist2_threshold=400.0, detect_shadows=True, n_samples=20, knn_samples=2
    )

    for _ in range(30):
        m1 = mog2.apply(bg)
        m2 = knn.apply(bg)
        assert m1.dtype == np.uint8 and m1.shape == (h, w)
        assert m2.dtype == np.uint8 and m2.shape == (h, w)

    frame = bg.copy()
    frame[10:20, 10:20] = 250
    frame[30:40, 30:40] = (bg[30:40, 30:40].astype(np.float32) * 0.65).astype(np.uint8)

    mask_mog2 = mog2.apply(frame, learning_rate=0.0)
    mask_knn = knn.apply(frame, learning_rate=0.0)

    for mask in (mask_mog2, mask_knn):
        assert np.all(mask[10:20, 10:20] == 255)
        assert np.all(mask[30:40, 30:40] == 127)
        assert np.all(mask[0:8, 0:8] == 0)

    rec_mog2 = mog2.get_background_image()
    rec_knn = knn.get_background_image()
    assert rec_mog2.shape == bg.shape and rec_mog2.dtype == np.uint8
    assert rec_knn.shape == bg.shape and rec_knn.dtype == np.uint8
    np.testing.assert_allclose(rec_mog2, bg, atol=1)
    np.testing.assert_allclose(rec_knn, bg, atol=1)


def test_linear_sum_assignment_scipy_parity():
    rng = np.random.default_rng(42)
    shapes = [(0, 4), (4, 0), (1, 1), (4, 4), (3, 7), (7, 3), (25, 40), (40, 25)]

    for nr, nc in shapes:
        for maximize in (False, True):
            cost = rng.uniform(-50.0, 50.0, size=(nr, nc))
            if nr > 2 and nc > 2:
                cost[0, 1] = -np.inf if maximize else np.inf
                cost[1, 0] = -np.inf if maximize else np.inf

            r_slim, c_slim = slimcv.spatial.linear_sum_assignment(cost, maximize=maximize)
            r_scipy, c_scipy = sp_opt.linear_sum_assignment(cost, maximize=maximize)

            assert r_slim.dtype == np.int64 and c_slim.dtype == np.int64
            np.testing.assert_array_equal(r_slim, r_scipy)
            if nr > 0 and nc > 0:
                np.testing.assert_allclose(cost[r_slim, c_slim].sum(), cost[r_scipy, c_scipy].sum(), atol=1e-10)
            else:
                assert len(r_slim) == 0 and len(c_slim) == 0

    # Invalid / infeasible error parity
    with pytest.raises(ValueError):
        slimcv.spatial.linear_sum_assignment(np.array([[np.nan, 1.0], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        slimcv.spatial.linear_sum_assignment(np.array([[-np.inf, 1.0], [2.0, 3.0]]), maximize=False)
    with pytest.raises(ValueError):
        slimcv.spatial.linear_sum_assignment(np.array([[np.inf, 1.0], [2.0, 3.0]]), maximize=True)
    with pytest.raises(ValueError):
        slimcv.spatial.linear_sum_assignment(np.array([[np.inf, np.inf], [1.0, 2.0]]))
