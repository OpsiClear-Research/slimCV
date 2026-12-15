"""Deterministic CPU workloads for the installed SlimCV extension modules."""
from zlib import crc32

import numpy as np
import slimcv as cv


def _case(name, run, validate, *inputs):
    # Check reusable buffers outside the timed region, including writes by native code.
    before = tuple(map(crc32, inputs))

    def check(result):
        if tuple(map(crc32, inputs)) != before:
            raise AssertionError(f'{name}: modified a timed input')
        validate(result)

    return name, run, check


def _close(actual, expected, atol=1e-11):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def _calib3d():
    x, y = np.meshgrid(np.linspace(0, 0.35, 6), np.linspace(0, 0.25, 4))
    board = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    camera = np.array([[720., 0., 325.], [0., 715., 238.], [0., 0., 1.]])
    radial = np.array([-0.18, 0.07])
    rotations = np.array([[0.20, -0.15, 0.08], [-0.25, 0.18, -0.12],
                          [0.12, 0.28, 0.30], [-0.18, -0.22, 0.15]])
    translations = np.array([[-0.15, -0.10, 0.85], [-0.10, -0.12, 0.95],
                             [-0.20, -0.08, 1.05], [-0.12, -0.14, 0.90]])

    # Synthesize distorted observations without using SlimCV's projection routine.
    def project(rotation, translation):
        angle = np.linalg.norm(rotation)
        a, b, c = rotation / angle
        skew = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
        matrix = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
        xyz = board @ matrix.T + translation
        xy = xyz[:, :2] / xyz[:, 2:]
        r2 = np.sum(xy * xy, axis=1, keepdims=True)
        scale = 1 + r2 * (radial[0] + r2 * radial[1])
        return xy * scale * np.diag(camera)[:2] + camera[:2, 2]

    images = tuple(map(project, rotations, translations))
    objects = (board,) * len(images)

    def run():
        return cv.calib3d.calibrate_camera(objects, images, n_dist=2)

    def check(result):
        if not result.converged or not 0 <= result.rms < 1e-7:
            raise AssertionError(f'camera fit failed: RMS {result.rms}')
        _close(result.camera_matrix, camera, 1e-5)
        _close(result.dist_coeffs, radial, 1e-6)
        _close(result.rvecs, rotations, 1e-7)
        _close(result.tvecs, translations, 1e-7)

    return _case('calib3d', run, check, board, *images)


def _fft(name, shape):
    signal = np.random.default_rng(7).normal(size=(8, *shape))
    axes = (-2, -1)
    spectrum = np.ascontiguousarray(np.fft.rfftn(signal, axes=axes, norm='ortho'), dtype=np.complex128)

    def run():
        return cv.fft.irfftn(spectrum, s=shape, axes=axes, norm='ortho')

    return _case(name, run, lambda result: _close(result, signal), spectrum)


def _linalg():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(128, 128))
    # A permuted dominant diagonal exercises pivoting while keeping the solve stable.
    matrix[np.arange(128), rng.permutation(128)] += 32
    solution = rng.normal(size=(128, 8))
    rhs = matrix @ solution
    return _case('linalg', lambda: cv.linalg.solve(matrix, rhs),
                 lambda result: _close(result, solution), matrix, rhs)


def _optimize():
    start = np.zeros(10)
    start[0] = -1.2
    optimum = np.ones_like(start)

    def rosenbrock(x):
        residual = x[1:] - x[:-1] ** 2
        offset = x[:-1] - 1
        gradient = np.zeros_like(x)
        gradient[:-1] = 2 * offset - 400 * x[:-1] * residual
        gradient[1:] += 200 * residual
        return float(np.sum(100 * residual ** 2 + offset ** 2)), gradient

    def check(result):
        if not result.converged or not 0 <= result.cost < 1e-7:
            raise AssertionError(f'Rosenbrock fit failed: cost {result.cost}')
        _close(result.x, optimum, 1e-4)

    return _case('optimize', lambda: cv.optimize.minimize_lbfgs(rosenbrock, start, max_iter=400), check, start)


def _check_unit_polygon(hull, count):
    # In 2D ConvexHull reports perimeter as area and enclosed area as volume.
    _close(hull.area, 2 * count * np.sin(np.pi / count))
    _close(hull.volume, count * np.sin(2 * np.pi / count) / 2)


def _spatial():
    # The whole interior square lies strictly inside the regular unit polygon.
    count = 64
    angle = 2 * np.pi * np.arange(count) / count
    points = np.random.default_rng(202).uniform(-0.65, 0.65, size=(4096, 2))
    points[:count] = np.column_stack((np.cos(angle), np.sin(angle)))
    points += [7., -3.]

    def check(hull):
        np.testing.assert_array_equal(np.sort(hull.vertices), np.arange(count))
        _check_unit_polygon(hull, count)

    return _case('spatial', lambda: cv.spatial.ConvexHull(points), check, points)


def _spatial_boundary(count):
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    points = np.column_stack((np.cos(angle), np.sin(angle)))
    # Counterclockwise from the leftmost point, at angle pi.
    vertices = np.roll(np.arange(count), -(count // 2))

    def check(hull):
        np.testing.assert_array_equal(hull.vertices, vertices)
        _check_unit_polygon(hull, count)

    return _case(f'spatial_boundary_{count}', lambda: cv.spatial.ConvexHull(points), check, points)


def _tracking():
    t = np.arange(512)
    radius, sigma = 15, 4.0
    # Smooth the known unwrapped camera parameters, including a crossing of pi.
    motion = (0.1 * t + np.sin(t), 4 * np.cos(0.05 * t) + np.cos(t),
              2.8 + 0.006 * t + 0.1 * np.sin(t), 0.02 * np.sin(0.4 * t))

    def transforms(x, y, angle, log_zoom):
        zoom = np.exp(log_zoom)
        out = np.zeros((t.size, 3, 3))
        out[:, 0, 0] = out[:, 1, 1] = zoom * np.cos(angle)
        out[:, 1, 0] = zoom * np.sin(angle)
        out[:, 0, 1] = -out[:, 1, 0]
        out[:, 0, 2], out[:, 1, 2], out[:, 2, 2] = x, y, 1
        return out

    poses = transforms(*motion)
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    weights /= weights.sum()
    expected = transforms(*(np.convolve(np.pad(v, radius, mode='reflect'), weights, 'valid') for v in motion))

    def run():
        return cv.tracking.smooth_camera_trajectory(poses, radius=radius, mode='gaussian', sigma=sigma)

    return _case('tracking', run, lambda result: _close(result, expected), poses)


def _vision3d():
    size = 32
    center = (size - 1) / 2
    camera = np.array([[size, 0, center], [0, size, center], [0, 0, 1]])
    pose = np.eye(4)
    depth = np.full((size, size), 1000, dtype=np.uint16)
    y, x = np.indices(depth.shape)
    rgb = np.stack((8 * x, 8 * y, 255 - 4 * (x + y)), axis=-1).astype(np.uint8)
    # At one metre each pixel coincides with a voxel column's zero crossing.
    plane = np.column_stack(((x.ravel() - center) / size, (y.ravel() - center) / size, np.ones(depth.size)))
    colors = rgb.reshape(-1, 3) / 255

    def run():
        volume = cv.vision3d.TSDFVolume(voxel_size=1 / size, sdf_trunc=2 / size)
        volume.integrate(depth, camera, pose, rgb=rgb, depth_scale=1000.)
        return volume.extract_mesh()

    def check(result):
        vertices, faces, normals, rgb_out = result
        order = np.lexsort((vertices[:, 0], vertices[:, 1]))
        _close(vertices[order], plane)
        _close(rgb_out[order], colors, 1e-7)
        _close(normals, np.broadcast_to([0., 0., -1.], plane.shape))
        if faces.shape != (2 * (size - 1) ** 2, 3) or faces.min() < 0 or faces.max() >= len(plane):
            raise AssertionError('invalid plane triangulation')

    return _case('vision3d', run, check, depth, camera, pose, rgb)


def cases():
    """Yield (case name, timed call, untimed result check) in report order."""
    yield _calib3d()
    yield _fft('fft', (64, 63))
    yield _linalg()
    yield _optimize()
    yield _spatial()
    yield _tracking()
    yield _vision3d()
    yield _fft('fft_prime', (61, 67))
    for count in (128, 1024, 4096):
        yield _spatial_boundary(count)
