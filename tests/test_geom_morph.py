import numpy as np
import pytest

import slimcv as xx


@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap", "max", "min", "ignore"])
@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64])
def test_chord_morphology_parity(mode, dtype):
    rng = np.random.default_rng(42)
    if np.issubdtype(dtype, np.integer):
        img = rng.integers(0, 100, size=(41, 47), dtype=dtype)
    else:
        img = rng.normal(0.0, 10.0, size=(41, 47)).astype(dtype)

    yy, xx_grid = np.ogrid[-4:5, -5:6]
    fp = ((yy ** 2 + xx_grid ** 2) <= 20) & ((yy ** 2 + xx_grid ** 2) >= 3)
    fp[0, 0] = True

    got_e = xx.morphology.chord_erosion(img, fp, mode=mode, cval=7.0)
    ref_e = xx.morphology.erosion(img, fp, mode=mode, cval=7.0)
    np.testing.assert_array_equal(got_e, ref_e)

    got_d = xx.morphology.chord_dilation(img, fp, mode=mode, cval=7.0)
    ref_d = xx.morphology.dilation(img, fp, mode=mode, cval=7.0)
    np.testing.assert_array_equal(got_d, ref_d)


def test_chord_morphology_large_footprint():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(120, 130), dtype=np.uint8)
    fp = xx.morphology.disk(25)  # 51x51 footprint
    got = xx.morphology.chord_dilation(img, fp, mode="reflect")
    ref = xx.morphology.dilation(img, fp, mode="reflect")
    np.testing.assert_array_equal(got, ref)


def test_hit_or_miss_parity():
    ndi = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(11)
    img = rng.random((32, 36)) > 0.65
    s1 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    s2 = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=bool)

    got1 = xx.morphology.hit_or_miss(img, s1)
    ref1 = ndi.binary_hit_or_miss(img, s1)
    assert got1.dtype == np.bool_
    np.testing.assert_array_equal(got1, ref1)

    got2 = xx.morphology.hit_or_miss(img, s1, s2)
    ref2 = ndi.binary_hit_or_miss(img, s1, s2)
    assert got2.dtype == np.bool_
    np.testing.assert_array_equal(got2, ref2)


@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
def test_nonflat_morphology_parity(mode):
    ndi = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(19)
    img = rng.normal(5.0, 3.0, size=(28, 31))
    se = np.array([
        [-np.inf, 0.5, np.nan],
        [1.2,     2.0, -np.inf],
        [np.nan, -0.3, 0.7],
    ], dtype=np.float64)
    se_scipy = np.where(np.isnan(se), -np.inf, se)

    got_e = xx.morphology.nonflat_erosion(img, se, mode=mode, cval=1.5)
    ref_e = ndi.grey_erosion(img, structure=se_scipy, mode=mode, cval=1.5)
    np.testing.assert_allclose(got_e, ref_e, atol=1e-12)

    got_d = xx.morphology.nonflat_dilation(img, se, mode=mode, cval=1.5)
    ref_d = ndi.grey_dilation(img, structure=se_scipy, mode=mode, cval=1.5)
    np.testing.assert_allclose(got_d, ref_d, atol=1e-12)


def test_delaunay_large_and_find_simplex():
    rng = np.random.default_rng(101)
    pts = rng.uniform(-50.0, 50.0, size=(600, 2))
    tri = xx.spatial.Delaunay(pts)

    assert tri.points.shape == (600, 2)
    assert tri.simplices.dtype == np.int64
    assert tri.neighbors.dtype == np.int64
    assert tri.simplices.ndim == 2 and tri.simplices.shape[1] == 3
    assert tri.neighbors.shape == tri.simplices.shape

    # Check every triangle contains its own centroid
    centroids = pts[tri.simplices].mean(axis=1)
    found = tri.find_simplex(centroids)
    assert found.dtype == np.int64
    np.testing.assert_array_equal(found, np.arange(len(tri.simplices), dtype=np.int64))

    # Outside point returns -1
    outside = np.array([[1000.0, 1000.0], [-1000.0, -1000.0]])
    np.testing.assert_array_equal(tri.find_simplex(outside), np.array([-1, -1], dtype=np.int64))


def test_voronoi_properties():
    pts = np.array([
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 2.0],
        [0.0, 2.0],
        [1.0, 1.0],
    ])
    vor = xx.spatial.Voronoi(pts)
    assert vor.vertices.shape == (4, 2)
    assert len(vor.regions) == 5
    assert vor.ridge_points.shape[1] == 2
    assert len(vor.ridge_vertices) == len(vor.ridge_points)
    # Interior site (1, 1) region is bounded (no -1)
    assert all(idx >= 0 for idx in vor.regions[4])


def test_convex_hull_2d_and_3d():
    sp_spatial = pytest.importorskip("scipy.spatial")
    rng = np.random.default_rng(202)

    pts2 = rng.normal(size=(150, 2))
    h2 = xx.spatial.ConvexHull(pts2)
    ref2 = sp_spatial.ConvexHull(pts2)
    np.testing.assert_allclose(h2.volume, ref2.volume, rtol=1e-12)
    np.testing.assert_allclose(h2.area, ref2.area, rtol=1e-12)
    assert set(h2.vertices.tolist()) == set(ref2.vertices.tolist())

    pts3 = rng.normal(size=(200, 3))
    h3 = xx.spatial.ConvexHull(pts3)
    ref3 = sp_spatial.ConvexHull(pts3)
    np.testing.assert_allclose(h3.volume, ref3.volume, rtol=1e-10)
    np.testing.assert_allclose(h3.area, ref3.area, rtol=1e-10)
    assert set(h3.vertices.tolist()) == set(ref3.vertices.tolist())


@pytest.mark.parametrize("order", [
    [2, 3, 4, 0, 1],  # rotated CCW
    [2, 1, 0, 4, 3],  # rotated CW
    [4, 3, 2, 1, 0],  # CW with the minimum last
    [0, 2, 4, 1, 3],  # pentagram: every local turn is strictly CCW
    [2, 3, 4, 0, 1, 2],  # repeated closing vertex
    [1, 2, 3, 4, 0, 5],  # flat turn at the last vertex
    [6, 1, 2, 3, 4, 0],  # reflex turn at the first vertex
])
def test_convex_hull_2d_cycle_order(order):
    # The first five points form the canonical hull, including vertical edges.
    points = np.array([
        [0., 0.], [6., 0.], [6., 2.], [3., 6.], [0., 2.], [3., 0.], [3., 1.],
    ])
    hull = xx.spatial.ConvexHull(points[order])
    vertices = np.array([order.index(i) for i in range(5)])
    np.testing.assert_array_equal(hull.vertices, vertices)
    np.testing.assert_array_equal(hull.simplices, np.column_stack((vertices, np.roll(vertices, -1))))
    assert hull.area == 20.
    assert hull.volume == 24.


def test_convex_hull_2d_duplicate_indices_and_nearly_flat_edge():
    # The last point is just one ULP above the sloping top edge.
    boundary = np.array([
        [3., 2.], [-3., -2.], [-3., 1.], [3., -2.],
        [0., -2.], [0., 1.5], [0., np.nextafter(1.5, 2.)],
    ])
    interior = np.mgrid[-2:2:17j, -1:1:17j].reshape(2, -1).T
    points = np.vstack((boundary, interior, boundary))
    hull = xx.spatial.ConvexHull(points)
    vertices = np.array([1, 3, 0, 6, 2])
    np.testing.assert_array_equal(hull.vertices, vertices)
    np.testing.assert_array_equal(hull.simplices, np.column_stack((vertices, np.roll(vertices, -1))))
    np.testing.assert_array_equal(hull.points, points)


def test_convex_hull_2d_collinear_and_thin_clouds():
    x = np.linspace(0., 2., 257)
    points = np.column_stack((x, x))
    with pytest.raises(ValueError):
        xx.spatial.ConvexHull(points)
    points[128, 1] = np.nextafter(1., 2.)
    hull = xx.spatial.ConvexHull(points)
    np.testing.assert_array_equal(hull.vertices, [0, 256, 128])


def test_tilted_integral_image():
    rng = np.random.default_rng(303)
    img = rng.integers(0, 50, size=(16, 20), dtype=np.uint8)
    tilted = xx.transform.tilted_integral_image(img)
    assert tilted.dtype == np.float64
    assert tilted.shape == (17, 22)

    # Verify O(1) rotated rectangle query against brute force
    r0, c0, w, h = 2, 7, 4, 3
    got = (
        tilted[r0 + w + h, c0 + 1 + w - h]
        - tilted[r0 + w, c0 + 1 + w]
        - tilted[r0 + h, c0 + 1 - h]
        + tilted[r0, c0 + 1]
    )
    rr, cc = np.indices(img.shape)
    u = (rr - r0) + (cc - c0)
    v = (rr - r0) - (cc - c0)
    expected = float(img[(u >= 0) & (u < 2 * w) & (v >= 0) & (v < 2 * h)].sum())
    assert abs(got - expected) < 1e-12


def test_histogram_nd_and_backproject():
    rng = np.random.default_rng(404)
    img = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    mask = rng.random((64, 80)) > 0.3
    ranges = [(0.0, 256.0), (0.0, 256.0), (0.0, 256.0)]

    hist, edges = xx.exposure.histogram_nd(img, bins=(4, 5, 6), ranges=ranges, mask=mask, density=False)
    ref_hist, ref_edges = np.histogramdd(img[mask], bins=(4, 5, 6), range=ranges, density=False)
    np.testing.assert_allclose(hist, ref_hist, atol=1e-12)
    for e_got, e_ref in zip(edges, ref_edges):
        np.testing.assert_allclose(e_got, e_ref, atol=1e-12)

    dens, _ = xx.exposure.histogram_nd(img, bins=4, ranges=ranges, density=True)
    ref_dens, _ = np.histogramdd(img.reshape(-1, 3), bins=4, range=ranges, density=True)
    np.testing.assert_allclose(dens, ref_dens, rtol=1e-12)

    bp = xx.exposure.backproject_histogram(img, hist, ranges=ranges, scale=0.5)
    assert bp.dtype == np.float64
    assert bp.shape == (64, 80)
    assert np.all(bp >= 0.0)
    # Every pixel in img should match 0.5 * hist[b0, b1, b2]
    b0 = np.clip((img[..., 0].astype(np.int64) * 4) // 256, 0, 3)
    b1 = np.clip((img[..., 1].astype(np.int64) * 5) // 256, 0, 4)
    b2 = np.clip((img[..., 2].astype(np.int64) * 6) // 256, 0, 5)
    np.testing.assert_allclose(bp, 0.5 * hist[b0, b1, b2], atol=1e-12)
