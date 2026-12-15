"""Exercise the public homogeneous-coordinate path across input layouts."""
import numpy as np
import pytest
from slimcv import transform


@pytest.mark.parametrize("layout", ["C", "F", "reversed", "list"])
@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_native_matrix_transform(layout, dimension):
    rng = np.random.default_rng(43)
    points = rng.normal(size=(37, dimension))
    matrix = rng.normal(size=(dimension+1, dimension+1))
    if layout == "F":
        points = np.asfortranarray(points)
    elif layout == "reversed":
        points = points[::-1, ::-1]
    elif layout == "list":
        points = points.tolist()
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    expected = homogeneous[:, :-1] / homogeneous[:, -1:]
    assert getattr(transform, "__file__", None) is None
    np.testing.assert_allclose(transform.matrix_transform(points, matrix), expected, rtol=3e-13, atol=3e-13)


@pytest.mark.parametrize("name", ["ProjectiveTransform", "AffineTransform", "EuclideanTransform",
                                   "SimilarityTransform", "PolynomialTransform", "PiecewiseAffineTransform",
                                   "ThinPlateSplineTransform"])
def test_native_fit_control_points(name):
    points = np.random.default_rng(221).normal(size=(15, 2))
    translated = points + [2.25, -0.5]
    cls = getattr(transform, name)
    fit = cls.from_estimate(points, translated)
    assert type(fit) is cls
    # The thin-plate spline system stores coefficients in float32 before solving.
    tolerance = 2e-7 if name == "ThinPlateSplineTransform" else 1e-10
    np.testing.assert_allclose(fit(points), translated, atol=tolerance)


_EXPECTED_SKIMAGE_TRANSFORMS = frozenset("""
    integral_image integrate downscale_local_mean resize rescale resize_local_mean
    pyramid_reduce pyramid_expand pyramid_gaussian pyramid_laplacian ProjectiveTransform
    AffineTransform EuclideanTransform SimilarityTransform EssentialMatrixTransform
    FundamentalMatrixTransform PiecewiseAffineTransform PolynomialTransform ThinPlateSplineTransform
    estimate_transform matrix_transform frt2 ifrt2 order_angles_golden_ratio hough_line
    hough_line_peaks hough_circle hough_circle_peaks hough_ellipse probabilistic_hough_line
    radon iradon iradon_sart rotate swirl warp warp_coords warp_polar
""".split())


def test_native_export_surface():
    from slimcv import _core
    expected = set(_EXPECTED_SKIMAGE_TRANSFORMS)
    assert transform is _core.transform
    assert getattr(transform, "__file__", None) is None
    assert expected <= set(transform.__all__)
    assert all(callable(getattr(transform, name)) for name in expected)


def test_public_signatures_against_reference():
    import inspect
    reference = pytest.importorskip("skimage.transform")
    for name in sorted(_EXPECTED_SKIMAGE_TRANSFORMS):
        assert inspect.signature(getattr(transform,name)) == inspect.signature(getattr(reference,name)), name
