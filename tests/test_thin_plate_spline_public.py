import inspect
import pickle
from unittest.mock import patch

import numpy as np
import pytest
stock = pytest.importorskip("skimage.transform")

import slimcv as xx


def _controls(dtype=np.float64):
    src = np.array([[0, 0], [4, 0], [0, 4], [4, 4], [2, 2]], dtype=dtype)
    dst = np.array([[2, 1], [6, 1], [2, 5], [6, 5], [4.5, 3.2]], dtype=dtype)
    return src, dst


def test_thin_plate_spline_static_members_and_private_math():
    src, dst = _controls()
    model = xx.transform.ThinPlateSplineTransform()
    assert model.src is model._spline_mappings is None
    assert model._estimate(src, dst) is None
    np.testing.assert_allclose(model(src), dst, atol=1e-12)
    reference = stock.ThinPlateSplineTransform.from_estimate(src, dst)
    radii = np.array([0, 1e-8, 1, 3])
    np.testing.assert_allclose(model._radial_basis_kernel(radii), reference._radial_basis_kernel(radii), rtol=1e-15)
    distances = model._radial_distance(src)
    np.testing.assert_allclose(distances, reference._radial_distance(src), rtol=1e-15)
    np.testing.assert_allclose(model._spline_function(src, distances), reference(src), atol=1e-12)


@pytest.mark.parametrize('dtype', [np.int32, np.float32, np.float64])
@pytest.mark.parametrize('workers', [1, 2])
def test_thin_plate_spline_public_hot_swap(dtype, workers):
    cls = xx.transform.ThinPlateSplineTransform
    original = stock.ThinPlateSplineTransform
    assert inspect.isbuiltin(xx._core.thin_plate_spline_fit)
    assert inspect.isbuiltin(xx._core.thin_plate_spline_apply)
    src, dst = _controls(dtype)
    src = np.asarray(src[::-1], order='F')
    dst = dst[::-1]
    query = np.vstack([src, [[-1, -2], [5, 6], [4, 2], [1.5, 1], [2, 3]]])
    if workers == 2:
        query = np.tile(query, (8192, 1))
    ref = original.from_estimate(src, dst)
    previous_workers = xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        with patch.object(stock, 'ThinPlateSplineTransform', cls):
            model = stock.ThinPlateSplineTransform.from_estimate(src, dst)
            assert model.src is src
            np.testing.assert_allclose(model._spline_mappings, ref._spline_mappings, atol=1e-12)
            for coords in (query, np.asfortranarray(query[::-1]), query[:0], query[:1].tolist()):
                got, expected = model(coords), ref(coords)
                np.testing.assert_allclose(got, expected, atol=1e-12)
                assert got.dtype == expected.dtype and got.strides == expected.strides
            src[0, 0] += 1
            np.testing.assert_allclose(model(query[:8]), ref(query[:8]), atol=1e-12)
            np.testing.assert_allclose(pickle.loads(pickle.dumps(model))(query[:8]), ref(query[:8]), atol=1e-12)
            with pytest.warns(FutureWarning, match='ThinPlateSplineTransform.from_estimate'):
                assert model.estimate(src, dst)
    finally:
        xx.set_num_threads(previous_workers)


def test_thin_plate_spline_validation_and_singular_fit():
    cls = xx.transform.ThinPlateSplineTransform
    src, dst = _controls()
    with pytest.raises(ValueError, match='Transformation is undefined'):
        cls()(src)
    with pytest.raises(NotImplementedError, match='Not supported'):
        cls().inverse
    with pytest.raises(ValueError, match='Need at least 3'):
        cls.from_estimate(src[:2], dst[:2])
    with pytest.raises(ValueError, match='didn.t match'):
        cls.from_estimate(src, dst[:3])
    with pytest.raises(ValueError, match='Input `coords` must have shape'):
        cls.from_estimate(src, dst)([1, 2])
    failure = cls.from_estimate(np.zeros_like(src), dst)
    original = stock.ThinPlateSplineTransform.from_estimate(np.zeros_like(src), dst)
    assert not failure and str(failure) == str(original)
