import inspect
import pickle
from unittest.mock import patch

import numpy as np
import pytest
stock = pytest.importorskip("skimage.transform")

import slimcv as xx


def _controls(dtype=np.float64):
    src = np.array([[0, 0], [4, 0], [0, 3], [4, 4], [1, 1]], dtype=dtype)
    dst = np.array([[1, 2], [5, 2], [1, 5], [5, 6], [1.5, 3.5]], dtype=dtype)
    return src, dst


def test_piecewise_affine_static_members_and_private_estimation():
    cls = xx.transform.PiecewiseAffineTransform
    src, dst = _controls()
    model = cls()
    assert model.affines is model.inverse_affines is None
    assert model._estimate(src, dst) is None
    np.testing.assert_allclose(model(src), dst, atol=1e-12)


@pytest.mark.parametrize('dtype', [np.int32, np.float32, np.float64])
@pytest.mark.parametrize('workers', [1, 2])
def test_piecewise_affine_public_hot_swap(dtype, workers):
    cls = xx.transform.PiecewiseAffineTransform
    original = stock.PiecewiseAffineTransform
    assert inspect.isbuiltin(xx._core.piecewise_affine_fit)
    assert inspect.isbuiltin(xx._core.piecewise_affine_apply)
    src, dst = _controls(dtype)
    query = np.vstack([src, [[-1, -2], [5, 6], [4, 2], [1.5, 1], [2, 3]]])
    if workers == 2:
        query = np.tile(query, (8192, 1))
    ref = original.from_estimate(src, dst)
    previous_workers = xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        with patch.object(stock, 'PiecewiseAffineTransform', cls):
            model = stock.PiecewiseAffineTransform.from_estimate(src, dst)
            for actual, expected in ((model.affines, ref.affines),
                                     (model.inverse_affines, ref.inverse_affines)):
                assert len(actual) == len(expected)
                for affine in actual:
                    assert any(np.allclose(affine.params, other.params, atol=1e-12) for other in expected)
            column_major = np.asfortranarray(query[::-1])
            for coords in (query, column_major, column_major[::2], query[:0], query[:1].tolist()):
                got, expected = model(coords), ref(coords)
                np.testing.assert_allclose(got, expected, atol=1e-12)
                assert got.dtype == expected.dtype and got.strides == expected.strides
            np.testing.assert_allclose(model.inverse(dst), ref.inverse(dst), atol=1e-12)
            np.testing.assert_allclose(model.residuals(src, dst), ref.residuals(src, dst), atol=1e-12)
            assert model.inverse.affines is not model.inverse_affines
            assert model.inverse.affines[0] is model.inverse_affines[0]
            np.testing.assert_allclose(pickle.loads(pickle.dumps(model))(src), dst, atol=1e-12)
            with pytest.warns(FutureWarning, match='PiecewiseAffineTransform.from_estimate'):
                assert model.estimate(src, dst)
    finally:
        xx.set_num_threads(previous_workers)


def test_piecewise_identity_and_mutable_affines():
    cls = xx.transform.PiecewiseAffineTransform
    src, dst = _controls()
    with pytest.raises(AttributeError, match="find_simplex"):
        cls.identity()(src)
    model = cls.from_estimate(src, dst)
    for affine in model.affines:
        affine.params[0, 2] += 3
    np.testing.assert_allclose(model(src), dst + [3, 0], atol=1e-12)
    with pytest.raises(ValueError):
        cls.from_estimate(np.eye(3), np.eye(3))
