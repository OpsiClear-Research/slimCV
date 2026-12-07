
import numpy as np
import pytest
original = pytest.importorskip("skimage.transform")
from slimcv import transform as candidate


NAMES = ("FundamentalMatrixTransform", "EssentialMatrixTransform")


@pytest.mark.parametrize("name", NAMES)
def test_class_contract(name):
    cls = getattr(candidate,name)
    assert cls.__module__ == "slimcv._core.transform"
    model = cls.identity()
    assert type(model.inverse) is cls
    np.testing.assert_array_equal(model.params, np.eye(3))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", [np.float64, np.dtype("d")])
@pytest.mark.parametrize("count", [0, 9, 1025])
def test_apply_and_residuals_strict(name, dtype, count):
    rng = np.random.default_rng(103)
    matrix = rng.normal(size=(3, 3)).astype(dtype)
    src, dst = rng.normal(size=(2, count, 2)).astype(dtype)
    actual = getattr(candidate, name)(matrix=matrix)
    expected = getattr(original, name)(matrix=matrix)
    for lhs, rhs in [(actual(src), expected(src)),
                     (actual.residuals(src, dst), expected.residuals(src, dst))]:
        assert lhs.dtype == rhs.dtype and lhs.shape == rhs.shape
        np.testing.assert_allclose(lhs, rhs, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("count", [8, 25])
@pytest.mark.parametrize("scaling", ["rms", "mrs", "raw"])
def test_fit_and_deprecated_estimate(name, count, scaling):
    rng = np.random.default_rng(873)
    inputs = rng.normal(size=(2, count, 2))
    current = getattr(candidate, name)()
    baseline = getattr(original, name)()
    current.scaling = baseline.scaling = scaling
    with pytest.warns(FutureWarning, match="estimate.*deprecated"):
        assert current.estimate(*inputs)
    with pytest.warns(FutureWarning):
        assert baseline.estimate(*inputs)
    np.testing.assert_allclose(current.params, baseline.params, atol=5e-13, rtol=5e-13)
    fitted = type(current).from_estimate(*inputs)
    reference = type(baseline).from_estimate(*inputs)
    np.testing.assert_allclose(fitted.params, reference.params, atol=5e-13, rtol=5e-13)


@pytest.mark.parametrize("name", NAMES)
def test_degenerate_epipolar_fit(name):
    cls = getattr(candidate, name)
    points = np.zeros((8, 2))
    assert not cls.from_estimate(points, points)


@pytest.mark.parametrize("name", NAMES)
def test_application_and_constraints_survive_upstream_method_swap(name, monkeypatch):
    rng = np.random.default_rng(22)
    src, dst = rng.normal(size=(2, 25, 2))
    expected_cls = getattr(original, name)
    expected = expected_cls.from_estimate(src, dst)
    lines, residuals = expected(src), expected.residuals(src, dst)

    def unexpected(*args, **kwargs):
        pytest.fail("native path called a stock computation")

    for member in ("__call__", "residuals", "_setup_constraint_matrix", "_estimate"):
        monkeypatch.setattr(original.FundamentalMatrixTransform, member, unexpected)
    monkeypatch.setattr(original.EssentialMatrixTransform, "_estimate", unexpected)
    actual = getattr(candidate, name).from_estimate(src, dst)
    np.testing.assert_allclose(actual(src), lines, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual.residuals(src, dst), residuals, atol=1e-12, rtol=1e-12)
