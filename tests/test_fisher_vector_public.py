"""Diagonal mixture fitting and Fisher gradients against independent moment formulas."""
import inspect
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from slimcv import _core, feature


def _descriptors(dimensions=12):
    generator = np.random.default_rng(581)
    return np.vstack([generator.normal(loc, .75, (70, dimensions)) for loc in (-3., 0., 3.)])


def _expectation(data, weights, means, covariances):
    residuals = data[:, None, :] - means
    log_joint = np.log(weights) - .5 * np.sum(
        np.log(2 * np.pi * covariances) + residuals**2 / covariances, axis=2
    )
    log_density = np.logaddexp.reduce(log_joint, axis=1)
    return log_density, log_joint - log_density[:, None]


def _maximization(data, log_resp, reg_covar):
    resp = np.exp(log_resp)
    mass = resp.sum(axis=0) + 10 * np.finfo(data.dtype).eps
    means = (resp.T @ data) / mass[:, None]
    residuals = data[:, None, :] - means
    covariances = (resp[:, :, None] * residuals**2).sum(axis=0) / mass[:, None] + reg_covar
    return mass / mass.sum(), means, covariances, 1 / np.sqrt(covariances)


def _fisher_reference(data, gmm, *, improved=False, alpha=0.5):
    weights, means, covariances = gmm.weights_, gmm.means_, gmm.covariances_
    _, log_resp = _expectation(data, weights, means, covariances)
    resp = np.exp(log_resp)
    standardized = (data[:, None, :] - means) / np.sqrt(covariances)
    weighted = resp[:, :, None] / np.sqrt(weights[:, None])
    vector = np.concatenate((
        (resp.mean(axis=0) - weights) / np.sqrt(weights),
        (weighted * standardized).mean(axis=0).ravel(),
        (weighted * (1 - standardized**2)).mean(axis=0).ravel() / np.sqrt(2),
    ))
    if improved:
        vector = np.sign(vector) * np.abs(vector)**alpha
        vector /= np.linalg.norm(vector)
    return vector


def _record_native_calls(monkeypatch, *names):
    calls = {}
    for name in names:
        native = getattr(_core, name)
        calls[name] = 0

        def record(*args, call=native, key=name):
            result = call(*args)
            if result is not None:
                calls[key] += 1
            return result

        monkeypatch.setattr(_core, name, record)
    return calls


@pytest.mark.parametrize("improved,alpha", [(False, 0.0), (True, 0.5), (True, 0.75)])
@pytest.mark.parametrize("components", [1, 3])
def test_fisher_gradients(improved, alpha, components, monkeypatch):
    train = _descriptors()
    parts = np.array_split(train, components)
    covariances = np.array([part.var(axis=0) + 1e-6 for part in parts])
    gmm = SimpleNamespace(
        weights_=np.array([len(part) / len(train) for part in parts]),
        means_=np.array([part.mean(axis=0) for part in parts]),
        covariances_=covariances,
        precisions_cholesky_=1 / np.sqrt(covariances),
    )
    test = np.ascontiguousarray(train[::3, ::-1])
    expected = _fisher_reference(test, gmm, improved=improved, alpha=alpha)
    calls = _record_native_calls(monkeypatch, "_diagonal_fisher_vector")
    result = feature.fisher_vector(test, gmm, improved=improved, alpha=alpha)
    assert result.dtype == expected.dtype
    assert result.shape == (components * (1 + 2 * train.shape[1]),)
    assert_allclose(result, expected, rtol=2e-9, atol=2e-12)
    assert calls["_diagonal_fisher_vector"] > 0


@pytest.mark.parametrize("init_params", ["kmeans", "random", "k-means++", "random_from_data"])
@pytest.mark.parametrize("split", [False, True])
def test_diagonal_gmm_estimator(init_params, split, monkeypatch):
    train = _descriptors(8)
    descriptors = np.split(train, 3) if split else train
    options = dict(covariance_type="diag", init_params=init_params, random_state=27, n_init=2)
    calls = _record_native_calls(monkeypatch, "_diagonal_gmm_expectation", "_diagonal_gmm_maximization")
    model = feature.learn_gmm(descriptors, n_modes=3, gm_args=options)
    assert model.n_features_in_ == 8 and model.n_components == 3
    assert model.covariance_type == "diag"
    assert_allclose(model.weights_.sum(), 1)
    _, log_resp = _expectation(train, model.weights_, model.means_, model.covariances_)
    assert_allclose(model.predict_proba(train), np.exp(log_resp), atol=2e-12)
    _assert_native_em_steps(train, model)
    assert all(count > 0 for count in calls.values())


def _assert_native_em_steps(train, gmm):
    log_density, log_resp = _expectation(train, gmm.weights_, gmm.means_, gmm.covariances_)
    actual_density, actual_resp = _core._diagonal_gmm_expectation(
        train, gmm.weights_, gmm.means_, gmm.precisions_cholesky_,
    )
    assert_allclose(actual_density, log_density, rtol=1e-12, atol=2e-12)
    assert_allclose(actual_resp, log_resp, rtol=1e-12, atol=2e-12)
    actual = _core._diagonal_gmm_maximization(train, log_resp, 1e-6)
    expected = _maximization(train, log_resp, 1e-6)
    for result, reference in zip(actual, expected, strict=True):
        assert_allclose(result, reference, rtol=1e-12, atol=2e-12)


def test_dtype_alias_and_metadata():
    train = _descriptors()
    model = feature.learn_gmm(train, n_modes=1, gm_args={"covariance_type": "diag", "random_state": 13})
    alias = train.view(np.dtype("d", metadata={"origin": "test"}))
    assert_allclose(model.means_[0], train.mean(axis=0))
    assert_allclose(model.covariances_[0], train.var(axis=0) + 1e-6)
    assert_allclose(feature.fisher_vector(alias, model), _fisher_reference(alias, model), atol=2e-12)
    with pytest.raises(ValueError, match="features"):
        feature.fisher_vector(alias[:, :-1].copy(), model)


def test_public_signatures():
    reference = pytest.importorskip("skimage.feature", reason="scikit-image differential reference")
    for name in ("learn_gmm", "fisher_vector"):
        assert inspect.signature(getattr(feature, name)) == inspect.signature(getattr(reference, name))


def test_estimator_parameters_and_validation():
    data = _descriptors().astype(np.float32)
    options = {"covariance_type": "diag", "reg_covar": .02, "random_state": 13}
    model = feature.learn_gmm(data, n_modes=2, gm_args=options)
    assert model.reg_covar == model.get_params()["reg_covar"] == .02
    assert model.get_params()["n_components"] == 2
    assert model.means_.dtype == feature.fisher_vector(data, model).dtype == np.float32
    with pytest.raises(KeyError, match="covariance_type"):
        feature.learn_gmm(data, n_modes=2, gm_args={"random_state": 13})


@pytest.mark.parametrize("init", ["kmeans", "random", "k-means++", "random_from_data"])
def test_fitted_model_against_sklearn(init):
    mixture = pytest.importorskip("sklearn.mixture", reason="scikit-learn differential reference")
    upstream = pytest.importorskip("skimage.feature")
    descriptors = _descriptors()
    options = dict(covariance_type="diag", random_state=17, init_params=init, n_init=2, max_iter=400)
    expected = mixture.GaussianMixture(n_components=3, **options).fit(descriptors)
    actual = feature.learn_gmm(descriptors, n_modes=3, gm_args=options)
    assert actual.get_params() == expected.get_params()
    assert actual.n_iter_ == expected.n_iter_
    assert actual.converged_ == expected.converged_
    for field in ("weights_", "means_", "covariances_", "precisions_", "precisions_cholesky_", "lower_bound_"):
        assert_allclose(getattr(actual, field), getattr(expected, field), atol=2e-12)
    sample = descriptors[:20]
    assert_allclose(actual.score_samples(sample), expected.score_samples(sample), atol=2e-12)
    assert_allclose(feature.fisher_vector(sample, actual), upstream.fisher_vector(sample, expected), atol=2e-12)
