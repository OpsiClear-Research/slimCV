"""Model fitting and callback-driven RANSAC at the native public boundary."""
import importlib.util
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from slimcv import measure

if importlib.util.find_spec('skimage'):
    from skimage import measure as reference
else:
    reference = None


@pytest.mark.parametrize('name', ['LineModelND', 'CircleModel', 'EllipseModel'])
def test_native_model(name):
    family = getattr(measure, name)
    assert family.__module__ == measure.__name__
    assert all(hasattr(family, method) for method in ('from_estimate', 'estimate', 'residuals'))
    assert isinstance(family, measure.RansacModelProtocol)


@pytest.mark.parametrize('name, parameters', [
    ('CircleModel', ((3., -2.), 7.)),
    ('EllipseModel', ((3., -2.), (7., 4.), .42)),
])
def test_model_geometry(name, parameters):
    family = getattr(measure, name)
    model = family(*parameters)
    t = np.linspace(-.55, 5.8, 180)
    x, y = parameters[0]
    if name == 'CircleModel':
        exact = np.stack((x + 7*np.cos(t), y + 7*np.sin(t)), axis=-1)
    else:
        a, b = parameters[1]
        c, s = np.cos(.42), np.sin(.42)
        exact = np.stack((x + a*c*np.cos(t) - b*s*np.sin(t),
                          y + a*s*np.cos(t) + b*c*np.sin(t)), axis=-1)
    assert_allclose(model.predict_xy(t.reshape(5, 36)), exact.reshape(5, 36, 2))
    assert_allclose(model.predict_xy(t[0]), exact[0])
    data = exact + .025*np.random.default_rng(18).normal(size=exact.shape)
    fitted = family.from_estimate(data)
    assert isinstance(fitted, family) and isinstance(fitted, measure.RansacModelProtocol)
    assert_allclose(fitted.center, parameters[0], atol=.02)
    assert_allclose(fitted.predict_xy(t), exact, atol=.04)
    if reference:
        original = getattr(reference, name)(*parameters)
        assert_allclose(model.predict_xy(t.reshape(5, 36)), original.predict_xy(t.reshape(5, 36)))
        assert_allclose(model.predict_xy(.75), original.predict_xy(.75))
        assert_allclose(model.residuals(data), original.residuals(data), rtol=2e-5, atol=4e-7)
        try:
            upstream = type(original).from_estimate(data)
        except TypeError as error:
            # Some NumPy eigensolvers return a complex dtype for a real conic.
            assert name == 'EllipseModel' and 'complex' in str(error)
        else:
            assert_allclose(fitted.center, upstream.center, atol=1e-9)
            assert_allclose(fitted.predict_xy(t), upstream.predict_xy(t), atol=1e-9)
    with pytest.warns(FutureWarning):
        assert model.estimate(data)
    assert_allclose(model.center, fitted.center)


@pytest.mark.parametrize('name, parameters', [
    ('CircleModel', ((0., 1.), 2.)),
    ('EllipseModel', ((0., 1.), (5., 2.), .42)),
])
def test_metadata_and_failed_estimation(name, parameters):
    family = getattr(measure, name)
    t = np.arange(10, dtype=np.float32)
    data = family(*parameters).predict_xy(t)
    marked = data.view(np.dtype(data.dtype, metadata={'unit': 'xy'}))
    fitted = family.from_estimate(marked)
    assert_allclose(fitted.center, parameters[0], atol=1e-7)
    if reference:
        try:
            upstream = getattr(reference, name).from_estimate(marked)
        except TypeError as error:
            assert name == 'EllipseModel' and 'complex' in str(error)
        else:
            assert_allclose(fitted.center, upstream.center, atol=1e-7)
    assert not family.from_estimate(np.zeros((6, 2)))
    with pytest.warns(FutureWarning):
        empty = family()
    with pytest.raises(ValueError, match='params'):
        empty.predict_xy(0.)


@pytest.mark.parametrize('ndim', [2, 3, 5])
@pytest.mark.parametrize('n', [2, 17])
def test_line_model(ndim, n):
    origin = np.arange(ndim, dtype=float)
    direction = np.arange(1, ndim + 1, dtype=float)
    data = origin + np.linspace(0, 6, n)[:, None]*direction
    model = measure.LineModelND.from_estimate(data)
    assert_allclose(model.residuals(data), 0, atol=1e-13)
    assert_allclose(model.predict(data[:, -1], axis=-1), data, atol=1e-13)
    assert_allclose(model.predict_y(data[:, 0]), data[:, 1])
    assert_allclose(model.predict_x(data[:, 1]), data[:, 0], atol=1e-13)
    if reference:
        expected = reference.LineModelND.from_estimate(data)
        assert_allclose(model.origin, expected.origin)
        assert_allclose(model.direction, expected.direction)
        assert_allclose(model.predict(data[:, 0]), expected.predict(data[:, 0]), atol=1e-13)


class OffsetModel:
    def __init__(self, value):
        self.value = value

    @classmethod
    def from_estimate(cls, x, y):
        return cls(np.mean(y - x))

    def residuals(self, x, y):
        return y - x - self.value


@pytest.mark.parametrize('initial', [None, np.arange(20) < 10])
def test_ransac_protocol_callbacks_and_rng(initial):
    x = np.arange(20.)
    y = x + 2
    y[::5] += 6

    def run(function):
        generator = np.random.default_rng(41)
        events = []

        def valid_data(a, b):
            events.append(('data', a.tolist(), b.tolist()))
            return True

        def valid_model(model, a, b):
            events.append(('model', model.value, len(a), len(b)))
            return model.value < 7

        model, inliers = function(
            (x, y), OffsetModel, 4, .15, valid_data, valid_model, max_trials=60,
            stop_probability=.999, rng=generator, initial_inliers=initial,
        )
        return model.value, inliers, events, generator.bit_generator.state

    actual = run(measure.ransac)
    assert actual[0] == 2.
    assert_array_equal(actual[1], x % 5 != 0)
    if reference:
        expected = run(reference.ransac)
        assert actual[0] == expected[0]
        assert_array_equal(actual[1], expected[1])
        assert actual[2:] == expected[2:]


def test_equal_axis_ellipse():
    t = np.arange(12) * (2 * np.pi / 12)
    points = np.column_stack((2 + 4 * np.cos(t), -3 + 4 * np.sin(t)))
    fit = measure.EllipseModel.from_estimate(points)
    assert isinstance(fit, measure.EllipseModel)
    assert_allclose(fit.center, [2, -3], atol=1e-13)
    assert_allclose(fit.axis_lengths, [4, 4], atol=1e-13)
    assert_allclose(fit.residuals(points), 0, atol=1e-13)
    if reference:
        circle = reference.CircleModel.from_estimate(points)
        assert_allclose(fit.center, circle.center, atol=1e-13)
        assert_allclose(fit.axis_lengths, [circle.radius] * 2, atol=1e-13)


def test_ransac_native_circle():
    t = np.linspace(0, 6, 160)
    points = np.column_stack((1 + 4*np.cos(t), 2 + 4*np.sin(t)))
    points += np.random.default_rng(331).normal(0, .01, points.shape)
    points[::7] += 2
    model, actual = measure.ransac(points, measure.CircleModel, 4, .08, rng=73)
    assert type(model) is measure.CircleModel
    assert_allclose(model.center, [1, 2], atol=.01)
    assert_allclose(model.radius, 4, atol=.01)
    if reference:
        low, expected = reference.ransac(points, reference.CircleModel, 4, .08, rng=73)
        assert_array_equal(actual, expected)
        assert_allclose(model.center, low.center)
        assert_allclose(model.radius, low.radius)


def test_live_data_list():
    x = np.arange(10.)
    y = x + 3

    def run(function):
        arrays = [x, y + 1]
        def update(*args):
            arrays[1] = y
            return True
        model, inliers = function(arrays, OffsetModel, 3, .5, is_data_valid=update, rng=813)
        return model.value, inliers

    value, inliers = run(measure.ransac)
    assert value == 3
    assert_array_equal(inliers, np.ones(10, bool))
    if reference:
        expected, mask = run(reference.ransac)
        assert value == expected
        assert_array_equal(inliers, mask)
