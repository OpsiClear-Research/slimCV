import numpy as np
import pytest

from slimcv.segmentation import random_walker


def _conductances(image, spacing, beta):
    field = image / 255.0 if image.dtype == np.uint8 else image
    scale = -beta / (10 * field.std())
    for axis, distance in enumerate(spacing):
        yield np.exp(scale * (np.diff(field, axis=axis) / distance) ** 2) + 1e-10


def _dirichlet_solution(image, markers, spacing, beta):
    # Explicit undirected adjacency and a direct solve, independent of the CG stencil.
    vertices = np.arange(image.size).reshape(image.shape)
    adjacency = np.zeros((image.size, image.size))
    for axis, weights in enumerate(_conductances(image, spacing, beta)):
        start = (slice(None),) * axis
        u = vertices[start + (slice(None, -1),)]
        v = vertices[start + (slice(1, None),)]
        adjacency[u, v] = adjacency[v, u] = weights
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    seeds = markers.ravel()
    classes = np.unique(seeds[seeds > 0])
    probabilities = (seeds[:, None] == classes).astype(float)
    unknown = seeds == 0
    probabilities[unknown] = np.linalg.solve(
        laplacian[np.ix_(unknown, unknown)], adjacency[unknown] @ probabilities
    )
    return probabilities.T.reshape((classes.size, *image.shape))


@pytest.mark.parametrize('shape, spacing', [
    ((13,), (0.65,)),
    ((2, 3, 2, 4), (0.7, 1.25, 1.9, 0.8)),
    ((1, 3, 1, 5), (4.5, 0.7, 3.5, 1.2)),
])
def test_walker_anisotropic_probabilities_and_seed_order(shape, spacing):
    data = np.random.default_rng(823).integers(256, size=shape, dtype=np.uint8)
    markers = np.zeros(shape, dtype=np.int16)
    markers.ravel()[[0, 3, -2, -1]] = [47, 103, 5, 47]
    expected = _dirichlet_solution(data, markers, spacing, beta=4.2)
    options = dict(beta=4.2, spacing=spacing, tol=1e-12)
    actual = random_walker(data, markers, return_full_prob=True, **options)
    labels = random_walker(data, markers, **options)
    assert actual.dtype == np.float64 and actual.shape == (3, *shape)
    assert labels.dtype == markers.dtype and labels.shape == shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-10)
    np.testing.assert_array_equal(labels, expected.argmax(axis=0) + 1)


def test_walker_dense_4d_satisfies_flux_balance_across_all_axes():
    data = np.random.default_rng(232).random((4, 7, 7, 8))
    markers = np.zeros_like(data, dtype=np.uint16)
    markers.ravel()[[0, 176, -1]] = [14, 8, 31]
    spacing = (0.8, 1.1, 0.6, 1.6)
    probabilities = random_walker(data, markers, beta=5, tol=1e-11, spacing=spacing,
                                  return_full_prob=True)
    divergence = np.zeros_like(probabilities)
    for axis, weights in enumerate(_conductances(data, spacing, beta=5), start=1):
        flux = weights * np.diff(probabilities, axis=axis)
        divergence += np.diff(flux, axis=axis, prepend=0.0, append=0.0)
    np.testing.assert_allclose(divergence[:, markers == 0], 0, atol=1e-10)
    np.testing.assert_allclose(probabilities.sum(axis=0), 1, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(probabilities[:, markers > 0], np.eye(3)[:, [1, 0, 2]])


@pytest.mark.parametrize('rank', [1, 4])
def test_walker_equal_votes_prefer_the_smallest_seed_value(rank):
    shape = (3,) * rank
    data = np.arange(3**rank, dtype=np.float32).reshape(shape)
    markers = np.full(shape, 97, dtype=np.int32)
    center = (1,) * rank
    markers[center] = 0
    for axis in range(rank):
        markers[center[:axis] + (2,) + center[axis + 1:]] = 6
    probabilities = random_walker(data, markers, beta=0, return_full_prob=True)
    np.testing.assert_allclose(probabilities[(slice(None), *center)], [0.5, 0.5], atol=1e-15)
    assert random_walker(data, markers, beta=0)[center] == 1


def test_walker_validates_spatial_shape_and_spacing_including_singletons():
    data = np.arange(12, dtype=np.float64).reshape(1, 2, 3, 2)
    labels = np.zeros_like(data, dtype=np.int32)
    labels.flat[0], labels.flat[-1] = 1, 2
    with pytest.raises(ValueError, match='spacing incorrect length'):
        random_walker(data, labels, spacing=(1, 1, 1))
    with pytest.raises(NotImplementedError, match='random_walker'):
        random_walker(data, labels, spacing=(1, 1, 1, 0))
    with pytest.raises(NotImplementedError, match='random_walker'):
        random_walker(data, labels.reshape(2, 1, 3, 2))
    with pytest.raises(NotImplementedError, match='random_walker'):
        random_walker(data, labels, channel_axis=-1)
    with pytest.raises(NotImplementedError, match='random_walker'):
        random_walker(data[None], labels[None])
