"""Nearest-site order and inclusive/exclusive Euclidean boundaries in the public APIs."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from slimcv import morphology, segmentation

ndi = pytest.importorskip("scipy.ndimage")
reference = pytest.importorskip("skimage.morphology")


@pytest.mark.parametrize("shape,spacing,dtype", [
    ((5,), (1.5,), np.uint8),
    ((3, 5), (.75, .5), np.int16),
    ((3, 1, 5), (.5, 4., .75), np.uint64),
    ((3, 1, 3, 5), (1., 4., .5, .5), np.int64),
])
def test_expand_labels_at_anisotropic_voronoi_tie(shape, spacing, dtype):
    labels = np.zeros(shape, dtype=dtype)
    labels.flat[0] = np.iinfo(dtype).max
    labels.flat[-1] = np.iinfo(dtype).min if labels.dtype.kind == "i" else 7
    labels = labels[..., ::-1]
    labels.flags.writeable = False
    # The center is equidistant from opposite sites. In multiple dimensions
    # the seed chosen by SciPy's feature transform need not be first in C order.
    distances, indices = ndi.distance_transform_edt(labels == 0, sampling=spacing, return_indices=True)
    midpoint = distances[tuple(n // 2 for n in shape)]
    nearest = labels[tuple(indices)]
    for distance in (np.nextafter(midpoint, 0.), midpoint, np.nextafter(midpoint, np.inf)):
        expected = np.where(distances <= distance, nearest, dtype(0))
        actual = segmentation.expand_labels(labels, distance, spacing=spacing)
        assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("name,fill", [
    ("isotropic_erosion", 255), ("isotropic_dilation", 0),
    ("isotropic_opening", 0), ("isotropic_closing", 255),
])
def test_no_site_boundary_after_a_pass_with_strided_output(name, fill):
    image = np.full((3, 1, 5), fill, dtype=np.uint8)
    if name in ("isotropic_opening", "isotropic_closing"):
        # The first pass eliminates the last site. The next EDT then uses
        # SciPy's exterior point (-1, 0, 0), not an infinite distance.
        image[1, 0, 2] = 255 - fill
    image = image[::-1, :, ::-1]
    image.flags.writeable = False
    spacing = (.75, 2., .5)
    for radius in (np.nextafter(spacing[0], 0.), spacing[0]):
        expected = getattr(reference, name)(image, radius, spacing=spacing)
        storage = np.ones((3, 1, 10), dtype=bool)
        out = storage[::-1, :, ::-2]
        result = getattr(morphology, name)(image, radius, spacing=spacing, out=out)
        assert result is out
        assert_array_equal(result, expected, strict=True)
        assert storage[..., ::2].all()
