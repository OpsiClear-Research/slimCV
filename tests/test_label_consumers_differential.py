"""Connected-component decisions, border masks and sparse label maps."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from slimcv import morphology, segmentation

ref_morphology = pytest.importorskip("skimage.morphology")
ref_segmentation = pytest.importorskip("skimage.segmentation")


@pytest.mark.parametrize("name", ["remove_small_objects", "remove_small_holes"])
@pytest.mark.parametrize("connectivity", [1, 3])
def test_inclusive_size_cutoff_across_singleton_axis(name, connectivity):
    mask = np.zeros((2, 1, 4, 7), dtype=bool)
    mask[0, 0, 0, :2] = True
    mask[1, 0, 1, 2] = True  # Touches the pair across three axes only.
    mask[1, 0, 3, 3:6] = True
    image = (~mask if name == "remove_small_holes" else mask)[::-1, ..., ::-1]
    for size in (1, 2, 3):
        expected = getattr(ref_morphology, name)(image, max_size=size, connectivity=connectivity)
        actual = getattr(morphology, name)(image, max_size=size, connectivity=connectivity)
        assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16])
@pytest.mark.parametrize("strided", [False, True])
def test_relabel_sparse_maps_at_output_dtype_limit(dtype, strided):
    labels = np.array([[7, 0, 42], [9, 42, 7]], dtype=dtype)
    if strided:
        labels = labels.T[::-1]
    queries = np.array([0, 7, 8, 9, 42], dtype=dtype)[::-1]
    for delta in (-1, 0, 1):
        # Three distinct nonzero labels: 0 must not consume an offset.
        offset = np.iinfo(dtype).max + delta - 2
        expected, fw, inv = ref_segmentation.relabel_sequential(labels, offset=offset)
        actual, forward, inverse = segmentation.relabel_sequential(labels, offset=offset)
        assert_array_equal(actual, expected, strict=True)
        assert_array_equal(forward[queries], fw[queries], strict=True)
        assert_array_equal(inverse[actual], inv[expected], strict=True)


@pytest.mark.parametrize("masked", [False, True])
def test_clear_border_uses_connected_components_not_repeated_label_ids(masked):
    labels = np.zeros((7, 9), dtype=np.int16)
    labels[0, 0] = labels[1, 1] = labels[2, 2] = 4
    labels[2, 3] = 8  # Touching the diagonal does not merge unequal labels.
    labels[4, 5:7] = 4
    mask = np.ones_like(labels, dtype=bool)
    mask[4, 6] = False
    labels = labels[::-1, ::-1]
    # With a mask even a buffer wider than the image is ignored.
    options = dict(mask=mask[::-1, ::-1], buffer_size=10) if masked else dict(buffer_size=0)
    expected = ref_segmentation.clear_border(labels, bgval=-9, **options)
    actual = segmentation.clear_border(labels, bgval=-9, **options)
    assert_array_equal(actual, expected, strict=True)
