import warnings

import numpy as np
import pytest

from slimcv import _core, morphology


def check_reconstruction(seed, mask, method, expected, footprint=None, offset=None, zero=None):
    fp = np.ones((3,) * seed.ndim, dtype=bool) if footprint is None else footprint.astype(bool)
    center = np.array(fp.shape, dtype=np.uintp) // 2 if offset is None else offset.astype(np.uintp)
    fp[tuple(center)] = False
    heap, info = _core.reconstruction_run(seed, mask, fp, center, int(method == "erosion"), zero, 5)
    assert info["queue"] == 5 and not info["parallel_flood"]

    actual = morphology.reconstruction(seed, mask, method=method, footprint=footprint, offset=offset)
    assert actual.dtype == heap.dtype
    assert actual.shape == seed.shape and actual.strides == heap.strides
    assert not actual.flags.owndata and actual.base.flags.owndata
    assert actual.base.shape == heap.shape and actual.base.dtype == heap.dtype
    assert actual.base.tobytes() == heap.tobytes()

    pad = seed.max() if method == "erosion" else seed.min()
    if pad == 0 and zero is not None:
        pad = -0.0 if zero else 0.0
    owner = np.full(heap.shape, pad, dtype=heap.dtype)
    inside = tuple(slice(int(start), int(start) + length) for start, length in zip(center, seed.shape))
    owner[inside] = expected
    assert actual.base.tobytes() == owner.tobytes()
    assert actual.tobytes() == owner[inside].tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method,sign", [("dilation", 1), ("erosion", -1)])
def test_equal_fill_and_residual_contour(dtype, method, sign):
    seed = sign * np.arange(1, 25, dtype=dtype).reshape(4, 6)
    for mask in (seed, seed.copy()):
        check_reconstruction(seed, mask, method, seed)
    for weakest in (24, 25):
        mask = np.full_like(seed, sign * (weakest + 3))
        mask[2, 1] = sign * weakest
        check_reconstruction(seed, mask, method, np.full_like(seed, sign * 24))

    # Each bridge is at the opposite end of the next corridor. Reaching
    # the bottom corridor requires propagation after the backward pass.
    seed = np.full((7, 9), sign, dtype=dtype)
    seed[0, 0] = sign * 9
    mask = np.full_like(seed, sign)
    for row in range(mask.shape[0]):
        level = sign * (9 - row // 2)
        if row % 2:
            mask[row, -1 if row % 4 == 1 else 0] = level
        else:
            mask[row, :] = level
    check_reconstruction(seed, mask, method, mask)


@pytest.mark.parametrize("method,sign", [("dilation", 1), ("erosion", -1)])
def test_directed_and_off_center_footprints(method, sign):
    seed = np.full((3, 6), float(sign))
    seed[1, 2] = sign * 6
    mask = np.full_like(seed, sign * 8)
    fp = np.zeros((3, 3), dtype=bool)
    fp[1, 2] = True
    expected = seed.copy()
    expected[1, 2:] = sign * 6
    check_reconstruction(seed, mask, method, expected, fp)

    for footprint, offset, region in [
        ([0, 1], 0, slice(2, None)),
        ([0, 1, 0], 2, slice(None, 3)),
        ([0, 1, 0], 1, slice(2, 3)),
    ]:
        expected = seed[1].copy()
        expected[region] = sign * 6
        check_reconstruction(seed[1], mask[1], method, expected,
                             np.array(footprint, dtype=bool), np.array([offset]))


@pytest.mark.parametrize("footprint_shape", [(3, 3), (2, 5)])
@pytest.mark.parametrize("method,sign", [(0, 1), (1, -1)])
def test_native_eight_outgoing_offsets_at_a_corner(footprint_shape, method, sign):
    seed = np.full((3, 4), float(sign))
    seed[-1, -1] = sign * 6
    mask = np.full_like(seed, sign * 8)
    fp = np.ones(footprint_shape, dtype=bool)
    fp[0, 0] = False
    if fp.size == 10:
        fp[0, -1] = False
    assert fp.sum() == 8
    corner = np.zeros(2, dtype=np.uintp)
    # Every outgoing offset points out of the image at the only marker.
    owner = np.full(tuple(n + f - 1 for n, f in zip(seed.shape, fp.shape)), float(sign))
    owner[:seed.shape[0], :seed.shape[1]] = seed
    for queue in (0, 5):
        actual, _ = _core.reconstruction_run(seed, mask, fp, corner, method, None, queue)
        assert actual.tobytes() == owner.tobytes()


@pytest.mark.parametrize("seed_type,mask_type", [(np.float32, np.float64), (np.float64, np.float32),
                                                  (np.float32, np.float32), (np.float64, np.float64)])
@pytest.mark.parametrize("method,sign", [("dilation", 1), ("erosion", -1)])
def test_mixed_types_and_signed_strides(seed_type, mask_type, method, sign):
    seed = np.full((4, 7), float(sign), dtype=seed_type)[::-1, ::-1]
    mask = np.full(seed.shape, sign * 6, dtype=mask_type)[::-1]
    seed[1, 5] = sign * 5
    mask[1:3, 2:4] = sign * 3
    expected = np.full_like(mask, sign * 5)
    expected[1:3, 2:4] = sign * 3
    check_reconstruction(seed, mask, method, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["dilation", "erosion"])
def test_zero_representative_in_padded_owner(dtype, method):
    from skimage.morphology import reconstruction

    seed = np.array([[-0., 0., 1.], [0., -0., 2.]], dtype=dtype)
    mask = seed.copy()
    mask[0, :2] = [0., -0.]
    expected = reconstruction(seed, mask, method=method)
    check_reconstruction(seed, mask, method, expected, zero=bool(np.signbit(expected[0, 0])))


def test_shape_warning_observes_completed_reconstruction():
    seed = np.arange(1., 7.).reshape(2, 3)
    expected = seed.copy()
    probe = np.empty((4, 5))
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        probe.shape = np.array(probe.shape)
    events = []

    def on_warning(message, category, *args, **kwargs):
        events.append((category, str(message)))
        seed.fill(20.)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = on_warning
        result = morphology.reconstruction(seed, seed)
    assert events == [(warning.category, str(warning.message)) for warning in observed]
    np.testing.assert_array_equal(result, expected)


def test_zero_truth_revalidates_base_chain():
    root = np.arange(1., 13.)
    mask = root.reshape(3, 4)
    seed = mask.copy()

    class ChangeOwner:
        def __bool__(self):
            root.flags.writeable = False
            return False

    with pytest.raises(ValueError, match="metadata changed"):
        _core.reconstruction_run(seed, mask, np.ones((3, 3), dtype=bool),
                                 np.array([1, 1], dtype=np.uintp), 0, ChangeOwner())
    np.testing.assert_array_equal(mask, seed)


@pytest.mark.parametrize("name", ["h_maxima", "h_minima"])
def test_h_extrema_span_and_thresholds(name):
    from skimage import morphology as reference

    image = np.array([[2., 0., 2., 1.], [1., 4., 1., 0.], [3., 0., 3., 1.]])[::-1]
    for height in (1.5, np.nextafter(4., 0.), 4., np.nextafter(4., np.inf)):
        actual = getattr(morphology, name)(image, height)
        assert actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, getattr(reference, name)(image, height))
