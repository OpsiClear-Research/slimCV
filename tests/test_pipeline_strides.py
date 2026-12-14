import numpy as np
import pytest

import slimcv as cv


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_transposed_strips_respect_signed_pitches_planes_and_partial_rows(dtype, monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    p = cv.Pipeline()
    x = p.input()
    plans = (p.compile(p.clamp(x)),
             p.compile(p.invert(p.clamp(p.add(p.scale(x, 1.5), -0.25)))),
             p.compile(p.add(p.scale(x, 1 + 2**-24), -(1 + 2**-30))))
    owner = np.linspace(-1, 2, 3 * 349 * 263, dtype=dtype).reshape(3, 349, 263)
    # Padded columns, a singleton between active axes and an odd plane
    # length. Neither outer planes nor partition ends are SIMD padding.
    data = owner[:, :, 3:-3].transpose(0, 2, 1)[:, :, None, :]
    data[:, 1::13, :, 2::19] = -0.
    unsigned = np.uint32 if dtype == np.float32 else np.uint64
    signaling = 0x7f800123 if dtype == np.float32 else 0x7ff0000000000123
    data.view(unsigned)[:, 7::23, :, 3::37] = signaling
    before = owner.tobytes()
    data.flags.writeable = False
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(2 if cv._core.has_openmp else 1)
        for view in (data, data[::-1, ::-1, :, ::-1], data[:, ::-1, :, ::2], data[:, :, :, ::-2]):
            dense = np.ascontiguousarray(view)
            for plan in plans:
                expected = plan.run(dense)
                actual = plan.run(view)
                assert actual.dtype == dtype and actual.shape == view.shape
                assert actual.flags.owndata and actual.flags.c_contiguous
                assert not np.shares_memory(actual, owner)
                assert actual.tobytes() == expected.tobytes()
    finally:
        cv.set_num_threads(previous)
    assert owner.tobytes() == before


def test_signed_affine_rows_preserve_stage_order_rounding_and_tails(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    p = cv.Pipeline()
    x = p.input()
    # Multiplication rounds to 1 for the first value. An FMA would leave
    # a nonzero residue, observable before clipping or inversion.
    eps = np.finfo(np.float32).eps
    affine = p.add(p.scale(x, 1.0 - float(eps)), -1.0)
    clipped = p.clamp(affine)
    plans = [p.compile(y) for y in (affine, clipped, p.invert(affine), p.invert(clipped),
                                    p.add(p.invert(clipped), 0.125))]
    owner = np.linspace(-1, 3, 7 * 191, dtype=np.float32).reshape(7, 191)
    owner[:, ::17] = 1 + eps
    owner.view(np.uint32)[:, 9::31] = 0xffc12345
    before = owner.tobytes()
    # Full and partial blocks, pitched rows, both pair directions. The
    # last selected pixel can be the very last float in the allocation.
    for view in (owner[::-1, ::2], owner[::-1, 2::2], owner[:, ::-2],
                 owner[::-1, 1::-1], owner[::-1, 3:], owner[:, :67][:, ::-1]):
        dense = np.ascontiguousarray(view)
        expected = dense * np.float32(1 - eps) - np.float32(1)
        clipped_values = np.clip(expected, 0, 1)
        inverted = 1 - clipped_values
        for plan, reference in zip(plans, (expected, clipped_values, 1 - expected, inverted, inverted + 0.125)):
            assert plan.run(view).tobytes() == reference.tobytes()
    assert owner.tobytes() == before


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided_runs_stop_before_pitch_gaps_and_ignore_singletons(dtype, monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.add(p.scale(x, 1.25), -0.125))
    owner = np.arange(5 * 11 * 130, dtype=dtype).reshape(5, 11, 130)
    planes = np.ndarray((5, 9, 1, 130), dtype=dtype, buffer=owner,
                        strides=(*owner.strides[:-1], np.iinfo(np.intp).min, owner.itemsize))
    for disabled in (True, False):
        if disabled:
            monkeypatch.setenv("SLIMCV_DISABLE_SIMD", "1")
        else:
            monkeypatch.delenv("SLIMCV_DISABLE_SIMD", raising=False)
        for view in (planes[:, :, :, ::2], planes[::-1, ::-1, :, ::-1], planes[:, ::-1, :, ::-2],
                     planes[:, :, :, ::-2], np.broadcast_to(planes[:, :1, :, :1], planes.shape)):
            result = plan.run(view)
            np.testing.assert_array_equal(result, view * 1.25 - 0.125)
