import numpy as np
import pytest

import slimcv as cv


@pytest.fixture(autouse=True)
def cpu_backend(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")


@pytest.mark.parametrize("shape,sigma,mode,truncate", [
    ((29, 37), 1.0, "nearest", 4.0),
    ((73, 101), 0.875, "reflect", 3.0),
])
def test_gaussian_precision_separates_branches_and_coalesces_only_equal_nodes(shape, sigma, mode, truncate):
    p = cv.Pipeline()
    x = p.input()
    options = dict(sigma=sigma, mode=mode, truncate=truncate)
    default = p.gaussian(x, **options)
    fast = p.gaussian(x, **options, precision="fast")
    precise = p.gaussian(x, **options, precision="precise")
    plan = p.compile(fast, default, precise, fast)
    data = np.random.default_rng(427).random(shape, dtype=np.float32)
    expected = cv._core.gaussian(data, **options)
    approx, implicit, explicit, repeated = plan.run(data)
    assert approx is repeated and not np.shares_memory(implicit, explicit)
    for exact in (implicit, explicit):
        np.testing.assert_array_equal(exact.view(np.uint32), expected.view(np.uint32))
    assert approx.shape == shape and approx.dtype == np.float32
    np.testing.assert_allclose(approx, expected, rtol=2e-6, atol=0)
    assert np.any(approx != expected)
    report = plan.explain()
    assert "precision=fast" in report and "precision=precise" in report and "cse=1 " in report

    direct = p.compile(fast)
    out = np.empty_like(data)
    assert direct.run_into(out, data) is out
    np.testing.assert_array_equal(out, approx)
    np.testing.assert_array_equal(direct.run(data[:, ::-1]), direct.run(data[:, ::-1].copy()))


def test_fast_gaussian_uses_the_intermediate_layout_and_validates_even_zero_sigma():
    p = cv.Pipeline()
    x = p.input()
    with pytest.raises(ValueError, match="precision"):
        p.gaussian(x, precision="float32")
    with pytest.raises(TypeError):
        p.gaussian(x, precision=None)
    fast = p.gaussian(x, sigma=0, precision="fast")
    direct = p.compile(fast)
    for shape, dtype in [((5, 6), np.uint8), ((5, 6), np.float64), ((30,), np.float32), ((2, 3, 5), np.float32)]:
        bad = np.ones(shape, dtype)
        with pytest.raises(ValueError):
            direct.run(bad)
        out = np.full(shape, -1, np.float32)
        with pytest.raises(ValueError):
            direct.run_into(out, bad)
        assert np.all(out == -1)

    data = np.random.default_rng(73).random((13, 23))
    converted = p.gaussian(p.float32(x), sigma=0, mode="reflect", precision="fast")
    result = p.compile(converted).run(data)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, data.astype(np.float32))
    with pytest.raises(ValueError):
        p.compile(p.gaussian(p.float64(x), precision="fast")).run(result)
    with pytest.raises(ValueError, match="sigma"):
        p.compile(p.gaussian(x, sigma=-1, precision="fast")).run(result)


def test_fast_gaussian_fanout_preserves_strict_mask_comparisons():
    p = cv.Pipeline()
    x = p.input()
    blur = p.gaussian(x, mode="reflect", precision="fast")
    data = np.random.default_rng(137).random((83, 117), dtype=np.float32)
    fast = p.compile(blur).run(data)
    precise = cv._core.gaussian(data, mode="reflect")
    masks, expected = [], []
    for name in ("sobel", "scharr"):
        edge = cv._core.gradient(fast, name)
        other = cv._core.gradient(precise, name)
        # Place the strict comparison between the results so a precise-only
        # fused path cannot accidentally pass by yielding a similar image.
        i = np.abs(edge - other).argmax()
        limit = (float(edge.flat[i]) + float(other.flat[i])) / 2
        masks.append(p.greater(getattr(p, name)(blur), limit))
        expected.append(edge > limit)
    for actual, mask in zip(p.compile(*masks).run(data), expected, strict=True):
        np.testing.assert_array_equal(actual, mask)
