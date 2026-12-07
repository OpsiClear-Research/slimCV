"""Portable golden-angle parity through the installed public backend."""

import pytest

from order_angles_golden_ratio_contract import cases, fixture


RECIPES = {row["id"]: row for row in cases()}
ORDINARY_CASES = ("singleton-zero", "dtype-float32", "eight", "sixteen")


@pytest.fixture
def strict_backend():
    import slimcv
    return slimcv


def test_golden_installed_public_and_hot_swap(strict_backend, monkeypatch):
    import numpy as np
    original = pytest.importorskip("skimage.transform")
    theta = np.array([120., 5., 75.])
    expected = list(original.order_angles_golden_ratio(theta))
    monkeypatch.setattr(original, "order_angles_golden_ratio", lambda _: pytest.fail("called the reference"))
    actual = strict_backend.transform.order_angles_golden_ratio(theta)
    assert iter(actual) is actual
    assert list(actual) == expected


@pytest.mark.parametrize("case", ORDINARY_CASES)
def test_golden_installed_ordinary_parity(case, strict_backend):
    import numpy as np
    original = pytest.importorskip("skimage.transform").order_angles_golden_ratio

    args, options = fixture(RECIPES[case], np)
    before = args[0].tobytes()
    expected = list(original(*args, **options))
    actual = list(strict_backend.transform.order_angles_golden_ratio(*args, **options))
    assert actual == expected
    assert all(type(index) is np.int64 for index in actual)
    assert sorted(actual) == list(range(len(args[0])))
    assert args[0].tobytes() == before


def test_golden_installed_reads_remaining_angles_live(strict_backend):
    import numpy as np
    original = pytest.importorskip("skimage.transform").order_angles_golden_ratio

    (theta,), options = fixture(RECIPES["three"], np)
    reference_theta = theta.copy()
    expected = original(reference_theta, **options)
    actual = strict_backend.transform.order_angles_golden_ratio(theta, **options)
    assert next(actual) == next(expected) == 0
    theta[1] = reference_theta[1] = 5.0
    assert list(actual) == list(expected) == [2, 1]


def test_golden_installed_preserves_deferred_list_error(strict_backend):
    import numpy as np
    original = pytest.importorskip("skimage.transform").order_angles_golden_ratio

    args, options = fixture(RECIPES["list-lazy-fancy-index-error"], np)
    expected = original(*args, **options)
    actual = strict_backend.transform.order_angles_golden_ratio(*args, **options)
    assert next(actual) == next(expected) == 0
    with pytest.raises(TypeError) as expected_error:
        next(expected)
    with pytest.raises(TypeError) as actual_error:
        next(actual)
    assert str(actual_error.value) == str(expected_error.value)
    with pytest.raises(StopIteration):
        next(actual)


def test_unsupported_angles_are_rejected_on_first_resume(strict_backend):
    import numpy as np
    iterator = strict_backend.transform.order_angles_golden_ratio(np.arange(17.))
    with pytest.raises(ValueError):
        next(iterator)
