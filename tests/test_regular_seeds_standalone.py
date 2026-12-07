import importlib.util
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import slimcv


def test_regular_seeds_standalone_no_skimage():
    program = textwrap.dedent("""\
        import sys

        class NoSkimage:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] == 'skimage':
                    raise ModuleNotFoundError("Blocked skimage", name='skimage')

        sys.meta_path.insert(0, NoSkimage())
        import numpy as np
        import slimcv

        slimcv.set_fallback_enabled(False)
        out = slimcv.util.regular_seeds((8, 12), 6, dtype=np.int32)
        assert out.shape == (8, 12)
        assert out.dtype == np.int32
        assert np.count_nonzero(out) == 6
        assert sorted(np.unique(out[out > 0]).tolist()) == [1, 2, 3, 4, 5, 6]
        assert 'skimage' not in sys.modules
        """)
    subprocess.run([sys.executable, "-c", program], check=True)


def test_regular_seeds_matches_skimage():
    if importlib.util.find_spec("skimage") is None:
        pytest.skip("scikit-image not installed in lean environment")
    from skimage.util import regular_seeds as sk_regular_seeds

    slimcv.set_fallback_enabled(False)
    for shape, n_points, dtype in [
        ((10, 10), 4, int),
        ((15, 21), 9, np.int64),
        ((6, 7, 8), 12, np.uint16),
    ]:
        actual = slimcv.util.regular_seeds(shape, n_points, dtype=dtype)
        expected = sk_regular_seeds(shape, n_points, dtype=dtype)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
