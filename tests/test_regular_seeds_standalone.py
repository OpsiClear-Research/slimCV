import subprocess
import sys
import textwrap

import numpy as np
import pytest
import slimcv

try:
    from skimage.util import regular_seeds as reference
except ModuleNotFoundError:
    reference = None


def test_regular_seeds_standalone_no_skimage():
    program = textwrap.dedent("""
        import sys

        class NoUpstream:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('skimage', 'scipy', 'networkx', 'matplotlib'):
                    raise AssertionError(f"unexpected import of {fullname}")

        sys.meta_path.insert(0, NoUpstream())
        import numpy as np
        import slimcv
        from slimcv.util import regular_seeds
        assert regular_seeds is slimcv.util.regular_seeds
        from pathlib import Path
        assert Path(slimcv.__file__).resolve().is_relative_to(Path(__ROOT__))
        labels = np.array([[0, 1], [1, 1]], np.int32)
        rag = slimcv.graph.rag_mean_color(np.zeros((2, 2, 3)), labels)
        assert rag.has_edge(0, 1)
        assert slimcv.graph.pixel_graph(labels)[0].shape == (4, 4)
        assert slimcv.restoration.denoise_tv_chambolle(labels).shape == labels.shape
        out = regular_seeds((8, 12), 6, dtype=np.int32)
        assert out.shape == (8, 12) and out.dtype == np.int32
        assert sorted(out[out > 0].tolist()) == list(range(1, 7))
        image = np.arange(36, dtype=np.uint8).reshape(6, 6)
        assert slimcv.segmentation.watershed(image, 4).shape == image.shape
        slimcv.util.montage([image], rescale_intensity=True)
        slimcv.util.random_noise(image, rng=17)
        slimcv.exposure.equalize_adapthist(image)
        slimcv.registration.phase_cross_correlation(image, image)
    """)
    from pathlib import Path
    program = program.replace("__ROOT__", repr(str(Path(__file__).resolve().parents[1])))
    subprocess.run([sys.executable, "-B", "-c", program], check=True)


@pytest.mark.parametrize("shape,points,steps", [((10, 10), 4, (5, 5)), ((15, 21), 9, (6, 6)),
                                                ((6, 7, 8), 12, (3, 3, 3))])
@pytest.mark.parametrize("dtype", [int, np.uint16, np.int64, np.float16, np.float32, bool])
def test_regular_seeds(shape, points, steps, dtype):
    actual = slimcv.util.regular_seeds(shape, points, dtype=dtype)
    grid = tuple(slice(int((np.prod(shape) / points)**(1 / len(shape)) // 2), None, step) for step in steps)
    expected = np.zeros(shape, dtype=dtype)
    expected[grid] = np.arange(1, expected[grid].size + 1).reshape(expected[grid].shape)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    if reference:
        np.testing.assert_array_equal(actual, reference(shape, points, dtype=dtype))
