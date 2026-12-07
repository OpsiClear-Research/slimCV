import json
import subprocess
import sys
import textwrap
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

import slimcv


def test_compare_images_in_standalone_install():
    program = textwrap.dedent("""\
        import sys
        class NoSkimage:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] == 'skimage':
                    raise ModuleNotFoundError("No module named 'skimage'", name='skimage')

        assert 'skimage' not in sys.modules
        sys.meta_path.insert(0, NoSkimage())
        import numpy as np
        import slimcv

        slimcv.set_fallback_enabled(False)
        compare = slimcv.util.compare_images
        u8 = np.arange(256, dtype=np.uint8).reshape(16, 16)
        zeros = np.zeros_like(u8, dtype=np.float64)
        expected = u8 * (1.0 / 255)
        assert compare(u8, zeros).tobytes() == expected.tobytes()
        signed = np.array([[-128, -127], [-2, 127]], dtype=np.int8)
        mask = np.array([[True, False], [True, False]])
        expected = 0.5 * (mask.astype(np.float64) + np.maximum(signed * (1.0 / 127), -1.0))
        assert compare(signed, mask, method='blend').tobytes() == expected.tobytes()
        for dtype in (np.float16, np.float32, np.float64):
            image = u8.astype(dtype)
            expected = np.abs(image[::-1] - image)
            result = compare(image, image[::-1])
            assert result.dtype == expected.dtype and result.tobytes() == expected.tobytes()
        scalar = compare(np.uint16(1), np.uint16(0))
        assert type(scalar) is np.float64 and scalar == 1.0 / 65535
        """)
    subprocess.run([sys.executable, "-c", program], check=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_compare_images_row_layout_ownership_and_exception_delivery(dtype, monkeypatch):
    first = np.arange(45, dtype=dtype).reshape(5, 9)
    second = first.copy()
    first[0, 0] = -0.0
    second[0, 0] = 0.0

    def unexpected(*args, **kwargs):
        pytest.fail("row diff used the packed comparison path")

    monkeypatch.setattr(np, 'require', unexpected)
    monkeypatch.setattr(slimcv._core, 'compare_images', unexpected)
    for other in (second, second[::-1]):
        expected = np.abs(other - first)
        result = slimcv.util.compare_images(first, other)
        assert result.dtype == expected.dtype and result.tobytes() == expected.tobytes()
        assert result.strides == expected.strides and result.base is None
        assert result.flags.owndata and result.flags.writeable
        assert not np.shares_memory(result, first) and not np.shares_memory(result, other)

    first[0, 0] = np.finfo(dtype).max
    second[-1, 0] = -np.finfo(dtype).max
    first[-1, 1] = second[0, 1] = np.inf
    first.flags.writeable = second.flags.writeable = False
    other = second[::-1]

    def observe(operation):
        events = []
        previous = np.seterrcall(lambda error, flags: events.append((error, flags)))
        try:
            with np.errstate(over='call', invalid='call'):
                return operation().tobytes(), events
        finally:
            np.seterrcall(previous)

    expected = observe(lambda: np.abs(other - first))
    assert len(expected[1]) == 2
    assert observe(lambda: slimcv.util.compare_images(first, other)) == expected
    with np.errstate(over='raise', invalid='raise'), pytest.raises(FloatingPointError):
        slimcv.util.compare_images(first, other)


def test_compare_images_diff_admits_only_full_native_rows():
    image = np.arange(24, dtype=np.float64).reshape(4, 6)
    tagged = image.view(np.dtype(np.float64, metadata={'unit': 'gray'}))
    swapped = image.astype(image.dtype.newbyteorder('S'))
    unaligned = np.ndarray(image.shape, np.float64, buffer=bytearray(image.nbytes + 1), offset=1)
    unaligned[...] = image
    for first, second in ((image.T, image.T), (image, image[:, ::-1]), (image, image.astype(np.float32)),
                          (image[:1], image[:1]), (image, tagged), (swapped, swapped), (unaligned, image)):
        assert slimcv._core._compare_images_diff_rows(first, second, 1) is NotImplemented
        expected = np.abs(second - first)
        result = slimcv.util.compare_images(first, second)
        assert result.strides == expected.strides and type(result.base) is type(expected.base)
        assert result.dtype == expected.dtype and result.dtype.metadata == expected.dtype.metadata
        assert result.tobytes() == expected.tobytes()


def test_compare_images_conversion_and_argument_order():
    events = []

    class Image:
        def __init__(self, name, array):
            self.name, self.array = name, array

        @property
        def shape(self):
            events.append(('shape', self.name))
            return self.array.shape

        def __array__(self, dtype=None, copy=None):
            events.append(('array', self.name))
            return self.array

    left = Image('left', np.array([0, 255], np.uint8))
    right = Image('right', np.array([True, False]))
    compare = slimcv.util.compare_images
    np.testing.assert_array_equal(compare(left, right), [1., 1.])
    assert events == [('shape', 'right'), ('shape', 'left'), ('array', 'left'), ('array', 'right')]
    events.clear()
    with pytest.raises(ValueError, match="image0 passed both"):
        compare(left, right, image0=left)
    assert not events
    left.array = left.array.astype(np.complex64)
    with pytest.raises(ValueError, match=r"Cannot convert from complex64 to float64\."):
        compare(left, right)
    assert events == [('shape', 'right'), ('shape', 'left'), ('array', 'left')]
    value = np.multiply(np.int16(-1), 1.0 / 32767, dtype=np.float64)
    with pytest.raises(TypeError) as expected:
        np.maximum(value, -1.0, out=value)
    with pytest.raises(TypeError) as actual:
        compare(np.int16(-1), np.int16(0))
    assert str(actual.value) == str(expected.value)


def test_package_identity_and_native_thread_controls():
    assert slimcv.__version__ == "0.1.0"
    core = import_module("slimcv._core")
    assert core is slimcv._core
    assert core.__package__ == "slimcv"
    core_path = Path(core.__file__).resolve()
    assert core_path.parent.name == "slimcv"
    assert any(core_path.name == f"_core{suffix}" for suffix in EXTENSION_SUFFIXES)
    assert type(slimcv.has_avx2()) is bool

    previous = slimcv.get_num_threads()
    try:
        for count in (1, 2):
            slimcv.set_num_threads(count)
            assert slimcv.get_num_threads() == count
    finally:
        slimcv.set_num_threads(previous)


def test_representative_apis_execute_with_fallback_disabled():
    flat = np.full((16, 16), 0.5)
    mask = np.zeros(flat.shape, dtype=bool)
    mask[4:12, 4:12] = True
    image = mask.astype(np.float64)
    markers = np.zeros(flat.shape, dtype=np.int32)
    markers[0, 0] = 1
    markers[-1, -1] = 2

    previous = slimcv.set_fallback_enabled(False)
    try:
        rgb = np.repeat(flat[..., None], 3, axis=-1)
        np.testing.assert_allclose(slimcv.color.rgb2gray(rgb), flat)
        np.testing.assert_allclose(slimcv.filters.gaussian(flat, sigma=1), flat)
        np.testing.assert_allclose(slimcv.filters.sobel(flat), 0, atol=1e-15)
        otsu_image = mask.astype(np.uint8) * 255
        threshold = slimcv.filters.threshold_otsu(otsu_image)
        np.testing.assert_array_equal(otsu_image > threshold, mask)
        np.testing.assert_allclose(slimcv.exposure.adjust_gamma(flat, gamma=2), 0.25)

        eroded = np.zeros_like(mask)
        eroded[5:11, 5:11] = True
        np.testing.assert_array_equal(slimcv.morphology.binary_erosion(mask), eroded)
        np.testing.assert_array_equal(slimcv.measure.label(mask), mask.astype(np.intp))
        assert slimcv.metrics.mean_squared_error(flat, flat + 1) == 1.0
        resized = slimcv.transform.resize(flat, (8, 8), preserve_range=True)
        np.testing.assert_allclose(resized, np.full((8, 8), 0.5))

        basins = slimcv.segmentation.watershed(flat, markers)
        assert basins.shape == flat.shape
        assert set(np.unique(basins)) == {1, 2}
        np.testing.assert_array_equal(basins[markers != 0], markers[markers != 0])
        path, cost = slimcv.graph.shortest_path(flat, axis=0)
        assert len(path) == flat.shape[0]
        assert cost == 0.0
        np.testing.assert_allclose(slimcv.restoration.denoise_tv_chambolle(flat), flat)
        edges = slimcv.feature.canny(image)
        assert edges.shape == image.shape and edges.dtype == np.dtype(bool)
        assert edges.any()

        rows, cols = slimcv.draw.disk((4, 4), 2, shape=flat.shape)
        assert set(zip(rows, cols)) == {(r, c) for r in range(3, 6) for c in range(3, 6)}
        np.testing.assert_array_equal(slimcv.util.invert(otsu_image), np.bitwise_not(otsu_image))
        checkerboard = slimcv.data.checkerboard()
        assert checkerboard.shape == (200, 200) and checkerboard.dtype == np.uint8
    finally:
        slimcv.set_fallback_enabled(previous)


def test_api_spec_matches_the_public_namespace_and_registries():
    from slimcv.coverage import class_metadata_providers, native_classes, native_functions

    spec_path = Path(__file__).resolve().parents[1] / "spec" / "api.json"
    assert spec_path.is_file()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    entries = {entry["api"]: entry for entry in spec["entries"]}
    assert len(spec["entries"]) == len(entries) == 477

    modules = {name: import_module(f"slimcv.{name}") for name in spec["modules"]}
    assert {api.rsplit(".", 1)[0] for api in entries} == set(modules)
    # This catalog includes the retired data assets alongside the procedural exports.
    for api in tuple(entries):
        if api.startswith("data.") and entries[api]["execution_kind"] == "packaged-asset":
            assert not hasattr(slimcv.data, api.split(".", 1)[1])
            del entries[api]
    functions = set(native_functions())
    classes = set(native_classes()) | set(class_metadata_providers())
    assert {api for api, entry in entries.items() if entry["kind"] == "callable"} == functions
    assert {api for api, entry in entries.items() if entry["kind"] == "class"} == classes

    # Some objects inherit from optional providers or use their signatures at lookup time.
    optional_providers = {
        "graph.RAG": {"networkx", "skimage"},
        "measure.CircleModel": {"skimage"},
        "measure.EllipseModel": {"skimage"},
        "measure.RansacModelProtocol": {"skimage"},
        "transform.EssentialMatrixTransform": {"skimage"},
        "transform.FundamentalMatrixTransform": {"skimage"},
        "transform.PolynomialTransform": {"skimage"},
    }
    for api, entry in entries.items():
        module, name = api.rsplit(".", 1)
        try:
            value = getattr(modules[module], name)
        except ModuleNotFoundError as error:
            providers = {"PIL", "skimage"} if module == "io" else optional_providers.get(api, ())
            if error.name in providers and find_spec(error.name) is None:
                continue
            raise
        assert callable(value), api
        assert isinstance(value, type) == (entry["kind"] == "class"), api


def test_advertised_execution_boundary_and_yen_dispatch():
    from slimcv.coverage import native_functions

    spec_path = Path(__file__).resolve().parents[1] / "spec" / "api.json"
    entries = {e["api"]: e for e in json.loads(spec_path.read_text(encoding="utf-8"))["entries"]}
    for api in ("transform.resize", "transform.rescale"):
        assert entries[api]["implementation"] == "native-partial"
        parity_file = Path(__file__).resolve().parents[1] / entries[api]["parity_test"].split("::")[0]
        assert parity_file.is_file(), parity_file
        assert api in native_functions()

    previous = slimcv.set_fallback_enabled(False)
    try:
        img = np.arange(16, dtype=np.float64).reshape(4, 4)
        np.testing.assert_allclose(slimcv.transform.resize(img, (2, 2), preserve_range=True).shape, (2, 2))
        np.testing.assert_allclose(slimcv.transform.rescale(img, 0.5, preserve_range=True).shape, (2, 2))

        # Admitted provider-backed native wrapper executes with fallback disabled.
        f16 = np.array([[0.25, 0.5], [0.75, 1.0]], dtype=np.float16)
        assert slimcv.util.compare_images(f16, f16).tobytes() == np.zeros_like(f16).tobytes()

        # Yen probe resolves to an explicit boolean mode and executes under strict native mode.
        assert isinstance(slimcv.filters._yen_log_mode(), bool)
        u8 = np.array([[0, 64], [192, 255]], dtype=np.uint8)
        assert isinstance(slimcv.filters.threshold_yen(u8), (np.integer, np.floating))

        # Calls outside native coverage refuse upstream compatibility forwarding.
        with pytest.raises(NotImplementedError, match="fallback is disabled"):
            slimcv.filters.gaussian(np.zeros((4, 4), dtype=np.complex64), sigma=1.0)

        assert entries["filters.threshold_mean"]["execution_kind"] == "primitive-provider"
        assert slimcv.coverage.execution_kind("filters.threshold_mean") == "primitive-provider"
    finally:
        slimcv.set_fallback_enabled(previous)


def test_mcp_find_costs_standalone_deprecations():
    program = textwrap.dedent("""\
        import sys
        import warnings
        class NoSkimage:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] == 'skimage':
                    raise ModuleNotFoundError("No module named 'skimage'", name='skimage')

        assert 'skimage' not in sys.modules
        sys.meta_path.insert(0, NoSkimage())
        import numpy as np
        from slimcv.graph import MCP

        solver = MCP([[1, 10, 1]])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            costs, tb = solver.find_costs([(0, 0)], max_cost=2)
        assert [x.category for x in w] == [FutureWarning]
        np.testing.assert_array_equal(costs, [[1, np.inf, np.inf]])
        np.testing.assert_array_equal(tb, [[-1, -2, -2]])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                solver.find_costs([(0, 0)], max_cost=2, max_step_cost=2)
            except ValueError as exc:
                assert 'Both deprecated parameter `max_cost` and new parameter `max_step_cost`' in str(exc)
            else:
                raise AssertionError('Expected conflict ValueError')
        assert [x.category for x in w] == [FutureWarning]
        assert 'skimage' not in sys.modules
        """)
    subprocess.run([sys.executable, "-c", program], check=True)
