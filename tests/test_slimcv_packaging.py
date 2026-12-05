import json
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import slimcv
from slimcv.coverage import class_metadata_providers, native_classes, native_functions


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
        camera = slimcv.data.camera()
        assert camera.shape == (512, 512) and camera.dtype == np.dtype(np.uint8)
    finally:
        slimcv.set_fallback_enabled(previous)


def test_api_spec_matches_the_public_namespace_and_registries():
    spec_path = Path(__file__).resolve().parents[1] / "spec" / "api.json"
    assert spec_path.is_file()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    entries = {entry["api"]: entry for entry in spec["entries"]}
    assert len(spec["entries"]) == len(entries) == 477

    modules = {name: import_module(f"slimcv.{name}") for name in spec["modules"]}
    assert {api.rsplit(".", 1)[0] for api in entries} == set(modules)
    functions = set(native_functions()) | {f"data.{name}" for name in slimcv.data.__all__}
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
