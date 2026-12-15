"""Public morphology labeling, including boolean and integer output contracts."""
import numpy as np
import pytest
import slimcv as xx

try:
    import skimage as original
    from skimage import measure as reference
except ModuleNotFoundError as exc:
    if exc.name != "skimage":
        raise
    original = reference = None


def test_public_label_owner_and_connectivity():
    assert xx.morphology.label is xx._core.morphology.label
    a = np.array([[1,0,2],[0,1,2]])
    expected = [[1,0,2],[0,1,2]]
    labels, count = xx.morphology.label(label_image=a, background=0, return_num=True, connectivity=2)
    np.testing.assert_array_equal(labels, expected)
    assert labels.dtype == np.intp and type(count) is int and count == 2
    labels, count = xx.morphology.label(a == 1, connectivity=1, return_num=True)
    np.testing.assert_array_equal(labels, [[1,0,0],[0,2,0]])
    assert labels.dtype == np.int32 and count == 2
    with pytest.raises(ValueError):
        xx.morphology.label(a, connectivity=3)


@pytest.mark.parametrize("workers", [1,4])
def test_backend_swapped_labeling_pipeline(workers):
    image=(np.random.default_rng(551).integers(0,7,(23,29))*5).astype(np.uint8)
    before=image.tobytes()
    threads=xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        def pipeline(backend):
            footprint=backend.morphology.footprint_rectangle((3,3))
            mask=backend.morphology.opening(image,footprint)>10
            return backend.morphology.label(mask,connectivity=2,return_num=True)
        actual=pipeline(xx)
        if original is not None:
            wanted=pipeline(original)
            np.testing.assert_array_equal(actual[0],wanted[0])
            assert actual[0].dtype==wanted[0].dtype and type(actual[1]) is int and actual[1]==wanted[1]
        else:
            assert actual[1] == actual[0].max() and np.any(actual[0])
        assert image.tobytes()==before and xx.get_num_threads()==workers
    finally:
        xx.set_num_threads(threads)


@pytest.mark.parametrize("dtype",[np.complex64,np.complex128,np.longdouble,object,"U3","S3"])
def test_label_casts_compatible_inputs(dtype):
    image=np.array([[0,1],[1,0]],dtype=dtype)
    actual=xx.morphology.label(image)
    expected=reference.label(image) if reference is not None else np.array([[0,1],[1,0]],dtype=np.intp)
    assert actual.dtype==expected.dtype
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize("name", ["remove_small_objects","remove_small_holes"])
def test_small_components_threshold_and_strided_out(name):
    a = np.array([0,1,1,0,1,0,1,1,1], dtype=bool)
    if name.endswith("holes"):
        a = ~a
    expected = np.array([0,0,0,0,0,0,1,1,1],dtype=bool)
    if name.endswith("holes"):
        expected = ~expected
    dest = np.zeros(2*a.size,dtype=bool)[::2]
    got = getattr(xx.morphology,name)(a, max_size=2, out=dest)
    assert got is dest
    np.testing.assert_array_equal(got,expected)
    if reference is not None:
        np.testing.assert_array_equal(got,getattr(original.morphology,name)(a,max_size=2))

def test_remaining_measure_and_segmentation_imports():
    from slimcv import measure, morphology, segmentation
    assert morphology.flood is segmentation.flood
    assert morphology.flood_fill is segmentation.flood_fill
    a = np.eye(3, dtype=bool)
    np.testing.assert_array_equal(measure.label(a),morphology.label(a))
    np.testing.assert_array_equal(segmentation.clear_border(a),np.zeros_like(a))
    assert morphology.label is xx._core.morphology.label


def test_native_module_inventory():
    import json
    from pathlib import Path

    ext_spec = json.loads((Path(__file__).resolve().parents[1] / "spec" / "extensions.json").read_text(encoding="utf-8"))
    ext_by_mod = {}
    for entry in ext_spec["entries"]:
        mod_name, attr = entry["api"].rsplit(".", 1)
        ext_by_mod.setdefault(mod_name, set()).add(attr)
    for name, count in (("segmentation", 20), ("restoration", 17), ("graph", 14)):
        module = getattr(xx, name)
        assert module is getattr(xx._core, name)
        assert getattr(module, "__file__", None) is None
        assert len(set(module.__all__) - ext_by_mod.get(name, set())) == count
        assert all(callable(getattr(module, entry)) for entry in module.__all__)


@pytest.mark.parametrize("name", ["segmentation", "restoration", "graph"])
def test_public_call_signatures(name):
    import ast
    import inspect
    import json
    from pathlib import Path
    import re

    ext_spec = json.loads((Path(__file__).resolve().parents[1] / "spec" / "extensions.json").read_text(encoding="utf-8"))
    ext_names = {e["api"].rsplit(".", 1)[1] for e in ext_spec["entries"] if e["api"].rsplit(".", 1)[0] == name}
    stock = pytest.importorskip("skimage." + name)
    module = getattr(xx, name)
    for entry in module.__all__:
        if entry in ext_names:
            continue
        fn = getattr(module, entry)
        if isinstance(fn, type):
            continue
        template, _, defaults = fn.__nb_signature__[0]
        template = re.sub(r"\\=(\d+)", lambda match: defaults[int(match[1])], template)
        declaration = re.sub(r"\\(\d+)", r"default_\1", template)
        declaration = declaration.replace("<DEPRECATED>", "deprecated")
        args = ast.parse(declaration + ": pass").body[0].args
        expected = list(inspect.signature(getattr(stock, entry)).parameters.values())
        assert [arg.arg for arg in args.args + args.kwonlyargs] == [p.name for p in expected]
        assert [arg.arg for arg in args.kwonlyargs] == [
            p.name for p in expected if p.kind == inspect.Parameter.KEYWORD_ONLY
        ]
        declared = [*args.defaults, *(d for d in args.kw_defaults if d is not None)]
        reference_defaults = [p for p in expected if p.default is not inspect.Parameter.empty]
        for expr, param in zip(declared, reference_defaults, strict=True):
            if isinstance(expr, ast.Name) and expr.id == "deprecated":
                assert repr(param.default) == "<DEPRECATED>"
            elif isinstance(expr, ast.Name) and expr.id.startswith("default_"):
                value = defaults[int(expr.id.removeprefix("default_"))]
                if callable(param.default):
                    assert callable(value)
                else:
                    assert value == param.default, (entry, param.name)
            else:
                assert ast.literal_eval(expr) == param.default


def test_level_sets_and_label_maps():
    seg = xx.segmentation
    rows, cols = np.indices((5, 7))
    np.testing.assert_array_equal(seg.checkerboard_level_set([5, 7], 2), (rows // 2 ^ cols // 2) & 1)
    np.testing.assert_array_equal(seg.disk_level_set((5, 7), center=(2.5, 1.5), radius=2),
                                  (rows - 2.5)**2 + (cols - 1.5)**2 < 4)
    labels = np.array([[1, 0, 0, 7], [1, 0, 0, 7]], np.uint8)
    np.testing.assert_array_equal(seg.expand_labels(labels), [[1, 1, 7, 7]] * 2)
    smaller, forward, inverse = seg.relabel_sequential(labels, offset=2)
    np.testing.assert_array_equal(inverse[smaller], labels)
    np.testing.assert_array_equal(forward[labels], smaller)
    joined, rows_map, cols_map = seg.join_segmentations(labels, smaller, return_mapping=True)
    np.testing.assert_array_equal(rows_map[joined], labels)
    np.testing.assert_array_equal(cols_map[joined], smaller)
    forward[1] = 4
    assert forward(1) == np.asarray(forward)[1] == 4


def test_contour_and_diffusion_entry_points():
    seg = xx.segmentation
    y, x = np.indices((32, 32))
    image = np.exp(-((x - 16)**2 + (y - 16)**2) / 40)
    theta = np.arange(24) * (2 * np.pi / 24)
    snake = np.column_stack((16 + 9 * np.sin(theta), 16 + 9 * np.cos(theta)))
    adjusted = seg.active_contour(image, snake, max_num_iter=3)
    assert adjusted.shape == snake.shape and np.isfinite(adjusted).all()
    mask, phi, energies = seg.chan_vese(image, max_num_iter=2, extended_output=True)
    np.testing.assert_array_equal(mask, phi > 0)
    assert len(energies) == 2
    gradient = seg.inverse_gaussian_gradient(image)
    assert np.all((0 < gradient) & (gradient <= 1))
    start = seg.disk_level_set(image.shape)
    for fn, source in [(seg.morphological_chan_vese, image),
                       (seg.morphological_geodesic_active_contour, gradient)]:
        snapshots = []
        result = fn(source, 2, start, iter_callback=lambda value: snapshots.append(value.copy()))
        assert len(snapshots) == 3
        np.testing.assert_array_equal(snapshots[0], start)
        np.testing.assert_array_equal(snapshots[-1], result)
    markers = np.zeros(image.shape, np.int32)
    markers[4, 4], markers[16, 16] = 1, 2
    partition = seg.random_walker(image, markers)
    np.testing.assert_array_equal(partition[markers > 0], [1, 2])
    assert set(np.unique(partition)) == {1, 2}
