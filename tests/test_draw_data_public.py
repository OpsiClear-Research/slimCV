"""Public native exports, standalone numerical fixtures, and live reference comparisons."""
import ast
import hashlib
import importlib
import inspect
import json
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import slimcv
from slimcv import data, draw

if find_spec("skimage") is not None:
    from skimage import data as ref_data, draw as ref_draw
else:
    ref_data = ref_draw = None


DRAW = ("bezier_curve", "circle_perimeter", "circle_perimeter_aa", "line", "rectangle", "disk",
        "ellipse", "ellipse_perimeter", "ellipsoid", "ellipsoid_stats", "polygon", "polygon2mask",
        "set_color", "line_aa", "line_nd", "polygon_perimeter", "random_shapes", "rectangle_perimeter")
DATA = (
    "binary_blobs", "brick", "camera", "cat", "checkerboard", "chelsea",
    "clock", "coffee", "file_hash", "grass", "gravel", "horse",
    "shepp_logan_phantom", "text",
)


def test_draw_and_data_catalog_entries():
    catalog = Path(__file__).resolve().parents[1] / "spec" / "api.json"
    entries = json.loads(catalog.read_text(encoding="utf-8"))["entries"]
    for name, module in [("draw", draw), ("data", data)]:
        advertised = set()
        for entry in entries:
            owner, _, fn = entry["api"].partition(".")
            if owner != name:
                continue
            if "python" not in entry.get("surfaces", ["python", "wasm"]):
                assert not hasattr(module, fn)
            else:
                advertised.add(fn)
        assert advertised == set(module.__all__)


@pytest.mark.parametrize("name,exports,reference", [("draw", DRAW, ref_draw), ("data", DATA, ref_data)])
def test_native_exports_and_signatures(name, exports, reference):
    module = importlib.import_module(f"slimcv.{name}")
    assert module is getattr(slimcv._core, name) is getattr(slimcv, name)
    assert module.__file__ is None and name in slimcv.__all__
    assert set(module.__all__) == {key for key in vars(module) if not key.startswith("_")} == set(exports)
    for key in exports:
        fn = getattr(module, key)
        assert fn.__module__ == module.__name__ and type(fn).__name__ == "nb_func"
        if reference is None:
            continue
        # Nanobind publishes the call signature in its native function docstring.
        decl = ast.parse("def " + fn.__doc__.splitlines()[0] + ": pass").body[0].args
        expected = inspect.signature(getattr(reference, key)).parameters
        assert [p.arg for p in (*decl.args, *decl.kwonlyargs)] == list(expected)
        assert [p.arg for p in decl.kwonlyargs] == [p.name for p in expected.values() if p.kind == p.KEYWORD_ONLY]
        assert [ast.literal_eval(x) for x in (*decl.defaults, *decl.kw_defaults)] == [
            p.default for p in expected.values() if p.default is not inspect.Parameter.empty]


def test_all_exports_run_without_reference_packages():
    program = """
import sys
class NoReference:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('skimage', 'scipy'):
            raise ModuleNotFoundError(name, name=name)
sys.meta_path.insert(0, NoReference())
from slimcv import data, draw
import numpy as np
from pathlib import Path
calls = {
    'bezier_curve': (0, 0, 1, 4, 6, 6, 1.), 'circle_perimeter': (3, 3, 2),
    'circle_perimeter_aa': (3, 3, 2), 'line': (0, 0, 2, 3), 'line_aa': (0, 0, 2, 3),
    'disk': ((2, 2), 1), 'ellipse': (2, 2, 1, 2), 'ellipse_perimeter': (2, 3, 2, 3, .6),
    'rectangle': ((1, 1), (2, 4)), 'rectangle_perimeter': ((1, 1), (2, 4)),
    'ellipsoid': (2, 3, 4), 'ellipsoid_stats': (1, 2, 3), 'polygon': ([1, 1, 4], [1, 5, 2]),
    'polygon2mask': ((5, 6), [[1, 1], [1, 5], [4, 2]]), 'polygon_perimeter': ([1, 1, 4], [1, 5, 2]),
    'set_color': (np.zeros((3, 4)), ([0, 1], [0, 1]), .5), 'line_nd': ((1, 2), (4, 5)),
    'random_shapes': ((16, 16), 2), 'binary_blobs': (16,), 'checkerboard': (), 'shepp_logan_phantom': (),
    'file_hash': (Path('CMakeLists.txt'),), 'brick': (), 'camera': (), 'cat': (), 'chelsea': (),
    'clock': (), 'coffee': (), 'grass': (), 'gravel': (), 'horse': (), 'text': (),
}
for module in draw, data:
    for name in module.__all__:
        getattr(module, name)(*calls.pop(name))
assert not calls
assert 'skimage' not in sys.modules and 'scipy' not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", program], check=True, cwd=Path(__file__).resolve().parents[1])


def assert_coords(actual, expected):
    assert type(actual) is tuple and len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, e, strict=True)
        assert a.flags.writeable and a.flags.aligned


@pytest.mark.parametrize("args,saved", [
    ((0, 0, 0, 0), ([0], [0])),
    ((-3, 6, 3, 3), ([-3, -2, -1, 0, 1, 2, 3], [6, 5, 5, 4, 4, 3, 3])),
    ((0, 0, 2, 4), ([0, 1, 1, 2, 2], [0, 1, 2, 3, 4])),
    ((2, 4, 0, 0), ([2, 1, 1, 0, 0], [4, 3, 2, 1, 0])),
    ((True, np.int16(3), 5, np.uint8(1)), ([1, 2, 3, 4, 5], [3, 2, 2, 1, 1])),
])
def test_line_integer_views_and_endpoint_ties(args, saved):
    actual = draw.line(*args)
    assert_coords(actual, tuple(np.array(a, np.intp) for a in saved))
    if ref_draw:
        assert_coords(actual, ref_draw.line(*args))
    assert all(type(a.base) is memoryview and not a.flags.owndata for a in actual)
    actual[0][0] = 19
    assert actual[1][0] == args[1]


@pytest.mark.parametrize("shape,saved", [
    ((1, 1), "92bd8f4f972ef9cd0b20c35c66d7d9f851283369d4ed85aa076211dabfe60b24"),
    ((3, 19), "a1991130766cd52ec00664961968eb49a1b13158d1fb97c18aea99fc2b7014c3"),
    ((519, 521), "f924f4b00082de6e9021471558be434d704f538a89b32dfb508f25696fab9236"),
])
@pytest.mark.parametrize("workers", [1, 4])
def test_full_coordinate_grids(shape, saved, workers):
    h, w = shape
    center = ((h - 1) / 2, (w - 1) / 2)
    cases = [
        ("line", (0, 0, h - 1, w - 1), {}), ("rectangle", ((0, 0),), {"extent": shape}),
        ("disk", (center, max(.5, min(shape) / 2)), {"shape": shape}),
        ("ellipse", (*center, max(.5, h / 3), max(.5, w / 3)), {"shape": shape}),
        ("circle_perimeter", (h // 2, w // 2, min(shape) // 3), {"shape": shape}),
        ("line_aa", (0, 0, h - 1, w - 1), {}),
    ]
    # Digest of all coordinates and AA weights from scikit-image 0.26.0.
    digest = hashlib.sha256()
    old = slimcv.get_num_threads()
    try:
        slimcv.set_num_threads(workers)
        for name, args, kw in cases:
            coords = getattr(draw, name)(*args, **kw)
            if ref_draw:
                assert_coords(coords, getattr(ref_draw, name)(*args, **kw))
            for index, a in enumerate(coords):
                dtype = np.float64 if index == 2 else np.intp
                assert a.dtype == dtype
                digest.update(a.astype("<f8" if index == 2 else "<i8").tobytes())
    finally:
        slimcv.set_num_threads(old)
    assert digest.hexdigest() == saved


@pytest.mark.parametrize("name,args,kw,saved", [
    ("bezier_curve", (0, 0, 1, 4, 6, 6, 1.), {}, ([6, 5, 4, 3, 2, 1, 0, 0], [6, 6, 5, 4, 3, 2, 1, 0])),
    ("circle_perimeter", (1, 2, 3), {"method": "andres", "shape": (4, 5)}, ([3]*4, [4, 0, 4, 0])),
    ("circle_perimeter_aa", (1, 2, 2), {"shape": (3, 4)},
     ([1, 1, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0], [0, 0, 3, 3, 1, 0, 1, 3, 3, 1, 0, 1],
      [1., 1.] + [0.2679491924311228]*3 + [0.7320508075688772] + [0.2679491924311228]*4 +
      [0.7320508075688772, 0.2679491924311228])),
    ("ellipse", (1.5, -.5, 2.2, 3.9), {"shape": (5, 6), "rotation": .64},
     ([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3], [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1])),
    ("ellipse", tuple(map(np.float32, (4.5, 15, .5, .5))), {"rotation": np.float32(.37)},
     ([4, 5], [15, 15])),
])
def test_curve_coordinates_and_clipping(name, args, kw, saved):
    actual = getattr(draw, name)(*args, **kw)
    assert_coords(actual, tuple(np.array(a, np.float64 if i == 2 else np.intp) for i, a in enumerate(saved)))
    if ref_draw:
        assert_coords(actual, getattr(ref_draw, name)(*args, **kw))


@pytest.mark.parametrize("name,args,kw,digest", [
    ("bezier_curve", (2, -1, 9, 12, 4, 3, .5), {"shape": (6, 6)},
     "06ded17afbc8f7b101002761202391ba828e35254c8ca6389c48ef73fda4928c"),
    ("ellipse_perimeter", (0, 0, 2, 4), {},
     "29d007c3e2432e7b4623891629746d3814cc20a9b60c00acc432590f58880bc7"),
    ("circle_perimeter_aa", (3, 3, 2), {"shape": (8, 8)},
     "b95fc417751730f7a7a498e06fb42542c9ab2a09d11911192c9aa94697e6d991"),
])
def test_curve_raster_order(name, args, kw, digest):
    coords = getattr(draw, name)(*args, **kw)
    stream = b"".join(a.astype("<f8" if i == 2 else "<i8").tobytes() for i, a in enumerate(coords))
    assert hashlib.sha256(stream).hexdigest() == digest
    if ref_draw:
        assert_coords(coords, getattr(ref_draw, name)(*args, **kw))


def test_rectangular_image_coordinates():
    size = (3, 7)
    cases = [
        ("line", (0, 0, 2, 6), {}, ([0, 0, 1, 1, 1, 2, 2], np.arange(7))),
        ("disk", ((1, 3), 1.5), {"shape": size}, (np.repeat(np.arange(3), 3), np.tile([2, 3, 4], 3))),
        ("ellipse", (1, 3, 1, 7 / 3), {"shape": size}, ([1] * 5, np.arange(1, 6))),
        ("rectangle", ((0, 0),), {"extent": size}, np.meshgrid(np.arange(3), np.arange(7))),
    ]
    for name, args, kw, expected in cases:
        coords = getattr(draw, name)(*args, **kw)
        assert_coords(coords, tuple(np.asarray(a, dtype=np.intp) for a in expected))
        if ref_draw:
            assert_coords(coords, getattr(ref_draw, name)(*args, **kw))


def test_rectangle_negative_extent_and_higher_dimensions():
    args = ((1, 2, 3),)
    kw = dict(extent=(2, -3, 2), shape=(7, 7, 7))
    actual = draw.rectangle(*args, **kw)
    assert_coords(actual, np.meshgrid([1, 2], [0, 1], [3, 4]))
    if ref_draw:
        assert_coords(actual, ref_draw.rectangle(*args, **kw))


@pytest.mark.parametrize("start,end,shape,axes", [
    ([1, 2], 3, None, ([1, 2, 3], [2, 3])), ([1], [2, 3], (2, 3), ([1], [1])),
])
def test_rectangle_broadcast_bounds(start, end, shape, axes):
    actual = draw.rectangle(start, end, shape=shape)
    assert_coords(actual, np.meshgrid(*(np.array(x, np.intp) for x in axes)))
    if ref_draw:
        assert_coords(actual, ref_draw.rectangle(start, end, shape=shape))


@pytest.mark.parametrize("dtype,start,stop,integer", [
    (np.int8, [120], [-120], True), (np.uint8, [5, 6], [1, 2], True),
    (np.uint64, [1, 2], [5, 7], True), (np.int64, [0, 0], [1, 3], True),
    (np.float16, [1.5, -2.5], [4.5, 3.5], False), (np.float32, [1.5, -2.5], [4.5, 3.5], False),
    (np.float64, [1.5, -2.5], [4.5, 3.5], False), (np.float64, [-2.5, 1.5], [3.5, 7.5], True),
    (np.int32, list(range(12)), list(range(3, 15)), True),
])
@pytest.mark.parametrize("endpoint", [False, np.bool_(True)])
def test_line_nd_sampling(dtype, start, stop, integer, endpoint):
    a, b = np.array(start, dtype), np.array(stop, dtype)
    n = int(np.ceil(np.abs(b - a).max())) + endpoint
    lines = np.linspace(a, b, n, endpoint=endpoint).T
    if integer:
        for row in lines:
            row[:] = np.floor(row) if n > 1 and row[0] % 1 == .5 and row[1] - row[0] == 1 else np.rint(row)
        lines = lines.astype(np.intp)
    actual = draw.line_nd(a, b, endpoint=endpoint, integer=integer)
    assert_coords(actual, tuple(lines))
    if ref_draw:
        original = ref_draw.line_nd(a, b, endpoint=endpoint, integer=integer)
        assert_coords(actual, original)
        for v, ref in zip(actual, original):
            assert v.strides == ref.strides and v.base.shape == ref.base.shape and v.base.strides == ref.base.strides


@pytest.mark.parametrize("levelset", [np.bool_(False), True])
@pytest.mark.parametrize("axes,spacing", [((1, 1, 1), (1, 1, 1)), ((2, 3, 4), (.75, 1.5, .5))])
def test_ellipsoid(axes, spacing, levelset):
    actual = draw.ellipsoid(*axes, spacing=spacing, levelset=levelset)
    coords = []
    for a, s in zip(axes, spacing):
        low, high = np.ceil(-a - s), np.floor(a + s + 1)
        low -= (high - low) % 2 == 0
        axis = np.arange(low, high, s)
        if 0 not in axis:
            low -= axis[axis < 0].max()
        coords.append(((np.arange(0, np.ceil((high - low) / s)) * s + low) / a) ** 2)
    r, c, z = np.ix_(*coords)
    field = r + c + z
    np.testing.assert_array_equal(actual, field - 1 if levelset else field <= 1, strict=True)
    if ref_draw:
        np.testing.assert_array_equal(actual, ref_draw.ellipsoid(*axes, spacing=spacing, levelset=levelset), strict=True)
    assert actual.flags.owndata and actual.flags.c_contiguous


@pytest.mark.parametrize("axes,expected", [
    ((1., 2., 3.), (25.132741228718345, 48.88214630258206)),
    ((3, 4, 5), (251.32741228718345, 199.45505936194368)),
    ((2, 2, 2), (32 * np.pi / 3, 16 * np.pi)),
])
def test_ellipsoid_stats(axes, expected):
    actual = draw.ellipsoid_stats(*axes)
    assert type(actual) is tuple and type(actual[0]) is float and type(actual[1]) is np.float64
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
    if ref_draw:
        np.testing.assert_allclose(actual, ref_draw.ellipsoid_stats(*axes), rtol=2e-14, atol=0)


@pytest.mark.parametrize("dtype,expected", [
    (np.float16, (45.71875, 70.59669)), (np.float32, (45.741592, 70.64795)),
])
def test_ellipsoid_stats_numpy_precision(dtype, expected):
    axes = tuple(dtype(v) for v in (1.3, 2.4, 3.5))
    actual = draw.ellipsoid_stats(*axes)
    assert type(actual[0]) is dtype and type(actual[1]) is np.float32
    np.testing.assert_allclose(actual, expected, rtol=2e-7)
    if ref_draw:
        np.testing.assert_allclose(actual, ref_draw.ellipsoid_stats(*axes), rtol=2e-7)


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_ellipsoid_stats_single_element_array(shape):
    a = np.array(1, np.float32).reshape(shape)
    result = draw.ellipsoid_stats(a, 2, 3)
    for v, number in zip(result, (25.132741, 48.882145), strict=True):
        np.testing.assert_allclose(v, np.full(shape, number, np.float32), rtol=2e-7, strict=True)
    if ref_draw:
        for v, reference in zip(result, ref_draw.ellipsoid_stats(a, 2, 3), strict=True):
            np.testing.assert_allclose(v, reference, rtol=2e-7, strict=True)


@pytest.mark.parametrize("rows,cols", [
    ([1, 1, 4], [1, 5, 2]), ([1, 5, 1], [1, 5, 5]), ([1, 5, 1, 5, 1], [1, 5, 5, 1, 1]),
])
def test_polygon_and_mask(rows, cols):
    shape = (8, 8)
    # Include the unaligned float64 storage used by the binding regression test.
    r = np.ndarray((len(rows),), np.float64, buffer=bytearray(8 * len(rows) + 1), offset=1)
    r[:] = rows
    actual = draw.polygon(r, cols, shape=shape)
    expected = np.zeros(shape, bool)
    if rows == [1, 1, 4]:
        expected[1, 1:6] = expected[2, 2:5] = expected[3, 2:4] = expected[4, 2] = True
    elif len(rows) == 3:
        for y in range(1, 6):
            expected[y, y:6] = True
    else:
        for y in range(1, 6):
            for x in range(1, 6):
                expected[y, x] = x <= min(y, 6 - y) or x >= max(y, 6 - y)
    assert_coords(actual, np.nonzero(expected))
    vertices = np.column_stack((r, cols))
    mask = draw.polygon2mask(shape, vertices)
    np.testing.assert_array_equal(mask, expected, strict=True)
    if ref_draw:
        assert_coords(actual, ref_draw.polygon(r, cols, shape=shape))
        np.testing.assert_array_equal(mask, ref_draw.polygon2mask(shape, vertices), strict=True)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64])
@pytest.mark.parametrize("channels", [1, 3])
def test_set_color_mutates_strided_image_once_per_pixel(dtype, channels):
    original = np.arange(60, dtype=dtype).reshape(4, 5, 3)[:, ::-1]
    image = original[..., 0] if channels == 1 else original
    color = np.arange(channels) + .25
    coords = (np.array([0, 1, 1, -1, 8]), np.array([3, 2, 2, 1, 0]))
    alpha = np.array([.5, .75, .25, 1., 1.])
    expected = image.copy()
    for r, c, opacity in [(0, 3, .5), (1, 2, .25)]:
        value = image[r, c] * (1 - opacity) + color * opacity
        expected[r, c] = value[0] if channels == 1 else value
    if ref_draw:
        ref = image.copy()
        assert ref_draw.set_color(ref, coords, color, alpha) is None
        np.testing.assert_array_equal(expected, ref, strict=True)
    assert draw.set_color(image, coords, color, alpha) is None
    np.testing.assert_array_equal(image, expected, strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_set_color_coordinate_grids(dtype):
    image = np.zeros((3, 4, 2), dtype=dtype)
    rows = np.array([[0, 1], [2, 1]], np.intp)
    cols = np.array([[1, 2], [3, 2]], np.intp)
    opacity = np.array([[.25, .5], [1., .75]])
    colors = np.array([[2., 4.], [6., 8.], [10., 12.], [14., 16.]])
    expected = image.copy()
    expected[0, 1], expected[1, 2], expected[2, 3] = colors[0] * .25, colors[3] * .75, colors[2]
    if ref_draw:
        reference = image.copy()
        ref_draw.set_color(reference, (rows, cols), colors, opacity)
        np.testing.assert_array_equal(reference, expected, strict=True)
    assert draw.set_color(image, (rows, cols), colors, opacity) is None
    np.testing.assert_array_equal(image, expected, strict=True)


@pytest.mark.parametrize("shape,digest,names,bounds", [
    (None, "ca77de5af4171fdd4d76e775f9c29bf4ecbad282579e26ba084a531e1c2ed973",
     ("circle", "triangle", "circle", "rectangle"), [(16, 21, 7, 12), (2, 5, 6, 9), (3, 4, 15, 16), (15, 20, 24, 29)]),
    ("ellipse", "9b445f24387e15b7cd2cd1e5a9d1e9d173bb78c5e1092de8fdf2d87e1481d803",
     ("ellipse",)*4, [(4, 11, 4, 11), (1, 6, 13, 18), (11, 20, 20, 29), (17, 24, 5, 14)]),
    ("rectangle", "e698c70a6675d4b2cd9adc80077730ec931117aae22da269f7ddb6c94f8e184e",
     ("rectangle",)*4, [(7, 14, 7, 13), (4, 8, 20, 24), (3, 8, 15, 18), (15, 20, 24, 29)]),
    ("circle", "05854abbed04210b3c21f52efa42a65cdd48fae6939a80873021555ce9a2df05",
     ("circle",)*4, [(5, 10, 5, 10), (15, 16, 19, 20), (9, 10, 4, 5), (10, 15, 5, 10)]),
    ("triangle", "97790e4e03eee829e11c2650f86250842eba8ec219579da56690ff5472eac8e5",
     ("triangle",)*4, [(2, 8, 7, 13), (12, 16, 19, 23), (7, 10, 4, 7), (15, 20, 23, 28)]),
])
def test_random_shapes_pixels_labels_and_rng_state(shape, digest, names, bounds):
    args = ((24, 30), 4)
    kw = dict(min_shapes=4, min_size=3, max_size=8, shape=shape)
    rng = np.random.default_rng(739)
    result = draw.random_shapes(*args, rng=rng, **kw)
    assert type(result) is tuple
    image, labels = result
    assert type(labels) is list
    assert labels == [(name, ((y0, y1), (x0, x1))) for name, (y0, y1, x0, x1) in zip(names, bounds, strict=True)]
    assert all(type(v) is np.int64 for _, box in labels for axis in box for v in axis)
    assert image.shape == (24, 30, 3) and image.dtype == np.uint8
    assert hashlib.sha256(image.tobytes()).hexdigest() == digest
    if ref_draw:
        other_rng = np.random.default_rng(739)
        expected, boxes = ref_draw.random_shapes(*args, rng=other_rng, **kw)
        np.testing.assert_array_equal(image, expected, strict=True)
        assert labels == boxes and rng.bit_generator.state == other_rng.bit_generator.state


@pytest.mark.parametrize("seed,axis,digest", [
    (4, None, "b5d147637844aed6694961dd7417c38d70e023f62fc227da73e70f919b4f68af"),
    (12, 0, "2b496811d336b3cae6825b26b830ed65dadd122691b7bc6a0e72b362d34114d1"),
    (40, 1, "fbdf4b86dae5a3aac886bb4d9b859ae8537abfd6c43732f87c25a2602fe4447a"),
])
def test_random_shapes_channel_axis(seed, axis, digest):
    args = ((32, 40), 3)
    kw = dict(min_shapes=2, rng=seed, channel_axis=axis, intensity_range=(20, 50) if axis is None else ((20, 50),))
    image, labels = draw.random_shapes(*args, **kw)
    assert image.shape == {None: (32, 40), 0: (3, 32, 40), 1: (32, 3, 40)}[axis]
    assert hashlib.sha256(image.tobytes()).hexdigest() == digest
    if ref_draw:
        expected, boxes = ref_draw.random_shapes(*args, **kw)
        np.testing.assert_array_equal(image, expected, strict=True)
        assert image.strides == expected.strides and labels == boxes


@pytest.mark.parametrize("size,channels,digest", [
    ((301, 19), 3, "fcfa7a3f7fe0d5f42a82e8fa925ea6c9c7cf52ac4f9bbbfb5d4a474f9784b712"),
    ((19, 300), 9, "d12253545f51653786560e61e9cfb40a37e035f8d3651f07659d10d92cae0c3e"),
])
def test_random_shapes_large_image(size, channels, digest):
    kw = dict(max_shapes=4, min_shapes=4, min_size=3, max_size=8, num_channels=channels, rng=739)
    image, labels = draw.random_shapes(size, **kw)
    assert image.shape == (*size, channels) and image.dtype == np.uint8 and len(labels) == 4
    assert hashlib.sha256(image.tobytes()).hexdigest() == digest
    if ref_draw:
        original, boxes = ref_draw.random_shapes(size, **kw)
        np.testing.assert_array_equal(image, original, strict=True)
        assert labels == boxes


@pytest.mark.parametrize("size,digest", [
    ((13, 17), "866333613399ae01174e6323ddc11bf16416f9f6d6687ba0329620d6899a17a5"),
    ((31, 49), "97fe5602e4d50feab381a401d4d2e7cd3df46b8a70c2c68912e9c3c821e67d6b"),
    ((127, 129), "ce0dfd2c842524912cd41899346b2d61f1267e3b238d47cd300f7f5dd4c7e0f1"),
])
def test_random_shapes_repeated_placements_and_no_trials(size, digest):
    args = (size, 4)
    kw = dict(min_shapes=4, min_size=3, max_size=9, shape="rectangle",
              allow_overlap=True, channel_axis=None, rng=739)
    image, labels = draw.random_shapes(*args, **kw)
    assert len(labels) == 4 and hashlib.sha256(image.tobytes()).hexdigest() == digest
    if ref_draw:
        expected, boxes = ref_draw.random_shapes(*args, **kw)
        np.testing.assert_array_equal(image, expected, strict=True)
        assert labels == boxes
    with pytest.warns(UserWarning, match="Could not fit any shapes"):
        empty, boxes = draw.random_shapes(*args, num_trials=0, **kw)
    assert boxes == [] and np.all(empty == 255)


@pytest.mark.parametrize("name,dtype,size,digest", [
    ("checkerboard", np.uint8, 200, "60c868d760df4979a61102c3711c656dcc9380194e1df978e7fdc8a3355d3d45"),
    ("shepp_logan_phantom", np.float64, 400, "4889d43ab0cd41aba64d24362615316e308b4034576bc8837783cd478df3bbf6"),
])
def test_procedural_samples(name, dtype, size, digest):
    get = getattr(data, name)
    result = get()
    assert result.dtype == dtype and result.shape == (size, size)
    assert hashlib.sha256(result.astype(result.dtype.newbyteorder("<")).tobytes()).hexdigest() == digest
    if ref_data:
        np.testing.assert_array_equal(result, getattr(ref_data, name)(), strict=True)
    result.fill(1)
    assert not np.array_equal(result, get())


@pytest.mark.parametrize("length,ndim,fraction,volume,mode,digest", [
    (24, 2, .1, .5, "nearest", "33eb790534a05be23695f7e3d00ded7771147ba7ae11562955eb43b881c9aa82"),
    (12, 3, .32, .31, "wrap", "1f55b8d3e1f16f2752c3cf834ff35892e1d72d9a7f987b36b1928caf1fc9c873"),
    (20, 1, .25, .7, "nearest", "4dde4d4f75143573ab536675f5cc75b33a91ebfb71ca0070a938b04fb26cb9fe"),
    (9, 2, .35, 0., "wrap", "fa9c3e75b4fab7b12f2bfd89e7c68bbb3ca238fa2bea2c292a2ba5fa1da9f31a"),
    (5, 2, .22, 1., "nearest", "c8139665614f96cfe0af03533e152056b438cc8656d8402fea99e2f275164050"),
    (512, 2, .1, .5, "nearest", "8e068a67d0d390504e22dd2eadd5f215e6236a24cef3de4562b82617ed19b00b"),
])
def test_binary_blobs(length, ndim, fraction, volume, mode, digest):
    rng = np.random.default_rng(86427)
    args = (length, fraction, ndim, volume)
    result = data.binary_blobs(*args, rng=rng, boundary_mode=mode)
    assert result.dtype == np.bool_ and result.shape == (length,) * ndim
    assert hashlib.sha256(result.tobytes()).hexdigest() == digest
    ref_rng = np.random.default_rng(86427)
    if ref_data:
        np.testing.assert_array_equal(result, ref_data.binary_blobs(*args, rng=ref_rng, boundary_mode=mode), strict=True)
    else:
        ref_rng.random((ndim, int(1 / fraction) ** ndim))
    assert rng.bit_generator.state == ref_rng.bit_generator.state


def test_binary_blobs_tied_percentile():
    kw = dict(length=23, n_dim=3, blob_size_fraction=.75, volume_fraction=.1, rng=176, boundary_mode="wrap")
    result = data.binary_blobs(**kw)
    assert hashlib.sha256(result.tobytes()).hexdigest() == "4d3096cd298002e7a39129a2fcc1c18b668c6b5b92f9323896ff7a9b9c2a9272"
    if ref_data:
        np.testing.assert_array_equal(result, ref_data.binary_blobs(**kw), strict=True)


@pytest.mark.parametrize("alg", ["sha256", "sha512", "md5", "sha1", "sha3_256", "blake2b"])
@pytest.mark.parametrize("size", [0, 55, 56, 111, 112, 128, 262147])
def test_file_hash(tmp_path, size, alg):
    payload = (bytes(range(256)) * (size // 256 + 1))[:size]
    path = tmp_path / "pixels-\u03bb.bin"
    path.write_bytes(payload)
    actual = data.file_hash(path, alg=alg)
    assert actual == hashlib.new(alg, payload).hexdigest()
    if ref_data:
        assert actual == ref_data.file_hash(path, alg=alg)


def test_file_hash_errors(tmp_path):
    with pytest.raises(ValueError):
        data.file_hash(tmp_path / "missing", "unknown-digest")
    with pytest.raises(FileNotFoundError):
        data.file_hash(tmp_path / "missing")


@pytest.mark.parametrize("fn,args,kwargs,error", [
    (draw.line, (object(), 1, 2, 3), {}, TypeError), (draw.line, (1 << 100, 1, 2, 3), {}, OverflowError),
    (draw.disk, ((1, 2), 3, (5, 6)), {}, TypeError), (draw.line_nd, ([1], [2], True), {}, TypeError),
    (draw.circle_perimeter, (1, 2, 3), {"method": "bad"}, ValueError),
    (draw.circle_perimeter_aa, (1, 2, 3), {"shape": (2,)}, ValueError),
    (draw.rectangle, ((1, 2),), {}, ValueError), (draw.ellipsoid_stats, (1, 0, 2), {}, ValueError),
    (draw.ellipsoid, (1, 2, 3), {"spacing": (1, 0, 1)}, ValueError),
    (draw.polygon, ([1, 2], [2]), {}, ValueError), (draw.polygon2mask, ((4, 4), [[1, 2, 3]]), {}, ValueError),
    (data.binary_blobs, (10, .1, 2, .5, 0, "wrap"), {}, TypeError),
    (data.binary_blobs, (), {"boundary_mode": "bad"}, ValueError), (data.binary_blobs, (), {"length": 0}, ValueError),
])
def test_bad_arguments(fn, args, kwargs, error):
    with pytest.raises(error):
        fn(*args, **kwargs)
