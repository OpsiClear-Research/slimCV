"""Exact parity for grayscale and binary morphology image operators."""
import hashlib
import warnings
import numpy as np
import pytest
try:
    from skimage import morphology as reference
except ModuleNotFoundError as exc:
    if exc.name != "skimage":
        raise
    reference = None
import slimcv as xx

# These operators accept images, footprints, border modes and output buffers.
# Generators, labeling and component consumers have separate contract suites.
NAMES=('erosion','dilation','opening','closing','white_tophat','black_tophat',
       'binary_erosion','binary_dilation','binary_opening','binary_closing')
assert set(NAMES)<=set(xx.morphology.__all__)
DTYPES=['bool','uint8','int8','uint16','int16','uint32','int32','uint64','int64','float32','float64']
pytestmark=pytest.mark.filterwarnings('ignore:.*is deprecated since version 0.26:FutureWarning')
_REFERENCE_OUTPUTS = {}
_MAX_REFERENCE_OUTPUTS = 1024


@pytest.fixture(autouse=True,params=[1,4])
def configuration(request):
    previous=xx.get_num_threads()
    xx.set_num_threads(request.param)
    yield
    xx.set_num_threads(previous)


MODES = ('reflect', 'constant', 'nearest', 'mirror', 'wrap', 'max', 'min', 'ignore')


def numpy_filter(name, image, footprint=None, mode=None, cval=0., out=None):
    """Independent NumPy stencil oracle for the lean environment."""
    binary = name.startswith('binary_')
    op = name.removeprefix('binary_')
    mode = mode or ('ignore' if binary else 'reflect')
    source = image != 0 if binary else image
    dtype = source.dtype
    work = source.view(np.uint8) if dtype == bool else source
    if footprint is None:
        grid = np.indices((3,) * image.ndim) - 1
        footprint = (abs(grid).sum(axis=0) <= 1)
    sequence = footprint if isinstance(footprint, tuple) else ((footprint, 1),)
    first_erodes = op in ('erosion', 'opening', 'white_tophat')

    def convert(values):
        # ndimage compares double samples and stores integer results through
        # signed conversion registers, including their out-of-range sentinel.
        target = work.dtype
        with np.errstate(invalid='ignore', over='ignore'):
            if target.kind == 'f':
                return values.astype(target)
            if target == np.dtype('uint64'):
                high = values >= 2.**63
                low_bits = np.where(high, values-2.**63, values).astype(np.int64).view(np.uint64)
                result = np.where(high, low_bits + np.uint64(2**63), low_bits)
                return np.where((values >= 2.**64) | np.isnan(values), np.uint64(0), result)
            if target == np.dtype('uint32'):
                return values.astype(np.int64).astype(target)
            integer = np.int64 if target.itemsize == 8 else np.int32
            return values.astype(integer).astype(target)

    def reduce_at_offsets(values, offsets, erode, separable=False):
        pad = np.max(abs(offsets), axis=0)
        widths = [(int(n), int(n)) for n in pad]
        border = mode
        fill = cval
        if border in ('ignore', 'max', 'min'):
            high = erode if border == 'ignore' else border == 'max'
            if dtype == bool:
                fill = int(high)
            elif dtype.kind == 'f':
                fill = np.inf if high else -np.inf
            else:
                fill = np.iinfo(dtype).max if high else np.iinfo(dtype).min
            border = 'constant'
        allowed = {'constant':'constant', 'nearest':'edge', 'reflect':'symmetric',
                   'mirror':'reflect', 'wrap':'wrap'}
        if border == 'constant' and not separable:
            fill = float(convert(np.asarray(fill, dtype=float)))
        kwargs = {'constant_values': fill} if border == 'constant' else {}
        padded = np.pad(values, widths, mode=allowed[border], **kwargs)
        result = None
        for offset in offsets:
            slices = tuple(slice(start, start+n) for start,n in zip(pad+offset, values.shape))
            neighbor = padded[slices]
            if result is None:
                result = neighbor.copy()
            else:
                np.copyto(result, neighbor, where=(neighbor < result if erode else neighbor > result))
        return result

    for phase in range(1 if op in ('erosion', 'dilation') else 2):
        erode = first_erodes != bool(phase)
        for part, (fp, repeats) in enumerate(sequence):
            offsets = np.argwhere(fp) - (np.array(fp.shape) - (0 if binary else 1)) // 2
            if (binary and not erode) or (not binary and phase):
                offsets = -offsets[::-1]
            repeat_until_stable = binary and repeats < 1
            count = max(int(repeats), 1 if part == 0 else 0)
            while work.size and (repeat_until_stable or count > 0):
                previous = work
                if np.all(fp) and all(n % 2 for n in fp.shape):
                    # A full odd rectangle is a series of independent line filters.
                    for axis, width in enumerate(fp.shape):
                        if width == 1:
                            continue
                        line = np.zeros((width, image.ndim), dtype=int)
                        line[:, axis] = np.arange(width) - width // 2
                        work = convert(reduce_at_offsets(work.astype(float), line, erode, separable=True))
                else:
                    work = convert(reduce_at_offsets(work.astype(float), offsets, erode))
                if repeat_until_stable and np.array_equal(previous, work):
                    break
                count -= 1
    if dtype == bool:
        work = work.view(bool)
    with np.errstate(invalid='ignore', over='ignore'):
        if op == 'white_tophat':
            work = np.logical_xor(source, work) if dtype == bool else source - work
        elif op == 'black_tophat':
            work = np.logical_xor(source, work) if dtype == bool else work - source
    if out is not None:
        out[...] = work
        return out
    return work


def expected_result(name, image, *args, **options):
    if reference is not None:
        return getattr(reference, name)(image, *args, **options)
    return numpy_filter(name, image, *args, **options)


def sample(dtype,shape):
    rng=np.random.default_rng(157)
    a=rng.integers(-19,20,shape)
    if dtype=='bool': return a>0
    if dtype.startswith('float'): return (a*.125).astype(dtype)
    return a.astype(dtype)


def _option_key(value):
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.strides, hashlib.sha256(value.tobytes()).digest()
    if isinstance(value, (tuple, list)):
        return tuple(_option_key(item) for item in value)
    return value


def compare(name, a, **kwargs):
    digest = hashlib.sha256(a.tobytes()).digest()
    options = tuple((key, _option_key(value)) for key, value in sorted(kwargs.items()))
    key = (name, a.dtype.str, a.shape, a.strides, digest, options)
    if key not in _REFERENCE_OUTPUTS:
        expected = expected_result(name, a, **kwargs)
        if len(_REFERENCE_OUTPUTS) == _MAX_REFERENCE_OUTPUTS:
            _REFERENCE_OUTPUTS.pop(next(iter(_REFERENCE_OUTPUTS)))
        _REFERENCE_OUTPUTS[key] = expected
    expected = _REFERENCE_OUTPUTS[key]

    err_before = np.geterr()
    actual = getattr(xx.morphology, name)(a, **kwargs)
    assert hashlib.sha256(a.tobytes()).digest() == digest, f"{name} mutated its input"
    assert np.geterr() == err_before, f"{name} changed NumPy's error policy"
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('shape',[(1,),(37,),(9,43),(4,5,19)])
def test_defaults(name,dtype,shape):
    compare(name,sample(dtype,shape))


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',['bool','uint8','int16','float32','float64'])
@pytest.mark.parametrize('kind',['even','asymmetric','rect3','rect31','rect101','sequence'])
def test_footprints_and_modes(name,dtype,kind):
    a=sample(dtype,(13,41))
    fp={'even':np.array([[1,0],[1,1]]),'asymmetric':np.array([[1,1,0],[0,0,1],[1,0,0]]),
        'rect3':np.ones((3,3)),'rect31':np.ones((31,31)),
        'rect101':np.ones((101,101)),
        'sequence':((np.ones((3,1)),2),(np.ones((1,4)),1))}[kind]
    modes=('ignore','max','min') if name.startswith('binary_') else MODES
    for mode in modes:
        compare(name,a,footprint=fp,mode=mode,**({} if name.startswith('binary_') else {'cval':-2.5}))


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('layout',['inplace','strided','overlap','unaligned'])
def test_out_identity(name,layout):
    original=sample('float32',(19,43))
    a=original.copy()
    if layout=='inplace': out=a
    elif layout=='strided': out=np.empty((19,86),dtype=a.dtype)[:,::2]
    elif layout=='overlap':
        backing=np.empty((19*43+1,),dtype=a.dtype)
        a=backing[:-1].reshape(original.shape); a[:]=original
        out=backing[1:].reshape(original.shape)
    else: out=np.ndarray(a.shape,dtype=a.dtype,buffer=bytearray(a.nbytes+1),offset=1)
    expected=expected_result(name,original)
    result=getattr(xx.morphology,name)(a,out=out)
    assert result is out
    np.testing.assert_array_equal(result,expected)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',['int64','uint64'])
@pytest.mark.parametrize('fp',[np.ones((1,1)),np.ones((3,3)),np.ones((2,4)),np.array([[0,1,0]]),np.ones((31,31))])
def test_64bit_rounding(name,dtype,fp):
    rng=np.random.default_rng(3)
    a=rng.integers(0,64,(7,47),dtype=np.uint64)+np.uint64(2**53)
    a=a.astype(dtype)
    a[2,12]=np.iinfo(dtype).max
    compare(name,a,footprint=fp)


@pytest.mark.parametrize('name',NAMES[:6])
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('cval',[-129.,256.,2147483647.5,-2147483648.5,2.**32,2.**63,2.**64])
@pytest.mark.parametrize('fp',[np.array([[1,0,1]]),np.ones((1,3)),np.ones((2,4))],ids=['sparse','separable','even-rectangle'])
def test_constant_casts(name,dtype,cval,fp):
    compare(name,sample(dtype,(3,41)),footprint=fp,mode='constant',cval=cval)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('shape',[(0,),(0,3),(3,0)])
def test_empty(name,shape):
    compare(name,np.empty(shape,dtype=np.float32))


@pytest.mark.parametrize('name',NAMES[6:])
@pytest.mark.parametrize('count',[0,-1,1,3])
def test_binary_iterations_and_warnings(name,count):
    a=sample('bool',(9,43))
    fp=((np.ones((3,3)),count),)
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter('always')
        expected=expected_result(name,a,fp)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter('always')
        actual=getattr(xx.morphology,name)(a,fp)
    if reference is not None:
        assert [(w.category,str(w.message)) for w in actual_warnings]==[(w.category,str(w.message)) for w in expected_warnings]
    else:
        assert len(actual_warnings) == 1 and actual_warnings[0].category is FutureWarning
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('name',NAMES[:6])
def test_nan_stencil(name):
    a=np.array([[np.nan,1.,2.]])
    compare(name, a)


@pytest.mark.parametrize('name',NAMES)
def test_parallel_large(name):
    compare(name,sample('float32',(519,521)))


@pytest.mark.parametrize('name',NAMES)
def test_input_layouts(name):
    a=sample('float64',(11,17,19))
    for view in (a.T,a[::-1,:,::2],np.broadcast_to(a[0:1,0:1,:],a.shape)):
        compare(name,view,footprint=np.ones((3,2,1)))


@pytest.mark.parametrize('name',NAMES[6:])
@pytest.mark.parametrize('dtype',DTYPES)
def test_binary_output_dtypes(name,dtype):
    a=sample('float64',(9,43)); a[3,9]=np.nan
    out=np.empty(a.shape,dtype=dtype)
    expected=expected_result(name,a,out=np.empty_like(out))
    assert getattr(xx.morphology,name)(a,out=out) is out
    np.testing.assert_array_equal(out,expected)


@pytest.mark.parametrize('name',NAMES[:6])
@pytest.mark.parametrize('value',[np.inf,-np.inf,np.finfo('float32').max])
def test_float_extremes(name,value):
    a=sample('float32',(3,43)); a[1,18]=value; a[1,19]=-value
    with np.errstate(invalid='ignore',over='ignore'):
        compare(name,a)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('options',[{'mode':'unknown'},{'footprint':[[1,1],[1,1]]},
                                  {'footprint':()},{'footprint':np.ones(3)}])
def test_invalid_arguments(name,options):
    a=sample('uint8',(3,7))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',FutureWarning)
        with pytest.raises((TypeError, ValueError)):
            getattr(xx.morphology,name)(a,**options)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('shape,fp_shape',[
    ((19,35),(17,1)),((19,35),(1,17)),((19,35),(31,31)),
    ((71,137),(65,129)),((519,521),(31,31))])
@pytest.mark.parametrize('pattern',['random','zeros','ones'])
def test_packed_boolean_rectangles(name,shape,fp_shape,pattern):
    a=sample('bool',shape) if pattern=='random' else np.full(shape,pattern=='ones',dtype=bool)
    fp=np.ones(fp_shape,dtype=bool)
    modes=('ignore','min','max') if name.startswith('binary_') else MODES
    for mode in modes:
        compare(name,a,footprint=fp,mode=mode)


@pytest.mark.parametrize('name',NAMES[:6])
@pytest.mark.parametrize('cval',[-2.5,0,.5,1,2,256])
def test_boolean_storage_and_constants(name,cval):
    a=np.arange(37*69,dtype=np.uint8).reshape(37,69)%3
    a=a.view(bool)
    compare(name,a,footprint=np.ones((31,31)),mode='constant',cval=cval)
    canonical=(a.view(np.uint8)!=0)
    compare(name,canonical,footprint=np.ones((31,31)),mode='constant',cval=cval)


@pytest.mark.parametrize('name',NAMES)
def test_packed_boolean_inplace_and_strided_out(name):
    source=sample('bool',(33,67))
    fp=np.ones((31,31))
    expected=expected_result(name,source,fp)
    image=source.copy()
    assert getattr(xx.morphology,name)(image,fp,out=image) is image
    np.testing.assert_array_equal(image,expected)
    out=np.zeros((33,134),dtype=bool)[:,::2]
    assert getattr(xx.morphology,name)(source,fp,out=out) is out
    np.testing.assert_array_equal(out,expected)


@pytest.mark.parametrize('name',NAMES[:6])
@pytest.mark.parametrize('dtype',['uint32','uint64'])
@pytest.mark.parametrize('cval',[-np.inf,np.inf,-2.**63-2048,2.**63+2048,2.**63+2.**31,2.**64-4096])
@pytest.mark.parametrize('fp',[np.array([[1,0,1]]),np.ones((1,3)),np.ones((1,2))])
def test_unsigned_constant_cast_boundaries(name,dtype,cval,fp):
    compare(name,sample(dtype,(3,41)),footprint=fp,mode='constant',cval=cval)

def test_native_namespace_and_exports():
    import json
    from importlib import import_module
    from pathlib import Path

    expected = set("""
        erosion dilation opening closing white_tophat black_tophat
        binary_erosion binary_dilation binary_opening binary_closing
        isotropic_erosion isotropic_dilation isotropic_opening isotropic_closing
        label remove_small_objects remove_small_holes remove_objects_by_distance
        footprint_rectangle diamond disk ball ellipse octagon octahedron star
        footprint_from_sequence mirror_footprint pad_footprint max_tree max_tree_local_maxima
        area_opening area_closing diameter_opening diameter_closing reconstruction h_maxima h_minima
        local_maxima local_minima flood flood_fill thin skeletonize convex_hull_image convex_hull_object medial_axis
    """.split())
    ext_spec = json.loads((Path(__file__).resolve().parents[1] / "spec" / "extensions.json").read_text(encoding="utf-8"))
    ext_morphology = {e["api"].split(".", 1)[1] for e in ext_spec["entries"] if e["api"].startswith("morphology.")}
    module = import_module("slimcv.morphology")
    assert module is xx._core.morphology and module.__file__ is None
    assert len(set(module.__all__)) == len(module.__all__)
    assert len(set(module.__all__) - ext_morphology) == len(expected) == 47
    assert set(module.__all__) - ext_morphology == expected
    assert all(getattr(module,name).__module__ == module.__name__ for name in expected)
    assert import_module("slimcv.morphology.gray").erosion is module.erosion
    assert import_module("slimcv.morphology.max_tree").max_tree is module.max_tree


@pytest.mark.parametrize("name", ["isotropic_erosion","isotropic_dilation","isotropic_opening","isotropic_closing"])
def test_isotropic_spacing_and_output(name):
    a = np.zeros((9,11), dtype=bool)
    a[1:8,3:8] = True
    a[4,6] = False
    spacing = (2,1)
    # Explicit Euclidean neighborhoods for the two primitive operations.
    y,x = np.ogrid[-1:2,-2:3]
    fp = (y*spacing[0])**2+x*x <= 4
    first = "erosion" if name.endswith(("erosion","opening")) else "dilation"
    expected = numpy_filter(first, a, fp, mode="ignore")
    if name.endswith(("opening","closing")):
        second = "dilation" if first == "erosion" else "erosion"
        expected = numpy_filter(second,expected,fp,mode="ignore")
    if reference is not None:
        np.testing.assert_array_equal(expected,getattr(reference,name)(a,2,spacing=spacing))
    out = np.empty((9,22),dtype=bool)[:,::2]
    assert getattr(xx.morphology,name)(a,2,out=out,spacing=spacing) is out
    np.testing.assert_array_equal(out,expected)


@pytest.mark.parametrize("connectivity",[1,2])
@pytest.mark.parametrize("dtype",[np.uint8,np.int16,np.float32])
def test_max_tree_construction_and_reuse(connectivity,dtype):
    m = xx.morphology
    a = np.random.default_rng(452).integers(0,7,(7,9)).astype(dtype)[:,::-1]
    parent, order = m.max_tree(a,connectivity)
    assert parent.shape == a.shape and order.shape == (a.size,)
    assert parent.dtype == order.dtype == np.int64
    np.testing.assert_array_equal(order,np.argsort(a.ravel(),kind="stable"))
    assert np.all(a.ravel()[parent] <= a)
    if reference is not None:
        p,s = reference.max_tree(a,connectivity)
        np.testing.assert_array_equal(p,parent)
        np.testing.assert_array_equal(s,order)
    for name in ("max_tree_local_maxima","area_opening","area_closing","diameter_opening","diameter_closing"):
        extra = {} if name == "max_tree_local_maxima" else {name.split("_")[0]+"_threshold":4}
        if name.endswith("closing"):
            inverse = 1-a if dtype==np.float32 else ~a
            p,s = m.max_tree(inverse,connectivity)
        else:
            p,s = parent,order
        expected = getattr(m,name)(a,connectivity=connectivity,**extra)
        got = getattr(m,name)(a,parent=p,tree_traverser=s,**extra)
        np.testing.assert_array_equal(got,expected)
        if reference is not None:
            np.testing.assert_array_equal(got,getattr(reference,name)(a,connectivity=connectivity,**extra))


@pytest.mark.parametrize("name",["thin","skeletonize","convex_hull_image","convex_hull_object","medial_axis"])
def test_planar_topology_and_distance(name):
    a = np.zeros((13,17),dtype=bool)
    a[2:10,2:5] = a[8:11,3:12] = True
    a[4:7,10:12] = True
    options = {"return_distance":True,"rng":65} if name=="medial_axis" else {}
    got = getattr(xx.morphology,name)(a,**options)
    actual = got[0] if options else got
    if options:
        sites = np.argwhere(~a)
        dist = np.min(np.sum((np.indices(a.shape).T[:,:,None,:] - sites)**2,axis=-1),axis=-1).T
        np.testing.assert_array_equal(got[1],np.sqrt(dist))
    assert actual.shape == a.shape and actual.dtype == bool
    if "hull" in name:
        assert np.all(actual[a]) and actual.sum()>a.sum()
    else:
        assert 0 < actual.sum() < a.sum() and np.all(a[actual])
    if reference is not None:
        wanted=getattr(reference,name)(a,**options)
        np.testing.assert_array_equal(actual,wanted[0] if options else wanted)
        if options:
            np.testing.assert_array_equal(got[1],wanted[1])


@pytest.mark.parametrize("name", ["thin", "skeletonize", "medial_axis"])
def test_planar_topology_on_wide_image(name):
    small = np.zeros((17, 23), dtype=bool)
    small[2:15, 3:10] = small[5:10, 8:21] = True
    padded = np.pad(small, ((0, 0), (300, 300)))
    kwargs = {"rng": 42} if name == "medial_axis" else {}
    function = getattr(xx.morphology, name)
    got = function(padded, **kwargs)
    expected = np.pad(function(small, **kwargs), ((0, 0), (300, 300)))
    np.testing.assert_array_equal(got, expected)
    if reference is not None:
        np.testing.assert_array_equal(got, getattr(reference, name)(padded, **kwargs))


def test_volumetric_lee_centerline():
    prism = np.zeros((9, 11, 13), dtype=bool)
    prism[1:8, 4:7, 5:8] = True
    expected = np.zeros_like(prism)
    expected[1:8, 5, 6] = True
    for kwargs in ({}, {"method": "lee"}):
        got = xx.morphology.skeletonize(prism, **kwargs)
        np.testing.assert_array_equal(got, expected)
        if reference is not None:
            np.testing.assert_array_equal(got, reference.skeletonize(prism, **kwargs))


def test_volumetric_convex_hull():
    tetrahedron = np.zeros((7, 7, 7), dtype=bool)
    for vertex in [(1, 1, 1), (5, 1, 1), (1, 5, 1), (1, 1, 5)]:
        tetrahedron[vertex] = True
    grid = np.indices(tetrahedron.shape)
    expected = (grid >= 1).all(axis=0) & (grid.sum(axis=0) <= 7)
    got = xx.morphology.convex_hull_image(tetrahedron, offset_coordinates=False)
    np.testing.assert_array_equal(got, expected)
    if reference is not None:
        np.testing.assert_array_equal(got, reference.convex_hull_image(tetrahedron, offset_coordinates=False))


@pytest.mark.parametrize("name, allow_borders, expected", [
    ("local_maxima", True, [0, 1, 3, 4, 7]),
    ("local_maxima", False, [3, 4]),
    ("local_minima", True, [2, 6]),
    ("local_minima", False, [2, 6]),
])
def test_local_extrema_plateau_indices(name, allow_borders, expected):
    a = np.array([3., 3., 1., 3., 3., 2., 0., 2.])
    kwargs = {"allow_borders": allow_borders}
    func = getattr(xx.morphology, name)
    mask = func(a, **kwargs)
    np.testing.assert_array_equal(np.flatnonzero(mask), expected)
    indices = func(a, indices=True, **kwargs)
    assert isinstance(indices, tuple) and len(indices) == 1
    np.testing.assert_array_equal(indices[0], expected)
    if reference is not None:
        np.testing.assert_array_equal(mask, getattr(reference, name)(a, **kwargs))


@pytest.mark.parametrize("name, expected", [("local_maxima", [2, 6]), ("local_minima", [7])])
def test_local_extrema_with_nan(name, expected):
    image = np.array([1., 2., 6., 2., np.nan, 2., 7., 2., 3.])
    actual = getattr(xx.morphology, name)(image)
    np.testing.assert_array_equal(np.flatnonzero(actual), expected)
    if reference is not None:
        np.testing.assert_array_equal(actual, getattr(reference, name)(image))


@pytest.mark.parametrize("dtype", [np.float16, np.complex128, object])
def test_local_extrema_unsupported_dtype(dtype):
    image = np.array([1, 2, 1], dtype=dtype)
    for name in ("local_minima", "local_maxima"):
        with pytest.raises(TypeError):
            getattr(xx.morphology, name)(image)
        if reference is not None:
            with pytest.raises(TypeError):
                getattr(reference, name)(image)


@pytest.mark.parametrize("name", ["isotropic_erosion", "isotropic_dilation"])
def test_four_dimensional_euclidean_neighborhood(name):
    foreground = np.zeros((5, 7, 5, 7), dtype=bool)
    center = (2, 3, 2, 3)
    foreground[center] = True
    grid = np.indices(foreground.shape)
    radius, spacing = 2.5, (2, 1, 3, 2)
    ball = sum(((grid[d] - center[d]) * s) ** 2 for d, s in enumerate(spacing)) <= radius**2
    erode = name == "isotropic_erosion"
    image = ~foreground if erode else foreground
    actual = getattr(xx.morphology, name)(image, radius, spacing=spacing)
    np.testing.assert_array_equal(actual, ~ball if erode else ball)
    if reference is not None:
        np.testing.assert_array_equal(actual, getattr(reference, name)(image, radius, spacing=spacing))
