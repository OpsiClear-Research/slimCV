"""Each native color transform versus the pinned upstream implementation."""
import warnings
import numpy as np
import pytest
import slimcv as xx

FUNCTIONS = ['rgb2yuv','yuv2rgb','rgb2yiq','yiq2rgb','rgb2ypbpr','ypbpr2rgb',
             'rgb2ycbcr','ycbcr2rgb','rgb2ydbdr','ydbdr2rgb','rgb2rgbcie',
             'rgbcie2rgb','rgb2xyz','xyz2rgb']
DTYPES = [np.bool_,np.uint8,np.int8,np.uint16,np.int16,np.uint32,np.int32,
          np.uint64,np.int64,np.float32,np.float64]


def float_image(value):
    a = np.asarray(value)
    if a.dtype.kind == 'b':
        return a.astype(np.float64)
    if a.dtype.kind in 'iu':
        return np.maximum(a.astype(np.float64) * (1 / np.iinfo(a.dtype).max), -1)
    return a.astype(np.float32 if a.dtype.itemsize <= 4 else np.float64, copy=False)


class MatrixReference:
    def __getattr__(self, name):
        if name not in FUNCTIONS:
            raise AttributeError(name)
        left, right = name.split('2')
        matrix = getattr(xx.color, right + '_from_' + left)

        def convert(image, *, channel_axis=-1):
            axis = -1 if channel_axis is None else channel_axis
            if isinstance(axis, tuple):
                if len(axis) != 1:
                    raise ValueError("single channel axis required")
                axis = axis[0]
            a = np.moveaxis(np.asarray(image), axis, -1)
            if a.shape[-1] != 3:
                raise ValueError("three channels required")
            if left == 'ycbcr':
                a = a.copy()
                for k, offset in enumerate((16,128,128)):
                    a[...,k] -= offset
            a = float_image(a)
            if name == 'rgb2xyz':
                mask = a > .04045
                a = a.copy()
                a[mask] = ((a[mask]+.055)/1.055)**2.4
                a[~mask] /= 12.92
            out = a @ matrix.T.astype(a.dtype)
            if right == 'ycbcr':
                out += np.array([16,128,128], dtype=out.dtype)
            if name == 'xyz2rgb':
                mask = out > .0031308
                out[mask] = 1.055*out[mask]**(1/2.4)-.055
                out[~mask] *= 12.92
                np.clip(out, 0, 1, out=out)
            return np.moveaxis(out, -1, axis)
        return convert


try:
    from skimage import color as original
except ModuleNotFoundError:
    original = MatrixReference()


@pytest.fixture(autouse=True, params=[1,4])
def configuration(request):
    xx.set_num_threads(request.param)
    yield
    xx.set_num_threads(1)
def compare(name, a, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        try:
            expected = getattr(original,name)(a, **options)
        except (ValueError, TypeError, IndexError, OverflowError, AttributeError) as error:
            with pytest.raises((TypeError, ValueError, IndexError, OverflowError)):
                getattr(xx.color,name)(a, **options)
            return
        actual = getattr(xx.color,name)(a, **options)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    tol = 2e-6 if actual.dtype == np.float32 else 2e-13
    absolute = tol
    if actual.dtype == np.float32:
        # BLAS may fuse products; cancellation amplifies relative error near
        # zero. Bound absolute dot-product roundoff using the reference matrix.
        colorconv = xx.color
        left,right = name.split('2')
        matrix = getattr(colorconv,right+'_from_'+left)
        magnitude = np.max(np.abs(a)[np.isfinite(a)],initial=0)
        absolute += 4*np.finfo(np.float32).eps*np.max(np.sum(np.abs(matrix),axis=1))*magnitude
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=absolute)
    if isinstance(a,np.ndarray):
        assert not np.shares_memory(actual,a)


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('dtype',DTYPES)
def test_integer_widths_and_floating_extrema(name,dtype):
    dtype = np.dtype(dtype)
    if dtype.kind == 'b':
        a = np.tile(np.eye(3,dtype=dtype),(19,1))
    elif dtype.kind in 'ui':
        info = np.iinfo(dtype)
        a = np.tile(np.array([info.min,info.max,0,1,info.max//2,info.max//2+1],dtype=dtype),(19,1)).reshape(-1,3)
    else:
        a = np.random.default_rng(5).uniform(-2,2,(19,23,3)).astype(dtype)
        a[0,:3] = [[0,0,0],[1,1,1],[-0.0,0.04045,0.0031308]]
    before = a.copy()
    compare(name,a)
    np.testing.assert_array_equal(a,before)
    if dtype.kind in 'ui':
        bits = np.random.default_rng(92).integers(0,256,67*3*dtype.itemsize,dtype=np.uint8)
        compare(name,bits.view(dtype).reshape(67,3))


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('axis',[-4,-3,-2,-1,0,1,2,3,None,(1,)])
def test_arbitrary_dimensions_and_channel_axes(name,dtype,axis):
    a = np.random.default_rng(81).integers(0,256,(2,7,9,3),dtype=np.uint8)
    if dtype != np.uint8:
        a = (a/255).astype(dtype)
    if axis is not None:
        a = np.moveaxis(a,-1,axis[0] if isinstance(axis,tuple) else axis)
    compare(name,a,channel_axis=axis)


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('shape',[(3,),(7,3),(0,3),(2,0,3),(2,1,5,3)])
def test_one_pixel_empty_and_nd(name,shape):
    compare(name,np.zeros(shape,dtype=np.float64))


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_parallel_strides_tails_and_alignment(name,dtype):
    a = np.random.default_rng(33).integers(0,256,(513,515,3),dtype=np.uint8)
    if dtype != np.uint8:
        a = (a/255).astype(dtype)
    compare(name,a)
    compare(name,a[::-1,::3,::-1])
    compare(name,a[::-1,::-1])
    compare(name,np.ascontiguousarray(np.moveaxis(a,-1,0)),channel_axis=0)
    storage = np.empty(a.nbytes+1,dtype=np.uint8)
    unaligned = np.ndarray(a.shape,dtype=dtype,buffer=storage,offset=1)
    unaligned[:] = a
    compare(name,unaligned)


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('shape',[(),(1,),(2,),(2,4),(2,3,4)])
def test_invalid_shape(name,shape):
    compare(name,np.zeros(shape))


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_nonfinite_and_srgb_boundary_pixels(name,dtype):
    a = np.tile(np.array([[np.nan,0,1],[0,np.inf,1],[-np.inf,1,0],
                         [0.04045,np.nextafter(0.04045,0),np.nextafter(0.04045,1)],
                         [0.0031308,np.nextafter(0.0031308,0),np.nextafter(0.0031308,1)],
                         [1e-300,-1e-300,-0.0]],dtype=dtype),(17,1))
    compare(name,a)


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('axis',[3,-3,(),(0,1),1.5])
def test_invalid_channel_axes(name,axis):
    compare(name,np.zeros((7,3)),channel_axis=axis)


@pytest.mark.parametrize('name',FUNCTIONS)
def test_noncanonical_boolean_storage(name):
    a = np.tile(np.array([0,1,2,128,255,0],dtype=np.uint8),19).view(np.bool_).reshape(-1,3)
    compare(name,a)


@pytest.mark.parametrize('name',FUNCTIONS)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_broadcast_and_uniform_strided_views(name,dtype):
    pixel = np.array([0.2,0.6,0.9],dtype=dtype)
    compare(name,np.broadcast_to(pixel,(19,3)))
    compare(name,np.broadcast_to(np.arange(19,dtype=dtype)[:,None]/dtype(19),(19,3)))
    a = np.random.default_rng(7).random((3,14,26)).astype(dtype)
    compare(name,a[:,:,::2],channel_axis=0)
    compare(name,a[:,::2,::2],channel_axis=0)
    compare(name,a[:,::-1,::-1],channel_axis=0)


@pytest.mark.parametrize('name',FUNCTIONS)
def test_array_like_and_identity(name):
    image = [[0,1,0],[1,0,1]]
    np.testing.assert_allclose(getattr(xx.color,name)(image), getattr(original,name)(np.asarray(image)))
    assert getattr(xx,name) is getattr(xx.color,name)


@pytest.mark.parametrize('name',[n for n in FUNCTIONS if n != 'rgb2yuv'])
def test_half_precision(name):
    a = np.zeros((7,3), dtype=np.float16)
    compare(name, a)


def test_color_pipeline_can_swap_backend():
    def pipeline(backend,a):
        return backend.color.xyz2rgb(backend.color.rgb2xyz(a))
    a = np.random.default_rng(9).random((17,21,3))
    np.testing.assert_allclose(pipeline(xx,a),original.xyz2rgb(original.rgb2xyz(a)),rtol=2e-13,atol=2e-13)


PERCEPTUAL = ('rgb2hsv','hsv2rgb','xyz2lab','lab2xyz','rgb2lab','lab2rgb','lab2lch','lch2lab',
              'xyz2luv','luv2xyz','rgb2luv','luv2rgb')


@pytest.mark.parametrize('dtype',[np.uint8,np.float16,np.float32,np.float64])
@pytest.mark.parametrize('axis',[0,-1])
def test_perceptual_transforms_and_compositions(dtype,axis):
    rng = np.random.default_rng(316)
    raw = rng.uniform(.08,.93,(7,9,3))
    rgb = np.moveaxis((raw*255).astype(dtype) if dtype == np.uint8 else raw.astype(dtype),-1,axis)
    options = {'channel_axis':axis}
    xyz = xx.color.rgb2xyz(rgb,**options)
    lab = xx.color.xyz2lab(xyz,**options)
    luv = xx.color.xyz2luv(xyz,**options)
    hsv = xx.color.rgb2hsv(rgb,**options)
    lch = xx.color.lab2lch(lab,**options)
    source = dict(rgb=rgb,xyz=xyz,lab=lab,luv=luv,hsv=hsv,lch=lch)
    expected = dict(xyz=xyz,lab=lab,luv=luv,hsv=hsv,lch=lch,rgb=float_image(rgb))
    for name in PERCEPTUAL:
        left,right = name.split('2')
        function = getattr(xx.color,name)
        result = function(source[left],**options)
        assert getattr(xx,name) is function
        np.testing.assert_allclose(result,expected[right],rtol=3e-4,atol=8e-5)
        if not isinstance(original,MatrixReference):
            target = getattr(original,name)(source[left],**options)
            assert result.dtype == target.dtype
            tol = 2e-4 if result.dtype == np.float32 else 8e-12
            np.testing.assert_allclose(result,target,rtol=tol,atol=tol)
    gray = xx.rgb2gray(rgb,**options)
    np.testing.assert_allclose(gray,np.moveaxis(float_image(rgb),axis,-1) @ [.2125,.7154,.0721],rtol=2e-6)
    if not isinstance(original,MatrixReference):
        np.testing.assert_allclose(gray,original.rgb2gray(rgb,**options),rtol=2e-6)


@pytest.mark.parametrize('space', ['HSV','RGB CIE','xyz','yuv','yiq','ypbpr','ycbcr','ydbdr','rgb'])
def test_convert_colorspace(space):
    a = np.array([[[.2,.4,.6],[.1,.8,.4]]])
    converted = xx.convert_colorspace(a,'rgb',space)
    np.testing.assert_allclose(xx.convert_colorspace(converted,space,'rgb'),a,atol=4e-13)
    if not isinstance(original,MatrixReference):
        np.testing.assert_allclose(converted,original.convert_colorspace(a,'rgb',space),atol=4e-13)
    if space == 'rgb':
        assert converted is a


@pytest.mark.parametrize('illuminant',['A','B','C','D50','D55','D65','D75','E'])
@pytest.mark.parametrize('observer',['2','10','R'])
def test_whitepoints(illuminant,observer):
    kw = dict(illuminant=illuminant.lower(),observer=observer,dtype=np.float32)
    white = xx.color.xyz_tristimulus_values(**kw)
    assert white.shape == (3,) and white.dtype == np.float32 and white[1] == 1
    np.testing.assert_allclose(xx.lab2xyz(np.array([100.,0.,0.]),illuminant,observer),white,rtol=2e-7)
    if not isinstance(original,MatrixReference):
        np.testing.assert_array_equal(white,original.xyz_tristimulus_values(**kw))
