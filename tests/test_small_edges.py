"""Reference contracts for reflected Laplace and Roberts filters."""
import warnings
import numpy as np
import pytest
try:
    from skimage import filters as original
except ModuleNotFoundError:
    original = None

live_reference = pytest.mark.skipif(original is None, reason="requires a live scikit-image reference")
import slimcv as xx

NAMES=('laplace','roberts','roberts_pos_diag','roberts_neg_diag')
REAL=(np.bool_,np.uint8,np.int8,np.uint16,np.int16,np.uint32,np.int32,np.uint64,np.int64,np.float16,np.float32,np.float64)


def sample(dtype,shape,seed=411):
    rng=np.random.default_rng(seed);kind=np.dtype(dtype).kind
    if kind=='b':return rng.random(shape)>.5
    if kind in 'iu':
        info=np.iinfo(dtype);return rng.integers(int(info.min),int(info.max)+1,shape,dtype=dtype)
    return rng.normal(size=shape).astype(dtype)


@pytest.fixture(autouse=True,params=[1,4])
def native(request):

    xx.set_num_threads(request.param)
    yield

    xx.set_num_threads(1)


def check(name,image,**options):
    with warnings.catch_warnings(record=True) as expected_notices:
        warnings.simplefilter('always');expected=getattr(original,name)(image,**options)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always');actual=getattr(xx.filters,name)(image,**options)
    assert [(type(w.message),str(w.message)) for w in notices]==[(type(w.message),str(w.message)) for w in expected_notices]
    assert actual.dtype==expected.dtype and actual.shape==expected.shape
    tolerance=2e-6 if expected.dtype==np.float32 else 2e-13
    np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance)
    assert not np.shares_memory(actual,image)
    return actual,expected


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('shape',[(1,1),(1,17),(17,1),(2,2),(3,7),(17,19),(129,131)])
def test_shapes_and_dtypes(name,dtype,shape):
    image=sample(dtype,shape)
    check(name,image)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('layout',['reversed','stepped','fortran','unaligned','readonly'])
def test_layouts(name,dtype,layout):
    image=sample(dtype,(33,35),412)
    if layout=='reversed':image=image[::-1,::-1]
    elif layout=='stepped':image=np.tile(image,(2,2))[::2,::2]
    elif layout=='fortran':image=np.asfortranarray(image)
    elif layout=='readonly':image.flags.writeable=False
    else:
        storage=np.empty(image.nbytes+1,dtype=np.uint8)
        view=np.ndarray(image.shape,dtype=dtype,buffer=storage,offset=1)
        view[:]=image;image=view
    check(name,image)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('scale',[.1,1.,10000.])
def test_floating_rounding(name,dtype,scale):
    image=(np.random.default_rng(413).normal(size=(257,263))*scale).astype(dtype)
    check(name,image)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_signed_zero(name,dtype):
    image=np.zeros((17,19),dtype=dtype)
    image[::2,::3]=-0.
    actual,expected=check(name,image)
    np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('case',['complex-mask','complex','object','nonfinite','subclass','empty','volume'])
def test_unsupported_options_remain_explicit(name,case):
    image=np.ones((5,7),dtype=np.float32);options={}
    if case=='complex-mask':options['mask']=np.ones_like(image,dtype=np.complex64)
    elif case=='complex':image=image.astype(np.complex64)
    elif case=='object':image=image.astype(object)
    elif case=='nonfinite':image[1,2]=np.nan
    elif case=='subclass':image=np.ma.array(image)
    elif case=='empty':image=image[:0]
    else:image=image[None,...]
    if name=='laplace' and case in ('empty','volume'):
        check(name,image);return
    if case in ('empty','volume'):
        with pytest.raises(ValueError): getattr(xx.filters,name)(image)
    elif case in ('complex','object','complex-mask'):
        with pytest.raises((TypeError, ValueError)): getattr(xx.filters,name)(image,**options)
    else:
        check(name,image,**options)


@live_reference
@pytest.mark.parametrize('ksize',[np.int64(3),5,7])
def test_laplace_kernel_metadata(ksize):
    image=np.arange(35,dtype=np.float64).reshape(5,7)
    check('laplace',image,ksize=ksize)


@live_reference
@pytest.mark.parametrize('name',NAMES[1:2])
def test_underflow_warning_mode_native(name):
    image=np.full((5,7),np.finfo(np.float32).tiny,dtype=np.float32)
    with np.errstate(under='warn'):
        np.testing.assert_allclose(getattr(xx.filters,name)(image),getattr(original,name)(image))


@live_reference
@pytest.mark.parametrize('name',NAMES[2:])
@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
@pytest.mark.parametrize('policy',['warn','raise','call','print','log'])
def test_directional_convolution_honors_underflow_policies(name,dtype,policy):
    # scipy.ndimage does not replay convolution's floating status as a NumPy
    # underflow warning. Directional Roberts has no squaring stage afterwards.
    minimum=np.nextafter(dtype(0),dtype(1))
    image=np.zeros((5,7),dtype=dtype);image[1::2,1::2]=minimum
    with np.errstate(under=policy):
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always')
            expected=getattr(original,name)(image)
            actual=getattr(xx.filters,name)(image)
        assert not notices
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))


@live_reference
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('shape',[(7,),(1,),(2,5,7),(2,1,17,1),(1,1,17),(1,17,1),(3,3,5,7)])
@pytest.mark.parametrize('ksize',[3,5,8])
def test_laplace_dimensions_and_kernel_metadata(dtype,shape,ksize):
    check('laplace',sample(dtype,shape,419),ksize=ksize)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',REAL)
def test_large_parallel_arrays(name,dtype):
    check(name,sample(dtype,(513,517),420))


@live_reference
def test_all_finite_half_bit_patterns_decode_exactly():
    words=np.arange(65536,dtype=np.uint16)
    half=words[(words&0x7c00)!=0x7c00].view(np.float16)
    actual=xx._core.edge_half(half)
    expected=half.astype(np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32))
    for name in NAMES:check(name,half.reshape(248,256))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',REAL)
def test_numeric_masks(name,dtype):
    image=sample(np.float32,(19,23),421)
    mask=sample(dtype,image.shape,422)
    mask[3:8,7:12]=0
    before=mask.copy()
    if dtype==np.float16:
        with pytest.raises(RuntimeError,match='data type not supported'):getattr(original,name)(image,mask=mask)
        with pytest.raises(RuntimeError,match='data type not supported'):getattr(xx.filters,name)(image,mask=mask)
        return
    check(name,image,mask=mask)
    np.testing.assert_array_equal(mask,before)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('shape',[(),(23,),(1,23),(19,1),(19,23)])
@pytest.mark.parametrize('value',[False,True])
def test_masks_erode_before_broadcasting(name,shape,value):
    image=sample(np.float64,(19,23),423)
    check(name,image,mask=np.full(shape,value,dtype=bool))


@live_reference
@pytest.mark.parametrize('dtype',[np.uint8,np.float16,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(17,),(5,7,9),(5,5,7,9),(3,3,3,3,7),(0,7)])
def test_laplace_nd_masks(dtype,shape):
    image=sample(dtype,shape,424)
    mask=np.ones(shape,dtype=bool)
    if mask.size:mask.flat[mask.size//2]=False
    check('laplace',image,mask=mask)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('layout',['reverse','stepped','fortran','broadcast','alias'])
def test_strided_and_aliasing_masks(name,layout):
    image=sample(np.float32,(33,35),425)
    mask=np.ones(image.shape,dtype=np.float32)
    mask[7:13,11:23]=0
    if layout=='reverse':mask=mask[::-1,::-1]
    elif layout=='stepped':mask=np.tile(mask,(2,2))[::2,::2]
    elif layout=='fortran':mask=np.asfortranarray(mask)
    elif layout=='broadcast':mask=np.ones((35,),dtype=bool)
    else:mask=image
    before=image.copy()
    check(name,image,mask=mask)
    np.testing.assert_array_equal(image,before)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_nonfinite_masks_use_nonzero_truth(name,dtype):
    image=sample(np.float32,(17,19),426)
    mask=np.ones(image.shape,dtype=dtype)
    mask[5,6]=np.nan;mask[7,8]=np.inf;mask[9,10]=-np.inf
    check(name,image,mask=mask)


@live_reference
@pytest.mark.parametrize('name',NAMES)
def test_mask_multiplication_preserves_negative_zero(name):
    image=sample(np.float32,(17,19),427)
    actual,expected=check(name,image,mask=np.zeros(image.shape,dtype=bool))
    np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',['>i2','>u2','>i4','>u4','>i8','>u8','>f2','>f4','>f8'])
@pytest.mark.parametrize('layout',['contiguous','reverse','strided'])
def test_non_native_byte_order(name,dtype,layout):
    image=sample(np.dtype(dtype).newbyteorder('='),(17,19),428).astype(dtype)
    if layout=='reverse':image=image[::-1,::-1]
    elif layout=='strided':image=np.tile(image,(2,2))[::2,::2]
    check(name,image)


@live_reference
@pytest.mark.parametrize('dtype',['>i2','>u4','>i8','>f4','>f8'])
@pytest.mark.parametrize('name',NAMES)
def test_non_native_masks(name,dtype):
    image=sample(np.float64,(19,23),429)
    mask=np.ones(image.shape,dtype=dtype);mask[7:13,9:17]=0
    check(name,image,mask=mask[::-1,::-1])


@live_reference
@pytest.mark.parametrize('dtype',['>f2','>f4','>f8'])
def test_laplace_non_native_volume(dtype):
    image=sample(np.dtype(dtype).newbyteorder('='),(3,7,19),430).astype(dtype)
    check('laplace',image,ksize=7)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('mask_shape',[(0,7),(3,4),(2,5,7)])
def test_mask_shape_errors_follow_upstream(name,mask_shape):
    image=sample(np.float32,(5,7),431)
    with pytest.raises(ValueError):
        getattr(xx.filters,name)(image,mask=np.ones(mask_shape,dtype=bool))


@live_reference
@pytest.mark.parametrize('name',NAMES)
def test_scalar_half_mask_error(name):
    image=sample(np.float64,(17,19),432);mask=np.asarray(1,dtype=np.float16)
    with pytest.raises(RuntimeError,match='data type not supported'):getattr(original,name)(image,mask=mask)
    with pytest.raises(RuntimeError,match='data type not supported'):getattr(xx.filters,name)(image,mask=mask)


@live_reference
def test_empty_half_mask_is_valid_for_empty_laplace():
    check('laplace',np.empty((0,7),dtype=np.float16),mask=np.empty((0,7),dtype=np.float16))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float16,np.float32,np.float64])
def test_readonly_memory_mapped_images_and_masks(name,dtype,tmp_path):
    path=tmp_path/'image.raw'
    data=sample(dtype,(17,19),433)
    writable=np.memmap(path,dtype=dtype,mode='w+',shape=data.shape)
    writable[:]=data;writable.flush();del writable
    image=np.memmap(path,dtype=dtype,mode='r',shape=data.shape)
    actual,expected=check(name,image)
    assert type(actual) is type(expected) is np.ndarray
    mask_path=tmp_path/'mask.raw'
    mask_write=np.memmap(mask_path,dtype=bool,mode='w+',shape=data.shape)
    mask_write[:]=True;mask_write[7:11,8:15]=False;mask_write.flush();del mask_write
    mask=np.memmap(mask_path,dtype=bool,mode='r',shape=data.shape)
    check(name,image,mask=mask)
    np.testing.assert_array_equal(image,data)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_signaling_nan_masks_preserve_warning_behavior(name,dtype):
    image=sample(np.float32,(17,19),434)
    words=np.full(image.shape,0x3f800000 if dtype==np.float32 else 0x3ff0000000000000,
                  dtype=np.uint32 if dtype==np.float32 else np.uint64)
    words[7,9]=0x7f800001 if dtype==np.float32 else 0x7ff0000000000001
    check(name,image,mask=words.view(dtype))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('shape',[(1,513),(513,1)])
def test_skinny_arrays_and_scalar_masks(name,dtype,shape):
    image=sample(dtype,shape,435)
    check(name,image)
    for flag in (False,True):
        actual,expected=check(name,image,mask=np.asarray(flag,dtype=bool))
        np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(1,262145),(262145,1)])
def test_parallel_skinny_arrays(name,dtype,shape):
    check(name,sample(dtype,shape,436))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',['f4','f8'])
def test_equivalent_native_dtype_descriptors(name,dtype):
    alias=np.dtype('>'+dtype).newbyteorder('=')
    image=sample(np.dtype(dtype),(17,19),437).view(alias)
    assert image.dtype==np.dtype(dtype)
    check(name,image)
    if name=='laplace':check(name,image[None,...])


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('layout',['full','broadcast','scalar'])
def test_large_parallel_mask_application(name,dtype,layout):
    image=sample(dtype,(513,517),438)
    if layout=='scalar':mask=np.asarray(False,dtype=bool)
    elif layout=='broadcast':
        mask=np.ones((517,),dtype=bool);mask[127:237]=False
    else:
        mask=np.ones(image.shape,dtype=bool);mask[123:345,135:246]=False
    actual,expected=check(name,image,mask=mask)
    if layout=='scalar':np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))


# Complete public outputs on an asymmetric float32 image (scikit-image 0.26).
REFERENCE_VALUES = {'sobel': [[5.59016990662, 10.07782173157, 7.59111356735, 9.76281261444, 10.735455513],
           [10.7703294754, 6.50480556488, 4.2573466301, 2.13600087166, 8.20060920715],
           [9.0, 1.67705094814, 3.2596013546, 6.04669332504, 1.11803400517],
           [8.55862140656, 3.01039862633, 7.55810832977, 3.71651721001, 8.5]],
 'sobel_h': [[4.5, 5.25, -5.0, -7.25, 4.5], [6.0, 6.25, -4.0, -2.75, 11.5], [9.0, -2.25, 3.0, 6.75, -1.5],
             [7.5, -3.25, 2.0, 2.25, -8.5]],
 'sobel_v': [[6.5, 13.25, 9.5, -11.75, -14.5], [14.0, 6.75, -4.5, 1.25, -1.5], [9.0, 0.75, -3.5, 5.25, 0.5],
             [-9.5, -2.75, 10.5, -4.75, -8.5]],
 'prewitt': [[6.74124956131, 8.83490562439, 5.48229503632, 7.80313396454, 8.87568378448],
             [10.5540933609, 5.44160938263, 1.37436854839, 0.74535596371, 7.09068202972],
             [5.83571434021, 2.17306756973, 1.37436854839, 3.90156698227, 0.70710676908],
             [5.42627382278, 2.50554943085, 5.96750497818, 2.10818529129, 7.00000047684]],
 'prewitt_h': [[5.66666650772, 2.0, -3.33333325386, -4.66666650772, 2.33333325386],
               [7.33333349228, 2.33333325386, -1.0, -1.0, 9.33333301544], [6.0, 3.0, 1.0, 5.0, 0.0],
               [4.33333349228, 2.66666674614, -1.33333337307, 1.33333337307, -7.0]],
 'prewitt_v': [[7.66666650772, 12.33333301544, 7.0, -10.0, -12.33333301544],
               [13.0, 7.33333349228, -1.66666662693, 0.33333334327, -3.66666674614],
               [5.66666650772, 0.66666668653, -1.66666662693, 2.33333325386, -1.0],
               [-6.33333349228, -2.33333325386, 8.33333301544, -2.66666674614, -7.0]],
 'scharr': [[4.73187351227, 11.25503349304, 9.17750358582, 11.29245471954, 12.19695186615],
            [11.01277637482, 7.88218927383, 6.44022989273, 3.18259429932, 9.28119754791],
            [11.37568664551, 4.4127831459, 4.6912484169, 7.75629806519, 2.18303108215],
            [10.92088031769, 5.85134887695, 9.14509773254, 4.92323875427, 9.625]],
 'scharr_h': [[3.625, 7.6875, -6.25, -9.1875, 6.125], [5.0, 9.1875, -6.25, -4.0625, 13.125],
              [11.25, -6.1875, 4.5, 8.0625, -2.625], [9.875, -7.6875, 4.5, 2.9375, -9.625]],
 'scharr_v': [[5.625, 13.9375, 11.375, -13.0625, -16.125], [14.75, 6.3125, -6.625, 1.9375, 0.125],
              [11.5, 0.8125, -4.875, 7.4375, 1.625], [-11.875, -3.0625, 12.125, -6.3125, -9.625]],
 'laplace': [[-4.0, -25.0, 19.0, 40.0, -32.0], [-17.0, 41.0, -18.0, -28.0, 9.0],
             [-35.0, 61.0, -42.0, 6.0, 25.0], [36.0, -55.0, 25.0, 20.0, -26.0]],
 'roberts': [[12.80624866486, 2.54950976372, 12.58967781067, 8.24621105194, 11.0],
             [18.1107711792, 15.0, 4.47213602066, 8.60232543945, 7.0],
             [2.0, 4.74341630936, 10.12422847748, 5.65685415268, 13.00000095367],
             [19.0, 15.0, 2.0, 13.00000095367, 0.0]],
 'roberts_pos_diag': [[18.0, 3.0, -11.0, -10.0, 11.0], [20.0, -15.0, 6.0, 12.0, 7.0],
                      [-2.0, -6.0, 14.0, -8.0, -13.0], [-19.0, 15.0, 2.0, -13.0, 0.0]],
 'roberts_neg_diag': [[-2.0, 2.0, -14.0, 6.0, 11.0], [-16.0, 15.0, -2.0, 2.0, 7.0],
                      [-2.0, -3.0, 3.0, 0.0, -13.0], [19.0, -15.0, -2.0, 13.0, 0.0]]}

@pytest.mark.parametrize('name', REFERENCE_VALUES)
def test_standalone_numerical_values(name):
    image = np.array([[1, 4, 17, 21, 0], [2, 19, 7, 6, 11], [3, 22, 4, 13, 18], [20, 1, 16, 18, 5]], dtype=np.float32)
    actual = getattr(xx.filters, name)(image)
    np.testing.assert_allclose(actual, REFERENCE_VALUES[name], rtol=3e-6, atol=2e-7)
