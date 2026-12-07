"""Adaptive equalization across image dtypes, layouts and kernel sizes."""
import warnings
import numpy as np
import pytest
try:
    from skimage.exposure import equalize_adapthist as original
except ModuleNotFoundError:
    original = None
import slimcv as xx


@pytest.fixture(autouse=True,params=[1,4])
def configuration(request):
    previous = xx.get_num_threads()
    xx.set_num_threads(request.param)
    try:
        yield
    finally:
        xx.set_num_threads(previous)


def compare(image, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        actual = xx.exposure.equalize_adapthist(image, **options)
        if original:
            expected = original(image, **options)
        else:
            # The same image in a different physical layout must produce the
            # same tiles and interpolation, including non-contiguous channels.
            expected = xx.exposure.equalize_adapthist(np.asfortranarray(image), **options)
    color = image.ndim == 3 and image.shape[-1] in (3, 4)
    assert actual.shape == (image.shape[:2] + (3,) if color else image.shape)
    assert actual.dtype == (np.float32 if image.dtype.kind == 'f' and image.itemsize <= 4 else np.float64)
    assert actual.min() >= 0 and actual.max() <= 1
    if color:
        tol = 2e-6 if actual.dtype == np.float32 else 2e-13
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('dtype',[np.bool_,np.uint8,np.int8,np.uint16,np.int16,np.uint32,np.int32,np.uint64,np.int64,np.float16,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(57,),(17,23),(7,9,11),(3,5,7,9)])
@pytest.mark.parametrize('bins',[7,32,256])
def test_real_images(dtype,shape,bins):
    image=np.random.default_rng(815).integers(0,256,shape,dtype=np.uint8).astype(dtype)
    if dtype==np.bool_:image=image>0
    elif np.issubdtype(dtype,np.floating):image=image/dtype(255)
    compare(image,kernel_size=3,nbins=bins)


@pytest.mark.parametrize('shape',[(1,1),(3,5),(11,17),(5,7,9),(2,3,5,7)])
@pytest.mark.parametrize('kind',['random','zero','constant','ramp'])
@pytest.mark.parametrize('clip',[0.,.001,.01,.1,1.,2.])
def test_histogram_clipping_and_edges(shape,kind,clip):
    image=np.random.default_rng(996).integers(0,65536,shape,dtype=np.uint16)
    if kind=='zero':image[:]=0
    elif kind=='constant':image[:]=13579
    elif kind=='ramp':image=np.arange(image.size,dtype=np.uint16).reshape(shape)
    compare(image,kernel_size=tuple(2+d for d in range(image.ndim)),clip_limit=clip)


@pytest.mark.parametrize('kernel',[None,1,2,3,8,31,(3,7),(2,4)])
@pytest.mark.parametrize('layout',['contiguous','reversed','fortran','readonly','broadcast','unaligned'])
def test_layouts_and_large_kernels(kernel,layout):
    image=np.random.default_rng(76).integers(0,65536,(13,19),dtype=np.uint16)
    if layout=='reversed':image=image[::-1,::2]
    elif layout=='fortran':image=np.asfortranarray(image)
    elif layout=='readonly':image.flags.writeable=False
    elif layout=='broadcast':image=np.broadcast_to(image[:1,:1],image.shape)
    elif layout=='unaligned':
        memory=np.empty(image.nbytes+1,dtype=np.uint8)
        unaligned=np.ndarray(image.shape,dtype=image.dtype,buffer=memory,offset=1)
        unaligned[:]=image;image=unaligned
    compare(image,kernel_size=kernel)


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16,np.float16,np.float32,np.float64])
@pytest.mark.parametrize('channels',[3,4])
@pytest.mark.parametrize('kernel',[None,3,(5,7)])
def test_color_adapter(dtype,channels,kernel):
    image=np.random.default_rng(18).integers(0,256,(17,23,channels),dtype=np.uint8).astype(dtype)
    if np.issubdtype(dtype,np.floating):image/=dtype(255)
    compare(image,kernel_size=kernel)


@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(513,517),(65,67,69)])
def test_parallel_and_simd_boundaries(dtype,shape):
    image=np.random.default_rng(52).integers(0,256,shape,dtype=np.uint8).astype(dtype)
    if dtype!=np.uint8:image/=dtype(255)
    compare(image,kernel_size=tuple(11+2*d for d in range(len(shape))))




@pytest.mark.parametrize('kernel',[0,-1,(),(2,),(2,3,4),(0,-1),(-1,0)])
def test_kernel_errors(kernel):
    with pytest.raises(ValueError):
        xx.exposure.equalize_adapthist(np.arange(35, dtype=np.uint8).reshape(5, 7), kernel_size=kernel)


@pytest.mark.parametrize('clip',[np.float16(.01),np.float32(.01),np.float64(.01),-1.,float('nan')])
def test_scalar_metadata(clip):
    compare(np.arange(19*23,dtype=np.uint16).reshape(19,23),kernel_size=7,clip_limit=clip)


def test_positive_infinite_clip_limit():
    image = np.arange(35, dtype=np.uint8).reshape(5, 7)
    with pytest.raises(ValueError):
        xx.exposure.equalize_adapthist(image, clip_limit=np.inf)
    if original:
        with pytest.raises(OverflowError):
            original(image, clip_limit=np.inf)


def test_saved_clahe_pixel_values():
    image = np.arange(35, dtype=np.uint16).reshape(5, 7)
    expected = [[0,0,0,0,0,.16663615,.16663615],
                [.16663615,.16663615,.16663615,.33336385,.33336385,.33336385,.33336385],
                [.33336385,.5,.5,.5,.5,.5,.66663615],
                [.66663615,.66663615,.66663615,.66663615,.83336385,.83336385,.83336385],
                [.83336385,.83336385,1,1,1,1,1]]
    actual = xx.exposure.equalize_adapthist(image, kernel_size=3, nbins=7)
    np.testing.assert_allclose(actual, expected, atol=5e-9)
    compare(image, kernel_size=3, nbins=7)




@pytest.mark.parametrize('ndim',[5,6,7,8])
def test_higher_dimensions(ndim):
    image=np.random.default_rng(ndim).integers(0,256,(2,)*ndim,dtype=np.uint8)
    compare(image,kernel_size=3 if ndim<7 else 2,nbins=17)




@pytest.mark.parametrize('bins',[1,2,3,257,16384,65536])
def test_bin_extremes(bins):
    compare(np.arange(35,dtype=np.uint16).reshape(5,7),kernel_size=3,nbins=bins)


@pytest.mark.parametrize('shape',[(1,),(1,7,1),(1,1,1,1)])
def test_singleton_axes(shape):
    compare(np.full(shape,4321,dtype=np.uint16),kernel_size=3)


def test_memmap(tmp_path):
    image=np.memmap(tmp_path/'clahe.bin',mode='w+',dtype=np.uint16,shape=(17,19))
    image[:]=np.arange(image.size,dtype=np.uint16).reshape(image.shape)
    compare(image,kernel_size=5)


@pytest.mark.parametrize('dtype',[np.uint8,np.float16])
def test_zero_dimensional_kernel_error(dtype):
    with pytest.raises(TypeError):
        xx.exposure.equalize_adapthist(np.ones((5, 7), dtype=dtype), kernel_size=np.array(3))


@pytest.mark.parametrize('kernel',[float('nan'),float('inf')])
@pytest.mark.parametrize('dtype',[np.uint8,np.float16])
def test_nonfinite_kernel(dtype, kernel):
    with pytest.raises(ValueError):
        xx.exposure.equalize_adapthist(np.ones((5, 7), dtype=dtype), kernel_size=kernel)


@pytest.mark.parametrize('color',[False,True])
def test_unrepresentable_kernel(color):
    shape = (5, 7, 3) if color else (5, 7)
    with pytest.raises(ValueError):
        xx.exposure.equalize_adapthist(np.ones(shape, dtype=np.uint32), kernel_size=2**31+1)


@pytest.mark.parametrize('dtype',[int,bool,np.int8,np.uint8,np.int16,np.uint16,np.int32,np.uint32,np.int64,np.uint64])
def test_bin_scalar_promotion(dtype):
    image = np.arange(35, dtype=np.uint16).reshape(5, 7)
    actual = xx.exposure.equalize_adapthist(image, kernel_size=3, nbins=dtype(32))
    expected = xx.exposure.equalize_adapthist(image, kernel_size=3, nbins=int(dtype(32)))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
@pytest.mark.parametrize('layout',['fortran','transpose','reversed','readonly'])
def test_float_preparation_layouts(dtype,layout):
    image=(np.random.default_rng(21).integers(0,256,(17,23),dtype=np.uint8)/255).astype(dtype)
    image[0,0]=0
    if layout=='fortran':image=np.asfortranarray(image)
    elif layout=='transpose':image=image.T
    elif layout=='reversed':image=image[::-1,::2]
    else:image.flags.writeable=False
    compare(image,kernel_size=5)
