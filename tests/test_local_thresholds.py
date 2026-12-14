"""Local threshold contracts: integral ordering, reflection and dtype stages."""
import numpy as np
import pytest
try:
    from skimage import filters as original
except ModuleNotFoundError:
    original = None

live_reference = pytest.mark.skipif(original is None, reason="requires a live scikit-image reference")
def integral_statistics(image,window):
    import itertools,math
    widths=tuple(window) if np.ndim(window) else (window,)*image.ndim
    if any(n%2==0 for n in widths):
        raise ValueError("even window")
    dtype=np.float32 if image.dtype.kind=="f" and image.itemsize<=4 else np.float64
    padded=np.pad(image.astype(dtype),[(n//2+1,n//2) for n in widths],mode="reflect")
    def average(data):
        acc=data.astype(np.float64)
        for axis in range(image.ndim):
            acc=acc.cumsum(axis=axis)
        total=None
        for corner in itertools.product((0,1),repeat=image.ndim):
            view=tuple(slice(w*n,w*n+size) for w,n,size in zip(corner,widths,image.shape))
            term=acc[view] if (image.ndim-sum(corner))%2==0 else -acc[view]
            total=term.copy() if total is None else total+term
        out=total.astype(dtype)
        out/=math.prod(widths)
        return out
    mean=average(padded)
    dev=np.sqrt(np.maximum(average(padded*padded)-mean*mean,0))
    return mean,dev


def local_formula(name,image,window_size=15,k=.2,r=None):
    mean,sd=integral_statistics(image,window_size)
    if name=="threshold_niblack":
        return mean-k*sd
    if r is None:
        if image.dtype.kind in "iu":
            bounds=np.iinfo(image.dtype)
            r=.5*(int(bounds.max)-int(bounds.min))
        else:
            r=.5 if image.dtype.kind=="b" else 1.
    return mean*(1+k*(sd/r-1))


import slimcv as xx

NAMES=('threshold_niblack','threshold_sauvola')
DTYPES=(np.bool_,np.uint8,np.int8,np.uint16,np.int16,np.uint32,np.int32,np.uint64,np.int64,np.float32,np.float64)

@pytest.fixture(autouse=True,params=[1,4])
def native(request):
    xx.set_num_threads(request.param)
    yield
    xx.set_num_threads(1)


def assert_local_result(actual,expected):
    assert actual.shape==expected.shape
    assert actual.dtype==expected.dtype
    # Identical integral accumulation order is required even when final output
    # is float32. Float64 output retains the project's strict base tolerance.
    tol=2e-6 if expected.dtype==np.float32 else 2e-13
    np.testing.assert_allclose(actual,expected,rtol=tol,atol=tol,equal_nan=True)


def compare(name,a,**options):
    expected=getattr(original,name)(a,**options) if original else local_formula(name,a,**options)
    actual=getattr(xx.filters,name)(a,**options)
    assert_local_result(actual,expected)
    return actual,expected

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('shape',[(19,),(7,11),(3,7,11),(1,1),(1,9,1)])
@pytest.mark.parametrize('window',[1,3,15])
def test_dtype_dimension_window(name,dtype,shape,window):
    raw=np.random.default_rng(75).integers(0,256,shape,dtype=np.uint8)
    a=(raw>127) if dtype==np.bool_ else raw.astype(dtype)
    if dtype in (np.float32,np.float64):a=a/dtype(73)-dtype(2)
    compare(name,a,window_size=window)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('window',[(1,5),(7,3),np.int64(15),np.array([3,5],dtype=np.int64)])
def test_window_metadata_precision(name,dtype,window):
    a=np.random.default_rng(75).random((13,17)).astype(dtype)
    if dtype==np.uint8:a=np.random.default_rng(75).integers(0,256,a.shape,dtype=dtype)
    compare(name,a,window_size=window)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('k',[0.,-.2,.2,1.,np.float32(.17),np.float64(.17)])
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_weight_promotions(name,k,dtype):
    a=np.random.default_rng(76).normal(size=(17,21)).astype(dtype)
    compare(name,a,k=k)

@pytest.mark.parametrize('r',[None,.7,-2.,np.float32(.37),np.float64(.37)])
@pytest.mark.parametrize('k',[.2,np.float64(.17)])
def test_sauvola_range_promotion(r,k):
    a=np.random.default_rng(77).normal(size=(17,21)).astype(np.float32)
    compare('threshold_sauvola',a,k=k,r=r)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('layout',['reversed','fortran','stepped','readonly','unaligned'])
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_layouts(name,layout,dtype):
    a=np.random.default_rng(78).random((19,23)).astype(dtype)
    if layout=='reversed':a=a[::-1,::-1]
    if layout=='fortran':a=np.asfortranarray(a)
    if layout=='stepped':a=np.tile(a,(2,2))[::2,::2]
    if layout=='readonly':a.flags.writeable=False
    if layout=='unaligned':
        b=np.ndarray(a.shape,dtype=dtype,buffer=bytearray(a.nbytes+1),offset=1);b[:]=a;a=b
    compare(name,a)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_large_parallel(name,dtype):
    a=np.random.default_rng(79).integers(0,256,(513,517),dtype=np.uint8)
    if dtype!=np.uint8:a=(a/255).astype(dtype)
    compare(name,a,window_size=(31,15))

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('value',[0.,-0.,1.,-3.])
def test_constant_and_zero_sign(name,dtype,value):
    a=np.full((11,13),value,dtype=dtype)
    actual,expected=compare(name,a,k=0.)
    np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))

@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('window',[0,2,-1,(3,4),(3,),(),3.5])
def test_invalid_window_contract(name,window):
    a=np.arange(77,dtype=np.float64).reshape(7,11)
    try:getattr(original,name)(a,window_size=window)
    except (ValueError,TypeError,IndexError,RuntimeError) as error:
        with pytest.raises(type(error)):getattr(xx.filters,name)(a,window_size=window)
    else:pytest.fail('reference accepted an expected-invalid window')

@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.uint16,np.uint32,np.uint64])
@pytest.mark.parametrize('size',[14,15])
def test_unsigned_scalar_window(name,dtype,size):
    a=np.arange(77,dtype=np.float64).reshape(7,11)
    window=dtype(size)
    try:
        expected=getattr(original,name)(a,window_size=window)
    except (ValueError,TypeError) as error:
        with pytest.raises(type(error)) as caught:
            getattr(xx.filters,name)(a,window_size=window)
        assert caught.type is type(error)
    else:
        assert_local_result(getattr(xx.filters,name)(a,window_size=window),expected)

@live_reference
@pytest.mark.parametrize('name',NAMES)
def test_pipeline_swaps_backend(name):
    import skimage
    a=np.random.default_rng(80).integers(0,256,(37,41),dtype=np.uint8)
    def pipeline(backend):return a>getattr(backend.filters,name)(a,window_size=7)
    np.testing.assert_array_equal(pipeline(xx),pipeline(skimage))


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint64,np.int64])
def test_wide_integer_extrema(name,dtype):
    limits=np.iinfo(dtype)
    a=np.array([limits.min,limits.max,0,1,limits.max-1,limits.min+1]*13,dtype=dtype).reshape(6,13)
    compare(name,a,window_size=(3,5))

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('value',[1.,1000.,1e6])
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_nearly_constant_variance(name,value,dtype):
    a=np.full((37,41),value,dtype=dtype)
    a[::3,::7]=np.nextafter(dtype(value),dtype(np.inf))
    compare(name,a,window_size=31)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.int8,np.int16])
def test_integer_window_area(name,dtype):
    a=np.arange(21,dtype=np.float32).reshape(3,7)
    window=(dtype(15),dtype(15))
    expected = (
        getattr(original, name)(a, window_size=(15, 15))
        if original is not None
        else local_formula(name, a, window_size=(15, 15))
    )
    np.testing.assert_allclose(getattr(xx.filters, name)(a, window_size=window), expected, rtol=1e-6)

@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('kind',['float16','endian','nan','huge','array-weight'])
def test_extended_inputs(name,kind):
    a=np.random.default_rng(88).random((7,11)).astype(np.float64)
    options={}
    if kind=='float16':a=a.astype(np.float16)
    if kind=='endian':a=a.astype('>f8')
    if kind=='nan':a[3,5]=np.nan
    if kind=='huge':a[:]=1e200
    if kind=='array-weight':options['k']=np.linspace(.1,.3,11)

    with np.errstate(all='ignore'):
        actual=getattr(xx.filters,name)(a,**options)
        expected=getattr(original,name)(a,**options) if original else local_formula(name,a,**options)
    np.testing.assert_array_equal(actual,expected)


# Complete public outputs on an asymmetric float32 image (scikit-image 0.26).
REFERENCE_VALUES = {'threshold_niblack': [[8.24925708771, 7.23993778229, 10.46196651459, 8.36257171631, 8.43191051483],
                       [8.88777828217, 7.23497247696, 11.15361690521, 9.44518470764, 10.74991989136],
                       [10.24338626862, 8.81387233734, 10.36741065979, 9.82872390747, 10.98456382751],
                       [10.9328289032, 8.82707214355, 11.06451225281, 10.9508638382, 13.52229785919]],
 'threshold_sauvola': [[24.12525749207, 19.29831886292, 24.91954994202, 19.04406547546, 20.98181152344],
                       [27.50814437866, 20.56462097168, 27.64656257629, 22.98460960388, 26.17441749573],
                       [32.30910873413, 25.38597488403, 26.03321266174, 20.25513458252, 21.78523635864],
                       [35.52255249023, 26.68954658508, 28.76531982422, 23.74076843262, 23.09150123596]]}

@pytest.mark.parametrize('name', REFERENCE_VALUES)
def test_standalone_numerical_values(name):
    image = np.array([[1, 4, 17, 21, 0], [2, 19, 7, 6, 11], [3, 22, 4, 13, 18], [20, 1, 16, 18, 5]], dtype=np.float32)
    args = {'threshold_niblack': (3,), 'threshold_sauvola': (3,)}.get(name, ())
    actual = getattr(xx.filters, name)(image, *args)
    np.testing.assert_allclose(actual, REFERENCE_VALUES[name], rtol=3e-6, atol=2e-7)
