"""Gaussian axes, precision stages, channels, boundaries and output contracts."""
import re,warnings
import numpy as np
import pytest
try:
    from skimage import filters as original
except ModuleNotFoundError:
    original = None

live_reference = pytest.mark.skipif(original is None, reason="requires a live scikit-image reference")
import slimcv as xx

REAL=(np.bool_,np.uint8,np.int8,np.uint16,np.int16,np.uint32,np.int32,np.uint64,np.int64,np.float16,np.float32,np.float64)

def float_image(image,preserve_range=False):
    dtype=np.float32 if image.dtype.kind=="f" and image.itemsize<=4 else np.float64
    result=np.asarray(image,dtype=dtype)
    if not preserve_range and image.dtype.kind in "iu":
        result=result*(1./np.iinfo(image.dtype).max)
        if image.dtype.kind=="i":
            if not result.ndim:
                raise TypeError("return arrays must be of ArrayType")
            np.maximum(result,-1.,out=result)
    return result


def convolve_axis(values,weights,axis,mode,cval=0.,dtype=None):
    if not values.size:
        return np.empty_like(values,dtype=dtype)
    widths=[(0,0)]*values.ndim
    radius=len(weights)//2
    widths[axis]=(radius,radius)
    mode={"reflect":"symmetric","grid-mirror":"symmetric","mirror":"reflect","nearest":"edge",
          "grid-wrap":"wrap","grid-constant":"constant"}.get(mode,mode)
    padded=np.pad(values.astype(np.float64), widths, mode=mode,
                  **({"constant_values":cval} if mode=="constant" else {}))
    def patch(tap):
        key=[slice(None)]*values.ndim
        key[axis]=slice(tap,tap+values.shape[axis])
        return padded[tuple(key)]
    total=weights[radius]*patch(radius)
    for j in range(radius):
        total+=(patch(j)+patch(len(weights)-1-j))*weights[j]
    return total.astype(values.dtype if dtype is None else dtype)


def sampled_gaussian(image,sigma=1.,mode="nearest",cval=0.,preserve_range=False,truncate=4.,channel_axis=None,out=None):
    image=np.asarray(image)
    values=float_image(image,preserve_range)
    n=values.ndim
    if np.any(np.asarray(sigma)<0):
        raise ValueError("Sigma values less than zero are not valid")
    scales=list(sigma) if np.ndim(sigma) else [sigma]*(n-(channel_axis is not None))
    if channel_axis is not None and len(scales)==n-1:
        scales.insert(channel_axis%n,0.)
    if len(scales)!=n:
        raise RuntimeError("sequence argument must have length equal to input rank")
    modes=[mode]*n if isinstance(mode,str) else mode
    for axis,s in enumerate(scales):
        if s>1e-15:
            radius=int(truncate*s+.5)
            x=np.arange(-radius,radius+1)
            weights=np.exp((-.5/(s*s))*(x*x))
            weights/=weights.sum()
            values=convolve_axis(values,weights,axis,modes[axis],cval,None if out is None else out.dtype)
    if out is not None:
        np.copyto(out,values,casting="unsafe")
        return out
    return np.array(values,copy=True)


@pytest.fixture(autouse=True,params=[1,4])
def configuration(request):
    xx.set_num_threads(request.param)
    yield
    xx.set_num_threads(1)


def sample(dtype,shape,seed=541):
    rng=np.random.default_rng(seed);dtype=np.dtype(dtype)
    if dtype.kind=='b':return np.asarray(rng.random(shape)>.5,dtype=dtype)
    if dtype.kind in 'iu':
        limits=np.iinfo(dtype)
        return np.asarray(rng.integers(int(limits.min),int(limits.max)+1,shape,dtype=dtype))
    return np.asarray(rng.normal(size=shape),dtype=dtype)


def check(image,**options):
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter('always')
        try:expected=(original.gaussian if original else sampled_gaussian)(image,**options)
        except Exception as error:
            with pytest.raises(type(error),match=re.escape(str(error))):xx.filters.gaussian(image,**options)
            return None,None
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always');actual=xx.filters.gaussian(image,**options)
    assert [(type(w.message),str(w.message)) for w in notices]==[(type(w.message),str(w.message)) for w in expected_warnings]
    assert actual.shape==expected.shape and actual.dtype==expected.dtype

    tolerance=2e-6 if expected.dtype==np.float32 else 2e-13
    np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance,equal_nan=True)
    return actual,expected


@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('shape',[(),(17,),(17,19),(2,5,7),(1,5,1,7),(0,7)])
@pytest.mark.parametrize('preserve',[False,True])
def test_shapes_and_real_dtypes(dtype,shape,preserve):
    check(sample(dtype,shape),sigma=.75,preserve_range=preserve)


@pytest.mark.parametrize('sigma',[0,1e-16,.5,1.,2.5,np.float16(.75),np.float32(.75),np.float64(.75),np.int8(2),np.bool_(False),np.bool_(True),np.nan])
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_scalar_sigma_precision(sigma,dtype):
    check(sample(dtype,(13,17)),sigma=sigma)


@pytest.mark.parametrize('mode',['reflect','constant','nearest','mirror','wrap','grid-mirror','grid-constant','grid-wrap'])
@pytest.mark.parametrize('shape',[(1,),(1,17),(17,1),(13,17),(2,5,7)])
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_boundary_modes(mode,shape,dtype):
    check(sample(dtype,shape),sigma=1.25,mode=mode,cval=.123456789)


@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('sigmas',[(0,.5,1),(1,0,2),(1e-16,.75,1.25)])
def test_per_axis_sigma_and_boundary(dtype,sigmas):
    check(sample(dtype,(3,7,19)),sigma=sigmas,mode=['wrap','mirror','constant'],cval=.25)


@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('axis',[-3,-1,0,1,2,5])
@pytest.mark.parametrize('sigma',[.75,(.5,1.25),(0,.5,1.25)])
def test_channel_axes(dtype,axis,sigma):
    check(sample(dtype,(3,5,7)),sigma=sigma,channel_axis=axis,mode='reflect')


@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
@pytest.mark.parametrize('layout',['fortran','reverse','stepped','unaligned','readonly','endian'])
def test_layouts(dtype,layout):
    image=sample(dtype,(17,19))
    if layout=='fortran':image=np.asfortranarray(image)
    elif layout=='reverse':image=image[::-1,::-1]
    elif layout=='stepped':image=np.tile(image,(2,2))[::2,::2]
    elif layout=='readonly':image.flags.writeable=False
    elif layout=='endian':image=image.astype(image.dtype.newbyteorder('>'))
    else:
        storage=np.empty(image.nbytes+1,dtype=np.uint8)
        view=np.ndarray(image.shape,dtype=dtype,buffer=storage,offset=1);view[:]=image;image=view
    check(image,sigma=(.5,1.25),mode='mirror')


@live_reference
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('target',[np.float32,np.float64])
@pytest.mark.parametrize('layout',['contiguous','fortran','reversed','endian'])
def test_output_buffer_precision_and_identity(dtype,target,layout):
    image=sample(dtype,(17,19));output_dtype=np.dtype(target)
    if layout=='endian':output_dtype=output_dtype.newbyteorder('>')
    expected_out=np.empty(image.shape,dtype=output_dtype);actual_out=np.empty_like(expected_out)
    if layout=='fortran':expected_out=np.asfortranarray(expected_out);actual_out=np.asfortranarray(actual_out)
    if layout=='reversed':expected_out=expected_out[::-1,::-1];actual_out=actual_out[::-1,::-1]
    expected=original.gaussian(image,sigma=(.5,1.25),out=expected_out)
    actual=xx.filters.gaussian(image,sigma=(.5,1.25),out=actual_out)
    assert expected is expected_out and actual is actual_out
    tolerance=2e-6 if target==np.float32 else 2e-13
    np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance)


@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_inplace_output(dtype):
    image=sample(dtype,(17,19));expected=image.copy();actual=image.copy()
    original.gaussian(expected,.75,out=expected)
    assert xx.filters.gaussian(actual,.75,out=actual) is actual
    tolerance=2e-6 if dtype==np.float32 else 2e-13
    np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('shape',[(1,262145),(262145,1),(513,517),(3,301,317)])
def test_parallel_images_and_skinny_shapes(dtype,shape):
    check(sample(dtype,shape),sigma=.75,mode='reflect')


@pytest.mark.parametrize("shape,mode,special", [
    ((1, 64), "nearest", False),
    ((3, 67), "mirror", False),
    ((8, 511), "wrap", False),
    ((13, 513), "reflect", False),
    ((17, 521), "nearest", True),
    ((257, 1025), "nearest", False),
])
def test_nine_tap_uniform_image_matches_independent_passes(shape, mode, special):
    image = sample(np.float32, shape)
    image[::2, 1::17] = 2.**96
    image[::2, 3::17] = -2.**96
    image[:, 6:15] = -0.
    image[:, 10] = -2.**-149
    if special:
        image.view(np.uint32)[-1, -3::2] = [0x7fc12345, 0xffc54321]
    # Separate axes retain the full-plane traversal. Compare bits, including
    # signed zeros at the borders and NaN payloads in the last partial tile.
    expected = xx.filters.gaussian(image, sigma=(1., 1.), mode=mode)
    actual = xx.filters.gaussian(image, sigma=1., mode=mode)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("sigma", [.5, 1., 1.5, 2.])
@pytest.mark.parametrize("mode,pad", [("nearest", "edge"), ("reflect", "symmetric")])
def test_precise_gaussian_cancellation_and_signed_tails(monkeypatch, sigma, mode, pad):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    image = sample(np.float32, (33, 287))
    # Opposite neighbors expose changes in accumulation order in full vectors,
    # eight-pixel remainders and ordered borders. A thin column rounds to -0.
    centers = np.array([1, 11, 265, 277, 285])
    image[:, centers-1] = 2.**96
    image[:, centers+1] = -2.**96
    image[10, 120:] = 2.**96
    image[12, 120:] = -2.**96
    image[:, 32:64] = 0
    image[:, 48] = -2.**-149

    # A NaN beyond the full boundary halo forces the independent row replay
    # without changing any sample in the original output's support.
    radius = int(4*sigma)
    extended = np.pad(image, ((0, radius+1), (0, 0)), mode=pad)
    extended[-1, -1] = np.nan
    expected = xx._core.gaussian(extended, sigma=sigma, mode=mode)[:len(image)]
    p = xx.Pipeline()
    actual = p.compile(p.gaussian(p.input(), sigma, mode)).run(image)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("shape,dtype,sigma,mode", [
    ((17, 123, 131), np.float32, 1., "wrap"),
    ((17, 133, 131), np.float32, 1., "constant"),
    ((11, 109, 129), np.float64, 1.25, "mirror"),
    ((3, 23, 1253), np.float64, 1., "wrap"),
    ((5, 3, 17), np.float32, 2.25, "reflect"),
    ((3, 5003, 1), np.float32, 1.25, "wrap"),
    ((9, 67, 141), np.uint8, .75, "constant"),
])
def test_volume_streaming_edges(monkeypatch, shape, dtype, sigma, mode):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    image = sample(dtype, shape)
    if image.dtype.kind == "f":
        image[0, -1, -1] = np.nan
    options = dict(mode=mode, cval=-.123456789)
    # A sequence uses the independent full-axis passes, even for equal sigmas.
    expected = xx.filters.gaussian(image, sigma=(sigma,)*3, **options)
    p = xx.Pipeline()
    plan = p.compile(p.call(xx.filters.gaussian, p.input(), sigma=sigma, **options))
    np.testing.assert_array_equal(plan.run(image), expected, strict=True)


@pytest.mark.parametrize('sigma',[0,.5,np.float32(.75),(0,1.25)])
def test_dtype_metadata(sigma):
    tagged=np.dtype('float32',metadata={'units':'linear'})
    check(sample(np.float32,(17,19)).astype(tagged),sigma=sigma)


@live_reference
@pytest.mark.parametrize('dtype,level',[(np.float32,1e30),(np.float64,1e150)])
@pytest.mark.parametrize('shape',[(13,17),(1,17),(3,5,7)])
def test_large_values_keep_symmetric_accumulation(dtype,level,shape):
    image=np.full(shape,level,dtype=dtype)
    image.flat[::3]*=-1
    check(image,sigma=.75,mode='reflect')


@live_reference
@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
@pytest.mark.parametrize('target',[np.float32,np.float64])
def test_no_axis_cast_warnings_and_signaling_nans(dtype,target):
    if dtype==np.float16:word=0x7c01;unsigned=np.uint16
    elif dtype==np.float32:word=0x7f800001;unsigned=np.uint32
    else:word=0x7ff0000000000001;unsigned=np.uint64
    image=np.full((3,5),word,dtype=unsigned).view(dtype)
    expected_out=np.zeros(image.shape,dtype=target);actual_out=np.zeros_like(expected_out)
    with warnings.catch_warnings(record=True) as expected_notices:
        warnings.simplefilter('always');original.gaussian(image,0,out=expected_out)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always');xx.filters.gaussian(image,0,out=actual_out)
    assert [(type(w.message),str(w.message)) for w in notices]==[(type(w.message),str(w.message)) for w in expected_notices]
    bits=np.uint32 if target==np.float32 else np.uint64
    np.testing.assert_array_equal(actual_out.view(bits),expected_out.view(bits))


@live_reference
@pytest.mark.parametrize('policy',['warn','raise'])
def test_no_axis_cast_side_effects(policy):
    image=np.array([[1e300,1e-300,-1e300],[1.,0.,-1.]])
    expected_out=np.zeros(image.shape,dtype=np.float32);actual_out=np.zeros_like(expected_out)
    def execute(fn,out):
        with np.errstate(over=policy,under=policy):
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter('always')
                try:fn(image,0,out=out)
                except FloatingPointError as error:return [(type(error),str(error))]
                return [(type(w.message),str(w.message)) for w in notices]
    assert execute(xx.filters.gaussian,actual_out)==execute(original.gaussian,expected_out)
    np.testing.assert_array_equal(actual_out,expected_out)


@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(19,23,3),(67,131,33)])
@pytest.mark.parametrize('mode',['reflect','constant','nearest','mirror','wrap'])
def test_channel_interior_spans(dtype,shape,mode):
    check(sample(dtype,shape),sigma=.75,channel_axis=2,mode=mode,cval=.25)


# Complete public outputs on an asymmetric float32 image (scikit-image 0.26).
REFERENCE_VALUES = {'gaussian': [[3.90747594833, 8.1453371048, 12.00641059875, 11.67816925049, 7.44015169144],
              [6.11037683487, 9.6616897583, 11.16652679443, 11.01516532898, 10.03600883484],
              [9.33773517609, 10.84697628021, 11.32424354553, 11.69318675995, 11.70209693909],
              [12.83552074432, 11.23882102966, 12.01483154297, 12.48551368713, 10.53194046021]]}

@pytest.mark.parametrize('name', REFERENCE_VALUES)
def test_standalone_numerical_values(name):
    image = np.array([[1, 4, 17, 21, 0], [2, 19, 7, 6, 11], [3, 22, 4, 13, 18], [20, 1, 16, 18, 5]], dtype=np.float32)
    actual = getattr(xx.filters, name)(image)
    np.testing.assert_allclose(actual, REFERENCE_VALUES[name], rtol=3e-6, atol=2e-7)
