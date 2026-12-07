"""Test-first native low-contrast contract against original scikit-image."""
import warnings
import numpy as np
import pytest
try:
    from skimage import exposure as original
except ModuleNotFoundError:
    original = None
import slimcv as xx
REAL = (np.bool_, np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32,
        np.uint64, np.int64, np.float16, np.float32, np.float64)


def sample(dtype, shape, seed=543):
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt.kind == 'b':
        return rng.random(shape) > .5
    if dt.kind in 'iu':
        limits = np.iinfo(dt)
        return rng.integers(int(limits.min), int(limits.max) + 1, shape, dtype=dt)
    return rng.normal(size=shape).astype(dt)


def dtype_limits(image, clip_negative=False):
    if image.dtype.kind in 'iu':
        info = np.iinfo(image.dtype)
        return (0 if clip_negative else info.min), info.max
    return (0 if clip_negative else -1), 1


def gray_image(a):
    if original:
        from skimage.color import rgb2gray, rgba2rgb
        return rgb2gray(rgba2rgb(a) if a.shape[-1] == 4 else a)
    if a.dtype.kind in 'iu':
        a = np.maximum(a.astype(np.float64) * (1 / np.iinfo(a.dtype).max), -1)
    else:
        a = a.astype(np.float32 if a.itemsize <= 4 else np.float64, copy=False)
    if a.shape[-1] == 4:
        alpha = a[..., 3:]
        a = np.clip((1 - alpha) * np.ones(3, dtype=a.dtype) + alpha * a[..., :3], 0, 1)
    return a @ np.array([.2125, .7154, .0721], dtype=a.dtype)


def reference(image, fraction_threshold=.05, lower_percentile=1, upper_percentile=99, method='linear'):
    if original:
        return original.is_low_contrast(image, fraction_threshold, lower_percentile, upper_percentile, method)
    a = np.asanyarray(image)
    if a.dtype.kind == 'b':
        return not (a.max() == 1 and a.min() == 0)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = gray_image(a)
    lower, upper = dtype_limits(a)
    lo, hi = np.percentile(a, [lower_percentile, upper_percentile])
    return (hi - lo) / (upper - lower) < fraction_threshold


@pytest.fixture(autouse=True, params=[1, 4])
def configuration(request):
    previous = xx.get_num_threads()
    xx.set_num_threads(request.param)
    try:
        yield
    finally:
        xx.set_num_threads(previous)


def check(image, **options):
    snapshot = np.array(image, copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        try:
            expected = reference(image, **options)
        except (ValueError, IndexError, OverflowError):
            with pytest.raises((ValueError, IndexError, OverflowError)):
                xx.exposure.is_low_contrast(image, **options)
            return
        actual = xx.exposure.is_low_contrast(image, **options)
    assert type(actual) is type(expected)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(image, snapshot)


def test_rescale_and_contrast_pipeline():
    image = np.random.default_rng(9785).random((43, 29))
    scaled = xx.exposure.rescale_intensity(image, out_range=(0., .04))
    check(scaled)
    assert xx.exposure.is_low_contrast(scaled)


@pytest.mark.parametrize('dtype', REAL)
@pytest.mark.parametrize('layout', ['C', 'F', 'reverse', 'step', 'endian', 'unaligned', 'broadcast'])
@pytest.mark.parametrize('percentiles', [(1, 99), (0, 100), (99, 1), (49.25, 50.75)])
def test_real_layouts(dtype, layout, percentiles):
    image=sample(dtype, (19, 23))
    if layout=='F': image=np.asfortranarray(image)
    elif layout=='reverse': image=image[::-1, ::-1]
    elif layout=='step': image=image[::2, 1::3]
    elif layout=='endian': image=image.astype(image.dtype.newbyteorder('>'))
    elif layout=='unaligned':
        target=np.ndarray(image.shape, dtype=image.dtype, buffer=bytearray(image.nbytes+1), offset=1)
        target[:]=image
        image=target
    elif layout=='broadcast': image=np.broadcast_to(image[:1], image.shape)
    check(image, lower_percentile=percentiles[0], upper_percentile=percentiles[1])


@pytest.mark.parametrize('dtype', REAL)
@pytest.mark.parametrize('shape', [(), (1,), (0,), (0, 3), (1, 3, 1, 2), (2, 1, 3, 5)])
def test_shapes(dtype, shape):
    check(sample(dtype, shape))


@pytest.mark.parametrize('dtype', REAL)
def test_memmap(dtype, tmp_path):
    image=sample(dtype, (13, 17))
    mapped=np.memmap(tmp_path/'contrast.dat', mode='w+', dtype=image.dtype, shape=image.shape)
    mapped[:]=image
    try: check(mapped[::-1])
    finally: del mapped


@pytest.mark.parametrize('dtype', REAL)
@pytest.mark.parametrize('percentiles', [(1, 99), (0, 100), (25, 75), (13.1, 87.7)])
def test_decision_boundary_requires_exact_interpolation(dtype, percentiles):
    if np.dtype(dtype).kind=='b':
        check(np.array([False, True]), fraction_threshold=object(),
              lower_percentile=object(), upper_percentile=object(), method=object())
        return
    image=sample(dtype, (37,))
    if np.dtype(dtype).kind in 'iu':
        limits=np.iinfo(dtype)
        image=np.array([limits.min, limits.min+1, 0, limits.max-1, limits.max], dtype=dtype)
    p0, p1=percentiles
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        low, high=np.percentile(image, [p0, p1])
        lower, upper=dtype_limits(image, clip_negative=False)
        ratio=(high-low)/(upper-lower)
    for threshold in (ratio, np.nextafter(ratio, -np.inf), np.nextafter(ratio, np.inf)):
        check(image, fraction_threshold=threshold, lower_percentile=p0, upper_percentile=p1)


@pytest.mark.parametrize('dtype', ['uint8', 'float32', 'float64'])
@pytest.mark.parametrize('channels', [3, 4])
@pytest.mark.parametrize('layout', ['C', 'F', 'reverse'])
def test_rgb_and_alpha(dtype, channels, layout):
    image=np.random.default_rng(15).random((17, 19, channels))
    image=(image*255).astype(dtype) if dtype=='uint8' else image.astype(dtype)
    if layout=='F': image=np.asfortranarray(image)
    elif layout=='reverse': image=image[::-1, ::-1]
    check(image)


@pytest.mark.parametrize('image', [True, False, [True, False], np.array([[True]]), np.zeros((2, 4), bool)])
def test_boolean_ignores_other_arguments(image):
    check(image, fraction_threshold=object(), lower_percentile=-1000,
          upper_percentile=object(), method=object())


@pytest.mark.parametrize('options', [
    {'lower_percentile': -1}, {'upper_percentile': 101},
    {'lower_percentile': np.nan}, {'upper_percentile': np.inf},
    {'method': 'not-a-method'}, {'method': object()},
    {'fraction_threshold': np.nan}, {'fraction_threshold': np.inf},
    {'fraction_threshold': -.5}, {'fraction_threshold': np.float32(.05)},
])
def test_validation_and_ignored_method(options):
    check(np.arange(33, dtype=np.uint8), **options)


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
@pytest.mark.parametrize('value', [0., -0., 1., -1., 1e-5])
def test_constant_and_subnormal(dtype, value):
    check(np.full((7, 13), value, dtype=dtype))


@pytest.mark.parametrize('dtype', ['uint8', 'float32', 'float64'])
def test_parallel_sized_image(dtype):
    image=sample(dtype, (517, 521))
    check(image)
    check(image[::-1, ::-1], lower_percentile=2.5, upper_percentile=97.5)


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_exceptional_ranges(dtype, value):
    check(np.array([0, 1, value], dtype=dtype))


def test_readonly_input_and_array_thresholds():
    image=np.linspace(0, .04, 131, dtype=np.float32)
    image.flags.writeable=False
    check(image)
    check(image, fraction_threshold=np.array([0., .01, .1, 1.]))


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
def test_quantile_scalar_precision(dtype):
    image=np.random.default_rng(99).random(131).astype(dtype)
    for quantile_type in (np.float16, np.float32, np.float64):
        check(image, lower_percentile=quantile_type(1.1), upper_percentile=quantile_type(97.3))


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
@pytest.mark.parametrize('position', [0, 7, 8, 15, 16, 31, 32, 64, 65])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_finite_scan_packet_and_tail(dtype, position, value):
    image=np.linspace(0, 1, 67, dtype=dtype)
    image[position]=value
    check(image)


@pytest.mark.parametrize('count', [1, 7, 8, 15, 16, 31, 32, 33, 64, 65])
def test_noncanonical_boolean_storage(count):
    raw=np.full(count, 255, dtype=np.uint8)
    check(raw.view(np.bool_))
    raw[-1]=0
    check(raw.view(np.bool_))
    raw[:]=0
    raw[0]=2
    check(raw.view(np.bool_))






@pytest.mark.parametrize('length', [65503, 65504, 65505, 65536, 70001])
@pytest.mark.parametrize('upper', [97.3,100])
def test_low_precision_percentile_index_overflow(length,upper):
    image=np.linspace(0, .04, length, dtype=np.float32)
    check(image,  lower_percentile=np.float16(1.1),
          upper_percentile=np.float16(upper))


@pytest.mark.parametrize('dtype', REAL)
@pytest.mark.parametrize('length', [63,64,65,127,128,129,255,256,257,511,513])
@pytest.mark.parametrize('percentiles', [(1,99),(49.25,50.75),(13.1,87.7)])
def test_selection_packets_have_exact_decision_boundaries(dtype,length,percentiles):
    image=sample(dtype,(length,),seed=139)
    if image.dtype.kind=='b':
        check(image)
        return
    limits=dtype_limits(image,clip_negative=False)
    low,high=np.percentile(image,percentiles)
    ratio=(high-low)/(limits[1]-limits[0])
    for threshold in (ratio,np.nextafter(ratio,-np.inf),np.nextafter(ratio,np.inf)):
        check(image,lower_percentile=percentiles[0],upper_percentile=percentiles[1],
              fraction_threshold=threshold)


@pytest.mark.parametrize('dtype', ['uint16','int16','uint32','int32','uint64','int64','float16','float32','float64'])
@pytest.mark.parametrize('pattern', ['constant','ascending','descending','organ-pipe','alternating','one-outlier'])
def test_duplicate_and_ordered_selection(dtype,pattern):
    descriptor=np.dtype(dtype)
    if pattern=='constant': image=np.full(513,7,dtype=dtype)
    elif pattern=='ascending': image=(np.arange(513)%255).astype(dtype)
    elif pattern=='descending': image=(np.arange(513)%255).astype(dtype)[::-1]
    elif pattern=='organ-pipe': image=np.minimum(np.arange(513),np.arange(513)[::-1]).astype(dtype)
    elif pattern=='alternating':
        if descriptor.kind in 'iu':
            info=np.iinfo(dtype);image=np.array([info.min]*257+[info.max]*256,dtype=dtype)
        else:image=np.array([-7.]*257+[7.]*256,dtype=dtype)
    else:
        image=np.zeros(513,dtype=dtype);image[-1]=9
    bounds=dtype_limits(image,clip_negative=False)
    low,high=np.percentile(image,[49.75,50.25])
    ratio=(high-low)/(bounds[1]-bounds[0])
    for threshold in (ratio,np.nextafter(ratio,np.inf)):
        check(image,lower_percentile=49.75,upper_percentile=50.25,
              fraction_threshold=threshold)


@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('percentiles',[(1.1,98.9),(49.9,50.1)])
def test_parallel_copy_has_exact_decision_boundaries(dtype,percentiles):
    image=sample(dtype,(262145,),seed=891)
    if image.dtype.kind=='b':
        check(image)
        return
    low,high=np.percentile(image,percentiles)
    lower,upper=dtype_limits(image,clip_negative=False)
    ratio=(high-low)/(upper-lower)
    for threshold in (ratio,np.nextafter(ratio,-np.inf),np.nextafter(ratio,np.inf)):
        check(image,lower_percentile=percentiles[0],upper_percentile=percentiles[1],
              fraction_threshold=threshold)




@pytest.mark.parametrize('value',[False,True])
def test_large_boolean_prefix_requires_whole_image_proof(value):
    image=np.full(262145,value,dtype=bool)
    check(image)
    image[-1]=not value
    check(image)


@pytest.mark.parametrize('dtype',['uint8','float32','float64'])
@pytest.mark.parametrize('channels',[3,4])
@pytest.mark.parametrize('layout',['C','F','reverse'])
@pytest.mark.parametrize('seed',[917,2,3])
def test_color_decision_boundary(dtype,channels,layout,seed):
    image=np.random.default_rng(seed).random((17,19,channels))
    image=(image*255).astype(dtype) if dtype=='uint8' else image.astype(dtype)
    if layout=='F':image=np.asfortranarray(image)
    elif layout=='reverse':image=image[::-1,::-1]
    gray=gray_image(image)
    low,high=np.percentile(gray,[1,99])
    ratio=(high-low)/2
    for threshold in (ratio,np.nextafter(ratio,-np.inf),np.nextafter(ratio,np.inf)):
        check(image,fraction_threshold=threshold)


@pytest.mark.parametrize('dtype',['uint8','float32','float64'])
@pytest.mark.parametrize('threshold',[np.nan,np.inf,-np.inf,np.float32(.05),np.float16(.05),
                                    np.array([0,.1,1],dtype=np.float32)])
def test_color_threshold_metadata(dtype,threshold):
    image=np.random.default_rng(98).random((11,13,4))
    image=(image*255).astype(dtype) if dtype=='uint8' else image.astype(dtype)
    check(image,fraction_threshold=threshold)


@pytest.mark.parametrize('dtype',['float32','float64'])
@pytest.mark.parametrize('value',[2.,np.inf,np.nan])
def test_color_working_range(dtype,value):
    image=np.full((7,9,3),.5,dtype=dtype)
    image[-1,-1,-1]=value
    check(image)


@pytest.mark.parametrize('dtype',['uint8','float32','float64'])
def test_color_array_thresholds_near_decision_boundary(dtype):
    image=np.random.default_rng(2).random((17,19,3))
    image=(image*255).astype(dtype) if dtype=='uint8' else image.astype(dtype)
    gray=gray_image(image)
    low,high=np.percentile(gray,[1,99])
    ratio=(high-low)/2
    for threshold_dtype in (np.float16,np.float32,np.float64):
        check(image,
              fraction_threshold=np.array([ratio,np.nextafter(ratio,np.inf)],dtype=threshold_dtype))
