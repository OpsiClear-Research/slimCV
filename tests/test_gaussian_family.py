"""Difference of Gaussians and unsharp masking use the same native blur stages."""
import re,warnings
import numpy as np
import pytest
try:
    from skimage import filters as original
except ModuleNotFoundError:
    original = None

live_reference = pytest.mark.skipif(original is None, reason="requires a live scikit-image reference")
import slimcv as xx

NAMES=('difference_of_gaussians','unsharp_mask')
REAL=(np.bool_,np.uint8,np.int8,np.uint16,np.int16,np.uint32,np.int32,np.uint64,np.int64,np.float16,np.float32,np.float64)

def sampled_dog(image,low_sigma,high_sigma=None,mode="nearest",cval=0,channel_axis=None,truncate=4.):
    from test_gaussian_nd import sampled_gaussian,float_image
    values=float_image(image)
    high=np.asarray(low_sigma)*1.6 if high_sigma is None else high_sigma
    return (sampled_gaussian(values,low_sigma,mode,cval,True,truncate,channel_axis)
            -sampled_gaussian(values,high,mode,cval,True,truncate,channel_axis))


def sampled_unsharp(image,radius=1.,amount=1.,preserve_range=False,channel_axis=None):
    from test_gaussian_nd import sampled_gaussian,float_image
    values=float_image(image,preserve_range)
    if not values.ndim and not preserve_range:
        raise TypeError("return arrays must be of ArrayType")
    blurred=sampled_gaussian(values,radius,"reflect",preserve_range=True,channel_axis=channel_axis)
    result=values+(values-blurred)*amount
    if not preserve_range and values.size:
        result=np.clip(result,-1 if values.min()<0 else 0,1)
    return result


@pytest.fixture(autouse=True,params=[1,4])
def configuration(request):
    xx.set_num_threads(request.param)
    yield
    xx.set_num_threads(1)


def sample(dtype,shape):
    rng=np.random.default_rng(542);dtype=np.dtype(dtype)
    if dtype.kind=='b':return np.asarray(rng.random(shape)>.5,dtype=dtype)
    if dtype.kind in 'iu':
        limits=np.iinfo(dtype);return np.asarray(rng.integers(int(limits.min),int(limits.max)+1,shape,dtype=dtype))
    return np.asarray(rng.normal(size=shape),dtype=dtype)


def check(name,image,**options):
    arguments=(image,1.) if name=='difference_of_gaussians' else (image,)
    if name=='difference_of_gaussians' and 'low_sigma' in options:arguments=(image,options.pop('low_sigma'))
    with warnings.catch_warnings(record=True) as expected_notices:
        warnings.simplefilter('always')
        try:
            oracle=getattr(original,name) if original else (sampled_dog if name=="difference_of_gaussians" else sampled_unsharp)
            expected=oracle(*arguments,**options)
        except Exception as error:
            with pytest.raises(type(error),match=re.escape(str(error))):getattr(xx.filters,name)(*arguments,**options)
            return
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always');actual=getattr(xx.filters,name)(*arguments,**options)
    assert [(type(w.message),str(w.message)) for w in notices]==[(type(w.message),str(w.message)) for w in expected_notices]
    assert np.shape(actual)==np.shape(expected) and actual.dtype==expected.dtype

    tolerance=2e-6 if expected.dtype==np.float32 else (5e-6 if original is None and name=='difference_of_gaussians' else 2e-13)
    np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('shape',[(),(17,),(17,19),(3,5,7),(0,7)])
def test_default_real_inputs(name,dtype,shape):
    check(name,sample(dtype,shape))


@pytest.mark.parametrize('low,high',[(0,None),(.5,None),(.5,1.25),((0,.75),(1,1.25)),(np.float32(.75),np.float64(1.25))])
@pytest.mark.parametrize('mode',['reflect','constant','nearest','mirror','wrap'])
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_difference_sigmas_and_boundaries(low,high,mode,dtype):
    check('difference_of_gaussians',sample(dtype,(13,17)),low_sigma=low,high_sigma=high,mode=mode,cval=.25)


@pytest.mark.parametrize('radius',[0,.5,np.float32(.75),(.5,1.25)])
@pytest.mark.parametrize('amount',[0,-1,.5,2.,np.float32(.75),np.float64(.75)])
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('preserve',[False,True])
def test_unsharp_formula_stages(radius,amount,dtype,preserve):
    check('unsharp_mask',sample(dtype,(13,17)),radius=radius,amount=amount,preserve_range=preserve)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('axis',[-3,-1,0,1,2])
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_channel_axes(name,axis,dtype):
    check(name,sample(dtype,(3,5,7)),channel_axis=axis)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float16,np.float32,np.float64])
@pytest.mark.parametrize('layout',['fortran','reverse','stepped','readonly','endian'])
def test_layouts(name,dtype,layout):
    image=sample(dtype,(17,19))
    if layout=='fortran':image=np.asfortranarray(image)
    elif layout=='reverse':image=image[::-1,::-1]
    elif layout=='stepped':image=np.tile(image,(2,2))[::2,::2]
    elif layout=='readonly':image.flags.writeable=False
    else:image=image.astype(image.dtype.newbyteorder('>'))
    check(name,image)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_dtype_metadata(name,dtype):
    check(name,sample(dtype,(17,19)).astype(np.dtype(dtype,metadata={'units':'linear'})))


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(513,517),(1,262145),(262145,1)])
def test_parallel_calls(name,dtype,shape):
    check(name,sample(dtype,shape))


@pytest.mark.parametrize('value',[np.bool_(False),np.bool_(True)])
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_numpy_boolean_parameters(value,dtype):
    image=sample(dtype,(13,17))
    check('unsharp_mask',image,radius=value,amount=value)
    check('difference_of_gaussians',image,low_sigma=value)


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(19,23,3),(67,131,33)])
def test_channel_interior_spans(name,dtype,shape):
    check(name,sample(dtype,shape),channel_axis=2)


# Complete public outputs on an asymmetric float32 image (scikit-image 0.26).
REFERENCE_VALUES = {'difference_of_gaussians': [[-2.61922740936, -0.54595327377, 3.21766471863, 3.47250652313, -2.49134159088],
                             [-1.88233280182, 2.44188785553, -0.08252429962, -0.53159809113, 0.43211364746],
                             [-1.03987884521, 2.05503559113, -0.77733135223, 0.57881641388, 2.70812320709],
                             [1.79154109955, -2.16727924347, 0.76197242737, 2.62039375305, -0.73705005646]],
 'unsharp_mask': [[0.0, 0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.98710918427, 1.0], [0.0, 1.0, 0.0, 1.0, 1.0],
                  [1.0, 0.0, 1.0, 1.0, 0.0]]}

@pytest.mark.parametrize('name', REFERENCE_VALUES)
def test_standalone_numerical_values(name):
    image = np.array([[1, 4, 17, 21, 0], [2, 19, 7, 6, 11], [3, 22, 4, 13, 18], [20, 1, 16, 18, 5]], dtype=np.float32)
    args = {'difference_of_gaussians': (.7,1.4)}.get(name, ())
    actual = getattr(xx.filters, name)(image, *args)
    np.testing.assert_allclose(actual, REFERENCE_VALUES[name], rtol=3e-6, atol=2e-7)
