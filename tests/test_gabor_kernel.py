"""Complex Gabor kernel parity, planning, and strict native dispatch."""
import inspect
import warnings
import numpy as np
import pytest
try:
    from skimage.filters import gabor_kernel as reference
except ModuleNotFoundError:
    reference = None

def sampled_gabor(frequency,theta=0,bandwidth=1,sigma_x=None,sigma_y=None,
                  n_stds=3,offset=0,dtype=np.complex128):
    import math
    if sigma_x is None or sigma_y is None:
        ratio = 2.**bandwidth
        scale = np.sqrt(np.log(2.)/2.)/np.pi*(ratio+1)/(ratio-1)/frequency
        sigma_x = scale if sigma_x is None else sigma_x
        sigma_y = scale if sigma_y is None else sigma_y
    if np.dtype(dtype).kind!='c':
        raise ValueError("dtype must be complex")
    cs,sn = math.cos(theta),math.sin(theta)
    nx = math.ceil(max(abs(n_stds*sigma_x*cs),abs(n_stds*sigma_y*sn),1))
    ny = math.ceil(max(abs(n_stds*sigma_y*cs),abs(n_stds*sigma_x*sn),1))
    y,x = np.ogrid[-ny:ny+1,-nx:nx+1]
    u,v = x*cs+y*sn, y*cs-x*sn
    result = np.empty((2*ny+1,2*nx+1),dtype=dtype)
    np.exp(-.5*(u**2/sigma_x**2+v**2/sigma_y**2)+1j*(2*np.pi*frequency*u+offset),out=result)
    result *= 1/(2*np.pi*sigma_x*sigma_y)
    return result


have_reference = reference is not None
if reference is None:
    reference = sampled_gabor

import slimcv as xx


@pytest.fixture(autouse=True,params=[1,4])
def configuration(request):
    xx.set_num_threads(request.param)
    yield
    xx.set_num_threads(1)


def compare(frequency,**options):
    expected=reference(frequency,**options)
    actual=xx.filters.gabor_kernel(frequency,**options)
    assert type(actual) is type(expected) is np.ndarray
    assert actual.shape==expected.shape and actual.dtype==expected.dtype

    tolerance=3e-7 if actual.dtype.type==np.complex64 else 3e-14
    # Relative error alone is ill-conditioned at the real/imaginary zeroes
    # bound absolute error by the maximum envelope, never the image scale.
    scale=float(np.max(np.abs(expected[np.isfinite(expected)]),initial=0))
    np.testing.assert_allclose(actual.real,expected.real,rtol=tolerance,atol=tolerance*scale)
    np.testing.assert_allclose(actual.imag,expected.imag,rtol=tolerance,atol=tolerance*scale)
    return actual


@pytest.mark.parametrize('dtype',[np.complex64,np.complex128])
@pytest.mark.parametrize('frequency',[.05,.13,.2,.7,1.,-.3])
@pytest.mark.parametrize('theta',[0.,.23,np.pi/4,np.pi/2,2.7])
def test_frequency_rotation(dtype,frequency,theta):
    compare(frequency,theta=theta,dtype=dtype)


@pytest.mark.parametrize('dtype',[np.complex64,np.complex128])
@pytest.mark.parametrize('bandwidth',[.2,.5,1.,2.,4.])
@pytest.mark.parametrize('sigmas',[(None,None),(1.3,None),(None,2.7),(2.,5.),(-2.,3.),(-3.,-2.)])
def test_envelope(dtype,bandwidth,sigmas):
    compare(.3,theta=.71,bandwidth=bandwidth,sigma_x=sigmas[0],sigma_y=sigmas[1],dtype=dtype)


@pytest.mark.parametrize('dtype',[np.complex64,np.complex128])
@pytest.mark.parametrize('offset',[0.,.2,np.pi/2,np.pi,-2.9,99999.,100001.])
@pytest.mark.parametrize('n_stds',[0.,-2.,1.,3.,7.])
def test_phase_and_extent(dtype,offset,n_stds):
    compare(.2,sigma_x=2.,sigma_y=3.,theta=.53,offset=offset,n_stds=n_stds,dtype=dtype)


@pytest.mark.parametrize('scalar',[float,np.float16,np.float32,np.float64,np.int16,np.int64])
@pytest.mark.parametrize('dtype',[np.complex64,np.complex128])
def test_scalar_promotion(scalar,dtype):
    compare(scalar(1),theta=scalar(1),bandwidth=scalar(2),sigma_x=scalar(2),
            sigma_y=scalar(3),n_stds=scalar(2),offset=scalar(1),dtype=dtype)


@pytest.mark.parametrize('dtype',[np.dtype(np.complex64,metadata={'tag':'gabor'}),
                                np.dtype(np.complex128,metadata={'tag':'gabor'})])
def test_dtype_metadata(dtype):
    compare(.2,dtype=dtype)


def test_signature():
    assert xx.filters.gabor_kernel.__module__ == "slimcv._core.filters"


@pytest.mark.parametrize('options',[{'dtype':np.float32},{'dtype':'not-a-dtype'}])
def test_dtype_errors(options):
    def outcome(function):
        try:function(.2,**options)
        except Exception as error:return type(error),str(error)
    assert outcome(xx.filters.gabor_kernel)==outcome(reference)


@pytest.mark.parametrize('options',[{'frequency':0.},{'frequency':float('nan')},
    {'frequency':.2,'sigma_x':0.},{'frequency':.2,'dtype':np.clongdouble},
    {'frequency':.2,'theta':[1.]},{'frequency':.2,'dtype':'>c16'},
    {'frequency':.2,'sigma_x':np.float16(300),'sigma_y':1,'n_stds':1},
    {'frequency':.2,'sigma_x':np.float16(200),'sigma_y':np.float16(200),'n_stds':1}])
def test_explicit_unsupported_calls(options):
    frequency=options['frequency']
    if not np.isfinite(frequency) or frequency == 0 or isinstance(options.get('theta'),list):
        with pytest.raises((ValueError, TypeError, ZeroDivisionError)): xx.filters.gabor_kernel(**options)
    elif options.get('sigma_x') == 0:
        with pytest.raises(ZeroDivisionError):
            xx.filters.gabor_kernel(**options)
    else:
        compare(frequency, **{key:value for key,value in options.items() if key!='frequency'})



@pytest.mark.parametrize('scalar',[np.int8(12),np.int16(200)])
def test_wrapped_scalar_squares(scalar):
    with np.errstate(all='ignore'):
        np.testing.assert_allclose(xx.filters.gabor_kernel(.2,sigma_x=scalar,sigma_y=1,n_stds=1),
                                   reference(.2,sigma_x=scalar,sigma_y=1,n_stds=1), equal_nan=True)


def test_scalar_overflow_raise_order():
    with np.errstate(over='raise'), pytest.raises(FloatingPointError):
        xx.filters.gabor_kernel(.2,sigma_x=np.float16(300),sigma_y=1,n_stds=1)


@pytest.mark.parametrize('dtype',[np.complex64,np.complex128])
def test_large_parallel_and_no_original_body(dtype,monkeypatch):
    options=dict(sigma_x=90.,sigma_y=100.,theta=.3,dtype=dtype)
    expected=reference(.2,**options)
    def forbidden(*args,**kwargs):raise AssertionError('original Gabor body executed')
    if have_reference:
        monkeypatch.setattr('skimage.filters.gabor_kernel',forbidden)
    xx.set_num_threads(1);serial=xx.filters.gabor_kernel(.2,**options)
    xx.set_num_threads(4);parallel=xx.filters.gabor_kernel(.2,**options)
    np.testing.assert_array_equal(serial,parallel)
    tolerance=3e-7 if dtype==np.complex64 else 3e-14
    np.testing.assert_allclose(serial,expected,rtol=tolerance,atol=tolerance*np.max(np.abs(expected)))
