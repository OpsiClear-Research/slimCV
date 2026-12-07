"""Exact boolean and uint16-to-int16 packet/tail contracts."""
import warnings
import numpy as np
import pytest
try:
    from skimage import util as reference
except ModuleNotFoundError:
    reference = None
import slimcv as xx
from test_convert import numpy_conversion

DTYPES=(np.int8,np.uint8,np.int16,np.uint16,np.int32,np.uint32,np.int64,np.uint64,np.float32,np.float64)

@pytest.fixture(autouse=True,params=[1,4])
def configuration(request):
    previous = xx.get_num_threads()
    xx.set_num_threads(request.param)
    try:
        yield
    finally:
        xx.set_num_threads(previous)

def checked(name, image):
    saved = image.copy()
    if reference:
        expected = getattr(reference, name)(image)
    else:
        expected = numpy_conversion(name, image)
    actual = getattr(xx.util, name)(image)
    assert actual.dtype == expected.dtype and type(actual) is type(expected)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(image, saved)

@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('count',range(1,66))
def test_boolean_packet_order_and_tail(dtype,count):
    if np.dtype(dtype).kind=='f':
        half=dtype(.5)
        pattern=np.array([0.,1.,-1.,half,np.nextafter(half,dtype(0)),np.nextafter(half,dtype(1)),np.nan,np.inf,-np.inf,-0.],dtype=dtype)
    else:
        limits=np.iinfo(dtype);half=limits.max//2
        pattern=np.array([0,limits.max,half,half+1,half+2,limits.min,1],dtype=dtype)
    image=np.resize(pattern,count)
    image.flags.writeable=False
    checked('img_as_bool',image)

@pytest.mark.parametrize('count',range(1,66))
@pytest.mark.parametrize('maximum',[32766,32767,32768,65535])
def test_uint16_signed_packet_and_downcast_boundary(count,maximum):
    image=np.resize(np.array([0,1,2,maximum,127,255,maximum//2],dtype=np.uint16),count)
    checked('img_as_int',image)

@pytest.mark.parametrize('dtype',[*DTYPES,np.bool_])
@pytest.mark.parametrize('shape',[(17,19),(3,7,11)])
@pytest.mark.parametrize('unaligned',[False,True])
def test_fortran_boolean_output_layout(dtype,shape,unaligned):
    image=np.asfortranarray(np.resize(np.array([0,1,0,1,1],dtype=dtype),np.prod(shape)).reshape(shape))
    if unaligned:
        storage=np.empty(image.nbytes+1,dtype=np.uint8)
        raw=np.ndarray(shape,dtype=dtype,buffer=storage,offset=1,order='F')
        raw[:]=image;image=raw
    image.flags.writeable=False
    checked('img_as_bool',image)
    expected=image > (image.dtype.type(np.iinfo(dtype).max / 2) if image.dtype.kind in 'iu' else 0.5)
    actual=xx.util.img_as_bool(image)
    assert actual.strides==expected.strides

@pytest.mark.parametrize('maximum',[32766,65535])
@pytest.mark.parametrize('unaligned',[False,True])
def test_fortran_signed_conversion_output_layout(maximum,unaligned):
    image=np.asfortranarray(np.resize(np.array([0,1,maximum],dtype=np.uint16),17*19).reshape(17,19))
    if unaligned:
        storage=np.empty(image.nbytes+1,dtype=np.uint8)
        raw=np.ndarray(image.shape,dtype=np.uint16,buffer=storage,offset=1,order='F')
        raw[:]=image;image=raw
    checked('img_as_int',image)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        expected = (image.astype(np.int16) if maximum <= 32767 else (image // 2).astype(np.int16, order='C'))
        actual = xx.util.img_as_int(image)
    assert actual.strides==expected.strides


def test_bool_array_only_entry_scalar_and_identity(monkeypatch):
    def boxed(*args):
        pytest.fail("img_as_bool called the boxed conversion entry")

    monkeypatch.setattr(xx._core, 'convert', boxed)
    image = np.asfortranarray([[0.5, np.nextafter(0.5, 1.)], [np.nan, -1.]])
    expected = image > 0.5
    native = xx._core._convert_bool(image)
    actual = xx.util.img_as_bool(image, force_copy=True)
    for result in (native, actual):
        assert type(result) is np.ndarray and result.flags.owndata
        assert result.strides == expected.strides
        np.testing.assert_array_equal(result, expected)
    scalar = xx.util.img_as_bool(np.array(0.5))
    assert type(scalar) is np.bool_ and not scalar
    assert xx.util.img_as_bool(expected) is expected
    copied = xx.util.img_as_bool(expected, force_copy=True)
    assert not np.shares_memory(copied, expected)
    np.testing.assert_array_equal(copied, expected)


@pytest.mark.parametrize('dtype', [np.dtype('f8').newbyteorder('S'), np.float16, np.complex64])
def test_bool_standard_inputs_and_complex_error(dtype):
    image = np.array([0, 1], dtype=dtype)
    if image.dtype.kind == 'c':
        with pytest.raises(TypeError):
            xx.util.img_as_bool(image)
    else:
        checked('img_as_bool', image)
