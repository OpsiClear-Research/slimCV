"""Raw layout normalization preserves every byte, including NaN payloads."""
import numpy as np
import pytest

from slimcv import _core as core, transform
TYPES=['bool','u1','i1','u2','i2','u4','i4','u8','i8','f2','f4','f8']


@pytest.fixture(autouse=True,params=[1,4])
def workers(request):
    old=core.get_num_threads();core.set_num_threads(request.param)
    yield
    core.set_num_threads(old)


@pytest.mark.parametrize('dtype',TYPES)
@pytest.mark.parametrize('layout',['C','F','reverse','step','transpose','broadcast-row','broadcast-column','unaligned','empty'])
@pytest.mark.parametrize('opposite',[False,True])
def test_raw_storage_copy(dtype,layout,opposite):
    descriptor=np.dtype(dtype)
    if opposite and descriptor.itemsize>1:descriptor=descriptor.newbyteorder('S')
    image=np.empty((17,67),descriptor)
    # Fill storage directly: float cases deliberately include arbitrary NaN
    # encodings and bool cases include noncanonical truth bytes.
    image.view(np.uint8).reshape(-1)[:]=np.resize(np.arange(256,dtype=np.uint8),image.nbytes)
    if descriptor.kind=='f' and descriptor.itemsize in (4,8):
        words=([0x7f800001,0x7fc00001,0xff800123,0x80000000,0] if descriptor.itemsize==4
               else [0x7ff0000000000001,0x7ff8000000000001,0xfff0000000000123,0x8000000000000000,0])
        pattern=np.array(words,dtype=np.dtype('u'+str(descriptor.itemsize)).newbyteorder(descriptor.byteorder))
        image.view(np.uint8).reshape(-1)[:pattern.nbytes]=pattern.view(np.uint8)
    if layout=='F':image=np.asfortranarray(image)
    elif layout=='reverse':image=image[::-1,::-1]
    elif layout=='step':image=image[::2,::3]
    elif layout=='transpose':image=image.T
    elif layout=='broadcast-row':image=np.broadcast_to(image[:1],image.shape)
    elif layout=='broadcast-column':image=np.broadcast_to(image[:,:1],image.shape)
    elif layout=='unaligned':
        other=np.ndarray(image.shape,descriptor,buffer=bytearray(image.nbytes+1),offset=1)
        other.view(np.uint8).reshape(-1)[:]=image.view(np.uint8).reshape(-1);image=other
    elif layout=='empty':image=image[:0]
    original=image.tobytes(order='C');expected=original
    if not descriptor.isnative and descriptor.itemsize>1:
        expected=np.frombuffer(original,np.uint8).reshape(-1,descriptor.itemsize)[:,::-1].tobytes()
    if descriptor.kind=='f' and descriptor.itemsize==2:
        actual=core.resize_half_identity(image,False,0)[0]
    else:
        actual=core.resize_zoom_typed(image,list(image.shape),0,3,0.,False,True,True)
    assert actual.dtype==np.dtype(descriptor.type) and actual.shape==image.shape
    assert actual.flags.c_contiguous and actual.flags.owndata
    assert actual.tobytes()==expected
    assert image.tobytes(order='C')==original


@pytest.mark.parametrize('layout',['reverse','step','broadcast-row','broadcast-column'])
def test_partial_parallel_rows_and_singleton_axes(layout):
    image=np.arange(3*129*1029,dtype=np.uint64).reshape(3,129,1029)
    if layout=='reverse':image=image[::-1,:,::-1]
    elif layout=='step':image=image[:,::2,::2]
    elif layout=='broadcast-row':image=np.broadcast_to(image[:,:1],image.shape)
    else:image=np.broadcast_to(image[:,:,:1],image.shape)
    image=image[:,None,:,:]
    actual=core.resize_zoom_typed(image,list(image.shape),0,3,0.,False,True,True)
    assert actual.tobytes()==image.tobytes(order='C')


def test_public_resize_copy_and_channel_axis():
    image = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    resized = transform.resize(image, image.shape)
    assert not np.shares_memory(image, resized)
    np.testing.assert_array_equal(resized, image)
    scaled = transform.rescale(image, (1, 2), order=0, channel_axis=0)
    np.testing.assert_array_equal(scaled, np.repeat(image, 2, axis=2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8])
def test_local_mean_over_regular_grids(dtype):
    image = np.arange(24, dtype=dtype).reshape(4, 6)
    expected = image.reshape(2, 2, 2, 3).mean((1, 3))
    np.testing.assert_allclose(transform.resize_local_mean(image,(2,2),preserve_range=True), expected)
    np.testing.assert_allclose(transform.downscale_local_mean(image,(2,3)), expected)


@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_local_mean_differential(grid, dtype):
    stock = pytest.importorskip("skimage.transform")
    image = np.arange(3*13*11, dtype=dtype).reshape(3,13,11)[:, ::-1]
    expected = stock.resize_local_mean(image,(7,15),grid_mode=grid,channel_axis=0)
    actual = transform.resize_local_mean(image,(7,15),grid_mode=grid,channel_axis=0)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("name", ["pyramid_gaussian", "pyramid_laplacian"])
def test_pyramid_iterator(name):
    image = np.ones((9, 13), dtype=np.float32)
    iterator = getattr(transform, name)(image)
    assert iter(iterator) is iterator
    layers = list(iterator)
    assert [layer.shape for layer in layers] == [(9,13),(5,7),(3,4),(2,2),(1,1)]
    for layer in layers:
        np.testing.assert_allclose(layer, 0 if name == "pyramid_laplacian" else 1, atol=1e-6)
    expanded = transform.pyramid_expand(layers[1])
    assert expanded.shape == (10,14)
    np.testing.assert_allclose(expanded, layers[1][0,0], atol=1e-6)
