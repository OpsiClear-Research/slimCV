"""Own private/public integer invariants only; zero original reference credit."""
import inspect
import numpy as np
import pytest

@pytest.fixture(scope='module')
def owned():
    from slimcv import transform
    return transform

@pytest.mark.parametrize('dtype',('bool','uint8','uint16','uint32','uint64','int8','int16','int32','int64'))
@pytest.mark.parametrize('workers',(1,4))
def test_own_frt_integer_coordinate_and_owner(dtype,workers,owned):
    from slimcv import _core as core
    assert inspect.isbuiltin(core.frt2);core.set_num_threads(workers)
    a=np.array([[r*3+c for c in range(3)]for r in range(3)],dtype=dtype)[:,::-1];a.flags.writeable=False;before=a.tobytes()
    try:
        b=owned.frt2(a);assert b.dtype==np.uint32 and b.shape==(4,3)and b.flags.owndata and b.flags.c_contiguous and not np.shares_memory(a,b)
        for m in range(3):
            for c in range(3):assert int(b[m,c])==sum(int(a[r,(c+m*r)%3])for r in range(3))%(2**32)
        assert a.tobytes()==before
    finally:core.set_num_threads(1)

@pytest.mark.parametrize('dtype',('bool','uint8','uint16','uint32','uint64'))
@pytest.mark.parametrize('workers',(1,4))
def test_own_ifrt_unsigned_scalar_plan(dtype,workers,owned):
    from slimcv import _core as core
    assert inspect.isbuiltin(core.ifrt2);core.set_num_threads(workers)
    a=np.array([[10,0],[0,0],[0,0]],dtype=dtype)
    try:
        out=owned.ifrt2(a);total=int(a[0,0])+int(a[0,1]);weak=np.__version__.split('.')[0]=='1'
        signed=dtype=='bool'and not weak
        for m in range(2):
            for c in range(2):
                value=(sum(int(a[r,(c-m*r)%2])for r in range(2))+int(a[2,m]))%(2**32)
                diff=value-total if signed else(value-total)%(2**(32 if weak else 64))
                assert out[m,c]==float(diff)/2
        assert out.dtype==np.float64 and out.flags.owndata and not np.shares_memory(a,out)
    finally:core.set_num_threads(1)

@pytest.mark.parametrize('dtype',('float16','float32','float64','complex64','complex128','object'))
def test_assessed_noninteger_public_domains(dtype,owned):
    result=owned.frt2(np.zeros((2,2),dtype=dtype));assert result.dtype==np.uint32 and result.shape==(3,2)
    with pytest.raises(Exception)as error:owned.ifrt2(np.zeros((3,2),dtype=dtype))
    assert type(error.value).__qualname__=='_UFuncOutputCastingError'

def test_shape_signature_and_signed_inverse_descriptor(owned):
    assert str(inspect.signature(owned.frt2))=='(a)'and str(inspect.signature(owned.ifrt2))=='(a)'
    with pytest.raises(ValueError,match='square'):owned.frt2(np.zeros((2,3),dtype='uint32'))
    with pytest.raises(ValueError,match='row x n column'):owned.ifrt2(np.zeros((2,2),dtype='uint32'))
    with pytest.raises(IndexError,match='size 0'):owned.ifrt2(np.empty((1,0),dtype='uint32'))
    with pytest.raises(Exception)as caught:owned.ifrt2(np.zeros((3,2),dtype='int32'))
    e=caught.value;assert type(e).__name__=='UFuncTypeError'or type(e).__name__=='_UFuncOutputCastingError'
    assert e.args[0]is np.add and e.args[1]=='same_kind'and e.args[3]==np.dtype('uint32')


def test_hough_geometry_and_peak_coordinates(owned):
    mask = np.zeros((32,32),dtype=np.uint8)
    mask[11,:] = 1
    space, angles, distances = owned.hough_line(mask)
    votes, theta, rho = owned.hough_line_peaks(space,angles,distances)
    assert votes[0] == 32
    assert theta[0] == -np.pi/2 and rho[0] == -11
    radii = np.array([4,6],dtype=np.intp)
    circles = owned.hough_circle(mask,radii)
    assert circles.shape == (2,32,32)
    votes, x, y, r = owned.hough_circle_peaks(circles,radii,total_num_peaks=5)
    assert 0 < len(votes) <= 5
    np.testing.assert_array_equal(votes, circles[np.searchsorted(radii,r),y,x])
    assert len(owned.hough_ellipse(np.zeros_like(mask))) == 0
    expected = [((31,11),(0,11))]
    assert owned.probabilistic_hough_line(mask,line_length=10,rng=3) == expected


def test_seeded_hough_lines_and_generator_state_match(owned):
    original = pytest.importorskip("skimage.transform")
    mask = np.zeros((91,87),dtype=np.uint8)
    mask[::7] = 1
    mask[:,::11] = 1
    for seed in (0, 5478, 2**56+19):
        a, b = np.random.default_rng(seed), np.random.default_rng(seed)
        options = dict(line_length=12, threshold=4, line_gap=2)
        expected = original.probabilistic_hough_line(mask,rng=a,**options)
        assert owned.probabilistic_hough_line(mask,rng=b,**options) == expected
        assert a.bit_generator.state == b.bit_generator.state
        assert owned.probabilistic_hough_line(mask,rng=seed,**options) == expected


def test_tomography_zero_and_single_pixel_projection(owned):
    image = np.zeros((11,11))
    image[5,5] = 1
    sino = owned.radon(image,theta=[0,90])
    np.testing.assert_allclose(sino[5], [1,1])
    np.testing.assert_allclose(sino.sum(axis=0), [1,1], atol=1e-14)
    sino.fill(0)
    for inverse in (owned.iradon,owned.iradon_sart):
        np.testing.assert_array_equal(inverse(sino,theta=[0,90]), np.zeros_like(image))
