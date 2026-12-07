"""Threshold selectors and histogram boundaries versus the pinned original."""
import numpy as np
import pytest
try:
    from skimage import filters as original
except ModuleNotFoundError:
    original = None

live_reference = pytest.mark.skipif(original is None, reason="requires a live scikit-image reference")
def sample_histogram(image,hist,nbins):
    if hist is not None:
        if isinstance(hist,(list,tuple)):
            counts,centers=hist
        else:
            counts,centers=hist,np.arange(len(hist))
        if counts[0]==0 or counts[-1]==0:
            keep=np.flatnonzero(counts>0)
            if keep.size:
                span=slice(keep[0],keep[-1]+1)
                counts,centers=counts[span],centers[span]
        return counts,centers
    if image is None:
        raise Exception("Either image or hist must be provided.")
    a=np.asarray(image).ravel()
    if a.dtype.kind in "iu":
        lo,hi=int(a.min()),int(a.max())
        return np.bincount(a.astype(np.int64)-lo),np.arange(lo,hi+1)
    counts,edges=np.histogram(a,nbins)
    return counts,(edges[:-1]+edges[1:])/2


class HistogramThresholds:
    @staticmethod
    def threshold_yen(image=None,nbins=256,*,hist=None):
        counts,centers=sample_histogram(image,hist,nbins)
        if len(centers)==1:
            return centers[0]
        counts=counts.astype(np.float32,copy=False)
        prob=counts/counts.sum()
        weight=prob.cumsum()[:-1]
        left=(prob**2).cumsum()[:-1]
        right=(prob[::-1]**2).cumsum()[::-1][1:]
        return centers[np.log((left*right)**-1*(weight*(1-weight))**2).argmax()]

    @staticmethod
    def threshold_isodata(image=None,nbins=256,return_all=False,*,hist=None):
        counts,centers=sample_histogram(image,hist,nbins)
        if len(centers)==1:
            return centers if return_all else centers[0]
        counts=counts.astype(np.float32,copy=False)
        mass=counts.cumsum()
        remaining=mass[-1]-mass
        moment=(counts*centers).cumsum()
        mean1=moment[:-1]/mass[:-1]
        mean2=(moment[-1]-moment[:-1])/remaining[:-1]
        delta=(mean1+mean2)/2-centers[:-1]
        valid=centers[:-1][(delta>=0)&(delta<centers[1]-centers[0])]
        return valid if return_all else valid[0]

    @staticmethod
    def threshold_triangle(image,nbins=256):
        counts,centers=sample_histogram(image,None,nbins)
        peak=counts.argmax()
        lo,hi=np.flatnonzero(counts)[[0,-1]]
        if lo==hi:
            return image.ravel()[0]
        flip=peak-lo<hi-peak
        if flip:
            counts=counts[::-1]
            lo,peak=len(counts)-1-hi,len(counts)-1-peak
        width=peak-lo
        height=counts[peak]
        hyp=np.sqrt(height**2+width**2)
        x=np.arange(width)
        best=lo+((height/hyp)*x-(width/hyp)*counts[lo:peak]).argmax()
        return centers[len(counts)-1-best if flip else best]


if original is None:
    original=HistogramThresholds()

import slimcv as xx

NAMES = ('threshold_yen', 'threshold_triangle', 'threshold_isodata')

@pytest.fixture(autouse=True, params=[1,4])
def strict(request):

    xx.set_num_threads(request.param)
    yield

    xx.set_num_threads(1)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('nbins',[1,2,7,32,256,513])
@pytest.mark.parametrize('layout',['flat','volume','reversed','fortran','constant','skewed'])
def test_image_reference(name,dtype,nbins,layout):
    rng=np.random.default_rng(59)
    a=rng.integers(0,256,(7,19,23),dtype=np.uint8)
    if dtype!=np.uint8:
        a=(a.astype(dtype)/dtype(255)*dtype(7)-dtype(3))
    if layout=='flat': a=a.ravel()
    if layout=='reversed': a=a[::-1,::2,::-1]
    if layout=='fortran': a=np.asfortranarray(a)
    if layout=='constant': a=np.full((3,17),dtype(13),dtype=dtype)
    if layout=='skewed': a.ravel()[:a.size*9//10]=dtype(0)
    try:expected=getattr(original,name)(a,nbins)
    except (IndexError,ValueError) as error:
        with pytest.raises(type(error)):getattr(xx.filters,name)(a,nbins)
        return
    actual=getattr(xx.filters,name)(a,nbins)
    assert np.asarray(actual).dtype==np.asarray(expected).dtype
    np.testing.assert_array_equal(actual,expected)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('nbins',[1,2,7,256])
def test_edges_neighbors(name,dtype,nbins):
    edges=np.linspace(dtype(-1.3),dtype(2.7),nbins+1,dtype=dtype)
    a=np.concatenate([edges,np.nextafter(edges,dtype(-np.inf)),np.nextafter(edges,dtype(np.inf))])
    a=np.clip(a,edges[0],edges[-1])
    try:expected=getattr(original,name)(a,nbins)
    except (IndexError,ValueError) as error:
        with pytest.raises(type(error)):getattr(xx.filters,name)(a,nbins)
        return
    actual=getattr(xx.filters,name)(a,nbins)
    np.testing.assert_array_equal(actual,expected)

@pytest.mark.parametrize('name',['threshold_yen','threshold_isodata'])
@pytest.mark.parametrize('dtype',[np.int64,np.float32,np.float64])
@pytest.mark.parametrize('counts_kind',['random','zeros','constant','large','fractional'])
@pytest.mark.parametrize('return_all',[False,True])
def test_histogram_reference(name,dtype,counts_kind,return_all):
    counts=np.random.default_rng(33).integers(1,1000,257).astype(np.float32)
    if counts_kind=='zeros': counts[:31]=0;counts[-9:]=0;counts[45:100]=0
    if counts_kind=='constant': counts[:]=13
    if counts_kind=='large': counts*=np.float32(1e6)
    if counts_kind=='fractional': counts/=np.float32(7.3)
    centers=np.arange(257,dtype=dtype)
    if dtype!=np.int64: centers=centers/dtype(13)-dtype(7)
    options={'hist':(counts,centers)}
    if name=='threshold_isodata':options['return_all']=return_all
    actual=getattr(xx.filters,name)(**options)
    expected=getattr(original,name)(**options)
    assert np.asarray(actual).dtype==np.asarray(expected).dtype
    np.testing.assert_array_equal(actual,expected)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_large_parallel_and_readonly(name,dtype):
    a=np.random.default_rng(9).integers(0,256,(513,517),dtype=np.uint8)
    if dtype!=np.uint8:a=(a/255).astype(dtype)
    a.flags.writeable=False
    np.testing.assert_array_equal(getattr(xx.filters,name)(a),getattr(original,name)(a))

@live_reference
@pytest.mark.parametrize('name',NAMES)
def test_pipeline_swap(name):
    a=np.random.default_rng(61).integers(0,256,(37,43),dtype=np.uint8)
    def pipeline(backend):return a>getattr(backend.filters,name)(a)
    import skimage
    np.testing.assert_array_equal(pipeline(xx),pipeline(skimage))


@live_reference
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('kind',['constant','two-valued','tiny-counts','large-counts'])
def test_warning_contract(name,kind):
    import warnings
    a=np.full((7,11),13,dtype=np.float32)
    options={}
    if kind=='two-valued':a.flat[-1]=14
    if kind in ('tiny-counts','large-counts'):
        if name=='threshold_triangle':return
        options={'hist':np.array([1e30,1,1,1],dtype=np.float32) if kind=='large-counts' else np.array([1,1e-30,1e-30,1e-30],dtype=np.float32)}
    def execute(module):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:result=getattr(module,name)(a,**options);error=None
            except (IndexError,ValueError,FloatingPointError) as e:result=None;error=type(e)
        return result,error,[(type(w.message),str(w.message)) for w in caught]
    with np.errstate(under='ignore',over='ignore'):
        actual,error,notices=execute(xx.filters)
        expected,expected_error,expected_notices=execute(original)
    assert error==expected_error
    assert notices==expected_notices
    if error is None:np.testing.assert_array_equal(actual,expected)

@pytest.mark.parametrize('name',['threshold_yen','threshold_isodata'])
def test_errstate_raise(name):
    a=np.full((7,11),13,dtype=np.float32)
    with np.errstate(all='raise'):
        with pytest.raises(FloatingPointError):getattr(original,name)(a)
        with pytest.raises(FloatingPointError):getattr(xx.filters,name)(a)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_empty_errors_or_result(name,dtype):
    a=np.empty((0,3),dtype=dtype)
    try:expected=getattr(original,name)(a)
    except (IndexError,ValueError) as error:
        with pytest.raises(type(error)):getattr(xx.filters,name)(a)
        return
    np.testing.assert_array_equal(getattr(xx.filters,name)(a),expected)

@pytest.mark.parametrize('name',['threshold_yen','threshold_isodata'])
@pytest.mark.parametrize('bins',[1,7,257])
def test_zero_histogram(name,bins):
    h=np.zeros(bins,dtype=np.float32)
    try:expected=getattr(original,name)(hist=h)
    except (IndexError,ValueError) as error:
        with pytest.raises(type(error)):getattr(xx.filters,name)(hist=h)
        return
    np.testing.assert_array_equal(getattr(xx.filters,name)(hist=h),expected)

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_unaligned_views_and_scalar(name,dtype):
    a=np.ndarray((31,37),dtype=dtype,buffer=bytearray(31*37*np.dtype(dtype).itemsize+1),offset=1)
    a[:]=np.random.default_rng(20).random(a.shape)
    assert not a.flags.aligned
    np.testing.assert_array_equal(getattr(xx.filters,name)(a),getattr(original,name)(a))

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_histogram_counts_match_exactly(dtype):
    rng=np.random.default_rng(18)
    for bins in (2,7,256,513):
        a=(rng.normal(size=(129,133))*7+20).astype(dtype)
        for name in NAMES:
            if name=='threshold_isodata':
                np.testing.assert_array_equal(xx.filters.threshold_isodata(a,bins,True),original.threshold_isodata(a,bins,True))
            else:
                np.testing.assert_array_equal(getattr(xx.filters,name)(a,bins),getattr(original,name)(a,bins))


def test_yen_log_rounding_changes_threshold():
    from pathlib import Path
    counts=np.loadtxt(Path(__file__).parent/'data/yen-log-rounding-counts.txt',dtype=np.float32)
    expected=original.threshold_yen(hist=counts)
    assert xx.filters.threshold_yen(hist=counts)==expected


@pytest.mark.parametrize('seed',range(40))
def test_random_histogram_dynamic_ranges(seed):
    rng=np.random.default_rng(seed)
    n=int(rng.integers(2,600))
    counts=rng.integers(1,1000,n).astype(np.float32)*np.exp2(rng.integers(-15,35,n)).astype(np.float32)
    for dtype in (np.int64,np.float32,np.float64):
        centers=np.arange(n,dtype=dtype)
        for name in ('threshold_yen','threshold_isodata'):
            options={'hist':(counts,centers)}
            if name=='threshold_isodata':options['return_all']=True
            np.testing.assert_array_equal(getattr(xx.filters,name)(**options),getattr(original,name)(**options))

@pytest.mark.parametrize('name',['threshold_yen','threshold_isodata'])
def test_unaligned_histogram_metadata(name):
    counts=np.ndarray(31,dtype=np.float64,buffer=bytearray(31*8+1),offset=1)
    centers=np.ndarray(31,dtype=np.float64,buffer=bytearray(31*8+1),offset=1)
    counts[:]=np.arange(31)+1;centers[:]=np.arange(31)/13
    options={'hist':(counts,centers)}
    np.testing.assert_array_equal(getattr(xx.filters,name)(**options),getattr(original,name)(**options))


@pytest.mark.parametrize('dtype',[np.uint64,np.int64])
def test_wide_count_conversion_matches_upstream(dtype):
    rng=np.random.default_rng(84)
    counts=(rng.integers(1,1000,257,dtype=np.uint64)*np.uint64(1<<50)+np.uint64((1<<26)+1)).astype(dtype)
    for name in ('threshold_yen','threshold_isodata'):
        options={'hist':counts}
        if name=='threshold_isodata':options['return_all']=True
        np.testing.assert_array_equal(getattr(xx.filters,name)(**options),getattr(original,name)(**options))

@live_reference
@pytest.mark.parametrize('name',['threshold_yen','threshold_isodata'])
@pytest.mark.parametrize('size',[1,3])
def test_histogram_cast_underflow_error(name,size):
    counts=np.array([1e-46,2e-46,3e-46],dtype=np.float64)[:size]
    with np.errstate(all='raise'):
        with pytest.raises(FloatingPointError,match='underflow'):getattr(original,name)(hist=counts)
        with pytest.raises(FloatingPointError,match='underflow'):getattr(xx.filters,name)(hist=counts)


@pytest.mark.parametrize('kind',['large-offset','overflow-width'])
def test_isodata_integer_center_width(kind):
    import warnings
    centers=np.arange(7,dtype=np.int64)+(1<<60) if kind=='large-offset' else np.array([np.iinfo(np.int64).min,np.iinfo(np.int64).max])
    counts=np.ones(centers.size,dtype=np.float32)
    def evaluate(module):
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always')
            result=module.threshold_isodata(hist=(counts,centers),return_all=True)
        return result,[(type(w.message),str(w.message)) for w in notices]
    actual,notices=evaluate(xx.filters);expected,reference_notices=evaluate(original)
    np.testing.assert_array_equal(actual,expected)
    assert notices==reference_notices


def test_yen_log_provider_rounding_across_exponents():
    from slimcv import _core
    bits=np.random.default_rng(60).integers(1,0x7f800000,4096,dtype=np.uint32)
    values=bits.view(np.float32)
    assert any(np.array_equal(_core.threshold_logarithms(values,mode),np.log(values)) for mode in (True, False))


@pytest.mark.parametrize('kind',['negative','nonfinite','overflow','nonfinite-centers'])
def test_nonfinite_histograms(kind):
    counts=np.arange(31,dtype=np.float64)+1;centers=np.arange(31,dtype=np.float64)
    if kind=='negative':counts[7]=-1
    if kind=='nonfinite':counts[7]=np.nan
    if kind=='overflow':counts*=1e38
    if kind=='nonfinite-centers':centers[7]=np.inf

    with np.errstate(all='ignore'):
        actual=xx.filters.threshold_yen(hist=(counts,centers))
        expected=original.threshold_yen(hist=(counts,centers))
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('bins',['auto',np.array([-1,0,.25,.5,1,2])])
def test_automatic_or_explicit_edges_are_accepted(name,bins):
    a=np.linspace(0,1,257,dtype=np.float32)

    actual=getattr(xx.filters,name)(a,nbins=bins)
    expected=getattr(original,name)(a,nbins=bins)
    np.testing.assert_array_equal(actual,expected)

@live_reference
@pytest.mark.parametrize('kind',['positive','zero','trimmed'])
def test_isodata_single_bin_preserves_output_alias(kind):
    counts=np.array([1],dtype=np.float32)
    centers=np.array([.3],dtype=np.float32)
    if kind=='zero':counts[:]=0
    if kind=='trimmed':counts=np.array([0,1,0],dtype=np.float32);centers=np.array([.1,.3,.5],dtype=np.float32)
    centers.flags.writeable=False
    expected=original.threshold_isodata(hist=(counts,centers),return_all=True)
    actual=xx.filters.threshold_isodata(hist=(counts,centers),return_all=True)
    np.testing.assert_array_equal(actual,expected)
    assert (actual is centers)==(expected is centers)
    assert np.shares_memory(actual,centers)==np.shares_memory(expected,centers)
    assert actual.flags.writeable==expected.flags.writeable


def test_triangle_none_input():
    with pytest.raises((TypeError, ValueError)):
        xx.filters.threshold_triangle(None)


# Complete public outputs on an asymmetric float32 image (scikit-image 0.26).
REFERENCE_VALUES = {'threshold_otsu': 7.00390625,
 'threshold_yen': 7.00390625,
 'threshold_triangle': 1.07421875,
 'threshold_isodata': 10.35546875}

@pytest.mark.parametrize('name', REFERENCE_VALUES)
def test_standalone_numerical_values(name):
    image = np.array([[1, 4, 17, 21, 0], [2, 19, 7, 6, 11], [3, 22, 4, 13, 18], [20, 1, 16, 18, 5]], dtype=np.float32)
    actual = getattr(xx.filters, name)(image)
    np.testing.assert_allclose(actual, REFERENCE_VALUES[name], rtol=3e-6, atol=2e-7)
