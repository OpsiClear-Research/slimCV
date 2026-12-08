"""Median contract cases; native coverage is registered only after these pass."""
import inspect,warnings
import numpy as np
import pytest
try:
    from skimage.filters import median as reference
except ModuleNotFoundError:
    reference = None

live_reference = pytest.mark.skipif(reference is None, reason="requires a live scikit-image reference")
import slimcv as xx

REAL=(np.bool_,np.uint8,np.int8,np.uint16,np.int16,np.uint32,np.int32,np.uint64,np.int64,np.float16,np.float32,np.float64)
MODES=('nearest','reflect','mirror','wrap','constant','grid-mirror','grid-wrap','grid-constant')

def numpy_median(image, footprint=None, out=None, mode="nearest", cval=0., behavior="ndimage"):
    from numpy.lib.stride_tricks import sliding_window_view
    a=np.asarray(image)
    fp=np.ones((3,)*a.ndim,dtype=bool) if footprint is None else np.asarray(footprint,dtype=bool)
    if fp.ndim!=a.ndim or 0 in fp.shape:
        raise RuntimeError("footprint rank does not match image")
    taps=int(fp.sum())
    if not taps:
        raise RuntimeError("empty footprint")
    dtype=a.dtype.newbyteorder("=") if out is None else np.dtype(out)
    if not a.size or not a.ndim or all(n==1 for n in fp.shape):
        return np.array(a,dtype=dtype,copy=True)
    mode={"grid-constant":"constant","grid-mirror":"reflect","grid-wrap":"wrap"}.get(mode,mode)
    padding={"constant":"constant","nearest":"edge","reflect":"symmetric","mirror":"reflect","wrap":"wrap"}[mode]
    fast = a.ndim==1 and taps>2 and (a.size>=(fp.size-1)//2 or a.size==1)
    if fast:
        working = a.astype(np.int64) if a.dtype.kind in "biu" else a
        cval=working.dtype.type(cval)
        fp=np.ones(fp.shape,dtype=bool)
    else:
        # General rank filters compare neighborhood samples in double precision.
        working=a.astype(np.float64)
    def pixel_cast(values,dtype):
        return values.astype(np.uint8).astype(bool) if dtype.kind=="b" else values.astype(dtype)
    if not fast and (taps>2 or taps!=fp.size):
        cval=pixel_cast(np.asarray(cval),np.dtype("uint8") if a.dtype.kind=="b" else a.dtype).item()
    pads=tuple((n//2,(n-1)//2) for n in fp.shape)
    padded=np.pad(working,pads,mode=padding,**({"constant_values":cval} if padding=="constant" else {}))
    windows=sliding_window_view(padded,fp.shape)
    # Split large patches into rows to keep the independent order statistic bounded.
    result=np.empty(a.shape,dtype=dtype)
    for begin in range(0,a.shape[0],max(1,1048576//(a.size//a.shape[0]*fp.size))):
        end=begin+max(1,1048576//(a.size//a.shape[0]*fp.size))
        samples=windows[begin:end][...,fp]
        selected=np.partition(samples,taps//2,axis=-1)[...,taps//2]
        if not fast and taps>2:
            selected=pixel_cast(selected,np.dtype("uint8") if a.dtype.kind=="b" else a.dtype)
        result[begin:end]=pixel_cast(selected,dtype)
    if not fast and taps>2 and all(step==0 for step in a.strides):
        # A zero-stride input collides with ndimage's border-offset sentinel.
        grid=np.indices(a.shape)
        sentinels=np.any(grid==1,axis=0)
        marks=np.pad(sentinels,pads,mode=padding,**({"constant_values":True} if padding=="constant" else {}))
        border=np.lib.stride_tricks.sliding_window_view(marks,fp.shape)[...,fp]
        middle=tuple(np.where((grid[i]>=lo)&(grid[i]<a.shape[i]-hi),lo,grid[i])
                     for i,(lo,hi) in enumerate(pads))
        patches=np.where(border[middle],cval,a.flat[0])
        result=pixel_cast(np.partition(patches,taps//2,axis=-1)[...,taps//2],dtype)
    return result


@pytest.fixture(autouse=True,params=[1,4])
def settings(request):
    workers=xx.get_num_threads();xx.set_num_threads(request.param)
    yield
    xx.set_num_threads(workers)

def compare(image,footprint=None,**options):
    before=np.array(image,copy=True)
    def captured(fn):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always')
            try:result=fn();error=None
            except Exception as e:result=None;error=e
        return result,error,[(type(m.message),str(m.message)) for m in messages]
    requested = options.get("out")
    target = image.dtype.newbyteorder("=") if requested is None else np.dtype(requested)
    working = image
    if image.dtype.type is np.float16:
        working = image.astype(np.float32)
    elif not image.dtype.isnative and image.dtype.kind=="f":
        working = image.astype(image.dtype.newbyteorder("="))
    elif image.ndim == 1 and image.dtype.char == "q" and np.dtype(np.int64).char != "q":
        working = image.astype(np.int64)
    translated = options.copy()
    # SciPy's 1-D implementation expects matching input/output element sizes.
    # Compute into its working precision, then cast the mathematical result.
    if image.ndim==1 and working.dtype.type in (np.int64,np.float32,np.float64):
        translated["out"] = working.dtype
    elif target.type is np.float16:
        translated["out"] = np.float32
    oracle=reference if reference is not None else numpy_median
    expected,error,messages=captured(lambda:oracle(working,footprint,**translated).astype(target,copy=False))
    actual,failure,reported=captured(lambda:xx.filters.median(image,footprint,**options))
    assert reported==messages
    if error:
        assert type(failure) is type(error),(failure,error)

    else:
        assert failure is None,repr(failure)
        assert type(actual) is type(expected)
        assert actual.shape==expected.shape and actual.dtype==expected.dtype

        np.testing.assert_array_equal(actual,expected)
        if reference is not None and actual.dtype.kind=='f':np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))
        assert not np.shares_memory(actual,image)
    np.testing.assert_array_equal(image,before)

def sample(dtype,shape):
    a=np.random.default_rng(3241).integers(0,31,shape).astype(dtype)
    return a/np.dtype(dtype).type(8) if np.dtype(dtype).kind=='f' else a

@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('shape',[(),(33,),(9,11),(3,5,7),(2,3,4,5)])
@pytest.mark.parametrize('mode',MODES)
def test_default_real_types_and_dimensions(dtype,shape,mode):
    compare(sample(dtype,shape),mode=mode)

@pytest.mark.parametrize('dtype',[np.uint8,np.int16,np.float32,np.float64])
@pytest.mark.parametrize('shape',[(33,),(9,11),(3,5,7)])
@pytest.mark.parametrize('kind',['dense','sparse','even','one','two','false'])
@pytest.mark.parametrize('mode',MODES)
def test_footprints(dtype,shape,kind,mode):
    size=2 if kind=='even' else 3
    footprint=np.ones((size,)*len(shape),dtype=bool)
    if kind=='sparse':footprint.flat[1::2]=False
    elif kind in ('one','two','false'):
        footprint[:]=False
        if kind!='false':footprint.flat[0]=True
        if kind=='two':footprint.flat[-1]=True
    compare(sample(dtype,shape),footprint,mode=mode)

@live_reference
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('mode',['nearest','constant'])
@pytest.mark.parametrize('value',[-300.,300.,1e12+1,np.inf,np.nan])
def test_constant_storage_casts(dtype,mode,value):
    compare(sample(dtype,(3,5)),mode=mode,cval=value)

@live_reference
@pytest.mark.parametrize('dtype',[np.int64,np.uint64,np.longlong,np.ulonglong])
@pytest.mark.parametrize('shape',[(33,),(7,9)])
@pytest.mark.parametrize('mode',['nearest','constant','reflect'])
def test_full_width_integer_values(dtype,shape,mode):
    limits=np.iinfo(dtype)
    values=np.array([limits.min,limits.min+1,0,1,limits.max-1,limits.max],dtype=dtype)
    compare(np.resize(values,shape),mode=mode)

@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('layout',['F','reverse','strided','endian','unaligned','metadata','readonly','broadcast','zero-strides'])
@pytest.mark.parametrize('mode',MODES)
def test_storage(dtype,layout,mode):
    a=sample(dtype,(9,13))
    if layout=='F':a=np.asfortranarray(a)
    elif layout=='reverse':a=a[::-1,::-1]
    elif layout=='strided':a=a[:,::2]
    elif layout=='endian':a=a.astype(a.dtype.newbyteorder('>'))
    elif layout=='unaligned':a=np.ndarray(a.shape,dtype=a.dtype,buffer=bytearray(a.nbytes+1),offset=1);a[:]=sample(dtype,a.shape)
    elif layout=='metadata':a=a.view(np.dtype(a.dtype,metadata={'unit':'raw'}))
    elif layout=='readonly':a.flags.writeable=False
    elif layout=='broadcast':a=np.broadcast_to(a[:1],a.shape)
    else:a=np.broadcast_to(np.array(2,dtype=dtype),a.shape)
    compare(a,mode=mode,cval=5)

@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.uint8])
@pytest.mark.parametrize('shape',[(0,),(0,3),(2,0),(1,1),(1,2),(2,1)])
@pytest.mark.parametrize('mode',MODES)
def test_empty_and_singletons(dtype,shape,mode):
    compare(sample(dtype,shape),mode=mode)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf])
def test_nd_nonfinite_values(dtype,mode,value):
    a=sample(dtype,(9,13));a[2,4]=value;a[7,9]=value
    compare(a,mode=mode)

@live_reference
@pytest.mark.parametrize('dtype',[np.uint8,np.int16,np.float32,np.float64])
@pytest.mark.parametrize('layout',['C','strided','alias'])
def test_output_identity_and_aliasing(dtype,layout):
    image=sample(dtype,(9,13));a=image.copy();b=image.copy()
    if layout=='alias':out_a,out_b=a,b
    elif layout=='strided':out_a=np.empty((9,26),dtype=dtype)[:,::2];out_b=np.empty((9,26),dtype=dtype)[:,::2]
    else:out_a=np.empty_like(a);out_b=np.empty_like(b)
    expected=reference(a,out=out_a);actual=xx.filters.median(b,out=out_b)
    assert expected is out_a and actual is out_b
    np.testing.assert_array_equal(out_b,out_a)

@pytest.mark.parametrize('shape',[(513,515),(65,65,65)])
def test_large_worker_boundaries(shape):
    compare(sample(np.float32,shape))

def test_signature():
    assert xx.filters.median.__module__ == "slimcv._core.filters"

@live_reference
def test_rank_behavior():
    a=sample(np.uint8,(9,13));footprint=np.ones((3,3),dtype=bool)

    actual=xx.filters.median(a,footprint,behavior='rank')
    np.testing.assert_array_equal(actual,reference(a,footprint,behavior='rank'))

@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('target',REAL)
@pytest.mark.parametrize('kind',['dense','one','two'])
def test_nd_output_dtypes(dtype,target,kind):
    footprint=np.ones((3,3),dtype=bool)
    if kind!='dense':
        footprint[:]=False;footprint[0,0]=True
        if kind=='two':footprint[-1,-1]=True
    compare(sample(dtype,(7,9)),footprint,out=target,mode='constant',cval=300)

@live_reference
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('mode',['nearest','constant'])
@pytest.mark.parametrize('value',[-300.,300.,1e12+1,np.inf])
def test_one_dimensional_constant_casts(dtype,mode,value):
    compare(sample(dtype,(33,)),mode=mode,cval=value)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('kind',['sparse','one','two'])
def test_nonfinite_sparse_footprints(dtype,mode,kind):
    a=sample(dtype,(9,13));a[0,0]=np.nan;a[2,4]=-np.inf;a[7,9]=np.inf
    footprint=np.zeros((3,3),dtype=bool);footprint[0,0]=True
    if kind!='one':footprint[-1,-1]=True
    if kind=='sparse':footprint[1,0]=True;footprint[0,1]=True
    compare(a,footprint,mode=mode)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('mode',MODES)
def test_one_dimensional_infinities(dtype,mode):
    a=sample(dtype,(33,));a[0]=np.inf;a[9]=-np.inf;a[-1]=np.inf
    compare(a,mode=mode)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('mode',['nearest','reflect','mirror','wrap','grid-mirror','grid-wrap'])
def test_unused_nan_constant_is_supported(dtype,mode):
    compare(sample(dtype,(33,)),mode=mode,cval=np.nan)

@live_reference
@pytest.mark.parametrize('footprint',[np.array([[1,0,0],[0,0,0],[0,0,0]],dtype=bool),np.ones((1,2),dtype=bool)])
def test_fractional_constant_and_different_output(footprint):
    compare(np.ones((7,9),dtype=np.float32),footprint,out=np.float64,mode='constant',cval=300.3)

@pytest.mark.parametrize('dtype',[np.uint8,np.int64,np.uint64,np.float32,np.float64])
@pytest.mark.parametrize('window',[11,31,63])
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('reverse',[False,True])
def test_sliding_rank_windows(dtype,window,mode,reverse):
    a=sample(dtype,(257,))
    if reverse:a=a[::-1]
    compare(a,np.ones(window,dtype=bool),mode=mode,cval=3.25)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('window',[11,31,63])
@pytest.mark.parametrize('mode',MODES)
def test_sliding_rank_infinities(dtype,window,mode):
    a=sample(dtype,(257,));a[0]=np.inf;a[129]=-np.inf;a[-1]=np.inf
    compare(a,np.ones(window,dtype=bool),mode=mode)

@live_reference
@pytest.mark.parametrize('dtype',[np.int64,np.uint64])
@pytest.mark.parametrize('window',[11,31,63])
def test_sliding_rank_full_width(dtype,window):
    limits=np.iinfo(dtype)
    a=np.resize(np.array([limits.min,limits.min+1,0,1,2**53+1,limits.max-1,limits.max],dtype=dtype),257)
    compare(a,np.ones(window,dtype=bool))

@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
@pytest.mark.parametrize('taps',[10,12,16,17,25,27,31,32])
def test_medium_simd_order_statistics(dtype,taps):
    mask=np.zeros((6,6),dtype=bool);mask.flat[:taps]=True
    compare(sample(dtype,(17,21)),mask)

@pytest.mark.parametrize('shape',[(3,3),(5,5)])
def test_mutated_footprint_does_not_use_stale_plan(shape):
    a=sample(np.float32,(17,21));mask=np.ones(shape,dtype=bool)
    compare(a,mask);mask.flat[::2]=False;compare(a,mask)

@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('mode',['nearest','constant'])
def test_one_dimensional_endian_dispatch(dtype,mode):
    compare(sample(dtype,(33,)).astype(np.dtype(dtype).newbyteorder('>')),mode=mode)

@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64,np.int64,np.longlong,np.uint64,np.ulonglong])
def test_big_endian_one_dimensional_output_conversion(dtype):
    a=sample(dtype,(33,)).astype(np.dtype(dtype).newbyteorder('>'))
    compare(a,out=np.float32)

@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
def test_half_endian_and_output_errors(dtype):
    compare(sample(dtype,(7,9)).astype(np.dtype(dtype).newbyteorder('>')),out=np.float32)
    compare(sample(dtype,(7,9)),out=np.dtype('>f2'))

@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_requested_dtype_metadata(dtype):
    compare(sample(dtype,(33,)),out=np.dtype(dtype,metadata={'unit':'rank'}))
    compare(sample(dtype,(7,9)),out=np.dtype(dtype,metadata={'unit':'rank'}))

def test_extended_float():
    image=np.ones((7,9),dtype=np.longdouble)
    np.testing.assert_array_equal(xx.filters.median(image), image)

@pytest.mark.parametrize('dtype',[np.int64,np.float32,np.float64])
@pytest.mark.parametrize('mode',['nearest','constant','wrap','mirror'])
def test_streaming_heap_worker_boundaries(dtype,mode):
    compare(sample(dtype,(256*1024+17,)),np.ones(31,dtype=bool),mode=mode,cval=3)

@pytest.mark.parametrize('dtype',[np.int64,np.float32,np.float64])
@pytest.mark.parametrize('window',[10,11,31,63])
@pytest.mark.parametrize('pattern',['ascending','descending','alternating','ties'])
def test_heap_repairs_across_median(dtype,window,pattern):
    a=np.arange(257,dtype=dtype)
    if pattern=='descending':a=a[::-1]
    elif pattern=='alternating':a[::2]=1000-a[::2]
    elif pattern=='ties':a%=3
    compare(a,np.ones(window,dtype=bool),mode='reflect')

@live_reference
@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
@pytest.mark.parametrize('window',[3,5,9,10,11,31,63])
@pytest.mark.parametrize('mode',MODES)
def test_signed_zero_heap_history(dtype,window,mode):
    a=np.random.default_rng(43).choice(np.array([-1.,-0.,0.,1.],dtype=dtype),257)
    compare(a,np.ones(window,dtype=bool),mode=mode,cval=-0.)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_signed_zero_history_above_parallel_threshold(dtype):
    a=np.random.default_rng(43).choice(np.array([-1.,-0.,0.,1.],dtype=dtype),256*1024+17)
    compare(a,np.ones(31,dtype=bool))

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('window',[5,31])
def test_singleton_signed_zero(dtype,mode,window):
    compare(np.array([-0.],dtype=dtype),np.ones(window,dtype=bool),mode=mode,cval=-0.)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('mode',['nearest','constant'])
@pytest.mark.parametrize('window',[3,4])
def test_small_signed_zero_defined_padding(dtype,mode,window):
    # These modes do not read outside the source when n is near the radius.
    for n in (1,2,3):compare(np.resize(np.array([-0.,0.,1.],dtype=dtype),n),np.ones(window,dtype=bool),mode=mode,cval=-0.)

@live_reference
@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
@pytest.mark.parametrize('count',[3,5,9])
@pytest.mark.parametrize('mode',MODES)
def test_signed_zero_asymmetric_rank(dtype,count,mode):
    a=np.random.default_rng(43).choice(np.array([-1.,-0.,0.,1.],dtype=dtype),257)
    mask=np.zeros(11,dtype=bool);mask[:count]=True
    compare(a,mask,mode=mode,cval=-0.)

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('mask',[np.ones((1,2),bool),np.ones((2,1),bool),
    np.array([[1,0,1]],bool),np.array([[1,0],[0,1]],bool),np.ones((3,3),bool),np.ones((2,2),bool)])
def test_nd_signed_zero_extrema_and_selection(dtype,mode,mask):
    a=np.random.default_rng(43).choice(np.array([-1.,-0.,0.,1.],dtype=dtype),(11,13))
    compare(a,mask,mode=mode,cval=-0.)

PAIR_AXES=[((17,),0),((9,13),0),((9,13),1),((5,7,11),0),((5,7,11),1),((5,7,11),2)]

@live_reference
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('shape,axis',PAIR_AXES)
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('layout',['C','reverse','broadcast'])
@pytest.mark.parametrize('cval',[-0.,1e-50,300.3])
def test_dense_pair_axes_padding_and_storage(dtype,shape,axis,mode,layout,cval):
    a=np.random.default_rng(43).choice(np.array([-1.,-0.,0.,1.],dtype=dtype),shape)
    if layout=='reverse':a=a[::-1]
    elif layout=='broadcast':a=np.broadcast_to(a[:1],shape)
    window=[1]*len(shape);window[axis]=2
    compare(a,np.ones(window,dtype=bool),mode=mode,cval=cval)

@live_reference
@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('target',[None,np.float16,np.float64,np.uint16])
@pytest.mark.parametrize('axis',[0,1])
@pytest.mark.parametrize('mode',MODES)
def test_dense_pair_zero_stride_is_not_general_rank(dtype,target,axis,mode):
    a=np.broadcast_to(np.array(2,dtype=dtype),(9,13))
    window=[1,1];window[axis]=2
    compare(a,np.ones(window,dtype=bool),out=target,mode=mode,cval=300.3)

@live_reference
@pytest.mark.parametrize('shape,axis',[((513,515),0),((513,515),1),
    ((65,65,65),0),((65,65,65),1),((65,65,65),2)])
@pytest.mark.parametrize('mode',['nearest','constant'])
def test_dense_pair_parallel_segments(shape,axis,mode):
    a=np.random.default_rng(43).choice(np.array([-1.,-0.,0.,1.],dtype=np.float32),shape)
    window=[1]*len(shape);window[axis]=2
    compare(a,np.ones(window,dtype=bool),mode=mode,cval=1e-50)

@pytest.mark.parametrize('dtype',REAL)
@pytest.mark.parametrize('target',[None,np.float16,np.float64])
@pytest.mark.parametrize('shape,axis',[((0,),0),((0,3),0),((0,3),1),((2,0),0),((2,0),1)])
@pytest.mark.parametrize('mode',['nearest','constant'])
def test_empty_pair_dtype_initialization(dtype,target,shape,axis,mode):
    window=[1]*len(shape);window[axis]=2
    compare(np.empty(shape,dtype=dtype),np.ones(window,dtype=bool),out=target,mode=mode)

@pytest.mark.parametrize('dtype',[np.float16,np.float32,np.float64])
@pytest.mark.parametrize('empty',[False,True])
def test_pair_half_endian_output(dtype,empty):
    a=sample(dtype,(0,3) if empty else (5,7)).astype(np.dtype(dtype).newbyteorder('>'))
    compare(a,np.ones((1,2),dtype=bool),out=np.dtype('>f2'))


# Complete public outputs on an asymmetric float32 image (scikit-image 0.26).
REFERENCE_VALUES = {'median': [[2.0, 4.0, 17.0, 11.0, 6.0], [3.0, 4.0, 13.0, 11.0, 11.0], [3.0, 7.0, 13.0, 11.0, 11.0],
            [20.0, 16.0, 16.0, 16.0, 13.0]]}

@pytest.mark.parametrize('name', REFERENCE_VALUES)
def test_standalone_numerical_values(name):
    image = np.array([[1, 4, 17, 21, 0], [2, 19, 7, 6, 11], [3, 22, 4, 13, 18], [20, 1, 16, 18, 5]], dtype=np.float32)
    actual = getattr(xx.filters, name)(image)
    np.testing.assert_allclose(actual, REFERENCE_VALUES[name], rtol=3e-6, atol=2e-7)
