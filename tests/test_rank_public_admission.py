"""Public rank arithmetic, native module identity, and output-buffer contracts."""
import importlib

import numpy as np
import pytest

import slimcv
from slimcv.filters import rank
from slimcv.filters.rank import bilateral, generic

try:
    from skimage.filters import rank as reference
except ModuleNotFoundError:
    reference = None


def rank_fixture():
    image = np.array([[5, 2, 1, 4], [0, 2, 4, 3], [1, 3, 5, 0]], dtype=np.uint8)
    footprint = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    return image, footprint


def rank_args(name):
    if name == "windowed_histogram":
        return {"n_bins": 6}
    if name in ("percentile", "threshold_percentile"):
        return {"p0": .35}
    if name.endswith("_percentile"):
        return {"p0": .2, "p1": .8}
    if name.endswith("_bilateral"):
        return {"s0": 2, "s1": 3}
    return {}


# Independent scikit-image 0.26 observations on the cross-shaped footprint.
EXPECTED = {'minimum': [0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0],
 'maximum': [5, 5, 4, 4, 5, 4, 5, 4, 3, 5, 5, 5],
 'mean': [2, 2, 2, 2, 2, 2, 3, 2, 1, 2, 3, 2],
 'sum': [7, 10, 11, 8, 8, 11, 15, 11, 4, 11, 12, 8],
 'pop': [3, 4, 4, 3, 4, 5, 5, 4, 3, 4, 4, 3],
 'gradient': [5, 4, 3, 3, 5, 4, 4, 4, 3, 4, 5, 5],
 'median': [2, 2, 4, 3, 2, 2, 3, 4, 1, 3, 4, 3],
 'modal': [0, 2, 4, 1, 0, 2, 1, 4, 0, 1, 0, 0],
 'entropy': [1.584962500721156, 1.5, 1.5, 1.584962500721156, 2.0, 1.9219280948873623, 2.3219280948873626,
             1.5, 1.584962500721156, 2.0, 2.0, 1.584962500721156],
 'autolevel': [255, 63, 0, 255, 0, 127, 191, 191, 85, 127, 255, 0],
 'equalize': [255, 191, 63, 255, 63, 153, 204, 127, 170, 191, 255, 85],
 'enhance_contrast': [5, 1, 1, 4, 0, 0, 5, 4, 0, 1, 5, 0],
 'threshold': [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0],
 'geometric_mean': [2, 2, 2, 2, 1, 2, 3, 2, 1, 2, 2, 2],
 'noise_filter': [3, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0],
 'subtract_mean': [128, 126, 126, 127, 126, 126, 127, 127, 126, 127, 128, 125],
 'windowed_histogram': [0.3333333333333333, 0.0, 0.3333333333333333, 0.0, 0.0, 0.3333333333333333, 0.0,
                        0.25, 0.5, 0.0, 0.0, 0.25, 0.0, 0.25, 0.25, 0.0, 0.5, 0.0, 0.0, 0.3333333333333333,
                        0.0, 0.3333333333333333, 0.3333333333333333, 0.0, 0.25, 0.25, 0.25, 0.0, 0.0, 0.25,
                        0.2, 0.0, 0.4, 0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.25, 0.0, 0.0, 0.25,
                        0.5, 0.0, 0.3333333333333333, 0.3333333333333333, 0.0, 0.3333333333333333, 0.0, 0.0,
                        0.0, 0.25, 0.25, 0.25, 0.0, 0.25, 0.25, 0.0, 0.0, 0.25, 0.25, 0.25,
                        0.3333333333333333, 0.0, 0.0, 0.3333333333333333, 0.0, 0.3333333333333333],
 'autolevel_percentile': [255, 63, 0, 255, 0, 0, 170, 191, 85, 127, 255, 0],
 'enhance_contrast_percentile': [5, 1, 1, 4, 0, 2, 5, 4, 0, 1, 5, 0],
 'gradient_percentile': [5, 4, 3, 3, 5, 4, 4, 4, 3, 4, 5, 5],
 'mean_percentile': [1, 1, 1, 2, 1, 1, 2, 1, 0, 2, 2, 1],
 'pop_percentile': [2, 3, 2, 2, 3, 4, 4, 2, 2, 3, 3, 2],
 'subtract_mean_percentile': [130, 128, 128, 129, 127, 128, 129, 129, 128, 128, 129, 127],
 'threshold_percentile': [255, 255, 0, 255, 0, 255, 255, 255, 255, 255, 255, 0],
 'sum_percentile': [2, 5, 3, 4, 3, 7, 10, 3, 1, 6, 7, 3],
 'percentile': [2, 2, 2, 3, 1, 2, 2, 3, 1, 2, 3, 3],
 'mean_bilateral': [5, 1, 1, 3, 0, 1, 3, 3, 0, 2, 4, 0],
 'pop_bilateral': [1, 3, 2, 2, 2, 4, 4, 3, 2, 3, 3, 1],
 'sum_bilateral': [5, 5, 3, 7, 1, 7, 14, 11, 1, 6, 12, 0],
 'otsu': [2, 2, 2, 1, 2, 2, 2, 3, 1, 3, 3, 3],
 'majority': [0, 2, 4, 1, 0, 2, 1, 4, 0, 1, 0, 0]}

@pytest.mark.parametrize("name", EXPECTED)
@pytest.mark.parametrize("workers", [1, 4])
def test_public_rank(name, workers):
    image, footprint = rank_fixture()
    expected = np.asarray(EXPECTED[name]).reshape((*image.shape, 6) if name=="windowed_histogram" else image.shape)
    kwargs = rank_args(name)
    previous = slimcv.get_num_threads()
    try:
        slimcv.set_num_threads(workers)
        actual = getattr(rank, name)(image, footprint, **kwargs)
    finally:
        slimcv.set_num_threads(previous)
    assert actual.dtype == (np.float64 if name in ("entropy","windowed_histogram") else np.uint8)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
    if reference is not None:
        np.testing.assert_allclose(actual,getattr(reference,name)(image,footprint,**kwargs),rtol=1e-14,atol=1e-15)


@pytest.mark.parametrize("ndim,name", [
    (ndim, name) for ndim in (3, 4) for name in EXPECTED
    if ndim == 4 or name.endswith(("percentile", "_bilateral")) or name == "windowed_histogram"
])
def test_extended_admission_preserves_singleton_axes(ndim, name):
    image, footprint = rank_fixture()
    leading = (1,) * (ndim - 2)
    image = image.reshape(leading + image.shape)
    footprint = footprint.reshape(leading + footprint.shape)
    shape = image.shape + ((6,) if name == "windowed_histogram" else ())
    actual = getattr(rank, name)(image, footprint, **rank_args(name))
    np.testing.assert_allclose(actual, np.asarray(EXPECTED[name]).reshape(shape), rtol=1e-14, atol=1e-15)


def test_native_rank_namespaces():
    assert set(rank.__all__) == set(EXPECTED)
    assert len(generic.__all__) == 19 and len(bilateral.__all__) == 3
    for path, module in (("filters",slimcv.filters),("filters.rank",rank),
                         ("filters.rank.generic",generic),("filters.rank.bilateral",bilateral)):
        assert importlib.import_module("slimcv."+path) is module
        assert module.__file__ is None
    for module in (generic, bilateral):
        for name in module.__all__:
            assert getattr(module,name) is getattr(rank,name)
    for name in slimcv.filters.__all__:
        assert getattr(slimcv,name) is getattr(slimcv.filters,name)


def inputs(ndim,kind,dtype=np.uint8):
    shape=(5,7) if ndim==2 else (3,4,5)
    image=(np.arange(int(np.prod(shape)))%23).astype(dtype).reshape(shape)
    fp=np.ones((3,)*ndim,np.uint8);options={};owners=[]
    if kind=='view':options['out']=image.view();owners=[image]
    elif kind=='offset':
        owner=(np.arange(image.size+1)%23).astype(dtype)
        image=owner[:-1].reshape(shape);options['out']=owner[1:].reshape(shape);owners=[owner]
    elif kind=='mask':
        mask=(np.arange(image.size).reshape(shape)%3!=0).astype(np.uint8)
        options.update(mask=mask,out=mask.view());owners=[image,mask]
    return image,fp,options,owners


@pytest.mark.parametrize("name", ["gradient","median","modal"])
@pytest.mark.parametrize("kind", ["view","offset","mask"])
@pytest.mark.parametrize("ndim", [2,3])
@pytest.mark.parametrize("dtype", [np.uint8,np.uint16])
def test_alias_storage(name, kind, ndim, dtype):
    from hashlib import sha256
    image, fp, opts, owners = inputs(ndim,kind,dtype)
    actual = getattr(rank,name)(image,fp,**opts)
    assert np.shares_memory(actual,opts["out"])
    key = name,kind,ndim,np.dtype(dtype).name
    assert sha256(actual.tobytes()+b"".join(a.tobytes() for a in owners)).hexdigest()[:24] == ALIAS_DIGESTS[key]
    if reference is not None:
        other, other_fp, other_opts, other_owners = inputs(ndim,kind,dtype)
        expected = getattr(reference,name)(other,other_fp,**other_opts)
        np.testing.assert_array_equal(actual,expected)
        for owner, original in zip(owners,other_owners):
            np.testing.assert_array_equal(owner,original)


ALIAS_DIGESTS = {('gradient', 'mask', 2, 'uint16'): '2b5bb5afdd059ddc7b152326',
 ('gradient', 'mask', 2, 'uint8'): 'ab1d9f46c13dbfdd73273c54',
 ('gradient', 'mask', 3, 'uint16'): 'c7e065c897a62cc5ad482c85',
 ('gradient', 'mask', 3, 'uint8'): 'a0299860c9643c80add959cd',
 ('gradient', 'offset', 2, 'uint16'): 'e3c00afcfba2ed61991f40cb',
 ('gradient', 'offset', 2, 'uint8'): 'da9aba8f852d7e272b18c973',
 ('gradient', 'offset', 3, 'uint16'): '1f3756211df8664bd5faefde',
 ('gradient', 'offset', 3, 'uint8'): 'e448524716c07fa09e66e528',
 ('gradient', 'view', 2, 'uint16'): '49477ec0c6563946464c8466',
 ('gradient', 'view', 2, 'uint8'): '2ad85dac8f35120c1d47d96e',
 ('gradient', 'view', 3, 'uint16'): '8f8014d58f4c06a466c47691',
 ('gradient', 'view', 3, 'uint8'): 'becf75c55230feddfe40340a',
 ('median', 'mask', 2, 'uint16'): '7df261fb9ea86057d55fc6d0',
 ('median', 'mask', 2, 'uint8'): 'b1ffcaf96f3f6c1d652bc0b3',
 ('median', 'mask', 3, 'uint16'): '3cb443d0296c42396bcb6651',
 ('median', 'mask', 3, 'uint8'): '75da6cc365e9e3dc84880ae1',
 ('median', 'offset', 2, 'uint16'): 'ae23e788adb3675a6b1f8c9f',
 ('median', 'offset', 2, 'uint8'): 'a0873e35281939a854171028',
 ('median', 'offset', 3, 'uint16'): 'bb84fe214b2f0ab87886cd9f',
 ('median', 'offset', 3, 'uint8'): '6f7e4caa34fe988a44e7cceb',
 ('median', 'view', 2, 'uint16'): 'cf8b7749fd7f982039238b6b',
 ('median', 'view', 2, 'uint8'): 'ca6984ebf6c6b302e4fe3256',
 ('median', 'view', 3, 'uint16'): '2e64ad0a2b83f31a0297d75a',
 ('median', 'view', 3, 'uint8'): '3c90798c40761bbc9fffddaa',
 ('modal', 'mask', 2, 'uint16'): '5c820fb405742594b3024a92',
 ('modal', 'mask', 2, 'uint8'): 'cd8cc6509e4fb42ec8f0411f',
 ('modal', 'mask', 3, 'uint16'): '1d2ddc94bd1f8b90b91ff9d4',
 ('modal', 'mask', 3, 'uint8'): '26716a8349887918982be0fd',
 ('modal', 'offset', 2, 'uint16'): '40ed361e76161841a89faefb',
 ('modal', 'offset', 2, 'uint8'): 'dbc9292660d36b79b1e76bf1',
 ('modal', 'offset', 3, 'uint16'): 'dc57b6ebd3ea61d48f0851ac',
 ('modal', 'offset', 3, 'uint8'): 'e076f0f67f8f4f363fc79c28',
 ('modal', 'view', 2, 'uint16'): 'da4e007d34cd1a6fdd2a4023',
 ('modal', 'view', 2, 'uint8'): '873c55788697f0341d106176',
 ('modal', 'view', 3, 'uint16'): '53f66660c787cd0629fd5feb',
 ('modal', 'view', 3, 'uint8'): '1cf14c25969d424322c6d8f3'}


@pytest.mark.parametrize("name",["gradient","median","modal","entropy"])
@pytest.mark.parametrize("kind",["short-mask","short-out","zero-depth"])
def test_unsafe_alias_extents(name,kind):
    image=np.arange(35,dtype=np.uint8).reshape(5,7)
    before=image.copy()
    footprint=np.ones((3,3),dtype=np.uint8)
    if kind=="short-out":
        options={"out":image[:1]}
    elif kind=="short-mask":
        options={"out":image.view(),"mask":np.ones((1,1),dtype=np.uint8)}
    else:
        options={"out":np.empty((5,7,0),dtype=np.uint8)}
    with pytest.raises(ValueError):
        getattr(rank,name)(image,footprint,**options)
    np.testing.assert_array_equal(image,before)
