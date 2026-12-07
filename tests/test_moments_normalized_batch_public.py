"""Normalization at ordinary and exceptional masses."""
import importlib.util
import numpy as np
import pytest
from slimcv import measure

KINDS=("accepted","zero-mass","negative-mass","large-mass","small-mass",
       "tiny-entry","huge-entry","nan-entry")
CASES=[dict(id=dtype+"-"+kind,dtype=dtype,kind=kind)for dtype in ("float32","float64")for kind in KINDS]


def fixture(spec,np):
    image=np.arange(1,17,dtype=spec["dtype"]).reshape(4,4).copy()
    image[0,0]=4;image[0,1]=image[1,0]=0
    kind=spec["kind"]
    if kind=="zero-mass":image[0,0]=0
    elif kind=="negative-mass":image[0,0]=-4
    elif kind=="large-mass":image[0,0]=1e7
    elif kind=="small-mass":image[0,0]=1e-7
    elif kind=="tiny-entry":image[3,3]=1e-13
    elif kind=="huge-entry":image[3,3]=1e13
    elif kind=="nan-entry":image[3,3]=np.nan
    assert type(image)is np.ndarray and image.flags.owndata and image.flags.c_contiguous
    return image


@pytest.mark.parametrize('spec', CASES, ids=[s['id'] for s in CASES])
def test_normalized_cells(spec):
    image = fixture(spec, np)
    with np.errstate(all='ignore'):
        actual = measure.moments_normalized(image)
        expected = np.zeros_like(image)
        for powers in np.ndindex(image.shape):
            degree = sum(powers)
            expected[powers] = (np.nan if degree < 2 else
                                (image[powers] / np.float64(1)) / image[0, 0]**(degree/2 + 1))
        np.testing.assert_equal(actual, expected)
        if importlib.util.find_spec('skimage'):
            from skimage.measure import moments_normalized
            np.testing.assert_equal(actual, moments_normalized(image))
