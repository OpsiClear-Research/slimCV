"""Sato ridge responses on two- and three-dimensional real images."""
import numpy as np
import pytest
import slimcv as xx

try:
    from skimage.filters import sato as reference
except ModuleNotFoundError:
    reference = None


@pytest.mark.parametrize("dtype",[np.uint8,np.int16,np.float16,np.float32,np.float64])
@pytest.mark.parametrize("ndim",[2,3])
@pytest.mark.parametrize("black",[False,True])
@pytest.mark.parametrize("mode",["constant","reflect","nearest","wrap","mirror"])
def test_sato_ridge(dtype,ndim,black,mode):
    grid = np.indices((7,)*ndim)
    image = (grid[0]-3)**2 + 2*(grid[1]-2)**2
    if ndim==3:
        image += (grid[2]-4)**2
    image = image.astype(dtype)
    options = dict(sigmas=[.7,1.2],mode=mode,black_ridges=black)
    actual = xx.sato(image,**options)
    assert actual.shape==image.shape
    assert actual.dtype==(np.float32 if dtype in (np.float16,np.float32) else np.float64)
    assert np.all(actual>=0)
    parts = [xx.sato(image, sigmas=[s],mode=mode,black_ridges=black) for s in options["sigmas"]]
    np.testing.assert_array_equal(actual,np.maximum(*parts))
    if reference is not None:
        np.testing.assert_allclose(actual,reference(image,**options),rtol=4e-6,atol=2e-7)


# Complete public outputs on an asymmetric float32 image (scikit-image 0.26).
REFERENCE_VALUES = {'sato': [[1.21990871429, 1.54708361626, 1.07743918896, 1.13631737232, 1.95900928974],
          [1.09988462925, 1.39441275597, 1.78682804108, 2.85840678215, 1.09290993214],
          [1.83120250702, 1.02222883701, 2.26828503609, 1.2511600256, 0.0],
          [2.67629384995, 2.18331718445, 1.41762816906, 0.55374467373, 0.85793632269]]}

@pytest.mark.parametrize('name', REFERENCE_VALUES)
def test_standalone_numerical_values(name):
    image = np.array([[1, 4, 17, 21, 0], [2, 19, 7, 6, 11], [3, 22, 4, 13, 18], [20, 1, 16, 18, 5]], dtype=np.float32)
    kwargs = {'sigmas': [.7,1.2]}
    actual = getattr(xx.filters, name)(image, **kwargs)
    np.testing.assert_allclose(actual, REFERENCE_VALUES[name], rtol=3e-6, atol=2e-7)
