"""SciPy references for the corrected half-sample spline boundary (gh-24615)."""
from functools import cache

import numpy as np


@cache
def legacy_reflect():
    # Profile and warp tests can also run without SciPy or scikit-image.
    import scipy
    return np.lib.NumpyVersion(scipy.__version__) < '1.18.0'


def reflect_coefficients(image, order):
    """Filter one full symmetric period per axis, avoiding the aliased endpoint."""
    from scipy.ndimage import spline_filter1d
    dtype = np.result_type(image.dtype, np.float64)
    for axis, size in enumerate(image.shape):
        lines = np.moveaxis(image, axis, 0)
        period = np.concatenate((lines, lines[::-1]), dtype=dtype)
        spline_filter1d(period, order=order, axis=0, output=period, mode='grid-wrap')
        image = np.moveaxis(period[:size], 0, axis)
    return image


def map_coordinates(image, coords, *, order, mode, cval=0.0, prefilter=True, output=None):
    from scipy import ndimage
    # Unlike standalone spline_filter, map_coordinates prepads nearest.
    if prefilter and order > 1 and mode == 'reflect' and legacy_reflect():
        if output is None:
            output = image.dtype
        image = reflect_coefficients(image, order)
        prefilter = False
    return ndimage.map_coordinates(image, coords, order=order, mode=mode, cval=cval,
                                   prefilter=prefilter, output=output)
