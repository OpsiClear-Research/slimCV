"""Owned ordinary unique counts and entropy with explicit type providers."""
import math
import numpy as np
from . import _core


def shannon_entropy(image, base=2):
    """Calculate Shannon entropy, retaining source base-validation ordering.

    Standard real images use native counts and entropy reduction. Large
    float32 and float64 inputs count up to 256 distinct symbols in a hash
    table and return counts in symbol order. Higher cardinalities and small
    floating inputs use radix sort. Unsigned 8-bit and signed or unsigned
    16-bit images count symbols directly in bounded tables.
    Unsupported unique types use NumPy unique. Scalar boxing and logarithmic
    base conversion retain the source NumPy/Python operations.
    """
    array = image if type(image) is np.ndarray else np.asanyarray(image)
    workers = _core.get_num_threads()
    counts = _core.shannon_counts(array, workers) if type(array) is np.ndarray else None
    if counts is None:
        _, counts = np.unique(image, return_counts=True)
    if base is not None and base <= 0:
        raise ValueError("`base` must be a positive number or `None`.")
    S = np.float64(_core.shannon_entropy_counts(counts, workers))
    if base is not None:
        S /= math.log(base)
    return S
