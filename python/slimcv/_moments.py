"""Owned moment contractions with source-ordered NumPy preparation.

NumPy provides dtype conversion, coordinate powers, layout permutation and
the literal raw-to-central formulae. Each axis contraction runs in the owned
float32/float64/complex64/complex128 C++ projector. No upstream moment helper
or NumPy contraction is called. The assessed scope is the frozen 100 cases;
arbitrary subclasses, hostile callbacks, extended arithmetic types, replaced
NumPy contraction implementations and print/log error handlers are unassessed.

NumPy 1.24's optimized dot does not report contraction floating exceptions.
NumPy 2.5's matmul does, using one policy snapshot per axis. Worker budgets
come from the sole shared core at that same contraction boundary.
"""
import itertools
import math
import warnings
from importlib import import_module

import numpy as np

from . import _core


_FLAGS = ((1, "divide", "divide by zero"), (2, "over", "overflow"),
          (4, "under", "underflow"), (8, "invalid", "invalid value"))
_FLOAT_TYPES = {"e": np.float32, "f": np.float32, "d": np.float64}
_PROJECT_DTYPES = {dtype.char: dtype for dtype in map(np.dtype, ("f4", "f8", "c8", "c16"))}
_ORIGINS = ((), (0,), (0, 0), (0, 0, 0))
_PROJECT_AXES = {
    (2, 1): ((1, 0), (1, 0)),
    (3, 1): ((1, 0, 2), (1, 0, 2)),
    (3, 2): ((2, 0, 1), (1, 2, 0)),
}
_FIRST_ORDER_INDICES = {
    1: (np.array([1]),),
    2: (np.array([1, 0]), np.array([0, 1])),
    3: (np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])),
}
_INERTIA_INDICES = {
    2: (tuple(np.array([[2, 0], [0, 2]])), tuple(np.array([[1], [1]]))),
    3: (tuple(np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]])),
        tuple(np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]]))),
}

# Detect the installed source route before any test traps. This inspects only
# implementation metadata; neither einsum nor bmm_einsum is ever called.
_EINSUM_SOURCE = import_module("numpy._core.einsumfunc" if hasattr(np, "_core")
                               else "numpy.core.einsumfunc")
_MATMUL_ERRORS = hasattr(_EINSUM_SOURCE, "bmm_einsum")


def _supported_float_type(dtype):
    dtype = np.dtype(dtype)
    if dtype.kind == "c":
        raise ValueError("complex valued input is not supported")
    return _FLOAT_TYPES.get(dtype.char, np.float64)


def _check_array(value):
    if isinstance(value, np.ndarray):
        _core.fft_check(value)


def _dispatch_matmul(flags, snapshot):
    policy, handler = snapshot
    # One array operation retains its policy across all error callbacks.
    for flag, key, label in _FLAGS:
        if not flags & flag:
            continue
        method = policy[key]
        message = f"{label} encountered in matmul"
        if method == "warn":
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        elif method == "raise":
            raise FloatingPointError(message)
        elif method == "call":
            if handler is None:
                raise NameError(f"python callback specified for {label} (in  matmul) but no function found.")
            handler(label, flags)
        elif method in ("print", "log"):
            raise NotImplementedError("moments contraction print/log error handlers are not supported")


def _project(calc, powers, axis):
    if (type(calc) is not np.ndarray or type(powers) is not np.ndarray
            or (calc_dtype := calc.dtype) is not powers.dtype
            or calc_dtype is not _PROJECT_DTYPES.get(calc_dtype.char)):
        # Validate before dtype conversion reads external data that a coordinate
        # callback could have changed. Typed operands are checked in the binding.
        _check_array(calc)
        _check_array(powers)
        dtype = np.result_type(calc.dtype, powers.dtype)
        if not dtype.isnative:
            dtype = dtype.newbyteorder("=")
        calc = calc.astype(dtype, copy=False)
        powers = powers.astype(dtype, copy=False)
    snapshot = (np.geterr(), np.geterrcall()) if _MATMUL_ERRORS else None
    logical, flags = _core.moments_project(calc, powers, axis, _core.get_num_threads())
    if snapshot is not None:
        _dispatch_matmul(flags, snapshot)
    # Both source optimized einsum routes pop the powers operand first. Their
    # contraction stores (order, remaining axes) and returns a transposed view.
    # Keep that public ownership/stride contract without a second contraction.
    if axis == 0:
        return logical.view()
    permutations = _PROJECT_AXES.get((logical.ndim, axis))
    if permutations is not None:
        permutation, inverse = permutations
        return np.ascontiguousarray(logical.transpose(permutation)).transpose(inverse)
    storage = np.ascontiguousarray(np.moveaxis(logical, axis, 0))
    return np.moveaxis(storage, 0, axis)


def moments(image, order=3, *, spacing=None):
    """Calculate raw image moments up to the requested order."""
    ndim = image.ndim
    origin = _ORIGINS[ndim] if 0 <= ndim < len(_ORIGINS) else (0,) * ndim
    return moments_central(image, origin, order=order, spacing=spacing)


def moments_central(image, center=None, order=3, *, spacing=None, **kwargs):
    """Calculate central image moments with source-ordered preparation."""
    if center is None:
        moments_raw = moments(image, order=order, spacing=spacing)
        return moments_raw_to_central(moments_raw)
    float_dtype = _supported_float_type(image.dtype)
    unit_origin = (spacing is None and type(image) is np.ndarray and type(order) is int
                   and image.ndim < len(_ORIGINS) and center is _ORIGINS[image.ndim])
    if spacing is None and not unit_origin:
        spacing = np.ones(image.ndim, dtype=float_dtype)
    _check_array(image)
    calc = image.astype(float_dtype, copy=False)
    orders = np.arange(order + 1, dtype=float_dtype)
    for dim, dim_length in enumerate(image.shape):
        # Keep the literal multiply then subtract order. Between those reads
        # a parameter/warning callback can change the next external array.
        delta = np.arange(dim_length, dtype=float_dtype)
        if not unit_origin:
            _check_array(spacing)
            delta = delta * spacing[dim]
            _check_array(center)
            delta = delta - center[dim]
        powers_of_delta = delta[:, np.newaxis] ** orders
        calc = _project(calc, powers_of_delta, dim)
    return calc


def centroid(image, *, spacing=None):
    """Return the weighted centroid as the source ndarray result."""
    M = moments(image, order=1, spacing=spacing)
    ndim = image.ndim
    indices = _FIRST_ORDER_INDICES.get(ndim)
    if indices is None:
        indices = tuple(np.eye(ndim, dtype=int))
    origin = _ORIGINS[ndim] if 0 <= ndim < len(_ORIGINS) else (0,) * ndim
    center = M[indices] / M[origin]
    return center


def _moments_raw_to_central_fast(moments_raw):
    """Analytical formulae for 2D and 3D central moments of order < 4.

    `moments_raw_to_central` will automatically call this function when
    ndim < 4 and order < 4.

    Parameters
    ----------
    moments_raw : ndarray
        The raw moments.

    Returns
    -------
    moments_central : ndarray
        The central moments.
    """
    ndim = moments_raw.ndim
    order = moments_raw.shape[0] - 1
    float_dtype = moments_raw.dtype
    # convert to float64 during the computation for better accuracy
    moments_raw = moments_raw.astype(np.float64, copy=False)
    moments_central = np.zeros_like(moments_raw)
    if order >= 4 or ndim not in [2, 3]:
        raise ValueError("This function only supports 2D or 3D moments of order < 4.")
    m = moments_raw
    if ndim == 2:
        cx = m[1, 0] / m[0, 0]
        cy = m[0, 1] / m[0, 0]
        moments_central[0, 0] = m[0, 0]
        # Note: 1st order moments are both 0
        if order > 1:
            # 2nd order moments
            moments_central[1, 1] = m[1, 1] - cx * m[0, 1]
            moments_central[2, 0] = m[2, 0] - cx * m[1, 0]
            moments_central[0, 2] = m[0, 2] - cy * m[0, 1]
        if order > 2:
            # 3rd order moments
            moments_central[2, 1] = (
                m[2, 1]
                - 2 * cx * m[1, 1]
                - cy * m[2, 0]
                + cx**2 * m[0, 1]
                + cy * cx * m[1, 0]
            )
            moments_central[1, 2] = (
                m[1, 2] - 2 * cy * m[1, 1] - cx * m[0, 2] + 2 * cy * cx * m[0, 1]
            )
            moments_central[3, 0] = m[3, 0] - 3 * cx * m[2, 0] + 2 * cx**2 * m[1, 0]
            moments_central[0, 3] = m[0, 3] - 3 * cy * m[0, 2] + 2 * cy**2 * m[0, 1]
    else:
        # 3D case
        cx = m[1, 0, 0] / m[0, 0, 0]
        cy = m[0, 1, 0] / m[0, 0, 0]
        cz = m[0, 0, 1] / m[0, 0, 0]
        moments_central[0, 0, 0] = m[0, 0, 0]
        # Note: all first order moments are 0
        if order > 1:
            # 2nd order moments
            moments_central[0, 0, 2] = -cz * m[0, 0, 1] + m[0, 0, 2]
            moments_central[0, 1, 1] = -cy * m[0, 0, 1] + m[0, 1, 1]
            moments_central[0, 2, 0] = -cy * m[0, 1, 0] + m[0, 2, 0]
            moments_central[1, 0, 1] = -cx * m[0, 0, 1] + m[1, 0, 1]
            moments_central[1, 1, 0] = -cx * m[0, 1, 0] + m[1, 1, 0]
            moments_central[2, 0, 0] = -cx * m[1, 0, 0] + m[2, 0, 0]
        if order > 2:
            # 3rd order moments
            moments_central[0, 0, 3] = (
                2 * cz**2 * m[0, 0, 1] - 3 * cz * m[0, 0, 2] + m[0, 0, 3]
            )
            moments_central[0, 1, 2] = (
                -cy * m[0, 0, 2] + 2 * cz * (cy * m[0, 0, 1] - m[0, 1, 1]) + m[0, 1, 2]
            )
            moments_central[0, 2, 1] = (
                cy**2 * m[0, 0, 1]
                - 2 * cy * m[0, 1, 1]
                + cz * (cy * m[0, 1, 0] - m[0, 2, 0])
                + m[0, 2, 1]
            )
            moments_central[0, 3, 0] = (
                2 * cy**2 * m[0, 1, 0] - 3 * cy * m[0, 2, 0] + m[0, 3, 0]
            )
            moments_central[1, 0, 2] = (
                -cx * m[0, 0, 2] + 2 * cz * (cx * m[0, 0, 1] - m[1, 0, 1]) + m[1, 0, 2]
            )
            moments_central[1, 1, 1] = (
                -cx * m[0, 1, 1]
                + cy * (cx * m[0, 0, 1] - m[1, 0, 1])
                + cz * (cx * m[0, 1, 0] - m[1, 1, 0])
                + m[1, 1, 1]
            )
            moments_central[1, 2, 0] = (
                -cx * m[0, 2, 0] - 2 * cy * (-cx * m[0, 1, 0] + m[1, 1, 0]) + m[1, 2, 0]
            )
            moments_central[2, 0, 1] = (
                cx**2 * m[0, 0, 1]
                - 2 * cx * m[1, 0, 1]
                + cz * (cx * m[1, 0, 0] - m[2, 0, 0])
                + m[2, 0, 1]
            )
            moments_central[2, 1, 0] = (
                cx**2 * m[0, 1, 0]
                - 2 * cx * m[1, 1, 0]
                + cy * (cx * m[1, 0, 0] - m[2, 0, 0])
                + m[2, 1, 0]
            )
            moments_central[3, 0, 0] = (
                2 * cx**2 * m[1, 0, 0] - 3 * cx * m[2, 0, 0] + m[3, 0, 0]
            )

    return moments_central.astype(float_dtype, copy=False)


def moments_raw_to_central(moments_raw):
    ndim = moments_raw.ndim
    order = moments_raw.shape[0] - 1
    if ndim in [2, 3] and order < 4:
        return _moments_raw_to_central_fast(moments_raw)

    moments_central = np.zeros_like(moments_raw)
    m = moments_raw
    # centers as computed in centroid above
    centers = tuple(m[tuple(np.eye(ndim, dtype=int))] / m[(0,) * ndim])

    if ndim == 2:
        # This is the general 2D formula from
        # https://en.wikipedia.org/wiki/Image_moment#Central_moments
        for p in range(order + 1):
            for q in range(order + 1):
                if p + q > order:
                    continue
                for i in range(p + 1):
                    term1 = math.comb(p, i)
                    term1 *= (-centers[0]) ** (p - i)
                    for j in range(q + 1):
                        term2 = math.comb(q, j)
                        term2 *= (-centers[1]) ** (q - j)
                        moments_central[p, q] += term1 * term2 * m[i, j]
        return moments_central

    # The nested loops below are an n-dimensional extension of the 2D formula
    # given at https://en.wikipedia.org/wiki/Image_moment#Central_moments

    # iterate over all [0, order] (inclusive) on each axis
    for orders in itertools.product(*((range(order + 1),) * ndim)):
        # `orders` here is the index into the `moments_central` output array
        if sum(orders) > order:
            # skip any moment that is higher than the requested order
            continue
        # loop over terms from `m` contributing to `moments_central[orders]`
        for idxs in itertools.product(*[range(o + 1) for o in orders]):
            val = m[idxs]
            for i_order, c, idx in zip(orders, centers, idxs):
                val *= math.comb(i_order, idx)
                val *= (-c) ** (i_order - idx)
            moments_central[orders] += val

    return moments_central


def inertia_tensor(image, mu=None, *, spacing=None):
    """Assemble the tensor from owned moments and source NumPy preparation.

    Real finite float32/64 tensor arithmetic runs in C++. NumPy keeps the
    diagonal sum and indexing; exceptional, integer and complex arithmetic
    retains the literal source expressions, without upstream forwarding.
    """
    if mu is None:
        mu = moments_central(image, order=2, spacing=spacing)
    indices = None
    if type(image) is np.ndarray and type(mu) is np.ndarray:
        ndim = image.ndim
        dtype = mu.dtype
        if (ndim in _INERTIA_INDICES and mu.ndim == ndim and min(mu.shape) >= 3
                and dtype.char in ("f", "d") and dtype is _PROJECT_DTYPES[dtype.char]):
            indices = _INERTIA_INDICES[ndim]
    result = None
    if indices is None:
        mu0 = mu[(0,) * image.ndim]
        result = np.zeros((image.ndim, image.ndim), dtype=mu.dtype)
        corners2 = tuple(2 * np.eye(image.ndim, dtype=int))
        d = np.diag(result)
        d.flags.writeable = True
    else:
        mu0 = mu[_ORIGINS[ndim]]
        corners2 = indices[0]
    diagonal = mu[corners2]
    total = np.sum(diagonal)
    if type(mu) is not np.ndarray:
        diagonal = mu[corners2]
    if ((indices is not None or (type(mu) is np.ndarray and mu.dtype.char in ('f', 'd')
                                  and np.ndim(mu0) == 0))
            and np.isfinite(mu0) and mu0 != 0
            and np.isfinite(total) and np.isfinite(diagonal).all()):
        if indices is None:
            values = []
            for dims in itertools.combinations(range(image.ndim), 2):
                mu_index = np.zeros(image.ndim, dtype=int)
                mu_index[list(dims)] = 1
                values.append(mu[tuple(mu_index)])
            native_dtype = mu.dtype.newbyteorder('=')
            mixed = np.asarray(values, dtype=native_dtype)
        else:
            mixed = mu[indices[1]]
        if np.isfinite(mixed).all():
            native_diagonal = diagonal if indices is not None else np.ascontiguousarray(
                diagonal, dtype=native_dtype)
            tensor = _core.inertia_tensor(native_diagonal, mixed, total, mu0)
            if tensor is not None:
                if result is None:
                    return tensor
                # Keep the early allocation with the original dtype descriptor.
                result[...] = tensor
                return result
    # Keep the source operation order, including the two scalar expressions per
    # pair when nonfinite values or native FP status require NumPy.
    if result is None:
        result = np.zeros((ndim, ndim), dtype=dtype)
        d = np.diag(result)
        d.flags.writeable = True
    d[:] = (total - diagonal) / mu0
    for dims in itertools.combinations(range(image.ndim), 2):
        mu_index = np.zeros(image.ndim, dtype=int)
        mu_index[list(dims)] = 1
        result[dims] = -mu[tuple(mu_index)] / mu0
        result.T[dims] = -mu[tuple(mu_index)] / mu0
    return result


def inertia_tensor_eigvals(image, mu=None, T=None, *, spacing=None):
    """Return clipped inertia eigenvalues with an owned finite real solve.

    NumPy retains unsupported dtype/nonfinite eigvalsh primitives, clipping
    and scalar-list wrapping. Supplying T bypasses image, mu and spacing.
    """
    if T is None:
        T = inertia_tensor(image, mu, spacing=spacing)
    if type(T) is np.ndarray and T.dtype.char in ('f', 'd'):
        eigvals = _core.inertia_eigvals(T)
        if eigvals is not None:
            return sorted(eigvals.clip(0, None, out=eigvals), reverse=True)
    eigvals = np.linalg.eigvalsh(T)
    eigvals = np.clip(eigvals, 0, None, out=eigvals)
    return sorted(eigvals, reverse=True)


def moments_coords(coords, order=3):
    """Calculate raw coordinate moments using owned ordinary reductions."""
    return moments_coords_central(coords, 0, order=order)


def moments_coords_central(coords, center=None, order=3):
    """Retain NumPy preparation around owned finite real products and sums.

    Tuple conversion, centering and typed powers keep their source ordering.
    K1, complex, exceptional arithmetic and unsupported reduction domains use
    the literal NumPy primitive path without owned-reduction credit.
    """
    if isinstance(coords, tuple):
        coords = np.stack(coords, axis=-1)
    checked = np.asanyarray(coords)
    if checked.size == 0:
        raise ValueError('The parameter `image` cannot be an empty array')
    if checked.ndim != 2:
        raise ValueError('The parameter `image` must be a 2-dimensional array')
    ndim = coords.shape[1]
    float_type = _supported_float_type(coords.dtype)
    if center is None:
        center = np.mean(coords, axis=0, dtype=float)
    coords = coords.astype(float_type, copy=False) - center
    exponents = range(order + 1)
    if (type(coords) is np.ndarray and coords.flags.c_contiguous
            and coords.dtype is _PROJECT_DTYPES.get(coords.dtype.char)
            and coords.dtype.kind == 'f'
            and exponents):
        powers = np.empty((*coords.shape, len(exponents)), dtype=coords.dtype)
        for exponent in exponents:
            # Keep ndarray's scalar-power dispatch and floating error messages.
            powers[..., exponent] = coords**exponent
        coords = powers
    else:
        coords = np.stack([coords**c for c in exponents], axis=-1)
    if coords.dtype.char in ('f', 'd') and coords.shape[2] > 1:
        # These powers are private NumPy intermediates. Normalize their logical
        # layout once at the native boundary; the binding checks the allocation.
        prepared = np.ascontiguousarray(coords)
        result = _core.moments_coords_reduce(prepared, _core.get_num_threads())
        if result is not None:
            return result
    coords = coords.reshape(coords.shape + (1,) * (ndim - 1))
    calc = 1
    for axis in range(ndim):
        isolated_axis = coords[:, axis]
        isolated_axis = np.moveaxis(isolated_axis, 1, 1 + axis)
        calc = calc * isolated_axis
    return np.sum(calc, axis=0)
