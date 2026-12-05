"""Explicit fallback policy. Native coverage is deliberately distinct from API availability."""
import functools
import importlib
import inspect
import sys
import warnings

import numpy as np

_NATIVE_DTYPES = frozenset((np.dtype(np.uint8), np.dtype(np.float32), np.dtype(np.float64)))
_FALLBACK_MODULES = {}

_fallback_enabled = True


class FallbackWarning(RuntimeWarning):
    """A call executed in original scikit-image rather than native C++."""


def set_fallback_enabled(enabled):
    """Globally enable/disable upstream fallback (default enabled). Returns previous value."""
    global _fallback_enabled
    previous = _fallback_enabled
    _fallback_enabled = bool(enabled)
    return previous


def _import_skimage_module(module):
    loaded = sys.modules.get(f"skimage.{module}")
    if loaded is not None:
        return loaded
    cached = _FALLBACK_MODULES.get(module)
    if cached is not None:
        return cached
    loaded = importlib.import_module(f"skimage.{module}")
    _FALLBACK_MODULES[module] = loaded
    return loaded


def fallback(module, name, *args, **kwargs):
    path = f"skimage.{module}.{name}"
    if not _fallback_enabled:
        raise NotImplementedError(f"{path}: this call is outside native coverage; fallback is disabled")
    warnings.warn(f"{path} executed by scikit-image fallback", FallbackWarning, stacklevel=3)
    try:
        target = _import_skimage_module(module)
    except ModuleNotFoundError as error:
        raise ImportError("Install scikit-image==0.26.0 for compatibility fallback") from error
    return getattr(target, name)(*args, **kwargs)


@functools.lru_cache(maxsize=1)
def _native_aliases():
    """Map pinned upstream function identities to their native public wrappers."""
    from ._registry import native_functions
    aliases = {}
    for api in native_functions():
        module, name = api.rsplit('.', 1)
        native_namespace = importlib.import_module(f'{__package__}.{module}')
        original_namespace = _import_skimage_module(module)
        original = getattr(original_namespace, name, None)
        native = vars(native_namespace).get(name)
        if original is not None and native is not None:
            aliases.setdefault(original, {})[name] = native
    return aliases


def module_attribute(module, name):
    if name.startswith("_"):
        raise AttributeError(name)
    original = getattr(_import_skimage_module(module), name)
    # Public submodules use the same policy-aware namespace as nested imports.
    # Classes and constants retain their original identity. Functions
    # are wrapped so strict mode cannot silently execute an upstream algorithm.
    if inspect.ismodule(original) and original.__name__.startswith('skimage.'):
        relative = original.__name__.split('.', 1)[1]
        if not any(part.startswith('_') for part in relative.split('.')):
            target = f'{__package__}.{relative}'
            try:
                return importlib.import_module(target)
            except ModuleNotFoundError as error:
                if error.name is None or not (target == error.name or target.startswith(error.name + '.')):
                    raise
    if inspect.isfunction(original):
        resolved = None
        if '.' in module:
            aliases = _native_aliases().get(original)
            if aliases:
                resolved = aliases.get(name, next(iter(aliases.values())))
        if resolved is None:
            @functools.wraps(original)
            def call(*args, **kwargs):
                return fallback(module, name, *args, **kwargs)
            resolved = call
        target_module = sys.modules.get(f"{__package__}.{module}")
        if target_module is not None and name not in vars(target_module):
            setattr(target_module, name, resolved)
        return resolved
    if not _fallback_enabled:
        raise NotImplementedError(f"skimage.{module}.{name} is upstream-only")
    warnings.warn(f"skimage.{module}.{name} uses an upstream object", FallbackWarning, stacklevel=2)
    return original


def native_image(image, rgb=False):
    return (type(image) is np.ndarray and image.dtype in _NATIVE_DTYPES
            and image.ndim == (3 if rgb else 2) and image.size > 0
            and (not rgb or image.shape[-1] == 3))


def native_array(image):
    return type(image) is np.ndarray and image.dtype in _NATIVE_DTYPES and image.size > 0


def retain_dtype_metadata(result, image):
    """Retain tags only when upstream keeps the same numerical dtype."""
    if image.dtype.metadata is not None and result.dtype == image.dtype:
        return result.view(image.dtype)
    return result
