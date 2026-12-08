"""Native C++ image processing kernels with thin nanobind API bindings."""
import sys as _sys

from . import _core
from ._core import get_num_threads, has_avx2, set_num_threads

_NATIVE_SUBMODULES = (
    'color', 'data', 'draw', 'exposure', 'feature', 'filters', 'future', 'graph',
    'io', 'measure', 'metrics', 'morphology', 'registration', 'restoration',
    'segmentation', 'transform', 'util',
)
for _subname in _NATIVE_SUBMODULES:
    _submod = getattr(_core, _subname)
    globals()[_subname] = _submod
    _sys.modules[f'{__name__}.{_subname}'] = _submod

_sys.modules[f'{__name__}.filters.rank'] = _core.filters.rank
_sys.modules[f'{__name__}.filters.rank.generic'] = _core.filters.rank.generic
_sys.modules[f'{__name__}.filters.rank.bilateral'] = _core.filters.rank.bilateral

globals().update({
    _name: getattr(_mod, _name)
    for _mod in (_core.filters, _core.color, _core.util)
    for _name in _mod.__all__
})

__version__ = "0.1.0"
__all__ = (
    list(_core.filters.__all__)
    + list(_core.color.__all__)
    + list(_core.util.__all__)
    + ['set_num_threads', 'get_num_threads', 'has_avx2', '__version__']
    + list(_NATIVE_SUBMODULES)
)
