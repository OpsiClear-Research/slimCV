"""Native C++ image processing kernels with thin nanobind API bindings."""
from importlib import import_module as _import_module
import sys as _sys

from ._core import set_num_threads, get_num_threads, has_avx2
from . import _core
from ._compat import set_fallback_enabled, FallbackWarning
from ._namespace import install as _install_namespaces
_install_namespaces()

_NATIVE_SUBMODULES = ('color', 'data', 'draw', 'exposure', 'feature', 'filters', 'graph', 'measure', 'metrics', 'morphology', 'registration', 'restoration', 'segmentation', 'transform', 'util')
for _subname in _NATIVE_SUBMODULES:
    _submod = getattr(_core, _subname)
    globals()[_subname] = _submod
    _sys.modules[f'{__name__}.{_subname}'] = _submod

_sys.modules[f'{__name__}.filters.rank'] = _core.filters.rank
_sys.modules[f'{__name__}.filters.rank.generic'] = _core.filters.rank.generic
_sys.modules[f'{__name__}.filters.rank.bilateral'] = _core.filters.rank.bilateral

from . import filters, color, util
# Export native convenience aliases from the same lists used by the modules.
# This prevents new native entries from becoming unresolved wildcard exports.
globals().update({name: getattr(module, name)
                  for module in (filters, color, util) for name in module.__all__})

__version__ = "0.1.0"
__all__ = list(filters.__all__) + list(color.__all__) + list(util.__all__) + [
    'set_num_threads', 'get_num_threads', 'has_avx2',
    'set_fallback_enabled', 'FallbackWarning', '__version__']

_COMPAT_MODULES = ()
__all__ += list(_NATIVE_SUBMODULES) + list(_COMPAT_MODULES)


def __getattr__(name):
    if name in _COMPAT_MODULES:
        module = _import_module(f'{__name__}.{name}')
        globals()[name] = module
        return module
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(set(globals()) | set(__all__))
