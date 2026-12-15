"""Native C++ image processing kernels with thin nanobind API bindings."""
import sys as _sys

if _sys.platform == "win32":
    import os as _os
    from contextlib import ExitStack as _ExitStack

    # CPython ignores PATH for extension dependencies. CUDA 13 moved NVRTC
    # from bin to bin/x64. Scope the toolkit search to loading the extension.
    with _ExitStack() as _dll_dirs:
        _cuda = _os.environ.get("CUDA_PATH")
        if _cuda and _os.path.isabs(_cuda):
            for _subdir in ("bin/x64", "bin"):
                _path = _os.path.join(_cuda, _subdir)
                if _os.path.isdir(_path):
                    _dll_dirs.enter_context(_os.add_dll_directory(_path))
        from . import _core
else:
    from . import _core
from ._core import (
    DeviceImage, Node, Pipeline, Plan, export_tuning, flush_tuning, get_num_threads,
    gpu_available, hardware_report, has_avx2, import_tuning, set_num_threads, set_tuning_path,
    tuning_report,
)

_NATIVE_SUBMODULES = (
    'calib3d', 'color', 'data', 'draw', 'exposure', 'feature', 'fft', 'filters', 'future', 'graph',
    'io', 'linalg', 'measure', 'metrics', 'morphology', 'optimize', 'registration',
    'restoration', 'segmentation', 'spatial', 'tracking', 'transform', 'util', 'vision3d',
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
    + ['DeviceImage', 'Node', 'Pipeline', 'Plan', 'gpu_available']
    + ['set_num_threads', 'get_num_threads', 'has_avx2', '__version__']
    + ['hardware_report', 'tuning_report', 'export_tuning', 'import_tuning', 'set_tuning_path', 'flush_tuning']
    + list(_NATIVE_SUBMODULES)
)
