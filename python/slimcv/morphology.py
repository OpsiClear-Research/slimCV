"""Native flat morphology; unsupported calls use the explicit fallback policy."""
from collections.abc import Sequence
from functools import lru_cache, wraps
from numbers import Integral, Real
import warnings
import numpy as np
from . import _core
from ._compat import fallback, module_attribute
from ._footprint_decomposition import footprint_rectangle, diamond, disk, ball
from ._footprint_util import mirror_footprint, pad_footprint
from ._footprint_shapes import ellipse, octagon, octahedron, star, footprint_from_sequence
from .measure import label
from . import _component_consumers as _consumers
from ._reconstruction import reconstruction
from ._h_extrema import h_maxima, h_minima
from ._local_extrema import local_maxima, local_minima
from ._max_tree import (max_tree, max_tree_local_maxima, area_opening, area_closing,
                        diameter_opening, diameter_closing)

# Public compatibility submodules are resolved by the policy-aware importer.
__path__ = []

__all__ = ['erosion','dilation','opening','closing','white_tophat','black_tophat',
           'binary_erosion','binary_dilation','binary_opening','binary_closing',
           'footprint_rectangle','diamond','disk','ball','mirror_footprint','pad_footprint','label',
           'remove_small_objects','remove_small_holes','max_tree','max_tree_local_maxima',
           'area_opening','area_closing','diameter_opening','diameter_closing','reconstruction','h_maxima','h_minima',
           'ellipse','octagon','octahedron','star','footprint_from_sequence','local_maxima','local_minima']
_DTYPES = frozenset(np.dtype(t) for t in ('bool','uint8','int8','uint16','int16','uint32',
                                    'int32','uint64','int64','float32','float64'))
_MODES = ('reflect','constant','nearest','mirror','wrap','max','min','ignore')
_OPS = {name: i for i, name in enumerate((
    'erosion','dilation','opening','closing','white_tophat','black_tophat',
    'binary_erosion','binary_dilation','binary_opening','binary_closing'))}
_MODE_MAP = {name: i for i, name in enumerate(_MODES)}
_BINARY_MODE_MAP = {name: i + 5 for i, name in enumerate(_MODES[5:])}
_FIRST_DILATION_OPS = frozenset(('dilation','closing','black_tophat','binary_dilation','binary_closing'))
_REMOVE_SMALL_OBJECTS_FAST = getattr(_core, 'components_remove_small_objects_fast', None)
_SEQUENCE_ERROR = ('All elements of footprint sequence must be a 2-tuple where the first '
                   'element of the tuple is an ndarray and the second is an integer '
                   'indicating the number of iterations.')


def __getattr__(name):
    return module_attribute('morphology',name)


@wraps(_consumers.remove_small_objects)
def remove_small_objects(*args,**kwargs):
    source=args[0] if args else kwargs.get('ar')
    out=kwargs.get('out')
    if source is not None and (type(source) is not np.ndarray or
                              out is not None and type(out) is not np.ndarray):
        return fallback('morphology','remove_small_objects',*args,**kwargs)
    if (type(source) is np.ndarray and out is None and len(args) <= 1
            and not (args and 'ar' in kwargs)
            and kwargs.keys() <= {'ar', 'connectivity', 'max_size', 'out'}):
        threshold = kwargs.get('max_size', 64)
        connectivity = kwargs.get('connectivity', 1)
        fast = _REMOVE_SMALL_OBJECTS_FAST
        if (fast is not None and type(threshold) is int and 0 <= threshold < 2**63
                and type(connectivity) is int and -2**31 <= connectivity < 2**31):
            result = fast(source, threshold, connectivity)
            if result is not None:
                output, single_label = result
                if single_label:
                    warnings.warn('Only one label was provided to `remove_small_objects`. Did you mean to use a boolean array?',
                                  UserWarning, stacklevel=2)
                return output
    return _consumers.remove_small_objects(*args,**kwargs)


@wraps(_consumers.remove_small_holes)
def remove_small_holes(*args,**kwargs):
    source=args[0] if args else kwargs.get('ar')
    out=kwargs.get('out')
    if source is not None and (type(source) is not np.ndarray or
                              out is not None and type(out) is not np.ndarray):
        return fallback('morphology','remove_small_holes',*args,**kwargs)
    return _consumers.remove_small_holes(*args,**kwargs)


@lru_cache(maxsize=32)
def _default_plan(ndim):
    coordinates = np.zeros((2*ndim+1,ndim),dtype=np.int64)
    for d in range(ndim):
        coordinates[2*d+1,d]=-1
        coordinates[2*d+2,d]=1
    coordinates=coordinates[np.lexsort(coordinates[:,::-1].T)]
    coordinates.flags.writeable=False
    return ((coordinates,1,ndim==1),)


_DEFAULT_PLAN_2D = _default_plan(2)


@lru_cache(maxsize=128)
def _array_plan(raw_bytes,shape,binary):
    fp=np.frombuffer(raw_bytes,dtype=bool).reshape(shape)
    coordinates=np.argwhere(fp)
    centers=np.array(shape)//2
    if not binary:
        centers-=np.array(shape)%2==0
    coordinates=np.ascontiguousarray(coordinates-centers,dtype=np.int64)
    coordinates.flags.writeable=False
    separable=bool(np.all(fp)) and all(s%2 for s in shape)
    return coordinates,separable


def _plans(footprint,ndim,binary,first_dilation=False):
    if footprint is None:
        return _default_plan(ndim)
    if hasattr(footprint,'__array_interface__'):
        sequence=((footprint,1),)
    elif isinstance(footprint,Sequence):
        if not all(isinstance(item,Sequence) and len(item)==2 and
                   hasattr(item[0],'__array_interface__') and isinstance(item[1],Integral)
                   for item in footprint):
            raise ValueError(_SEQUENCE_ERROR)
        sequence=footprint
    else:
        raise TypeError('footprint must be either an ndarray or Sequence')
    if not len(sequence):
        raise IndexError('tuple index out of range')
    plans=[]
    for fp,repeats in sequence:
        fp=np.asarray(fp,dtype=bool)
        if fp.ndim!=ndim:
            if first_dilation and fp.ndim<ndim: raise IndexError('tuple index out of range')
            raise RuntimeError('structure and input must have same dimensionality' if binary else
                               'sequence argument must have length equal to input rank')
        if not all(fp.shape):
            raise ValueError('All-zero footprint is not supported.')
        if fp.size<=256:
            coordinates,separable=_array_plan(fp.tobytes(),fp.shape,binary)
        else:
            coordinates=np.argwhere(fp)
            centers=np.array(fp.shape)//2
            if not binary:
                centers-=np.array(fp.shape)%2==0
            coordinates=np.ascontiguousarray(coordinates-centers,dtype=np.int64)
            separable=bool(np.all(fp)) and all(s%2 for s in fp.shape)
        plans.append((coordinates,int(repeats),separable))
    return plans


def _call(name,image,footprint,out,mode,cval=0.0):
    op=_OPS[name]
    binary=op>=6
    eligible=(type(image) is np.ndarray and image.ndim>0 and image.dtype in _DTYPES
              and (out is None or (type(out) is np.ndarray and out.dtype in _DTYPES
                   and out.shape==image.shape and out.flags.writeable
                   and (binary or out.dtype==image.dtype)))
              and (type(cval) in (int,float) or isinstance(cval,Real)))
    if not eligible:
        options={'footprint':footprint,'out':out,'mode':mode}
        if not binary:
            options['cval']=cval
        return fallback('morphology',name,image,**options)
    if binary:
        extra = {'binary_erosion':' Note the pixel shift by 1 for even-sized footprints (see docstring notes).',
                 'binary_dilation':' Note the lack of mirroring for non-symmetric footprints (see docstring notes).'}
        warnings.warn(f'`{name}` is deprecated since version 0.26 and will be removed in version 0.28. '
                      f'Use `skimage.morphology.{name[7:]}` instead.'+extra.get(name,''),FutureWarning,stacklevel=3)
    mode_code=(_BINARY_MODE_MAP if binary else _MODE_MAP).get(mode)
    if mode_code is None:
        raise ValueError(f'unsupported mode, got {mode!r}')
    plans=_plans(footprint,image.ndim,binary,name in _FIRST_DILATION_OPS)
    result,unsupported,invalid,overflow=_core.morphology(image,plans,op,mode_code,float(cval),out)
    if unsupported:
        options={'footprint':footprint,'out':out,'mode':mode}
        if not binary:
            options['cval']=cval
        return fallback('morphology',name,image,**options)
    if invalid:
        np.subtract(np.array([np.inf]),np.array([np.inf]))
    if overflow:
        limit=np.finfo(image.dtype).max
        np.subtract(np.array([limit],dtype=image.dtype),np.array([-limit],dtype=image.dtype))
    return result


def erosion(image,footprint=None,out=None,*,mode='reflect',cval=0.0):
    if (footprint is None and out is None and type(mode) is str
            and (mode=='reflect' or mode=='nearest')
            and type(image) is np.ndarray and image.ndim==2 and image.dtype in _DTYPES
            and type(cval) in (int,float)):
        result=_core.morphology_default_2d(image,True,0 if mode=='reflect' else 2)
        if result is not None:return result
    return _call('erosion',image,footprint,out,mode,cval)


erosion = _core._make_morphology_2d_fastcall(erosion, True)


def dilation(image,footprint=None,out=None,*,mode='reflect',cval=0.0):
    if (footprint is None and out is None and type(mode) is str
            and (mode=='reflect' or mode=='nearest')
            and type(image) is np.ndarray and image.ndim==2 and image.dtype in _DTYPES
            and type(cval) in (int,float)):
        result=_core.morphology_default_2d(image,False,0 if mode=='reflect' else 2)
        if result is not None:return result
    return _call('dilation',image,footprint,out,mode,cval)


dilation = _core._make_morphology_2d_fastcall(dilation, False)


def opening(image,footprint=None,out=None,*,mode='reflect',cval=0.0):
    return _call('opening',image,footprint,out,mode,cval)


def closing(image,footprint=None,out=None,*,mode='reflect',cval=0.0):
    return _call('closing',image,footprint,out,mode,cval)


def white_tophat(image,footprint=None,out=None,*,mode='reflect',cval=0.0):
    return _call('white_tophat',image,footprint,out,mode,cval)


def black_tophat(image,footprint=None,out=None,*,mode='reflect',cval=0.0):
    return _call('black_tophat',image,footprint,out,mode,cval)


def binary_erosion(image,footprint=None,out=None,*,mode='ignore'):
    return _call('binary_erosion',image,footprint,out,mode)


def binary_dilation(image,footprint=None,out=None,*,mode='ignore'):
    return _call('binary_dilation',image,footprint,out,mode)


def binary_opening(image,footprint=None,out=None,*,mode='ignore'):
    return _call('binary_opening',image,footprint,out,mode)


def binary_closing(image,footprint=None,out=None,*,mode='ignore'):
    return _call('binary_closing',image,footprint,out,mode)

# Canonical identity aliases; owned traversal/writes with declared NumPy providers.
from ._flood_fill import flood, flood_fill
__all__ += ['flood','flood_fill']

from ._thin import thin
from ._skeletonize import skeletonize
__all__ += ['thin', 'skeletonize']

from ._convex_hull_image import convex_hull_image
from ._convex_hull_object import convex_hull_object
from ._medial_axis import medial_axis
__all__ += ['convex_hull_image', 'convex_hull_object', 'medial_axis']
from ._isotropic_morphology import (
    isotropic_closing,
    isotropic_dilation,
    isotropic_erosion,
    isotropic_opening,
)
__all__ += ['isotropic_erosion', 'isotropic_dilation', 'isotropic_opening', 'isotropic_closing']

from ._remove_objects_by_distance import remove_objects_by_distance

__all__ += ['remove_objects_by_distance']
