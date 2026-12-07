"""Region geometry shared by standalone and provider-backed region objects."""
import warnings
from functools import wraps
from numbers import Real
from threading import RLock

import numpy as np

from . import _compat, _core


def _extent(first,denominator):
    # Same bounded FP-policy delivery convention as existing derived moments.
    # The operands are already evaluated in source order; providers reuse them.
    policy,handler=np.geterr(),np.geterrcall()
    if any(v not in ('ignore','warn','raise','call') for v in policy.values()):
        return first/denominator
    native_result=_core.regionprops_state_extent_f64(first,denominator)
    if native_result is None:return first/denominator
    value,status=native_result
    flags=((status&1)<<3)|((status&2)>>1)|((status&4)>>1)|((status&8)>>1)
    for bit,key,label in ((1,'divide','divide by zero'),(2,'over','overflow'),(4,'under','underflow'),(8,'invalid','invalid value')):
        if not flags&bit:continue
        action=policy[key]
        if action=='warn':warnings.warn(label+' encountered in scalar divide',RuntimeWarning,stacklevel=3)
        elif action=='raise':raise FloatingPointError(label+' encountered in scalar divide')
        elif action=='call':
            if handler is None:raise NameError(f'python callback specified for {label} (in  scalar divide) but no function found.')
            handler(label,flags)
    return value


_provider_lock = RLock()


def _standalone_cached(getter):
    @wraps(getter)
    def cached(region):
        if not region._cache_active:
            return getter(region)
        name = getter.__name__
        if name not in region._cache:
            region._cache[name] = getter(region)
        return region._cache[name]
    return cached


class _StandaloneGeometry:
    """NumPy descriptor tails for a region prepared without scikit-image."""

    _properties = ('area', 'area_bbox', 'bbox', 'centroid', 'centroid_local', 'coords',
                   'coords_scaled', 'extent', 'image', 'label', 'num_pixels', 'slice')
    _aliases = {
        'Area': 'area', 'BoundingBox': 'bbox', 'BoundingBoxArea': 'area_bbox',
        'bbox_area': 'area_bbox', 'Centroid': 'centroid', 'Coordinates': 'coords',
        'Extent': 'extent', 'Image': 'image', 'Label': 'label', 'LocalCentroid': 'centroid_local',
        'local_centroid': 'centroid_local', 'Slice': 'slice',
    }
    _upstream_only = frozenset({
        'area_convex', 'area_filled', 'axis_major_length', 'axis_minor_length',
        'centroid_weighted', 'centroid_weighted_local', 'eccentricity', 'equivalent_diameter_area',
        'euler_number', 'feret_diameter_max', 'image_convex', 'image_filled', 'image_intensity',
        'inertia_tensor', 'inertia_tensor_eigvals', 'intensity_max', 'intensity_mean',
        'intensity_median', 'intensity_min', 'intensity_std', 'moments', 'moments_central',
        'moments_hu', 'moments_normalized', 'moments_weighted', 'moments_weighted_central',
        'moments_weighted_hu', 'moments_weighted_normalized', 'orientation', 'perimeter',
        'perimeter_crofton', 'solidity',
    })

    def __init__(self, slices, label, label_image, intensity_image, cache_active, *, spacing, offset):
        self.label = label
        self.slice = self._slice = slices
        self._label_image = label_image
        self._intensity_image = intensity_image
        self._cache_active = cache_active
        self._cache = {}
        self._ndim = label_image.ndim
        self._offset = np.array(offset)
        spacing = np.ones(self._ndim) if spacing is None else np.array(spacing)
        if spacing.ndim == 0:
            spacing = np.broadcast_to(spacing, (self._ndim,))
        elif spacing.shape != (self._ndim,):
            raise ValueError('spacing must have one value per image dimension')
        if not all(isinstance(value, Real) for value in spacing):
            raise TypeError('spacing must contain real numbers')
        self._spacing = spacing
        self._pixel_area = np.prod(spacing)

    @property
    def bbox(self):
        return tuple(s.start for s in self.slice) + tuple(s.stop for s in self.slice)

    @property
    def image(self):
        return self._label_image[self.slice] == self.label

    @property
    def area(self):
        return np.sum(self.image) * self._pixel_area

    @property
    def area_bbox(self):
        return self.image.size * self._pixel_area

    @property
    def extent(self):
        return self.area / self.area_bbox

    @property
    def coords(self):
        origin = [s.start for s in self.slice]
        return origin + np.argwhere(self.image) + self._offset

    @property
    def centroid(self):
        return tuple(self.coords_scaled.mean(axis=0))

    @property
    def centroid_local(self):
        return np.argwhere(self.image).mean(axis=0) * self._spacing

    def __getitem__(self, key):
        return getattr(self, self._aliases.get(key, key))

    def __iter__(self):
        return iter(self._properties)

    def __eq__(self, other):
        if not isinstance(other, _StandaloneGeometry):
            return NotImplemented
        return (self.label == other.label and self.slice == other.slice
                and np.array_equal(self.image, other.image)
                and np.array_equal(self._spacing, other._spacing)
                and np.array_equal(self._offset, other._offset))

    def __getattr__(self, name):
        if name in self._upstream_only:
            if not _compat._fallback_enabled:
                raise NotImplementedError(f'RegionProperties.{name} requires scikit-image; fallback is disabled')
            raise ImportError(f'Install scikit-image==0.26.0 for RegionProperties.{name}')
        raise AttributeError(name)


def _load_provider():
    try:
        from skimage.measure._regionprops import RegionProperties as _Provider, _cached
    except ModuleNotFoundError as error:
        if error.name not in ('skimage', None):
            raise
        _Provider, _cached = _StandaloneGeometry, _standalone_cached

    class RegionProperties(_Provider):
        __module__ = 'slimcv._regionprops_state'
        def _current_native_geometry(self):
            prepared = self.__dict__.get('_native_state')
            # Public writes do not invalidate upstream caches. Refuse only the
            # frozen native geometry; original property tails observe current state.
            if (prepared is not None and self.label is self._native_initial_label
                    and self.slice is self._native_initial_slice):
                return prepared
            return None
        @property
        @_cached
        def image(self):
            prepared = self._current_native_geometry()
            if prepared is None:
                return _Provider.image.fget(self)
            output = np.empty_like(self._label_image[self.slice], dtype=bool, order='K', subok=False)
            native_result = _core.regionprops_state_image(prepared, self._native_index, self._label_image, output)
            if native_result is None:
                return _Provider.image.fget(self)
            return output

        @property
        @_cached
        def num_pixels(self):
            mask = self.image
            native_result = _core.regionprops_state_population(mask)
            if native_result is None:
                return np.sum(mask)
            return np.intp(native_result)

        @property
        @_cached
        def area(self):
            if type(self) is not RegionProperties or '_native_state' not in self.__dict__:
                return _Provider.area.fget(self)
            mask=self.image
            count=_core.regionprops_state_population(mask) if type(mask) is np.ndarray else None
            if count is None:return np.sum(mask)*self._pixel_area
            pixel_area=self._pixel_area
            native_result=_core.regionprops_state_scaled_count_f64(count,pixel_area)
            if native_result is None:return np.intp(count)*pixel_area
            value,status=native_result
            # The admitted scaled-count domain has no overflow/underflow/invalid.
            assert status==0
            return value

        @property
        def area_bbox(self):
            if type(self) is not RegionProperties or '_native_state' not in self.__dict__:
                return _Provider.area_bbox.fget(self)
            result=_core.regionprops_state_area_bbox_get(self)
            if type(result) is tuple:
                count,pixel_area=result
                return count*pixel_area
            native_result=result
            return native_result

        @property
        def extent(self):
            if type(self) is not RegionProperties or '_native_state' not in self.__dict__:
                return _Provider.extent.fget(self)
            result=_core.regionprops_state_extent_get(self)
            if type(result) is tuple:
                first,denominator=result
                return _extent(first,denominator)
            native_result=result
            return native_result

        @property
        def coords_scaled(self):
            mask=self.image
            workers=_core.get_num_threads()
            native_local=_core.regionprops_state_coords_scaled_local(mask,workers)
            index_owned=native_local is not None
            if index_owned:
                indices,mask_shape=native_local
            else:
                indices=np.argwhere(mask)
                mask_shape=None
            origin=np.array([self.slice[i].start for i in range(self._ndim)])
            origin_owned=_core.regionprops_state_coords_scaled_origin_into(indices,origin,mask_shape,workers) if index_owned else None
            absolute=indices if origin_owned is True else origin+indices
            spacing=self._spacing
            scaled=_core.regionprops_state_coords_scaled_multiply_f64(absolute,spacing,workers)
            multiply_owned=scaled is not None
            if not multiply_owned:scaled=absolute*spacing
            offset=self._offset
            add_owned=_core.regionprops_state_coords_scaled_add_f64_into(scaled,offset,workers) if multiply_owned else None
            native_result=scaled if index_owned and origin_owned is True and multiply_owned and add_owned is True else None
            return scaled if add_owned is True else scaled+offset

        @property
        def coords(self):
            prepared = self._current_native_geometry()
            if prepared is None:
                return _Provider.coords.fget(self)
            mask = self.image
            count = _core.regionprops_state_population(mask)
            if count is None:
                return _Provider.coords.fget(self)
            output = np.empty((count, self._ndim), dtype=np.intp, order='F')
            native_result = _core.regionprops_state_coords(prepared, self._native_index, self._label_image, mask, output)
            if native_result is None:
                return _Provider.coords.fget(self)
            # Literal provider scalar-promotion/ufunc tail; native emitted global
            # integer coordinates, the exact first addition in the original source.
            return output + self._offset

    RegionProperties.__qualname__ = "RegionProperties"
    globals().update(RegionProperties=RegionProperties, _Provider=_Provider, _cached=_cached)


def __getattr__(name):
    if name in ("RegionProperties", "_Provider", "_cached"):
        with _provider_lock:
            if name not in globals():
                _load_provider()
            return globals()[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
