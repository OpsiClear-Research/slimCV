"""Logical dtype equality must not depend on NumPy descriptor object identity."""
import importlib
import importlib.util
import inspect
import warnings
import numpy as np
import pytest
import slimcv as xx
from slimcv.coverage import native_functions,native_dtypes,needs_color_input,default_call,assert_default_parity,DERIVED_MOMENTS_FUNCTIONS,COORDS_MOMENTS_FUNCTIONS
from slimcv.coverage import HAAR_FUNCTIONS, PYRAMID_FUNCTIONS, PYRAMID_GENERATOR_FUNCTIONS, set_color_default_result
from slimcv.coverage import HOUGH_FUNCTIONS, HULL_FUNCTIONS, ISOTROPIC_FUNCTIONS, MEDIAL_FUNCTIONS, THINNING_FUNCTIONS

CASES=[(api,dtype) for api in native_functions() for dtype in native_dtypes(api)]


@pytest.fixture(autouse=True,params=[1,4])
def native(request):
    previous=xx.set_fallback_enabled(False);xx.set_num_threads(request.param)
    yield
    xx.set_fallback_enabled(previous);xx.set_num_threads(1)


def alias(dtype):
    return np.dtype(dtype).newbyteorder('>').newbyteorder('=')


@pytest.mark.parametrize('api,dtype',CASES,ids=[api+'-'+dtype for api,dtype in CASES])
def test_every_native_default_accepts_equivalent_descriptor(api,dtype):
    descriptor=alias(dtype)
    assert descriptor==np.dtype(dtype) and descriptor.isnative
    rng=np.random.default_rng(439)
    gray=rng.integers(0,256,(9,11),dtype=np.uint8)
    rgb=rng.integers(0,256,(9,11,3),dtype=np.uint8)
    if api == 'util.random_noise' and dtype == 'uint16':
        gray = gray.astype(np.uint16) * 257
    elif api in (*THINNING_FUNCTIONS, *HULL_FUNCTIONS, *HOUGH_FUNCTIONS, *MEDIAL_FUNCTIONS, *ISOTROPIC_FUNCTIONS) and dtype == 'bool':
        gray = gray >= 128
    elif dtype!='uint8':
        gray=(gray/255).astype(dtype);rgb=(rgb/255).astype(dtype)
    image=(rgb if needs_color_input(api) else gray).view(descriptor)
    if api in (*PYRAMID_FUNCTIONS, *PYRAMID_GENERATOR_FUNCTIONS):
        # Keep the equivalent descriptor while satisfying the owned image contract.
        owning = np.empty(image.shape, dtype=descriptor)
        owning[...] = image
        assert owning.flags.owndata and owning.dtype == descriptor
        image = owning
    arguments,options=default_call(api,image)
    if api == 'feature.match_descriptors':
        assert all(operand.dtype is descriptor for operand in arguments)
    elif api == 'transform.hough_line_peaks':
        assert arguments[0].dtype is descriptor
        arguments = (arguments[0], *(vector.view(alias('float64')) for vector in arguments[1:]))
    elif api in (*THINNING_FUNCTIONS, *HULL_FUNCTIONS, 'transform.hough_circle',
                 'transform.hough_circle_peaks', 'transform.hough_ellipse',
                 'transform.probabilistic_hough_line', 'morphology.medial_axis',
                 'transform.hough_line', 'restoration.denoise_bilateral',
                 'measure.regionprops_table', *ISOTROPIC_FUNCTIONS, 'feature.corner_moravec'):
        assert arguments[0].dtype is descriptor
    if api == 'metrics.hausdorff_pair':
        arguments = tuple(mask.view(descriptor) for mask in arguments)
    module,name=api.rsplit('.',1)
    original=getattr(importlib.import_module('skimage.'+module),name)
    native=getattr(importlib.import_module('slimcv.'+module),name)
    if api in ('util.slice_along_axes','util.view_as_blocks','util.view_as_windows'):
        from util_views_reference import reference as view_reference
        expected,scope,row=view_reference(api,arguments,options,inspect.getsourcefile(original),np)
        with warnings.catch_warnings(record=True)as notices:
            warnings.simplefilter('always');actual=native(*arguments,**options)
        assert not notices
        assert_default_parity(api,np.dtype(dtype),actual,expected)
        assert np.shares_memory(actual,arguments[0])
        return
    if api in ('util.crop','util.regular_grid'):
        from util_metadata_reference import reference as saved_reference
        expected,scope,row=saved_reference(api,arguments,options,inspect.getsourcefile(original),np)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always');actual=native(*arguments,**options)
        assert not notices
        assert_default_parity(api,np.dtype(dtype),actual,expected)
        if api=='util.crop':assert np.shares_memory(actual,arguments[0])and actual.base is arguments[0].base
        return
    if api=='draw.set_color':
        expected=set_color_default_result(original,arguments,options)
        actual=set_color_default_result(native,arguments,options)
        assert_default_parity(api,np.dtype(dtype),actual,expected,image=image)
        return
    if api in ('feature.plot_matched_features', 'filters.try_all_threshold',
               'future.manual_polygon_segmentation', 'future.manual_lasso_segmentation', 'graph.show_rag'):
        if importlib.util.find_spec('matplotlib') is None:
            return
        if api in ('future.manual_polygon_segmentation', 'future.manual_lasso_segmentation', 'graph.show_rag', 'filters.try_all_threshold', 'feature.plot_matched_features'):
            return
    if api in ('draw.polygon_perimeter', 'draw.rectangle_perimeter') and importlib.util.find_spec('matplotlib') is None:
        with pytest.raises(ImportError, match='requires "matplotlib'):
            original(*arguments, **options)
        actual = native(*arguments, **options)
        assert type(actual) is tuple and len(actual) == 2
        assert all(isinstance(coord, np.ndarray) and coord.dtype == np.dtype(np.intp) and coord.flags.owndata for coord in actual)
        return
    if api in ('restoration.denoise_wavelet', 'restoration.estimate_sigma') and importlib.util.find_spec('pywt') is None:
        with pytest.raises(ImportError, match='PyWavelets'):
            original(*arguments, **options)
        actual = native(*arguments, **options)
        if api == 'restoration.denoise_wavelet':
            assert isinstance(actual, np.ndarray) and actual.shape == image.shape and actual.dtype == np.dtype(dtype)
            assert np.isfinite(actual).all()
        else:
            assert isinstance(actual, (float, np.floating)) and np.isfinite(actual)
        return
    if api in ('feature.fisher_vector', 'feature.learn_gmm'):
        if importlib.util.find_spec('sklearn') is None:
            return
    if api == 'util.apply_parallel':
        if importlib.util.find_spec('dask') is None:
            return
    if api in ('io.imsave', 'io.load_sift', 'io.load_surf', 'io.imread_collection_wrapper', 'io.push', 'io.pop'):
        return
    with warnings.catch_warnings(record=True) as expected_notices:
        warnings.simplefilter('always');expected=original(*arguments,**options)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always');actual=native(*arguments,**options)
    assert [(type(w.message), str(w.message)) for w in notices if not isinstance(w.message, DeprecationWarning)] == [
        (type(w.message), str(w.message)) for w in expected_notices if not isinstance(w.message, DeprecationWarning)
    ]
    if api=='segmentation.find_boundaries' or api in ('metrics.adapted_rand_error','metrics.contingency_table'):
        assert_default_parity(api,np.dtype(dtype),actual,expected,image=image);return
    if api in ('transform.order_angles_golden_ratio', 'measure.pearson_corr_coeff',
               'draw.ellipsoid_stats', 'metrics.hausdorff_pair', *HAAR_FUNCTIONS):
        assert_default_parity(api, np.dtype(dtype), actual, expected)
        if api == 'metrics.hausdorff_pair':
            assert all(type(point) is type(reference) is np.ndarray
                       for point, reference in zip(actual, expected))
        return
    if api in (*THINNING_FUNCTIONS, *HULL_FUNCTIONS, *HOUGH_FUNCTIONS, *MEDIAL_FUNCTIONS, *ISOTROPIC_FUNCTIONS,
               'feature.match_descriptors', 'feature.corner_moravec', 'measure.regionprops_table',
               'restoration.denoise_bilateral'):
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=arguments)
        return
    if api in (*PYRAMID_GENERATOR_FUNCTIONS, 'measure.find_contours', 'draw.random_shapes', 'util.random_noise'):
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=image)
        return
    if api in ('data.file_hash', 'util.lookfor', 'feature.multiblock_lbp', 'feature.learn_gmm', 'future.fit_segmenter', 'graph.rag_mean_color', 'graph.rag_boundary', 'graph.merge_hierarchical', 'graph.central_pixel', 'graph.route_through_array', 'graph.shortest_path', 'graph.pixel_graph', 'io.imread_collection', 'measure.marching_cubes', 'measure.ransac', 'registration.phase_cross_correlation', 'restoration.unsupervised_wiener', 'restoration.calibrate_denoiser', 'transform.estimate_transform', 'draw.polygon_perimeter', 'draw.rectangle_perimeter', 'feature.corner_subpix', 'feature.blob_dog', 'feature.blob_log', 'feature.blob_doh', 'feature.peak_local_max', 'feature.corner_peaks', 'feature.corner_fast', 'segmentation.watershed', 'segmentation.felzenszwalb', 'segmentation.slic', 'segmentation.quickshift', 'segmentation.morphological_chan_vese', 'segmentation.morphological_geodesic_active_contour'):
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=image)
        return
    if expected is image:assert actual is image
    if isinstance(expected,tuple):
        assert type(actual) is type(expected) and len(actual)==len(expected)
    pairs=zip(actual,expected) if isinstance(expected,tuple) else [(actual,expected)]
    for a,b in pairs:
        if api=='segmentation.relabel_sequential' and type(b).__name__=='ArrayMap':
            assert type(a).__name__==type(b).__name__
            for field in ('in_values','out_values'):
                value,reference=getattr(a,field),getattr(b,field)
                assert value.shape==reference.shape and value.dtype==reference.dtype
                np.testing.assert_array_equal(value,reference)
                assert value.dtype.metadata==reference.dtype.metadata
            continue
        assert np.asarray(a).dtype==np.asarray(b).dtype and np.asarray(a).shape==np.asarray(b).shape
        assert_default_parity(api,np.dtype(dtype),a,b,
                              image=arguments if api == 'measure.mesh_surface_area' else arguments[0] if api in DERIVED_MOMENTS_FUNCTIONS or api in COORDS_MOMENTS_FUNCTIONS or api == 'measure.perimeter' or api == 'measure.euler_number' else image)


@pytest.mark.parametrize('dtype',['float32','float64'])
@pytest.mark.parametrize('name',['img_as_float','img_as_float32','img_as_float64'])
@pytest.mark.parametrize('force_copy',[False,True])
def test_conversion_identity_and_copy_with_equivalent_descriptor(dtype,name,force_copy):
    from skimage import util
    image=np.linspace(0,1,99,dtype=dtype).reshape(9,11).view(alias(dtype))
    expected=getattr(util,name)(image,force_copy=force_copy)
    actual=getattr(xx.util,name)(image,force_copy=force_copy)
    assert (actual is image)==(expected is image)
    assert np.shares_memory(actual,image)==np.shares_memory(expected,image)
    assert actual.dtype==expected.dtype
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('dtype',['float32','float64'])
@pytest.mark.parametrize('operation',['bounds','edge'])
def test_logical_dtype_checks_still_reject_opposite_byte_order(dtype,operation):
    opposite=np.dtype(dtype).newbyteorder('S')
    image=np.arange(35,dtype=dtype).reshape(5,7).astype(opposite)
    assert not image.dtype.isnative
    with pytest.raises(TypeError):
        if operation=='bounds':xx._core.intensity_bounds(image)
        else:xx._core.small_edge(image,0)
