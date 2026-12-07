"""Public interchangeability, native dispatch, and per-function reference tests."""
import hashlib
import importlib.util
import inspect
import json
import sys
import warnings
from pathlib import Path
import numpy as np
import pytest
import skimage
from skimage import filters as reference_filters, color as reference_color, util as reference_util
import slimcv as xx
from slimcv.coverage import native_functions, native_dtypes, needs_color_input, default_call, assert_default_parity, DERIVED_MOMENTS_FUNCTIONS,COORDS_MOMENTS_FUNCTIONS, native_classes, class_metadata_providers, LEVEL_SET_FUNCTIONS, LOCAL_EXTREMA_FUNCTIONS
from slimcv.coverage import HAAR_FUNCTIONS, PYRAMID_FUNCTIONS, PYRAMID_GENERATOR_FUNCTIONS, set_color_default_result
from slimcv.coverage import HOUGH_FUNCTIONS, HULL_FUNCTIONS, ISOTROPIC_FUNCTIONS, MEDIAL_FUNCTIONS, THINNING_FUNCTIONS
from skimage import data as reference_data
from skimage import draw as reference_draw
from skimage import exposure as reference_exposure
from skimage import morphology as reference_morphology
from skimage import transform as reference_transform
from skimage import feature as reference_feature
from skimage import metrics as reference_metrics, measure as reference_measure
from skimage import segmentation as reference_segmentation
from skimage import restoration as reference_restoration
from skimage import future as reference_future, graph as reference_graph, io as reference_io, registration as reference_registration
from skimage.filters import rank as reference_rank
from skimage.filters.rank import generic as reference_rank_generic
from skimage.filters.rank import bilateral as reference_rank_bilateral
from slimcv.filters import rank as native_rank
from slimcv.filters.rank import generic as native_rank_generic
from slimcv.filters.rank import bilateral as native_rank_bilateral

MODULES = [(xx.filters, reference_filters), (xx.color, reference_color), (xx.util, reference_util),
           (xx.exposure, reference_exposure), (xx.morphology,reference_morphology), (xx.transform,reference_transform),
           (xx.feature,reference_feature), (xx.metrics,reference_metrics), (xx.measure,reference_measure),
           (xx.segmentation,reference_segmentation), (xx.restoration,reference_restoration),
           (xx.draw,reference_draw),
           (xx.future, reference_future), (xx.graph, reference_graph), (xx.io, reference_io), (xx.registration, reference_registration),
           (native_rank,reference_rank),(native_rank_generic,reference_rank_generic),
           (native_rank_bilateral,reference_rank_bilateral)]
FUNCTIONS = [(native, original, name) for native, original in MODULES for name in native.__all__
             if not inspect.isclass(getattr(native,name))]
# Pinned generic exposes these callable identity aliases outside star exports.
# Exercise signatures and values independently of the advertised __all__ list.
FUNCTIONS += [(native_rank_generic, reference_rank_generic, name)
              for name in ('sum', 'windowed_histogram', 'majority') if name not in native_rank_generic.__all__]
# Data resource accessors have separate packaged-asset tests.
for _dname in ('binary_blobs', 'checkerboard', 'file_hash', 'shepp_logan_phantom'):
    FUNCTIONS.append((xx.data, reference_data, _dname))
CLASSES = [(native,original,name) for native,original in MODULES for name in native.__all__
           if inspect.isclass(getattr(native,name))]

_OWNED_ARRAY_ENTRIES = {
    'feature.match_descriptors': 'match_descriptors_bool',
    'morphology.thin': 'thin_binary',
    'morphology.skeletonize': 'skeletonize_zhang',
    'morphology.convex_hull_image': 'convex_hull_image_binary',
    'morphology.convex_hull_object': 'convex_hull_object_binary',
    'transform.hough_circle': 'hough_circle_accumulate',
    'transform.hough_line_peaks': 'hough_line_peak_indices',
    'transform.hough_circle_peaks': 'hough_circle_peak_indices',
    'transform.hough_ellipse': 'hough_ellipse_bounded',
    'transform.probabilistic_hough_line': 'probabilistic_hough_line_ordered',
    'morphology.medial_axis': 'medial_axis_ordered',
    'transform.hough_line': 'hough_line_accumulate',
    'restoration.denoise_bilateral': 'denoise_bilateral_constant',
    'measure.regionprops_table': 'regionprops_table_default',
    'morphology.isotropic_erosion': 'isotropic_morphology_mask',
    'morphology.isotropic_dilation': 'isotropic_morphology_mask',
    'morphology.isotropic_opening': 'isotropic_morphology_mask',
    'morphology.isotropic_closing': 'isotropic_morphology_mask',
    'feature.corner_moravec': 'corner_moravec_u8',
}

# The original Bregman Cython helper has unchecked halo reads for small axes.
# Use separately reviewed geometry for Bregman and max-tree APIs; their contracts retain
# unsafe geometry as explicitly blocked intake metadata, never original calls.

_FINAL477_APIS = frozenset({
    'data.checkerboard', 'data.file_hash', 'data.shepp_logan_phantom',
    'draw.polygon_perimeter', 'draw.rectangle_perimeter',
    'feature.corner_fast', 'feature.corner_orientations', 'feature.graycomatrix', 'feature.graycoprops',
    'feature.canny', 'feature.peak_local_max', 'feature.corner_peaks', 'feature.corner_subpix',
    'feature.blob_dog', 'feature.blob_log', 'feature.blob_doh',
    'feature.hog', 'feature.daisy', 'feature.local_binary_pattern', 'feature.multiblock_lbp',
    'feature.match_template', 'feature.multiscale_basic_features', 'feature.plot_matched_features',
    'feature.fisher_vector', 'feature.learn_gmm',
    'filters.try_all_threshold',
    'future.fit_segmenter', 'future.manual_lasso_segmentation', 'future.manual_polygon_segmentation', 'future.predict_segmenter',
    'graph.central_pixel', 'graph.cut_normalized', 'graph.cut_threshold', 'graph.merge_hierarchical',
    'graph.pixel_graph', 'graph.rag_boundary', 'graph.rag_mean_color', 'graph.route_through_array', 'graph.shortest_path', 'graph.show_rag',
    'io.concatenate_images', 'io.imread', 'io.imread_collection', 'io.imread_collection_wrapper',
    'io.imsave', 'io.load_sift', 'io.load_surf', 'io.pop', 'io.push',
    'measure.marching_cubes', 'measure.ransac',
    'morphology.remove_objects_by_distance',
    'registration.optical_flow_ilk', 'registration.optical_flow_tvl1', 'registration.phase_cross_correlation',
    'restoration.denoise_nl_means', 'restoration.denoise_wavelet', 'restoration.estimate_sigma',
    'restoration.inpaint_biharmonic', 'restoration.unwrap_phase', 'restoration.richardson_lucy',
    'restoration.wiener', 'restoration.unsupervised_wiener', 'restoration.denoise_invariant',
    'restoration.calibrate_denoiser', 'restoration.cycle_spin',
    'segmentation.slic', 'segmentation.watershed', 'segmentation.felzenszwalb', 'segmentation.quickshift',
    'segmentation.random_walker', 'segmentation.active_contour', 'segmentation.chan_vese',
    'segmentation.inverse_gaussian_gradient', 'segmentation.morphological_chan_vese', 'segmentation.morphological_geodesic_active_contour',
    'transform.resize_local_mean', 'transform.warp', 'transform.warp_coords', 'transform.rotate', 'transform.swirl',
    'transform.warp_polar', 'transform.estimate_transform', 'transform.radon', 'transform.iradon', 'transform.iradon_sart',
    'util.apply_parallel', 'util.lookfor',
})

VALUE_CASES = [
    (native, original, name, dtype, shape)
    for native, original, name in FUNCTIONS
    # Shape constructors use one descriptor carrier, not image dtype cases.
    for dtype in ((np.float64,) if (native is xx.restoration and name in ('ball_kernel','ellipsoid_kernel'))
                  or (native is xx.measure and name in ('approximate_polygon','subdivide_polygon','pearson_corr_coeff'))
                  or (native is xx.draw and name == 'ellipsoid_stats')
                  else tuple(np.dtype(dtype).type for dtype in native_dtypes('feature.' + name))
                  if native is xx.feature and 'feature.' + name in HAAR_FUNCTIONS
                  else (np.uint8,) if native.__name__.split('.',1)[1]+'.'+name in (*LEVEL_SET_FUNCTIONS,'segmentation.find_boundaries')
                  else tuple(np.dtype(dtype).type for dtype in native_dtypes('morphology.' + name))
                  if 'morphology.' + name in LOCAL_EXTREMA_FUNCTIONS and native is xx.morphology
                  else tuple(np.dtype(dtype).type for dtype in native_dtypes('transform.order_angles_golden_ratio'))
                  if native is xx.transform and name == 'order_angles_golden_ratio'
                  else tuple(np.dtype(dtype).type for dtype in native_dtypes('segmentation.expand_labels'))
                  if native is xx.segmentation and name == 'expand_labels'
                  else (np.bool_, np.uint8) if native is xx.metrics and name in ('hausdorff_distance', 'hausdorff_pair')
                  else tuple(np.dtype(dtype).type for dtype in native_dtypes(native.__name__.split('.', 1)[1]+'.'+name))
                  if (native is xx.util and name == 'random_noise') or (native is xx.draw and name == 'random_shapes')
                  else tuple(np.dtype(dtype).type for dtype in native_dtypes(native.__name__.split('.', 1)[1] + '.' + name))
                  if native.__name__.split('.', 1)[1] + '.' + name in _OWNED_ARRAY_ENTRIES
                  else tuple(np.dtype(dtype).type for dtype in native_dtypes(native.__name__.split('.', 1)[1] + '.' + name))
                  if native.__name__.split('.', 1)[1] + '.' + name in _FINAL477_APIS
                  else (np.float32, np.float64) if native is xx.metrics and name == 'structural_similarity'
                  else (np.uint8, np.float32, np.float64))
    for shape in (((2, 2), (7, 19), (519, 521))
                  if native is xx.feature and name == 'haar_like_feature'
                  else ((4, 5), (7, 19), (519, 521))
                  if ((native is xx.restoration and name == 'denoise_tv_bregman')
                      or (native is xx.morphology and name in ('max_tree','max_tree_local_maxima',
                          'area_opening','area_closing','diameter_opening','diameter_closing')))
                  else ((3, 19), (7, 19), (519, 521))
                  if ((native is xx.metrics and name == 'structural_similarity')
                      or (native is xx.morphology and 'morphology.' + name in LOCAL_EXTREMA_FUNCTIONS))
                  else ((1, 1), (3, 19), (113, 127))
                  if native is xx.transform and 'transform.' + name in (*PYRAMID_FUNCTIONS, *PYRAMID_GENERATOR_FUNCTIONS)
                  else ((13, 17), (31, 49), (127, 129))
                  if (native is xx.measure and name == 'find_contours') or (native is xx.draw and name == 'random_shapes')
                  else ((13, 17), (31, 49), (47, 59))
                  if native is xx.transform and name == 'hough_ellipse'
                  else ((13, 17), (31, 49), (127, 129))
                  if native.__name__.split('.', 1)[1] + '.' + name in _OWNED_ARRAY_ENTRIES
                  else ((13, 17), (31, 49))
                  if native.__name__.split('.', 1)[1] + '.' + name in _FINAL477_APIS
                  else ((1, 1), (3, 19), (519, 521)))
    # default_call supplies fixed Bézier control points for every carrier.
    if (native, name) != (xx.draw, 'bezier_curve') or (dtype, shape) == (np.uint8, (1, 1))
]

_DIAMETER_REFERENCES = {}


def test_registry_matches_per_function_tests():
    tested = {module.__name__.split('.', 1)[1]+'.'+name for module, _, name in FUNCTIONS}
    assert tested == set(native_functions())
    tested_classes={module.__name__.split('.',1)[1]+'.'+name for module,_,name in CLASSES}
    assert tested_classes==set(native_classes())
    assert set(class_metadata_providers())=={'util.FailedEstimationAccessError', 'util.PendingSkimage2Change'}
    assert inspect.isclass(xx.util.FailedEstimationAccessError)
    assert inspect.isclass(xx.util.PendingSkimage2Change)
    spec = json.loads((Path(__file__).resolve().parents[1] / 'spec/api.json').read_bytes())
    expected = {entry['api'] for entry in spec['entries']}
    data_exports = {f'data.{name}' for name in xx.data.__all__}
    assert len(spec['entries']) == len(expected) == 477
    assert expected == tested | tested_classes | set(class_metadata_providers()) | data_exports


@pytest.mark.parametrize('api', PYRAMID_FUNCTIONS)
@pytest.mark.parametrize('outside', ('oversized', 'nonowning'))
def test_pyramid_unsupported_geometry_and_storage_keep_compatibility(api, outside, monkeypatch):
    name = api.rsplit('.', 1)[1]
    image = np.zeros((513, 2), dtype=np.uint8) if outside == 'oversized' else np.zeros((4, 8), dtype=np.uint8).view()
    token = object()
    calls = []

    def original(view, *args, **kwargs):
        calls.append(view)
        return token

    monkeypatch.setattr(reference_transform, name, original)
    native = getattr(xx.transform, name)
    enabled = xx.set_fallback_enabled(False)
    try:
        with pytest.raises(NotImplementedError, match='fallback is disabled'):
            native(image)
        assert not calls
        xx.set_fallback_enabled(True)
        with pytest.warns(xx.FallbackWarning, match=api):
            assert native(image) is token
        assert len(calls) == 1 and calls[0] is image
    finally:
        xx.set_fallback_enabled(enabled)


def test_level_set_default_shape_adapter_and_exact_checker():
    from slimcv.coverage import level_set_default_error
    image=np.zeros((3,7),np.uint8)
    for api in LEVEL_SET_FUNCTIONS:
        args,options=default_call(api,image)
        assert args==(image.shape,) and options=={} and native_dtypes(api)==('uint8',)
    expected=np.zeros(image.shape,np.int8);actual=expected.copy()
    assert level_set_default_error(image.shape,actual,expected)==0.
    assert level_set_default_error(image,actual,expected)==0.
    with pytest.raises(AssertionError):level_set_default_error(image.shape,actual.astype(np.uint8),expected)
    with pytest.raises(AssertionError):level_set_default_error(image.shape,np.asfortranarray(actual),expected)
    actual[1,2]=1
    with pytest.raises(AssertionError):level_set_default_error(image.shape,actual,expected)


@pytest.mark.parametrize('dtype',(np.uint8,np.float32,np.float64))
def test_regular_seeds_default_geometry_dtype_and_exact_checker(dtype):
    from slimcv.coverage import regular_seeds_default_error
    image=np.zeros((3,7),dtype)
    args,options=default_call('util.regular_seeds',image)
    assert args==(image.shape,1) and options=={'dtype':image.dtype}
    assert native_dtypes('util.regular_seeds')==('uint8','float32','float64')
    actual=xx.util.regular_seeds(*args,**options)
    expected=np.zeros(image.shape,dtype);expected[1,3]=1
    assert regular_seeds_default_error(args[0],options['dtype'],actual,expected)==0.
    wrong=actual.astype(np.int64)
    with pytest.raises(AssertionError):regular_seeds_default_error(args[0],options['dtype'],wrong,expected)
    with pytest.raises(AssertionError):regular_seeds_default_error(args[0],options['dtype'],np.asfortranarray(actual),expected)
    with pytest.raises(AssertionError):regular_seeds_default_error((1,21),options['dtype'],actual,expected)
    actual[0,0]=2
    with pytest.raises(AssertionError):regular_seeds_default_error(args[0],options['dtype'],actual,expected)


@pytest.mark.parametrize('dtype',(np.uint8,np.float32,np.float64))
def test_unique_rows_default_exact_checker(dtype):
    from slimcv.coverage import unique_rows_default_error
    image=np.array([[2,1],[0,3],[2,1],[1,0]],dtype=dtype)
    args,options=default_call('util.unique_rows',image)
    assert len(args)==1 and args[0] is image and options=={}
    assert native_dtypes('util.unique_rows')==('uint8','float32','float64')
    actual=xx.util.unique_rows(*args,**options)
    expected=image[[1,3,0] if dtype==np.uint8 else [1,0,3]]
    assert unique_rows_default_error(image,actual,expected)==0.
    with pytest.raises(AssertionError):unique_rows_default_error(image,actual.astype(np.int64),expected)
    with pytest.raises(AssertionError):unique_rows_default_error(image,np.asfortranarray(actual),expected)
    with pytest.raises(AssertionError):unique_rows_default_error(image,actual[:,:1],expected)
    changed=actual.copy();changed.flat[0]+=1
    with pytest.raises(AssertionError):unique_rows_default_error(image,changed,expected)


@pytest.mark.parametrize('dtype', (np.uint8,np.float32,np.float64))
def test_label_points_default_geometry_and_exact_checker(dtype):
    from slimcv.coverage import label_points_default_error
    image=np.zeros((258,260),dtype)
    image[0,0]=image[1,2]=image[255,255]=image[256,257]=1
    args,options=default_call('util.label_points',image)
    assert args[1]==image.shape and options=={}
    assert args[0].dtype==image.dtype
    assert np.array_equal(args[0],np.array([[0,0],[1,2],[255,255]],dtype))
    assert native_dtypes('util.label_points')==('uint8','float32','float64')
    actual=xx.util.label_points(*args,**options)
    expected=np.zeros(image.shape,np.uint64)
    expected[0,0]=1;expected[1,2]=2;expected[255,255]=3
    assert label_points_default_error(args[1],actual,expected)==0.
    with pytest.raises(AssertionError):label_points_default_error(args[1],actual.astype(np.float64),expected)
    with pytest.raises(AssertionError):label_points_default_error(args[1],np.asfortranarray(actual),expected)
    actual[0,0]^=np.uint64(1)
    with pytest.raises(AssertionError):label_points_default_error(args[1],actual,expected)


def test_map_array_default_mapping_and_exact_checker():
    from slimcv.coverage import map_array_default_error
    image=np.array([[0,1,127],[2,255,3]],np.uint8)
    args,options=default_call('util.map_array',image)
    assert args[0] is image and options=={} and native_dtypes('util.map_array')==('uint8',)
    actual=xx.util.map_array(*args,**options)
    expected=np.array([[1,4,382],[7,766,10]],np.uint16)
    assert map_array_default_error(image,actual,expected)==0.
    with pytest.raises(AssertionError):map_array_default_error(image,actual.astype(np.float64),expected)
    with pytest.raises(AssertionError):map_array_default_error(image,np.asfortranarray(actual),expected)
    actual[0,1]^=np.uint16(1)
    with pytest.raises(AssertionError):map_array_default_error(image,actual,expected)


@pytest.mark.parametrize('api',('draw.line','draw.rectangle','draw.disk','draw.ellipse'))
@pytest.mark.parametrize('dtype',(np.uint8,np.float32,np.float64))
def test_draw_default_shape_geometry_and_exact_checker(api,dtype):
    from slimcv.coverage import draw_default_error
    import sys
    # These labels carry only shapes; no input pixel or dtype becomes geometry.
    image=np.full((3,7),17,dtype)
    args,options=default_call(api,image)
    other=np.zeros(image.shape,np.dtype(dtype,metadata={'ignored':'shape-only'}))
    assert default_call(api,other)==(args,options)
    assert native_dtypes(api)==('uint8','float32','float64')
    if api=='draw.line':
        assert args==(0,0,2,6)and options=={}
        values=(np.array([0,0,1,1,1,2,2],np.intp),np.arange(7,dtype=np.intp))
        expected=tuple(np.asarray(memoryview(v))for v in values)
    elif api=='draw.rectangle':
        assert args==((0,0),)and options=={'extent':(3,7)}
        values=[np.broadcast_to(np.arange(3,dtype=np.intp),(7,3)).copy(),
                np.broadcast_to(np.arange(7,dtype=np.intp)[:,None],(7,3)).copy()]
        expected=values if np.__version__=='1.24.4'else tuple(values)
    else:
        if api=='draw.disk':
            assert args==((1.,3.),1.5)and options=={'shape':(3,7)}
            rows=np.repeat(np.arange(3,dtype=np.intp),3);columns=np.tile(np.arange(2,5,dtype=np.intp),3)
        else:
            assert args==(1.,3.,1.,7/3)and options=={'shape':(3,7)}
            rows=np.ones(5,np.intp);columns=np.arange(1,6,dtype=np.intp)
        owner=np.column_stack((rows,columns));expected=(owner[:,0],owner[:,1])
    entry=getattr(xx._core,{'draw.line':'draw_line','draw.rectangle':'draw_rectangle',
                          'draw.disk':'draw_ellipse','draw.ellipse':'draw_ellipse'}[api])
    previous=sys.getprofile();returns=[]
    def profile(frame,event,value):
        if event=='c_return'and value is entry:returns.append(entry.__name__)
    sys.setprofile(profile)
    try:actual=getattr(xx.draw,api.split('.')[1])(*args,**options)
    finally:sys.setprofile(previous)
    assert returns==[entry.__name__]
    assert draw_default_error(api,image,actual,expected)==0.
    assert_default_parity(api,image.dtype,actual,expected,image=image)


@pytest.mark.parametrize('api',('draw.line','draw.rectangle','draw.disk','draw.ellipse'))
def test_draw_exact_checker_rejects_regressions(api):
    from slimcv.coverage import draw_default_error, parity_tolerance

    image = np.empty((9, 11), np.uint8)
    args, options = default_call(api, image)
    draw = getattr(reference_draw, api.split('.')[1])
    actual, expected = draw(*args, **options), draw(*args, **options)
    assert draw_default_error(api, image, actual, expected) == 0.
    assert draw_default_error(api, image, actual[0], expected[0]) == 0.
    wrong_dtype = np.int64 if np.dtype(np.intp).itemsize == 4 else np.int32
    with pytest.raises(AssertionError):
        draw_default_error(api, image, actual[0].astype(wrong_dtype), expected[0])
    with pytest.raises(AssertionError):
        draw_default_error(api, image, tuple(actual) if isinstance(actual, list) else list(actual), expected)
    actual[0].flat[0] += 1
    with pytest.raises(AssertionError):
        draw_default_error(api, image, actual, expected)
    with pytest.raises(ValueError, match='exact coordinate/weight words and storage'):
        parity_tolerance(api, np.uint8)


def test_unported_namespace_interchangeability():
    a = np.zeros((9, 22), dtype=bool)[:, ::2]
    a[3:6, 4:7] = True
    with pytest.raises(NotImplementedError):
        xx.morphology.convex_hull_image(a)
    xx.set_fallback_enabled(True)
    from skimage import morphology
    with pytest.warns(xx.FallbackWarning):
        actual = xx.morphology.convex_hull_image(a)
    np.testing.assert_array_equal(actual, morphology.convex_hull_image(a))


@pytest.fixture(autouse=True, params=[1, 4])
def configuration(request):
    previous = xx.set_fallback_enabled(False)
    xx.set_num_threads(request.param)
    yield
    xx.set_fallback_enabled(previous)
    xx.set_num_threads(1)


@pytest.mark.parametrize('native,original,name', FUNCTIONS, ids=[x[2] for x in FUNCTIONS])
def test_signatures(native, original, name):
    assert inspect.signature(getattr(native, name)) == inspect.signature(getattr(original, name))


@pytest.fixture(scope='module')
def contingency_float_reference():
    # default_call uses the same bounded six-label partition for every smoke
    # shape/worker row. Keep the original CSR, including its physical storage,
    # read-only by convention and check that each comparison leaves it intact.
    from label_pair_metrics_observer import observation
    cached = {}
    def reference(dtype):
        key = np.dtype(dtype).str
        if key not in cached:
            args, options = default_call('metrics.contingency_table', np.empty((2, 3), dtype))
            try:
                value = reference_metrics.contingency_table(*args, **options)
            except TypeError as error:
                cached[key] = (None, None, (type(error), str(error)))
            else:
                cached[key] = (value, observation(value, np), None)
        value, before, error = cached[key]
        if error is None:
            assert observation(value, np) == before
        return value, before, error
    return reference


def _manual_selection_pair(mode, args, options, original, native, monkeypatch):
    from matplotlib import pyplot as plt, widgets
    from matplotlib.backend_bases import MouseEvent

    vertices = [(1, 1), (8, 1), (8, 6), (1, 6)]
    lasso_callbacks = []

    def lasso_selector(ax, select):
        lasso_callbacks.append(select)

    def show(*, block):
        figure = plt.gcf()
        try:
            if mode == 'lasso':
                lasso_callbacks.pop()(vertices)
            else:
                figure.canvas.draw()
                ax = figure.axes[0]
                for x, y, button in [(*vertex, 1) for vertex in vertices] + [(1, 1, 3)]:
                    pixel_x, pixel_y = ax.transData.transform((x, y))
                    event = MouseEvent('button_press_event', figure.canvas, pixel_x, pixel_y, button)
                    event.xdata, event.ydata = x, y
                    figure.canvas.callbacks.process(event.name, event)
        finally:
            plt.close(figure)

    with monkeypatch.context() as patch:
        patch.setattr(plt, 'show', show)
        if mode == 'lasso':
            patch.setattr(widgets, 'LassoSelector', lasso_selector)
        return original(*args, **options), native(*args, **options)


@pytest.mark.parametrize('native,original,name,dtype,shape', VALUE_CASES,
                         ids=[f'{n.__name__}.{name}-{np.dtype(dtype).name}-{shape}'
                              for n, _, name, dtype, shape in VALUE_CASES])
def test_every_native_function(native, original, name, dtype, shape, monkeypatch, contingency_float_reference):
    rng = np.random.default_rng(15)
    api = native.__name__.split('.', 1)[1]+'.'+name
    a = rng.integers(0, 256, (*shape, 3) if needs_color_input(api) else shape, dtype=np.uint8)
    if api == 'util.random_noise' and dtype == np.uint16:
        a = a.astype(np.uint16) * 257
    elif api in (*THINNING_FUNCTIONS, *HULL_FUNCTIONS, *HOUGH_FUNCTIONS, *MEDIAL_FUNCTIONS, *ISOTROPIC_FUNCTIONS) and dtype == np.bool_:
        a = a >= 128
    elif dtype != np.uint8:
        a = (a/255).astype(dtype)
    if np.dtype(dtype).name not in native_dtypes(api):
        if api == 'segmentation.join_segmentations':
            from crop_observer import encode

            args, options = default_call(api, a)
            before = encode((args, options), np), np.geterr(), np.geterrcall(), np.getbufsize()
            with pytest.raises(TypeError) as expected:
                getattr(original, name)(*args, **options)
            with pytest.raises(TypeError) as actual:
                getattr(native, name)(*args, **options)
            assert str(actual.value) == str(expected.value)
            assert (encode((args, options), np), np.geterr(), np.geterrcall(), np.getbufsize()) == before
            return
        if api == 'metrics.contingency_table':
            # Float labels use the declared SciPy structural CSR suffix, not
            # the integer native counting entry or whole-function fallback.
            from label_pair_metrics_observer import observation
            args, options = default_call(api, a)
            before = observation(args, np)
            expected, expected_before, error = contingency_float_reference(dtype)
            assert inspect.isbuiltin(xx._core.label_pair_counts_preweighted)
            monkeypatch.setattr(xx._core, 'label_pair_counts_preweighted',
                                lambda *a, **k: pytest.fail('float labels reached native counts'))
            if error is not None:
                with pytest.raises(error[0]) as actual_error:
                    getattr(native, name)(*args, **options)
                assert str(actual_error.value) == error[1]
            else:
                actual = getattr(native, name)(*args, **options)
                assert_default_parity(api, np.dtype(dtype), actual, expected, image=a)
                assert observation(expected, np) == expected_before
            assert observation(args, np) == before
            return
        if api=='metrics.variation_of_information':
            # Nominal float image descriptors select a valid captured integer
            # label partition. Invalid floating-label errors are tested separately.
            from label_pair_metrics_observer import observation
            args,options=default_call(api,a);before=observation(args,np)
            assert all(value.dtype.kind in 'iu' for value in args)
            assert all(value.dtype==np.dtype('int16') for value in args)
            expected=getattr(original,name)(*args,**options)
            counts=xx._core.label_pair_counts_preweighted;calls=[]
            assert inspect.isbuiltin(counts)
            def owned_counts(*values,**kwargs):
                calls.append(1);return counts(*values,**kwargs)
            monkeypatch.setattr(xx._core,'label_pair_counts_preweighted',owned_counts)
            actual=getattr(native,name)(*args,**options)
            assert calls==[1]
            assert_default_parity(api,np.dtype(dtype),actual,expected,image=a)
            assert observation(args,np)==before
            return
        if api=='draw.set_color':
            args,options=default_call(api,a)
            with pytest.raises(NotImplementedError):getattr(native,name)(*args,**options)
            return
        if api == 'util.map_array':
            args,options=default_call(api,a)
            with pytest.raises(TypeError) as expected:getattr(original,name)(*args,**options)
            with pytest.raises(TypeError) as actual:getattr(native,name)(*args,**options)
            assert str(actual.value)==str(expected.value)
            return
        if api == 'measure.moments_normalized':
            # Integer output cannot store the source's required low-order NaN.
            # Safe 4x4 geometry reaches that error; it is not numeric credit.
            args, options = default_call(api, a)
            with pytest.raises(ValueError) as expected:getattr(original, name)(*args, **options)
            with pytest.raises(ValueError) as actual:getattr(native, name)(*args, **options)
            assert str(actual.value) == str(expected.value)
            return
        if api in ('morphology.remove_small_objects','morphology.remove_small_holes','segmentation.relabel_sequential','measure.regionprops'):
            # These integer-only algorithms preserve original defined dtype
            # rejection; this is separate from successful default-case dtypes.
            with pytest.raises(TypeError) as expected:getattr(original,name)(a)
            with pytest.raises(TypeError) as actual:getattr(native,name)(a)
            assert str(actual.value)==str(expected.value)
            return
        if api=='transform.ifrt2':
            args,options=default_call(api,a)
            with pytest.raises(TypeError)as expected:getattr(original,name)(*args,**options)
            with pytest.raises(type(expected.value))as actual:getattr(native,name)(*args,**options)
            assert actual.value.args==expected.value.args
            return
        if api in ('segmentation.mark_boundaries','feature.draw_multiblock_lbp'):
            args,options=default_call(api,a)
            with pytest.raises((TypeError,ValueError))as expected:getattr(original,name)(*args,**options)
            with pytest.raises(type(expected.value))as actual:getattr(native,name)(*args,**options)
            assert str(actual.value)==str(expected.value)
            return
        with pytest.raises(NotImplementedError):
            getattr(native, name)(a)
        return
    args, options = default_call(api,a)
    if api in ('morphology.diameter_opening', 'morphology.diameter_closing'):
        digest = hashlib.sha256(a.tobytes()).digest()
        key = (api, a.dtype.str, a.shape, digest, tuple(sorted(options.items())))
        if key not in _DIAMETER_REFERENCES:
            _DIAMETER_REFERENCES[key] = getattr(original, name)(*args, **options)
        expected = _DIAMETER_REFERENCES[key]

        err_before = np.geterr()
        actual = getattr(native, name)(*args, **options)
        assert hashlib.sha256(a.tobytes()).digest() == digest, f"{name} mutated its input"
        assert np.geterr() == err_before, f"{name} changed NumPy's error policy"

        assert actual.dtype == expected.dtype
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=a)
        return
    if api in _OWNED_ARRAY_ENTRIES:
        stock = getattr(original, name)
        expected = stock(*args, **options)
        entry = getattr(xx._core, _OWNED_ARRAY_ENTRIES[api])
        assert inspect.isbuiltin(entry) and entry.__module__ == 'slimcv._core'
        returns = []

        def trace(frame, event, value):
            if event == 'call' and frame.f_code is stock.__code__:
                pytest.fail('bounded native call entered the stock public implementation')
            if event == 'c_return' and value is entry:
                returns.append(value)

        previous = sys.getprofile()
        try:
            sys.setprofile(trace)
            actual = getattr(native, name)(*args, **options)
        finally:
            sys.setprofile(previous)
        assert returns == [entry]
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=args)
        return
    if api in ('segmentation.mark_boundaries','feature.draw_multiblock_lbp'):
        expected=getattr(original,name)(*args,**options)
        actual=getattr(native,name)(*args,**options)
        assert_default_parity(api,np.dtype(dtype),actual,expected,image=a)
        return
    if api in ('util.slice_along_axes', 'util.view_as_blocks', 'util.view_as_windows',
               'util.crop', 'util.regular_grid', 'segmentation.join_segmentations'):
        from crop_observer import encode

        before = encode((args, options), np)
        reference_args, reference_options = default_call(api, a)
        expected = getattr(original, name)(*reference_args, **reference_options)
        actual = getattr(native, name)(*args, **options)
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=a)
        if name in ('slice_along_axes', 'view_as_blocks', 'view_as_windows', 'crop'):
            assert np.shares_memory(actual, args[0]) and actual is not args[0]
        if name == 'crop':
            assert actual.ctypes.data == args[0].ctypes.data and actual.base is args[0].base
        assert encode((args, options), np) == before
        return
    if api=='draw.set_color':
        expected=set_color_default_result(getattr(original,name),args,options)
        actual=set_color_default_result(getattr(native,name),args,options)
        assert_default_parity(api,np.dtype(dtype),actual,expected,image=a)
        return
    if api in ('feature.plot_matched_features', 'filters.try_all_threshold',
               'future.manual_polygon_segmentation', 'future.manual_lasso_segmentation', 'graph.show_rag'):
        if importlib.util.find_spec('matplotlib') is None:
            if api in ('feature.plot_matched_features', 'graph.show_rag'):
                # Compare fallback/missing matplotlib ImportError parity
                with pytest.raises((ImportError, ModuleNotFoundError)):
                    getattr(original, name)(*args, **options)
                with pytest.raises((ImportError, ModuleNotFoundError)):
                    getattr(native, name)(*args, **options)
                return
            with pytest.raises(NotImplementedError, match='fallback is disabled'):
                getattr(native, name)(*args, **options)
            xx.set_fallback_enabled(True)
            try:
                with pytest.warns(xx.FallbackWarning), pytest.raises(ImportError):
                    getattr(native, name)(*args, **options)
            finally:
                xx.set_fallback_enabled(False)
            return
    if api in ('feature.fisher_vector', 'feature.learn_gmm'):
        if importlib.util.find_spec('sklearn') is None:
            with pytest.raises(NotImplementedError, match='fallback is disabled'):
                getattr(native, name)(*args, **options)
            xx.set_fallback_enabled(True)
            try:
                with pytest.warns(xx.FallbackWarning), pytest.raises((ImportError, ModuleNotFoundError)):
                    getattr(native, name)(*args, **options)
            finally:
                xx.set_fallback_enabled(False)
            return
    if api == 'feature.plot_matched_features':
        import copy
        orig_args, orig_opts = args, {**options, 'ax': copy.deepcopy(options['ax'])}
        assert getattr(original, name)(*orig_args, **orig_opts) is getattr(native, name)(*args, **options) is None
        assert options['ax'].calls == orig_opts['ax'].calls
        return
    if api == 'filters.try_all_threshold':
        from matplotlib import pyplot as plt
        expected_fig, expected_axes = getattr(original, name)(*args, **options)
        actual_fig, actual_axes = getattr(native, name)(*args, **options)
        try:
            assert [ax.get_title() for ax in actual_axes] == [ax.get_title() for ax in expected_axes]
        finally:
            plt.close(expected_fig)
            plt.close(actual_fig)
        return
    if api in ('future.manual_polygon_segmentation', 'future.manual_lasso_segmentation'):
        mode = 'polygon' if 'polygon' in api else 'lasso'
        expected, actual = _manual_selection_pair(
            mode, args, options, getattr(original, name), getattr(native, name), monkeypatch)
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=a)
        return
    if api == 'graph.show_rag':
        from matplotlib import pyplot as plt
        fig, (ax0, ax1) = plt.subplots(1, 2)
        try:
            e_col = getattr(original, name)(*args, ax=ax0, **options)
            a_col = getattr(native, name)(*args, ax=ax1, **options)
            np.testing.assert_array_equal(a_col.get_segments(), e_col.get_segments())
        finally:
            plt.close(fig)
        return
    if api == 'io.imsave':
        import tempfile
        with tempfile.TemporaryDirectory() as tmpd:
            p1 = f'{tmpd}/orig.pgm'
            p2 = f'{tmpd}/nat.pgm'
            getattr(original, name)(p1, args[1], check_contrast=False)
            getattr(native, name)(p2, args[1], check_contrast=False)
            np.testing.assert_array_equal(reference_io.imread(p2), reference_io.imread(p1))
        return
    if api in ('draw.polygon_perimeter', 'draw.rectangle_perimeter') and importlib.util.find_spec('matplotlib') is None:
        with pytest.raises(ImportError, match='requires "matplotlib'):
            getattr(original, name)(*args, **options)
        actual = getattr(native, name)(*args, **options)
        assert type(actual) is tuple and len(actual) == 2
        assert all(isinstance(coord, np.ndarray) and coord.dtype == np.dtype(np.intp) and coord.flags.owndata for coord in actual)
        return
    if api in ('restoration.denoise_wavelet', 'restoration.estimate_sigma') and importlib.util.find_spec('pywt') is None:
        with pytest.raises(ImportError, match='PyWavelets'):
            getattr(original, name)(*args, **options)
        actual = getattr(native, name)(*args, **options)
        if api == 'restoration.denoise_wavelet':
            assert isinstance(actual, np.ndarray) and actual.shape == a.shape and actual.dtype == np.dtype(dtype)
            assert np.isfinite(actual).all()
        else:
            assert isinstance(actual, (float, np.floating)) and np.isfinite(actual)
        return
    if api in ('io.load_sift', 'io.load_surf'):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpd:
            key = f'{tmpd}/feat.key'
            with open(key, 'w', encoding='utf-8') as stream:
                if api == 'io.load_sift':
                    stream.write('1 2\n1.0 2.0 1.5 0.1 10 20\n')
                else:
                    stream.write('3\n1\n-1 .125 2 3 4 5 6 7\n')
            expected = getattr(original, name)(key)
            actual = getattr(native, name)(key)
            assert actual.dtype == expected.dtype
            for field in expected.dtype.names:
                np.testing.assert_allclose(actual[field], expected[field])
        return
    if api == 'io.imread_collection_wrapper':
        cam = reference_io.imread.__globals__.get('camera')
        import skimage
        cam = str(Path(skimage.__file__).resolve().parent / 'data' / 'camera.png')
        w_orig = getattr(original, name)(reference_io.imread)
        w_nat = getattr(native, name)(xx.io.imread)
        assert_default_parity('io.imread_collection', np.dtype(dtype), w_nat([cam]), w_orig([cam]))
        return
    if api == 'io.pop':
        expected_push = reference_io.push(a)
        expected = reference_io.pop()
        xx.io.push(a)
        actual = xx.io.pop()
        assert expected_push is None
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=a)
        return
    if api == 'io.push':
        assert getattr(native, name)(*args, **options) is None
        popped = xx.io.pop()
        np.testing.assert_array_equal(popped, args[0])
        return
    try:
        expected = getattr(original, name)(*args,**options)
    except (IndexError,ValueError,RuntimeError) as error:
        # Some valid images have no converged threshold. Match the reference's
        # algorithm failure just as we match its successful numerical output.
        with pytest.raises(type(error)) as actual_error:
            getattr(native, name)(*args,**options)
        assert str(actual_error.value)==str(error)
        return
    actual = getattr(native, name)(*args,**options)
    if api=='segmentation.find_boundaries' or api in ('metrics.adapted_rand_error','metrics.contingency_table'):
        assert_default_parity(api,np.dtype(dtype),actual,expected,image=a);return
    if api=='segmentation.relabel_sequential':
        # Compare sparse mapping vectors without dense ArrayMap conversion.
        assert type(actual) is type(expected) is tuple and len(actual)==3
        np.testing.assert_array_equal(actual[0],expected[0])
        assert actual[0].dtype==expected[0].dtype
        for value,reference in zip(actual[1:],expected[1:]):
            assert type(value).__name__==type(reference).__name__=='ArrayMap'
            assert not type(value).__module__.startswith('skimage.')
            for field in ('in_values','out_values'):
                np.testing.assert_array_equal(getattr(value,field),getattr(reference,field))
                assert getattr(value,field).dtype==getattr(reference,field).dtype
        return
    if name=='rank_order' or api=='morphology.max_tree':
        assert type(actual) is type(expected) is tuple and len(actual)==len(expected)==2
        for value,reference in zip(actual,expected):
            assert value.dtype==reference.dtype and value.shape==reference.shape
            np.testing.assert_array_equal(value,reference)
        return
    if api in ('transform.order_angles_golden_ratio', 'measure.pearson_corr_coeff',
               'metrics.hausdorff_distance', 'metrics.hausdorff_pair', 'draw.ellipsoid_stats',
               'segmentation.expand_labels', *HAAR_FUNCTIONS):
        assert_default_parity(api, np.dtype(dtype), actual, expected)
        return
    if api in _FINAL477_APIS:
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=a)
        return
    if api in (*PYRAMID_GENERATOR_FUNCTIONS, 'measure.find_contours', 'draw.random_shapes', 'util.random_noise'):
        assert_default_parity(api, np.dtype(dtype), actual, expected, image=a)
        return
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    assert_default_parity(api,np.dtype(dtype),actual,expected,
                          image=args if api == 'measure.mesh_surface_area' else args[0] if api in DERIVED_MOMENTS_FUNCTIONS or api in COORDS_MOMENTS_FUNCTIONS or api == 'measure.perimeter' or api == 'measure.euler_number' else a)


@pytest.mark.parametrize('name', ['sobel', 'prewitt', 'scharr'])
@pytest.mark.parametrize('axis', [0, 1])
def test_gradient_axes(name, axis):
    a = np.random.default_rng(0).random((17, 23), dtype=np.float32)
    np.testing.assert_allclose(getattr(xx.filters, name)(a, axis=axis),
                               getattr(reference_filters, name)(a, axis=axis), rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize('axis', [-3, -2, -1, 0, 1, 2])
def test_channel_axes(axis):
    a = np.random.default_rng(0).random((13, 17))
    rgb = xx.color.gray2rgb(a, channel_axis=axis)
    np.testing.assert_array_equal(rgb, reference_color.gray2rgb(a, channel_axis=axis))
    np.testing.assert_allclose(xx.color.rgb2gray(rgb, channel_axis=axis),
                               reference_color.rgb2gray(rgb, channel_axis=axis), atol=2e-13)


@pytest.mark.parametrize('signed', [False, True])
def test_invert_signed_and_nonfinite(signed):
    a = np.array([[0.0, -0.0, np.inf, -np.inf, np.nan, -1, 2]])
    expected = reference_util.invert(a, signed)
    actual = xx.util.invert(a, signed)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def test_pipeline_can_swap_backend():
    a = np.random.default_rng(0).integers(0, 256, (37, 41, 3), dtype=np.uint8)
    def pipeline(backend):
        gray = backend.color.rgb2gray(a)
        smooth = backend.filters.gaussian(gray, 1.2, mode='reflect')
        edges = backend.filters.scharr(smooth, axis=0)
        return backend.morphology.opening(edges > backend.filters.threshold_mean(edges))
    np.testing.assert_array_equal(pipeline(xx), pipeline(skimage))


def test_explicit_fallback_for_unsupported_options():
    a = np.arange(81, dtype=np.uint16).reshape(9, 9)
    actual = xx.filters.gaussian(a, mode='wrap')
    np.testing.assert_allclose(actual, reference_filters.gaussian(a, mode='wrap'),rtol=2e-13,atol=2e-13)
    out = np.empty(a.shape)
    result = xx.filters.gaussian(a, out=out)
    assert result is out
    np.testing.assert_allclose(out, reference_filters.gaussian(a),rtol=2e-13,atol=2e-13)
    xx.set_fallback_enabled(True)
    with pytest.warns(xx.FallbackWarning):
        actual = xx.filters.threshold_otsu(a, nbins=32)
    assert actual == reference_filters.threshold_otsu(a, nbins=32)


def test_upstream_adapter_obeys_fallback_policy():
    from slimcv._compat import module_attribute
    a = np.arange(9.0).reshape(3, 3)
    # Exercise the upstream adapter directly so adding native algorithms never
    # turns this policy check into an assertion that a function must stay unported.
    upstream = module_attribute('filters', 'median')
    with pytest.raises(NotImplementedError):
        upstream(a)
    xx.set_fallback_enabled(True)
    with pytest.warns(xx.FallbackWarning):
        actual = upstream(a)
    np.testing.assert_array_equal(actual, reference_filters.median(a))


def test_mask_sequence_axis_and_histogram_fallback():
    xx.set_fallback_enabled(True)
    a = np.arange(81.0).reshape(9, 9)
    mask = a > 10
    with pytest.warns(xx.FallbackWarning):
        actual = xx.filters.sobel(a, mask, axis=[0, 1], mode='nearest')
    np.testing.assert_array_equal(actual, reference_filters.sobel(a, mask, axis=[0, 1], mode='nearest'))
    hist = np.histogram(a, bins=16)
    hist = (hist[0], (hist[1][:-1]+hist[1][1:])/2)
    with pytest.warns(xx.FallbackWarning):
        actual = xx.filters.threshold_otsu(hist=hist)
    assert actual == reference_filters.threshold_otsu(hist=hist)
    # Preserve 0.26's handling of negative axes instead of normalizing it.
    with pytest.warns(xx.FallbackWarning):
        actual = xx.filters.sobel(a, axis=-1)
    np.testing.assert_array_equal(actual, reference_filters.sobel(a, axis=-1))


def test_integral_pipeline_can_swap_backend():
    image=np.random.default_rng(545).integers(0,256,(37,41,3),dtype=np.uint8)
    def pipeline(backend):
        gray=backend.color.rgb2gray(image)
        smooth=backend.filters.gaussian(gray,.75)
        return backend.transform.integral_image(smooth)
    actual,expected=pipeline(xx),pipeline(skimage)
    assert actual.dtype==expected.dtype and actual.strides==expected.strides
    np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=2e-13)


def test_installed_haar_pipeline_can_swap_backend():
    from slimcv import _draw_haar_like_feature, _haar_like_features

    assert xx.feature.draw_haar_like_feature is _draw_haar_like_feature.draw_haar_like_feature
    assert xx.feature.haar_like_feature is _haar_like_features.haar_like_feature
    assert xx.feature.haar_like_feature_coord is _haar_like_features.haar_like_feature_coord
    image = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    integral = np.array([[1, 3], [4, 10]], dtype=np.uint16)

    def pipeline(backend):
        coordinates, kinds = backend.haar_like_feature_coord(2, 2, 'type-4')
        drawn = backend.draw_haar_like_feature(image, 0, 0, 2, 2, coordinates, rng=739)
        values = backend.haar_like_feature(integral, 0, 0, 2, 2, kinds, coordinates)
        return drawn, values, (coordinates, kinds)

    previous = xx.set_fallback_enabled(False)
    try:
        actual, expected = pipeline(xx.feature), pipeline(reference_feature)
        for api, value, reference in zip(HAAR_FUNCTIONS, actual, expected):
            assert_default_parity(api, image.dtype, value, reference)
    finally:
        xx.set_fallback_enabled(previous)


def test_map_array_byte_lookup_aliasing_and_shape_warning():
    storage = np.arange(56, dtype=np.uint8)
    indices = storage[2:26].reshape(4, 6)
    output = np.ndarray(indices.shape, dtype=np.uint16, buffer=storage, offset=3)
    keys = np.array([3, 17, 3, 255], dtype=np.uint8)[::-1]
    values = output.ravel()[6:2:-1]
    values[:] = [65535, 41, 1025, 32769]
    table = np.zeros(256, np.uint16)
    for key, value in zip(keys, values):
        table[key] = value
    expected = table[indices]
    before = storage.copy()

    with warnings.catch_warnings(record=True) as reference_notices:
        warnings.simplefilter('always')
        view = output.view()
        view.shape = (-1,)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        result = xx.util.map_array(indices, keys, values, out=output)
    assert [(w.category, str(w.message)) for w in notices] == [
        (w.category, str(w.message)) for w in reference_notices]
    assert result is output
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(storage[:3], before[:3])
    np.testing.assert_array_equal(storage[3 + output.nbytes:], before[3 + output.nbytes:])

    overlapping = np.ndarray((indices.size,), np.uint16, buffer=storage, strides=(1,))
    before = storage.copy()
    with pytest.raises(ValueError, match='overlapping map output'):
        xx.util.map_array(indices.ravel(), keys, values, out=overlapping)
    np.testing.assert_array_equal(storage, before)


def test_slice_default_axes_indexes_once_before_copy_truth(monkeypatch):
    image = np.arange(20).reshape(4, 5)
    events = []
    original = xx._core.util_slice_view

    def view(array, slices):
        events.append('index')
        return original(array, slices)

    class Copy:
        def __bool__(self):
            events.append('copy')
            return True

    monkeypatch.setattr(xx._core, 'util_slice_view', view)
    assert xx.util.slice_along_axes(image, [], copy=Copy()) is image and not events
    result = xx.util.slice_along_axes(image, [(-3, -1)], copy=Copy())
    assert events == ['index', 'copy']
    np.testing.assert_array_equal(result, image[1:3])
    assert result.flags.owndata
    with pytest.raises(ZeroDivisionError):
        xx.util.slice_along_axes(image[:0], ((-1, 0),), copy=Copy())
    with pytest.raises(ValueError, match='More .* than available axes'):
        xx.util.slice_along_axes(image, [(0, 1)] * 3, copy=Copy())
    assert events == ['index', 'copy']


def test_crop_zero_preserves_view_scalar_and_copy_protocol(monkeypatch):
    image = np.arange(30, dtype=np.int16).reshape(6, 5)[1:5]
    image.flags.writeable = False
    original = xx._core.crop_view
    indices = []

    def view(array, slices):
        indices.append(slices)
        return original(array, slices)

    with monkeypatch.context() as patch:
        patch.setattr(xx._core, 'crop_view', view)
        result = xx.util.crop(image, 0, order=object())
    assert indices == [(slice(None), slice(None))]
    assert result is not image and result.base is image.base
    assert result.strides == image.strides and not result.flags.writeable
    np.testing.assert_array_equal(result, image)
    scalar = xx.util.crop(np.array(7, np.int16), 0)
    assert type(scalar) is np.int16 and scalar == 7
    calls = []

    class Copy:
        def __bool__(self):
            calls.append(True)
            return True

    copied = xx.util.crop(image, 0, copy=Copy(), order='F')
    assert calls == [True] and copied.flags.owndata and copied.flags.f_contiguous
    np.testing.assert_array_equal(copied, image)


@pytest.mark.parametrize('coordinates', [
    (0, 0, 0, 0), (-3, 6, 3, 3), (0, 0, 2, 4), (2, 4, 0, 0),
    (True, np.int16(3), 5, np.uint8(1)),
])
def test_line_integer_views_and_endpoint_ties(coordinates):
    actual = xx.draw.line(*coordinates)
    expected = reference_draw.line(*coordinates)
    assert type(actual) is tuple and len(actual) == 2
    for values, reference in zip(actual, expected):
        np.testing.assert_array_equal(values, reference)
        assert values.dtype == np.intp and values.flags.writeable and not values.flags.owndata
        assert type(values.base) is memoryview
    actual[0][0] = 19
    assert actual[1][0] == coordinates[1]


@pytest.mark.parametrize('coordinate', [1 << 100, object()])
def test_line_outside_native_coordinates_calls_provider_once(coordinate, monkeypatch):
    from skimage.draw import _draw
    calls = []
    marker = object()

    def provider(*args):
        calls.append(args)
        return marker

    monkeypatch.setattr(_draw, '_line', provider)
    assert xx.draw.line(coordinate, 1, 2, 3) is marker
    assert calls == [(coordinate, 1, 2, 3)]


@pytest.mark.parametrize('rank', [2, 3])
def test_regionprops_slice_geometry_and_mutable_public_region(rank):
    labels = np.array([[0, 3, 0, 0], [1, 3, 0, 1], [0, 0, 0, 0]], dtype=np.int16)
    if rank == 3:
        labels = np.stack((labels, labels))
    prepare = xx._core.regionprops_state_prepare
    _, bounds = prepare(labels)
    _, geometry = prepare(labels, as_slices=True)
    _, again = prepare(labels, as_slices=True)
    expected = [(label, tuple(slice(a, b) for a, b in zip(start, stop))) for label, start, stop in bounds]
    assert geometry == again == expected and [label for label, _ in geometry] == [1, 3]
    for (_, slices), (_, others) in zip(geometry, again):
        assert slices is not others and all(a is not b and a.step is None for a, b in zip(slices, others))
    options = dict(cache=False, spacing=(2,) * rank, offset=(1,) * rank)
    actual = xx.measure.regionprops(labels, **options)
    reference = reference_measure.regionprops(labels, **options)
    assert [(p.label, p.slice) for p in actual] == expected
    assert actual[0]._label_image is labels
    for regions in (actual, reference):
        regions[0].label = regions[1].label
        regions[0].slice = regions[1].slice
    np.testing.assert_array_equal(actual[0].image, reference[0].image)
    np.testing.assert_array_equal(actual[0].coords, reference[0].coords)
