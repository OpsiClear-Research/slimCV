"""Every native public function versus original scikit-image, strict dispatch."""
from run import measure
import argparse
from contextlib import nullcontext
import fnmatch
from datetime import datetime, timezone
from provenance import source_fingerprint
import importlib
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import warnings

_TESTS_DIR = str(Path(__file__).resolve().parents[1] / 'tests')
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import numpy as np
import skimage
import slimcv as xx
from _coverage_catalog import euler_default_error, polygon_default_error, mesh_default_error, profile_default_error, blur_default_error, compare_default_error, level_set_default_error, map_array_default_error, label_points_default_error, unique_rows_default_error, regular_seeds_default_error, LEVEL_SET_FUNCTIONS
from _coverage_catalog import native_functions, native_dtypes, execution_kind, needs_color_input, default_call, parity_tolerance, MOMENTS_FUNCTIONS, DERIVED_MOMENTS_FUNCTIONS, COORDS_MOMENTS_FUNCTIONS, moments_default_error, shannon_default_error, block_default_error, crofton_default_error, perimeter_default_error
from _coverage_catalog import montage_default_error, DRAW_COORDINATE_FUNCTIONS, draw_default_error, draw_polygon_default_error
from _coverage_catalog import PYRAMID_FUNCTIONS, PYRAMID_GENERATOR_FUNCTIONS, assert_default_parity, util_metadata_default_error
from _coverage_catalog import HOUGH_FUNCTIONS, ISOTROPIC_FUNCTIONS, MEDIAL_FUNCTIONS
from _coverage_catalog import set_color_default_result, set_color_default_error, label_pair_default_error, find_boundaries_default_error
from _coverage_catalog import ROLLING_KERNEL_FUNCTIONS, rolling_kernel_default_error, approximate_polygon_default_error, subdivide_polygon_default_error, regionprops_default_error, line_nd_default_error, ellipsoid_default_error
from _coverage_catalog import (
    BMP_CASES, DESCRIPTOR_WIDTHS, FILE_CASES, LOCAL_ARGUMENTS, MANUAL_CASES, STACK_CASES,
    MAX_TREE_PATHS, RANK_CANONICAL_FUNCTIONS, RANK_IDENTITY_ALIASES,
    figure_batch, paired_default_calls, stack_batch,
)


def select_apis(apis, modules=None, patterns=None):
    apis = [api for api in apis if modules is None or api.rsplit('.', 1)[0] in modules]
    if patterns:
        selected = set()
        for pattern in patterns:
            matches = [api for api in apis if fnmatch.fnmatchcase(api, pattern)]
            if not matches:
                raise ValueError(f'API pattern {pattern!r} matches no registered entry points in selected modules')
            selected.update(matches)
        apis = [api for api in apis if api in selected]
    if not apis:
        raise ValueError('module selection matches no registered entry points')
    return apis


def dtype_metadata(value):
    if isinstance(value,(tuple,list)):return [dtype_metadata(item) for item in value]
    if type(value).__name__=='ArrayMap':
        return {field:dtype_metadata(getattr(value,field)) for field in ('in_values','out_values')}
    dtype=getattr(value,'dtype',None)
    metadata=getattr(dtype,'metadata',None)
    return None if metadata is None else dict(metadata)


def comparison_error(actual,expected,rtol,atol):
    if isinstance(expected,(tuple,list)):
        assert type(actual) is type(expected) and len(actual)==len(expected)
        return max((comparison_error(a,e,rtol,atol) for a,e in zip(actual,expected)),default=0.)
    if isinstance(expected, dict):
        assert type(actual) is type(expected) is dict and list(actual) == list(expected)
        return max((comparison_error(actual[k], expected[k], rtol, atol) for k in expected), default=0.)
    if type(expected).__name__=='ArrayMap':
        assert type(actual).__name__==type(expected).__name__
        return max(comparison_error(getattr(actual,field),getattr(expected,field),rtol,atol)
                   for field in ('in_values','out_values'))
    a,e=np.asarray(actual),np.asarray(expected)
    assert a.dtype==e.dtype and a.shape==e.shape
    np.testing.assert_allclose(a,e,rtol=rtol,atol=atol)
    return float(np.max(np.abs(a.astype(float)-e.astype(float)))) if a.size else 0.


# The coverage driver also uses the catalog runner for cases with paired fixtures.
PAIRED_CASES = (*FILE_CASES, *STACK_CASES, *LOCAL_ARGUMENTS, *MANUAL_CASES,
                'data.file_hash', 'io.concatenate_images', 'future.predict_segmenter')
VIEW_CHECKS = ('morphology.mirror_footprint', 'util.slice_along_axes', 'util.view_as_blocks',
               'util.view_as_windows', 'util.crop')
# Only deterministic, single-array defaults. Do not infer a comparison policy
# from the return type: e.g. label permutations can denote the same partition.
EXACT_CHECKS = (
    *RANK_CANONICAL_FUNCTIONS, *RANK_IDENTITY_ALIASES,
    'morphology.footprint_rectangle', 'morphology.diamond', 'morphology.disk', 'morphology.ball',
    'morphology.ellipse', 'morphology.octagon', 'morphology.octahedron', 'morphology.star',
    'morphology.footprint_from_sequence', 'morphology.erosion', 'morphology.dilation',
    'morphology.opening', 'morphology.closing', 'morphology.white_tophat', 'morphology.black_tophat',
    'morphology.binary_erosion', 'morphology.binary_dilation', 'morphology.binary_opening',
    'morphology.binary_closing', 'filters.apply_hysteresis_threshold', 'filters.median',
    'util.invert', 'util.img_as_ubyte', 'util.img_as_uint', 'util.img_as_int',
    'util.img_as_bool',
)
NUMERIC_CHECKS = (
    'filters.threshold_mean', 'filters.filter_forward', 'color.xyz_tristimulus_values',
    'restoration.denoise_invariant', 'restoration.cycle_spin',
    'filters.gaussian', 'filters.difference_of_gaussians', 'filters.unsharp_mask',
    'filters.sobel', 'filters.sobel_h', 'filters.sobel_v', 'filters.prewitt', 'filters.prewitt_h',
    'filters.prewitt_v', 'filters.scharr', 'filters.scharr_h', 'filters.scharr_v',
    'filters.laplace', 'filters.roberts', 'filters.roberts_pos_diag', 'filters.roberts_neg_diag',
    'filters.farid', 'filters.farid_h', 'filters.farid_v', 'filters.correlate_sparse',
)


class NativeUnsupported(NotImplementedError):
    """Only an unsupported native public call is a fallback, not a broken reference."""


def _check_output_structure(actual, expected):
    """Prevent broadcasting and dtype coercion in the shared numerical comparisons."""
    if isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError('output sequence type or length differs')
        for value, reference in zip(actual, expected):
            _check_output_structure(value, reference)
    elif isinstance(expected, np.ndarray) or np.isscalar(expected):
        a, e = np.asarray(actual), np.asarray(expected)
        if a.dtype != e.dtype or a.shape != e.shape:
            raise AssertionError('output shape or dtype differs')


def _verify_default(api, image, args, options, actual, expected):
    """Use the same domain-specific policies and inputs as the public parity suite."""
    if expected is None or actual is None:
        raise AssertionError(f'{api} needs an observable result for parity')
    if api == 'graph.pixel_graph':
        # The shared check densifies a pixels-by-pixels matrix (32 GiB at 256²).
        graph, nodes = actual
        original, indices = expected
        if type(graph).__name__ != type(original).__name__ or graph.shape != original.shape:
            raise AssertionError('pixel graph type or shape differs')
        np.testing.assert_array_equal(nodes, indices, strict=True)
        for field in ('indptr', 'indices', 'data'):
            np.testing.assert_array_equal(getattr(graph, field), getattr(original, field), strict=True)
        return dict(check='exact pixel nodes and CSR structure, dtypes and edge weights',
                    nodes=len(nodes), edges=int(graph.nnz))
    if api == 'segmentation.relabel_sequential':
        labels, forward, inverse = actual
        original, original_forward, original_inverse = expected
        np.testing.assert_array_equal(labels, original, strict=True)
        for mapping, reference in ((forward, original_forward), (inverse, original_inverse)):
            for field in ('in_values', 'out_values'):
                np.testing.assert_array_equal(getattr(mapping, field), getattr(reference, field), strict=True)
        return dict(check='exact relabeled image and both sparse mapping vectors')
    if api in ('filters.rank_order', 'morphology.max_tree'):
        if type(actual) is not tuple or len(actual) != 2:
            raise AssertionError('expected a pair of arrays')
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(value, reference, strict=True)
        return dict(check='exact shape, dtype and values of both arrays')
    if api == 'transform.order_angles_golden_ratio':
        # Both calls are already consumed, including in the timed arm.
        if len(expected) != 2 or any(type(index) is not np.int64 for index in (*actual, *expected)):
            raise AssertionError('expected two int64 angle indices')
        np.testing.assert_array_equal(actual, expected, strict=True)
        return dict(check='exact materialized int64 index sequence')
    if api == 'util.label_points':
        label_points_default_error(args[1], actual, expected)
        return dict(check='exact uint64 label mask and layout', shape=list(args[1]), points=len(args[0]))

    source = image
    if api in BOUNDED_DEFAULT_SIZES or api == 'measure.mesh_surface_area':
        source = args
    elif api in (*DERIVED_MOMENTS_FUNCTIONS, *COORDS_MOMENTS_FUNCTIONS,
                 'measure.perimeter', 'measure.euler_number'):
        source = args[0]
    _check_output_structure(actual, expected)
    assert_default_parity(api, image.dtype, actual, expected, image=source)
    if api in ('graph.rag_mean_color', 'graph.rag_boundary'):
        for left, right in ((actual.nodes, expected.nodes), (actual.edges, expected.edges)):
            for key in right:
                if left[key].keys() != right[key].keys():
                    raise AssertionError('region graph attribute keys differ')
                for name, value in right[key].items():
                    np.testing.assert_array_equal(left[key][name], value, strict=True)
        return dict(check='region graph nodes, edges and all node and edge attributes')
    if api == 'feature.learn_gmm':
        np.testing.assert_allclose(actual.covariances_, expected.covariances_, rtol=1e-9, atol=1e-12)
        return dict(check='fitted mixture weights, means and diagonal covariances', rtol=1e-9, atol=1e-12)
    if api == 'restoration.unsupervised_wiener':
        if actual[1].keys() != expected[1].keys():
            raise AssertionError('Wiener chain keys differ')
        for key, chain in expected[1].items():
            np.testing.assert_allclose(actual[1][key], chain, rtol=4e-6, atol=0)
        return dict(check='restored image and seeded Gibbs chains', rng=options['rng'],
                    image_rtol=1e-5, image_atol=1e-5, chain_rtol=4e-6, chain_atol=0)
    if api == 'restoration.calibrate_denoiser':
        value, reference = actual(image), expected(image)
        _check_output_structure(value, reference)
        np.testing.assert_allclose(value, reference, rtol=1e-5, atol=1e-5)
        return dict(check='returned denoisers on constant and fixture images', rtol=1e-5, atol=1e-5,
                    scope='same SlimCV denoise_tv_chambolle callback in both arms; application not timed')
    if api == 'transform.estimate_transform':
        return dict(check='fitted transform parameters', rtol=1e-10, atol=1e-10)
    if api == 'measure.regionprops':
        return dict(check='shared seven-property region and storage comparison')
    if api in (*MOMENTS_FUNCTIONS, *COORDS_MOMENTS_FUNCTIONS, *DERIVED_MOMENTS_FUNCTIONS,
               'measure.inertia_tensor', 'measure.inertia_tensor_eigvals'):
        return dict(check='shared cell-specific moment or inertia error bounds')
    return dict(check='shared per-API default parity policy', policy='assert_default_parity')


def _verify_catalog(api, image, actual, expected, args, original_args, options, reference, directory):
    evidence = {'status': 'passed'}
    if api in BMP_CASES:
        if api == 'io.imsave':
            # One independent decoder for both encoders. Never give credit for None == None.
            if actual is not None or expected is not None:
                raise AssertionError('unexpected imsave return value')
            actual, expected = (reference.imread(call[0]) for call in (args, original_args))
        elif api in ('io.imread_collection', 'io.imread_collection_wrapper'):
            if api == 'io.imread_collection_wrapper':
                path = str(directory / 'image.bmp')
                actual, expected = actual(path), expected(path)
            if len(actual) != 1 or len(expected) != 1:
                raise AssertionError('expected one BMP in each collection')
            actual, expected = actual[0], expected[0]
            evidence['scope'] = 'construction only; collection decoding checked outside timing'
        for decoded in (actual, expected):
            np.testing.assert_array_equal(decoded, image, strict=True)
        evidence.update(check='decoded pixels equal source', format='BMP', shape=list(image.shape),
                        dtype=image.dtype.name)
        if api == 'io.imsave':
            evidence['scope'] = 'BMP encoding and overwrite of separate temporary files; contrast check off'
    elif api in DESCRIPTOR_WIDTHS:
        width = DESCRIPTOR_WIDTHS[api]
        if expected.shape != (image.shape[0],) or expected['data'].shape != (image.shape[0], width):
            raise AssertionError('incorrect descriptor record count or width')
        np.testing.assert_array_equal(actual, expected, strict=True)
        evidence.update(check='exact structured dtype and all record fields', fields=list(expected.dtype.names),
                        records=len(expected), descriptor_width=width, descriptor_dtype=expected['data'].dtype.name,
                        file_bytes=Path(args[0]).stat().st_size)
    elif api in STACK_CASES:
        wanted = image if api == 'io.pop' else None
        if actual is not wanted or expected is not wanted:
            raise AssertionError(f'{api} returned the wrong object')
        evidence.update(check='LIFO, object identity and stack balance', setup='untimed per batch')
    elif api == 'graph.cut_normalized':
        labels, graph = args
        original_labels, original = original_args
        np.testing.assert_array_equal(labels, original_labels, strict=True)
        edges = list(original.edges())
        if len(graph.edges()) != len(edges):
            raise AssertionError('RAG edge counts differ')
        np.testing.assert_allclose([graph[i][j]['weight'] for i, j in edges],
                                   [original[i][j]['weight'] for i, j in edges], rtol=1e-12, atol=0)
        assert_default_parity(api, image.dtype, actual, expected)
        # Do not accept two equally trivial one-region results.
        if np.unique(expected).size != 2:
            raise AssertionError('expected two regions in the normalized cut')
        np.testing.assert_array_equal(expected == expected[0, 0], labels % 4 < 2)
        evidence.update(check='similarity RAG weights and partition up to label permutation',
                        nodes=len(original), edges=len(edges), regions=2, rng=options['rng'],
                        label_dtype=labels.dtype.name, shape=list(labels.shape),
                        scope='prebuilt per-library RAG; graph construction not timed')
    elif api == 'measure.ransac':
        np.testing.assert_array_equal(args[0], original_args[0], strict=True)
        assert_default_parity(api, image.dtype, actual, expected)
        np.testing.assert_array_equal(expected[1], np.arange(len(args[0])) % 4 != 0, strict=True)
        evidence.update(check='line origin, direction up to sign and exact Boolean inliers',
                        points=len(args[0]), inliers=int(np.count_nonzero(actual[1])), rng=options['rng'],
                        rtol=1e-10, atol=1e-10)
    elif api == 'measure.blur_effect':
        if type(actual) is not type(expected):
            raise AssertionError('blur scalar type differs')
        blur_default_error(args[0], actual, expected)
        evidence.update(check='exact scalar dtype and bits, including NaN', shape=list(expected.shape),
                        dtype=expected.dtype.name)
    elif api in VIEW_CHECKS:
        np.testing.assert_array_equal(actual, expected, strict=True)
        if (type(actual) is not type(expected) or actual.strides != expected.strides
                or actual.flags.writeable != expected.flags.writeable):
            raise AssertionError('view type, strides or writeability differ')
        # The two calls share their source. A reversed copy can have identical
        # values and strides without exposing writes to the original array.
        if not np.shares_memory(actual, args[0]) or actual.ctypes.data != expected.ctypes.data:
            raise AssertionError('view does not alias the same input location')
        evidence.update(check='exact shape, dtype, values, input alias, strides and writeability',
                        dtype=expected.dtype.name, shape=list(expected.shape), strides=list(expected.strides),
                        writeable=expected.flags.writeable)
    elif api in MANUAL_CASES:
        if expected.shape != image.shape[:2] or expected.any():
            raise AssertionError('unexpected segmentation with no selections')
        np.testing.assert_array_equal(actual, expected, strict=True)
        evidence.update(check='exact empty mask shape, dtype and values', shape=list(expected.shape),
                        reference_dtype=expected.dtype.name, native_dtype=actual.dtype.name,
                        scope='Agg reference GUI construction versus native empty selection; not interactive')
    elif api == 'future.fit_segmenter':
        np.testing.assert_array_equal(actual.data, expected.data, strict=True)
        np.testing.assert_array_equal(actual.labels, expected.labels, strict=True)
        evidence.update(check='exact classifier training data and labels')
    elif api == 'data.file_hash':
        if actual != expected:
            raise AssertionError('file hashes differ')
        evidence.update(check='matching file digest', file_bytes=Path(args[0]).stat().st_size)
    elif api in NUMERIC_CHECKS:
        a, e = np.asarray(actual), np.asarray(expected)
        if a.dtype != e.dtype or a.shape != e.shape:
            raise AssertionError('output shape or dtype differs')
        rtol, atol = parity_tolerance(api, image.dtype, image=image, expected=expected)
        np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
        evidence.update(check='shape, dtype and numerical values', rtol=float(rtol), atol=float(atol))
        if api.startswith('restoration.'):
            evidence['scope'] = 'same SlimCV denoise_tv_chambolle callback in both arms'
    elif api in PAIRED_CASES or api in EXACT_CHECKS:
        np.testing.assert_array_equal(actual, expected, strict=True)
        evidence.update(check='exact shape, dtype and values')
        if api == 'future.predict_segmenter':
            evidence['scope'] = 'same custom classifier callback in both arms; not native forest inference'
    else:
        evidence.update(_verify_default(api, image, args, options, actual, expected))
    return evidence


def _catalog_call(api, fn, args, options):
    if api == 'draw.set_color':
        return lambda: set_color_default_result(fn, args, options)
    if api in (*PYRAMID_GENERATOR_FUNCTIONS, 'transform.order_angles_golden_ratio'):
        return lambda: list(fn(*args, **options))
    return lambda: fn(*args, **options)


def measure_catalog_case(api, image, threads, repeat, target_ms):
    """Prepare one independently scoped pair and check declared results before timing."""
    if not __debug__:
        raise RuntimeError('catalog parity checks require Python assertions; run without -O')
    if api in (*MAX_TREE_PATHS, 'restoration.denoise_tv_bregman') and min(image.shape) < 4:
        raise ValueError(f'{api} reference requires both spatial axes >= 4')
    module, name = api.rsplit('.', 1)
    native = importlib.import_module('slimcv.' + module)
    reference = importlib.import_module('skimage.' + module)
    workspace = TemporaryDirectory(prefix='slimcv-bench-') if api in FILE_CASES else nullcontext()
    with workspace as root:
        directory = Path(root) if root is not None else None
        args, original, options = paired_default_calls(api, image, native, reference, directory=directory)
        if image.dtype.metadata and args and isinstance(args[0], np.ndarray) and not args[0].dtype.metadata:
            dtype = np.dtype(args[0].dtype, metadata=dict(image.dtype.metadata))
            args = (args[0].view(dtype), *args[1:])
            original = (original[0].view(dtype), *original[1:])
        ref_fn = _catalog_call(api, getattr(reference, name), original, options)
        nat_fn = _catalog_call(api, getattr(native, name), args, options)
        context = None
        if api in STACK_CASES:
            def context(fn, count):
                return stack_batch(api, reference if fn is ref_fn else native, image, count)
        elif api in MANUAL_CASES:
            def context(fn, count):
                return figure_batch() if fn is ref_fn else nullcontext()

        def probe(fn):
            with context(fn, 1) if context else nullcontext():
                return fn()

        expected = probe(ref_fn)
        try:
            actual = probe(nat_fn)
        except NotImplementedError as exc:
            raise NativeUnsupported(str(exc)) from exc
        verification = _verify_catalog(api, image, actual, expected, args, original, options, reference, directory)
        metadata = dtype_metadata(actual)
        if image.dtype.metadata and metadata != dtype_metadata(expected):
            raise AssertionError(f'{api} output metadata differs')
        del actual, expected
        if xx.get_num_threads() != threads:
            raise RuntimeError('SlimCV worker cap changed during preflight')
        # Sub-microsecond calls need tens of thousands of iterations. Each
        # result is released immediately; stack fixtures repeat references
        # to one image. Only GUI fixtures retain figures until batch cleanup.
        timing = measure(ref_fn, nat_fn, repeat, target_ms, batch_context=context,
                         max_loops=4 if api in MANUAL_CASES else 100_000)
        if xx.get_num_threads() != threads:
            raise RuntimeError('SlimCV worker cap changed during measurement')
        return {'backend': execution_kind(api), 'verification': verification,
                'output_dtype_metadata': metadata, **timing}


# Limits of the shared square defaults. Fixed family adapters keep their own recipes.
BOUNDED_DEFAULT_SIZES = {
    'graph.cut_normalized': (4, 1024),
    'feature.match_descriptors': (1, 256),
    'morphology.thin': (1, 512),
    'morphology.skeletonize': (1, 512),
    'morphology.convex_hull_image': (2, 512),
    'morphology.convex_hull_object': (2, 512),
    'transform.hough_circle': (1, 512),
    'transform.hough_line_peaks': (4, 511),
    'transform.hough_circle_peaks': (4, 256),
    'transform.hough_ellipse': (9, 64),
    'transform.probabilistic_hough_line': (4, 256),
    'morphology.medial_axis': (4, 192),
    'transform.hough_line': (4, 512),
    'restoration.denoise_bilateral': (4, 512),
    'measure.regionprops_table': (4, 512),
    'morphology.isotropic_erosion': (4, 512),
    'morphology.isotropic_dilation': (4, 512),
    'morphology.isotropic_opening': (4, 512),
    'morphology.isotropic_closing': (4, 512),
    'feature.corner_moravec': (5, 512),
}


def bounded_default_reason(api, size, tagged):
    minimum, maximum = BOUNDED_DEFAULT_SIZES[api]
    if not minimum <= size <= maximum:
        return f'Square size {size} is outside the bounded default ({minimum}–{maximum})'
    if tagged and api in (*HOUGH_FUNCTIONS, *MEDIAL_FUNCTIONS, *ISOTROPIC_FUNCTIONS,
                           'feature.corner_moravec', 'measure.regionprops_table'):
        return 'Tagged input requires compatibility'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtype-metadata',action='store_true',help='Attach and verify custom NumPy dtype tags')
    parser.add_argument('--sizes', nargs='+', type=int, default=[256, 1024])
    parser.add_argument('--threads', nargs='+', type=int, default=[1, 4])
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--modules', nargs='+', help='Benchmark only these registry modules; default covers all')
    parser.add_argument('--api', action='append', help='Repeatable API glob intersected with --modules; every pattern must match')
    parser.add_argument('--output', type=Path, default=Path('benchmarks/function-coverage.json'))
    args = parser.parse_args()
    if min(args.sizes+args.threads+[args.repeat]) < 1:
        parser.error('sizes, threads, and repeat must be positive')
    os.environ['MPLBACKEND'] = 'Agg'
    # Binary morphology deprecation text is tested separately before timing.
    warnings.filterwarnings('ignore',message=r'`binary_.*` is deprecated since version 0.26',category=FutureWarning)
    try:
        apis = select_apis(native_functions(), args.modules, args.api)
    except ValueError as error:
        parser.error(str(error))
    if 'restoration.denoise_tv_bregman' in apis and min(args.sizes) < 4:
        parser.error('Bregman original-library benchmarks require both spatial axes >=4; unsafe geometry remains untimed intake metadata')
    max_tree_paths={'morphology.'+name for name in ('max_tree','max_tree_local_maxima',
                    'area_opening','area_closing','diameter_opening','diameter_closing')}
    if max_tree_paths.intersection(apis) and min(args.sizes) < 4:
        parser.error('max-tree original-library benchmarks require both spatial axes >=4; unsafe geometry remains untimed intake metadata')
    lpi_apis = {'filters.filter_forward', 'filters.filter_inverse', 'filters.wiener'}
    reference_fft_workers = None
    if (lpi_apis | {'filters.butterworth'}).intersection(apis):
        import scipy.fft as reference_fft
        reference_fft_workers = {'before': reference_fft.get_workers()}
        assert reference_fft_workers['before'] == 1
    lpi_scope = ('Python Gaussian impulse callback and NumPy coordinates, casting, padding, products, '
                 'gain/Wiener arithmetic, permutation, cropping and absolute value; owned C++ FFT only. '
                 'Each timed call includes the default callback and construction of a new filter and transfer cache.')
    window_scope = ('SciPy signal.get_window and NumPy radial coordinates and clipping remain providers; '
                    'owned C++ order-0/1 sampling. Default Hann/order1, shape-only with no pixel input; '
                    'the dtype label denotes the float64 output, not an input-pixel dtype.')
    moments_scope = ('NumPy dtype promotion, coordinate powers and layout preparation, and the literal '
                     'analytical central-moment and centroid-ratio Python/NumPy shell remain providers; '
                     'owned typed C++ per-axis projections capture floating-point flags and use the shared global workers.')
    derived_scope = 'Fixed owning 4x4 moment tensors are prepared outside timing; dtype is the actual mu/nu input dtype, not an image label. Normalization uses bounded native batch arithmetic for assessed contiguous 4x4 real defaults; its scalar fallback retains NumPy powers, first division, promotion and assignment with an owned final divide. Hu keeps dtype conversion and output wrapping around owned C++ polynomial arithmetic. Each timed public call includes its allocation, eligibility checks and conversions. Integer normalization has exact source-error coverage and no timing row.'
    inertia_scope = ('Automatic central moments use owned per-axis projections; NumPy coordinate powers, '
                     'analytical preparation, diagonal summation and indexing remain providers. Finite real tensor '
                     'assembly is owned C++; exceptional arithmetic retains local NumPy expressions. Both timed '
                     'public calls include moments, tensor allocation and preparation; genuine original central '
                     'moments are separately prepared outside timing only for the frozen per-cell checker.')
    eigvals_scope = ('Default image calls include owned moments, inertia assembly and the existing C++ symmetric eigensolver; '
                     'NumPy preparation, clipping and scalar-list wrapping remain providers. Unsupported solver domains '
                     'retain NumPy eigvalsh primitives without native solver credit. Genuine original central moments '
                     'and tensor are prepared outside timing only for the frozen solver-plus-Weyl checker.')
    coords_scope = ('Coordinate inputs are owning N-by-2 point clouds prepared outside timing from the first '
                    '2*N seeded gray values; size denotes points and dtype is the actual coordinate dtype. '
                    'NumPy tuple/center/cast/power preparation remains explicit; ordinary finite real typed '
                    'products and reduction are owned C++. K1, complex and exceptional domains use NumPy '
                    'primitives without reduction credit. Genuine reference monomials are captured outside '
                    'timing for the frozen 2*gamma_(N+D)*S policy.')
    shannon_scope = ('Ordinary real sorted unique counts and binary64 entropy arithmetic are owned C++. '
                     'NumPy array preparation and unsupported unique types remain explicit providers; '
                     'NumPy scalar boxing and Python logarithmic base conversion retain source semantics. '
                     'Each timed default image call includes counts, entropy and allocation. Genuine reference '
                     'nats are captured outside timing for the frozen entropy-only and base-division policy.')
    perimeter_scope = ('Literal uint8 casting, source coefficient construction and scalar boxing remain explicit providers. '
                       'Binary erosion, byte border subtraction, modulo-256 stencil counts and the 50-term sum are owned C++. '
                       'Default cases use the existing seed 2026 gray image thresholded above 127 for uint8 or above 0.5 '
                       'for floats, then cast back to the same dtype: binary masks with roughly half the pixels foreground, not arbitrary labels. '
                       'Mask construction stays outside timing; public casting, allocation, erosion, counts and sum stay inside. '
                       'The frozen exact-rational 2*gamma_100*S checker runs outside timing.')
    crofton_scope = ('Ordinary real thresholding, zero-boundary 2x2 stencil histogram and the 16-term weighted sum '
                     'are owned C++. NumPy/Python coefficient construction, scalar boxing and input/storage '
                     'preparation remain explicit; special input types retain NumPy/SciPy count providers. '
                     'Timed default directions4 calls include all preparation, histogram, weighted arithmetic '
                     'and allocation. The frozen exact-rational 2*gamma_32*S checker runs outside timing.')
    block_scope = ('Ordinary default sums own typed block arithmetic and output partitioning. '
                   'NumPy padding, block-view metadata, storage/layout preparation and allocation remain providers; '
                   'custom functions/kwargs, complex padding and exceptional/type-frontier sums use literal '
                   'primitive reducers without native sum credit. Half sums require original padded native/aligned C '
                   'storage and block volume<=np.getbufsize(); other half layouts or buffered reductions remain '
                   'literal providers and open native-coverage work. Timed default image calls include the entire '
                   'padding, summation and allocation path; the frozen per-block 2*gamma_m*S checker runs outside timing.')
    profile_scope = ('NumPy line/perpendicular coordinates, channel stacking, flipping and width reducers remain '
                     'providers; ordinary bool/uint8/float32/float64 order-0/1 sampling is owned C++. Higher '
                     'orders, unsupported storage and exceptional sampling retain SciPy map_coordinates. '
                     'Timed public calls include coordinates, allocation, sampling and reduction. Exact output '
                     'metadata and words are checked before timing.')
    mesh_scope = ('Full fancy indexing and native C preparation remain explicit providers; finite normal '
                  'float32/float64 cross products, norms and the profile-aware reduction are owned C++. '
                  'The final typed NumPy scalar /2.0 retains profile promotion. Integer/half/complex, '
                  'subclass and exceptional paths retain literal primitives with no native geometry credit. '
                  'This generic default is one triangle. The frozen rational geometry checker '
                  'uses the complete (verts,faces) call context outside timing.')
    polygon_scope = ('Source float64 coordinate copies and output memoryview/binarize adaptation remain providers; '
                     'ordered dual-ray classification is owned C++ with exact raw label/metadata parity. '
                     'The dedicated polygon harness varies query size and vertex count; this generic default '
                     'uses the declared points/grid rectangle fixtures.')
    euler_scope = ('NumPy binary conversion, padding, LUT selection and scalar boxing remain providers; '
                   'configuration histograms and bounded exact integer LUT arithmetic are owned C++. '
                   'Default image preparation is outside timing; each public call includes its binary/pad '
                   'and private-storage preparation and allocation. The shared Snum<=2**53 exact checker '
                   'runs before timing.')
    provider_frontiers = {api: lpi_scope for api in apis if api in lpi_apis}
    provider_frontiers.update({api: 'Native Gaussian and resize with NumPy array allocation and residual subtraction; timed calls exhaust the iterator.'
                               for api in apis if api in PYRAMID_GENERATOR_FUNCTIONS})
    if 'measure.find_contours' in apis:
        provider_frontiers['measure.find_contours'] = 'Ordered native marching squares; output uses NumPy coordinate arrays.'
    if 'util.random_noise' in apis:
        provider_frontiers['util.random_noise'] = 'Seeded Gaussian default. NumPy supplies conversion, RNG, range and clipping; C++ applies bounded pixel values.'
    if 'draw.random_shapes' in apis:
        provider_frontiers['draw.random_shapes'] = 'Shape-only carrier with NumPy RNG and ordered boxes; native raster and indexed paint.'
    for api, frontier in (
        ('feature.match_descriptors', 'Generic inputs are two independently allocated deterministic Boolean descriptor arrays. C++ owns ordered Hamming selection. Unsupported metrics and threshold domains use compatibility. The fixed adapter includes its own admitted threshold cases.'),
        ('morphology.thin', 'C++ owns the ordered Guo–Hall subiterations; NumPy supplies ndarray storage. The generic input uses uncapped convergence and keeps the caller dtype and tags.'),
        ('morphology.skeletonize', 'C++ owns ordered Zhang phases on bounded 2D input; NumPy supplies ndarray storage. The generic input uses the 2D default method. Lee and other layouts or methods use compatibility.'),
        ('morphology.convex_hull_image', 'C++ owns the bounded planar integer hull and rasterization. The generic binary field uses the public defaults.'),
        ('morphology.convex_hull_object', 'C++ owns connected labeling and bounded planar component hulls. The generic binary field uses the public defaults.'),
        ('transform.hough_circle', 'C++ owns circle voting and normalization for ordered radii (0, 3, 5) in the generic default. NumPy supplies array storage. Fixed circle adapter separately covers unit counts and full-output geometry.'),
        ('transform.hough_line_peaks', 'The generic fixture uses discrete uint64 peaks and coupled finite float64 angle/distance vectors. C++ owns peak selection; NumPy supplies coordinate gathers and capped ordering where active. Each public result tuple is checked before timing.'),
        ('transform.hough_circle_peaks', 'C++ owns bounded planar peak selection over 3D float64 accumulators; NumPy supplies ordering and SciPy cKDTree handles distance suppression. Tagged arrays and unsupported parameters use compatibility.'),
        ('transform.hough_ellipse', 'C++ owns bounded 2D ellipse pair voting on compact images; out-of-scope geometry, options and tags use compatibility.'),
        ('transform.probabilistic_hough_line', 'NumPy supplies angles and seeded shuffle permutations; C++ owns progressive line search on bounded 2D binary/uint8 images. Tagged arrays and unsupported options use compatibility.'),
        ('morphology.medial_axis', 'SciPy distance_transform_edt and NumPy permutation supply distance and tie ordering; C++ owns bounded 2D LUT topology thinning. Tagged arrays and unsupported domains use compatibility.'),
        ('transform.hough_line', 'NumPy supplies default angles, trig tables and distance vector; C++ owns bounded finite-theta checks and Hough voting on Boolean/uint8 images. Tagged arrays and unsupported domains use compatibility.'),
        ('restoration.denoise_bilateral', 'NumPy supplies range/std validation and color/spatial Gaussian LUTs; C++ owns bounded constant-border bilateral accumulation preserving dtype metadata. Out-of-scope domains use compatibility.'),
        ('measure.regionprops_table', 'C++ owns bounded 1D..4D int32 label bounding-box extraction for default intensity_image=None and properties=(label, bbox). Tagged carriers and unsupported options use compatibility.'),
        ('morphology.isotropic_erosion', 'C++ owns bounded Euclidean distance transform thresholding on Boolean masks. Tagged arrays and unsupported domains use compatibility.'),
        ('morphology.isotropic_dilation', 'C++ owns bounded Euclidean distance transform thresholding on Boolean masks. Tagged arrays and unsupported domains use compatibility.'),
        ('morphology.isotropic_opening', 'C++ owns sequential bounded isotropic erosion/dilation on Boolean masks. Tagged arrays and unsupported domains use compatibility.'),
        ('morphology.isotropic_closing', 'C++ owns sequential bounded isotropic dilation/erosion on Boolean masks. Tagged arrays and unsupported domains use compatibility.'),
        ('feature.corner_moravec', 'C++ owns bounded 2D uint8 rolling patch-SSD corner response returned via memoryview. Tagged carriers and unsupported domains use compatibility.'),
    ):
        if api in apis:
            provider_frontiers[api] = frontier
    if 'measure.subdivide_polygon' in apis:
        provider_frontiers['measure.subdivide_polygon'] = ('Owned weighted B-spline convolution, interleave, closure and ordinary endpoint copies; '
            'NumPy input normalization and exceptional SciPy paths remain providers. Float64 is the actual default coordinate carrier, not all input dtype coverage.')
    if 'measure.approximate_polygon' in apis:
        provider_frontiers['measure.approximate_polygon'] = ('Full native RDP selection with NumPy scalar trig and original-coordinate gather providers; '
            'default coordinates use row indices and the first image column. Float64 carrier only.')
    for api in ROLLING_KERNEL_FUNCTIONS:
        if api in apis:
            provider_frontiers[api] = ('Geometry constructor: image shape supplies radius/rank or requested axes; '
                'image pixels and carrier dtype are not API arguments. Float64 output, exact Inf masks, '
                'words and ownership checked before timing. NumPy argument/axis/scalar-promotion/allocation '
                'providers remain explicit; reductions, square roots, scaling and masks are owned.')
    if 'util.montage' in apis:
        provider_frontiers['util.montage'] = ('Single-image batch adapter for shared defaults; owned POD channel fill '
            'and signed-stride tile copy. NumPy mean, type conversion, output allocation and optional upstream '
            'rescaling are explicit providers. Exact output dtype/storage/words checked before timing.')
    if 'util.regular_seeds' in apis:
        provider_frontiers['util.regular_seeds'] = ('Geometry/output-dtype adapter: actual image.shape, bounded n_points and '
            'requested output dtype; pixels are not API arguments. NumPy regular_grid and np.zeros are explicit '
            'providers; label generation/scatter are owned. Exact dtype/shape/storage/words checked before timing.')
    if 'util.unique_rows' in apis:
        provider_frontiers['util.unique_rows'] = ('Actual 2D row arrays use owned unsigned byte-row ordering, '
            'equality and first-input-index selection. NumPy contiguous preparation, string view and final '
            'advanced-index gather remain literal providers inside the timed public call. Output dtype, '
            'metadata, layout and all bytes are checked before timing.')
    if 'util.label_points' in apis:
        provider_frontiers['util.label_points'] = ('Coordinate mask constructor: default fixtures prepare '
            'argwhere coordinates from the top-left256x256 carrier and cast to the declared coordinate dtype '
            'before timers, with full carrier shape as output_shape. These are prepared coordinate cases, '
            'not raw image inputs. Literal negative checks, rounding/casting and protocols remain NumPy '
            'providers; ordinary zero-fill and ordered label scatter are owned C++. Exact uint64 words '
            'and output storage are checked before timing.')
    if 'util.map_array' in apis:
        provider_frontiers['util.map_array'] = ('Typed integer lookup, mapping-value snapshots and output writes '
            'are owned C++. Literal reshape/view/shape assignment and dtype casts retain source callbacks, '
            'warnings and errors. Defaults map real uint8 labels through all256keys to uint16(3*key+1). '
            'Exact output storage and words are checked before timing.')
    for api in apis:
        if api=='draw.set_color':
            provider_frontiers[api] = ('In-place None-returning API: compare independent full mutated images, never None equality. '
                'The fixed saved gray fixture uses actualfloat32/float64 image dtype; carrier pixels and size are unused. '
                'Generic timing includes the same fresh image copy perarm; NumPy input adaptation is explicit.')
        if api=='draw.bezier_curve':
            provider_frontiers[api] = ('Fixed frozen rational Bezier geometry; carrier pixels, size and dtype are not API inputs. '
                'Bounded rational recurrence, extrema, ordered intp output and ordinary clipping are owned; '
                'scalar conversion/allocation and unassessed shape protocols remain explicit providers.')
        if api in ('draw.polygon','draw.polygon2mask'):
            provider_frontiers[api] = ('Fixed frozen triangle geometry; image carrier pixels, size and dtype are not API inputs. '
                'NumPy coercion, bounds reductions/ceil and allocation remain explicit providers; '
                'bounded raster classification, ordered intp output and boolean mask scatter are owned.')
        if api in LEVEL_SET_FUNCTIONS:
            provider_frontiers[api] = ('Shape-only constructor: the uint8 fixture is a descriptor carrier, '
                'not image-pixel/dtype coverage. Integer geometry uses owned C++; protocols, floating '
                'centers and exceptional geometry use literal NumPy primitives. Exact int8 metadata '
                'and words are checked before timing.')
    if 'measure.blur_effect' in apis:
        provider_frontiers['measure.blur_effect'] = ('Owned ordered uniform and Sobel sampling; literal conversion, clamps, cropped reductions and final reducer remain providers. Exact scalar words are checked before timing.')
    if 'util.compare_images' in apis:
        provider_frontiers['util.compare_images'] = ('Owned finite diff/blend/checkerboard arithmetic; literal img_as_float conversion and dtype/layout allocation metadata remain providers. Exceptional arithmetic and unassessed scalar promotion retain literal primitives. Exact public storage and words are checked before timing.')
    if 'measure.profile_line' in apis:
        provider_frontiers['measure.profile_line'] = profile_scope
    if 'measure.mesh_surface_area' in apis:
        provider_frontiers['measure.mesh_surface_area'] = mesh_scope
    for name in ('measure.points_in_poly', 'measure.grid_points_in_poly'):
        if name in apis:
            provider_frontiers[name] = polygon_scope
    if 'measure.euler_number' in apis:
        provider_frontiers['measure.euler_number'] = euler_scope
    if 'measure.perimeter' in apis:
        provider_frontiers['measure.perimeter'] = perimeter_scope
    if 'measure.perimeter_crofton' in apis:
        provider_frontiers['measure.perimeter_crofton'] = crofton_scope
    if 'measure.block_reduce' in apis:
        provider_frontiers['measure.block_reduce'] = block_scope
    if 'measure.shannon_entropy' in apis:
        provider_frontiers['measure.shannon_entropy'] = shannon_scope
    provider_frontiers.update({api: moments_scope for api in apis if api in MOMENTS_FUNCTIONS})
    provider_frontiers.update({api: derived_scope for api in apis if api in DERIVED_MOMENTS_FUNCTIONS})
    provider_frontiers.update({api: coords_scope for api in apis if api in COORDS_MOMENTS_FUNCTIONS})
    if 'measure.inertia_tensor' in apis:
        provider_frontiers['measure.inertia_tensor'] = inertia_scope
    if 'measure.inertia_tensor_eigvals' in apis:
        provider_frontiers['measure.inertia_tensor_eigvals'] = eigvals_scope
    if 'filters.window' in apis:
        provider_frontiers['filters.window'] = window_scope
    if 'filters.butterworth' in apis:
        provider_frontiers['filters.butterworth'] = (
            'NumPy padding, frequency-grid/mask arithmetic, spectrum multiplication and cropping; owned C++ FFT only')
    root = Path(__file__).resolve().parents[1]
    fingerprint = source_fingerprint(root)
    results = []
    unassessed = []
    default_dtypes = (np.uint8, np.float32, np.float64)
    bounded_dtypes = tuple(dtype for dtype in (np.bool_, np.uint64)
                           if any(np.dtype(dtype).name in native_dtypes(api)
                                  for api in apis if api in BOUNDED_DEFAULT_SIZES))
    for size_index, size in enumerate(args.sizes):
        for dtype in (*default_dtypes, *bounded_dtypes):
            case_apis = []
            for api in apis:
                if api not in BOUNDED_DEFAULT_SIZES:
                    if dtype in default_dtypes:
                        case_apis.append(api)
                    continue
                dtype_name = np.dtype(dtype).name
                if dtype_name not in native_dtypes(api):
                    continue
                reason = bounded_default_reason(api, size, args.dtype_metadata)
                if reason is None:
                    case_apis.append(api)
                else:
                    unassessed.append({'api': api, 'size': size, 'dtype': dtype_name, 'reason': reason})
            if not case_apis:
                continue
            rng = np.random.default_rng(2026)
            gray = rng.integers(0, 256, (size, size), dtype=np.uint8)
            rgb = rng.integers(0, 256, (size, size, 3), dtype=np.uint8) if dtype in default_dtypes else None
            if dtype == np.bool_:
                gray = gray >= 128
            elif dtype == np.uint64:
                gray = gray.astype(dtype)
            elif dtype != np.uint8:
                gray = (gray/255).astype(dtype); rgb = (rgb/255).astype(dtype)
            if args.dtype_metadata:
                tagged=np.dtype(dtype,metadata={'units':'linear','source':'benchmark'})
                gray=gray.view(tagged)
                if rgb is not None:
                    rgb=rgb.view(tagged)
            for api in case_apis:
                # Derived moments have fixed 4x4 inputs, independent of image size.
                if api in DERIVED_MOMENTS_FUNCTIONS and size_index != 0:
                    continue
                # Window consumes only shape, so fixture pixel dtypes are not distinct cases.
                if api == 'filters.window' and dtype != np.float64:
                    continue
                if api in PYRAMID_FUNCTIONS:
                    limit = 256 if api == 'transform.pyramid_expand' else 512
                    if size > limit or args.dtype_metadata:
                        reason = ('Tagged input is outside native scope' if args.dtype_metadata
                                  else f'Default pyramid input or output exceeds the native bounds at size {size}')
                        unassessed.append({'api': api, 'size': size, 'dtype': np.dtype(dtype).name, 'reason': reason})
                        continue
                maximum_size = {'measure.find_contours': 362, 'draw.random_shapes': 256,
                                'util.random_noise': 724}.get(api)
                if api in PYRAMID_GENERATOR_FUNCTIONS:
                    maximum_size = 512
                if maximum_size is not None:
                    minimum_size = 4 if api == 'draw.random_shapes' else 2 if api == 'measure.find_contours' else 1
                    reason = None
                    if not minimum_size <= size <= maximum_size:
                        reason = f'Size {size} exceeds the scoped native geometry'
                    elif args.dtype_metadata and api != 'draw.random_shapes':
                        reason = 'Tagged input is outside native scope'
                    if reason is not None:
                        unassessed.append({'api': api, 'size': size, 'dtype': np.dtype(dtype).name, 'reason': reason})
                        continue
                module, name = api.rsplit('.', 1)
                if np.dtype(dtype).name not in native_dtypes(api):
                    continue
                data = rgb if needs_color_input(api) else gray
                if api in PAIRED_CASES:
                    for threads in args.threads:
                        xx.set_num_threads(threads)
                        measured = measure_catalog_case(api, data, threads, args.repeat, 15)
                        results.append({'api': api, 'size': size, 'dtype': data.dtype.name, 'threads': threads,
                                        'layout': 'dtype-metadata' if args.dtype_metadata else 'standard',
                                        'max_abs_error': None, **measured})
                        print(f'{api:24} {size} {data.dtype.name} t={threads}: {measured["speedup"]:.2f}x', flush=True)
                    continue
                native = getattr(importlib.import_module('slimcv.'+module), name)
                reference = getattr(importlib.import_module('skimage.'+module), name)
                call_args,options = default_call(api,data)
                if args.dtype_metadata and call_args and isinstance(call_args[0],np.ndarray) and call_args[0].dtype.metadata is None:
                    first=call_args[0].view(np.dtype(call_args[0].dtype,metadata={'units':'linear','source':'benchmark'}))
                    call_args=(first,*call_args[1:])
                case_size = 4 if api in DERIVED_MOMENTS_FUNCTIONS else call_args[0].shape[0] if api in COORDS_MOMENTS_FUNCTIONS else size
                case_dtype = call_args[0].dtype.name if api in DERIVED_MOMENTS_FUNCTIONS or api in COORDS_MOMENTS_FUNCTIONS else np.dtype(dtype).name
                consume = api in PYRAMID_GENERATOR_FUNCTIONS
                expected = set_color_default_result(reference,call_args,options) if api=='draw.set_color' else reference(*call_args,**options)
                if consume:
                    expected = list(expected)
                for threads in args.threads:
                    xx.set_num_threads(threads)
                    assert xx.get_num_threads() == threads
                    actual = set_color_default_result(native,call_args,options) if api=='draw.set_color' else native(*call_args,**options)
                    assert xx.get_num_threads() == threads
                    if consume:
                        actual = list(actual)
                    if api in BOUNDED_DEFAULT_SIZES:
                        assert_default_parity(api, np.dtype(dtype), actual, expected, image=call_args)
                        error = 0.0
                    elif api in (*PYRAMID_GENERATOR_FUNCTIONS, 'measure.find_contours', 'draw.random_shapes', 'util.random_noise'):
                        assert_default_parity(api, np.dtype(dtype), actual, expected, image=data)
                        error = 0.0
                    elif api=='segmentation.find_boundaries':
                        error=find_boundaries_default_error(actual,expected)
                    elif api in ('metrics.adapted_rand_error','metrics.contingency_table'):
                        error=label_pair_default_error(api,actual,expected)
                    elif api=='draw.set_color':
                        error=set_color_default_error(data,actual,expected)
                    elif (api in DRAW_COORDINATE_FUNCTIONS or api in ('draw.circle_perimeter','draw.line_aa','draw.circle_perimeter_aa','draw.ellipse_perimeter','draw.bezier_curve')):
                        error = draw_default_error(api,data,actual,expected)
                    elif api in ('draw.polygon','draw.polygon2mask'):
                        error = draw_polygon_default_error(api,data,actual,expected)
                    elif api == 'draw.ellipsoid':
                        error = ellipsoid_default_error(data, actual, expected)
                    elif api == 'draw.line_nd':
                        error = line_nd_default_error(data, actual, expected)
                    elif api == 'measure.regionprops':
                        error = regionprops_default_error(call_args[0], actual, expected)
                    elif api == 'measure.subdivide_polygon':
                        error = subdivide_polygon_default_error(data,actual,expected)
                    elif api == 'measure.approximate_polygon':
                        error = approximate_polygon_default_error(data,actual,expected)
                    elif api in ROLLING_KERNEL_FUNCTIONS:
                        error = rolling_kernel_default_error(api,data.shape,actual,expected)
                    elif api == 'util.regular_grid':
                        error = util_metadata_default_error(api, actual, expected)
                    elif api == 'util.montage':
                        error = montage_default_error(data,actual,expected)
                    elif api == 'util.regular_seeds':
                        error = regular_seeds_default_error(call_args[0],options['dtype'],actual,expected)
                    elif api == 'util.unique_rows':
                        error = unique_rows_default_error(call_args[0], actual, expected)
                    elif api == 'util.label_points':
                        error = label_points_default_error(call_args[1], actual, expected)
                    elif api == 'util.map_array':
                        error = map_array_default_error(call_args[0], actual, expected)
                    elif api in LEVEL_SET_FUNCTIONS:
                        error = level_set_default_error(call_args[0], actual, expected)
                    elif api == 'measure.blur_effect':
                        error = blur_default_error(call_args[0], actual, expected)
                    elif api == 'util.compare_images':
                        error = compare_default_error(call_args[0], actual, expected)
                    elif api == 'measure.profile_line':
                        error = profile_default_error(call_args[0], actual, expected)
                    elif api == 'measure.mesh_surface_area':
                        error = mesh_default_error(call_args, actual, expected)
                    elif api in ('measure.points_in_poly', 'measure.grid_points_in_poly'):
                        error = polygon_default_error(call_args[0], actual, expected)
                    elif api == 'measure.euler_number':
                        error = euler_default_error(call_args[0], actual, expected)
                    elif api == 'measure.perimeter':
                        error = perimeter_default_error(call_args[0], actual, expected)
                    elif api == 'measure.perimeter_crofton':
                        error = crofton_default_error(call_args[0], actual, expected)
                    elif api == 'measure.block_reduce':
                        error = block_default_error(call_args[0], actual, expected)
                    elif api == 'measure.shannon_entropy':
                        error = shannon_default_error(call_args[0], actual, expected)
                    elif api in COORDS_MOMENTS_FUNCTIONS:
                        error = moments_default_error(api, call_args[0], actual, expected)
                    elif api == 'measure.inertia_tensor_eigvals':
                        error = moments_default_error(api, data, actual, expected)
                    elif api == 'measure.inertia_tensor':
                        error = moments_default_error(api, data, actual, expected)
                    elif api in MOMENTS_FUNCTIONS:
                        error = moments_default_error(api, data, actual, expected)
                    elif api in DERIVED_MOMENTS_FUNCTIONS:
                        error = moments_default_error(api, call_args[0], actual, expected)
                    else:
                        rtol,atol = parity_tolerance(api,np.dtype(dtype),image=data,expected=expected)
                        error=comparison_error(actual,expected,rtol,atol)
                    if args.dtype_metadata:assert dtype_metadata(actual)==dtype_metadata(expected)
                    if api=='draw.set_color':
                        timing=measure(lambda:set_color_default_result(reference,call_args,options),lambda:set_color_default_result(native,call_args,options),args.repeat,15)
                    elif consume:
                        timing = measure(lambda: list(reference(*call_args, **options)),
                                         lambda: list(native(*call_args, **options)), args.repeat, 15)
                    else:
                        timing = measure(lambda: reference(*call_args,**options), lambda: native(*call_args,**options), args.repeat, 15)
                    assert xx.get_num_threads() == threads
                    backend = 'identity' if call_args and actual is call_args[0] else execution_kind(api)
                    if api == 'measure.mesh_surface_area' and call_args[0].dtype.char not in ('f', 'd'):
                        backend = 'primitive-provider'
                    results.append({'api': api, 'size': case_size, 'dtype': 'shape-only' if api in (*LEVEL_SET_FUNCTIONS, 'draw.random_shapes') else case_dtype,
                                    **({'default_input_kind':'shape-derived-constructor',
                                        'descriptor_carrier_shape':list(data.shape),
                                        'constructor_parameters':({'radius':call_args[0],'ndim':call_args[1]}
                                            if api=='restoration.ball_kernel' else {'shape':list(call_args[0]),'intensity':call_args[1]}),
                                        'requested_output_dtype':'float64'} if api in ROLLING_KERNEL_FUNCTIONS else {}),
                                    **({'input_shape': list(call_args[0]), 'default_input_kind': 'image-shape-only',
                                        'descriptor_carrier_dtype': case_dtype} if api in (*LEVEL_SET_FUNCTIONS, 'draw.random_shapes') else {}),
                                    **({'input_shape': list(call_args[0]),'n_points':call_args[1],
                                        'default_input_kind':'shape-count-output-dtype-adapter',
                                        'requested_output_dtype':str(options['dtype'])} if api=='util.regular_seeds' else {}),
                                    **({'input_shape': list(call_args[0].shape)} if api in DERIVED_MOMENTS_FUNCTIONS or api in COORDS_MOMENTS_FUNCTIONS else {}),
                                    **({'size_unit': 'points'} if api in COORDS_MOMENTS_FUNCTIONS else {}),
                                    **({'input_shape':list(data.shape), 'default_input_kind':'coordinate-shape-carrier',
                                        'descriptor_carrier_dtype':case_dtype, 'requested_output_dtype':('intp,intp,float64' if api=='draw.line_aa' else 'intp')}
                                       if (api in DRAW_COORDINATE_FUNCTIONS or api in ('draw.circle_perimeter','draw.line_aa','draw.circle_perimeter_aa','draw.ellipse_perimeter')) else {}),
                                    **({'default_input_kind':'fixed-frozen-triangle-geometry',
                                        'descriptor_carrier_shape':list(data.shape), 'descriptor_carrier_dtype':case_dtype,
                                        'carrier_pixels_consumed':False, 'carrier_size_consumed':False,
                                        'requested_output_dtype':('bool' if api=='draw.polygon2mask' else 'intp,intp'),
                                        'input_shape':(list(call_args[0]) if api=='draw.polygon2mask' else None),
                                        'geometry_vertices':3,
                                        'output_shape':(list(actual.shape) if api=='draw.polygon2mask' else [list(a.shape) for a in actual])}
                                       if api in ('draw.polygon','draw.polygon2mask') else {}),
                                    **({'default_input_kind':'fixed-frozen-bezier-geometry',
                                        'descriptor_carrier_shape':list(data.shape), 'descriptor_carrier_dtype':case_dtype,
                                        'carrier_pixels_consumed':False, 'carrier_size_consumed':False,
                                        'requested_output_dtype':'intp,intp', 'geometry_parameters':list(call_args),
                                        'output_shape':[list(a.shape) for a in actual]}
                                       if api=='draw.bezier_curve' else {}),
                                    **({'default_input_kind':'fixed-saved-inplace-gray-image',
                                        'descriptor_carrier_shape':list(data.shape), 'carrier_pixels_consumed':False,
                                        'carrier_size_consumed':False, 'input_shape':list(call_args[0].shape),
                                        'actual_image_dtype':str(call_args[0].dtype), 'public_return':'None',
                                        'comparison_observation':'independent-full-mutated-image', 'fresh_image_copy_timed':True}
                                       if api=='draw.set_color' else {}),
                                    **({'default_input_kind':'fixed-frozen-coordinate-row','coordinate_dtype':str(call_args[0].dtype),
                                        'coordinate_dimensions':int(max(call_args[0].size,call_args[1].size)),
                                        'carrier_pixels_consumed':False} if api=='draw.line_nd' else {}),
                                    **({'input_arrays': [{'shape': list(value.shape), 'dtype': value.dtype.name}
                                                         for value in call_args if isinstance(value, np.ndarray)]}
                                       if api in BOUNDED_DEFAULT_SIZES else {}),
                                    'threads': threads, 'backend': backend, 'layout':'dtype-metadata' if args.dtype_metadata else 'standard',
                                    'output_dtype_metadata':dtype_metadata(actual), 'max_abs_error':
                                    error,
                                    **timing})
                    print(f'{api:24} {case_size} {case_dtype} t={threads}: {timing["speedup"]:.2f}x',flush=True)
    if reference_fft_workers is not None:
        reference_fft_workers['after'] = reference_fft.get_workers()
        assert reference_fft_workers['after'] == 1
    assert {r['api'] for r in (*results, *unassessed)} == set(apis)
    report = {'metadata': {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'platform': platform.platform(),
                           'cpu': platform.processor(), 'reference': skimage.__version__, 'numpy': np.__version__,
                           **fingerprint, 'fallback_enabled': False, 'avx2': xx.has_avx2(),
                           'selected_apis': apis, 'dtype_metadata':args.dtype_metadata,
                           'reference_fft_workers': reference_fft_workers,
                           'provider_frontiers': provider_frontiers,
                           'special_default_arguments': {'color.deltaE_cie76':'second input is first[..., ::-1]; raw Lab values',
                               'color.deltaE_ciede94':'second input is first[..., ::-1]; raw Lab; graphic-arts weights',
                               'color.deltaE_ciede2000':'second input is first[..., ::-1]; raw Lab; kL=kC=kH=1',
                               'color.deltaE_cmc':'second input is first[..., ::-1]; raw Lab; kL=kC=1',
                               'color.convert_colorspace':"fromspace='RGB', tospace='HSV'",
                               'color.separate_stains':'conv_matrix=hed_from_rgb',
                               'color.combine_stains':'conv_matrix=rgb_from_hed'},
                           'repeat': args.repeat, 'timing': 'allocation-inclusive, warmed Python calls; original reference pools limited to one thread'},
              'results': results}
    if unassessed:
        report['unassessed'] = unassessed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n',encoding='utf-8')
    lines = ['# Native function performance versus scikit-image'+(' with dtype metadata' if args.dtype_metadata else ''), '',
             'Selected cases use fixture-specific checks before timing; see JSON for scope and partial checks. Fallback is disabled; '
             'forwarding to scikit-image cannot count as native performance. Reference thread pools use one thread. '
             'Numbers are medians of warmed allocation-inclusive calls on seeded synthetic images. '
             'Identity calls return the input unchanged; metadata calls return small values/arrays without processing pixels. '
             'Speedup is reference/current; below 1 means slower. This does not prove full API parity or universal performance.'
             + (' ' + lpi_scope if lpi_apis.intersection(apis) else '')
             + (' ' + window_scope if 'filters.window' in apis else '')
             + (' ' + moments_scope if set(MOMENTS_FUNCTIONS).intersection(apis) else '')
             + (' ' + inertia_scope if 'measure.inertia_tensor' in apis else '')
             + (' ' + eigvals_scope if 'measure.inertia_tensor_eigvals' in apis else '')
             + (' ' + derived_scope if set(DERIVED_MOMENTS_FUNCTIONS).intersection(apis) else '')
             + (' ' + coords_scope if set(COORDS_MOMENTS_FUNCTIONS).intersection(apis) else '')
             + (' ' + shannon_scope if 'measure.shannon_entropy' in apis else '')
             + (' ' + profile_scope if 'measure.profile_line' in apis else '')
             + (' ' + mesh_scope if 'measure.mesh_surface_area' in apis else '')
             + (' ' + polygon_scope if any(a in apis for a in ('measure.points_in_poly', 'measure.grid_points_in_poly')) else '')
             + (' ' + euler_scope if 'measure.euler_number' in apis else '')
             + (' ' + perimeter_scope if 'measure.perimeter' in apis else '')
             + (' ' + crofton_scope if 'measure.perimeter_crofton' in apis else '')
             + (' ' + block_scope if 'measure.block_reduce' in apis else ''), '',
             '| API | Size | Dtype | Workers | Execution | Reference ms | Current ms | Speedup |', '|---|---:|---|---:|---|---:|---:|---:|']
    for r in results:
        lines.append(f'| {r["api"]} | {r["size"]} | {r["dtype"]} | {r["threads"]} | {r["backend"]} | {r["reference_ms"]:.4f} | {r["cpp_ms"]:.4f} | {r["speedup"]:.2f}x |')
    if unassessed:
        lines.extend(('', 'Cases outside supported native bounds are listed in the JSON report.'))
    args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
