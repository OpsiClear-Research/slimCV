"""Native dispatch entry points shared by runtime aliases and coverage tools."""

from contextlib import contextmanager

NATIVE_FUNCTIONS = {
    'data': ('binary_blobs', 'checkerboard', 'file_hash', 'shepp_logan_phantom'),
    'future': (
        'fit_segmenter', 'manual_lasso_segmentation', 'manual_polygon_segmentation', 'predict_segmenter',
    ),
    'io': (
        'concatenate_images', 'imread', 'imread_collection', 'imread_collection_wrapper',
        'imsave', 'load_sift', 'load_surf', 'pop', 'push',
    ),
    'draw': ('line','rectangle','disk','ellipse','circle_perimeter','line_aa','circle_perimeter_aa','line_nd','ellipsoid','ellipsoid_stats','ellipse_perimeter','polygon','polygon2mask','bezier_curve','set_color','random_shapes','polygon_perimeter','rectangle_perimeter'),
    'restoration': ('denoise_tv_chambolle', 'denoise_tv_bregman', 'ball_kernel', 'ellipsoid_kernel', 'rolling_ball', 'denoise_bilateral',
                    'denoise_nl_means', 'denoise_wavelet', 'estimate_sigma', 'inpaint_biharmonic', 'unwrap_phase', 'richardson_lucy',
                    'wiener', 'unsupervised_wiener', 'denoise_invariant', 'calibrate_denoiser', 'cycle_spin'),
    'segmentation': ('clear_border','relabel_sequential','checkerboard_level_set','disk_level_set','find_boundaries','join_segmentations','mark_boundaries','flood','flood_fill','expand_labels',
                     'slic','watershed','felzenszwalb','quickshift','random_walker','active_contour','chan_vese','inverse_gaussian_gradient','morphological_chan_vese','morphological_geodesic_active_contour'),
    'filters.rank': ('minimum','maximum','mean','sum','pop','gradient','median','modal','entropy','autolevel','equalize','enhance_contrast','threshold','geometric_mean','noise_filter','subtract_mean','windowed_histogram','autolevel_percentile','enhance_contrast_percentile','gradient_percentile','mean_percentile','pop_percentile','subtract_mean_percentile','threshold_percentile','sum_percentile','percentile','mean_bilateral','pop_bilateral','sum_bilateral','otsu','majority'),
    'filters.rank.bilateral': ('mean_bilateral','pop_bilateral','sum_bilateral'),
    'filters.rank.generic': ('minimum','maximum','mean','sum','pop','gradient','median','modal','entropy','autolevel','equalize','enhance_contrast','threshold','geometric_mean','noise_filter','subtract_mean','windowed_histogram','otsu','majority'),
    'graph': ('central_pixel', 'cut_normalized', 'cut_threshold', 'merge_hierarchical', 'pixel_graph', 'rag_boundary', 'rag_mean_color', 'route_through_array', 'shortest_path'),
    'measure': ('regionprops','regionprops_table','subdivide_polygon','approximate_polygon','blur_effect','profile_line','mesh_surface_area','points_in_poly','grid_points_in_poly','euler_number','perimeter','perimeter_crofton','block_reduce','shannon_entropy','moments_coords','moments_coords_central','moments','moments_central','centroid','inertia_tensor','inertia_tensor_eigvals','moments_normalized','moments_hu','label','intersection_coeff','manders_coloc_coeff','manders_overlap_coeff','pearson_corr_coeff','find_contours','marching_cubes','ransac'),
    'metrics': ('mean_squared_error','normalized_root_mse','peak_signal_noise_ratio','normalized_mutual_information','adapted_rand_error','contingency_table','variation_of_information','structural_similarity','hausdorff_distance','hausdorff_pair'),
    'feature': ('hessian_matrix_eigvals','structure_tensor_eigenvalues','structure_tensor','corner_harris','corner_shi_tomasi','corner_foerstner','corner_kitchen_rosenfeld','corner_moravec','hessian_matrix','shape_index','hessian_matrix_det','draw_multiblock_lbp','draw_haar_like_feature','haar_like_feature','haar_like_feature_coord','match_descriptors',
                'corner_fast','corner_orientations','graycomatrix','graycoprops','canny','peak_local_max','corner_peaks','corner_subpix','blob_dog','blob_log','blob_doh','hog','daisy','local_binary_pattern','multiblock_lbp','match_template','multiscale_basic_features','fisher_vector','learn_gmm'),
    'transform': ('frt2','ifrt2','integral_image','integrate','downscale_local_mean','resize','rescale','matrix_transform','order_angles_golden_ratio','pyramid_reduce','pyramid_expand','pyramid_gaussian','pyramid_laplacian','hough_circle','hough_line','hough_line_peaks','hough_circle_peaks','hough_ellipse','probabilistic_hough_line',
                  'resize_local_mean','warp','warp_coords','rotate','swirl','warp_polar','estimate_transform','radon','iradon','iradon_sart'),
    'morphology': ('label','remove_small_objects','remove_small_holes','remove_objects_by_distance','footprint_rectangle','diamond','disk','ball','mirror_footprint','pad_footprint',
                   'erosion','dilation','opening','closing','white_tophat','black_tophat',
                   'binary_erosion','binary_dilation','binary_opening','binary_closing',
                   'isotropic_erosion','isotropic_dilation','isotropic_opening','isotropic_closing',
                   'max_tree','max_tree_local_maxima','area_opening','area_closing','diameter_opening','diameter_closing','reconstruction','h_maxima','h_minima',
                   'ellipse','octagon','octahedron','star','footprint_from_sequence','flood','flood_fill','local_maxima','local_minima','thin','skeletonize','convex_hull_image','convex_hull_object','medial_axis'),
    'registration': ('optical_flow_ilk', 'optical_flow_tvl1', 'phase_cross_correlation'),
    'exposure': ('adjust_gamma', 'adjust_log', 'adjust_sigmoid', 'rescale_intensity',
                 'histogram', 'cumulative_distribution', 'equalize_hist', 'equalize_adapthist','is_low_contrast','match_histograms'),
    'color': ('label2rgb','rgba2rgb','gray2rgba','rgb2gray', 'gray2rgb', 'rgb2yuv', 'yuv2rgb', 'rgb2yiq', 'yiq2rgb',
              'rgb2ypbpr', 'ypbpr2rgb', 'rgb2ycbcr', 'ycbcr2rgb', 'rgb2ydbdr',
              'ydbdr2rgb', 'rgb2rgbcie', 'rgbcie2rgb', 'rgb2xyz', 'xyz2rgb',
              'rgb2hsv','hsv2rgb','xyz2lab','lab2xyz','rgb2lab','lab2rgb',
              'lab2lch','lch2lab','xyz_tristimulus_values','xyz2luv','luv2xyz','rgb2luv','luv2rgb',
              'separate_stains','combine_stains','rgb2hed','hed2rgb','deltaE_cie76','convert_colorspace',
              'deltaE_ciede94','deltaE_ciede2000','deltaE_cmc'),
    'filters': ('window','filter_forward','filter_inverse','wiener','butterworth','frangi','hessian','meijering','sato','gabor','gabor_kernel','gaussian', 'difference_of_gaussians', 'unsharp_mask', 'sobel', 'sobel_h', 'sobel_v', 'prewitt', 'prewitt_h',
                'prewitt_v', 'scharr', 'scharr_h', 'scharr_v', 'threshold_mean', 'threshold_otsu',
                'threshold_yen', 'threshold_triangle', 'threshold_isodata', 'threshold_minimum', 'threshold_li', 'threshold_multiotsu',
                'threshold_niblack','threshold_sauvola','threshold_local','rank_order','apply_hysteresis_threshold','correlate_sparse','median','farid','farid_h','farid_v','laplace','roberts','roberts_pos_diag','roberts_neg_diag'),
    'util': ('slice_along_axes','view_as_blocks','view_as_windows','crop','regular_grid','montage', 'regular_seeds', 'unique_rows', 'label_points', 'map_array', 'compare_images', 'invert', 'img_as_float', 'img_as_float32', 'img_as_float64', 'img_as_ubyte',
             'img_as_uint', 'img_as_int', 'img_as_bool', 'dtype_limits','random_noise'),
}


def native_functions():
    return tuple(f'{module}.{name}' for module, names in NATIVE_FUNCTIONS.items() for name in names)


ROLLING_KERNEL_FUNCTIONS = ('restoration.ball_kernel', 'restoration.ellipsoid_kernel')
COORDS_MOMENTS_FUNCTIONS = ('measure.moments_coords', 'measure.moments_coords_central')
LEVEL_SET_FUNCTIONS = ('segmentation.checkerboard_level_set', 'segmentation.disk_level_set')
DRAW_COORDINATE_FUNCTIONS = ('draw.line','draw.rectangle','draw.disk','draw.ellipse')
MOMENTS_FUNCTIONS = ('measure.moments', 'measure.moments_central', 'measure.centroid')
DERIVED_MOMENTS_FUNCTIONS = ('measure.moments_normalized', 'measure.moments_hu')
MAX_TREE_PATHS = tuple('morphology.'+name for name in (
    'max_tree','max_tree_local_maxima','area_opening','area_closing','diameter_opening','diameter_closing'))


def label_pair_contract(api):
    if api not in ('metrics.adapted_rand_error','metrics.contingency_table'):raise KeyError(api)
    return dict(api=api,implementation='native-partial',fully_native=False,
        kernel='Bounded dense integer histogram for<=65536cells and<=N/4, exact sort fallback and finite table=None ARE scalar stages; row-identical-bit preweighted full backing plus unchanged ordered coalescer',
        providers='NumPy reshape, isin and per-pixel normalization/FP callbacks; SciPy structural CSR/index/class factory. Unsupported contingency numeric suffix explicitly uses coordinate CSR provider without whole metric forwarding',
        metadata='Plain integer dtype tags normalized only in internal ARE views, preserving caller words/metadata; actual eight integer widths, not floating label coverage',
        gaps='Supplied ARE tables, VI/log2/DDOT, arbitrary nonuniform contingency weights, exceptional FENV/print-log and broad protocols remain open; full backing assessed only within admitted preweighted primitive scope',
        workers='One shared global snapshot, default1; integer packing parallel by threshold; duplicate coalescing ordered serial',
        performance='Prospective8case one-worker public comparison, no measurement or full qualification claimed')


def variation_of_information_contract():
    return dict(api='metrics.variation_of_information',implementation='native-partial',fully_native=False,
        kernel='Owned typed CSR marginals/diagonal products/log2/reductions/ordered dots; image operation reuses current owned dense/sort counts',
        providers='NumPy reshape/membership/weight normalization and callbacks; SciPy CSR class/index/structural representation; unassessed floating-label coordinates use named SciPy numeric suffix',
        default_case='Six-label integer partition; integer carriers preserve dtype/metadata, noninteger nominal carriers select captured int16. No floating-label support credit; invalid floating labels remain separate provider/error domain',
        accuracy='Seven retained numeric raw-word cases plus one exacterror/profile; larger candidate equivalence is not new original0ULP or backend proof',
        workers='Shared default1. C++ imageSDK captures once; public count/entropy phases capture separately around provider boundaries. Ordered entropy remains serial.',
        gaps='Broad log/reduction/BLAS/platform/error/protocol/hardwareFP and genuinewholeSDK/public-performance gates remain open',
        performance='Four frozen one-thread allocation-inclusive executable workloads; no actual binding/cohort/timing result yet')


def matrix_transform_contract():
    """Partial native arithmetic, separate from owned protocol providers."""
    return dict(api='transform.matrix_transform', implementation='native-partial',
        interfaces={'matrix-transform-math-v1':31,'matrix-transform-math-v2':63},
        kernel='Checked finite float64 homogeneous coordinates, rank2 coordinate tables with2..4 spatial columns; typed signed strides and original whole-copy/layout arithmetic profiles',
        providers='Owned NumPy constructor/ones/hstack/matmul stages preserve exceptional FP, dtype, allocation, callback and protocol semantics. No upstream matrix_transform or ProjectiveTransform algorithm forwarding',
        runtime='Exact loaded UMATH/OpenBLAS bytes, getter ownership, ILP64, unforced source-audited corename and vendor threads1; unknown/interposed runtime stays owned provider',
        actual_runtime_evidence=('Haswell','Zen'),
        prepared_only_runtime_evidence=('Cooperlake','SkylakeX','Prescott'),
        wider_dtype_scope='Non-float64 matrices retain certified dyadic native scope; wider general casting remains unassessed',
        workers='Shared sole_core global setter, default1 and optional4; packed SIMD disabled by SLIMCV_DISABLE_SIMD without changing fused arithmetic',
        performance='Unmeasured end-to-end public pipeline; homogeneous allocation fusion remains future work')



def moments_contract(api):
    """Owned contractions with explicitly retained preparation/formula providers."""
    if api not in MOMENTS_FUNCTIONS:
        raise KeyError(api)
    return dict(api=api, implementation='native-partial', entrypoints=('moments_project',),
        kernel='Per-axis C++ float32/float64/complex64/complex128 contractions; ascending reduction with SIMD across independent outputs',
        providers='NumPy image conversion, coordinate powers, result layout, literal owned raw-to-central analytical formulas and centroid division; no upstream moments/einsum/dot/matmul forwarding',
        workers='One shared process-global snapshot per projection; default1; optional OpenMP by work threshold; portable builds refuse parallel workers',
        simd='Scalar baseline; runtime AVX2 real contiguous load/broadcast paths and generic real/complex lanes; no FMA or horizontal reassociation',
        floating_errors='Per-axis native FP capture/restore; source dot remains silent, source bmm_einsum/matmul reports flags using its policy snapshot',
        numerical_policy='Frozen component epsilon and axis-length weighted cell scales; signed-mass conditioning bounded at8 with g*kappa<1/4; source structural zeros and nonfinite/warning/error/state behavior exact',
        scope='100 frozen specifications across three APIs; orders0..4, bounded1D..4D, standard image types/layouts and finite complex spacing/centers',
        gaps='Extended/replaced protocols, forged/stale storage, complex nonfinite parameters, ill-conditioned signed mass and print/log FP handling remain unassessed',
        public_parity_test='tests/test_moments_public.py', fully_native=False,
        component_evidence='Four genuine runtime/dispatch modes, 203 checks each plus unchanged families; not combined product qualification',
        performance_evidence=None)


def window_contract():
    """Owned sampling; window generation and coordinate math remain providers."""
    return dict(api='filters.window', implementation='native-partial', entrypoints=('window_sample',),
        kernel='Owned float64 order0/1 grid-constant sampling at source float32 coordinates; ordered endpoint weights and zero-weight taps',
        providers='SciPy signal.get_window(fftbins=False); source NumPy shape normalization, radial coordinate construction and clipping',
        workers='Existing process-global worker snapshot, default1; optional OpenMP above the existing parallel threshold; portable builds refuse parallel workers',
        simd='Scalar baseline and runtime AVX2 packed arithmetic; strict floating-point flags and no FMA',
        dtype_scope='Shape factory with no pixel input; provider and output float64, coordinates float32. Shared uint8/f32/f64 fixture labels supply shapes only',
        option_scope='Orders0/1; higher interpolation orders and mixed-empty shapes remain explicit unsupported partitions',
        numerical_policy='Prospective8*eps64 relative plus32*eps64*max(1, finite reference peak) absolute; exact masks, boundary zeros, metadata, warnings, errors and caller state',
        public_parity_test='tests/test_window_public.py', fully_native=False,
        component_evidence='89 frozen specifications, 179 nodes per runtime/dispatch mode; four genuine component modes, not combined product qualification',
        performance_evidence=None)


def butterworth_contract():
    """Owned Fourier stages; mask/protocol providers remain explicitly partial."""
    return dict(api='filters.butterworth', implementation='native-partial',
        entrypoints=('fft_r2c', 'fft_c2r', 'fft_c2c'),
        kernel='Pinned PocketFFT real/complex ND transforms; inverse spatial normalization; no Python FFT provider',
        providers='NumPy padding, frequency-grid/mask arithmetic, spectrum multiplication and cropping',
        workers='One process-global worker snapshot; default1; OpenMP actual-team execution; portable builds refuse parallel workers',
        simd='Scalar baseline and runtime-dispatched AVX2 leaf; GNU/Clang vectors; MSVC vectorization unassessed',
        buffers='Bounded ndarray-backed storage; native aligned C-contiguous prepared buffers; output allocation boundaries revalidated',
        dtype_scope='Builtin f16/f32/f64, integers/bool and c64/c128; extended FFT precision and other storage/protocol partitions remain explicit gaps',
        numerical_policy='Prospective8*eps*L relative plus32*eps*L*input_peak absolute, L=ceil(log2(max(2,padded spatial count))); exact metadata/nonfinite masks/warnings/errors',
        public_parity_test='tests/test_butterworth_public.py',
        component_evidence='Two runtime profiles, normal/scalar, 175 checks per mode; not whole-product qualification',
        performance_evidence=None, fully_native=False)


RANK_CANONICAL_FUNCTIONS=tuple('filters.rank.'+name for name in NATIVE_FUNCTIONS['filters.rank'])
RANK_IDENTITY_ALIASES={module+'.'+name:'filters.rank.'+name
                       for module in ('filters.rank.generic','filters.rank.bilateral')
                       for name in NATIVE_FUNCTIONS[module]}


def rank_contract(api):
    """Execution facts and explicit limits, separate from measured evidence."""
    canonical=RANK_IDENTITY_ALIASES.get(api,api)
    if canonical not in RANK_CANONICAL_FUNCTIONS:raise KeyError(api)
    name=canonical.rsplit('.',1)[1]
    decisions=('otsu','majority')
    if name in decisions:
        return dict(version='rank-decisions-v1',canonical=canonical,
            identity_alias=api in RANK_IDENTITY_ALIASES,registered=api in native_functions(),
            implementation='cpp-rolling-histogram-runtime-simd',operation=29+decisions.index(name),
            capability=0x60000000,interface='rank_decisions_interface',
            arithmetic='Ascending occupied-bin Otsu with original strict floating comparisons, or lowest-bin majority tie; empty populations emit zero',
            providers='Own C++ histogram kernels; explicit dtype/allocation/index providers preserve captured buffers and signed-char conversion order; no upstream algorithm forwarding',
            workers='Sole process-global native worker limit, default one; optional parallel workers',
            buffers='Disjoint 1D..4D prepared buffers and captured-bin-safe stores; unsupported overlap is rejected before writes',
            protocol_scope='Frozen502 cases/32 provider traces/256 independent oracles and qualified endian-provider supplements; unrepresented protocols remain unassessed',
            public_parity_test='tests/test_rank_decisions_public.py',
            frozen_contract=None,
            public_contract=None,
            parity_evidence=None,performance_evidence=None)
    bilateral=('mean_bilateral','pop_bilateral','sum_bilateral')
    if name in bilateral:
        return dict(version='rank-bilateral-v1',canonical=canonical,
            identity_alias=api in RANK_IDENTITY_ALIASES,registered=api in native_functions(),
            implementation='cpp-rolling-histogram-runtime-simd',operation=26+bilateral.index(name),
            capability=0x1c000000,interface='rank_bilateral_interface',
            arithmetic='Strict g-s1<i<g+s0 occupied-bin count/weighted sums, signed integer division and raw unsigned/bool stores; no reassociation',
            providers='Own C++ histogram/conversion foundations; NumPy metadata and structural output operations. Buffers/char shifts precede s0/s1 index hooks; no upstream image algorithm forwarding',
            workers='Sole process-global native worker limit, default one; optional parallel workers, serial certified feedback',
            buffers='1D..4D prepared buffers, captured-bin-safe radii and permanent masked centers; certified same-word feedback only in 2D, otherwise disjoint output required',
            protocol_scope='Frozen708/96 plus680 zero-population and396 masked-center observations; unrepresented mutation/feedback scopes remain unassessed',
            public_parity_test='tests/test_rank_bilateral_public.py',
            frozen_contract=None,
            public_contract=None,
            masked_center_public_test='tests/test_rank_bilateral_masked_center_public.py',
            parity_evidence=None,performance_evidence=None)
    percentiles=('autolevel_percentile','enhance_contrast_percentile','gradient_percentile','mean_percentile',
                 'pop_percentile','subtract_mean_percentile','threshold_percentile','sum_percentile','percentile')
    if name in percentiles:
        return dict(version='rank-percentile-v1',canonical=canonical,identity_alias=False,
            registered=api in native_functions(),implementation='cpp-rolling-histogram-runtime-simd',
            operation=17+percentiles.index(name),capability=0x3fe0000,interface='rank_percentile_interface',
            arithmetic='Original strict/inclusive whole-bin CDF cutoffs, signed integer sums/division and exact half-residual expression; no interpolated quantiles or reassociation',
            providers='Own C++ kernels and conversion foundations; explicit NumPy metadata/allocation providers. Buffer/signed-char shifts precede PyFloat conversion; no upstream rank algorithm forwarding',
            workers='Sole process-global native worker limit, default one; optional parallel workers; NumPy provider pools external',
            simd='Typed rolling histogram updates and four-block AVX2 integer count/weighted-prefix transport; scalar-equivalent arithmetic',
            buffers='1D..4D inputs, disjoint prepared buffers and qualified output strides; output reshape/error stages retained. Unsupported or unsafe scopes rejected before stores',
            protocol_scope='Frozen1544 cases,54parameter traces and explicit callback-error provenance guards; unrepresented mutation protocols remain unassessed',
            public_parity_test='tests/test_rank_percentile_public.py',frozen_contract=None,
            public_contract=None,parity_evidence=None,performance_evidence=None)
    statistics=('geometric_mean','noise_filter','subtract_mean','windowed_histogram')
    if name in statistics:
        vector=name=='windowed_histogram'
        return dict(version='rank-vector-v1' if vector else 'rank-statistics-v1',canonical=canonical,
            identity_alias=api in RANK_IDENTITY_ALIASES,registered=api in native_functions(),
            implementation='cpp-rolling-histogram-runtime-simd',operation=13+statistics.index(name),
            capability=0x10000 if vector else 0xe000,
            interface='rank_vector_interface' if vector else 'rank_statistics_interface',
            arithmetic={
                'geometric_mean':'Ascending occupied-bin count*log(bin+1), exp(weighted/pop)-1 and original integer rounding before all output stores',
                'noise_filter':'Nearest occupied lower/upper bins with original missing-side bounds; copied-footprint clearing preserves the original3D x/y center quirk',
                'subtract_mean':'Original floating weighted mean, half residual and mid-bin bias in the original expression order; undefined unsigned stores excluded',
                'windowed_histogram':'Count times reciprocal population, independent prepared histogram capacity and positive output channel depth; output dtype rounding retained',
            }[name],
            providers='Own C++ kernels; explicit NumPy preparation/allocation/index providers and literal source-ordered protocol metadata, without upstream rank algorithm forwarding',
            workers='Sole process-global native worker limit, default one; optional parallel workers; NumPy provider pools external',
            simd='Existing rolling histogram/extrema/sum transport and typed AVX2 vector-channel multiplication with scalar-compatible arithmetic order',
            buffers='Disjoint prepared read/output domains with 1D..4D spatial shape; histogram depth is a separate trailing axis. Overlapping or unsafe scalar/vector storage rejected before writes',
            protocol_scope='Frozen995 cases plus explicit noise shape/copy/shift and vector premax/depth provider checks; unrepresented protocols remain unassessed',
            public_parity_test='tests/test_rank_statistics_public.py',
            frozen_contract=None,
            public_contract=None,
            parity_evidence=None,performance_evidence=None)
    if name in ('autolevel','equalize','enhance_contrast','threshold'):
        arithmetic={
            'autolevel':'Signed64 (bins-1)*(center-min)/(max-min), integer truncation toward zero before all output stores; unsigned narrowing is modular, floating stores retain the signed quotient',
            'equalize':'Inclusive ascending CDF; integer (bins-1)*count before double division by population',
            'enhance_contrast':'Local extrema; lower value wins equal-distance ties',
            'threshold':'Strict center > integer weighted sum / double population; outputs zero or one',
        }
        return dict(version='rank-histogram-v3',canonical=canonical,
            identity_alias=api in RANK_IDENTITY_ALIASES,registered=api in native_functions(),
            implementation='cpp-rolling-histogram-runtime-simd',
            operation=9+('autolevel','equalize','enhance_contrast','threshold').index(name),
            arithmetic=arithmetic[name],
            providers='Own C++ uint8/uint16 histogram kernels. NumPy owns preparation, dtype/error/warning semantics, structural output operations and staged stateful floating conversions; no upstream rank image algorithm forwarding',
            workers='one actual process-global C++ worker policy, default one; optional parallel workers, small workloads remain serial; NumPy/BLAS provider pools controlled separately',
            simd='Runtime AVX2 and portable loops; equalize has int64 blocked-prefix SIMD, other operations reuse extrema/uniform-run or sum SIMD paths',
            buffers='Qualified disjoint 1D..4D prepared image/mask/output read-write domains; overlapping prepared buffers remain excluded. Public R2 alias admission is unchanged; private alias capability480 does not admit R3 overlap',
            unsafe_buffers='Undersized masks/outputs and zero-depth outputs safely rejected; upstream undefined memory behavior excluded from parity',
            protocol_scope='Sealed ordinary ndarray/type/layout/metadata and defined rejection contracts; arbitrary unrepresented array/subclass protocols and callback interleavings are not newly claimed',
            capability=8191,public_parity_test='tests/test_rank_intensity_public.py',
            frozen_contract=None,
            public_contract=None,
            parity_evidence=None,performance_evidence=None)
    r2=canonical.rsplit('.',1)[1] in ('gradient','median','modal','entropy')
    return dict(version='rank-histogram-v2',canonical=canonical,
        identity_alias=api in RANK_IDENTITY_ALIASES,registered=api in native_functions(),
        implementation='cpp-rolling-histogram-runtime-simd',
        providers='NumPy astype after integer downcast warning hooks, signed maximum stage, owned dtype stages for stateful floating policies and reference-bearing comparisons; qualified R2 feedback uses own C++ histogram, historical plain uint8 compatibility fallback only when alias interface or operation bit is absent',
        workers='one actual process-global C++ worker policy, default one; optional four',
        buffers='1D and 4D require disjoint output. In 2D/3D, qualified rank-alias-v1 R2 feedback executes serially on the shared native core. Full-bin uint16 mixed-byte domains and zero invariants are explicit; unrepresented/unsafe domains remain pending and raise NotImplementedError before writes. Historical plain uint8 compatibility fallback remains only when native alias interface/bit is absent' if r2 else '1D and 4D require disjoint output. In 2D/3D, defined safe v1 output aliases use serial upstream traversal order; unsafe buffer extents rejected',
        unsafe_buffers='Undersized masks/outputs and zero-depth outputs safely rejected; upstream undefined memory behavior excluded from parity',
        capability=511,public_parity_test='tests/test_rank_public.py',
        frozen_contract=None,
        parity_evidence=None,performance_evidence=None,
        **(dict(alias_interface='rank-alias-v1',alias_capability=1<<(5+('gradient','median','modal','entropy').index(name)),
                alias_public_test='tests/test_rank_alias_public.py',alias_frozen_contract=None,
                alias_scope='Qualified accessed read/store domains only; active integral entropy, uint16/float feedback, and partial-bin uint16 mixed-word feedback excluded; arbitrary unrepresented protocols remain pending',
                alias_performance_evidence=None) if r2 else {}))


# Classes have state, constructors and members; they are never image-call rows.
# Populate only after the isolated public class contract is validated. The
# implementation/provider facts below describe candidates, not passing evidence.
NATIVE_CLASSES = {
    'feature': ('BRIEF', 'CENSURE', 'Cascade', 'ORB', 'SIFT'),
    'filters': ('LPIFilter2D',),
    'future': ('TrainableSegmenter',),
    'graph': ('MCP', 'MCP_Connect', 'MCP_Flexible', 'MCP_Geometric', 'RAG'),
    'io': ('ImageCollection', 'MultiImage'),
    'measure': ('CircleModel', 'EllipseModel', 'LineModelND', 'RansacModelProtocol'),
    'transform': (
        'ProjectiveTransform', 'AffineTransform', 'EuclideanTransform', 'SimilarityTransform',
        'EssentialMatrixTransform', 'FundamentalMatrixTransform', 'PiecewiseAffineTransform',
        'PolynomialTransform', 'ThinPlateSplineTransform',
    ),
}
CLASS_METADATA_PROVIDERS = {'util': ('FailedEstimationAccessError',)}
_CLASS_BASE_MEMBERS = ('__init__','__call__','__array__','__add__','__repr__','__nice__',
                       '__str__','identity','inverse','estimate','from_estimate',
                       'residuals','dimensionality')
_CLASS_EXTRA_MEMBERS = {
    'ProjectiveTransform': (),
    'AffineTransform': ('rotation','translation','scale','shear'),
    'EuclideanTransform': ('rotation','translation'),
    'SimilarityTransform': ('rotation','translation','scale'),
}
_CLASS_MEMBER_EXECUTION = {
    '__init__':'python-state-and-small-matrix-provider',
    '__call__':'cpp-simd-coordinates-or-numpy-policy-provider',
    '__array__':'numpy-view-or-dtype-cast',
    '__add__':'numpy-small-matrix-and-python-state',
    '__repr__':'python-metadata','__nice__':'python-metadata','__str__':'python-metadata',
    'identity':'numpy-matrix-and-python-state','inverse':'numpy-inverse-and-python-state',
    'estimate':'numpy-fit-provider-and-state-mutation',
    'from_estimate':'numpy-fit-provider-and-state-construction',
    'residuals':'cpp-coordinate-call-and-numpy-reduction',
    'dimensionality':'python-state-metadata','rotation':'python-numpy-small-matrix',
    'translation':'numpy-live-view','scale':'python-numpy-small-matrix',
    'shear':'python-small-matrix',
}


def native_classes():
    """Reviewed public class entry points, separate from image functions."""
    return tuple(f'{module}.{name}' for module,names in NATIVE_CLASSES.items() for name in names)


def class_metadata_providers():
    """Compatibility class aliases; these are not native class/image kernels."""
    return tuple(f'{module}.{name}' for module,names in CLASS_METADATA_PROVIDERS.items() for name in names)


def class_contract(api):
    """Class implementation facts; evidence paths do not prove execution/speed."""
    module,separator,name=api.rpartition('.')
    if api=='util.FailedEstimationAccessError':
        return dict(version='failed-estimation-exception-v1',registered=api in class_metadata_providers(),
            implementation='exception-metadata-provider',
            members={member:'python-attributeerror-inheritance' for member in ('__init__','__new__','__str__','__repr__','__reduce__','__setstate__','args','name','obj','add_note','with_traceback')},
            state=dict(args='inherited AttributeError constructor and pickle policy',attributes='standard exception name/obj and user attributes'),
            providers=dict(exception='Canonical skimage.util/skimage._shared exception metadata when installed; own AttributeError subclass when absent. No upstream image or transform class calls.'),
            workers=dict(exception='Python metadata; no C++ workers or BLAS execution'),
            compatibility_boundaries=['Canonical alias and native failure helpers share identity independent of algorithm fallback policy; unported compatible models retain the same catch type.'],
            public_parity_test='tests/test_transform_exception_public.py',frozen_contract=None,
            parity_evidence=None,performance_evidence=None)
    if api == 'filters.LPIFilter2D':
        return dict(version='lpi-filter-class-v1', registered=api in native_classes(),
            implementation='native-class-partial',
            members={'__init__':'owned-python-state', '__call__':'owned-cpp-fft-with-numpy-providers'},
            state=dict(cache='Public mutable complex transfer array; shape-only reuse; inverse/Wiener mutate near-zero cache entries',
                       parameters='Owned impulse callback and filter_params; source callback coordinates and kwargs'),
            providers=dict(fft='Owned C++ scalar/runtime AVX2 PocketFFT, real-input full-spectrum and complex transforms',
                           arrays='NumPy coordinate grids, casting, padding, products, reciprocal/gain/Wiener arithmetic, permutation, cropping and absolute value',
                           callback='User impulse_response and duck predefined_filter providers; no upstream LPI or Python FFT calls'),
            workers=dict(fft='Existing process-global worker snapshot, default1; optional OpenMP; portable builds refuse parallel workers'),
            compatibility_boundaries=['Frozen 80 source specifications on minimum and modern runtimes; extended FFT precision, other storage/protocol partitions and hostile callback mutation remain unassessed.'],
            public_parity_test='tests/test_lpi_filter_public.py', frozen_contract='tests/lpi_filter_cases.py',
            parity_evidence=None, performance_evidence=None)
    _EXTRA_CLASS_SPECS = {
        'feature.BRIEF': dict(
            version='brief-class-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'owned-cpp-pair-offsets', 'extract': 'cpp-binary-descriptor-sampling'},
            state=dict(descriptor_size='int', patch_size='int', mode='str', sigma='float', descriptors='bool ndarray', mask='bool ndarray'),
            providers=dict(smoothing='C++ Gaussian filter and pair sampling', fallback='NumPy/upstream fallback on unsupported inputs or dtype tags'),
            workers=dict(extract='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Bounded C-order uint8/float32/float64 images; unsupported dtypes/layouts use compatibility.'],
            public_parity_test='tests/test_brief_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'feature.CENSURE': dict(
            version='censure-class-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'owned-python-state', 'detect': 'cpp-censure-scale-space-extrema'},
            state=dict(min_scale='int', max_scale='int', mode='str', keypoints='intp ndarray', scales='intp ndarray'),
            providers=dict(filter_bank='C++ integral/filter-response Harris and extrema detection'),
            workers=dict(detect='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Bounded C-order float32/float64/uint8 2D images for DoB/Octagon/STAR modes.'],
            public_parity_test='tests/test_censure_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'feature.Cascade': dict(
            version='cascade-class-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-cascade-classifier' if m == 'detect_multi_scale' else 'owned-state-attribute' for m in ('__init__','__new__','__reduce__','__setstate__','detect_multi_scale','eps','features_number','stages_number','stumps_number','window_height','window_width')},
            state=dict(cascade='Parsed XML classifier tables in C++ memory'),
            providers=dict(detection='C++ multi-scale MB-LBP/Haar stage evaluator and integral image'),
            workers=dict(detect_multi_scale='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['C-order uint8/float inputs on parsed OpenCV/skimage cascade XML files.'],
            public_parity_test='tests/test_cascade_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'feature.ORB': dict(
            version='orb-class-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'owned-python-state', 'detect': 'cpp-fast-pyramid-detect', 'extract': 'cpp-rotated-brief', 'detect_and_extract': 'cpp-fast-harris-orb'},
            state=dict(keypoints='float64 Nx2 ndarray', scales='float64 ndarray', orientations='float64 ndarray', responses='float64 ndarray', descriptors='bool ndarray'),
            providers=dict(pyramid='C++ FAST/Harris pyramid, orientations and rotated BRIEF descriptors'),
            workers=dict(detect_and_extract='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Bounded 2D C-order uint8/float32/float64 images.'],
            public_parity_test='tests/test_orb_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'feature.SIFT': dict(
            version='sift-class-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'owned-python-state', 'deltas': 'owned-state-attribute', 'detect': 'cpp-dog-scale-space', 'extract': 'cpp-sift-histograms', 'detect_and_extract': 'cpp-sift-pipeline'},
            state=dict(keypoints='float64 ndarray', scales='float64 ndarray', octaves='int ndarray', orientations='float64 ndarray', descriptors='uint8 ndarray', sigmas='float64 ndarray'),
            providers=dict(scale_space='C++ Gaussian DoG pyramid, keypoint refinement and 128-D descriptors'),
            workers=dict(detect_and_extract='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Bounded 2D C-order untagged float32/float64/uint8 images.'],
            public_parity_test='tests/test_sift_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'future.TrainableSegmenter': dict(
            version='trainable-segmenter-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'owned-python-estimator-state', 'compute_features': 'python-feature-callback', 'fit': 'cpp-training-gather-with-clf-fit', 'predict': 'numpy-reshape-with-clf-predict'},
            state=dict(clf='user or sklearn RandomForest classifier', features_func='feature extraction callback', features='computed feature tensor'),
            providers=dict(gather='C++ positive-label index gather', classifier='User estimator or lazy sklearn RandomForestClassifier when available'),
            workers=dict(fit='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Default classifier requires optional scikit-learn; custom estimators and C++ gather work without sklearn.'],
            public_parity_test='tests/test_io_future_data_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'graph.MCP': dict(
            version='mcp-class-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-dijkstra-mcp' if m in ('find_costs', 'traceback', 'goal_reached') else 'owned-cpp-or-view-state' for m in ('__init__','__new__','__reduce__','__reduce_cython__','__setstate__','__setstate_cython__','find_costs','goal_reached','offsets','traceback')},
            state=dict(costs='float64 array', offsets='intp ndarray view'),
            providers=dict(search='C++ binary-heap Dijkstra/MCP front propagation'),
            workers=dict(find_costs='Ordered serial priority queue, default 1'),
            compatibility_boundaries=['1D..9D numeric cost arrays; custom Python subclasses retain hook callbacks.'],
            public_parity_test='tests/test_graph_paths_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'graph.MCP_Connect': dict(
            version='mcp-connect-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-dijkstra-mcp' if m in ('find_costs', 'traceback', 'goal_reached', 'create_connection') else 'owned-cpp-or-view-state' for m in ('__init__','__new__','__reduce__','__reduce_cython__','__setstate__','__setstate_cython__','create_connection','find_costs','goal_reached','offsets','traceback')},
            state=dict(costs='float64 array', offsets='intp ndarray view'),
            providers=dict(search='C++ multi-front MCP connection search'),
            workers=dict(find_costs='Ordered serial priority queue, default 1'),
            compatibility_boundaries=['1D..9D numeric cost arrays.'],
            public_parity_test='tests/test_graph_paths_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'graph.MCP_Flexible': dict(
            version='mcp-flexible-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-dijkstra-mcp' if m in ('find_costs', 'traceback', 'goal_reached', 'examine_neighbor', 'travel_cost', 'update_node') else 'owned-cpp-or-view-state' for m in ('__init__','__new__','__reduce__','__reduce_cython__','__setstate__','__setstate_cython__','examine_neighbor','find_costs','goal_reached','offsets','traceback','travel_cost','update_node')},
            state=dict(costs='float64 array', offsets='intp ndarray view'),
            providers=dict(search='C++ flexible MCP search with Python override hooks'),
            workers=dict(find_costs='Ordered serial priority queue, default 1'),
            compatibility_boundaries=['1D..9D numeric cost arrays.'],
            public_parity_test='tests/test_graph_paths_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'graph.MCP_Geometric': dict(
            version='mcp-geometric-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-dijkstra-mcp' if m in ('find_costs', 'traceback', 'goal_reached') else 'owned-cpp-or-view-state' for m in ('__init__','__new__','__reduce__','__reduce_cython__','__setstate__','__setstate_cython__','find_costs','goal_reached','offsets','traceback')},
            state=dict(costs='float64 array', offsets='intp ndarray view'),
            providers=dict(search='C++ geometric path-length weighted MCP search'),
            workers=dict(find_costs='Ordered serial priority queue, default 1'),
            compatibility_boundaries=['1D..9D numeric cost arrays.'],
            public_parity_test='tests/test_graph_paths_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'graph.RAG': dict(
            version='rag-class-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-rag-edge-builder' if m in ('__init__', 'merge_nodes', 'next_id') else 'networkx-graph-state' for m in ('__contains__','__getitem__','__init__','__iter__','__len__','__new__','__str__','add_edge','add_edges_from','add_node','add_nodes_from','add_weighted_edges_from','adj','adjacency','clear','clear_edges','copy','degree','edge_subgraph','edges','fresh_copy','get_edge_data','has_edge','has_node','is_directed','is_multigraph','merge_nodes','name','nbunch_iter','neighbors','next_id','nodes','number_of_edges','number_of_nodes','order','remove_edge','remove_edges_from','remove_node','remove_nodes_from','size','subgraph','to_directed','to_directed_class','to_undirected','to_undirected_class','update')},
            state=dict(graph='NetworkX Graph subclass populated by C++ neighbor adjacency scanner'),
            providers=dict(graph_state='NetworkX Graph base class', adjacency='C++ 1D-3D connectivity edge/node extraction'),
            workers=dict(__init__='Single-host NetworkX graph insertion after C++ adjacency extraction'),
            compatibility_boundaries=['Integer label_image up to 3D on native RAG edge extraction.'],
            public_parity_test='tests/test_graph_rag_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'io.ImageCollection': dict(
            version='io-collection-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-concatenate-or-stock-collection' if m == 'concatenate' else 'inherited-skimage-io-collection' for m in ('__getitem__','__init__','__iter__','__len__','__str__','concatenate','conserve_memory','files','reload')},
            state=dict(files='glob pattern file list', data='cached object frame array', conserve_memory='bool'),
            providers=dict(concatenation='C++ io_concatenate contiguous/strided fast path', collection='Inherited skimage.io.ImageCollection indexing and plugin loading'),
            workers=dict(concatenate='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Fallback for ragged/unaligned frames and custom loader subclasses.'],
            public_parity_test='tests/test_io_future_data_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'io.MultiImage': dict(
            version='io-multiimage-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-concatenate-or-stock-collection' if m == 'concatenate' else 'inherited-skimage-io-multiimage' for m in ('__getitem__','__init__','__iter__','__len__','__str__','concatenate','conserve_memory','filename','files','reload')},
            state=dict(filename='multipage file path', files='frame list', data='cached frames'),
            providers=dict(concatenation='C++ io_concatenate via ImageCollection', loader='Inherited skimage.io.MultiImage'),
            workers=dict(concatenate='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Inherits ImageCollection concatenation and stock MultiImage reading.'],
            public_parity_test='tests/test_io_future_data_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'measure.CircleModel': dict(
            version='circle-model-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'inherited-state', 'estimate': 'cpp-circle-fit', 'from_estimate': 'cpp-circle-fit', 'params': 'inherited-property', 'predict_xy': 'cpp-circle-predict', 'residuals': 'cpp-circle-residuals'},
            state=dict(params='(xc, yc, r) float64 tuple/ndarray'),
            providers=dict(kernels='C++ circle Taubin/hyper fit, distance residuals and parametric prediction'),
            workers=dict(fit='Single-thread C++ linear least squares, default 1'),
            compatibility_boundaries=['Real 2D finite float64 coordinate arrays without metadata tags.'],
            public_parity_test='tests/test_geometric_models_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'measure.EllipseModel': dict(
            version='ellipse-model-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'inherited-state', 'estimate': 'cpp-ellipse-fit', 'from_estimate': 'cpp-ellipse-fit', 'params': 'inherited-property', 'predict_xy': 'cpp-ellipse-predict', 'residuals': 'cpp-ellipse-residuals'},
            state=dict(params='(xc, yc, a, b, theta) float64 tuple/ndarray'),
            providers=dict(kernels='C++ conic fit, Newton orthogonal residual solver and parametric prediction; preserves complex-eigenvector NumPy error semantics when active'),
            workers=dict(fit='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Matches upstream TypeError on NumPy builds returning complex eigensystems for real symmetric inputs unless SDK direct call is used.'],
            public_parity_test='tests/test_geometric_models_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'measure.LineModelND': dict(
            version='line-model-nd-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={'__init__': 'owned-python-state', 'estimate': 'cpp-or-svd-line-fit', 'from_estimate': 'cpp-or-svd-line-fit', 'params': 'tuple-property', 'predict': 'cpp-line-predict', 'predict_x': 'cpp-line-predict', 'predict_y': 'cpp-line-predict', 'residuals': 'cpp-line-residuals'},
            state=dict(params='(origin, direction) float64 arrays'),
            providers=dict(kernels='C++ SVD/projection residuals and coordinate prediction', fallback='Upstream compatibility on unsupported protocols/dtypes'),
            workers=dict(residuals='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Finite ND float64 coordinates; 0.26 estimator/failure contract preserved.'],
            public_parity_test='tests/test_line_model_nd_lifecycle.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'measure.RansacModelProtocol': dict(
            version='ransac-model-protocol-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'typing-protocol-contract' for m in ('__class_getitem__','__init__','__init_subclass__','__subclasshook__','from_estimate','residuals')},
            state=dict(protocol='runtime_checkable typing.Protocol structural interface for ransac'),
            providers=dict(protocol='Canonical skimage.measure.fit.RansacModelProtocol metadata'),
            workers=dict(protocol='Python typing metadata only'),
            compatibility_boundaries=['Canonical protocol class identity preserved for isinstance checks and user custom models.'],
            public_parity_test='tests/test_geometric_models_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'transform.EssentialMatrixTransform': dict(
            version='epipolar-transform-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-sampson-residuals-or-numpy-svd-fit' if m in ('estimate','from_estimate','residuals') else 'epipolar-matrix-state' for m in ('__call__','__init__','dimensionality','estimate','from_estimate','identity','inverse','residuals')},
            state=dict(params='3x3 Essential matrix ndarray'),
            providers=dict(fitting='C++ normalized 8-point build + NumPy SVD rank-2 enforcement', residuals='C++ Sampson distance'),
            workers=dict(residuals='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Planar 2D point pairs in float64.'],
            public_parity_test='tests/test_epipolar_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'transform.FundamentalMatrixTransform': dict(
            version='epipolar-transform-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-sampson-residuals-or-numpy-svd-fit' if m in ('estimate','from_estimate','residuals') else 'epipolar-matrix-state' for m in ('__call__','__init__','dimensionality','estimate','from_estimate','identity','inverse','residuals')},
            state=dict(params='3x3 Fundamental matrix ndarray'),
            providers=dict(fitting='C++ normalized 8-point build + NumPy SVD rank-2 enforcement', residuals='C++ Sampson distance'),
            workers=dict(residuals='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Planar 2D point pairs in float64.'],
            public_parity_test='tests/test_epipolar_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'transform.PiecewiseAffineTransform': dict(
            version='piecewise-affine-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-barycentric-warp-or-qhull-fit' for m in ('__call__','__init__','estimate','from_estimate','identity','inverse','residuals')},
            state=dict(affines='list of AffineTransform simplices', inverse_affines='inverse simplex transforms'),
            providers=dict(triangulation='SciPy Delaunay simplex ordering on public fit; C++ barycentric simplex evaluation and SDK Delaunay', transform='C++ per-coordinate simplex evaluation'),
            workers=dict(__call__='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['Finite 2D point sets without dtype metadata tags.'],
            public_parity_test='tests/test_piecewise_affine_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'transform.PolynomialTransform': dict(
            version='polynomial-transform-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-horner-eval-or-numpy-svd-fit' for m in ('__call__','__init__','estimate','from_estimate','identity','inverse','residuals')},
            state=dict(params='(2, K) float64 polynomial coefficient array'),
            providers=dict(eval='C++ Horner/monomial coordinate evaluation', fitting='C++ design matrix + NumPy SVD'),
            workers=dict(__call__='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['2D coordinates without dtype tags.'],
            public_parity_test='tests/test_polynomial_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
        'transform.ThinPlateSplineTransform': dict(
            version='tps-transform-v1', registered=api in native_classes(), implementation='native-class-partial',
            members={m: 'cpp-tps-radial-kernel' for m in ('__call__','__init__','estimate','from_estimate','inverse')},
            state=dict(src='control coordinates', _coeffs='spline weights ndarray'),
            providers=dict(kernel='C++ TPS radial basis linear solve and coordinate evaluation'),
            workers=dict(__call__='Shared process-global worker limit, default 1'),
            compatibility_boundaries=['2D control points without dtype tags.'],
            public_parity_test='tests/test_thin_plate_spline_public.py', frozen_contract=None, parity_evidence=None, performance_evidence=None,
        ),
    }
    if api in _EXTRA_CLASS_SPECS:
        spec = dict(_EXTRA_CLASS_SPECS[api])
        spec['members'] = dict(spec['members'])
        return spec
    if module!='transform' or not separator or name not in _CLASS_EXTRA_MEMBERS:
        raise KeyError(api)
    members=_CLASS_BASE_MEMBERS+_CLASS_EXTRA_MEMBERS[name]
    return dict(version='geometric-class-v1',registered=api in native_classes(),
        implementation='native-class-partial',
        members={member:_CLASS_MEMBER_EXECUTION[member] for member in members},
        state=dict(params='mutable ndarray; constructor and __array__ preserve documented aliases',
                   user_attributes='supported',inverse='independent snapshot',
                   estimation='replaces params; preserves original failure/state behavior'),
        providers=dict(coordinates='C++ scalar/runtime AVX2 for default-policy real float64 work; NumPy for exceptional/dtype/protocol policies',
                       fitting='Own NumPy SVD/normalization/Umeyama; no upstream transform class calls',
                       matrix='NumPy inverse/composition/determinants; SciPy 3D Euler construction',
                       metadata='Own class/failure objects; pinned inspect.signature display shim'),
        workers=dict(coordinates='shared C++ process-global limit, default one; optional parallel workers',
                     math_providers='NumPy/SciPy thread pools are external; constrain BLAS/OMP separately'),
        compatibility_boundaries=[
            'FailedEstimationAccessError uses the canonical public util exception metadata provider; own subclass only when scikit-image is unavailable.',
            'FailedEstimation pickle round-trip preserves the pinned upstream RecursionError; valid fitted models pickle normally.',
            'Pinned return-annotation display mentions upstream spelling; executable annotations/failure objects are native.'],
        public_parity_test='tests/test_transform_classes_public.py',
        frozen_contract='tests/test_transform_class_contracts.py',
        parity_evidence=None,performance_evidence=None)


FLOOD_FILL_FUNCTIONS=('morphology.flood','morphology.flood_fill','segmentation.flood','segmentation.flood_fill')

LOCAL_EXTREMA_FUNCTIONS = ('morphology.local_maxima', 'morphology.local_minima')

PYRAMID_FUNCTIONS = ('transform.pyramid_reduce', 'transform.pyramid_expand')
PYRAMID_GENERATOR_FUNCTIONS = ('transform.pyramid_gaussian', 'transform.pyramid_laplacian')
HAAR_FUNCTIONS = ('feature.draw_haar_like_feature', 'feature.haar_like_feature', 'feature.haar_like_feature_coord')
THINNING_FUNCTIONS = ('morphology.thin', 'morphology.skeletonize')
HULL_FUNCTIONS = ('morphology.convex_hull_image', 'morphology.convex_hull_object')
HOUGH_FUNCTIONS = (
    'transform.hough_circle', 'transform.hough_line', 'transform.hough_line_peaks',
    'transform.hough_circle_peaks', 'transform.hough_ellipse', 'transform.probabilistic_hough_line',
)
MEDIAL_FUNCTIONS = ('morphology.medial_axis',)
ISOTROPIC_FUNCTIONS = (
    'morphology.isotropic_erosion', 'morphology.isotropic_dilation',
    'morphology.isotropic_opening', 'morphology.isotropic_closing',
)


def native_dtypes(api):
    if api in BMP_CASES:
        return ('uint8',)
    if api in ('feature.local_binary_pattern', 'draw.polygon_perimeter', 'draw.rectangle_perimeter', 'filters.try_all_threshold'):
        return ('uint8',)
    if api == 'transform.resize_local_mean':
        return ('uint8', 'uint16')
    if api in ('restoration.denoise_nl_means', 'restoration.denoise_wavelet', 'restoration.inpaint_biharmonic',
               'restoration.unwrap_phase', 'restoration.estimate_sigma', 'restoration.richardson_lucy',
               'registration.phase_cross_correlation',
               'segmentation.inverse_gaussian_gradient',
               'segmentation.morphological_chan_vese', 'segmentation.morphological_geodesic_active_contour',
               'registration.optical_flow_ilk', 'registration.optical_flow_tvl1'):
        return ('float32', 'float64')
    if api in ('data.checkerboard', 'data.file_hash', 'data.shepp_logan_phantom',
               'feature.corner_subpix', 'feature.fisher_vector', 'feature.learn_gmm', 'feature.plot_matched_features',
               'future.fit_segmenter', 'future.manual_lasso_segmentation', 'future.manual_polygon_segmentation', 'future.predict_segmenter',
               'graph.route_through_array', 'graph.shortest_path', 'graph.pixel_graph',
               'graph.rag_mean_color', 'graph.rag_boundary', 'graph.central_pixel', 'graph.cut_threshold', 'graph.cut_normalized', 'graph.merge_hierarchical', 'graph.show_rag',
               'io.concatenate_images', 'io.load_sift', 'io.load_surf', 'io.pop', 'io.push',
               'measure.marching_cubes', 'measure.ransac', 'morphology.remove_objects_by_distance',
               'segmentation.active_contour', 'transform.estimate_transform', 'transform.radon', 'transform.iradon', 'transform.iradon_sart', 'transform.warp_coords',
               'util.lookfor'):
        if api == 'morphology.remove_objects_by_distance':
            return ('uint8', 'int32')
        return ('float64',)
    if api in ('feature.graycomatrix', 'feature.corner_orientations', 'feature.multiblock_lbp'):
        return ('uint8',)
    if api in ('feature.graycoprops', 'feature.daisy', 'feature.hog', 'feature.match_template', 'feature.multiscale_basic_features',
               'feature.canny', 'feature.peak_local_max', 'feature.corner_peaks', 'feature.corner_fast',
               'feature.blob_dog', 'feature.blob_log', 'feature.blob_doh',
               'restoration.wiener', 'restoration.unsupervised_wiener',
               'restoration.denoise_invariant', 'restoration.calibrate_denoiser', 'restoration.cycle_spin',
               'segmentation.slic', 'segmentation.watershed', 'segmentation.felzenszwalb', 'segmentation.quickshift', 'segmentation.random_walker', 'segmentation.chan_vese',
               'transform.warp', 'transform.rotate', 'transform.swirl', 'transform.warp_polar', 'util.apply_parallel'):
        return ('uint8', 'float64')
    if api == 'feature.match_descriptors':
        return ('bool',)
    if api in (*THINNING_FUNCTIONS, *HULL_FUNCTIONS, 'transform.hough_circle',
               'transform.hough_line', 'transform.hough_ellipse', 'transform.probabilistic_hough_line'):
        return ('bool', 'uint8')
    if api in (*MEDIAL_FUNCTIONS, *ISOTROPIC_FUNCTIONS):
        return ('bool',)
    if api == 'feature.corner_moravec':
        return ('uint8',)
    if api == 'measure.regionprops_table':
        return ('int32',)
    if api == 'restoration.denoise_bilateral':
        return ('float32', 'float64')
    if api == 'transform.hough_line_peaks':
        return ('uint64',)
    if api == 'transform.hough_circle_peaks':
        return ('float64',)
    if api == 'util.random_noise':
        return ('uint8', 'uint16', 'float64')
    if api == 'draw.random_shapes':
        # The image is a shape carrier. The generated image is always uint8.
        return ('uint8',)
    if api == 'feature.draw_haar_like_feature':
        return ('bool', 'uint8', 'float32', 'float64')
    if api == 'feature.haar_like_feature':
        return ('bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64', 'float32', 'float64')
    if api == 'feature.haar_like_feature_coord':
        return ('uint8',)
    if api == 'transform.order_angles_golden_ratio':
        return ('bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64', 'float16', 'float32', 'float64')
    if api == 'measure.pearson_corr_coeff':
        return ('float64',)
    if api in ('morphology.local_maxima', 'morphology.local_minima'):
        return ('int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64')
    if api=='restoration.rolling_ball':return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64','float16','float32','float64')
    """Dtypes covered by the default native per-function parity/benchmark case."""
    if api=='transform.frt2':return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64','float16','float32','float64','complex64','complex128')
    if api=='transform.ifrt2':return ('bool','uint8','uint16','uint32','uint64')
    if api in ('morphology.flood','morphology.flood_fill','segmentation.flood','segmentation.flood_fill'):return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64','float32','float64')
    if api=='metrics.variation_of_information':return ('int8','uint8','int16','uint16','int32','uint32','int64','uint64')
    if api in ('metrics.hausdorff_distance', 'metrics.hausdorff_pair'):
        return ('bool', 'uint8')
    if api == 'draw.ellipsoid_stats':
        return ('float64',)
    if api == 'segmentation.expand_labels':
        return ('int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64')
    if api == 'metrics.structural_similarity':
        return ('float32', 'float64')
    if api in ('metrics.adapted_rand_error','metrics.contingency_table'):return ('int8','uint8','int16','uint16','int32','uint32','int64','uint64')
    if api in ('util.slice_along_axes','util.view_as_blocks','util.view_as_windows'):return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64','float16','float32','float64','complex64','complex128')
    if api=='util.crop':return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64','float16','float32','float64','complex64','complex128')
    if api=='util.regular_grid':return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64','float32','float64')
    if api=='segmentation.join_segmentations':return ('int8','uint8','int16','uint16','int32','uint32','int64','uint64')
    if api=='segmentation.find_boundaries':return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64')
    if api in ('segmentation.mark_boundaries','feature.draw_multiblock_lbp'):return ('bool','int8','uint8','int16','uint16','int32','uint32','int64','uint64','float16','float32','float64')
    if api=='draw.set_color':return ('float32','float64')
    if api in ('draw.polygon','draw.polygon2mask'):return ('uint8','float32','float64')
    if api == 'draw.line_nd':
        return ('float16','float32','float64','int8','uint8','int64','uint64')
    if api == 'measure.regionprops':
        return ('int8','uint8','int16','uint16','int32','uint32','int64','uint64')
    # Only a descriptor-carrier projection: level sets consume image.shape,
    # never image pixels or an image dtype. This is not dtype coverage.
    # Drawing labels are SHAPE carriers only; no image pixel dtype is consumed.
    if (api in DRAW_COORDINATE_FUNCTIONS or api in ('draw.circle_perimeter','draw.line_aa','draw.circle_perimeter_aa','draw.ellipse_perimeter','draw.bezier_curve')):return ('uint8','float32','float64')
    if api in LEVEL_SET_FUNCTIONS:return ('uint8',)
    if api in ROLLING_KERNEL_FUNCTIONS:return ('float64',)
    if api in ('measure.approximate_polygon','measure.subdivide_polygon'):return ('float64',)
    # These are actual prepared coordinate dtypes, not image-pixel parity.
    if api == 'color.combine_stains':return ('uint8','float16','float32','float64')
    if api == 'util.label_points':return ('uint8','float32','float64')
    if api == 'util.map_array':return ('uint8',)
    if api == 'measure.moments_normalized':return ('float32','float64')
    if api in ('morphology.remove_small_objects','morphology.remove_small_holes','segmentation.relabel_sequential'):
        return ('uint8',)
    if api.startswith('filters.rank.'):
        # Shared descriptor smoke tests use these three sample constructors;
        # the frozen rank corpus separately covers full integer/half widths.
        return ('uint8','float32','float64')
    if api in ('feature.hessian_matrix_eigvals','feature.structure_tensor_eigenvalues'):return ('float32','float64')
    if api in ('filters.threshold_otsu', 'exposure.histogram',
               'exposure.cumulative_distribution', 'exposure.equalize_hist'):
        return ('uint8',)
    return ('uint8', 'float32', 'float64')


def execution_kind(api):
    """Identify metadata and provider calls separately from C++ image kernels."""
    if api in native_classes():return 'stateful-class'
    if api == 'filters.threshold_mean':return 'primitive-provider'
    return 'metadata' if api in ('util.dtype_limits','color.xyz_tristimulus_values','morphology.mirror_footprint') else 'native'


def needs_color_input(api):
    """Default parity/benchmark sample layout, reviewed alongside the registry."""
    return (api.startswith('color.') and api not in ('color.label2rgb','color.gray2rgb','color.gray2rgba','color.xyz_tristimulus_values')) or api in (*BMP_CASES, 'segmentation.felzenszwalb', 'segmentation.quickshift', 'segmentation.slic')


def flood_fill_contract():
    return dict(canonical=('morphology.flood','morphology.flood_fill'),identity_aliases=('segmentation.flood','segmentation.flood_fill'),
        kernel='Owned ordered serial BFS/mask, current native POD copy and final writes; shared worker setting unchanged, no artificial BFS parallelism',
        providers='NumPy image.min full-image reduction, count_nonzero full-mask reduction, converted/broadcast selected RHS temporary, scalar tolerance/neighbor metadata and allocation; NOT provider-free',
        gaps='Bool tolerance source-limit frontier, non-POD/protocol/extended types, Windows-original/fullFP/genuine/performance remain pending')


BMP_CASES = ('io.imread', 'io.imsave', 'io.imread_collection', 'io.imread_collection_wrapper')
DESCRIPTOR_WIDTHS = {'io.load_sift': 128, 'io.load_surf': 64}
FILE_CASES = (*BMP_CASES, *DESCRIPTOR_WIDTHS)
STACK_CASES = ('io.pop', 'io.push')
MANUAL_CASES = ('future.manual_polygon_segmentation', 'future.manual_lasso_segmentation')
RAG_CASES = ('graph.cut_normalized', 'graph.cut_threshold', 'graph.merge_hierarchical')
# These inputs contain a package-specific object or a mutable estimator.
LOCAL_ARGUMENTS = (*RAG_CASES, 'measure.ransac', 'transform.warp_coords', 'future.fit_segmenter')


def _descriptor_file(api, directory, count):
    """Lowe SIFT and SURF text formats have different headers and record layouts."""
    width = DESCRIPTOR_WIDTHS[api]
    sift = api == 'io.load_sift'
    path = directory / ('features.key' if sift else 'features.surf')
    with path.open('w', encoding='ascii', newline='\n') as stream:
        # SURF counts the Laplacian sign as part of the descriptor length.
        stream.write(f'{count} {width}\n' if sift else f'{width + 1}\n{count}\n')
        for i in range(count):
            if sift:
                stream.write(f'{i}.5 {i + 1}.25 2.0 -0.5 ')
                values = (str((i + j) % 256) for j in range(width))
            else:
                stream.write(f'{i + 1}.25 {i}.5 0.5 0.125 0.25 {1 if i % 2 else -1} ')
                values = (str(((i + j) % 32 - 16) / 64) for j in range(width))
            stream.write(' '.join(values) + '\n')
    return str(path)


def paired_default_calls(api, image, native, reference, *, directory=None):
    """Return native args, reference args and shared options, before either timer."""
    if api in FILE_CASES:
        if api in DESCRIPTOR_WIDTHS:
            path = _descriptor_file(api, directory, image.shape[0])
            return (path,), (path,), {}
        if api == 'io.imsave':
            return ((str(directory / 'nat.bmp'), image), (str(directory / 'ref.bmp'), image),
                    {'check_contrast': False})
        path = str(directory / 'image.bmp')
        reference.imsave(path, image, check_contrast=False)
        if api == 'io.imread_collection_wrapper':
            return (native.imread,), (reference.imread,), {}
        args = ([path],) if api == 'io.imread_collection' else (path,)
        return args, args, {}
    args, options = default_call(api, image, module=native)
    if api in LOCAL_ARGUMENTS:
        original_args, _ = default_call(api, image, module=reference)
    else:
        original_args = args
    return args, original_args, options


@contextmanager
def stack_batch(api, module, image, count):
    """Reserve one entry per pop; unwind only this batch, including partial failures."""
    import numpy as np
    marker = np.empty(0, dtype=np.uint8)
    module.push(marker)
    try:
        if api == 'io.pop':
            for _ in range(count):
                module.push(image)
        yield
    finally:
        remaining = 0
        identities_match = True
        while (item := module.pop()) is not marker:
            identities_match &= item is image
            remaining += 1
    # On a failed batch propagate the original exception after cleanup.
    if not identities_match:
        raise AssertionError(f'{api} did not preserve stack identity/order')
    if remaining != (count if api == 'io.push' else 0):
        raise AssertionError(f'{api} left {remaining} images after {count} calls')


@contextmanager
def figure_batch():
    """Close only figures created by a headless reference batch, even on error."""
    from matplotlib import pyplot as plt
    existing = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def default_call(api, image, *, module=None):
    if module is None and api in LOCAL_ARGUMENTS:
        import slimcv
        module = getattr(slimcv, api.split('.')[0])
    if api in HULL_FUNCTIONS:
        import numpy as np

        # A connected L-shaped binary field keeps generic parity in native scope.
        height, width = image.shape
        field = np.zeros_like(image, order='C')
        field[:(height + 1) // 2, :] = 1
        field[:, :(width + 1) // 2] = 1
        return (field,), {}
    if api == 'feature.match_descriptors':
        import numpy as np

        rows, columns = np.ogrid[:image.shape[0], :image.shape[1]]
        left = np.empty(image.shape, dtype=image.dtype)
        right = np.empty_like(left)
        left[...] = (3 * columns + 5 * rows + rows * columns) % 11 < 4
        right[...] = left[::-1]
        return (left, right), {}
    if api == 'transform.hough_circle':
        return (image, (0, 3, 5)), {}
    if api == 'transform.hough_line_peaks':
        import numpy as np

        rows, columns = image.shape
        votes = np.zeros(image.shape, dtype=image.dtype)
        votes[rows // 4, columns // 4] = 12
        votes[rows // 2, columns // 2] = 8
        votes[3 * rows // 4, 3 * columns // 4] = 5
        angles = np.linspace(-np.pi / 2, np.pi / 2, columns, endpoint=False, dtype=np.float64)
        distances = np.arange(rows, dtype=np.float64) - rows // 2
        return (votes, angles, distances), {'min_distance': 1, 'min_angle': 1, 'threshold': 0}
    if api == 'transform.hough_circle_peaks':
        import numpy as np

        hspaces = np.empty((2, *image.shape), dtype=image.dtype)
        hspaces[0] = image
        hspaces[1] = image[::-1]
        radii = np.array([3, 5], dtype=np.intp)
        return (hspaces, radii), {'threshold': 0.0}
    if api == 'transform.hough_ellipse':
        import numpy as np

        height, width = image.shape
        field = np.zeros_like(image, order='C')
        mr, mc = min(height, 11) // 2, min(width, 11) // 2
        for dr, dc in ((-2, -1), (-2, 0), (-2, 1), (-1, -2), (-1, 2),
                       (0, -2), (0, 2), (1, -2), (1, 2), (2, -1), (2, 0), (2, 1)):
            if 0 <= mr + dr < height and 0 <= mc + dc < width:
                field[mr + dr, mc + dc] = 1
        return (field,), {'threshold': 2, 'accuracy': 1, 'min_size': 2, 'max_size': None}
    if api == 'transform.probabilistic_hough_line':
        import numpy as np

        height, width = image.shape
        field = np.zeros_like(image, order='C')
        field[height // 2, :] = 1
        field[:, width // 2] = 1
        return (field,), {'threshold': 3, 'line_length': 4, 'line_gap': 2, 'rng': 739}
    if api == 'morphology.medial_axis':
        return (image,), {'rng': 739}
    if api == 'transform.hough_line':
        return (image,), {}
    if api == 'restoration.denoise_bilateral':
        return (image,), {'win_size': 5, 'sigma_color': 0.125, 'bins': 32}
    if api == 'measure.regionprops_table':
        import numpy as np

        height, width = image.shape
        field = np.zeros_like(image, order='C')
        field[1:height // 2 + 1, 1:width // 2 + 1] = 1
        field[height // 2:, width // 2:] = 2
        return (field, None, ('label', 'bbox')), {}
    if api.startswith('morphology.isotropic_'):
        return (image, 3.0), {}
    if api == 'feature.corner_moravec':
        return (image, 1), {}
    if api in PYRAMID_GENERATOR_FUNCTIONS:
        return (image,), {'max_layer': 2}
    if api == 'measure.find_contours':
        level = 127.5 if image.dtype.name == 'uint8' else 0.5
        return (image,), {'level': level}
    if api == 'util.random_noise':
        return (image,), {'rng': 739}
    if api == 'draw.random_shapes':
        return (image.shape, 4), {'min_shapes': 4, 'min_size': 3, 'max_size': 9,
                                  'shape': 'rectangle', 'allow_overlap': True,
                                  'channel_axis': None, 'rng': 739}
    if api == 'feature.haar_like_feature_coord':
        height, width = image.shape[:2]
        return (min(width, 3), min(height, 3), 'type-2-x'), {}
    if api == 'feature.haar_like_feature':
        return (image, 0, 0, 2, 2, 'type-2-x'), {}
    if api == 'feature.draw_haar_like_feature':
        height, width = image.shape[:2]
        point = [(0, 0), (0, 0)]
        return (image, 0, 0, width, height, [[point]]), {'rng': 739}
    if api == 'data.binary_blobs':
        return (), {'length': 24, 'rng': 86427}
    if api == 'draw.ellipsoid_stats':
        return (1.0, 2.0, 3.0), {}
    if api == 'segmentation.expand_labels':
        import numpy as np
        labels = np.array([[1, 0, 2], [0, 0, 0]], dtype=image.dtype)
        return (labels,), {}
    """Arguments for the shared default parity/performance workload."""
    if api == 'transform.order_angles_golden_ratio':
        import numpy as np
        return (np.asarray([0, 1], dtype=image.dtype),), {}
    if api == 'measure.pearson_corr_coeff':
        import numpy as np
        return (np.asarray([0, 1, 2, 3], dtype=image.dtype),
                np.asarray([0, 2, 3, 1], dtype=image.dtype)), {}
    if api=='restoration.rolling_ball':return (image,),{'radius':1}
    if api=='segmentation.find_boundaries':
        import numpy as np
        return (np.array([[0,1,0],[1,1,0]],dtype=image.dtype),),{}
    if api=='draw.polygon':return ([1,1,4],[1,5,2]),{}
    if api=='draw.polygon2mask':return ((6,7),[[1,1],[1,5],[4,2]]),{}
    if api=='draw.bezier_curve':return (0,0,1,4,6,6,1.),{}
    if api=='draw.set_color':
        import numpy as np
        if image.dtype==np.dtype(np.float32):
            frame=(np.arange(16,dtype=np.float32).reshape(4,4)/32).astype(image.dtype)
            columns=np.array([1,2,3,0],dtype=np.intp)
        else:
            frame=(np.arange(60,dtype=np.float64).reshape(4,5,3)/64)[:,:,0].astype(image.dtype)
            columns=np.array([1,2,3,4],dtype=np.intp)
        return (frame,(np.arange(4,dtype=np.intp),columns),np.array([.25])),{'alpha':.5}
    if api == 'draw.ellipse_perimeter':
        # Frozen unequal-axis coordinates; image/dtype are descriptor carriers only.
        return (0,0,2,4), {}
    if api == 'draw.ellipsoid':
        # Frozen unit bool row; descriptor pixels/dtype are not algorithm inputs.
        return (1,1,1), {}
    if api == 'draw.line_nd':
        import numpy as np
        # Actual coordinate dtypes, using existing frozen source-safe rows.
        dtype = np.dtype(image.dtype.str).newbyteorder('=')
        if dtype == np.dtype('int8'):
            start, stop, integer = [120], [-120], True
        elif dtype == np.dtype('uint8'):
            start, stop, integer = [5,6], [1,2], True
        elif dtype == np.dtype('uint64'):
            start, stop, integer = [1,2], [5,7], True
        elif dtype == np.dtype('int64'):
            start, stop, integer = [0,0], [1,3], True
        elif dtype in (np.dtype('float16'),np.dtype('float32'),np.dtype('float64')):
            start, stop, integer = [1.5,-2.5], [4.5,3.5], False
        else:
            raise ValueError('draw.line_nd: default coordinate dtype is outside the frozen partition')
        return (np.array(start,dtype=dtype),np.array(stop,dtype=dtype)), {'endpoint':False,'integer':integer}
    if api in ('morphology.flood','morphology.flood_fill','segmentation.flood','segmentation.flood_fill'):
        seed=(0,)*image.ndim
        return ((image,seed,1)if api.endswith('flood_fill')else(image,seed)),{}
    if api == 'measure.regionprops':
        import numpy as np
        # Frozen 2D constructor case; carrier dtype is used for actual labels.
        labels = np.array([[0,3,3,0],[1,0,3,0],[1,1,0,0]], dtype=image.dtype)
        return (labels,), {'cache': True}
    if api == 'draw.circle_perimeter_aa':
        # Frozen radius2 in an interior8x8 geometry; dtype/pixels are not API inputs.
        return (3,3,2), {'shape':(8,8)}
    if api == 'draw.line_aa':
        rows,columns=image.shape
        return (0,0,rows-1,columns-1),{}
    if api == 'draw.circle_perimeter':
        rows,columns=image.shape
        return (rows//2,columns//2,max(0,min(rows,columns)//3)),{'shape':image.shape}
    if api in DRAW_COORDINATE_FUNCTIONS:
        # Scalar geometry derived only from image.shape, not pixels or dtype.
        rows,columns=image.shape
        if api=='draw.line':return (0,0,rows-1,columns-1),{}
        if api=='draw.rectangle':return ((0,0),),{'extent':image.shape}
        center=((rows-1)/2,(columns-1)/2)
        if api=='draw.disk':return (center,max(.5,min(rows,columns)/2)),{'shape':image.shape}
        return (*center,max(.5,rows/3),max(.5,columns/3)),{'shape':image.shape}
    if api == 'measure.subdivide_polygon':
        import numpy as np
        # Actual coordinate geometry; float64 is the default carrier only.
        return (np.column_stack((np.arange(image.shape[0],dtype=np.float64),image[:,0])),), {'degree':2,'preserve_ends':False}
    if api == 'measure.approximate_polygon':
        import numpy as np
        # Actual coordinate values: row position and the first image column.
        return (np.column_stack((np.arange(image.shape[0],dtype=np.float64),image[:,0])), .5), {}
    if api == 'restoration.ball_kernel':
        return ((min(image.shape)-1)/2, image.ndim), {}
    if api == 'restoration.ellipsoid_kernel':
        return (image.shape, 2.), {}
    if api == 'util.montage':
        # One real grayscale image batch; the dedicated benchmark owns tiling workloads.
        import numpy as np
        return (image[np.newaxis, ...],), {}
    if api == 'util.regular_seeds':
        # Geometry/output-dtype adapter: pixels are not constructor arguments.
        return (image.shape,min(64,max(1,image.size//16))), {'dtype':image.dtype}
    if api == 'util.label_points':
        import numpy as np
        # 2D geometry adapter: all dtypes share the top-left 256x256 window.
        # Coordinates stay 0..255, avoiding uint8 wrapping; output shape is full.
        coords=np.argwhere(image[:256,:256]).astype(image.dtype)
        return (coords,image.shape), {}
    if api == 'util.map_array':
        import numpy as np
        keys=np.arange(256,dtype=np.uint8)
        values=np.arange(256,dtype=np.uint16)*np.uint16(3)+np.uint16(1)
        return (image,keys,values), {}
    if api in LEVEL_SET_FUNCTIONS:
        return (image.shape,), {}
    if api == 'util.compare_images':
        return (image, image[::-1]), {}
    # Perimeter and Euler consume binary data; other API fixtures stay unchanged.
    if api in ('measure.perimeter', 'measure.euler_number'):
        binary = (image > (127 if image.dtype.kind == 'u' else .5)).astype(image.dtype)
        return (binary,), {}
    if api == 'measure.points_in_poly':
        import numpy as np
        points = np.empty((image.shape[0], 2), dtype=image.dtype)
        points.flat[:] = [image.flat[i % image.size] % 7 for i in range(points.size)]
        verts = np.array([[1, 1], [1, 5], [5, 5], [5, 1]], dtype=image.dtype)
        return (points, verts), {}
    if api == 'measure.grid_points_in_poly':
        import numpy as np
        rows, columns = image.shape
        verts = np.array([[0, 0], [0, max(1, columns-1)],
                          [max(1, rows-1), max(1, columns-1)], [max(1, rows-1), 0]], dtype=np.float64)
        return (image.shape, verts), {}
    if api == 'measure.profile_line':
        return (image, (0, 0), (image.shape[0]-1, image.shape[1]-1)), {}
    if api == 'measure.mesh_surface_area':
        import numpy as np
        verts = np.empty((3, 3), dtype=image.dtype)
        verts.flat[:] = [image.flat[i % image.size] for i in range(9)]
        return (verts, np.array([[0, 1, 2]], dtype=np.intp)), {}
    if api in COORDS_MOMENTS_FUNCTIONS:
        import numpy as np
        coords = np.empty((image.shape[0], 2), dtype=image.dtype)
        # Benchmarks consume the first 2*N seeded values. The modulo also
        # keeps the existing one-pixel generic smoke fixture meaningful.
        coords.flat[:] = [image.flat[i % image.size] for i in range(coords.size)]
        return (coords,), {}
    if api in DERIVED_MOMENTS_FUNCTIONS:
        import numpy as np
        # These APIs consume moment tensors, not the fixture image. Prepare
        # one owning 4x4 tensor before either parity calls or timed calls.
        moment = np.empty((4, 4), dtype=image.dtype)
        moment.flat[:] = [image.flat[i % image.size] for i in range(16)]
        if api == 'measure.moments_normalized':
            moment[0, 0] = 4
            moment[1, 0] = moment[0, 1] = 0
        return (moment,), {}
    if api == 'filters.window':
        return ('hann', image.shape), {}
    if api in ('filters.filter_forward', 'filters.filter_inverse', 'filters.wiener'):
        import numpy as np
        def impulse_response(r, c):
            return np.exp(-(r*r + c*c) / 2)
        return (image,), {'impulse_response': impulse_response}
    if api == 'measure.intersection_coeff':
        mask = image > (127 if str(image.dtype) == 'uint8' else .5)
        return (mask, mask[::-1]), {}
    if api == 'measure.manders_coloc_coeff':
        return (image, image > (127 if str(image.dtype) == 'uint8' else .5)), {}
    if api == 'measure.manders_overlap_coeff':
        return (image, image[::-1]), {}
    if api == 'morphology.ellipse':
        return (max(1, image.shape[-1]//16), max(1, image.shape[0]//16)), {'dtype': image.dtype}
    if api == 'morphology.octagon':
        side = max(1, max(image.shape)//32)
        return (side, side), {'dtype': image.dtype}
    if api == 'morphology.octahedron':
        return (max(1, max(image.shape)//64),), {'dtype': image.dtype}
    if api == 'morphology.star':
        return (max(1, max(image.shape)//32),), {'dtype': image.dtype}
    if api == 'morphology.footprint_from_sequence':
        import numpy as np
        return (((np.ones((3,)*image.ndim, dtype=image.dtype), max(1, max(image.shape)//32)),),), {}
    if api=='morphology.reconstruction':return (image,image),{}
    if api in ('morphology.h_maxima','morphology.h_minima'):return (image,1),{}
    if api=='morphology.remove_small_objects':
        # Random uint8 IDs have mixed counts around this threshold, so both
        # retained and removed IDs are represented without input conversion.
        return (image,),{'max_size':max(1,image.size//256)}
    if api=='morphology.remove_small_holes':return (image,),{'max_size':4}
    if api=='segmentation.clear_border':return (image,),{'buffer_size':1 if min(image.shape)>2 else 0}
    if api in ('util.slice_along_axes','util.view_as_blocks','util.view_as_windows'):
        import numpy as np
        shape=(4,5)if api=='util.slice_along_axes'else(4,6)
        a=np.arange(np.prod(shape),dtype=np.int64).astype(image.dtype).reshape(shape)
        if api=='util.slice_along_axes':return (a,[(1,3)if image.dtype.name=='int16'else(0,2)]),{'axes':None,'copy':False}
        return (a,(2,2)),{}if api=='util.view_as_blocks'else{'step':1}
    if api=='util.crop':
        import numpy as np
        return (np.arange(20,dtype=np.int64).astype(image.dtype).reshape(4,5),0),{'copy':False,'order':'K'}
    if api=='util.regular_grid':
        import numpy as np
        return (np.array([5,7],dtype=image.dtype),1 if image.dtype.kind=='b' else 6),{}
    if api=='segmentation.mark_boundaries':
        import numpy as np
        labels=(np.arange(image.size,dtype=np.int64).reshape(image.shape)%3).astype(np.int16)
        labels.flags.writeable=False
        return (image,labels),{'mode':'thick'}
    if api in ('transform.frt2','transform.ifrt2'):
        import numpy as np
        shape=(3,3)if api=='transform.frt2'else(4,3)
        return (np.zeros(shape,dtype=image.dtype),),{}
    if api=='feature.draw_multiblock_lbp':
        return (image,3,3,2,2),{'lbp_code':170,'alpha':0.5}
    if api=='segmentation.join_segmentations':
        import numpy as np
        return (np.array([0,0,1,1,2,2,3,3],dtype=image.dtype).reshape(2,4),
                np.array([0,1,1,0,0,1,1,0],dtype=image.dtype).reshape(2,4)),{}
    if api=='segmentation.relabel_sequential':return (image,),{'offset':3}
    if api.startswith('filters.rank.'):
        import numpy as np
        # Keep the shared smoke workload bounded; the dedicated vector corpus
        # separately tests default and wide channel depths.
        options={'n_bins':16} if api.rsplit('.',1)[1]=='windowed_histogram' else {}
        return (image,np.ones((3,)*image.ndim,np.uint8)),options
    if api=='metrics.variation_of_information':
        import numpy as np
        # The nominal image is a dtype carrier, not a floating-label promise.
        # Integer descriptors retain their width/metadata. Other carriers use
        # the int16 partition already captured by the label-pair contract.
        label_dtype=image.dtype if image.dtype.kind in 'iu' else np.dtype('int16')
        labels=np.array([[0,1,1],[2,2,2]],dtype=label_dtype)
        return (labels,labels.copy()),{}
    if api in ('metrics.adapted_rand_error','metrics.contingency_table'):
        import numpy as np
        # Frozen six-label value partition; image is the actual integer-dtype carrier.
        labels=np.array([[0,1,1],[2,2,2]],dtype=image.dtype)
        test=labels.copy() if api=='metrics.adapted_rand_error' else np.array([[0,2,2],[1,1,2]],dtype=image.dtype)
        return (labels,test),{}
    if api == 'metrics.structural_similarity':
        window = 3 if min(image.shape) < 7 else 7
        return (image, image[::-1].copy()), {'win_size': window, 'data_range': 1.0}
    if api in ('metrics.hausdorff_distance', 'metrics.hausdorff_pair'):
        import numpy as np
        left = np.array([1, 0, 1, 0], dtype=image.dtype)
        right = np.array([0, 1, 0, 1], dtype=image.dtype)
        return (left, right), {}
    if api.startswith('metrics.'):
        return (image,image[::-1]),{}
    if api in ('measure.label','morphology.label'):
        return ((image>(127 if str(image.dtype)=='uint8' else .5)).astype(image.dtype),),{}
    if api=='morphology.footprint_rectangle':return (image.shape,),{'dtype':image.dtype}
    if api in ('morphology.diamond','morphology.disk','morphology.ball'):
        return (max(1,max(image.shape)//16),),{'dtype':image.dtype}
    if api in ('feature.hessian_matrix_eigvals','feature.structure_tensor_eigenvalues'):
        return ([image,image*.2,image*.3],),{}
    if api=='filters.gabor':return (image,.2),{}
    if api=='filters.gabor_kernel':
        import numpy as np
        return (.2,),{'dtype':np.complex64 if image.dtype==np.float32 else np.complex128}
    if api=='exposure.match_histograms':return (image,image[...,::2]),{}
    if api=='transform.downscale_local_mean':return (image,2),{}
    if api=='transform.matrix_transform':
        import numpy as np
        return (np.column_stack((image.ravel(),image.ravel())),np.eye(3)),{}
    if api=='transform.resize':return (image,tuple(max(1,(n+1)//2) for n in image.shape)),{}
    if api=='transform.rescale':return (image,.5),{}
    if api=='transform.integrate':
        return (image,tuple(n//4 for n in image.shape),tuple(3*n//4 for n in image.shape)), {}
    if api=='filters.difference_of_gaussians':return (image,1.), {}
    if api=='filters.correlate_sparse':
        import numpy as np
        kernel=np.zeros((3,)*image.ndim);kernel.flat[0]=.25;kernel.flat[-1]=1
        return (image,kernel),{}
    if api=='filters.apply_hysteresis_threshold':return (image,63 if str(image.dtype)=='uint8' else .25,191 if str(image.dtype)=='uint8' else .75),{}
    if api=='color.rgba2rgb':
        import numpy as np
        return (np.concatenate((image,image[...,:1]),axis=-1),), {}
    if api == 'color.xyz_tristimulus_values':
        return (), {'illuminant':'D65','observer':'2','dtype':image.dtype}
    if api.startswith('color.deltaE_'):
        return (image,image[...,::-1]), {}
    if api == 'color.convert_colorspace':
        return (image,'RGB','HSV'), {}
    if api.startswith('morphology.binary_'):
        # Avoid timing the trivial all-foreground case for numeric inputs.
        return ((image > (127 if str(image.dtype)=='uint8' else .5)).astype(image.dtype),), {}
    if api in ('color.separate_stains','color.combine_stains'):
        MATRICES = _STAIN_MATRICES
        matrix=MATRICES['hed_from_rgb' if api.endswith('separate_stains') else 'rgb_from_hed']
        return (image,matrix), {}
    def _final477_default_call():
        if api in ('data.checkerboard', 'data.shepp_logan_phantom'):
            return (), {}
        if api == 'data.file_hash':
            from pathlib import Path
            return (str(Path(__file__).resolve()),), {}
        if api == 'draw.polygon_perimeter':
            return ([1, 1, max(2, image.shape[0] - 2)], [1, max(2, image.shape[1] - 2), 2]), {'shape': image.shape, 'clip': True}
        if api == 'draw.rectangle_perimeter':
            return ((1, 1),), {'extent': (max(1, image.shape[0] - 2), max(1, image.shape[1] - 2)), 'shape': image.shape}
        if api == 'feature.corner_fast':
            return (image,), {'n': 9, 'threshold': 0.08 if image.dtype.kind == 'f' else 10.0}
        if api == 'feature.corner_orientations':
            import numpy as np
            corners = np.array([[min(3, image.shape[0] - 1), min(3, image.shape[1] - 1)]], dtype=np.intp)
            return (image, corners, np.ones((3, 3), dtype=bool)), {}
        if api == 'feature.graycomatrix':
            return (image, [1], [0.0]), {'levels': 256}
        if api == 'feature.graycoprops':
            import numpy as np
            glcm = np.ones((4, 4, 1, 1), dtype=np.float64)
            return (glcm, 'contrast'), {}
        if api == 'feature.canny':
            return (image,), {'sigma': 1.0}
        if api in ('feature.peak_local_max', 'feature.corner_peaks'):
            return (image,), {'min_distance': 2}
        if api == 'feature.corner_subpix':
            import numpy as np
            corners = np.array([[image.shape[0] // 2, image.shape[1] // 2]], dtype=np.intp)
            return (image, corners), {'window_size': 5}
        if api == 'feature.blob_dog':
            return (image,), {'max_sigma': 4.0}
        if api == 'feature.blob_log':
            return (image,), {'max_sigma': 4.0, 'num_sigma': 3}
        if api == 'feature.blob_doh':
            return (image,), {'max_sigma': 2.0, 'num_sigma': 3, 'threshold': 0.05}
        if api == 'feature.hog':
            return (image,), {'pixels_per_cell': (4, 4), 'cells_per_block': (2, 2)}
        if api == 'feature.daisy':
            return (image,), {'step': 4, 'radius': 4, 'rings': 2, 'histograms': 4, 'orientations': 4}
        if api == 'feature.local_binary_pattern':
            return (image, 8, 1), {}
        if api == 'feature.multiblock_lbp':
            import numpy as np
            return (image.astype(np.uint64, copy=False), 1, 1, 2, 2), {}
        if api == 'feature.match_template':
            return (image, image[:min(3, image.shape[0]), :min(3, image.shape[1])].copy()), {}
        if api == 'feature.multiscale_basic_features':
            return (image,), {'sigma_min': 0.5, 'sigma_max': 2.0, 'num_sigma': 2, 'workers': 1}
        if api in ('feature.fisher_vector', 'feature.learn_gmm'):
            import numpy as np
            rng = np.random.default_rng(7)
            desc = rng.normal(size=(24, 4))
            if api == 'feature.learn_gmm':
                return (desc,), {'n_modes': 2, 'gm_args': {'covariance_type': 'diag', 'random_state': 0}}
            try:
                from sklearn.mixture import GaussianMixture
                gmm = GaussianMixture(n_components=2, covariance_type='diag', random_state=0).fit(desc)
            except ImportError:
                from slimcv.feature import learn_gmm
                gmm = learn_gmm(desc, n_modes=2, gm_args={'covariance_type': 'diag', 'random_state': 0})
            return (desc, gmm), {}
        if api in MANUAL_CASES:
            return (image,), {}
        if api in ('future.fit_segmenter', 'future.predict_segmenter'):
            import numpy as np
            class _RecClf:
                def __init__(self): self.data = None; self.labels = None
                def fit(self, X, y): self.data = X; self.labels = y
                def predict(self, X): return (X[:, 0] > 0.5).astype(np.int64)
            feats = np.arange(image.size * 2, dtype=np.float64).reshape(*image.shape[:2], 2)
            if api == 'future.fit_segmenter':
                labels = np.ones(image.shape[:2], dtype=np.int32)
                return (labels, feats, _RecClf()), {}
            clf = _RecClf()
            return (feats, clf), {}
        if api.startswith('graph.'):
            import numpy as np
            h, w = image.shape[:2]
            if api == 'graph.cut_normalized':
                # Sixteen neighboring regions with a distinct left/right color break.
                # Unlike a three-node RAG, this exercises a real second eigenvector.
                rows = np.arange(h, dtype=np.int32) * 4 // h
                cols = np.arange(w, dtype=np.int32) * 4 // w
                labels = 4 * rows[:, None] + cols
                palette = np.array([(22 * (c >= 2) + r, 22 * (c >= 2) + c, 22 * (c >= 2))
                                    for r in range(4) for c in range(4)], dtype=np.uint8)
                rag = module.rag_mean_color(palette[labels], labels, mode='similarity')
                return (labels, rag), {'thresh': 0.1, 'in_place': False, 'rng': 739}
            costs = np.ones((h, w), dtype=np.float64) + 0.1 * np.asarray(image, dtype=np.float64)
            rgb_costs = np.stack((costs, costs, costs), axis=-1)
            labels = np.zeros((h, w), dtype=np.int32)
            labels[:h // 2, :] = 1
            labels[h // 2:, w // 2:] = 2
            if api == 'graph.route_through_array':
                return (costs, (0, 0), (h - 1, w - 1)), {}
            if api in ('graph.shortest_path', 'graph.pixel_graph'):
                return (costs,), {}
            if api == 'graph.rag_mean_color':
                return (rgb_costs, labels), {}
            if api == 'graph.rag_boundary':
                return (labels, costs), {}
            if api == 'graph.central_pixel':
                from scipy import sparse
                matrix = np.zeros((15, 15), dtype=np.float32)
                for i in range(14):
                    matrix[i, i + 1] = 1
                return (sparse.csr_array(matrix),), {'nodes': np.arange(15), 'shape': (3, 5)}
            rag = module.rag_mean_color(rgb_costs, labels)
            if api == 'graph.cut_threshold':
                return (labels, rag, 0.5), {'in_place': False}
            if api == 'graph.merge_hierarchical':
                return (labels, rag, 0.5, True, False, lambda g, s, d: {}, lambda g, s, d, n: {'weight': g[s][n].get('weight', 1.0)}), {}
        if api == 'io.concatenate_images':
            return ([image, image[::-1].copy()],), {}
        if api == 'io.push':
            return (image,), {}
        if api == 'io.pop':
            return (), {}
        if api in FILE_CASES:
            raise ValueError(f'{api} requires paired_default_calls with a temporary directory')
        if api == 'measure.marching_cubes':
            import numpy as np
            zz, yy, xx_g = np.mgrid[:8, :8, :8]
            vol = (xx_g - 3.5) ** 2 + (yy - 3.5) ** 2 + (zz - 3.5) ** 2
            return (vol, 5.0), {}
        if api == 'measure.ransac':
            import numpy as np
            x = np.linspace(-4., 4., 64)
            y = 2. * x + 1. + np.random.default_rng(739).normal(0., 0.02, x.size)
            y[::4] += 5.
            return (np.column_stack((x, y)), module.LineModelND, 2, 0.25), {'rng': 739, 'max_trials': 40}
        if api == 'morphology.remove_objects_by_distance':
            import numpy as np
            labels = np.zeros(image.shape[:2], dtype=image.dtype)
            labels[1, 1] = 1
            labels[image.shape[0] - 2, image.shape[1] - 2] = 2
            return (labels, 2), {}
        if api == 'registration.phase_cross_correlation':
            return (image, image), {}
        if api in ('registration.optical_flow_ilk', 'registration.optical_flow_tvl1'):
            opts = {'num_warp': 2} if api.endswith('ilk') else {'num_warp': 2, 'num_iter': 3}
            return (image, image), opts
        if api.startswith('restoration.') and api in (
            'restoration.denoise_nl_means', 'restoration.denoise_wavelet',
            'restoration.estimate_sigma', 'restoration.inpaint_biharmonic',
            'restoration.unwrap_phase', 'restoration.richardson_lucy',
            'restoration.wiener', 'restoration.unsupervised_wiener',
            'restoration.denoise_invariant', 'restoration.calibrate_denoiser',
            'restoration.cycle_spin',
        ):
            import numpy as np
            from slimcv.restoration import denoise_tv_chambolle
            if api == 'restoration.denoise_nl_means':
                return (image,), {'patch_size': 3, 'patch_distance': 3}
            if api == 'restoration.denoise_wavelet':
                return (image,), {'wavelet': 'haar', 'wavelet_levels': 1}
            if api == 'restoration.estimate_sigma':
                return (image,), {}
            if api == 'restoration.inpaint_biharmonic':
                mask = np.zeros(image.shape[:2], dtype=bool)
                mask[image.shape[0] // 2, image.shape[1] // 2] = True
                return (image, mask), {}
            if api == 'restoration.unwrap_phase':
                return (image,), {}
            if api == 'restoration.richardson_lucy':
                return (image.astype(np.float64, copy=False), np.ones((3, 3), dtype=np.float64) / 9.0), {'num_iter': 3}
            if api == 'restoration.wiener':
                return (image, np.ones((3, 3), dtype=np.float64) / 9.0, 0.1), {}
            if api == 'restoration.unsupervised_wiener':
                return (image, np.ones((3, 3), dtype=np.float64) / 9.0), {'rng': 739}
            if api == 'restoration.denoise_invariant':
                return (image, denoise_tv_chambolle), {'stride': 2, 'denoiser_kwargs': {'weight': 0.1}}
            if api == 'restoration.calibrate_denoiser':
                return (image, denoise_tv_chambolle, {'weight': [0.1, 0.2]}), {'stride': 2}
            if api == 'restoration.cycle_spin':
                return (image, denoise_tv_chambolle, 1), {'func_kw': {'weight': 0.1}, 'workers': 1}
        if api.startswith('segmentation.') and api in (
            'segmentation.slic', 'segmentation.watershed', 'segmentation.felzenszwalb',
            'segmentation.quickshift', 'segmentation.random_walker',
            'segmentation.active_contour', 'segmentation.chan_vese',
            'segmentation.inverse_gaussian_gradient',
            'segmentation.morphological_chan_vese',
            'segmentation.morphological_geodesic_active_contour',
        ):
            import numpy as np
            if api == 'segmentation.slic':
                return (image,), {'n_segments': 6, 'max_num_iter': 3}
            if api == 'segmentation.watershed':
                markers = np.zeros(image.shape[:2], dtype=np.int32)
                markers[1, 1] = 1
                markers[-2, -2] = 2
                return (image, markers), {}
            if api == 'segmentation.felzenszwalb':
                return (image,), {'scale': 10, 'sigma': 0.5, 'min_size': 5}
            if api == 'segmentation.quickshift':
                return (image,), {'kernel_size': 3, 'max_dist': 5, 'convert2lab': False}
            if api == 'segmentation.random_walker':
                labels = np.zeros(image.shape[:2], dtype=np.int32)
                labels[0, 0] = 1
                labels[-1, -1] = 2
                return (image, labels), {'mode': 'cg_j'}
            if api == 'segmentation.active_contour':
                h, w = image.shape[:2]
                t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                snake = np.column_stack([h / 2 + (h / 4) * np.sin(t), w / 2 + (w / 4) * np.cos(t)])
                return (image, snake), {'max_num_iter': 10}
            if api == 'segmentation.chan_vese':
                return (image,), {'max_num_iter': 8}
            if api == 'segmentation.inverse_gaussian_gradient':
                return (image,), {}
            if api in ('segmentation.morphological_chan_vese', 'segmentation.morphological_geodesic_active_contour'):
                return (image, 4), {}
        if api == 'transform.resize_local_mean':
            import numpy as np
            h, w = image.shape[:2]
            tiled = np.empty((2 * h, 2 * w), dtype=image.dtype)
            tiled[:h, :w] = image
            tiled[:h, w:] = image
            tiled[h:, :w] = image
            tiled[h:, w:] = image
            return (tiled, (h, w)), {}
        if api == 'transform.warp':
            import numpy as np
            return (image, np.eye(3, dtype=np.float64)), {}
        if api == 'transform.warp_coords':
            return (module.AffineTransform(), image.shape[:2]), {}
        if api == 'transform.rotate':
            return (image, 15.0), {}
        if api == 'transform.swirl':
            return (image,), {'radius': 5.0}
        if api == 'transform.warp_polar':
            return (image,), {}
        if api == 'transform.estimate_transform':
            import numpy as np
            src = np.array([[0., 0.], [10., 0.], [0., 10.]], dtype=np.float64)
            dst = np.array([[1., 2.], [11., 3.], [2., 12.]], dtype=np.float64)
            return ('affine', src, dst), {}
        if api == 'transform.radon':
            import numpy as np
            sq = image[:min(image.shape), :min(image.shape)].copy()
            return (sq,), {'theta': np.linspace(0., 180., 6, endpoint=False)}
        if api in ('transform.iradon', 'transform.iradon_sart'):
            import numpy as np
            sino = np.ones((min(image.shape), 6), dtype=np.float64)
            return (sino, np.linspace(0., 180., 6, endpoint=False)), {}
        return None
    custom = _final477_default_call()
    if custom is not None:
        return custom
    return (image,), {}


def set_color_default_result(function,arguments,options):
    """Observe this in-place API on an independent fresh image, including in timing."""
    fresh=(arguments[0].copy(order='K'),*arguments[1:])
    result=function(*fresh,**options)
    assert result is None
    return fresh[0]


def set_color_default_error(image,actual,expected):
    """Compare full mutated images; the public None return alone has no parity credit."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    assert actual is not expected and not np.shares_memory(actual,expected)
    assert actual.dtype==expected.dtype and actual.dtype in (np.dtype(np.float32),np.dtype(np.float64))
    assert actual.dtype.isnative and expected.dtype.isnative
    assert actual.dtype.metadata==expected.dtype.metadata
    assert actual.shape==expected.shape==((4,4) if actual.dtype==np.dtype(np.float32) else (4,5))
    assert actual.strides==expected.strides
    for value in (actual,expected):
        assert value.flags.owndata and value.base is None and value.flags.writeable and value.flags.aligned and value.flags.c_contiguous
        if image is not None:assert value is not image and not np.shares_memory(value,image)
    assert actual.tobytes(order='C')==expected.tobytes(order='C')
    return 0.


def draw_polygon_default_error(api,image,actual,expected):
    """Exact frozen triangle outputs; labels describe descriptor carriers only."""
    import numpy as np
    assert api in ('draw.polygon','draw.polygon2mask')
    if api=='draw.polygon' and not isinstance(expected,np.ndarray):
        assert type(actual) is type(expected) is tuple and actual is not expected
        assert len(actual)==len(expected)==2
        pairs=list(zip(actual,expected))
        assert actual[0] is not actual[1] and not np.shares_memory(*actual)
        assert all(a is not e and not np.shares_memory(a,e)for a in actual for e in expected)
    else:pairs=[(actual,expected)]
    dtype=np.dtype(np.intp if api=='draw.polygon'else bool)
    for a,e in pairs:
        assert type(a) is type(e) is np.ndarray and a is not e
        assert a.dtype==e.dtype==dtype and a.dtype.isnative and e.dtype.isnative
        assert a.dtype.metadata is e.dtype.metadata is None
        assert a.shape==e.shape and a.strides==e.strides
        assert a.ndim==e.ndim==(1 if api=='draw.polygon'else 2)
        for value in (a,e):
            assert value.flags.owndata and value.base is None
            assert value.flags.writeable and value.flags.aligned and value.flags.c_contiguous
        assert a.flags.f_contiguous==e.flags.f_contiguous
        assert not np.shares_memory(a,e)
        if image is not None:assert a is not image and not np.shares_memory(a,image)
        assert a.tobytes(order='C')==e.tobytes(order='C')
    return 0.


def draw_default_error(api,image,actual,expected):
    """Exact coordinate words and storage; dtype labels describe shape carriers.

    Whole results validate container/order and pair relationships. Per-array
    calls retain the existing generic dtype suites' recursive output checks.
    """
    import numpy as np
    assert (api in DRAW_COORDINATE_FUNCTIONS or api in ('draw.circle_perimeter','draw.line_aa','draw.circle_perimeter_aa','draw.ellipse_perimeter','draw.bezier_curve'))
    if isinstance(expected,np.ndarray):
        expected_dtype=expected.dtype if api in ('draw.line_aa','draw.circle_perimeter_aa') else np.dtype(np.intp)
        assert expected_dtype in (np.dtype(np.intp),np.dtype(np.float64))
        pairs=[(actual,expected,expected_dtype)]
    else:
        assert type(actual)is type(expected)and type(expected)in(tuple,list)
        assert len(actual)==len(expected)==(3 if api in ('draw.line_aa','draw.circle_perimeter_aa') else 2)
        pairs=[(a,e,np.dtype(np.float64 if api in ('draw.line_aa','draw.circle_perimeter_aa') and i==2 else np.intp))for i,(a,e)in enumerate(zip(actual,expected))]
    for a,e,dtype in pairs:
        assert type(a)is type(e)is np.ndarray
        assert a.dtype==e.dtype==dtype and a.dtype.isnative and e.dtype.isnative
        assert a.dtype.metadata is e.dtype.metadata is None
        assert a.shape==e.shape and a.strides==e.strides
        for flag in ('owndata','writeable','aligned','c_contiguous','f_contiguous'):
            assert getattr(a.flags,flag)==getattr(e.flags,flag)
        assert type(a.base)is type(e.base)
        assert getattr(a.base,'shape',None)==getattr(e.base,'shape',None)
        assert getattr(a.base,'strides',None)==getattr(e.base,'strides',None)
        assert not np.shares_memory(a,image)
        if api in ('draw.ellipse_perimeter','draw.bezier_curve'):
            assert a is not e and not np.shares_memory(a,e)
            assert a.flags.owndata and a.base is None
            assert a.ndim in ((1,) if api=='draw.bezier_curve' else (0,1))
        assert a.tobytes(order='C')==e.tobytes(order='C')
    if not isinstance(expected,np.ndarray):
        if api in ('draw.ellipse_perimeter','draw.bezier_curve'):
            assert type(actual) is type(expected) is tuple and actual is not expected
            assert actual[0] is not actual[1] and not np.shares_memory(*actual)
            assert all(a is not e and not np.shares_memory(a,e) for a in actual for e in expected)
        for i in range(len(actual)):
            for j in range(i+1,len(actual)):
                assert (actual[i]is actual[j])==(expected[i]is expected[j])
                assert np.shares_memory(actual[i],actual[j])==np.shares_memory(expected[i],expected[j])
                assert (actual[i].base is actual[j].base)==(expected[i].base is expected[j].base)
    return 0.


def moments_default_error(api, image, actual, expected):
    """Validate the frozen cell-specific default policy and return finite error."""
    if api in COORDS_MOMENTS_FUNCTIONS:
        return _get_chk('moments_coords', 'default_error')(api, image, actual, expected)
    if api == 'measure.inertia_tensor_eigvals':
        return _get_chk('inertia', 'eigvals_default_error')(image, actual, expected)
    if api == 'measure.inertia_tensor':
        return _get_chk('inertia', 'default_error')(image, actual, expected)
    if api in DERIVED_MOMENTS_FUNCTIONS:
        return _get_chk('moments_derived', 'derived_default_error')(api, image, expected, actual)
    return _get_chk('moments', 'default_error')(api, image, actual, expected)


def shannon_default_error(image, actual, expected):
    """Validate the frozen entropy-only policy after default base conversion."""
    return _get_chk('shannon', 'default_error')(image, actual, expected)


def blur_default_error(image, actual, expected):
    """Validate exact default Blur scalar words, including NaN words."""
    return _get_chk('blur', 'default_error')(image, actual, expected)


def approximate_polygon_default_error(image, actual, expected):
    """Exact selected coordinate words, metadata, layout and fresh output."""
    import numpy as np
    for value in (actual, expected):
        assert type(value) is np.ndarray and value.dtype == np.dtype('float64')
        assert value.ndim == 2 and value.shape[1] == 2
        assert value.flags.owndata and value.flags.writeable and value.flags.aligned
        assert value.flags.c_contiguous and value.base is None
        assert not np.shares_memory(value, image)
    assert actual.dtype.metadata == expected.dtype.metadata
    assert actual is not expected and actual.shape == expected.shape
    assert (actual.strides, actual.flags.f_contiguous) == (expected.strides, expected.flags.f_contiguous)
    assert actual.tobytes() == expected.tobytes()
    return 0.


def subdivide_polygon_default_error(image, actual, expected):
    """Exact degree-two open-chain float64 words and fresh owning layout."""
    approximate_polygon_default_error(image, actual, expected)
    assert actual.shape == (2*(image.shape[0]-1),2)
    return 0.


def rolling_kernel_default_error(api, shape, actual, expected):
    """Exact constructor geometry, Inf mask, storage and float64 words."""
    import numpy as np
    radius=(min(shape)-1)/2
    desired=((2*int(np.ceil(radius))+1,)*len(shape) if api=='restoration.ball_kernel'
             else tuple(2*max(dimension//2,1)+1 for dimension in shape))
    assert api in ROLLING_KERNEL_FUNCTIONS
    for value in (actual,expected):
        assert type(value) is np.ndarray and value.dtype==np.dtype('float64')
        assert value.dtype.metadata is None and value.shape==desired
    descriptor=lambda value:(value.strides,value.flags.owndata,value.flags.writeable,
                             value.flags.c_contiguous,value.flags.f_contiguous,type(value.base))
    assert descriptor(actual)==descriptor(expected)
    assert np.array_equal(np.isposinf(actual),np.isposinf(expected))
    assert actual.tobytes()==expected.tobytes()
    return 0.


def montage_default_error(image, actual, expected):
    """Exact single-image batch dtype, layout, fresh storage and logical words."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    for value in (actual, expected):
        assert value.shape == image.shape and value.dtype == image.dtype
        assert value.dtype.metadata == image.dtype.metadata
        assert not np.shares_memory(value, image)
    descriptor = lambda value: (value.strides, value.flags.owndata, value.flags.writeable,
                                value.flags.c_contiguous, value.flags.f_contiguous, type(value.base))
    assert descriptor(actual) == descriptor(expected)
    assert actual.tobytes() == expected.tobytes()
    return 0.


def regular_seeds_default_error(shape, dtype, actual, expected):
    """Exact constructor shape, requested output dtype, storage and label words."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    for value in (actual,expected):
        assert value.dtype==np.dtype(dtype) and value.dtype.metadata==np.dtype(dtype).metadata
        assert value.shape==tuple(shape)
    descriptor=lambda value:(value.strides,value.flags.owndata,value.flags.writeable,
                             value.flags.c_contiguous,value.flags.f_contiguous,type(value.base))
    assert descriptor(actual)==descriptor(expected)
    assert actual.tobytes()==expected.tobytes()
    return 0.


def unique_rows_default_error(image, actual, expected):
    """Exact byte-row output metadata/words; final NumPy gather stays literal."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    for value in (actual,expected):
        assert value.dtype==image.dtype and value.dtype.metadata==image.dtype.metadata
        assert value.ndim==2 and value.shape[1]==image.shape[1]
    assert actual.shape==expected.shape and actual.shape[0]<=image.shape[0]
    descriptor=lambda value:(value.strides,value.flags.owndata,value.flags.writeable,
                             value.flags.c_contiguous,value.flags.f_contiguous,type(value.base))
    assert descriptor(actual)==descriptor(expected)
    assert actual.tobytes()==expected.tobytes()
    return 0.


def label_points_default_error(shape, actual, expected):
    """Exact uint64 label-mask words/storage for the actual output-shape arg."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    for value in (actual,expected):
        assert value.dtype==np.dtype(np.uint64) and value.dtype.metadata is None
        assert value.shape==tuple(shape)
    descriptor=lambda value:(value.strides,value.flags.owndata,value.flags.writeable,
                             value.flags.c_contiguous,value.flags.f_contiguous,type(value.base))
    assert descriptor(actual)==descriptor(expected)
    assert actual.tobytes()==expected.tobytes()
    return 0.


def map_array_default_error(image, actual, expected):
    """Exact mapped output bytes/storage; default input is real uint8 pixels."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    assert actual.shape==expected.shape==image.shape
    assert actual.dtype==expected.dtype and actual.dtype.metadata==expected.dtype.metadata
    descriptor=lambda value:(value.strides,value.flags.owndata,value.flags.writeable,
                             value.flags.c_contiguous,value.flags.f_contiguous,type(value.base))
    assert descriptor(actual)==descriptor(expected)
    assert actual.tobytes()==expected.tobytes()
    return 0.


def compare_default_error(image, actual, expected):
    """Validate exact default image-comparison metadata and words."""
    return _get_chk('compare', 'default_error')(image, actual, expected)


def level_set_default_error(shape, actual, expected):
    """Exact int8 words/storage for shape-only constructors, no input dtype."""
    import numpy as np
    if hasattr(shape,'shape'):shape=shape.shape
    assert type(actual) is type(expected)
    for value in (actual,expected):
        assert value.dtype==np.dtype(np.int8) and value.shape==tuple(shape)
    if isinstance(expected,np.ndarray):
        descriptor=lambda value:(value.strides,value.flags.owndata,value.flags.writeable,
                                 value.flags.c_contiguous,value.flags.f_contiguous,type(value.base))
        assert descriptor(actual)==descriptor(expected)
    assert actual.tobytes()==expected.tobytes()
    return 0.


def profile_default_error(image, actual, expected):
    """Validate exact profile output metadata and words without a tolerance."""
    return _get_chk('profile_line', 'default_error')(image, actual, expected)


def polygon_default_error(image, actual, expected):
    """Compare exact classifications and source raw bool label words."""
    return _get_chk('polygon', 'default_error')(image, actual, expected)
def mesh_default_error(call_input, actual, expected):
    """Validate the frozen mesh geometry envelope from the actual (verts,faces)."""
    return _get_chk('mesh', 'default_error')(call_input, actual, expected)


def euler_default_error(image, actual, expected):
    """Validate the frozen exact histogram/LUT integer domain."""
    return _get_chk('euler', 'default_error')(image, actual, expected)


def perimeter_default_error(image, actual, expected):
    """Validate the frozen fifty-term perimeter weighted-sum policy."""
    return _get_chk('perimeter', 'default_error')(image, actual, expected)


def crofton_default_error(image, actual, expected):
    """Validate the frozen sixteen-term Crofton weighted-sum policy."""
    return _get_chk('crofton', 'default_error')(image, actual, expected)


def block_default_error(image, actual, expected):
    """Validate the frozen per-block default-sum policy."""
    return _get_chk('block', 'default_error')(image, actual, expected)


def regionprops_default_error(image, actual, expected):
    """Exact seven-property state/storage check for the tiny default labels."""
    import numpy as np
    from slimcv.measure import RegionProperties as backend
    from skimage.measure._regionprops import RegionProperties as original
    assert backend is not original
    assert not backend.__module__.startswith('skimage.')
    assert (original.__module__, original.__qualname__) == ('skimage.measure._regionprops', 'RegionProperties')
    assert type(actual) is list and type(expected) is list and len(actual) == len(expected) == 2
    assert all(type(region) is backend for region in actual)
    assert all(type(region) is original for region in expected)

    def snapshot(regions):
        arrays = []

        def value(item):
            if isinstance(item, np.ndarray):
                arrays.append(item)
                base = item.base
                return ('array', type(item).__name__, item.dtype.str, item.dtype.descr, item.dtype.metadata,
                        item.shape, item.strides, bool(item.flags.owndata), bool(item.flags.writeable),
                        bool(item.flags.aligned), bool(item.flags.c_contiguous), bool(item.flags.f_contiguous),
                        type(base).__name__, getattr(base, 'shape', None), getattr(base, 'strides', None),
                        item.tobytes(order='C'))
            if isinstance(item, np.generic):
                return ('scalar', type(item).__name__, item.dtype.str, item.tobytes())
            if isinstance(item, slice):
                return ('slice', item.start, item.stop, item.step)
            if type(item) in (tuple, list):
                return (type(item).__name__, tuple(value(v) for v in item))
            assert item is None or type(item) in (int, float, bool, str)
            return (type(item).__name__, item)

        rows = []
        for region in regions:
            properties = tuple(getattr(region, name) for name in
                               ('label', 'slice', 'bbox', 'image', 'coords', 'num_pixels', 'area'))
            repeated = (region.image, region.coords)
            rows.append((value(properties), value(repeated)))
        aliases = [(a is b, bool(np.shares_memory(a, b)), a.base is b.base)
                   for a in arrays for b in arrays]
        input_aliases = [(a is image, bool(np.shares_memory(a, image))) for a in arrays]
        return rows, aliases, input_aliases

    assert snapshot(actual) == snapshot(expected), 'RegionProperties default property/storage mismatch'
    return 0.0


def line_nd_default_error(image, actual, expected):
    """Exact coordinate words, row views and shared owning base for line-ND."""
    import numpy as np
    if isinstance(expected, np.ndarray):
        pairs = [(actual, expected)]
    elif isinstance(expected, np.generic):
        assert type(actual) is type(expected) and actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
        return 0.
    else:
        assert type(actual) is type(expected) is tuple and len(actual) == len(expected)
        pairs = list(zip(actual, expected))
    for a, e in pairs:
        assert type(a) is type(e) is np.ndarray
        assert a.dtype == e.dtype and a.dtype.isnative and a.dtype.metadata is e.dtype.metadata is None
        assert a.shape == e.shape and a.strides == e.strides
        assert type(a.base) is type(e.base) is np.ndarray
        for value, reference in ((a, e), (a.base, e.base)):
            assert value.dtype == reference.dtype and value.dtype.metadata is reference.dtype.metadata is None
            assert value.shape == reference.shape and value.strides == reference.strides
            for flag in ('owndata','writeable','aligned','c_contiguous','f_contiguous'):
                assert getattr(value.flags, flag) == getattr(reference.flags, flag)
            assert value.tobytes(order='C') == reference.tobytes(order='C')
        assert a.base.flags.owndata and a.base.base is None
        assert not np.shares_memory(a, image)
    for i, (a, e) in enumerate(pairs):
        for b, f in pairs[i+1:]:
            assert (a is b) == (e is f)
            assert np.shares_memory(a, b) == np.shares_memory(e, f)
            assert (a.base is b.base) == (e.base is f.base)
    return 0.


def ellipsoid_default_error(image, actual, expected):
    """Exact single owning3D array words and complete storage for ellipsoid."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    assert actual is not expected and not np.shares_memory(actual,expected)
    assert actual.dtype == expected.dtype and actual.dtype.isnative
    assert actual.dtype.metadata is expected.dtype.metadata is None
    assert actual.shape == expected.shape and actual.strides == expected.strides
    assert actual.ndim == expected.ndim == 3
    for value in (actual,expected):
        assert value.flags.owndata and value.flags.writeable and value.flags.aligned
        assert value.flags.c_contiguous and value.base is None
    assert actual.flags.f_contiguous == expected.flags.f_contiguous
    assert actual.tobytes(order='C') == expected.tobytes(order='C')
    assert not np.shares_memory(actual,image)
    return 0.


def variation_of_information_default_error(actual, expected):
    """Strict allocated two-word result; no tolerance or NaN normalization."""
    import numpy as np
    assert type(actual)is type(expected)is np.ndarray
    assert actual.shape==expected.shape==(2,)and actual.dtype==expected.dtype==np.dtype('float64')
    assert actual.strides==expected.strides and actual.flags.owndata and expected.flags.owndata
    assert actual.flags.c_contiguous and expected.flags.c_contiguous
    assert actual.flags.writeable==expected.flags.writeable and actual.flags.aligned==expected.flags.aligned
    assert actual.base is expected.base is None and actual.tobytes()==expected.tobytes()
    return 0.


def label_pair_default_error(api, actual, expected):
    """Exact whole CSR/scalar tuple; never coerce a sparse result to object dtype."""
    import numpy as np
    def array(value):
        base=value.base
        return (type(value).__module__,type(value).__name__,value.dtype.str,value.dtype.descr,
                value.dtype.metadata,value.shape,value.strides,bool(value.flags.owndata),
                bool(value.flags.writeable),bool(value.flags.aligned),bool(value.flags.c_contiguous),
                bool(value.flags.f_contiguous),type(base).__name__,getattr(base,'shape',None),
                getattr(base,'strides',None),value.tobytes(order='C'))
    if api=='metrics.adapted_rand_error':
        assert type(actual) is type(expected) is tuple and len(actual)==len(expected)==3
        for a,e in zip(actual,expected):
            assert type(a) is type(e) and isinstance(a,np.float64)
            assert a.dtype==e.dtype and a.tobytes()==e.tobytes()
    elif api=='metrics.contingency_table':
        a_dense = actual.toarray() if hasattr(actual, 'toarray') else np.asarray(actual)
        e_dense = expected.toarray() if hasattr(expected, 'toarray') else np.asarray(expected)
        assert a_dense.shape == e_dense.shape == expected.shape
        assert a_dense.dtype == expected.dtype
        np.testing.assert_array_equal(a_dense, e_dense)
    else:raise KeyError(api)
    return 0.0


def find_boundaries_default_error(actual, expected, *, image=None):
    """Exact bool output, allocation, layout and input independence."""
    import numpy as np
    assert type(actual) is type(expected) is np.ndarray
    assert actual.dtype == expected.dtype == np.dtype('bool')
    assert actual.dtype.metadata is expected.dtype.metadata is None
    assert actual.shape == expected.shape and actual.strides == expected.strides
    assert actual is not expected and not np.shares_memory(actual,expected)
    for result in (actual,expected):
        assert result.flags.owndata and result.base is None and result.flags.writeable and result.flags.aligned
        if image is not None:assert not np.shares_memory(result,image)
    assert actual.flags.c_contiguous == expected.flags.c_contiguous
    assert actual.flags.f_contiguous == expected.flags.f_contiguous
    assert actual.tobytes(order='C') == expected.tobytes(order='C')
    return 0.0


def join_segmentations_default_error(actual,expected):
    import numpy as np
    assert type(actual)is type(expected)is np.ndarray
    assert actual.dtype.str==expected.dtype.str and actual.dtype.descr==expected.dtype.descr
    assert actual.dtype.metadata==expected.dtype.metadata and actual.shape==expected.shape and actual.strides==expected.strides
    for name in ('owndata','writeable','aligned','c_contiguous','f_contiguous'):
        assert getattr(actual.flags,name)==getattr(expected.flags,name)
    assert type(actual.base)is type(expected.base)and actual is not expected and not np.shares_memory(actual,expected)
    assert actual.tobytes(order='C')==expected.tobytes(order='C')
    return 0.


def util_metadata_default_error(api,actual,expected):
    import numpy as np
    if api=='util.crop':
        join_segmentations_default_error(actual,expected)
        assert actual.base.shape==expected.base.shape and actual.base.strides==expected.base.strides
    else:
        assert api=='util.regular_grid' and type(actual)is type(expected)is tuple and len(actual)==len(expected)
        for a,b in zip(actual,expected):
            assert type(a)is type(b)is slice
            for x,y in zip((a.start,a.stop,a.step),(b.start,b.stop,b.step)):
                assert type(x)is type(y)
                if isinstance(x,np.generic):assert x.dtype==y.dtype and x.tobytes()==y.tobytes()
                else:assert x==y
    return 0.


def util_views_default_error(actual,expected):
    import numpy as np
    assert type(actual)is type(expected)is np.ndarray
    assert actual.dtype.str==expected.dtype.str and actual.dtype.descr==expected.dtype.descr
    assert actual.dtype.metadata==expected.dtype.metadata and actual.shape==expected.shape and actual.strides==expected.strides
    for name in ('owndata','writeable','aligned','c_contiguous','f_contiguous'):
        assert getattr(actual.flags,name)==getattr(expected.flags,name)
    assert actual.base is not None and expected.base is not None and actual is not expected
    assert not np.shares_memory(actual,expected)
    assert actual.tobytes(order='C')==expected.tobytes(order='C')
    return 0.


def _partition_ids(labels):
    """Use each region's first pixel as its ID; numeric label names can differ."""
    import numpy as np
    _, first, inverse = np.unique(labels.ravel(), return_index=True, return_inverse=True)
    return first[inverse]


def _check_line_fit(actual, expected):
    import numpy as np
    (line, inliers), (original, mask) = actual, expected
    if line is None or original is None or mask is None or mask.dtype != np.bool_:
        raise AssertionError('RANSAC did not produce a line and Boolean inliers')
    np.testing.assert_array_equal(inliers, mask, strict=True)
    # The SVD may choose either sign for the unit direction of the same line.
    direction = -line.direction if np.dot(line.direction, original.direction) < 0 else line.direction
    for got, want in ((line.origin, original.origin), (direction, original.direction)):
        if got.shape != want.shape or got.dtype != want.dtype or not np.isfinite(got).all():
            raise AssertionError('invalid RANSAC line parameters')
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10, equal_nan=False)


def _final477_assert_parity(api, dtype, actual, expected):
    import numpy as np
    if api in ('data.file_hash', 'feature.multiblock_lbp'):
        assert actual == expected
        return True
    if api == 'feature.learn_gmm':
        assert hasattr(actual, 'weights_') and hasattr(actual, 'means_')
        np.testing.assert_allclose(actual.weights_, expected.weights_, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(actual.means_, expected.means_, rtol=1e-9, atol=1e-12)
        return True
    if api == 'future.fit_segmenter':
        np.testing.assert_array_equal(actual.data, expected.data)
        np.testing.assert_array_equal(actual.labels, expected.labels)
        return True
    if api == 'graph.cut_normalized':
        if (actual.shape != expected.shape or actual.dtype != expected.dtype
                or actual.dtype.kind not in 'iu'):
            raise AssertionError('normalized cut requires matching integer label arrays')
        np.testing.assert_array_equal(_partition_ids(actual), _partition_ids(expected))
        return True
    if api in ('graph.rag_mean_color', 'graph.rag_boundary'):
        assert set(actual.nodes()) == set(expected.nodes())
        assert set(actual.edges()) == set(expected.edges())
        return True
    if api == 'graph.central_pixel':
        assert type(actual) is type(expected) is tuple and len(actual) == 2
        np.testing.assert_allclose(actual[1], expected[1], rtol=1e-12, atol=1e-12)
        assert actual[0] == expected[0]
        return True
    if api == 'graph.route_through_array':
        assert actual[0] == expected[0]
        np.testing.assert_allclose(actual[1], expected[1], rtol=1e-12, atol=1e-12)
        return True
    if api == 'graph.shortest_path':
        assert type(actual) is type(expected) is tuple and len(actual) == 2
        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(actual[1], expected[1])
        return True
    if api == 'graph.pixel_graph':
        assert type(actual) is type(expected) is tuple and len(actual) == 2
        assert actual[0].shape == expected[0].shape
        np.testing.assert_allclose(actual[0].toarray(), expected[0].toarray(), rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(actual[1], expected[1])
        return True
    if api == 'io.imread_collection':
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)
        return True
    if api == 'measure.marching_cubes':
        assert type(actual) is type(expected) is tuple and len(actual) == 4
        for a, e in zip(actual, expected):
            np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-5)
        return True
    if api == 'measure.ransac':
        _check_line_fit(actual, expected)
        return True
    if api == 'registration.phase_cross_correlation':
        assert type(actual) is type(expected) is tuple and len(actual) == 3
        for a, e in zip(actual, expected):
            np.testing.assert_allclose(a, e, rtol=1e-6, atol=1e-6)
        return True
    if api == 'restoration.unsupervised_wiener':
        assert type(actual) is type(expected) is tuple and len(actual) == 2
        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
        return True
    if api == 'restoration.calibrate_denoiser':
        np.testing.assert_allclose(actual(np.ones((4, 4))), expected(np.ones((4, 4))), rtol=1e-5, atol=1e-5)
        return True
    if api == 'transform.estimate_transform':
        np.testing.assert_allclose(actual.params, expected.params, rtol=1e-10, atol=1e-10)
        return True
    if api in ('feature.corner_subpix', 'feature.blob_dog', 'feature.blob_log', 'feature.blob_doh'):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True)
        return True
    if api == 'feature.multiscale_basic_features':
        single = str(dtype) == 'float32' or np.asarray(expected).dtype == np.float32
        tol = 1e-5 if single else 1e-12
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
        return True
    if api in ('feature.peak_local_max', 'feature.corner_peaks', 'feature.corner_fast',
               'graph.merge_hierarchical', 'morphology.remove_objects_by_distance', 'draw.polygon_perimeter', 'draw.rectangle_perimeter',
               'graph.cut_threshold', 'segmentation.watershed', 'segmentation.felzenszwalb', 'segmentation.slic',
               'segmentation.quickshift', 'segmentation.morphological_chan_vese', 'segmentation.morphological_geodesic_active_contour'):
        if isinstance(expected, tuple):
            assert type(actual) is type(expected) and len(actual) == len(expected)
            for a, e in zip(actual, expected):
                np.testing.assert_array_equal(a, e)
        else:
            np.testing.assert_array_equal(actual, expected)
        return True
    return False


def assert_default_parity(api, dtype, actual, expected, *, image=None):
    if _final477_assert_parity(api, dtype, actual, expected):
        return
    if api in (*THINNING_FUNCTIONS, *HULL_FUNCTIONS, *HOUGH_FUNCTIONS, *MEDIAL_FUNCTIONS,
               *ISOTROPIC_FUNCTIONS, 'feature.match_descriptors', 'feature.corner_moravec',
               'measure.regionprops_table', 'restoration.denoise_bilateral'):
        import numpy as np

        if api == 'transform.probabilistic_hough_line':
            assert type(actual) is type(expected) is list
            assert actual == expected
            return
        if api == 'measure.regionprops_table':
            assert type(actual) is type(expected) is dict
            assert list(actual) == list(expected)
            pairs = [(actual[key], expected[key]) for key in expected]
        elif api in ('transform.hough_line', 'transform.hough_line_peaks'):
            assert type(actual) is type(expected) is tuple
            assert len(actual) == len(expected) == 3
            pairs = zip(actual, expected, strict=True)
        elif api == 'transform.hough_circle_peaks':
            assert type(actual) is type(expected) is tuple
            assert len(actual) == len(expected) == 4
            pairs = zip(actual, expected, strict=True)
        else:
            pairs = ((actual, expected),)
        sources = image if isinstance(image, tuple) else (image,)
        for value, reference in pairs:
            assert type(value) is type(reference) is np.ndarray
            assert value.shape == reference.shape and value.dtype == reference.dtype
            if api == 'restoration.denoise_bilateral':
                assert value.dtype.metadata == reference.dtype.metadata
            else:
                assert value.dtype.metadata is reference.dtype.metadata is None
            if api in ('transform.hough_circle_peaks', 'transform.hough_line', 'measure.regionprops_table'):
                assert value.flags.owndata and value.base is None
                assert value.flags.c_contiguous and value.flags.aligned and value.flags.writeable
            elif api in ('feature.corner_moravec', 'restoration.denoise_bilateral'):
                assert value.strides == reference.strides
                assert value.flags.owndata == reference.flags.owndata
                assert type(value.base) is type(reference.base)
                assert value.flags.c_contiguous == reference.flags.c_contiguous
                assert value.flags.aligned == reference.flags.aligned and value.flags.writeable == reference.flags.writeable
            else:
                assert value.strides == reference.strides
                assert value.flags.owndata and value.base is None
                assert value.flags.c_contiguous and value.flags.aligned and value.flags.writeable
            assert value.tobytes(order='C') == reference.tobytes(order='C')
            assert not any(np.shares_memory(value, source) for source in sources if isinstance(source, np.ndarray))
        return
    if api in (*PYRAMID_GENERATOR_FUNCTIONS, 'measure.find_contours', 'draw.random_shapes', 'util.random_noise'):
        import inspect
        import numpy as np

        if api in PYRAMID_GENERATOR_FUNCTIONS:
            if inspect.isgenerator(expected):
                assert inspect.isgenerator(actual) or (hasattr(actual, '__iter__') and hasattr(actual, '__next__'))
                actual, expected = list(actual), list(expected)
            assert type(actual) is type(expected) is list
            assert len(actual) == len(expected) and len(actual) > 0
            if image is not None:
                assert (actual[0] is image) == (expected[0] is image)
            pairs = zip(actual, expected)
        elif api == 'measure.find_contours':
            assert type(actual) is type(expected) is list and len(actual) == len(expected)
            pairs = zip(actual, expected)
        elif api == 'draw.random_shapes':
            assert type(actual) is type(expected) is tuple and len(actual) == len(expected) == 2
            labels, references = actual[1], expected[1]
            assert type(labels) is type(references) is list and labels == references
            for label, reference in zip(labels, references):
                assert type(label) is type(reference) is tuple
                assert type(label[0]) is type(reference[0]) is str
                assert type(label[1]) is type(reference[1]) is tuple
                for axis, reference_axis in zip(label[1], reference[1]):
                    assert type(axis) is type(reference_axis) is tuple
                    assert all(type(a) is type(e) for a, e in zip(axis, reference_axis))
            pairs = ((actual[0], expected[0]),)
        else:
            pairs = ((actual, expected),)
        for value, reference in pairs:
            assert type(value) is type(reference) is np.ndarray
            assert value.shape == reference.shape and value.dtype == reference.dtype
            assert value.dtype.metadata == reference.dtype.metadata
            assert value.tobytes(order='C') == reference.tobytes(order='C')
        return
    if api in HAAR_FUNCTIONS:
        import numpy as np
        if api == 'feature.haar_like_feature_coord':
            assert type(actual) is type(expected) is tuple and len(actual) == len(expected) == 2
            pairs = zip(actual, expected)
        else:
            pairs = ((actual, expected),)
        for value, reference in pairs:
            assert type(value) is type(reference) is np.ndarray
            assert value.dtype == reference.dtype and value.dtype.metadata == reference.dtype.metadata
            assert value.shape == reference.shape and value.strides == reference.strides
            assert value.flags.owndata and value.flags.writeable and value.flags.aligned
            assert value.base is None and not np.shares_memory(value, reference)
            if value.dtype == np.dtype('O'):
                assert value.tolist() == reference.tolist()
            else:
                assert value.tobytes() == reference.tobytes()
        return
    if api == 'data.binary_blobs':
        import numpy as np
        assert type(actual) is type(expected) is np.ndarray
        assert actual.dtype == expected.dtype == np.dtype(bool)
        assert actual.shape == expected.shape and actual.strides == expected.strides
        assert actual.flags.owndata and expected.flags.owndata
        np.testing.assert_array_equal(actual, expected)
        return
    if api == 'draw.ellipsoid_stats':
        import numpy as np
        assert type(actual) is type(expected) is tuple and len(actual) == len(expected) == 2
        assert type(actual[0]) is type(expected[0]) is float and actual[0] == expected[0]
        assert type(actual[1]) is type(expected[1]) is np.float64
        np.testing.assert_allclose(actual[1], expected[1], rtol=2e-14, atol=0)
        return
    if api == 'segmentation.expand_labels':
        import numpy as np
        assert actual.dtype == expected.dtype == dtype
        assert actual.shape == expected.shape and actual.strides == expected.strides
        assert actual.flags.c_contiguous and expected.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected)
        return
    if api == 'transform.order_angles_golden_ratio':
        import inspect
        import numpy as np
        assert (inspect.isgenerator(actual) or (hasattr(actual, '__iter__') and hasattr(actual, '__next__'))) and inspect.isgenerator(expected)
        left, right = list(actual), list(expected)
        assert len(left) == len(right) == 2
        assert all(type(a) is type(e) is np.int64 and a == e for a, e in zip(left, right))
        return
    if api == 'measure.pearson_corr_coeff':
        import math
        assert type(actual) is type(expected) is tuple and len(actual) == len(expected) == 2
        assert all(type(a) is type(e) is float for a, e in zip(actual, expected))
        assert math.isclose(actual[0], expected[0], rel_tol=0, abs_tol=2e-14)
        assert math.isclose(actual[1], expected[1], rel_tol=2e-9, abs_tol=0)
        return
    if api in LOCAL_EXTREMA_FUNCTIONS:
        import numpy as np
        assert type(actual) is type(expected) is np.ndarray
        assert actual.dtype == expected.dtype == np.dtype(bool)
        assert actual.shape == expected.shape and actual.strides == expected.strides
        assert actual.tobytes() == expected.tobytes()
        return
    if api in ('util.slice_along_axes','util.view_as_blocks','util.view_as_windows'):
        util_views_default_error(actual,expected);return
    if api in ('util.crop','util.regular_grid'):
        util_metadata_default_error(api,actual,expected);return
    if api in ('restoration.rolling_ball','segmentation.mark_boundaries','feature.draw_multiblock_lbp','transform.frt2','transform.ifrt2'):
        import numpy as np
        assert type(actual)is type(expected)is np.ndarray
        assert actual.shape==expected.shape and actual.dtype==expected.dtype
        assert actual.strides==expected.strides and type(actual.base)is type(expected.base)
        assert actual.flags.owndata==expected.flags.owndata and actual.flags.writeable==expected.flags.writeable
        if image is not None:assert not np.shares_memory(actual,image)
        assert actual.tobytes(order='C')==expected.tobytes(order='C')
        return
    if api=='segmentation.join_segmentations':
        join_segmentations_default_error(actual,expected);return
    if api=='segmentation.find_boundaries':
        find_boundaries_default_error(actual,expected,image=image);return
    if api in FLOOD_FILL_FUNCTIONS:
        import numpy as np
        assert type(actual)is type(expected)is np.ndarray and actual.dtype==expected.dtype and actual.shape==expected.shape
        assert actual.strides==expected.strides and actual.tobytes()==expected.tobytes()
        assert not np.shares_memory(actual,image)and not np.shares_memory(expected,image)
        return
    if api=='metrics.variation_of_information':
        variation_of_information_default_error(actual,expected);return
    if api == 'metrics.hausdorff_distance':
        import numpy as np
        assert type(actual) is type(expected) is np.float64
        assert actual == expected
        return
    if api == 'metrics.hausdorff_pair':
        import numpy as np
        assert type(actual) is type(expected) is tuple and len(actual) == len(expected) == 2
        for point, reference in zip(actual, expected):
            assert point.dtype == reference.dtype == np.dtype('intp')
            assert point.shape == reference.shape
            np.testing.assert_array_equal(point, reference)
        return
    if api == 'metrics.structural_similarity':
        import numpy as np
        actual, expected = np.asarray(actual), np.asarray(expected)
        assert actual.shape == expected.shape == () and actual.dtype == expected.dtype == np.dtype('float64')
        rtol, atol = parity_tolerance(api, dtype)
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)
        return
    if api in ('metrics.adapted_rand_error','metrics.contingency_table'):
        label_pair_default_error(api,actual,expected);return
    """Shared assertion; previous scalar budgets keep their existing checker."""
    if api=='draw.set_color':
        set_color_default_error(image,actual,expected);return
    if api in ('draw.polygon','draw.polygon2mask'):
        draw_polygon_default_error(api,image,actual,expected);return
    if api == 'draw.ellipsoid':
        ellipsoid_default_error(image, actual, expected)
        return
    if api == 'draw.line_nd':
        line_nd_default_error(image, actual, expected)
        return
    if api == 'measure.regionprops':
        regionprops_default_error(image, actual, expected)
        return
    if (api in DRAW_COORDINATE_FUNCTIONS or api in ('draw.circle_perimeter','draw.line_aa','draw.circle_perimeter_aa','draw.ellipse_perimeter','draw.bezier_curve')):
        draw_default_error(api,image,actual,expected)
        return
    if api == 'measure.subdivide_polygon':
        subdivide_polygon_default_error(image,actual,expected)
        return
    if api == 'measure.approximate_polygon':
        approximate_polygon_default_error(image,actual,expected)
        return
    if api in ROLLING_KERNEL_FUNCTIONS:
        rolling_kernel_default_error(api,image.shape,actual,expected)
        return
    if api == 'util.montage':
        montage_default_error(image,actual,expected)
        return
    if api == 'util.regular_seeds':
        regular_seeds_default_error(image.shape,image.dtype,actual,expected)
        return
    if api == 'util.unique_rows':
        unique_rows_default_error(image,actual,expected)
        return
    if api == 'util.label_points':
        label_points_default_error(image.shape,actual,expected)
        return
    if api == 'util.map_array':
        map_array_default_error(image,actual,expected)
        return
    if api in LEVEL_SET_FUNCTIONS:
        level_set_default_error(image,actual,expected)
        return
    if api == 'util.compare_images':
        compare_default_error(image, actual, expected)
        return
    if api == 'measure.blur_effect':
        blur_default_error(image, actual, expected)
        return
    if api == 'measure.profile_line':
        profile_default_error(image, actual, expected)
        return
    if api in ('measure.points_in_poly', 'measure.grid_points_in_poly'):
        polygon_default_error(image, actual, expected)
        return
    if api == 'measure.mesh_surface_area':
        mesh_default_error(image, actual, expected)
        return
    if api == 'measure.euler_number':
        euler_default_error(image, actual, expected)
        return
    if api == 'measure.perimeter':
        perimeter_default_error(image, actual, expected)
        return
    if api == 'measure.perimeter_crofton':
        crofton_default_error(image, actual, expected)
        return
    if api == 'measure.block_reduce':
        block_default_error(image, actual, expected)
        return
    if api == 'measure.shannon_entropy':
        shannon_default_error(image, actual, expected)
        return
    if api in COORDS_MOMENTS_FUNCTIONS or api in MOMENTS_FUNCTIONS or api in DERIVED_MOMENTS_FUNCTIONS or api == 'measure.inertia_tensor' or api == 'measure.inertia_tensor_eigvals':
        moments_default_error(api, image, actual, expected)
        return
    import numpy as np
    rtol, atol = parity_tolerance(api, dtype, image=image, expected=expected)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def parity_tolerance(api, dtype, image=None, expected=None):
    """Floating budgets; Fourier filters use their frozen input/reference policies."""
    if api=='draw.set_color':
        raise ValueError('set_color requires independent full mutated images, never None equality')
    if api in ('draw.polygon','draw.polygon2mask'):
        raise ValueError('Drawing polygon requires exact coordinate/bool words and owning storage; call assert_default_parity')
    if api == 'draw.ellipsoid':
        raise ValueError('draw.ellipsoid requires exact array words and owning storage')
    if api == 'draw.line_nd':
        raise ValueError('draw.line_nd requires exact coordinate words and shared-base storage')
    if api == 'measure.regionprops':
        raise ValueError('RegionProperties uses exact property/storage checks; call assert_default_parity')
    if (api in DRAW_COORDINATE_FUNCTIONS or api in ('draw.circle_perimeter','draw.line_aa','draw.circle_perimeter_aa','draw.ellipse_perimeter','draw.bezier_curve')):
        raise ValueError('Drawing uses exact coordinate/weight words and storage; call assert_default_parity')
    if api == 'measure.subdivide_polygon':
        raise ValueError('Subdivide polygon uses exact float64 words and fresh layout; call assert_default_parity')
    if api == 'measure.approximate_polygon':
        raise ValueError('Approximate polygon uses exact selected coordinate words and fresh layout; call assert_default_parity')
    if api in ROLLING_KERNEL_FUNCTIONS:
        raise ValueError('Rolling kernel constructors use exact Inf masks and words; call assert_default_parity')
    if api == 'util.montage':
        raise ValueError('Montage uses exact dtype, layout and words; call assert_default_parity')
    if api == 'util.regular_seeds':
        raise ValueError('Regular seeds use exact requested dtype, metadata and words; call assert_default_parity')
    if api == 'util.unique_rows':
        raise ValueError('Unique rows use exact metadata and words; call assert_default_parity')
    if api == 'util.label_points':
        raise ValueError('Label points use exact uint64 metadata and words; call assert_default_parity')
    if api == 'util.map_array':
        raise ValueError('Map arrays use exact metadata and words; call assert_default_parity')
    if api in LEVEL_SET_FUNCTIONS:
        raise ValueError('Level sets use exact int8 metadata and words; call assert_default_parity')
    if api == 'util.compare_images':
        raise ValueError('Comparisons use exact metadata and words; call assert_default_parity')
    if api == 'measure.blur_effect':
        raise ValueError('Blur uses exact scalar words; call assert_default_parity')
    if api == 'measure.profile_line':
        raise ValueError('Profiles use exact metadata and words; call assert_default_parity')
    if api in ('measure.points_in_poly', 'measure.grid_points_in_poly'):
        raise ValueError('Polygon classification uses exact bytes; call assert_default_parity')
    if api == 'measure.mesh_surface_area':
        raise ValueError('Mesh uses its geometric envelope; call assert_default_parity')
    if api == 'measure.euler_number':
        raise ValueError('Euler uses its exact integer domain; call assert_default_parity')
    if api == 'measure.perimeter':
        raise ValueError('Perimeter uses its histogram-specific bound; call assert_default_parity')
    if api == 'measure.perimeter_crofton':
        raise ValueError('Crofton uses its histogram-specific bound; call assert_default_parity')
    if api == 'measure.block_reduce':
        raise ValueError('Block sum uses per-block bounds; call assert_default_parity')
    if api == 'measure.shannon_entropy':
        raise ValueError('Shannon entropy uses its reference-specific bound; call assert_default_parity')
    if api in COORDS_MOMENTS_FUNCTIONS or api in MOMENTS_FUNCTIONS or api in DERIVED_MOMENTS_FUNCTIONS or api == 'measure.inertia_tensor' or api == 'measure.inertia_tensor_eigvals':
        raise ValueError('Moments use cell-specific bounds; call assert_default_parity')
    if api in ('feature.match_template', 'feature.hog', 'feature.daisy', 'feature.corner_orientations',
               'registration.optical_flow_ilk', 'registration.optical_flow_tvl1',
               'restoration.denoise_nl_means', 'restoration.denoise_wavelet', 'restoration.inpaint_biharmonic',
               'restoration.unwrap_phase', 'restoration.richardson_lucy', 'restoration.wiener',
               'restoration.denoise_invariant', 'restoration.cycle_spin', 'restoration.estimate_sigma',
               'segmentation.active_contour', 'segmentation.chan_vese', 'segmentation.inverse_gaussian_gradient',
               'segmentation.random_walker', 'transform.radon', 'transform.iradon', 'transform.iradon_sart',
               'transform.warp', 'transform.rotate', 'transform.swirl', 'transform.warp_polar',
               'transform.resize_local_mean'):
        single = str(dtype) == 'float32'
        return (2e-4, 2e-4) if single else (1e-8, 1e-8)
    if api == 'filters.window':
        if expected is None:
            raise ValueError('Window tolerance requires the actual reference output')
        import numpy as np
        finite = np.abs(expected[np.isfinite(expected)])
        peak = max(1.0, float(finite.max()) if finite.size else 0.0)
        eps = np.finfo(np.float64).eps
        return 8 * eps, 32 * eps * peak
    if api in ('filters.filter_forward', 'filters.filter_inverse', 'filters.wiener'):
        if image is None or expected is None:
            raise ValueError('LPI tolerance requires the actual input and reference output')
        import numpy as np
        # Same prospective formula as the frozen public LPI contracts. This
        # scales with the reference output, never the candidate or its error.
        count = 1
        for size in image.shape:
            count *= 2 * int(size) - 1
        levels = max(1, (max(2, count) - 1).bit_length())
        eps = np.finfo(expected.real.dtype).eps
        peak = 0.0
        for value in (image, expected):
            finite = np.abs(value[np.isfinite(value)])
            if finite.size:
                peak = max(peak, float(finite.max()))
        return 32 * eps * levels, 64 * eps * levels * peak
    if api == 'filters.butterworth':
        if image is None:
            raise ValueError('Butterworth tolerance requires the actual default input image')
        import numpy as np
        # Frozen before candidate output: defaults have no padding/channel axis.
        # Full keyword contracts retain their independent padded-spatial policy.
        levels = max(1, (max(2, int(image.size)) - 1).bit_length())
        input_dtype = image.dtype
        single = (input_dtype.kind == 'f' and input_dtype.itemsize in (2, 4)
                  or input_dtype.kind == 'c' and input_dtype.itemsize == 8)
        eps = np.finfo(np.float32 if single else np.float64).eps
        finite = np.abs(image[np.isfinite(image)])
        peak = float(finite.max()) if finite.size else 0.0
        return 8 * eps * levels, 32 * eps * levels * peak
    if api in ('measure.intersection_coeff', 'measure.manders_coloc_coeff', 'measure.manders_overlap_coeff'):
        return (0., 0.)
    if api in ('morphology.ellipse', 'morphology.octagon', 'morphology.octahedron',
               'morphology.star', 'morphology.footprint_from_sequence'):
        return (0., 0.)
    if api in ('morphology.h_maxima','morphology.h_minima'):return (0.,0.)
    if api in ('metrics.adapted_rand_error','metrics.contingency_table','metrics.variation_of_information'):return (0.,0.)
    if api=='metrics.normalized_mutual_information':
        # Prospective entropy/ratio policy; exact counts, metadata and events
        # have separate assertions in the frozen214-case public contract.
        return (2e-12,2e-13)
    if api == 'metrics.structural_similarity':
        return (0., 2e-7 if str(dtype) == 'float32' else 1e-13)
    if api=='restoration.denoise_tv_bregman' or api in MAX_TREE_PATHS:return (0.,0.)
    if api in ('morphology.remove_small_objects','morphology.remove_small_holes','segmentation.clear_border','segmentation.relabel_sequential','segmentation.join_segmentations'):
        return (0.,0.)
    if api.startswith('filters.rank.'):return (0.,0.)
    if api.startswith('metrics.'):
        tolerance=3e-6 if str(dtype)=='float32' else 3e-13
        return tolerance,tolerance if api=='metrics.peak_signal_noise_ratio' else 0.
    if api=='transform.matrix_transform':return (0.,0.)
    if api in ('color.label2rgb','transform.integral_image','transform.integrate','filters.threshold_minimum','filters.threshold_multiotsu','filters.rank_order','filters.apply_hysteresis_threshold'):return (0.,0.)
    name = str(dtype)
    single = name == 'float32' or (api == 'color.combine_stains' and name == 'float16')
    if api=='color.deltaE_ciede2000' and single:
        # atan2 provider differences of a few float32 ULPs are amplified by
        # chroma in the hue term, especially when the final distance is small.
        # Float64 retains the base budget. Float32 also has independent
        # float64-reference accuracy checks on ordinary Lab colors.
        return (2e-6,2.5e-4)
    if api in ('color.xyz2lab','color.rgb2lab','color.xyz2luv','color.rgb2luv'):
        # Four epsilon units amplified by the 500*a scaling are about 2.4e-4.
        return (2e-6,2.5e-4) if single else (2e-13,2e-12)
    return (2e-6,2e-6) if single else (2e-13,2e-13)


def rolling_ball_contract():
    return dict(api='restoration.rolling_ball',fully_native=False,
        kernel='Owned C++ padding/min-plus with source kernel-row and NaN-safe selection order; one process-global default1 snapshot across default kernel/traversal',
        providers='NumPy image coercion/astype/output conversion, custom-kernel astype/subtraction/inf mask, allocation/reshape/base/metadata and user protocols; axis/power metadata for admitted owned ball kernel',
        default_scope='Actual requested image/dtype with explicit radius1 in shared adapter; literal default radius100 separately saved in bounded1D row',
        SDK_scope='Complete owning float32/64 and typed raw bool/integer/half/swapped storage operation; finite representable integer cast and half-nearest domains only; Python metadata/protocol policy remains provider scope',
        gaps='Broader protocols/FP callbacks/rounding, Windows original-domain parity, genuine single-core/fullSDK and one-thread public original performance pending')


# --- Inlined legacy parity helpers (from 65fa385, zero slimcv runtime imports) ---
"""Reference stain metadata from scikit-image 0.26.0; arrays are mutable aliases."""
import numpy as np

_STAIN_MATRICES = {
    'hed_from_rgb': np.array([[1.8779827368521356, -1.0076786862855642, -0.5561158181996246], [-0.06590806222356334, 1.1347303724996625, -0.13552179862837116], [-0.6019073634392891, -0.4804141884970579, 1.5735880719641926]],dtype=np.float64),
    'rgb_from_hed': np.array([[0.65, 0.7, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]],dtype=np.float64),
    'hdx_from_rgb': np.array([[1.2001370152970128, -0.6897672021124063, 1.05605386664475], [0.6852333815986897, 0.023609908678645788, -1.1785755564151525], [-0.9178089531067686, 1.5095360337877535, 0.5009866377523758]],dtype=np.float64),
    'rgb_from_hdx': np.array([[0.65, 0.704, 0.286], [0.268, 0.57, 0.776], [0.38328400000000007, -0.4277520000000001, 0.181828]],dtype=np.float64),
    'fgx_from_rgb': np.array([[-0.422976939696932, 1.2478310283227245, 0.17179157394142303], [1.3145699209566477, -0.6807618165200487, 0.40618106935627823], [0.3410858967702799, -0.04595166812376393, -1.3524145864552817]],dtype=np.float64),
    'rgb_from_fgx': np.array([[0.46420921, 0.83008335, 0.30827187], [0.94705542, 0.25373821, 0.19650764], [0.08489736762464131, 0.200729888993671, -0.6683473216583429]],dtype=np.float64),
    'bex_from_rgb': np.array([[1.2723860408068295, -0.7005818617793117, -0.06873154668730173], [-0.13335615302779313, 1.0381409945753772, -0.357545574527087], [0.03240122842657424, 0.26316373400303317, 1.2274892079190902]],dtype=np.float64),
    'rgb_from_bex': np.array([[0.834750233, 0.513556283, 0.196330403], [0.092789, 0.954111, 0.283111], [-0.04192756430031999, -0.218109671450896, 0.7487920056145759]],dtype=np.float64),
    'rbd_from_rgb': np.array([[-1.329529765268373, 1.6220065562422237, 0.26012351277632695], [2.129702279687234, -0.15853909548376044, -1.2570762377221596], [-1.105175673105411, -0.4437248358855317, 2.1221911779350195]],dtype=np.float64),
    'rgb_from_rbd': np.array([[0.21393921, 0.85112669, 0.47794022], [0.74890292, 0.60624161, 0.26731082], [0.268, 0.57, 0.776]],dtype=np.float64),
    'gdx_from_rgb': np.array([[1.0775669552047469, -0.21523400754329763, 0.045289536055350466], [-0.13968984985707972, 0.6333097461309045, -0.9094296333490446], [-0.26954217728909374, 0.8978043282564281, 0.652367648641909]],dtype=np.float64),
    'rgb_from_gdx': np.array([[0.98003, 0.144316, 0.133146], [0.268, 0.57, 0.776], [0.03609599600000002, -0.724820152, 0.519940412]],dtype=np.float64),
    'hax_from_rgb': np.array([[1.5136931727740504, -1.014402419002445, 1.0343837105723173], [0.4557872565435474, 0.29161645251755025, -1.3221981493155526], [-1.065646122062203, 1.5876349292980207, 0.9037695288326664]],dtype=np.float64),
    'rgb_from_hax': np.array([[0.65, 0.704, 0.286], [0.2743, 0.6796, 0.6803], [0.28456560000000003, -0.3637452, 0.24863280000000004]],dtype=np.float64),
    'bro_from_rgb': np.array([[1.2267688900350686, -0.8483946711115434, 0.3013222107162683], [-0.06556825726781024, 1.5361294773466845, -0.8084770509836517], [-0.1164395180785728, -0.5128098451633083, 1.3693115875242827]],dtype=np.float64),
    'rgb_from_bro': np.array([[0.853033, 0.508733, 0.112656], [0.09289875, 0.8662008, 0.49098468], [0.10732849, 0.36765403, 0.9237484]],dtype=np.float64),
    'bpx_from_rgb': np.array([[1.1290162395802812, -0.5619910021247156, 0.48367952480604165], [0.24230695776056788, 0.5953170656142875, -0.797849286824797], [-0.4364207960468451, 0.9239139445248491, 0.8082969647914633]],dtype=np.float64),
    'rgb_from_bpx': np.array([[0.7995107, 0.5913521, 0.10528667], [0.09997159, 0.73738605, 0.6680326], [0.3174055591695065, -0.5235735358431147, 0.530429627318896]],dtype=np.float64),
    'ahx_from_rgb': np.array([[1.7793644983916623, -1.0218302109280823, 0.19629008838878242], [-0.9684035743867276, 1.6116973914616244, -1.024498976403701], [-0.7141742990862209, 0.9858934763866756, 1.878253091838165]],dtype=np.float64),
    'rgb_from_ahx': np.array([[0.874622, 0.457711, 0.158256], [0.552556, 0.7544, 0.353744], [0.042524193584, -0.221946982432, 0.406903877484]],dtype=np.float64),
    'hpx_from_rgb': np.array([[1.796248629320238, -1.3532430626886411, -0.5396001977732555], [-0.40217098263123624, 1.3146414393882129, -0.19159601757688152], [0.49097939203162966, -0.2632254972363925, 1.817187791288268]],dtype=np.float64),
    'rgb_from_hpx': np.array([[0.644211, 0.716556, 0.266844], [0.175411, 0.972178, 0.154589], [-0.14864819074800004, -0.05278056139499999, 0.5005959570419999]],dtype=np.float64),
}


def _build_check_fn(src_text, fn_name, extra=None):
    import math as _math
    import numpy as _np
    ns = {'__name__': '_coverage_catalog_checks', 'np': _np, 'sqrt': _math.sqrt, 'pi': _math.pi}
    if extra:
        ns.update(extra)
    exec(src_text, ns)
    return ns[fn_name], ns

_CHK_CACHE = {}
def _get_chk(key, fn_name):
    cache_key = (key, fn_name)
    if cache_key not in _CHK_CACHE:
        import numpy as _np
        if key == 'inertia':
            _, m_ns = _build_check_fn('"""Frozen moments policy for default per-function tests and benchmark checks.\n\nThis checker is not part of the image algorithm. Full keyword contracts retain\nan independent frozen evaluator in tests/moments_cases.py. Default inputs have\nunit spacing, raw order3 or automatic central order3; centroid uses order1.\n"""\nimport itertools\nimport math\nimport numpy as np\n\n\ndef default_limits(api, image, expected):\n    weights = image.astype(np.float64)\n    if not np.all(np.isfinite(weights)):\n        return np.zeros(expected.shape, dtype=np.float64)\n    eps_in = float(np.finfo(np.float32 if image.dtype.kind == \'f\' and image.dtype.itemsize <= 4 else np.float64).eps)\n    eps_out = float(np.finfo(expected.real.dtype).eps)\n    g = 8 * max(eps_in, eps_out) * max(1, sum(image.shape))\n    reference_abs = np.abs(expected.astype(np.complex128 if expected.dtype.kind == \'c\' else np.float64))\n    coordinates = [np.arange(n, dtype=np.float64) for n in image.shape]\n    absolute = np.abs(weights)\n    mass, total = float(np.sum(weights, dtype=np.float64)), float(np.sum(absolute, dtype=np.float64))\n    auto = api == \'measure.moments_central\'\n    if auto or api == \'measure.centroid\':\n        if mass == 0 or not math.isfinite(mass) or not math.isfinite(total):\n            return np.zeros(expected.shape, dtype=np.float64)\n        condition = total / abs(mass)\n        if condition > 8 or g * condition >= .25:\n            raise ValueError(\'moments default comparison exceeds the frozen conditioning frontier\')\n        center = []\n        for d, x in enumerate(coordinates):\n            shape = [1] * image.ndim\n            shape[d] = image.shape[d]\n            center.append(np.sum(weights * x.reshape(shape)) / mass)\n        if api == \'measure.centroid\':\n            radius = np.asarray([max(np.abs(x), default=0.) for x in coordinates])\n            return g * reference_abs + 2 * g * condition * (radius + np.abs(center)) / (1 - g * condition)\n    else:\n        center = (0.,) * image.ndim\n        condition = 0.\n    bound = np.empty(expected.shape, dtype=np.float64)\n    for alpha in itertools.product(*(range(n) for n in expected.shape)):\n        terms = absolute.copy()\n        for d, degree in enumerate(alpha):\n            distances = np.abs(coordinates[d]) + abs(center[d]) if auto else np.abs(coordinates[d] - center[d])\n            shape = [1] * image.ndim\n            shape[d] = image.shape[d]\n            terms *= (distances ** degree).reshape(shape)\n        scale = float(np.sum(terms, dtype=np.float64))\n        bound[alpha] = g * float(reference_abs[alpha]) + g * (1 + 2 * sum(alpha) * condition) * scale\n    return bound\n\n\ndef default_error(api, image, actual, expected):\n    actual, expected = np.asarray(actual), np.asarray(expected)\n    if actual.shape != expected.shape or actual.dtype != expected.dtype:\n        raise AssertionError(\'moments output shape or dtype differs\')\n    with np.errstate(all=\'ignore\'):\n        bound = default_limits(api, image, expected)\n    forced = np.zeros(expected.shape, dtype=bool)\n    fast = False\n    if api == \'measure.moments_central\':\n        order = expected.shape[0] - 1\n        fast = expected.ndim in (2, 3) and order < 4\n        for alpha in itertools.product(*(range(n) for n in expected.shape)):\n            forced[alpha] = sum(alpha) > order or (fast and sum(alpha) == 1)\n    if fast and expected.dtype.kind == \'c\':\n        if np.any(actual.imag != 0) or np.any(np.signbit(actual.imag)):\n            raise AssertionError(\'moments structural imaginary zeros differ\')\n    components = ((actual.real, expected.real), (actual.imag, expected.imag)) if expected.dtype.kind == \'c\' else ((actual, expected),)\n    for a, e in components:\n        for mask in (np.isnan, np.isposinf, np.isneginf):\n            np.testing.assert_array_equal(mask(a), mask(e))\n        finite = np.isfinite(e)\n        if not np.all(np.isfinite(bound[finite]) & (bound[finite] >= 0)):\n            raise AssertionError(\'finite moments reference has an invalid allowance\')\n        if not np.all(np.abs(a[finite] - e[finite]) <= bound[finite]):\n            raise AssertionError(\'moments values exceed the frozen cell-specific allowance\')\n        exact_zero = forced | ((bound == 0) & (e == 0))\n        np.testing.assert_array_equal(a[exact_zero], e[exact_zero])\n        np.testing.assert_array_equal(np.signbit(a[exact_zero]), np.signbit(e[exact_zero]))\n    finite = np.isfinite(expected)\n    return float(np.max(np.abs(actual[finite] - expected[finite]), initial=0.))\n', 'default_error')
            fn, _ = _build_check_fn('"""Verification-only default inertia policy; never used by the image algorithm.\n\nThe genuine original central moments are prepared outside benchmark timing.\nThe frozen moments allowance is propagated through the tiny tensor quotient,\nusing the same formula as tests/inertia_tensor_cases.py. No global tolerance\nor candidate-derived scale replaces this cell-specific policy.\n"""\nimport itertools\nimport math\nimport numpy as np\n\n\n\ndef default_limits(image, mu, expected):\n    bound = np.zeros(expected.shape, dtype=np.float64)\n    if not np.all(np.isfinite(mu)):\n        return bound\n    d = image.ndim\n    uncertainty = central_limits(\'measure.moments_central\', image, mu)\n    m = float(mu[(0,) * d])\n    if m == 0:\n        return bound\n    b = float(uncertainty[(0,) * d])\n    if not (math.isfinite(m) and b >= 0 and b < abs(m) / 4):\n        raise ValueError(\'inertia default comparison exceeds the frozen mass frontier\')\n    corners = [tuple(2 if k == axis else 0 for k in range(d)) for axis in range(d)]\n    q = [float(mu[index]) for index in corners]\n    e = [float(uncertainty[index]) for index in corners]\n    u = float(np.finfo(expected.real.dtype).eps) / 2\n    for i, j in itertools.product(range(d), repeat=2):\n        if i == j:\n            a, delta, operations = sum(map(abs, q)) + abs(q[i]), sum(e) + e[i], d + 3\n        else:\n            index = tuple(1 if k in (i, j) else 0 for k in range(d))\n            a, delta, operations = abs(float(mu[index])), float(uncertainty[index]), 3\n        g = 2 * operations * u / (1 - 2 * operations * u)\n        reference = abs(float(expected[i, j]))\n        bound[i, j] = (delta + reference * b + g * (a + delta + reference * abs(m))) / (abs(m) - b)\n    if d == 1:\n        bound[0, 0] = 0\n    finite = np.isfinite(expected)\n    if not np.all(np.isfinite(bound[finite]) & (bound[finite] >= 0)):\n        raise AssertionError(\'finite inertia reference has an invalid allowance\')\n    return bound\n\n\ndef default_error(image, actual, expected):\n    # This is bound preparation only: public candidate code calls no upstream\n    # moment algorithm, and neither this call nor the checker is timed.\n    from skimage.measure import moments_central as reference_moments\n    actual, expected = np.asarray(actual), np.asarray(expected)\n    if actual.shape != expected.shape or actual.dtype != expected.dtype:\n        raise AssertionError(\'inertia output shape or dtype differs\')\n    with np.errstate(all=\'ignore\'):\n        mu = reference_moments(image, order=2)\n        bound = default_limits(image, mu, expected)\n    for mask in (np.isnan, np.isposinf, np.isneginf):\n        np.testing.assert_array_equal(mask(actual), mask(expected))\n    finite = np.isfinite(expected)\n    difference = np.abs(actual[finite].astype(np.float64) - expected[finite].astype(np.float64))\n    if not np.all(difference <= bound[finite]):\n        raise AssertionError(\'inertia values exceed the frozen cell-specific allowance\')\n    exact = (bound == 0) & finite\n    np.testing.assert_array_equal(actual[exact], expected[exact])\n    np.testing.assert_array_equal(np.signbit(actual[exact]), np.signbit(expected[exact]))\n    np.testing.assert_array_equal(actual, actual.T)\n    np.testing.assert_array_equal(np.signbit(actual), np.signbit(actual.T))\n    return float(np.max(difference, initial=0.))\n\n\ndef eigvals_default_error(image, actual, expected):\n    """Frozen solver envelope plus Weyl\'s bound from the original tensor."""\n    if type(actual) is not list or type(expected) is not list or len(actual) != len(expected):\n        raise AssertionError(\'inertia eigenvalues must preserve the scalar list\')\n    for a, e in zip(actual, expected):\n        if type(a) is not type(e) or a.dtype != e.dtype:\n            raise AssertionError(\'inertia eigenvalue scalar type or dtype differs\')\n    from skimage.measure import moments_central as reference_moments, inertia_tensor as reference_tensor\n    a, e = np.asarray(actual), np.asarray(expected)\n    with np.errstate(all=\'ignore\'):\n        mu = reference_moments(image, order=2)\n        tensor = reference_tensor(image, mu=mu)\n        bound = np.zeros(e.shape, dtype=np.float64)\n        if np.all(np.isfinite(tensor)):\n            tolerance = 2e-6 if e.dtype == np.float32 else 2e-13\n            scale = float(np.max(np.abs(np.tril(tensor)), initial=0.))\n            bound[:] = tolerance * np.abs(e.astype(np.float64)) + tolerance * scale\n            cells = default_limits(image, mu, tensor)\n            bound += float(np.max(np.sum(cells, axis=1), initial=0.))\n            if image.ndim == 1:\n                bound[:] = 0\n    for mask in (np.isnan, np.isposinf, np.isneginf):\n        np.testing.assert_array_equal(mask(a), mask(e))\n    finite = np.isfinite(e)\n    if not np.all(np.isfinite(bound[finite]) & (bound[finite] >= 0)):\n        raise AssertionError(\'finite inertia eigenvalue has an invalid allowance\')\n    difference = np.abs(a[finite].astype(np.float64) - e[finite].astype(np.float64))\n    if not np.all(difference <= bound[finite]):\n        raise AssertionError(\'inertia eigenvalues exceed the frozen allowance\')\n    exact = finite & (bound == 0)\n    np.testing.assert_array_equal(a[exact], e[exact])\n    np.testing.assert_array_equal(np.signbit(a[exact]), np.signbit(e[exact]))\n    if not np.all(a[finite] >= 0):\n        raise AssertionError(\'inertia eigenvalues must be nonnegative\')\n    if np.all(finite) and not all(a[i] >= a[i + 1] for i in range(len(a) - 1)):\n        raise AssertionError(\'inertia eigenvalues must be descending\')\n    return float(np.max(difference, initial=0.))\n', fn_name, {'central_limits': m_ns['default_limits']})
        elif key == 'moments':
            fn, _ = _build_check_fn('"""Frozen moments policy for default per-function tests and benchmark checks.\n\nThis checker is not part of the image algorithm. Full keyword contracts retain\nan independent frozen evaluator in tests/moments_cases.py. Default inputs have\nunit spacing, raw order3 or automatic central order3; centroid uses order1.\n"""\nimport itertools\nimport math\nimport numpy as np\n\n\ndef default_limits(api, image, expected):\n    weights = image.astype(np.float64)\n    if not np.all(np.isfinite(weights)):\n        return np.zeros(expected.shape, dtype=np.float64)\n    eps_in = float(np.finfo(np.float32 if image.dtype.kind == \'f\' and image.dtype.itemsize <= 4 else np.float64).eps)\n    eps_out = float(np.finfo(expected.real.dtype).eps)\n    g = 8 * max(eps_in, eps_out) * max(1, sum(image.shape))\n    reference_abs = np.abs(expected.astype(np.complex128 if expected.dtype.kind == \'c\' else np.float64))\n    coordinates = [np.arange(n, dtype=np.float64) for n in image.shape]\n    absolute = np.abs(weights)\n    mass, total = float(np.sum(weights, dtype=np.float64)), float(np.sum(absolute, dtype=np.float64))\n    auto = api == \'measure.moments_central\'\n    if auto or api == \'measure.centroid\':\n        if mass == 0 or not math.isfinite(mass) or not math.isfinite(total):\n            return np.zeros(expected.shape, dtype=np.float64)\n        condition = total / abs(mass)\n        if condition > 8 or g * condition >= .25:\n            raise ValueError(\'moments default comparison exceeds the frozen conditioning frontier\')\n        center = []\n        for d, x in enumerate(coordinates):\n            shape = [1] * image.ndim\n            shape[d] = image.shape[d]\n            center.append(np.sum(weights * x.reshape(shape)) / mass)\n        if api == \'measure.centroid\':\n            radius = np.asarray([max(np.abs(x), default=0.) for x in coordinates])\n            return g * reference_abs + 2 * g * condition * (radius + np.abs(center)) / (1 - g * condition)\n    else:\n        center = (0.,) * image.ndim\n        condition = 0.\n    bound = np.empty(expected.shape, dtype=np.float64)\n    for alpha in itertools.product(*(range(n) for n in expected.shape)):\n        terms = absolute.copy()\n        for d, degree in enumerate(alpha):\n            distances = np.abs(coordinates[d]) + abs(center[d]) if auto else np.abs(coordinates[d] - center[d])\n            shape = [1] * image.ndim\n            shape[d] = image.shape[d]\n            terms *= (distances ** degree).reshape(shape)\n        scale = float(np.sum(terms, dtype=np.float64))\n        bound[alpha] = g * float(reference_abs[alpha]) + g * (1 + 2 * sum(alpha) * condition) * scale\n    return bound\n\n\ndef default_error(api, image, actual, expected):\n    actual, expected = np.asarray(actual), np.asarray(expected)\n    if actual.shape != expected.shape or actual.dtype != expected.dtype:\n        raise AssertionError(\'moments output shape or dtype differs\')\n    with np.errstate(all=\'ignore\'):\n        bound = default_limits(api, image, expected)\n    forced = np.zeros(expected.shape, dtype=bool)\n    fast = False\n    if api == \'measure.moments_central\':\n        order = expected.shape[0] - 1\n        fast = expected.ndim in (2, 3) and order < 4\n        for alpha in itertools.product(*(range(n) for n in expected.shape)):\n            forced[alpha] = sum(alpha) > order or (fast and sum(alpha) == 1)\n    if fast and expected.dtype.kind == \'c\':\n        if np.any(actual.imag != 0) or np.any(np.signbit(actual.imag)):\n            raise AssertionError(\'moments structural imaginary zeros differ\')\n    components = ((actual.real, expected.real), (actual.imag, expected.imag)) if expected.dtype.kind == \'c\' else ((actual, expected),)\n    for a, e in components:\n        for mask in (np.isnan, np.isposinf, np.isneginf):\n            np.testing.assert_array_equal(mask(a), mask(e))\n        finite = np.isfinite(e)\n        if not np.all(np.isfinite(bound[finite]) & (bound[finite] >= 0)):\n            raise AssertionError(\'finite moments reference has an invalid allowance\')\n        if not np.all(np.abs(a[finite] - e[finite]) <= bound[finite]):\n            raise AssertionError(\'moments values exceed the frozen cell-specific allowance\')\n        exact_zero = forced | ((bound == 0) & (e == 0))\n        np.testing.assert_array_equal(a[exact_zero], e[exact_zero])\n        np.testing.assert_array_equal(np.signbit(a[exact_zero]), np.signbit(e[exact_zero]))\n    finite = np.isfinite(expected)\n    return float(np.max(np.abs(actual[finite] - expected[finite]), initial=0.))\n', fn_name)
        elif key == 'euler':
            fn, _ = _build_check_fn('_EULER_COEFS2D_4 = [0, 1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0]\n_EULER_COEFS2D_8 = [0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0]\n_EULER_COEFS3D_26 = np.array([\n    0, 1, 1, 0, 1, 0, -2, -1, 1, -2, 0, -1, 0, -1, -1, 0,\n    1, 0, -2, -1, -2, -1, -1, -2, -6, -3, -3, -2, -3, -2, 0, -1,\n    1, -2, 0, -1, -6, -3, -3, -2, -2, -1, -1, -2, -3, 0, -2, -1,\n    0, -1, -1, 0, -3, -2, 0, -1, -3, 0, -2, -1, 0, 1, 1, 0,\n    1, -2, -6, -3, 0, -1, -3, -2, -2, -1, -3, 0, -1, -2, -2, -1,\n    0, -1, -3, -2, -1, 0, 0, -1, -3, 0, 0, 1, -2, -1, 1, 0,\n    -2, -1, -3, 0, -3, 0, 0, 1, -1, 4, 0, 3, 0, 3, 1, 2,\n    -1, -2, -2, -1, -2, -1, 1, 0, 0, 3, 1, 2, 1, 2, 2, 1,\n    1, -6, -2, -3, -2, -3, -1, 0, 0, -3, -1, -2, -1, -2, -2, -1,\n    -2, -3, -1, 0, -1, 0, 4, 3, -3, 0, 0, 1, 0, 1, 3, 2,\n    0, -3, -1, -2, -3, 0, 0, 1, -1, 0, 0, -1, -2, 1, -1, 0,\n    -1, -2, -2, -1, 0, 1, 3, 2, -2, 1, -1, 0, 1, 2, 2, 1,\n    0, -3, -3, 0, -1, -2, 0, 1, -1, 0, -2, 1, 0, -1, -1, 0,\n    -1, -2, 0, 1, -2, -1, 3, 2, -2, 1, 1, 2, -1, 0, 2, 1,\n    -1, 0, -2, 1, -2, 1, 1, 2, -2, 3, -1, 2, -1, 2, 0, 1,\n    0, -1, -1, 0, -1, 0, 2, 1, -1, 2, 0, 1, 0, 1, 1, 0,\n])\ndef _configuration(ndim, connectivity):\n    if ndim == 2:\n        config = np.array([[0, 0, 0], [0, 1, 4], [0, 2, 8]])\n        if connectivity == 1:\n            coefs = _EULER_COEFS2D_4\n        else:\n            coefs = _EULER_COEFS2D_8\n        bins = 16\n    else:\n        if connectivity == 2:\n            raise NotImplementedError(\'For 3D images, Euler number is implemented for connectivities 1 and 3 only\')\n        config = np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 0]],\n                           [[0, 0, 0], [0, 1, 4], [0, 2, 8]],\n                           [[0, 0, 0], [0, 16, 64], [0, 32, 128]]])\n        if connectivity == 1:\n            coefs = _EULER_COEFS3D_26[::-1]\n        else:\n            coefs = _EULER_COEFS3D_26\n        bins = 256\n    return config, coefs, bins\n"""Untimed exact Euler checker in the frozen scaled-LUT domain."""\nimport numpy as np\n\n\ndef default_error(image, actual, expected):\n    if image is None:\n        raise ValueError(\'Euler verification requires the actual original call input\')\n    actual, expected = np.asarray(actual), np.asarray(expected)\n    assert actual.shape == expected.shape == ()\n    assert actual.dtype == expected.dtype and expected.dtype.kind == \'i\'\n    from scipy import ndimage as ndi\n    \n    binary = np.pad((image > 0).astype(int), pad_width=1, mode=\'constant\')\n    config, coefs, bins = _configuration(binary.ndim, binary.ndim)\n    codes = ndi.convolve(binary, config, mode=\'constant\', cval=0)\n    h = np.bincount(codes.ravel(), minlength=bins)\n    terms = [int(c) * int(n) for c, n in zip(coefs, h)]\n    assert sum(abs(t) for t in terms) <= 2**53, \'unassessed Euler weighted precision domain\'\n    value = sum(terms)\n    if binary.ndim != 2:\n        value = value // 8 if value >= 0 else -((-value) // 8)\n    assert int(expected) == value and int(actual) == value\n    return 0.\n', fn_name)
        elif key == 'perimeter':
            fn, _ = _build_check_fn('_STREL_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)\ndef _weights():\n    weights = np.zeros(50, dtype=np.float64)\n    weights[[5, 7, 15, 17, 25, 27]] = 1\n    weights[[21, 33]] = sqrt(2)\n    weights[[13, 23]] = (1 + sqrt(2)) / 2\n    return weights\n"""Untimed perimeter verification with the frozen exact-rational allowance."""\nfrom fractions import Fraction\nimport math\nimport numpy as np\n\n\ndef default_error(image, actual, expected):\n    if image is None:\n        raise ValueError(\'Perimeter verification requires the original input\')\n    # Generic dtype-metadata checks project scalar returns to zero-dimensional arrays.\n    actual, expected = np.asarray(actual), np.asarray(expected)\n    assert actual.shape == expected.shape == ()\n    assert actual.dtype == expected.dtype == np.dtype(np.float64)\n    assert np.isfinite(actual) and np.isfinite(expected)\n    from scipy import ndimage as ndi\n    \n    converted = image.astype(np.uint8)\n    eroded = ndi.binary_erosion(converted, _STREL_4, border_value=0)\n    border = converted - eroded\n    codes = ndi.convolve(border, np.array([[10, 2, 10], [2, 1, 2], [10, 2, 10]]),\n                         mode=\'constant\', cval=0)\n    histogram = np.bincount(codes.ravel(), minlength=50)\n    assert histogram.shape == (50,) and np.all(histogram <= 2**53)\n    scale = sum((abs(Fraction.from_float(float(c))) * int(n)\n                 for c, n in zip(_weights(), histogram)), Fraction(0))\n    allowance = math.nextafter(float(2 * Fraction(100, 2**53 - 100) * scale), math.inf) if scale else 0.\n    difference = abs(float(actual) - float(expected))\n    assert difference <= allowance, \'Perimeter exceeds the frozen weighted-sum allowance\'\n    if expected == 0:\n        assert actual == 0 and np.signbit(actual) == np.signbit(expected)\n    return difference\n', fn_name)
        elif key == 'crofton':
            fn, _ = _build_check_fn('def _coefficients(directions):\n    if directions == 2:\n        return [0, np.pi / 2, 0, 0, 0, np.pi / 2, 0, 0,\n                np.pi / 2, np.pi, 0, 0, np.pi / 2, np.pi, 0, 0]\n    return [0, np.pi / 4 * (1 + 1 / np.sqrt(2)),\n            np.pi / (4 * np.sqrt(2)), np.pi / (2 * np.sqrt(2)),\n            0, np.pi / 4 * (1 + 1 / np.sqrt(2)), 0,\n            np.pi / (4 * np.sqrt(2)), np.pi / 4, np.pi / 2,\n            np.pi / (4 * np.sqrt(2)), np.pi / (4 * np.sqrt(2)),\n            np.pi / 4, np.pi / 2, 0, 0]\n"""Untimed default Crofton check with the frozen exact-rational allowance."""\nfrom fractions import Fraction\nimport math\nimport numpy as np\n\n\ndef default_error(image, actual, expected):\n    if image is None:\n        raise ValueError(\'Crofton verification requires the original input\')\n    actual, expected = np.asarray(actual), np.asarray(expected)\n    assert actual.shape == expected.shape == ()\n    assert actual.dtype == expected.dtype == np.dtype(\'float64\')\n    assert np.isfinite(actual) and np.isfinite(expected)\n    from scipy import ndimage as ndi\n    \n    binary = np.pad((image > 0).astype(np.uint8), 1, mode=\'constant\')\n    codes = ndi.convolve(binary, np.array([[0, 0, 0], [0, 1, 4], [0, 2, 8]]),\n                         mode=\'constant\', cval=0)\n    histogram = np.bincount(codes.ravel(), minlength=16)\n    scale = sum((abs(Fraction.from_float(float(c))) * int(n)\n                 for c, n in zip(_coefficients(4), histogram)), Fraction(0))\n    allowance = math.nextafter(float(2 * Fraction(32, 2**53 - 32) * scale), math.inf) if scale else 0.\n    difference = abs(float(actual) - float(expected))\n    assert difference <= allowance, \'Crofton exceeds the frozen weighted-sum allowance\'\n    if expected == 0:\n        assert actual == 0 and np.signbit(actual) == np.signbit(expected)\n    return difference\n', fn_name)
        else:
            srcs = {
                'moments_coords': '"""Frozen coordinate-monomial policy for untimed default verification only."""\nimport sys\nimport numpy as np\n\n\ndef default_limits(coords, calc, expected):\n    """Use the captured typed source monomials; never infer an image extent."""\n    if calc.shape != (coords.shape[0],) + expected.shape:\n        raise AssertionError(\'coordinate moments monomial shape differs\')\n    if not np.all(np.isfinite(calc)) or not np.all(np.isfinite(expected)):\n        return np.zeros(expected.shape, dtype=np.float64)\n    u = float(np.finfo(expected.real.dtype).eps) / 2\n    q = coords.shape[0] + coords.shape[1]\n    if q * u >= 1:\n        raise ValueError(\'coordinate moments default exceeds the frozen reduction frontier\')\n    gamma = q * u / (1 - q * u)\n    scale = np.sum(np.abs(calc).astype(np.float64), axis=0, dtype=np.float64)\n    bound = 2 * gamma * scale\n    if not np.all(np.isfinite(bound) & (bound >= 0)):\n        raise AssertionError(\'finite coordinate moments reference has an invalid allowance\')\n    return bound\n\n\ndef default_error(api, coords, actual, expected):\n    """Capture genuine reference monomials outside any measured callback."""\n    from skimage.measure import _moments as original\n    captured = {}\n    prior = sys.getprofile()\n    def capture(frame, event, argument):\n        if event == \'return\' and frame.f_code is original.moments_coords_central.__code__:\n            captured[\'calc\'] = frame.f_locals.get(\'calc\')\n    sys.setprofile(capture)\n    try:\n        getattr(original, api.rsplit(\'.\', 1)[1])(coords)\n    finally:\n        sys.setprofile(prior)\n    if type(actual) is not np.ndarray or actual.dtype != expected.dtype or actual.shape != expected.shape:\n        raise AssertionError(\'coordinate moments output shape or dtype differs\')\n    with np.errstate(all=\'ignore\'):\n        bound = default_limits(coords, captured[\'calc\'], expected)\n    for mask in (np.isnan, np.isposinf, np.isneginf):\n        np.testing.assert_array_equal(mask(actual), mask(expected))\n    finite = np.isfinite(expected)\n    difference = np.abs(actual[finite] - expected[finite])\n    if not np.all(difference <= bound[finite]):\n        raise AssertionError(\'coordinate moments exceed the frozen monomial allowance\')\n    exact = finite & (bound == 0)\n    np.testing.assert_array_equal(actual[exact], expected[exact])\n    np.testing.assert_array_equal(np.signbit(actual[exact]), np.signbit(expected[exact]))\n    return float(np.max(difference, initial=0.))\n',
                'moments_derived': '"""Frozen default-only normalized/Hu error policy, independent of tests.\n\nPass the actual first algorithm argument (mu/nu), not an image from which a\ncaller has prepared moments. Default normalization is order3/spacingNone.\nOperation counts and envelopes match the pre-output prospective policy.\n"""\nimport itertools\nimport numpy as np\n\n_HU_OPERATIONS=(1,5,7,3,16,11,16)\n\n\ndef derived_default_limits(api,image,expected):\n    if api not in ("measure.moments_normalized","measure.moments_hu"):\n        raise ValueError("unknown derived-moments API")\n    if expected.dtype.kind not in "fc":return np.zeros(expected.shape,dtype=np.float64)\n    eps=float(np.finfo(expected.real.dtype).eps);u=eps/2\n    if api=="measure.moments_normalized":\n        n=160 if expected.dtype.kind=="c"else 24\n        bound=(n*u/(1-n*u))*np.abs(expected.astype(np.complex128 if expected.dtype.kind=="c"else np.float64))\n    else:\n        values=image.real.astype(np.float32 if image.dtype==np.dtype("float32")else np.float64)\n        a,b=abs(float(values[3,0]))+abs(float(values[1,2])),abs(float(values[2,1]))+abs(float(values[0,3]))\n        q,r=a*a,b*b;n4=4*abs(float(values[1,1]));s=abs(float(values[2,0]))+abs(float(values[0,2]))\n        t0,t1=a*(q+3*r),b*(3*q+r);c,d=abs(float(values[3,0]))+3*abs(float(values[1,2])),3*abs(float(values[2,1]))+abs(float(values[0,3]))\n        envelopes=(s,s*s+n4*abs(float(values[1,1])),c*c+d*d,q+r,c*t0+d*t1,s*(q+r)+n4*a*b,d*t0+c*t1)\n        bound=np.asarray([(2*n+2)*u/(1-(2*n+2)*u)*scale for n,scale in zip(_HU_OPERATIONS,envelopes)])\n    bound=np.asarray(bound,dtype=np.float64);bound[~np.isfinite(expected)]=0\n    if not np.all(np.isfinite(bound[np.isfinite(expected)]))or not np.all(bound>=0):\n        raise AssertionError("derived moments reference has an invalid allowance")\n    return bound\n\n\ndef derived_default_error(api,image,expected,actual):\n    expected,actual=np.asarray(expected),np.asarray(actual)\n    if actual.shape!=expected.shape or actual.dtype!=expected.dtype or actual.dtype.metadata!=expected.dtype.metadata:\n        raise AssertionError("derived moments output shape or dtype differs")\n    with np.errstate(all="ignore"):bound=derived_default_limits(api,image,expected)\n    if expected.dtype.kind not in "fc":\n        np.testing.assert_array_equal(actual,expected);return 0.\n    components=((actual.real,expected.real),(actual.imag,expected.imag))if expected.dtype.kind=="c"else((actual,expected),)\n    for a,e in components:\n        for mask in (np.isnan,np.isposinf,np.isneginf):np.testing.assert_array_equal(mask(a),mask(e))\n        finite=np.isfinite(e)\n        if not np.all(np.isfinite(bound[finite])&(bound[finite]>=0)):\n            raise AssertionError("derived moments reference has an invalid component allowance")\n        if not np.all(np.abs(a[finite]-e[finite])<=bound[finite]):\n            raise AssertionError("derived moments values exceed the frozen cell-specific allowance")\n        exact=(bound==0)&finite\n        np.testing.assert_array_equal(a[exact],e[exact]);np.testing.assert_array_equal(np.signbit(a[exact]),np.signbit(e[exact]))\n    if api=="measure.moments_normalized":\n        if expected.shape!=image.shape:raise AssertionError("normalized moments changed the input shape")\n        visited=np.zeros(expected.shape,dtype=bool)\n        for powers in itertools.product(range(4),repeat=expected.ndim):\n            visited[powers]=True\n            if sum(powers)<2 and not(np.isnan(actual[powers])and np.isnan(expected[powers])):\n                raise AssertionError("normalized low-degree NaN differs")\n        for a,e in components:\n            np.testing.assert_array_equal(a[~visited],e[~visited])\n            np.testing.assert_array_equal(np.signbit(a[~visited]),np.signbit(e[~visited]))\n    elif expected.shape!=(7,):raise AssertionError("Hu moments must have seven outputs")\n    finite=np.isfinite(expected)\n    return float(np.max(np.abs(actual[finite]-expected[finite]),initial=0.))\n',
                'shannon': '"""Frozen Shannon entropy policy for untimed default verification only."""\nimport inspect\nimport math\nimport sys\nimport numpy as np\n\n\ndef error_limit(base, nats, expected):\n    """Propagate the existing NMI entropy-only budget through base conversion."""\n    if not np.isfinite(expected) or nats == 0:\n        return 0.\n    denominator = 1. if base is None else abs(math.log(base))\n    if math.isinf(denominator):\n        return 0.\n    assert denominator > 0 and math.isfinite(denominator)\n    allowance = (2e-13 + 2e-12 * abs(float(nats))) / denominator\n    if base is not None:\n        allowance += float(np.finfo(np.float64).eps) / 2 * abs(float(expected))\n    assert math.isfinite(allowance) and allowance >= 0\n    return allowance\n\n\ndef default_error(image, actual, expected):\n    """Capture the genuine reference nats before its default-base division."""\n    from skimage.measure import entropy as original\n    backend = inspect.unwrap(original.scipy_entropy).__code__\n    captured = {}\n    prior = sys.getprofile()\n    def capture(frame, event, argument):\n        if frame.f_code is backend and event == \'c_call\' and argument is math.log:\n            captured[\'nats\'] = frame.f_locals[\'S\']\n    sys.setprofile(capture)\n    try:\n        original.shannon_entropy(image)\n    finally:\n        sys.setprofile(prior)\n    a, e = np.asarray(actual), np.asarray(expected)\n    assert a.shape == e.shape == () and a.dtype == e.dtype == np.dtype(np.float64)\n    for mask in (np.isnan, np.isposinf, np.isneginf):\n        assert bool(mask(a)) == bool(mask(e))\n    bound = error_limit(2, captured[\'nats\'], e)\n    if not np.isfinite(e):\n        return 0.\n    difference = abs(float(a) - float(e))\n    assert difference <= bound, \'Shannon entropy exceeds the frozen allowance\'\n    if bound == 0:\n        assert a == e and np.signbit(a) == np.signbit(e)\n    return difference\n',
                'blur': '"""Exact default Blur output words from the prospective original-first contract."""\nimport numpy as np\n\n\ndef default_error(image, actual, expected):\n    # Generic dtype-metadata callers project scalar results to zero-dimensional\n    # arrays; dedicated public tests retain the exact NumPy scalar type.\n    a, e = np.asarray(actual), np.asarray(expected)\n    assert a.shape == e.shape == (), \'blur result must be scalar\'\n    assert a.dtype == e.dtype and a.dtype.metadata == e.dtype.metadata\n    assert a.tobytes() == e.tobytes(), \'blur result words differ\'\n    return 0.0\n',
                'compare': '"""Exact default image-comparison storage and words; no numerical allowance."""\nimport numpy as np\n\n\ndef default_error(image, actual, expected):\n    assert type(actual) is type(expected), \'comparison public types differ\'\n    a, e = np.asarray(actual), np.asarray(expected)\n    assert a.shape == e.shape and a.dtype == e.dtype and a.dtype.metadata == e.dtype.metadata\n    assert (a.strides, a.flags.owndata, a.flags.writeable, type(a.base)) == (\n        e.strides, e.flags.owndata, e.flags.writeable, type(e.base))\n    assert a.tobytes() == e.tobytes(), \'comparison words differ\'\n    return 0.0\n',
                'profile_line': '"""Exact profile output policy frozen before the first candidate output."""\nimport numpy as np\n\n\ndef default_error(image, actual, expected):\n    assert type(actual) is type(expected) is np.ndarray, \'profile result type differs\'\n    a, e = np.asarray(actual), np.asarray(expected)\n    def layout(value):\n        return (type(value), value.dtype.str, value.dtype.metadata,\n                value.shape, value.strides, value.flags.c_contiguous,\n                value.flags.f_contiguous, value.flags.owndata,\n                value.flags.writeable, type(value.base))\n    assert layout(a) == layout(e), \'profile result metadata differs\'\n    assert a.tobytes(order=\'C\') == e.tobytes(order=\'C\'), \'profile result words differ\'\n    return 0.0\n',
                'polygon': '"""Exact polygon output policy, including source noncanonical bool words."""\nimport numpy as np\n\n\ndef default_error(image, actual, expected):\n    a, e = np.asarray(actual), np.asarray(expected)\n    def layout(x):\n        return (type(x), x.dtype, x.dtype.metadata, x.shape, x.strides,\n                x.flags.owndata, x.flags.writeable, type(x.base))\n    assert layout(a)==layout(e), \'polygon result metadata differs\'\n    assert a.dtype.kind in \'bu\' and e.dtype.kind in \'bu\'\n    assert a.tobytes(order=\'C\')==e.tobytes(order=\'C\'), \'polygon classification bytes differ\'\n    return 0.0\n',
                'mesh': '"""Untimed exact-rational mesh allowance from the frozen original-first policy."""\nfrom collections import Counter\nfrom fractions import Fraction\nimport math\nimport numpy as np\n\n\ndef default_limits(verts, faces):\n    p = 24 if verts.dtype.itemsize==4 else 53\n    u = Fraction(1, 2**p); m = len(faces)+16\n    assert m*u < Fraction(1,4), \'mesh reduction exceeds the frozen error domain\'\n    info = np.finfo(verts.dtype)\n    tiny, largest = Fraction(float(info.tiny)), Fraction(float(info.max))\n    scale = Fraction(0); total_upper = Fraction(0)\n    for indices, count in Counter(tuple(map(int, row[:3])) for row in faces).items():\n        xyz = [[Fraction(float(x)) for x in verts[i]] for i in indices]\n        a = [x-y for x,y in zip(xyz[0],xyz[1])]; b = [x-y for x,y in zip(xyz[0],xyz[2])]\n        cross = []\n        for j,k in ((1,2),(2,0),(0,1)):\n            first, second = a[j]*b[k], a[k]*b[j]\n            assert all(v==0 or 2*tiny<=abs(v)<largest/2 for v in (first,second))\n            cross.append(first-second)\n        assert all(v==0 or tiny<=abs(v)<largest/2 for v in a+b+cross)\n        squares = [v*v for v in cross]\n        assert all(v==0 or v>=2*tiny for v in squares) and sum(squares)<largest/2\n        total_upper += count*sum(map(abs,cross)); assert total_upper<largest/2\n        scale += count*sum(abs(a[j]*b[k])+abs(a[k]*b[j]) for j,k in ((1,2),(2,0),(0,1)))/2\n    bound = 2*(m*u/(1-m*u))*scale\n    value = float(bound)\n    if Fraction(value)<bound:value = math.nextafter(value, math.inf)\n    assert math.isfinite(value) and value>=0\n    return value\n\n\ndef default_error(call_input, actual, expected):\n    verts,faces=call_input\n    a,e = np.asarray(actual),np.asarray(expected)\n    assert a.shape==e.shape==() and a.dtype==e.dtype and a.dtype.metadata==e.dtype.metadata\n    if verts.dtype.kind!=\'f\' or verts.dtype.itemsize not in(4,8):\n        assert a.tobytes()==e.tobytes(), \'mesh primitive-provider scalar differs\'\n        return 0.0\n    bound=default_limits(verts,faces)\n    assert np.isfinite(e) and np.isfinite(a) and e>=0 and a>=0\n    difference=abs(float(a)-float(e)); assert difference<=bound\n    if bound==0 or e==0:assert a.tobytes()==e.tobytes()\n    return difference\n',
                'block': '"""Untimed default block-sum validation using the frozen per-cell policy."""\nimport math\nimport numpy as np\n\n\ndef error_limits(blocked, expected):\n    if expected.dtype.kind != \'f\':\n        return np.zeros(expected.shape, dtype=np.float64)\n    rank = expected.ndim\n    axes = tuple(range(rank, blocked.ndim))\n    m = math.prod(blocked.shape[rank:])\n    component = np.float32 if expected.dtype.itemsize <= 4 else np.float64\n    u = float(np.finfo(component).eps) / 2\n    assert m * u < 1\n    gamma = m * u / (1 - m * u)\n    S = np.sum(np.abs(np.asarray(blocked, dtype=np.float64)), axis=axes)\n    bound = 2 * gamma * S\n    if expected.dtype.itemsize == 2:\n        eps = float(np.finfo(np.float16).eps)\n        bound += eps * (np.abs(np.asarray(expected, dtype=np.float64)) + gamma * S) / (1 - eps / 2)\n    finite = np.isfinite(expected)\n    assert np.all(np.isfinite(bound[finite])) and np.all(bound[finite] >= 0)\n    return bound\n\n\ndef default_error(image, actual, expected):\n    """Default block_size=2/cval=0 only; no candidate-dependent allowance."""\n    if image is None:\n        raise ValueError(\'Block sum verification requires the original input\')\n    a, e = np.asarray(actual), np.asarray(expected)\n    assert a.shape == e.shape and a.dtype == e.dtype\n    assert e.dtype.kind in \'biuf\', \'Default block verification requires real output\'\n    if e.dtype.kind not in \'fc\':\n        np.testing.assert_array_equal(a, e)\n        return 0.\n    from skimage.util import view_as_blocks\n    factors = (2,) * image.ndim\n    padding = [(0, (-size) % 2) for size in image.shape]\n    padded = np.pad(image, padding, mode=\'constant\') if any(p[1] for p in padding) else image\n    blocked = view_as_blocks(padded, factors)\n    bound = error_limits(blocked, e)\n    for mask in (np.isnan, np.isposinf, np.isneginf):\n        np.testing.assert_array_equal(mask(a), mask(e))\n    finite = np.isfinite(e)\n    difference = np.abs(np.asarray(a[finite], dtype=np.float64) - np.asarray(e[finite], dtype=np.float64))\n    assert np.all(difference <= bound[finite]), \'Block sum exceeds the frozen per-block allowance\'\n    zeros = finite & (e == 0)\n    np.testing.assert_array_equal(np.signbit(a[zeros]), np.signbit(e[zeros]))\n    return float(difference.max(initial=0))\n',
            }
            fn, _ = _build_check_fn(srcs[key], fn_name)
        _CHK_CACHE[cache_key] = fn
    return _CHK_CACHE[cache_key]
