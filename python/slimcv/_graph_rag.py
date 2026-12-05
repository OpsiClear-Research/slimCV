"""Native region graph kernels with NetworkX, SciPy and Matplotlib adapters."""

import heapq
import math
import sys
from copy import copy
from functools import wraps
from threading import Lock
from types import FunctionType

import numpy as np

from . import _compat, _core


_rag_lock = Lock()
_integer_node_types = (np.intp, np.int32, np.uint32, np.uint64)
_threshold_types = (int, float, np.float32, np.float64, np.int32, np.int64)
_sigma_types = (bool, *_threshold_types)
_native_label_dtypes = tuple(map(np.dtype, (np.uint8, np.int16, np.uint16, np.int32, np.int64)))
_native_pixel_dtypes = tuple(map(np.dtype, (np.uint8, np.float32, np.float64)))
_graph_scalar_types = (*_integer_node_types, np.float32, np.float64)
_arange_uses_intp = np.dtype(int) == np.dtype(np.intp)


def _fallback(name, *args, **kwargs):
    return _compat.fallback('graph', name, *args, **kwargs)


def _integer_labels(labels, max_ndim=3):
    return (
        type(labels) is np.ndarray and 0 < labels.ndim <= max_ndim
        and 0 < labels.size <= 2**30 and labels.dtype.kind in 'iu'
    )


def _bounded(array):
    try:
        _core.graph_rag_check(array)
    except ValueError:
        return False
    return True


def _native_buffer(array, dtypes, fallback):
    dtype = array.dtype.newbyteorder('=')
    return _buffer(array, dtype if dtype in dtypes else fallback)


def _label_buffer(labels):
    return _native_buffer(labels, _native_label_dtypes, np.int64)


def _buffer(array, dtype):
    return np.require(array, dtype=dtype, requirements=('C', 'A', 'E'))


def _adjacency_labels(labels, connectivity):
    if not _integer_labels(labels) or type(connectivity) not in (int, bool):
        return None
    if not _bounded(labels):
        return None
    if labels.dtype.itemsize == 8 and (
        int(labels.max()) > 2**53 or (labels.dtype.kind == 'i' and int(labels.min()) < -(2**53))
    ):
        return None
    return _label_buffer(labels)


def _label_slots(labels, *, native_scan=False, require_max_plus_one=True):
    """Bound dense tables and preserve NumPy's original max-plus-one behavior."""
    if not _bounded(labels):
        return None
    if (native_scan and labels.dtype.isnative and labels.dtype in _native_label_dtypes
            and labels.flags.c_contiguous and labels.flags.aligned):
        return _core.graph_rag_label_slots(labels, require_max_plus_one) or None
    high = int(labels.max())
    overflow = require_max_plus_one and high == np.iinfo(labels.dtype).max
    if (overflow or high >= max(65536, min(2**20, 4 * labels.size))
            or (labels.dtype.kind == 'i' and labels.min() < 0)):
        return None
    return high + 1


def _label_edges(labels, connectivity):
    return _core.graph_rag_adjacency(labels, max(1, min(connectivity, labels.ndim)))


def _rag_type():
    rag = globals().get('RAG')
    if rag is not None:
        return rag
    import networkx as nx
    from skimage.graph._rag import min_weight

    with _rag_lock:
        rag = globals().get('RAG')
        if rag is not None:
            return rag

        class RAG(nx.Graph):
            """Region adjacency graph with an optional labeled-image initializer."""

            def __init__(self, label_image=None, connectivity=1, data=None, **attr):
                labels = None if label_image is None else _adjacency_labels(label_image, connectivity)
                if label_image is not None and labels is None:
                    graph = _fallback('RAG', label_image, connectivity=connectivity, data=data, **attr)
                    self.__dict__.update(graph.__dict__)
                    return
                super().__init__(data, **attr)
                self.max_id = max(self) if self.number_of_nodes() else 0
                if labels is None:
                    return
                for first, second in _label_edges(labels, connectivity):
                    first, second = np.int_(first), np.int_(second)
                    if not self.has_edge(first, second):
                        self.add_edge(first, second)

            def merge_nodes(
                self, src, dst, weight_func=min_weight, in_place=True,
                extra_arguments=None, extra_keywords=None,
            ):
                neighbors = (set(self.neighbors(src)) | set(self.neighbors(dst))) - {src, dst}
                new = dst
                if not in_place:
                    new = self.next_id()
                    self.add_node(new)
                if extra_arguments is None and extra_keywords is None:
                    for neighbor in neighbors:
                        attrs = weight_func(self, src, dst, neighbor)
                        self.add_edge(neighbor, new, attr_dict=attrs)
                else:
                    if extra_arguments is None:
                        extra_arguments = ()
                    if extra_keywords is None:
                        extra_keywords = {}
                    for neighbor in neighbors:
                        attrs = weight_func(self, src, dst, neighbor, *extra_arguments, **extra_keywords)
                        self.add_edge(neighbor, new, attr_dict=attrs)
                self.nodes[new]['labels'] = self.nodes[src]['labels'] + self.nodes[dst]['labels']
                self.remove_node(src)
                if not in_place:
                    self.remove_node(dst)
                return new

            def add_node(self, n, attr_dict=None, **attr):
                if attr_dict is not None:
                    attr_dict.update(attr)
                    attr = attr_dict
                super().add_node(n, **attr)
                self.max_id = max(n, self.max_id)

            def add_edge(self, u, v, attr_dict=None, **attr):
                if attr_dict is not None:
                    attr_dict.update(attr)
                    attr = attr_dict
                super().add_edge(u, v, **attr)
                self.max_id = max(u, v, self.max_id)

            def copy(self):
                if type(self) is RAG and _plain_graph(self):
                    graph = RAG()
                    graph.graph.update(self.graph)
                    copied = _core.graph_rag_copy_data(self._node, self._adj, _integer_node_types)
                    # Replay the adjacency traversal order of NetworkX.copy,
                    # keeping one shallow attribute dictionary per edge.
                    if copied is None:
                        graph._node = {node: attrs.copy() for node, attrs in self._node.items()}
                        adjacency = {node: {} for node in self._node}
                        for node, neighbors in self._adj.items():
                            target = adjacency[node]
                            for neighbor, attrs in neighbors.items():
                                if neighbor not in target:
                                    target[neighbor] = adjacency[neighbor][node] = attrs.copy()
                        graph._adj = adjacency
                    else:
                        graph._node, graph._adj = copied
                else:
                    graph = super().copy()
                graph.max_id = self.max_id
                return graph

            def fresh_copy(self):
                return RAG()

            def next_id(self):
                return self.max_id + 1

            def _add_node_silent(self, n):
                super().add_node(n)

        RAG.__qualname__ = 'RAG'
        for member in vars(RAG).values():
            if isinstance(member, FunctionType):
                member.__qualname__ = f'RAG.{member.__name__}'
        globals()['RAG'] = RAG
        return RAG


def __getattr__(name):
    if name == 'RAG':
        return _rag_type()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_rag(rag):
    cls = type(rag)
    if cls is globals().get('RAG'):
        return True
    from skimage.graph._rag import RAG as original_rag

    return cls is original_rag


def _plain_graph(graph):
    return (
        type(graph._adj) is dict and type(graph._node) is dict
        and graph.node_dict_factory is dict and graph.node_attr_dict_factory is dict
        and graph.adjlist_outer_dict_factory is dict and graph.adjlist_inner_dict_factory is dict
        and graph.edge_attr_dict_factory is dict and graph.graph_attr_dict_factory is dict
    )


def _require_matplotlib(function):
    @wraps(function)
    def checked(*args, **kwargs):
        from skimage._shared.version_requirements import is_installed

        if not is_installed('matplotlib', '>=3.3'):
            raise ImportError(f'"{function}" in "{__name__}" requires "matplotlib >=3.3"')
        return function(*args, **kwargs)

    return checked


def rag_mean_color(image, labels, connectivity=2, mode='distance', sigma=255.0):
    """Build a region graph weighted by distance or similarity of mean RGB."""
    if not _integer_labels(labels) or type(connectivity) not in (int, bool):
        return _fallback('rag_mean_color', image, labels, connectivity, mode, sigma)
    slots = _label_slots(labels, native_scan=True, require_max_plus_one=False)
    if (
        slots is None or type(image) is not np.ndarray
        or image.shape != labels.shape + (3,)
        or image.dtype.kind not in 'biuf' or image.itemsize > 8
        or type(mode) is not str or type(sigma) not in _sigma_types
        or not _bounded(image)
    ):
        return _fallback('rag_mean_color', image, labels, connectivity, mode, sigma)
    prepared = _label_buffer(labels)
    rgb = _native_buffer(image, _native_pixel_dtypes, np.float64)
    # Exceptional exponent and pixel values use NumPy's scalar warning policy.
    sigma_value = sigma if type(sigma) is int else float(sigma)
    if (mode not in ('distance', 'similarity')
            or mode == 'similarity' and not 0 < sigma_value <= sys.float_info.max):
        return _mean_color_reference_math(image, labels, connectivity, mode, sigma, slots, prepared, rgb)
    data = _core.graph_rag_color_graph(
        prepared, rgb, slots, max(1, min(connectivity, labels.ndim)), mode == 'similarity', sigma,
    )
    if data is None:
        return _mean_color_reference_math(image, labels, connectivity, mode, sigma, slots, prepared, rgb)
    graph = _rag_type()()
    graph._node, graph._adj, graph.max_id = data
    return graph


def _mean_color_reference_math(image, labels, connectivity, mode, sigma, slots, prepared, rgb):
    graph = _rag_type()()
    for first, second in _label_edges(prepared, connectivity):
        graph.add_edge(np.int_(first), np.int_(second))
    if image.dtype.kind == 'f' and (
        not np.isfinite(rgb).all() or np.max(np.abs(rgb)) > 1e280 / labels.size
    ):
        return _fallback('rag_mean_color', image, labels, connectivity, mode, sigma)
    totals = _core.graph_rag_colors(prepared, rgb, slots)
    if len(totals) != len(graph):
        return _fallback('rag_mean_color', image, labels, connectivity, mode, sigma)
    for n, attrs in graph.nodes(data=True):
        count, total = totals[n]
        attrs.update(labels=[n], **{'pixel count': count, 'total color': total,
                                    'mean color': total / count})
    for first, second, attrs in graph.edges(data=True):
        delta = graph._node[first]['mean color'] - graph._node[second]['mean color']
        distance = np.sqrt(delta.dot(delta))
        if mode == 'similarity':
            attrs['weight'] = math.e ** (-(distance**2) / sigma)
        elif mode == 'distance':
            attrs['weight'] = distance
        else:
            raise ValueError(f"The mode '{mode}' is not recognised")
    return graph


def rag_boundary(labels, edge_map, connectivity=2):
    """Build a region graph weighted by average edge map values on boundaries."""
    if (
        not _integer_labels(labels) or type(connectivity) not in (int, bool)
        or type(edge_map) is not np.ndarray or edge_map.shape != labels.shape
        or edge_map.dtype.newbyteorder('=') not in (np.dtype(np.float32), np.dtype(np.float64))
        or not _bounded(edge_map)
    ):
        return _fallback('rag_boundary', labels, edge_map, connectivity)
    slots = _label_slots(labels, native_scan=True)
    if slots is None:
        return _fallback('rag_boundary', labels, edge_map, connectivity)
    values = _native_buffer(edge_map, _native_pixel_dtypes, np.float64)
    prepared = _label_buffer(labels)
    conn = max(1, min(connectivity, labels.ndim))
    # Native summation can use any duplicate order when every partial sum is
    # exactly representable. Otherwise retain the sparse provider's COO order.
    data = _core.graph_rag_boundary_graph(
        prepared, values, conn, labels.itemsize == 8,
    )
    if data is not None:
        nodes, adjacency = data
        if not nodes:
            return _fallback('rag_boundary', labels, edge_map, connectivity)
        graph = _rag_type()()
        graph._node, graph._adj = nodes, adjacency
        return graph
    built = _core.graph_rag_boundary_csr_build(
        prepared, values, conn, labels.itemsize == 8, slots,
    )
    if built is None:
        return _fallback('rag_boundary', labels, edge_map, connectivity)
    indptr, indices, data, extent = built
    try:
        from scipy.sparse._sparsetools import csr_sort_indices
    except ImportError:
        from scipy import sparse

        weights = sparse.csr_array((data, indices, indptr), shape=(extent, extent))
        weights.sort_indices()
        indptr, indices, data = weights.indptr, weights.indices, weights.data
    else:
        csr_sort_indices(extent, indptr, indices, data)
    graph = _rag_type()()
    graph._node, graph._adj = _core.graph_rag_boundary_csr_collapse(
        indptr, indices, data,
    )
    return graph


def central_pixel(graph, nodes=None, shape=None, partition_size=100):
    """Find the pixel with the smallest nonzero total shortest-path length."""
    from scipy import sparse

    def fallback():
        # SciPy's csgraph preparation may rebind sparse index arrays.
        candidate = copy(graph) if type(graph) in (sparse.csr_array, sparse.csr_matrix) else graph
        return _fallback('central_pixel', candidate, nodes, shape, partition_size)

    if (
        type(graph) not in (sparse.csr_array, sparse.csr_matrix)
        or graph.shape[0] != graph.shape[1] or not 2 <= graph.shape[0] <= 10000
        or graph.data.dtype.kind not in 'biuf'
        or graph.data.itemsize > 8
        or not (partition_size is None or type(partition_size) is int and partition_size > 0)
        or graph.indices.dtype.kind != 'i' or graph.indptr.dtype.kind != 'i'
    ):
        return fallback()
    if not all(_bounded(array) for array in (graph.indices, graph.indptr, graph.data)):
        return fallback()
    if (
        graph.indices.size and (graph.indices.min() < 0 or graph.indices.max() >= graph.shape[0])
        or not 0 <= graph.indptr[-1] <= min(2**31 - 1, graph.data.size)
    ):
        return fallback()
    indices = graph.indices.astype(np.int32, copy=False)
    indptr = graph.indptr.astype(np.int32, copy=False)
    totals = _core.graph_rag_central(
        _buffer(indptr, np.int32), _buffer(indices, np.int32),
        _buffer(graph.data, np.float64),
    )
    if not totals.size:
        return fallback()
    index = totals.argmin()
    center = index if nodes is None else nodes[index]
    center = center if shape is None else np.unravel_index(center, shape)
    graph.indices, graph.indptr = indices, indptr
    return center, totals


def cut_threshold(labels, rag, thresh, in_place=True):
    """Remove edges at or above the threshold and identify components."""
    if (
        not _integer_labels(labels, max_ndim=32) or not _is_rag(rag)
        or type(thresh) not in _threshold_types
    ):
        return _fallback('cut_threshold', labels, rag, thresh, in_place)
    slots = _label_slots(labels, native_scan=True)
    if slots is None:
        return _fallback('cut_threshold', labels, rag, thresh, in_place)
    if (not in_place and _plain_graph(rag)
            and 'copy' not in vars(rag) and 'remove_edges_from' not in vars(rag)):
        working = rag
        result = _core.graph_rag_apply_threshold(working._adj, working._node, thresh, slots, False)
        if result is None:
            return _fallback('cut_threshold', labels, rag, thresh, in_place)
        _, assignments = result
    else:
        working = rag if in_place else rag.copy()
        if type(working._adj) is not dict:
            return _fallback('cut_threshold', labels, rag, thresh, in_place)
        dense = (
            _plain_graph(working) and 'remove_edges_from' not in vars(working)
        )
        if dense:
            result = _core.graph_rag_apply_threshold(working._adj, working._node, thresh, slots, True)
        else:
            result = _core.graph_rag_threshold(
                working._adj, {}, thresh, _integer_node_types, _graph_scalar_types, 0,
            )
        if result is None:
            return _fallback('cut_threshold', labels, rag, thresh, in_place)
        removed, assignments = result
        if removed:
            working.remove_edges_from(removed)
        elif in_place and dense:
            cache = vars(working).get('_cache')
            if cache is not None:
                cache.clear()
    if type(assignments) is np.ndarray:
        if assignments.size and int(assignments.max()) > np.iinfo(labels.dtype).max:
            np.empty(1, dtype=labels.dtype)[0] = int(assignments.max())
        if labels.dtype.metadata is None:
            mapping = assignments.astype(labels.dtype, copy=False)
        else:
            mapping = np.empty(slots, dtype=labels.dtype)
            mapping[:] = assignments
        return _core.graph_rag_gather(_label_buffer(labels), mapping)
    mapping = np.arange(slots, dtype=labels.dtype)
    # Assign in component order, including graphs with overlapping label lists.
    for node, component in assignments:
        for label in working.nodes[node]['labels']:
            mapping[label] = component
    return _core.graph_rag_gather(_label_buffer(labels), mapping)


def _import_ncut_tools():
    from scipy import sparse
    from scipy.sparse import linalg
    from skimage._shared.compat import SCIPY_GE_1_17_0_DEV0
    from skimage.graph._ncut_cy import argmin2

    return sparse, linalg, SCIPY_GE_1_17_0_DEV0, argmin2


def _normalized_eigenvector(laplacian, size, rng, tools=None, start=None):
    _, linalg, scipy_ge_1_17, argmin2 = _import_ncut_tools() if tools is None else tools
    if start is None:
        start = rng.random(size)
    kwargs = {'rng': rng} if scipy_ge_1_17 else {}
    values, vectors = linalg.eigsh(laplacian, which='SM', v0=start, k=min(100, size - 2), **kwargs)
    return _buffer(np.real(vectors)[:, argmin2(np.real(values))], np.float64)


def _normalized_relabel(rag, thresh, num_cuts, rng):
    import networkx as nx

    tools = _import_ncut_tools()
    sparse = tools[0]

    def step(sub):
        weights = nx.to_scipy_sparse_array(sub, format='csc')
        degree = sparse.dia_array((weights.sum(axis=0), 0), shape=weights.shape).tocsc()
        size = len(sub)
        if size > 2 and (degree != weights).nnz:
            scaling = degree.copy()
            scaling.data = np.reciprocal(np.sqrt(scaling.data, out=scaling.data), out=scaling.data)
            laplacian = scaling @ (degree - weights) @ scaling
            vector = _normalized_eigenvector(laplacian, size, rng, tools)
            mask, cost = _core.graph_rag_spectral(
                vector, _buffer(degree.data, np.float64),
                _buffer(weights.indptr, np.int32), _buffer(weights.indices, np.int32),
                _buffer(weights.data, np.float64), num_cuts,
            )
            if cost < thresh:
                left, right = [], []
                for node, selected in zip(sub, mask):
                    (left if selected else right).append(node)
                for group in (left, right):
                    step(sub.subgraph(group))
                return
        label = sub.nodes[min(sub)]['labels'][0]
        for _, attrs in sub.nodes(data=True):
            attrs['ncut label'] = label

    step(rag)


def _assign_ncut_labels(mapping, old_labels, ncut_label, slots):
    if (type(old_labels) is list and len(old_labels) == 1
            and type(label := old_labels[0]) in (int, np.intp, np.int32)
            and 0 <= label < slots):
        mapping[label] = ncut_label
    else:
        mapping[old_labels] = ncut_label


_ncut_tools_cache = [None]


def _eigsh_vector(lap_data, lap_indices, lap_offsets, size, rng, start):
    tools = _ncut_tools_cache[0]
    if tools is None:
        tools = _ncut_tools_cache[0] = _import_ncut_tools()
    sparse = tools[0]
    matrix = sparse.csc_array((lap_data, lap_indices, lap_offsets), shape=(size, size))
    return _normalized_eigenvector(matrix, size, rng, tools, start=start)


def cut_normalized(labels, rag, thresh=0.001, num_cuts=10, in_place=True, max_edge=1.0, *, rng=None):
    """Recursively label regions using cuts of the normalized Laplacian."""
    if (
        not _integer_labels(labels, max_ndim=32) or not _is_rag(rag) or not rag
        or type(num_cuts) is not int or not 0 <= num_cuts <= 10000
        or type(max_edge) not in (int, float) or not 0 < max_edge <= 1e100
    ):
        return _fallback('cut_normalized', labels, rag, thresh, num_cuts, in_place, max_edge, rng=rng)
    slots = _label_slots(labels, native_scan=True)
    if slots is None:
        return _fallback('cut_normalized', labels, rag, thresh, num_cuts, in_place, max_edge, rng=rng)
    if (
        type(max_edge) is float and type(thresh) in _threshold_types
        and _plain_graph(rag)
        and not {'copy', 'add_edge', 'subgraph'}.intersection(vars(rag))
    ):
        generator = np.random.default_rng(rng)
        mapping = np.zeros(slots, dtype=labels.dtype)
        if _core.graph_rag_cut_normalized(
            rag, thresh, num_cuts, bool(in_place), max_edge, generator, mapping, _eigsh_vector,
        ):
            return _core.graph_rag_gather(_label_buffer(labels), mapping)
    if (any(
        type(attrs.get('weight', 1.0)) not in (float, int, np.float64, np.float32, np.int32, np.int64)
        or not 0 <= attrs.get('weight', 1.0) <= 1e100
        for _, _, attrs in rag.edges(data=True)
    ) or rag.number_of_edges() + len(rag) >= 2**30):
        return _fallback('cut_normalized', labels, rag, thresh, num_cuts, in_place, max_edge, rng=rng)
    generator = np.random.default_rng(rng)
    mapping = np.zeros(slots, dtype=labels.dtype)
    if not in_place:
        rag = rag.copy()
    for node in rag:
        rag.add_edge(node, node, weight=max_edge)
    _normalized_relabel(rag, thresh, num_cuts, generator)
    for _, attrs in rag.nodes(data=True):
        _assign_ncut_labels(mapping, attrs['labels'], attrs['ncut label'], slots)
    return _core.graph_rag_gather(_label_buffer(labels), mapping)


def merge_hierarchical(labels, rag, thresh, rag_copy, in_place_merge, merge_func, weight_func):
    """Merge neighboring regions in weight order using caller-supplied callbacks."""
    if not _integer_labels(labels, max_ndim=32) or not _is_rag(rag):
        return _fallback('merge_hierarchical', labels, rag, thresh, rag_copy, in_place_merge,
                         merge_func, weight_func)
    slots = _label_slots(labels, native_scan=True)
    if slots is None:
        return _fallback('merge_hierarchical', labels, rag, thresh, rag_copy, in_place_merge,
                         merge_func, weight_func)
    if rag_copy:
        rag = rag.copy()
    from networkx.classes.coreviews import AdjacencyView, AtlasView
    from networkx.classes.reportviews import NodeView

    native = False
    if _plain_graph(rag) and type(thresh) in _threshold_types and type(in_place_merge) is bool:
        from skimage.graph._rag import min_weight

        native = _core.graph_rag_merge_hierarchical(
            rag, thresh, in_place_merge, merge_func, weight_func, min_weight, AtlasView, heapq.heapify,
            NodeView, AdjacencyView, bool(rag_copy),
        )
    if not native:
        _merge_heap(rag, thresh, in_place_merge, merge_func, weight_func)
    nodes = rag.nodes
    if _arange_uses_intp and type(nodes) is NodeView and type(nodes._nodes) is dict:
        mapping = _core.graph_rag_merge_mapping(nodes._nodes, slots, _integer_node_types)
        if mapping is not None:
            return _core.graph_rag_gather(_label_buffer(labels), mapping)
    mapping = np.arange(slots)
    for index, (_, attrs) in enumerate(nodes(data=True)):
        for label in attrs['labels']:
            mapping[label] = index
    return _core.graph_rag_gather(_label_buffer(labels), mapping)


def _merge_heap(rag, thresh, in_place, merge_func, weight_func):
    push, pop = heapq.heappush, heapq.heappop
    heap = []
    for first, second, attrs in rag.edges(data=True):
        item = [attrs['weight'], first, second, True]
        push(heap, item)
        attrs['heap item'] = item
    while heap and heap[0][0] < thresh:
        _, src, dst, valid = pop(heap)
        if not valid:
            continue
        for node in (src, dst):
            for attrs in rag.adj[node].values():
                attrs['heap item'][3] = False
        if not in_place:
            new = rag.next_id()
            rag._add_node_silent(new)
            rag.nodes[new].update(rag.nodes[dst])
            for neighbor in rag.neighbors(dst):
                rag.add_edge(neighbor, new, {'weight': rag[dst][neighbor]['weight']})
            rag.remove_node(dst)
            dst = new
        merge_func(rag, src, dst)
        merged = rag.merge_nodes(src, dst, weight_func)
        for neighbor, attrs in rag.adj[merged].items():
            if 'heap item' in attrs:
                attrs['heap item'][3] = False
            item = [attrs['weight'], merged, neighbor, True]
            attrs['heap item'] = item
            push(heap, item)


@_require_matplotlib
def show_rag(
    labels, rag, image, border_color='black', edge_width=1.5, edge_cmap='magma',
    img_cmap='bone', in_place=True, ax=None,
):
    """Draw region centroids and weighted edges over an image."""
    if (
        not _integer_labels(labels, max_ndim=2) or labels.ndim != 2
        or not _is_rag(rag) or type(image) is not np.ndarray
        or image.ndim != 3 or image.shape[:2] != labels.shape
        or image.shape[2] not in ((3, 4) if img_cmap is None else (3,))
        or image.dtype.kind not in 'biuf' or image.itemsize > 8
    ):
        return _fallback('show_rag', labels, rag, image, border_color, edge_width, edge_cmap,
                         img_cmap, in_place, ax)
    slots = _label_slots(labels, native_scan=True)
    if slots is None or len(rag) >= 2**31 - 1 or labels.size * max(labels.shape) > 2**53:
        return _fallback('show_rag', labels, rag, image, border_color, edge_width, edge_cmap,
                         img_cmap, in_place, ax)
    from matplotlib import colors, pyplot as plt
    from matplotlib.collections import LineCollection
    from skimage import color as _sk_color
    from . import segmentation

    if not _bounded(image):
        return _fallback('show_rag', labels, rag, image, border_color, edge_width, edge_cmap,
                         img_cmap, in_place, ax)
    if not in_place:
        rag = rag.copy()
    if ax is None:
        _, ax = plt.subplots()
    if img_cmap is None:
        out = image[:, :, :3]
    else:
        out = plt.get_cmap(img_cmap)(_sk_color.rgb2gray(image))[:, :, :3]
    edge_cmap = plt.get_cmap(edge_cmap)
    mapping = np.arange(slots, dtype=np.int64)
    for index, (_, attrs) in enumerate(rag.nodes(data=True), 1):
        for label in attrs['labels']:
            mapping[label] = index
    regions, centers = _core.graph_rag_mapped_centroids(
        _label_buffer(labels), mapping, max(slots, len(rag) + 1), border_color is not None,
    )
    for (_, attrs), center in zip(rag.nodes(data=True), centers):
        attrs['centroid'] = center
    if border_color is not None:
        out = segmentation.mark_boundaries(out, regions.astype(np.int32, copy=False),
                                           color=colors.to_rgb(border_color))
    ax.imshow(out)
    lines, weights = [], []
    for first, second, attrs in rag.edges(data=True):
        lines.append([rag.nodes[first]['centroid'][::-1], rag.nodes[second]['centroid'][::-1]])
        weights.append(attrs['weight'])
    collection = LineCollection(lines, linewidths=edge_width, cmap=edge_cmap)
    collection.set_array(np.array(weights))
    ax.add_collection(collection)
    return collection
