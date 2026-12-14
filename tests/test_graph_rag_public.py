"""Differential graph contracts for the family wrappers and native binding."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from slimcv import _core, graph as native


@pytest.fixture
def original():
    pytest.importorskip("networkx")
    return pytest.importorskip("skimage.graph")


def assert_graph(actual, expected):
    assert list(actual) == list(expected)
    assert list(actual.edges) == list(expected.edges)
    assert [type(node) for node in actual] == [type(node) for node in expected]
    assert actual.max_id == expected.max_id
    for left, right in [(actual.graph, expected.graph), *(
        (actual.nodes[i], expected.nodes[i]) for i in actual
    ), *((actual.edges[i], expected.edges[i]) for i in actual.edges)]:
        assert left.keys() == right.keys()
        for key in left:
            assert type(left[key]) is type(right[key])
            assert_array_equal(left[key], right[key])


def block_image():
    labels = np.arange(12, dtype=np.int16).reshape(3, 4).repeat(3, 0).repeat(4, 1)
    image = np.random.default_rng(12).integers(0, 255, (*labels.shape, 3), dtype=np.uint8)
    return labels, image


def test_native_graph_mutation():
    g = native.RAG(note="test")
    g.add_edge(0, 1, weight=2)
    g.add_edge(1, 2, weight=3)
    for node in g:
        g.nodes[node]["labels"] = [node]
    copied = g.copy()
    copied.edges[0, 1]["weight"] = 5
    assert g[1][0]["weight"] == 2
    assert list(g.neighbors(1)) == [0, 2]
    assert g.merge_nodes(0, 1) == 1
    assert g.nodes[1]["labels"] == [0, 1]
    assert list(g.edges(data=True)) == [(1, 2, {"weight": 3})]
    assert copied.number_of_nodes() == 3 and g.graph == {"note": "test"}
    copied.add_nodes_from([(3, {"labels": [3]})])
    copied.add_weighted_edges_from([(2, 3, .5)])
    assert copied.degree[2] == 2
    assert copied.degree(2, weight="weight") == 3.5
    assert copied.number_of_edges(2, 3) == 1
    assert copied.size(weight="weight") == 8.5
    copied.remove_nodes_from([2, 9])
    assert not copied.has_edge(2, 3) and copied.has_node(3)
    assert list(native.RAG(data=copied).edges) == list(copied.edges)


@pytest.mark.parametrize('shape', [(14,), (6, 9), (4, 6, 7)])
@pytest.mark.parametrize('connectivity', [1, 2, 9])
def test_construction_order(original, shape, connectivity):
    labels = np.random.default_rng(17).integers(-3, 8, shape).astype('>i4')[::-1]
    a = native.RAG(labels, connectivity, data=[(12, 13)], note='graph')
    b = original.RAG(labels, connectivity, data=[(12, 13)], note='graph')
    assert_graph(a, b)
    attrs = {'x': 12}
    a.add_node(29, attrs, x=5)
    b.add_node(29, {'x': 12}, x=5)
    assert attrs == {'x': 5}
    a.add_edge(29, 12, {'weight': 3}, color='red')
    b.add_edge(29, 12, {'weight': 3}, color='red')
    a._add_node_silent(50)
    b._add_node_silent(50)
    assert_graph(a.copy(), b.copy())
    assert a.next_id() == b.next_id() == 30
    assert type(a.fresh_copy()) is native.RAG
    assert_graph(a.fresh_copy(), b.fresh_copy())


@pytest.mark.parametrize('in_place', [False, True])
def test_merge_nodes_callback_contract(original, in_place):
    labels, image = block_image()
    a, b = (mod.rag_mean_color(image, labels) for mod in (native, original))

    from skimage.graph._rag import min_weight

    def merge(graph):
        observations = []

        def weight(g, src, dst, neighbor, increment, *, tag):
            observations.append((g is graph, src, dst, neighbor, tag))
            return {'weight': min_weight(g, src, dst, neighbor)['weight'] + increment}

        node = graph.merge_nodes(0, 1, weight, in_place, [3], {'tag': 'call'})
        return node, observations

    assert merge(a) == merge(b)
    assert_graph(a, b)


@pytest.mark.parametrize('mode', ['distance', 'similarity'])
@pytest.mark.parametrize('dtype', [np.dtype('>u2'), np.dtype('i2', metadata={'tag': 'labels'})])
def test_rag_mean_color(original, mode, dtype):
    labels, image = block_image()
    labels = labels.astype(dtype)[:, ::-1]
    image = image[:, ::-1].astype(np.float32) / 11
    assert_graph(native.rag_mean_color(image, labels, mode=mode),
                 original.rag_mean_color(image, labels, mode=mode))


@pytest.mark.parametrize('dtype', ['f4', 'f8', '>f4', np.dtype('f8', metadata={'tag': 'values'})])
def test_rag_boundary(original, dtype):
    labels, image = block_image()
    values = (image[..., 0] / 32).astype(dtype)
    assert_graph(native.rag_boundary(labels, values), original.rag_boundary(labels, values))


@pytest.mark.parametrize('shape,connectivity', [((41, 31), 1), ((41, 31), 2), ((7, 8, 9), 3)])
@pytest.mark.parametrize('dtype', ['f4', 'f8', '>f4'])
def test_rag_boundary_sparse_duplicate_reduction(original, dtype, shape, connectivity):
    rng = np.random.default_rng(66)
    labels = rng.integers(0, 7, shape)
    values = rng.random(labels.shape).astype(dtype)
    assert_graph(native.rag_boundary(labels, values, connectivity),
                 original.rag_boundary(labels, values, connectivity))


@pytest.mark.parametrize('shape,position', [((16,), 8), ((5, 65), (2, 10))])
@pytest.mark.parametrize('label,error', [
    (-1, 'RAG label cannot be negative'),
    (1 << 28, None),
    ((1 << 32) + 7, None),
    (np.iinfo(np.int64).max, 'RAG label exceeds CSR extent bound'),
])
def test_boundary_csr_signed_label_bounds(shape, position, label, error):
    labels = np.zeros(shape, dtype=np.int64)
    labels[position] = label
    values = np.ones(shape)
    build_csr = _core.graph_rag_boundary_csr_build
    if error is None:
        assert build_csr(labels, values, 1, True, 0) is None
    else:
        with pytest.raises(ValueError, match=error):
            build_csr(labels, values, 1, True, 0)


def test_boundary_limit_rejected():
    labels = np.array([[0, 255]], dtype=np.uint8)
    with pytest.raises(NotImplementedError, match="label range"):
        native.rag_boundary(labels, np.ones(labels.shape))


@pytest.mark.parametrize('constructor', ["csr_array", "csr_matrix"])
@pytest.mark.parametrize('weighted', [False, True])
def test_central_pixel(original, constructor, weighted):
    constructor = getattr(pytest.importorskip("scipy.sparse"), constructor)
    matrix = np.zeros((15, 15), dtype=np.float32)
    for i in range(14):
        matrix[i, i + 1] = i % 4 + 1 if weighted else 1
    matrix[8, 2] = 3 if weighted else 1
    a, b = constructor(matrix), constructor(matrix)
    a.indices, a.indptr = a.indices.astype(np.int64), a.indptr.astype(np.int64)
    b.indices, b.indptr = b.indices.astype(np.int64), b.indptr.astype(np.int64)
    kwargs = dict(nodes=np.arange(15)[::-1], shape=(3, 5), partition_size=3)
    result, expected = native.central_pixel(a, **kwargs), original.central_pixel(b, **kwargs)
    assert result[0] == expected[0]
    assert_array_equal(result[1], expected[1])
    assert a.indices.dtype == np.int64 and a.indptr.dtype == np.int64


@pytest.mark.parametrize('workers', [1, 4])
def test_central_pixel_repeated_frontiers(workers):
    sparse = pytest.importorskip("scipy.sparse")
    previous = _core.get_num_threads()
    try:
        _core.set_num_threads(workers)
    except ValueError as exc:
        assert workers == 4 and "OpenMP" in str(exc)
        return
    try:
        # Cross both batch widths, a one-source tail, and the retention limit.
        for size, dtype, index in [(1025, 'f4', 'i4'), (63, 'i2', 'i8'),
                                   (8193, 'f8', 'i4'), (32769, 'f4', 'i8'),
                                   (1025, 'f8', 'i8')]:
            graph = sparse.csr_array((np.ones(size, dtype), np.zeros(size, index),
                                      np.arange(size + 1, dtype=index)), shape=(size, size))
            # A star with one extra link between leaves: every other leaf is
            # two steps away. Mutate the same CSR buffers between searches.
            for hub, other, unit in [(0, 2, 1), (size - 1, 3, 1), (size - 1, 3, 5)]:
                graph.indices.fill(hub)
                graph.indices[hub] = 1
                graph.indices[1] = other
                graph.data.fill(unit)
                expected = np.full(size, 2 * size - 3, dtype=np.float64)
                expected[hub] = size - 1
                expected[[1, other]] -= 1
                center, totals = native.central_pixel(graph)
                assert center == hub
                assert_array_equal(totals, expected * unit)
    finally:
        _core.set_num_threads(previous)


@pytest.mark.parametrize('in_place', [False, True])
def test_cut_threshold(original, in_place):
    labels, image = block_image()
    labels = labels.astype(np.dtype('u2', metadata={'tag': 1}))
    a, b = (mod.rag_mean_color(image, labels) for mod in (native, original))
    result = native.cut_threshold(labels, a, 28, in_place)
    expected = original.cut_threshold(labels, b, 28, in_place)
    assert result.dtype.metadata == expected.dtype.metadata
    assert_array_equal(result, expected)
    assert_graph(a, b)


@pytest.mark.parametrize('in_place', [False, True])
@pytest.mark.parametrize('num_cuts', [0, 10, 61])
def test_cut_normalized(original, in_place, num_cuts):
    labels, image = block_image()
    a, b = (mod.rag_mean_color(image, labels, mode='similarity') for mod in (native, original))
    ra, rb = np.random.default_rng(21), np.random.default_rng(21)
    result = native.cut_normalized(labels, a, 0.45, num_cuts, in_place, rng=ra)
    expected = original.cut_normalized(labels, b, 0.45, num_cuts, in_place, rng=rb)
    assert_array_equal(result, expected)
    assert ra.bit_generator.state == rb.bit_generator.state
    assert_graph(a, b)


def test_spectral_score_uses_reference_reduction_order(original):
    from skimage.graph._graph_cut import get_min_ncut
    from skimage.graph._ncut import DW_matrices

    rng = np.random.default_rng(132)
    labels = np.arange(144).reshape(12, 12)
    graph = native.rag_mean_color(rng.random((*labels.shape, 3)), labels, mode='similarity')
    graph.add_weighted_edges_from((i, i, 1.0) for i in graph)
    reference_graph = original.RAG()
    reference_graph.add_nodes_from(graph.nodes(data=True))
    reference_graph.add_edges_from(graph.edges(data=True))
    degree, weights = DW_matrices(reference_graph)
    vector = rng.normal(size=len(graph))
    mask, score = _core.graph_rag_spectral(
        vector, degree.data, weights.indptr.astype(np.int32), weights.indices.astype(np.int32),
        weights.data, 47,
    )
    expected_mask, expected_score = get_min_ncut(vector, degree, weights, 47)
    assert_array_equal(mask, expected_mask)
    assert score == expected_score


@pytest.mark.parametrize('in_place_merge', [False, True])
@pytest.mark.parametrize('rag_copy', [False, True])
def test_merge_hierarchical(original, in_place_merge, rag_copy):
    labels, image = block_image()
    a, b = (mod.rag_mean_color(image, labels) for mod in (native, original))

    from skimage.graph._rag import min_weight

    def run(mod, graph):
        calls = []

        def merge(g, src, dst):
            calls.append(('merge', src, dst))
            g.nodes[dst]['pixel count'] += g.nodes[src]['pixel count']

        def weight(g, src, dst, neighbor):
            calls.append(('weight', src, dst, neighbor))
            return min_weight(g, src, dst, neighbor)

        result = mod.merge_hierarchical(labels, graph, 24, rag_copy, in_place_merge, merge, weight)
        return result, calls

    actual, calls = run(native, a)
    expected, reference_calls = run(original, b)
    assert calls and calls == reference_calls
    assert_array_equal(actual, expected)
    assert_graph(a, b)


def test_standalone_graph_cuts_and_distances():
    labels = np.array([[0, 0, 1, 1, 2, 2]], np.int32)
    rgb = np.repeat((labels / 2)[..., None], 3, axis=-1)
    rag = native.rag_mean_color(rgb, labels)
    assert list(rag.edges) == [(0, 1), (1, 2)]
    before = list(rag.edges)
    cut = native.cut_threshold(labels, rag, 2, in_place=False)
    np.testing.assert_array_equal(cut, np.zeros_like(labels))
    assert list(rag.edges) == before
    boundary = native.rag_boundary(labels, np.full(labels.shape, .25))
    assert all(data['weight'] == .25 for _, _, data in boundary.edges(data=True))
    graph, _ = native.pixel_graph(np.array([[.1, .3, .8]]))
    center, totals = native.central_pixel(graph)
    assert center == 1
    np.testing.assert_allclose(totals, [.9, .7, 1.2])
