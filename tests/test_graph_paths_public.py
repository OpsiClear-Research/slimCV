"""Public parity for the lattice paths and CSR graph family."""

import inspect
import pickle
import subprocess
import sys
import warnings

import numpy as np
import pytest
from slimcv import _core, graph


CLASSES = ("MCP", "MCP_Connect", "MCP_Flexible", "MCP_Geometric")
CALLABLES = ("route_through_array", "shortest_path", "pixel_graph")


@pytest.fixture
def api():
    assert graph is _core.graph
    return graph


def assert_arrays(left, right):
    np.testing.assert_array_equal(left, right)
    assert left.dtype == right.dtype
    assert left.dtype.metadata == right.dtype.metadata
    assert left.strides == right.strides


@pytest.mark.parametrize("name", (*CLASSES, *CALLABLES))
def test_signatures_and_hierarchy(api, name):
    member = getattr(api, name)
    assert member.__module__ == "slimcv._core.graph"
    if name in CLASSES:
        assert issubclass(member, api.MCP)
    else:
        original = pytest.importorskip("skimage.graph")
        assert all(key in member.__doc__.splitlines()[0]
                   for key in inspect.signature(getattr(original, name)).parameters)


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("shape", [(13,), (43, 37), (4, 7, 5)])
@pytest.mark.parametrize("fully_connected", [True, False])
def test_mcp_ties_barriers_and_reuse(api, name, shape, fully_connected):
    original = pytest.importorskip("skimage.graph")
    values = np.random.default_rng(913).integers(0, 10, size=shape).astype(float)
    values.flat[1:4] = [-4, np.inf, 0]
    starts = [tuple(0 for _ in shape), tuple(-1 for _ in shape)]
    goal = tuple(n // 2 for n in shape)
    options = dict(fully_connected=fully_connected, sampling=[0.7 + i for i in range(len(shape))])
    stock = getattr(original, name)(values, **options)
    native = getattr(api, name)(values, **options)
    np.testing.assert_array_equal(np.asarray(stock.offsets), np.asarray(native.offsets))
    for solver in (stock, native):
        with pytest.raises(Exception, match="find_costs"):
            solver.traceback(goal)
    initial_stock = stock.find_costs(starts, [goal])
    initial_native = native.find_costs(starts, [goal])
    for left, right in zip(initial_stock, initial_native):
        assert_arrays(left, right)
    if np.isfinite(initial_stock[0][goal]):
        assert native.traceback(goal) == stock.traceback(goal)
    else:
        with pytest.raises(ValueError, match="no minimum-cost path"):
            native.traceback(goal)
    changed_stock = stock.find_costs(starts[:1], [goal], False, 0.5, max_step_cost=4)
    changed_native = native.find_costs(starts[:1], [goal], False, 0.5, max_step_cost=4)
    for prior, left, right in zip(initial_native, changed_stock, changed_native):
        assert np.shares_memory(prior, right)
        assert_arrays(left, right)
    for solver in (stock, native):
        solver._reset()
        with pytest.raises(Exception, match="find_costs"):
            solver.traceback(goal)


@pytest.mark.parametrize("dtype", [np.longlong, np.intp, np.uintp, ">f8", np.float32,
                                 np.dtype(np.float64, metadata={"unit": "cost"})])
def test_input_dtype_aliases_and_metadata(api, dtype):
    original = pytest.importorskip("skimage.graph")
    values = np.array([[3, 1, 5, 7], [2, 3, 8, 2], [8, 9, 3, 2]], dtype=dtype)
    for layout in (values, np.asfortranarray(values), values[::-1, ::-1]):
        left = original.MCP(layout).find_costs([(0, 0)])
        right = api.MCP(layout).find_costs([(0, 0)])
        for expected, actual in zip(left, right):
            assert_arrays(expected, actual)
        assert original.route_through_array(layout, (0, 0), (-1, -1)) == api.route_through_array(
            layout, (0, 0), (-1, -1)
        )
        assert_arrays(original.shortest_path(layout)[0], api.shortest_path(layout)[0])


def test_cost_storage_alias(api):
    original = pytest.importorskip("skimage.graph")
    costs = np.ones((5, 7), order="F")
    left = original.MCP(costs)
    right = api.MCP(costs)
    costs[0, 0] = 20
    for a, b in zip(left.find_costs([(0, 0)]), right.find_costs([(0, 0)])):
        assert_arrays(a, b)


def test_custom_offsets_and_callbacks(api):
    original = pytest.importorskip("skimage.graph")
    costs = np.arange(30, dtype=float).reshape(5, 6) % 4
    offsets = [(2, 0), (-2, 0), (0, 1), (0, -1)]
    results = []
    for graph in (original, api):
        events = []

        class Flexible(graph.MCP_Flexible):
            def goal_reached(self, index, cumcost):
                events.append(("goal", index, cumcost))
                return 1 if index == 2 else 0

            def travel_cost(self, old_cost, new_cost, offset_length):
                return (old_cost + new_cost) * offset_length

            def examine_neighbor(self, index, new_index, offset_length):
                events.append(("frozen", index, new_index, offset_length))

            def update_node(self, index, new_index, offset_length):
                events.append(("update", index, new_index, offset_length))

        class Connect(graph.MCP_Connect):
            def create_connection(self, id1, id2, tb1, tb2, cost1, cost2):
                events.append(("contact", id1, id2, tb1, tb2, cost1, cost2, type(tb1[0]), type(tb2[0])))

        vals = [cls(costs, offsets=offsets, sampling=(2, 0.5)).find_costs([(0, 0), (4, 5)])
                for cls in (Flexible, Connect)]
        assert {event[0] for event in events} == {"goal", "frozen", "update", "contact"}
        results.append((events, vals))
    assert results[0][0] == results[1][0]
    for left, right in zip(results[0][1], results[1][1]):
        for a, b in zip(left, right):
            assert_arrays(a, b)


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("reach", [0, 1, 2])
@pytest.mark.parametrize("indexlist", [True, False])
def test_shortest_path(api, axis, reach, indexlist):
    original = pytest.importorskip("skimage.graph")
    values = np.random.default_rng(16).integers(0, 20, size=(11, 7, 8))
    left, left_cost = original.shortest_path(values, reach, axis, indexlist)
    right, right_cost = api.shortest_path(values, reach, axis, indexlist)
    assert type(left) is type(right)
    assert type(left_cost) is type(right_cost)
    if indexlist:
        assert left == right
    else:
        assert_arrays(left, right)
    assert left_cost == right_cost


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int8, np.float16, np.float64])
@pytest.mark.parametrize("sparse_type", ["array", "matrix"])
@pytest.mark.parametrize("masked", [False, True])
def test_pixel_graph(api, dtype, sparse_type, masked):
    original = pytest.importorskip("skimage.graph")
    values = np.random.default_rng(26).integers(0, 255, size=(10, 5, 3)).astype(dtype)
    values[::2, ::2, ::2] = 0
    mask = values[::1] != 0 if masked else None
    options = dict(mask=mask, sparse_type=sparse_type, spacing=(0.5, 0.9, 2.3), connectivity=2)
    left, left_nodes = original.pixel_graph(values, **options)
    right, right_nodes = api.pixel_graph(values, **options)
    assert type(left).__name__ == type(right).__name__
    assert left.shape == right.shape
    assert_arrays(left_nodes, right_nodes)
    for member in ("data", "indptr", "indices"):
        assert_arrays(getattr(left, member), getattr(right, member))
    assert right.has_sorted_indices and right.has_canonical_format


def test_deprecation_boundaries(api):
    original = pytest.importorskip("skimage.graph")
    stock = original.MCP(np.ones((5, 7)))
    native = api.MCP(np.ones((5, 7)))
    for cls in (stock, native):
        with pytest.warns(FutureWarning, match="max_cost"):
            result = cls.find_costs([(0, 0)], max_cost=0.5)
        assert np.sum(np.isfinite(result[0])) == 1
        with pytest.warns(FutureWarning, match="max_cost"):
            with pytest.raises(ValueError, match="Both deprecated parameter"):
                cls.find_costs([(0, 0)], max_cost=0.5, max_step_cost=2)


def test_mcp_deprecations_without_scikit_image():
    script = """
import importlib.abc
import inspect
import sys
import warnings

class NoScikitImage(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'skimage':
            raise ModuleNotFoundError('scikit-image is unavailable', name=fullname)

sys.meta_path.insert(0, NoScikitImage())

import numpy as np
from slimcv.graph import MCP

starts = [(0, 0)]
cost_warning = (
    'Parameter `max_cost` is deprecated since version 0.26 and will be removed in 0.28 '
    '(or later). To avoid this warning, please use the parameter `max_step_cost` instead. '
    'For more details, see the documentation of `MCP.find_costs`.'
)
cumulative_warning = (
    'Parameter `max_cumulative_cost` is deprecated since version 0.26 and will be removed '
    'in 0.28 (or later). To avoid this warning, please do not use the parameter '
    '`max_cumulative_cost`. For more details, see the documentation of `MCP.find_costs`.'
)
conflict = (
    'Both deprecated parameter `max_cost` and new parameter `max_step_cost` are used. '
    'Use only the latter to avoid conflicting values.'
)

def check(args, kwargs, expected, messages):
    solver = MCP([[1, 10, 1]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        call_line = inspect.currentframe().f_lineno + 2
        try:
            costs, traceback = solver.find_costs(starts, *args, **kwargs)
        except ValueError as error:
            assert expected is None and str(error) == conflict, str(error)
        else:
            assert expected is not None
            np.testing.assert_array_equal(costs, [expected])
            if expected[1] == np.inf:
                np.testing.assert_array_equal(traceback, [[-1, -2, -2]])
    assert [str(w.message) for w in caught] == messages
    assert all(w.category is FutureWarning and w.filename == '<string>'
               and w.lineno == call_line for w in caught)

unlimited = [1, 11, 12]
limited = [1, np.inf, np.inf]
check((), {}, unlimited, [])
check((), {'max_step_cost': 2}, limited, [])
check((), {'max_cost': 2}, limited, [cost_warning])
check((), {'max_cost': None}, unlimited, [cost_warning])
check((), {'max_cumulative_cost': 2}, unlimited, [cumulative_warning])
check((None, True, 1.0, 2, 2), {}, limited, [cumulative_warning, cost_warning])
check((), {'max_cumulative_cost': 2, 'max_cost': 2, 'max_step_cost': None},
      None, [cumulative_warning, cost_warning])
assert 'skimage' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_unsupported_graph_and_pickle(api):
    image = np.arange(9).reshape(3, 3)
    with pytest.raises(ValueError, match="sparse_type"):
        api.pixel_graph(image, sparse_type="invalid")
    with pytest.raises(NotImplementedError, match="lattice"):
        api.MCP(np.ones((1,) * 10))
    with pytest.raises(TypeError):
        pickle.dumps(api.MCP(image))


@pytest.mark.parametrize("spacing", [None, (1.5, 0.5), (0.0, 1.5), np.array([2, 3])])
def test_edge_callback_order(api, spacing):
    original = pytest.importorskip("skimage.graph")
    values = np.arange(12, dtype=np.intp).reshape(3, 4)
    results = []
    for graph in (original, api):
        observed = []

        def edges(left, right, distance):
            observed.append((left.copy(), right.copy(), distance.copy()))
            return left - right

        csr, nodes = graph.pixel_graph(values, edge_function=edges, connectivity=2, spacing=spacing)
        assert len(observed) == 1
        results.append((*observed[0], csr.indptr, csr.indices, csr.data, nodes))
    for left, right in zip(*results):
        assert_arrays(left, right)


def test_live_cost_mutation_from_hook(api):
    original = pytest.importorskip("skimage.graph")
    results = []
    for graph in (original, api):
        values = np.ones((4, 4), order="F")

        class Mutating(graph.MCP):
            def goal_reached(self, index, cumcost):
                if index == 0:
                    values[0, 1:] = np.inf
                return 0

        results.append(Mutating(values).find_costs([(0, 0)]))
    for left, right in zip(*results):
        assert_arrays(left, right)


def test_traceback_reads_mutable_offsets(api):
    original = pytest.importorskip("skimage.graph")
    paths = []
    for graph in (original, api):
        solver = graph.MCP(np.ones((1, 5)), offsets=[(0, 1)])
        solver.find_costs([(0, 0)])
        np.asarray(solver.offsets)[0, 1] = 2
        paths.append(solver.traceback((0, 4)))
    assert paths[0] == paths[1]


def test_hot_swap(api, monkeypatch):
    original = pytest.importorskip("skimage.graph")
    def unexpected(*args, **kwargs):
        raise AssertionError("stock graph entry was called")

    for name in (*CLASSES, *CALLABLES):
        monkeypatch.setattr(original, name, unexpected)
    values = np.arange(12.0).reshape(3, 4)
    for name in CLASSES:
        solver = getattr(api, name)(values)
        solver.find_costs([(0, 0)])
        assert solver.traceback((2, 3))[-1] == (2, 3)
    assert api.route_through_array(values, (0, 0), (2, 3))[0][-1] == (2, 3)
    assert len(api.shortest_path(values)[0]) == 4
    assert api.pixel_graph(values)[0].shape == (12, 12)


def test_path_and_csr_standalone(api):
    image = np.ones((2, 3), dtype=bool)
    graph, nodes = api.pixel_graph(image)
    center, totals = api.central_pixel(graph, nodes, image.shape)
    assert center == (0, 1)
    np.testing.assert_array_equal(totals, [9, 7, 9, 9, 7, 9])
    solver = api.MCP_Geometric(image, fully_connected=False)
    costs, _ = solver.find_costs([(0, 0)])
    assert costs[1, 2] == 3 and solver.traceback((1, 2))[0] == (0, 0)
