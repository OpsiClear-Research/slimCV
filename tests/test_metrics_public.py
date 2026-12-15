"""Native public entry points, CSR representation and mask geometry."""
import importlib
import itertools
import sys
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest

import slimcv as xx
from test_metrics_reductions import reference as error_reference
from label_pair_metrics_contract import cases as label_cases, fixture as label_fixture

try:
    from skimage import metrics as reference
except ModuleNotFoundError:
    reference = None


def test_public_metrics_namespace():
    expected = set("mean_squared_error normalized_root_mse peak_signal_noise_ratio normalized_mutual_information "
                   "adapted_rand_error contingency_table variation_of_information structural_similarity "
                   "hausdorff_distance hausdorff_pair".split())
    assert importlib.import_module("slimcv.metrics") is xx._core.metrics is xx.metrics
    assert xx.metrics.__file__ is None
    assert set(xx.metrics.__all__) == expected
    assert all(getattr(xx.metrics, n).__module__ == xx.metrics.__name__ for n in expected)


@pytest.mark.parametrize('workers',[1,4])
@pytest.mark.parametrize('dtype',[np.uint8,np.float32,np.float64])
def test_public_backend_swap_metrics_pipeline_and_memmap(tmp_path,workers,dtype):
    image = np.memmap(tmp_path/'image.bin', mode='w+', dtype=dtype, shape=(17,19))
    values = np.arange(image.size).reshape(image.shape) % 17
    image[:] = values if dtype is np.uint8 else values/17
    image.flush()
    image.flags.writeable = False
    second = image[::-1,::-1]
    before = image.tobytes()
    previous = xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        def pipeline(backend):
            return (backend.mean_squared_error(image,second), backend.normalized_root_mse(image,second),
                    backend.peak_signal_noise_ratio(image,second,data_range=255 if dtype is np.uint8 else 1))
        expected, actual = pipeline(error_reference), pipeline(xx.metrics)
        assert all(type(x) is type(y) is np.float64 for x,y in zip(actual,expected))
        np.testing.assert_allclose(actual,expected,rtol=3e-6 if dtype is np.float32 else 3e-13,atol=0)
        assert image.tobytes() == before and not image.flags.writeable
    finally:
        xx.set_num_threads(previous)


@pytest.mark.parametrize("normalize,ignore", list(itertools.product([False,True], [(),(0,),(2,7)])))
def test_contingency_dense_and_csr(normalize, ignore):
    a = np.array([[0,1,1],[2,1,0]], dtype=">i2")[:,::-1]
    b = np.array([[4,2,2],[1,2,4]], dtype=np.uint64)[:,::-1]
    expected = np.zeros((3,5))
    w = (~np.isin(a,ignore)).astype(float)
    if normalize:
        w /= np.count_nonzero(w)
    np.add.at(expected, (a,b), w)
    options = dict(normalize=normalize,ignore_labels=ignore)
    if reference:
        np.testing.assert_array_equal(expected, reference.contingency_table(a,b,**options).toarray())
    table = xx.metrics.contingency_table(a,b,sparse=True,**options)
    assert isinstance(table,xx.metrics.NativeCSRMatrix)
    assert table.format == "csr" and table.ndim == 2 and table.dtype == np.float64
    assert table.shape == expected.shape and table.nnz == len(table.data) == len(table.indices)
    assert len(table.indptr) == table.shape[0]+1
    np.testing.assert_array_equal(table.toarray(),expected)
    np.testing.assert_array_equal(table.todense(),expected)
    np.testing.assert_array_equal(xx.metrics.contingency_table(a,b,**options),expected)
    for axis in [None,0,1,-1,-2]:
        np.testing.assert_allclose(table.sum(axis=axis),expected.sum(axis=axis))


@pytest.mark.parametrize("carrier",["native","tuple","duck","dense"])
@pytest.mark.parametrize("alpha",[0,.25,.5,1])
def test_csr_metric_inputs(carrier,alpha):
    a = np.array([0,1,1,1,2,2,2,2])
    b = np.array([0,1,2,1,1,2,2,2])
    def supply(t):
        if carrier == "dense":
            return t.toarray()
        if carrier == "native":
            return t
        fields = {k:getattr(t,k) for k in ("data","indices","indptr","shape")}
        return tuple(fields.values()) if carrier == "tuple" else SimpleNamespace(**fields)
    counts = xx.metrics.contingency_table(a,b,ignore_labels=(0,),sparse=True)
    p = counts.toarray()
    n = p.sum()
    joint = (p*p).sum()-n
    rows, cols = (p.sum(axis=1)**2).sum()-n, (p.sum(axis=0)**2).sum()-n
    expected = (1-joint/(alpha*rows+(1-alpha)*cols),joint/rows,joint/cols)
    vtable = xx.metrics.contingency_table(a,b,normalize=True,sparse=True)
    p = vtable.toarray()
    row,col = np.nonzero(p)
    w = p[row,col]
    vi = np.array([sum(w*np.log2(p.sum(axis=1)[row]/w)), sum(w*np.log2(p.sum(axis=0)[col]/w))])
    if reference:
        np.testing.assert_allclose(reference.adapted_rand_error(a,b,alpha=alpha),expected)
        np.testing.assert_allclose(reference.variation_of_information(a,b),vi)
        stock = reference.contingency_table(a,b,normalize=True)
        np.testing.assert_allclose(xx.metrics.variation_of_information(table=stock),vi)
    for args, opts in [((a,b),{}),((),dict(table=supply(counts)))]:
        np.testing.assert_allclose(xx.metrics.adapted_rand_error(*args,alpha=alpha,**opts),expected)
    for args, opts in [((a,b),{}),((),dict(table=supply(vtable)))]:
        np.testing.assert_allclose(xx.metrics.variation_of_information(*args,**opts),vi)


@pytest.mark.parametrize("bad", [([1.],[1],[0,1],(1,1)), ([1.],[0],[0,2],(1,1)),
                                 ([1.],[0],[1,1],(1,1)), ([1.],[0],[0,1],(-1,2)),
                                 ([1.],[0.5],[0,1],(1,1)), ([1.],[],[0,0],(1,1))])
def test_invalid_csr(bad):
    for fn in (xx.metrics.adapted_rand_error,xx.metrics.variation_of_information):
        with pytest.raises((TypeError,ValueError)):
            fn(table=bad)


def test_csr_constructor_reductions_and_mutation():
    table = xx.metrics.NativeCSRMatrix([.75,.75,2.], [0,0,2], [0,2,3], (2,3))
    np.testing.assert_array_equal(table.toarray(),[[1.5,0,0],[0,0,2]])
    out = np.empty(2,dtype=np.int64)
    assert table.sum(axis=1,dtype=np.int64,out=out) is out
    np.testing.assert_array_equal(out,[0,2])
    table.data[0] = 1.25
    assert table.todense()[0,0] == 2
    table.indices[0] = -1
    with pytest.raises(ValueError):
        table.toarray()
    with pytest.raises(ValueError):
        xx.metrics.adapted_rand_error(table=table)


@pytest.mark.parametrize("shape",[(37,), (31,33), (5,7,9), (2,3,4,2,3)])
def test_hausdorff_distance_and_witness(shape):
    rng = np.random.default_rng(743)
    a,b = [rng.random(shape) > .6 for _ in range(2)]
    pa,pb = np.argwhere(a),np.argwhere(b)
    ds = np.linalg.norm(pa[:,None]-pb,axis=-1)
    for method, reduction in [("standard",np.max),("modified",np.mean)]:
        expected = max(reduction(ds.min(axis=0)),reduction(ds.min(axis=1)))
        np.testing.assert_allclose(xx.metrics.hausdorff_distance(a,b,method=method),expected)
        if reference:
            np.testing.assert_allclose(reference.hausdorff_distance(a,b,method=method),expected)
    x,y = xx.metrics.hausdorff_pair(a,b)
    assert a[tuple(x)] and b[tuple(y)]
    np.testing.assert_allclose(np.linalg.norm(x-y),max(ds.min(axis=0).max(),ds.min(axis=1).max()))
    if reference:
        x0,y0 = reference.hausdorff_pair(a,b)
        np.testing.assert_allclose(np.linalg.norm(x-y),np.linalg.norm(x0-y0))


def test_empty_masks_and_tables():
    a = np.zeros((3,4),bool)
    assert xx.metrics.hausdorff_distance(a,a) == 0
    assert np.isinf(xx.metrics.hausdorff_distance(a,~a))
    with pytest.warns(UserWarning,match="empty"):
        assert xx.metrics.hausdorff_pair(a,~a) == ((),())
    assert xx.metrics.contingency_table([],[],sparse=True).shape == (0,0)

def test_large_label_ids_do_not_expand_metric_workspace():
    truth = np.array([1,1,3,3,3,1])
    test = np.array([2,2,3,3,2,2])
    for metric in (xx.metrics.adapted_rand_error,xx.metrics.variation_of_information):
        np.testing.assert_allclose(metric(truth,test),metric(truth*10**12,test*10**12))
        table = xx.metrics.contingency_table(truth,test*10**12,sparse=True,
                                             normalize=metric is xx.metrics.variation_of_information)
        np.testing.assert_allclose(metric(table=table),metric(truth,test))


def test_every_entry_in_numpy_only_process():
    code = """
import sys
class NoReference:
    def find_spec(self, name, *args):
        if name.partition('.')[0] in {'scipy','skimage'}:
            raise AssertionError('unexpected import ' + name)
sys.meta_path.insert(0, NoReference())
import numpy as np
from slimcv import _core, color, metrics
import slimcv
assert color is _core.color and metrics is _core.metrics
assert color.__file__ is metrics.__file__ is None
pixel = np.array([.1,.2,.3])
im = np.arange(81).reshape(9,9)
for name in metrics.__all__:
    kw = {'data_range':81} if name in ('structural_similarity','peak_signal_noise_ratio') else {}
    getattr(metrics,name)(im,im[::-1],**kw)
import json
from pathlib import Path
_ext_spec = json.loads((Path.cwd() / 'spec' / 'extensions.json').read_text(encoding='utf-8'))
_ext_color = {e['api'].split('.', 1)[1] for e in _ext_spec['entries'] if e['api'].startswith('color.')}
assert len(color.__all__) == len(set(color.__all__))
assert len(set(color.__all__) - _ext_color) == 41
special = dict(label2rgb=([0,1],), rgba2rgb=([0.,0.,0.,1.],), separate_stains=(pixel,color.hed_from_rgb),
               combine_stains=(pixel,color.rgb_from_hed), convert_colorspace=(pixel,'RGB','XYZ'))
for name in color.__all__:
    if name in _ext_color:
        continue
    fn = getattr(color,name)
    assert fn.__module__ == color.__name__ and fn is getattr(slimcv,name)
    if name == 'xyz_tristimulus_values':
        fn(illuminant='D65',observer='2')
    else:
        fn(*special.get(name,(pixel,pixel) if name.startswith('deltaE') else (pixel,)))
assert not {'scipy','skimage'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable,'-B','-c',code],check=True)

@pytest.mark.parametrize("case",label_cases(),ids=lambda c:c["id"])
def test_label_pair_metric_corpus(case):
    name = case['api'].split('.')[1]
    args, kw, buffers = label_fixture(case,np,native=True)
    before = {k:v.tobytes() for k,v in buffers.items()}
    fn = getattr(xx.metrics,name)
    with np.errstate(all='ignore'):
        if case['id'].endswith('bad-sparse-type'):
            with pytest.raises(TypeError):
                fn(*args,sparse_type='coo',**kw)
            return
        if case['id'].endswith(('negative','bad-alpha')):
            with pytest.raises(ValueError):
                fn(*args,**kw)
            return
        result = fn(*args,**kw)
        if name == 'contingency_table':
            actual = result.toarray()
            truth,test = [x.ravel() for x in args]
            expected = np.zeros((int(truth.max())+1,int(test.max())+1)) if truth.size else np.empty((0,0))
            weights = (~np.isin(truth,kw['ignore_labels'] or ())).astype(float)
            if kw['normalize']:
                weights /= np.count_nonzero(weights)
            np.add.at(expected,(truth,test),weights)
            np.testing.assert_allclose(actual,expected)
        else:
            actual = np.asarray(result)
            assert actual.shape == ((3,) if name == 'adapted_rand_error' else (2,))
            # Image and supplied-table paths must agree for the same weights.
            if 'table' not in kw:
                table = xx.metrics.contingency_table(*args,ignore_labels=kw['ignore_labels'],
                    normalize=name=='variation_of_information',sparse=True)
                np.testing.assert_allclose(actual,fn(table=table,**kw),equal_nan=True)
        if reference and case['id'] != 'contingency_table/empty':
            refargs,refkw,_ = label_fixture(case,np)
            if refargs[0] is None:
                refargs = (np.empty(0),np.empty(0))
            if case.get('table') == 'counts-matrix':
                # Stock Rand expects array-style marginals. Compare the native
                # matrix carrier to the stock array over the same CSR buffers.
                np.testing.assert_allclose(fn(*refargs,**refkw),actual)
                from scipy.sparse import csr_array
                refkw['table'] = csr_array(refkw['table'])
            expected = getattr(reference,name)(*refargs,**refkw)
            if name == 'contingency_table':
                expected = expected.toarray()
            np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=2e-15,equal_nan=True)
    assert {k:v.tobytes() for k,v in buffers.items()} == before
