"""Shannon entropy for symbol counts and logarithm bases."""
import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import struct
import sys
import pytest
if __package__:
    from .shannon_entropy_cases import API,STAGES,UNASSESSED,cases,fixture,error_limit
    from .test_moments_public import original_runtime,metadata
    from .test_moments_derived_public import observe,result_record
else:
    from shannon_entropy_cases import API,STAGES,UNASSESSED,cases,fixture,error_limit
    from test_moments_public import original_runtime,metadata
    from test_moments_derived_public import observe,result_record
CASES=cases()
PINS={
 'modern':{'skimage/measure/entropy.py':'68dca961ab9aa3fbafcb08cbd437b0b5b083074d63af05fa067508028fc26e13','scipy/stats/_entropy.py':'28537a04b56b0ad9a162321d7d016ada9a10ced7e5430d614742f20e95ea4260','numpy/lib/_arraysetops_impl.py':'9f896cc0ddc2f4f94ed7cf0b28fa5dba777ec77df3c44788afcd6448d55416b4'},
 'minimum':{'skimage/measure/entropy.py':'68dca961ab9aa3fbafcb08cbd437b0b5b083074d63af05fa067508028fc26e13','scipy/stats/_entropy.py':'84c9612d5890a2cdb4298a41c2641ff5f49f99b333a0296e178b9183bc8ac537','numpy/lib/arraysetops.py':'189d91864cc826621bc321ba8772ce1533d783ada433db5c5756beeed75b56e5'}}

def runtime():
    version=importlib.metadata.version('numpy');profile='minimum'if version=='1.24.4'else'modern';source={}
    for name,pin in PINS[profile].items():
        distribution='scikit-image'if name.startswith('skimage/')else name.split('/')[0]
        path=Path(importlib.metadata.distribution(distribution).locate_file(name));raw=path.read_bytes()
        assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==pin,name
        source[name]=dict(raw_sha256=hashlib.sha256(raw).hexdigest(),canonical_lf_sha256=pin)
    np,_,record=original_runtime();original=importlib.import_module('skimage.measure.entropy')
    record.update(profile=profile,entropy_sources=source)
    return np,original,record

def encode(value,np):
    if value is None:return None
    if isinstance(value,np.ndarray)and value.dtype.kind=='O':
        # Only exact builtin strings occur here; never serialize object pointers.
        assert all(type(x)is str for x in value.flat)
        info=list(metadata(value));info[3]=None if info[3]is None else dict(info[3])
        return dict(metadata=info,strings=list(value.flat))
    if isinstance(value,(np.ndarray,np.generic)):return result_record(value)
    if type(value)is float:return dict(python_float_raw=struct.pack('<d',value).hex())
    return value

def reference_case(spec,np,original):
    image,options=fixture(spec,np);captured={};prior=sys.getprofile();backend=inspect.unwrap(original.scipy_entropy).__code__
    def capture(frame,event,arg):
        if frame.f_code is backend:
            if event=='c_call'and arg is math.log:captured['nats']=frame.f_locals.get('S')
            if event=='return':
                captured.update(pk=frame.f_locals.get('pk'),vec=frame.f_locals.get('vec'))
                if 'nats'not in captured:captured['nats']=frame.f_locals.get('S')
        if event=='return'and frame.f_code is original.shannon_entropy.__code__:
            captured.update(counts=frame.f_locals.get('counts'),symbols=frame.f_locals.get('_'))
    sys.setprofile(capture)
    try:observed=observe(original.shannon_entropy,image,options,spec['policy'],np)
    finally:sys.setprofile(prior)
    return image,options,captured,observed

def validate(spec,options,captured,observed,np):
    expected,error,messages,checks=observed;assert all(checks.values())
    assert(error is None)==(spec['outcome']=='return'),(spec['id'],error)
    counts=captured['counts'];assert type(counts)is np.ndarray and counts.dtype==np.dtype(np.intp)and counts.ndim==1
    assert np.all(counts>0)
    if error:return None
    assert type(expected)is np.float64
    if captured['nats']==0 and np.isfinite(expected):assert expected==0
    return error_limit(options['base'],captured['nats'],expected,np)

def compare(actual,expected,bound,np):
    assert type(actual)is type(expected)and actual.dtype==expected.dtype
    for mask in(np.isnan,np.isposinf,np.isneginf):assert bool(mask(actual))==bool(mask(expected))
    if np.isfinite(expected):
        assert abs(float(actual)-float(expected))<=bound
        if bound==0:assert actual==expected and np.signbit(actual)==np.signbit(expected)


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-pPiOK;mS3;^K&;&TF659=}Px}JC1rRaf@$j+-H6@E0!hW+;`i3>EY+O&XuwB!#WMU#Ik+&zwm>dS4Mx^8n@eI-+EZtpf#y"
    b"?Cm-_gC}F!9xfAI+jmy7$J`9Xf7WtdJI=Iss&wY%!6YZot2y!DZ)9<2izAVC5Sb7BQhnCEhS6V1_9oI5ZcTVrRjRU<RU_=Ja"
    b"8_Q)4^LlOF3U-8>ci41+Qs<Ob`ZH&G{?OGa-2}BpiCjW^dmH+)hfCG&EL&&Y5Wp>1CXvQ4J_hMu^7vS^Ehcl`>YpE2)As9Cj"
    b"{s#UO=3V$yjl8Q~HG<VpqS^3`bj9ApQFG>zMvb*^C6h7liE1$%tLe!x{tjG=|N@-ZQ#*d5kE9SpdQDVD-U5|)5aa*n8$Hyr>"
    b"FFqgVPquopH^OhF?4lF3Pv{+rhDA$&yrp`Z<4B{2WKq(o5(IP1G5_{wKxNJ@CBdzJg<*aS@(8sH!rVsVbne3rGRbh40CCJU@"
    b"{(EZU_^t0#Up?>pgMB(~`2pR8mrD`v^H)#!*7DVIB=hm}wvpDF9H*m0&kCMytm2C3SUg@ycIg?V9r1JVH11dpr#`)V?C^J~8"
    b"5$RIDT<mkp6s%CNN5*oA$abH2It#O?ic#fh-6v=S5k#MkaGWASPCc)1I?vu>O2<C))ZTx0<MFdrbk<x9-j{L-+!5OSRe"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure.entropy')
    image, options, captured, observed = reference_case(spec, np, original)
    bound = validate(spec, options, captured, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, np)


@pytest.mark.parametrize("api", ('shannon_entropy',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'shannon_entropy', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true');parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert args.reference_only and sys.flags.optimize==0 and not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    args.output.mkdir();np,original,record=runtime();(args.output/'runtime.json').write_text(json.dumps(record,indent=2))
    rows=[]
    with(args.output/'journal.jsonl').open('x')as journal:
        for spec in CASES:
            image,options,captured,observed=reference_case(spec,np,original);expected,error,messages,checks=observed
            row=dict(id=spec['id'],spec=spec,input=encode(image,np),counts=encode(captured.get('counts'),np),symbols=encode(captured.get('symbols'),np),pk=encode(captured.get('pk'),np),vec=encode(captured.get('vec'),np),nats=encode(captured.get('nats'),np),result=encode(expected,np),error=error,warnings=messages,checks=checks)
            journal.write(json.dumps(row)+'\n');journal.flush()
            bound=validate(spec,options,captured,observed,np)
            if error is None:compare(expected,expected,bound,np)
            rows.append(dict(id=spec['id'],error=error,bound=bound,nats=encode(captured.get('nats'),np)))
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(rows),returns=sum(r['error']is None for r in rows),errors=sum(r['error']is not None for r in rows),rows=rows),indent=2))
    print('original-only30 PASS',flush=True)
if __name__=='__main__':main()

@pytest.mark.parametrize('n', [2, 3, 8, 257, 10000])
@pytest.mark.parametrize('strength', [0., .15, .95])
def test_pearson_correlation_and_two_sided_probability(n, strength):
    import importlib.util
    import numpy as np
    from slimcv import measure
    gen = np.random.default_rng(913)
    x = gen.normal(size=n)
    y = strength*x + (1-strength**2)**.5*gen.normal(size=n)
    r, p = measure.pearson_corr_coeff(x, y)
    np.testing.assert_allclose(r, np.corrcoef(x, y)[0, 1], rtol=1e-12, atol=1e-14)
    assert 0 <= p <= 1
    if n == 2:
        assert p == 1
    if n == 3:
        np.testing.assert_allclose(p, 2*np.arccos(abs(r))/np.pi, atol=1e-12)
    if importlib.util.find_spec('skimage'):
        from skimage.measure import pearson_corr_coeff
        expected = pearson_corr_coeff(x, y)
        np.testing.assert_allclose(r, expected[0], atol=1e-14)
        np.testing.assert_allclose(p, expected[1], rtol=2e-10, atol=1e-300)


@pytest.mark.parametrize('masked', [True, False])
def test_colocalization_coefficients(masked):
    import importlib.util
    import numpy as np
    from slimcv import measure
    x = np.arange(32.).reshape(4,8)[:, ::-1]
    y = (x*7+3) % 13
    roi = (x % 3 != 0) if masked else None
    a, b = (x[roi], y[roi]) if masked else (x.ravel(), y.ravel())
    args = [
        ('intersection_coeff', x>5, y>4, np.count_nonzero((a>5)&(b>4))/np.count_nonzero(a>5)),
        ('manders_coloc_coeff', x, y>4, a[b>4].sum()/a.sum()),
        ('manders_overlap_coeff', x, y, (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())),
    ]
    for name, left, right, expected in args:
        actual = getattr(measure, name)(left, right, mask=roi)
        np.testing.assert_allclose(actual, expected)
        if importlib.util.find_spec('skimage'):
            from skimage import measure as original
            np.testing.assert_allclose(actual, getattr(original, name)(left, right, mask=roi))
    r, p = measure.pearson_corr_coeff(x, y, mask=roi)
    np.testing.assert_allclose(r, np.corrcoef(a,b)[0,1], atol=1e-14)
    if importlib.util.find_spec('skimage'):
        from skimage.measure import pearson_corr_coeff
        np.testing.assert_allclose((r,p), pearson_corr_coeff(x,y,mask=roi), atol=1e-13)
    with pytest.raises(ValueError, match='boolean'):
        measure.manders_coloc_coeff(x, y)
