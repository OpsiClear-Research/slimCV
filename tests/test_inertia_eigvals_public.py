"""Inertia tensor eigenvalues for supplied and computed tensors."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import pytest
if __package__:
    from .inertia_eigvals_cases import API,STAGE,UNASSESSED,cases,fixture,error_limits
    from .test_moments_public import original_runtime
    from .test_moments_derived_public import observe,result_record
else:
    from inertia_eigvals_cases import API,STAGE,UNASSESSED,cases,fixture,error_limits
    from test_moments_public import original_runtime
    from test_moments_derived_public import observe,result_record
CASES=cases()

def record(value):
    if value is None:return None
    return dict(type=type(value).__name__,items=[dict(module=type(v).__module__,type=type(v).__name__,dtype=v.dtype.str,raw=v.tobytes().hex())for v in value])

def reference_case(spec,np,original):
    image,options=fixture(spec,np);captured={};prior=sys.getprofile()
    def capture(frame,event,arg):
        if event=='return'and frame.f_code is original.inertia_tensor.__code__:captured['mu']=frame.f_locals.get('mu')
        if event=='return'and frame.f_code is original.inertia_tensor_eigvals.__code__:captured['T']=frame.f_locals.get('T')
    sys.setprofile(capture)
    try:observed=observe(original.inertia_tensor_eigvals,image,options,{},np)
    finally:sys.setprofile(prior)
    return image,options,captured,observed

def validate(spec,image,captured,observed,np):
    expected,error,messages,checks=observed
    assert all(checks.values())
    if spec['route']=='error':assert error is not None;return None
    if error is not None:
        assert spec['route']=='provider';return None
    assert type(expected)is list and len(expected)==spec['n']
    assert all(isinstance(v,np.floating)for v in expected)
    finite=np.asarray(expected)
    assert all(not np.isfinite(v)or v>=0 for v in finite)
    if np.all(np.isfinite(finite)):assert all(finite[i]>=finite[i+1]for i in range(len(finite)-1))
    with np.errstate(all='ignore'):return error_limits(spec,image,captured.get('mu'),captured['T'],expected,np)

def compare(actual,expected,bound,np):
    assert type(actual)is type(expected)is list and len(actual)==len(expected)
    for a,e in zip(actual,expected):assert type(a)is type(e)and a.dtype==e.dtype
    a,e=np.asarray(actual),np.asarray(expected)
    for mask in (np.isnan,np.isposinf,np.isneginf):np.testing.assert_array_equal(mask(a),mask(e))
    finite=np.isfinite(e);assert np.all(np.abs(a[finite].astype(np.float64)-e[finite])<=bound[finite])
    exact=finite&(bound==0);np.testing.assert_array_equal(a[exact],e[exact]);np.testing.assert_array_equal(np.signbit(a[exact]),np.signbit(e[exact]))
    assert all(not np.isfinite(v)or v>=0 for v in a)
    if np.all(finite):assert all(a[i]>=a[i+1]for i in range(len(a)-1))


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-qZZO>g5i5dAMY#{kLUXVFU!?WxDT1$!8BW?Z3K$yMxa)1v>ql#@+t*^ZLJSXc)eBT@6-JkAI8PlLPdu+p@WZon;==7;-!*"
    b"L8RI&5vT6yL<ilu2Iid^Lc+e&ThXxt~Za|d3)&Y@_X-eYc8@hbxC55OdzOo3>oCW?erK?84kv=Q_4FKuQNq}2uaA>Y55%Hl>"
    b"OwV)WudM(2z+gTy>S%l%OF5mJ?WG#9NnC_S&WhWR-9!2~)I^0?;cgT#OFt5}}|}v<kG!T<Ml5&V?hmX&DA&^r)CzaSW0Q`4k"
    b")qxir~@4XdP_7H1~=6#g{o$!{uCc*$r{taJ@RSGk3)cTr0LVTg%iwmAwjp3tfaGqBgpl#`iM-~b6(l}MAFDFkCkk<BUTLsfS"
    b"1yKcg7*va>n|I><ETn{~VdZ}DQ9YJ0!msgi(OXX>$-Ty{)B9~gYW)N^LVUAvicIM&Oo<#-kpm2fG-#iY>bl&Cf8gxe9a4qO_"
    b"3H79cRrCKV0b~FBYUuf_7Q*s!nQRp@hZG2XcBxn>3tE^`NNh#}kdp;+fX<oh0wM;fwmG(+DfNuw`}Su_heKN{;6vM}$>}v@+"
    b"P3{;CAP+G`;|Y;E6;dcFK@n4dZT#HLVlolyWvkBSKG10e%+mqJr?C^kF`;ippsQ3S&85a+uHMM(*<vlob%v`r@=dmJt#@JrU"
    b"`ns!PTZKPL~MT29;~0CQj@XTFivx^K+hb_&Dsgt6vst*etY^a>9pEQK?6SI)tJpplE`($;V=h^94vFNwHRYUn9a}J`Y>o+!&"
    b">izw-FNH^z$lIu-hxlL~3*yT==&wX3tUUH444!i%<#8(y{jR{P}{`ZgtXrBU`oDGx*UQAYD_eXZ{N#Att1-pkZ{s`k(0IE>B"
    b"9(=vS7bo|%xQTp5DXDQx*eIad3Fgaf91hg5sFmYe_+`0L!teRz!Ig>?av!);Vhd*{WPJqp?ZU0lZevzY&veRy`Kfn{@Al|15"
    b"!oRsw9~f$FFH2EN6q(!q2W<bfFdb)>0mD@QA9kBf*D|fX?3N%|Eegs;M+k+T*2TKx{$R>}XaD^V;|&mB"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._moments')
    image, options, captured, observed = reference_case(spec, np, original)
    bound = validate(spec, image, captured, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, np)


@pytest.mark.parametrize("api", ('inertia_tensor_eigvals',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'inertia_tensor_eigvals', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true');parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert args.reference_only and sys.flags.optimize==0
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    args.output.mkdir();np,original,runtime=original_runtime();(args.output/'runtime.json').write_text(json.dumps(runtime,indent=2))
    rows=[]
    with (args.output/'journal.jsonl').open('x')as journal:
        for spec in CASES:
            image,options,captured,observed=reference_case(spec,np,original);result,error,messages,checks=observed
            row=dict(id=spec['id'],spec=spec,input=result_record(image),T=result_record(captured.get('T')),mu=result_record(captured.get('mu')),result=record(result),error=error,warnings=messages,checks=checks)
            journal.write(json.dumps(row)+'\n');journal.flush()
            bound=validate(spec,image,captured,observed,np)
            if error is None:compare(result,result,bound,np)
            rows.append(dict(id=spec['id'],error=error,bound=None if bound is None else bound.tolist()))
    assert len(rows)==34 and not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(rows),returns=sum(r['error']is None for r in rows),errors=sum(r['error']is not None for r in rows),bounds=rows),indent=2))
    print('original-only34 PASS',flush=True)
if __name__=='__main__':main()
