"""Euler numbers across connectivity and dimensionality."""
import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import pytest
if __package__:
    from .euler_number_cases import API, STAGES, UNASSESSED, cases, fixture, exact_integer_value
    from .test_moments_public import original_runtime, metadata
    from .test_moments_derived_public import observe, result_record
else:
    from euler_number_cases import API, STAGES, UNASSESSED, cases, fixture, exact_integer_value
    from test_moments_public import original_runtime, metadata
    from test_moments_derived_public import observe, result_record
CASES=cases()
SOURCE_SHA256='b659f6b7d84b8ca5df77242ad33fa1d893d7e103e182c957cd7cb3016cd14f21'
LUT_PINS={'EULER_COEFS2D_4': '6d467219e4de1eae039e614f42094c40faa3b608da2ba45040396a0f0fa5a627', 'EULER_COEFS2D_8': 'b36cfcd3c99216ee69aea778adf13139ccbb4743107feb0c66254955de2d6c1a', 'EULER_COEFS3D_26': '034474d8920b3dc541878edca617e36c5e808f4dfc95d23d9b1ecc622ed50169'}
FILTER_PINS={'1.15.3':'e821fbd5ae150dc9fdb616ae5a213504904e5416febcde421739f3fe52769c0c',
             '1.18.1':'b90b80d80d038859966aad1b775431fec16f4d45b79150eb8ca385d769584223'}


def runtime():
    np,_,record=original_runtime()
    original=importlib.import_module('skimage.measure._regionprops_utils')
    raw=Path(original.__file__).read_bytes()
    assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==SOURCE_SHA256
    record['euler_source_sha256']=hashlib.sha256(raw).hexdigest()
    record['LUTs']={}
    for name,pin in LUT_PINS.items():
        value=getattr(original,name);words=[int(x)for x in value]
        assert hashlib.sha256(json.dumps(words,separators=(',',':')).encode()).hexdigest()==pin
        record['LUTs'][name]=dict(words=words,sha256=pin)
    path=Path(importlib.metadata.distribution('scipy').locate_file('scipy/ndimage/_filters.py'))
    raw=path.read_bytes();assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==FILTER_PINS[record['scipy']]
    record['scipy_filter_source_sha256']=hashlib.sha256(raw).hexdigest()
    return np,original,record


def encode(value,np):
    return result_record(value)if isinstance(value,(np.ndarray,np.generic))else value


def reference_case(spec,np,original):
    image,options,events=fixture(spec,np);before=encode(image,np);captured={};prior=sys.getprofile()
    def capture(frame,event,arg):
        if event=='return'and frame.f_code is original.euler_number.__code__:
            captured.update(h=frame.f_locals.get('h'),coefs=frame.f_locals.get('coefs'),prepared=frame.f_locals.get('image'))
    sys.setprofile(capture)
    try:observed=observe(original.euler_number,image,options,spec['policy'],np)
    finally:sys.setprofile(prior)
    return image,options,events,captured,observed,before


def validate(spec,captured,observed,np):
    result,error,_,checks=observed
    assert checks['state_unchanged']
    assert checks['input_unchanged']==(not spec['mutation'])
    if spec['outcome']!='source':assert (error is None)==(spec['outcome']=='return'),(spec['id'],error)
    h=captured.get('h')
    if error is not None:
        assert h is None
        return
    prepared=captured['prepared'];ndim=prepared.ndim
    assert ndim in(2,3)and type(h)is np.ndarray and h.dtype==np.dtype(np.intp)
    assert h.shape==((16,)if ndim==2 else(256,))and np.all(h>=0)
    assert sum(map(int,h))==prepared.size
    if ndim==2:assert isinstance(result,np.signedinteger)
    else:assert type(result)is int
    assert int(result)==exact_integer_value(h,captured['coefs'],ndim)


def compare(actual,expected,np):
    assert type(actual)is type(expected)and actual==expected
    if isinstance(expected,np.generic):
        assert metadata(actual)==metadata(expected)and actual.tobytes()==expected.tobytes()


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-ozn%}&EG5QN{w=UQr$svyJ_BrY5f;!^dnO*WOOvyL|Fq6qQsIBnGOS74J%4wEml9#7&|(>mIC%xp0;S4)cCPnPD|U7E>qH"
    b"8IoK^wVWllm3yU9I;G=m9Bjbj^vzQ_75;qft&_C=QjNV%2ZJ4U=s-ZIk$^{fVwoX+~{|1fOJk(x~ZK8NV%rEkxmzU8@wxXb%"
    b"O^gS5XD*oOHRizDF!qVG@bZ=i2%nv0R1q%_ss16rx_>XI7bMU_u`2{FTo2b<@REVg=EQZYLwPv1tMemNv~wScvN@(Kp@P2f3"
    b">ok2O-#Z<qro(xl%VY|%2%wvWU-L=soyPx|~9-MdzL`LSzGTEk(D_63-9-`ar-gu0kdc4IgO*X|9!E%Bh&Q9!V@PzkbKI|A-"
    b">r;DU)>^cOmYr-CjDd)v}1X%e1GFyx#^K2}soc3d1Eigl8YoI=1^8`MgcEdv#qS#y2+Xskohuq>A6e*pcG=_}n)O8!eQUz0>"
    b"%8`?yn2M&oy#qdptvv"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._regionprops_utils')
    image, options, events, captured, observed, before = reference_case(spec, np, original)
    validate(spec, captured, observed, np)
    bound = None
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, np)


@pytest.mark.parametrize("api", ('euler_number',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'euler_number', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert args.reference_only and sys.flags.optimize==0
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    args.output.mkdir();np,original,record=runtime();(args.output/'runtime.json').write_text(json.dumps(record,indent=2)+'\n')
    rows=[]
    with(args.output/'journal.jsonl').open('x')as journal:
        for spec in CASES:
            image,options,events,captured,observed,before=reference_case(spec,np,original);result,error,messages,checks=observed
            raw=dict(id=spec['id'],spec=spec,input_before=before,input_after=encode(image,np),prepared=encode(captured.get('prepared'),np),
                     histogram=encode(captured.get('h'),np),coefficients=encode(captured.get('coefs'),np),result=encode(result,np),
                     error=error,warnings=messages,checks=checks,events=events)
            journal.write(json.dumps(raw)+'\n');journal.flush();validate(spec,captured,observed,np)
            if error is None:compare(result,result,np)
            rows.append(dict(id=spec['id'],error=error,warnings=messages))
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(rows),returns=sum(r['error']is None for r in rows),
        errors=sum(r['error']is not None for r in rows),native_calls=0,rows=rows),indent=2)+'\n')
    print('original-only',len(rows),'PASS',flush=True)


if __name__=='__main__':main()
