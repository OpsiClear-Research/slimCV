"""Surface areas for indexed triangle meshes."""
import argparse
import base64
import csv
import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import pytest
if __package__:
    from .mesh_surface_area_cases import API, STAGES, UNASSESSED, cases, fixture, allowance, check_normal_domain
    from .test_moments_public import original_runtime, metadata
    from .test_moments_derived_public import observe, result_record
else:
    from mesh_surface_area_cases import API, STAGES, UNASSESSED, cases, fixture, allowance, check_normal_domain
    from test_moments_public import original_runtime, metadata
    from test_moments_derived_public import observe, result_record

CASES = cases()
SOURCE_SHA256 = 'f482cdb5c9996c1a465a1fc84ffea9f88eec012200b61ca67e8ac7eab964f7fa'
CROSS_PINS = {'1.24.4':'4a4542d7758f8aa769e4fa7ff6228e1063788700332298de3da84608004df122',
              '2.5.4':'feb150554b4879d4df7bd0a4ab7b1a6b818de7ba994ed0c73583fee177533417'}


def runtime():
    np, _, record = original_runtime()
    original = importlib.import_module('skimage.measure._marching_cubes_lewiner')
    path = Path(original.__file__);raw = path.read_bytes()
    assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==SOURCE_SHA256
    distribution = importlib.metadata.distribution('scikit-image')
    relative = path.relative_to(Path(distribution.locate_file(''))).as_posix()
    entry = next(row for row in csv.reader(distribution.read_text('RECORD').splitlines()) if row[0]==relative)
    algorithm, encoded = entry[1].split('=',1)
    assert algorithm=='sha256' and len(raw)==int(entry[2])
    assert base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('=')==encoded
    cross = inspect.unwrap(np.cross);cross_path = Path(inspect.getfile(cross));cross_raw = cross_path.read_bytes()
    assert hashlib.sha256(cross_raw.replace(b'\r\n',b'\n')).hexdigest()==CROSS_PINS[np.__version__]
    record.update(mesh_source=dict(path=str(path),raw_sha256=hashlib.sha256(raw).hexdigest(),
                                  canonical_lf_sha256=SOURCE_SHA256,record=entry),
                  numpy_cross_source=dict(path=str(cross_path),raw_sha256=hashlib.sha256(cross_raw).hexdigest(),
                                          canonical_lf_sha256=CROSS_PINS[np.__version__]),
                  default_buffer=np.getbufsize(),intermediates='Actual edges and np.cross return only; anonymous face norms and final sum are not captured or replayed.')
    return np, original, record


def encode(value, np):
    return result_record(value) if isinstance(value,(np.ndarray,np.generic)) else value


def reference_case(spec, np, original):
    verts, options = fixture(spec,np)
    before = dict(verts=encode(verts,np),faces=encode(options['faces'],np))
    captured = {};prior = sys.getprofile();buffer = np.getbufsize()
    cross_code = inspect.unwrap(np.cross).__code__
    def capture(frame,event,arg):
        if event=='return' and frame.f_code is cross_code:
            # Encode immediately; retaining the actual temporary would change
            # NumPy's reference-count-based temporary-elision decisions.
            captured['cross'] = encode(arg,np)
        if event=='return' and frame.f_code is original.mesh_surface_area.__code__:
            captured.update(a=encode(frame.f_locals.get('a'),np),b=encode(frame.f_locals.get('b'),np))
    try:
        if spec['buffer'] is not None:np.setbufsize(spec['buffer'])
        selected_buffer = np.getbufsize()
        sys.setprofile(capture)
        try:observed = observe(original.mesh_surface_area,verts,options,spec['policy'],np)
        finally:sys.setprofile(prior)
    finally:np.setbufsize(buffer)
    assert np.getbufsize()==buffer
    return verts,options,captured,observed,before,selected_buffer


def validate(spec, verts, options, captured, observed, np):
    result,error,messages,checks = observed
    assert all(checks.values()),spec['id']
    assert (error is None)==(spec['outcome']=='return'),(spec['id'],error)
    if error is not None:return None
    assert isinstance(result,np.generic) and result.shape==()
    if spec['route']!='native':return None
    assert result.dtype.kind=='f' and np.isfinite(result) and result>=0
    assert not messages
    check_normal_domain(captured,np)
    bound = allowance(spec,verts,options['faces'])
    if spec['exact_zero']:assert result==0 and not np.signbit(result)
    return bound


def compare(actual, expected, bound, spec, np):
    assert type(actual)is type(expected) and metadata(actual)==metadata(expected)
    if spec['route']!='native' or spec['exact_zero']:
        assert result_record(actual)==result_record(expected)
    else:
        assert np.isfinite(actual) and abs(float(actual)-float(expected))<=bound,spec['id']


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-pO&J8#=C5P<)S<_O@+B3X28fNmX%E<uJfd2)m>lp#w_jH3U&M@3d_S+O&Si(&Hk@!qGuSyOGE+Pst^`}PpK5bhqb@1@G_9"
    b"v<&9M$0k9vd4bcyze^T&agFS+%U8fvq#z-FoinBm=DZxaWlm+Jf0cGt@J&vZ6NLfwCI=N?Hq)2)|rV(>N69~Xd>>h*`d#0tL"
    b"Uq^Sw=J8ZA0bA(i=D_E^z*MRxr6bIu6NoPw1OE&Hy!*dd=6$+5)7!0J<YkFeL_HgIi2-$jSH?-)?A`)&zQSn*3XbP(_4h863"
    b"WB+e2Q0!`(8#q+0GEIt-MA)vPZC3eGH72CdO@nn9<rW@D_|!xr;0)X?(c6e*6nsDdzQdz7x?M0R+9TjT~PkcHrC-G}n*UPl*"
    b"iR%6LzIlZ{9>p<7C-}L84)6`8i9=ZBu8}N+_bHa6`-fZ&E_<eXNz@hHi{C=4V8fd!~w~GRYdS8@@)Hxt7itHkUY7?(?w=XsD"
    b"(P;2>42MNke8Cnxw6KVVeVH#G?T8zy^nEHgf3wYf5ltls&zL8CUFI~>HYuC3pXr6Mv<9KRD~vsCUM5t#w(rBcivk@a_UPKWp"
    b"$X;Nr!>*CKM=aBQtDHwcSn=f&-`<(dzp{tW`(-grLnoEJoSq@b^urLh@QOPpzmC2-?^SiJy|d<QStNl)^?=@77j&OFi7q33}"
    b"j|No(Z?IQxMGuh0IV6bH&*O$j*QYSP8ABAo2<_@LF@PxwrtGcjJjp@*HI(aMYGDPd{b`HK&yTU#?(^@=|Hft<$BpGblr`nqg"
    b"V`>>#y@iG|vu1)xTtQLfZ5gCXXx(8N!hhCUfxRZR6&_1!wVPo+d3XuoR8lQ9`;DjX`Z*Xz*o1lmzDy<fSC{`Vg@k0}`"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._marching_cubes_lewiner')
    verts, options, captured, observed, before, buffer = reference_case(spec, np, original)
    bound = validate(spec, verts, options, captured, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, spec, np)


@pytest.mark.parametrize("api", ('mesh_surface_area',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'mesh_surface_area', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser = argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true');parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args();assert args.reference_only and sys.flags.optimize==0
    assert not any(n=='slimcv' or n.startswith('slimcv.')for n in sys.modules)
    args.output.mkdir();np,original,record = runtime()
    (args.output/'runtime.json').write_text(json.dumps(record,indent=2)+'\n')
    rows = []
    with(args.output/'journal.jsonl').open('x')as journal:
        for spec in CASES:
            verts,options,captured,observed,before,selected_buffer = reference_case(spec,np,original)
            result,error,messages,checks = observed
            raw = dict(id=spec['id'],spec=spec,input_before=before,input_after=dict(verts=encode(verts,np),faces=encode(options['faces'],np)),
                       actual_intermediates=captured,buffer=selected_buffer,result=encode(result,np),error=error,warnings=messages,checks=checks)
            journal.write(json.dumps(raw)+'\n');journal.flush()
            bound = validate(spec,verts,options,captured,observed,np)
            if error is None:compare(result,result,bound,spec,np)
            rows.append(dict(id=spec['id'],error=error,warnings=messages,allowance=bound))
    assert not any(n=='slimcv' or n.startswith('slimcv.')for n in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(rows),returns=sum(r['error']is None for r in rows),
        errors=sum(r['error']is not None for r in rows),native_calls=0,anonymous_intermediate_replays=0,rows=rows),indent=2)+'\n')
    print('original-only',len(rows),'PASS',flush=True)


if __name__=='__main__':main()
