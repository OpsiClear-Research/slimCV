"""Polygon membership, approximation and subdivision."""
import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
import pytest
if __package__:
    from .polygon_cases import APIS,STAGES,UNASSESSED,cases,fixture
    from .test_moments_public import original_runtime,metadata
    from .test_moments_derived_public import observe,result_record
else:
    from polygon_cases import APIS,STAGES,UNASSESSED,cases,fixture
    from test_moments_public import original_runtime,metadata
    from test_moments_derived_public import observe,result_record
CASES=cases()
PRIMARY_SOURCE_PINS={
 'src/skimage/measure/pnpoly.py':'8e3fe4a6fc6bde58a986606a879182b2d056deaadfa9bcb0c541d1fd49d48162',
 'src/skimage/measure/_pnpoly.pyx':'ce74f71025a896a789153dfd136d412578be30b5566cccb6b8a64293d36627bc',
 'src/skimage/_shared/geometry.pyx':'889ee7d70fccf6ef3dd70054e592e87a4dc0f48aa83755b53c7c0ec95d7256c8',
 'src/skimage/_shared/geometry.pxd':'7188fa98f18e517eb226e4d8a11edbd2e35a8c9119861e132ccf515c8667959c'}


def runtime():
    np,_,record=original_runtime();original=importlib.import_module('skimage.measure.pnpoly')
    raw=Path(original.__file__).read_bytes()
    assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==PRIMARY_SOURCE_PINS['src/skimage/measure/pnpoly.py']
    binary=Path(importlib.import_module('skimage.measure._pnpoly').__file__)
    record.update(polygon_primary_source_pins=PRIMARY_SOURCE_PINS,
                  polygon_wrapper_raw_sha256=hashlib.sha256(raw).hexdigest(),
                  polygon_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    return np,original,record


def encode(value,np):
    if isinstance(value,(np.ndarray,np.generic)):return result_record(value)
    if isinstance(value,dict):return {k:encode(v,np)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v,np)for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    return repr(value)


def validate(spec,observed,np):
    result,error,_,checks=observed
    assert checks==dict(state_unchanged=True,input_unchanged=True)
    if error is not None:return
    assert type(result)is np.ndarray
    if spec['api']=='grid_points_in_poly':
        assert result.ndim==2 and result.dtype in(np.dtype('bool'),np.dtype('uint8'))
        assert np.all(result<=3)
    else:assert result.ndim==1 and result.dtype.kind in'bu'and np.all(result<=1)


def compare(actual,expected,np):
    assert metadata(actual)==metadata(expected)
    np.testing.assert_array_equal(actual,expected)
    assert actual.tobytes()==expected.tobytes()


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-rlpOOKl{6ovl_>mWH$&9vROQnyvrO*D#}<R-Dkxu(YCp|=0M1egXAUNfMki({0<2llzgHYU6C(~FE^7ta;XBco4#{3DT;y"
    b"pJ<Zw4ThoUyG?XnZ19Scw#Dq2t=6u(#w0Aocp9tt|XR*mvUdP5tKAUn}#+qt%ljqX8C+j@vzA(%)zO836V+Uzcz^#ZHUQAN5"
    b"0{9siO6fatAX=ilSI)!`B**`7Q<N0tK1Qv{8X2`}wUFBi$>kcs+&;8(u3`>B{WMwrcfQW_OAx-Fl-NUgFBtA(P&EcsJ-B%yq"
    b"U>uSbwshrtLcOS6kK9S13Cc`}LfKaU||Dc$vkqn-&AVr}npAw|4WlE*NWu+(b91HWUmi`=Q<gow0z^T4CCGTkYi>^L4|A>JD"
    b"6E*88myrSbLYmN2lCT};?bfTvp!kWThFc=I5gTY`h7z_r3!C){L3<iV2U@#aA27|$1Fc=I5gTY`h7z_r3!C){L3<iV2U@#aA"
    b"27~Xxm#Be_RjYZg5SoX{W1b!Ga-G{-snXirXt^L=jxtC}ZeC`T$BKkSg|L&V<6hy0s~IwP^>Ul^(`6?tbi*uPMwICC?Co~0L"
    b"xb+SI5qi0cQteqWmI(|O7S>hRx2#k7bQ34XVr19aMPHIROf2M*4tGzV5xbn{(-AJ0>+xdZ2(N>sL$x7(edpURdkMK+DNDN<i"
    b"}eXo%hN6E_FhG(_d=8-{-ErI;X_=ku?kQDeHa{9aA@Wt&Mb-YTr&#d$GL0L0bM_4qEQW%KYqmUlVp}*FK3NPpLk;>Rx|*&5>"
    b"GToYA2BH2nSpJAsD8"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure')
    image, options, events = fixture(spec, np)
    observed = observe(getattr(original, spec['api']), image, options, spec['policy'], np)
    validate(spec, observed, np)
    bound = None
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, np)


@pytest.mark.parametrize("api", APIS)
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'polygon', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert args.reference_only and sys.flags.optimize==0
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    args.output.mkdir();np,original,record=runtime();(args.output/'runtime.json').write_text(json.dumps(record,indent=2)+'\n')
    rows=[]
    with(args.output/'journal.jsonl').open('x')as journal:
        for spec in CASES:
            image,options,events=fixture(spec,np);before=encode((image,options),np)
            observed=observe(getattr(original,spec['api']),image,options,spec['policy'],np)
            result,error,messages,checks=observed
            raw=dict(id=spec['id'],spec=spec,input_before=before,input_after=encode((image,options),np),
                     result=encode(result,np),error=error,warnings=messages,checks=checks,events=events)
            journal.write(json.dumps(raw)+'\n');journal.flush();validate(spec,observed,np)
            if error is None:compare(result,result,np)
            rows.append(dict(id=spec['id'],error=error,warnings=messages))
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(rows),returns=sum(r['error']is None for r in rows),
        errors=sum(r['error']is not None for r in rows),native_calls=0,rows=rows),indent=2)+'\n')
    print('original-only',len(rows),'PASS',flush=True)


if __name__=='__main__':main()

@pytest.mark.parametrize('degree', range(1, 8))
@pytest.mark.parametrize('closed', [True, False])
@pytest.mark.parametrize('preserve_ends', [True, False])
def test_subdivision(degree, closed, preserve_ends):
    import importlib.util
    import numpy as np
    from slimcv.measure import subdivide_polygon
    data = np.array([[0,0], [2,0], [4,2], [4,4], [3,6], [1,5], [0,3]], dtype='>i4')
    if closed:
        data = np.vstack((data, data[0]))
    out = subdivide_polygon(data, degree, preserve_ends)
    if closed:
        np.testing.assert_array_equal(out[0], out[-1])
        assert out.shape == (2*(len(data)-1)+1, 2)
    elif preserve_ends:
        np.testing.assert_array_equal(out[[0,-1]], data[[0,-1]])
    assert np.all(out >= data.min(axis=0)) and np.all(out <= data.max(axis=0))
    if importlib.util.find_spec('skimage'):
        from skimage.measure import subdivide_polygon as original
        np.testing.assert_array_equal(out, original(data, degree, preserve_ends))


@pytest.mark.parametrize('degree', [2., 7., 2.5, 8, [], None])
def test_subdivision_degree_keys(degree):
    import importlib.util
    import numpy as np
    from slimcv import measure

    data = np.arange(16).reshape(8, 2)
    functions = [measure.subdivide_polygon]
    if importlib.util.find_spec('skimage'):
        from skimage import measure as upstream
        functions.append(upstream.subdivide_polygon)
    for subdivide in functions:
        if degree in (2., 7.):
            np.testing.assert_array_equal(subdivide(data, degree), measure.subdivide_polygon(data, int(degree)))
        else:
            with pytest.raises(TypeError if isinstance(degree, list) else ValueError):
                subdivide(data, degree)


@pytest.mark.parametrize('count', [0, 1])
def test_subdivision_empty_curve(count):
    import importlib.util
    import numpy as np
    from slimcv import measure

    data = np.zeros((count, 2), dtype=float)
    with pytest.raises(IndexError):
        measure.subdivide_polygon(data)
    if importlib.util.find_spec('skimage'):
        from skimage import measure as upstream
        with pytest.raises(IndexError):
            upstream.subdivide_polygon(data)


@pytest.mark.parametrize('dtype', ['float32', 'float64', 'int32'])
def test_approximate_polygon(dtype):
    import importlib.util
    import numpy as np
    from slimcv.measure import approximate_polygon
    data = np.array([[0,0],[0,1],[0,3],[1,3],[3,3],[3,1],[3,0]],dtype=dtype)
    assert approximate_polygon(data, 0) is data
    expected = data[[0,2,4,6]]
    np.testing.assert_array_equal(approximate_polygon(data,.2), expected)
    if importlib.util.find_spec('skimage'):
        from skimage.measure import approximate_polygon as original
        np.testing.assert_array_equal(approximate_polygon(data,.2), original(data,.2))
