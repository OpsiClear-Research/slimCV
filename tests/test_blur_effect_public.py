"""Blur estimates for axis, boundary and reducer inputs."""
import argparse
import base64
import contextlib
import hashlib
import importlib
import inspect
import io
import json
from pathlib import Path
import sys
import zlib

import pytest
if __package__:
    from .blur_effect_cases import API, STAGES, UNASSESSED, cases, fixture
    from .test_moments_public import original_runtime
    from .test_moments_derived_public import observe, result_record
else:
    from blur_effect_cases import API, STAGES, UNASSESSED, cases, fixture
    from test_moments_public import original_runtime
    from test_moments_derived_public import observe, result_record

CASES = cases()
SOURCE_SHA256 = '9a182f2d5ba039f428de223f664536ff3711555987121dbc3311217d58dcf280'
PYTHON_SOURCE_PINS = {
    'skimage.filters.edges': '315283a873217dadbe9886fce38039e99d53dc109823c183cef12f6f24b84091',
    'skimage.color.colorconv': 'fc5f49ac194c229325f21ddbe4c49f7df4307b9627dfbb5fcd2825133144fdfe',
    'skimage.util.dtype': 'd4f99f88966e4d0dbbe80a3c0b8acb3890644cc5fbfb707ba9b5a90e9119e627',
    'skimage._shared.utils': 'b0a232570c8e990ab76cd6fe6f54a67161a691214dbf6c529656e13a799eb1f1',
}
SCIPY_SOURCE_PINS = {
    '1.15.3': {'scipy.ndimage._filters': 'e821fbd5ae150dc9fdb616ae5a213504904e5416febcde421739f3fe52769c0c',
               'scipy.ndimage._ni_support': 'c1e60b92002969fd161b9e1d92cc499c5118d93a024fd3b75cd3f8778a69a453'},
    '1.18.1': {'scipy.ndimage._filters': 'b90b80d80d038859966aad1b775431fec16f4d45b79150eb8ca385d769584223',
               'scipy.ndimage._ni_support': 'd49a55e974b2bcc3fafaba8a1c7101adcf3745a5640f3ca704794eebbdac7336'},
}
INTERMEDIATES = ('filt_im', 'im_sharp', 'im_blur', 'T', 'M1', 'M2')


def runtime():
    np, _, record = original_runtime()
    original = importlib.import_module('skimage.measure._blur_effect')
    path = Path(original.__file__)
    raw = path.read_bytes()
    assert hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == SOURCE_SHA256
    additional = {}
    for name, pin in {**PYTHON_SOURCE_PINS, **SCIPY_SOURCE_PINS[record['scipy']]}.items():
        source_path = Path(importlib.import_module(name).__file__)
        source_bytes = source_path.read_bytes()
        assert hashlib.sha256(source_bytes.replace(b'\r\n', b'\n')).hexdigest() == pin, name
        additional[name] = dict(path=str(source_path), raw_sha256=hashlib.sha256(source_bytes).hexdigest(),
                                canonical_lf_sha256=pin)
    record.update(blur_source=dict(path=str(path), raw_sha256=hashlib.sha256(raw).hexdigest(),
                                   canonical_lf_sha256=SOURCE_SHA256),
                  additional_sources=additional,
                  policy='Exact stage/public metadata and words; only declared provider NaNs use masks')
    return np, original, record


def encode(value, np):
    if isinstance(value, (np.ndarray, np.generic)):
        return result_record(value)
    if isinstance(value, dict):
        return {key: encode(item, np) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return dict(container=type(value).__name__, items=[encode(item, np) for item in value])
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return 'callable:' + getattr(value, '__name__', type(value).__name__)


def captured_call(call, image, options, policy, np):
    lines, first = inspect.getsourcelines(call)
    append_lines = [first+i for i, line in enumerate(lines) if 'B.append(' in line]
    assert len(append_lines) == 1, 'literal per-axis append is the passive observation point'
    captured = []
    prior = sys.gettrace()
    def trace(frame, event, arg):
        if frame.f_code is call.__code__:
            if event == 'line' and frame.f_lineno == append_lines[0]:
                local = frame.f_locals
                captured.append(dict(axis=local['ax'], **{
                    name: encode(local[name], np) for name in INTERMEDIATES}))
            return trace
        return None
    stdout = io.StringIO()
    sys.settrace(trace)
    try:
        with contextlib.redirect_stdout(stdout):
            observed = observe(call, image, options, policy, np)
    finally:
        sys.settrace(prior)
    return captured, stdout.getvalue(), observed


def compare_records(actual, expected, nan_mask, np):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        if 'raw_c_zlib_base64' in expected:
            assert actual['metadata'] == expected['metadata'], 'stage/result metadata differs'
            a = zlib.decompress(base64.b64decode(actual['raw_c_zlib_base64']))
            e = zlib.decompress(base64.b64decode(expected['raw_c_zlib_base64']))
            dtype = np.dtype(expected['metadata'][2])
            if nan_mask and dtype.kind == 'f':
                av, ev = np.frombuffer(a, dtype=dtype), np.frombuffer(e, dtype=dtype)
                am, em = np.isnan(av), np.isnan(ev)
                assert np.array_equal(am, em), 'provider NaN masks differ'
                # Only NaN words may differ. Finite/Inf/signed-zero bytes stay exact.
                aw = np.frombuffer(a, dtype=np.uint8).reshape(-1, dtype.itemsize)
                ew = np.frombuffer(e, dtype=np.uint8).reshape(-1, dtype.itemsize)
                assert aw[~em].tobytes() == ew[~em].tobytes(), 'non-NaN words differ'
            else:
                assert a == e, 'stage/result words differ'
            return
        for key in expected:
            compare_records(actual[key], expected[key], nan_mask, np)
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            compare_records(a, e, nan_mask, np)
    else:
        assert actual == expected


def validate(spec, captured, observed, np):
    result, error, _, checks = observed
    assert checks == dict(state_unchanged=True, input_unchanged=True)
    assert (error is None) == (spec['outcome'] == 'return'), (spec['id'], error)
    assert [row['axis'] for row in captured] == list(range(len(captured)))
    if spec['route'] == 'native':
        assert captured, spec['id']
    if error is None:
        assert isinstance(result, (list, np.floating)), (spec['id'], type(result))
    for row in captured:
        shape = row['filt_im']['metadata'][4]
        assert all(size > 0 for size in shape)
        assert all(row[name]['metadata'][4] == shape for name in ('im_sharp', 'im_blur', 'T'))
        assert row['M1']['metadata'][4] == row['M2']['metadata'][4] == ()


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-ozoJ8#=C5P<)SXA9s%rm3P!hh{E{qDzqBNFE)c6eUoUW2fkUuN>HpV^Iz)Z3OSrz3=#U5h47ch4l?2&K6%DL+}0aaq-p4#"
    b"q#lKxsYll83@KI&UDG`;%Rvh8E!5}QD#VvK!A!WPqLzSA;}CUIIg({sx>!;jk#%Ctx|v$keg)IRzYs-989HRhOMe;d<MgnGJ"
    b"*>j)LJF4F@D2E1B6><*Qi!X^9eHRq6I@LLMiGTSr%<<w$5P8pycAS<Pz;Pc!))40$y`uxE=`_w9xxhV2sT{)8aSy9>2ex1}P"
    b"8wrccGgUAa9%UBY$_7jcWR!(0JVMF<Eg*BT7ZpcssUFh^-0z`IRAGtXi$P4N3UY>f#FB$&gh*nrW{rMpTbZdBn1XtLiqs*>@"
    b"wpu>#OEQ`KXb+!Smlt8T2l-`E(^Wr9KUCg@531tLvRcWith^n12K37e~veHV$L5u2R|Gl_inwNs!71kq^bE{;M2tcBZ<yd7P"
    b"o>N67p{RspmY`A@D)e=`KTN`$b8;mrVt^_z_#q}Oq=YdPuNa%|E)P$nZbFwJq*-u;x}62Oy6t^-EEsCvKh5=+?WS6L#RPI%*"
    b">Q^{7xvj?ey~*9YlQCBpF-<vi0@YSL*=f_Ry8RpU`d7*4|?R03)^APnIR4CEtZRiLo>Rt`Oyr8be{VWO|LP(M_6V(8@VnkVV"
    b"RICe$}|gKh>BW%vv)lB?U>vTB|JBCrBeB_*Hxi85?nVk23e~7l<L-JfC@U4&To{Bv<1oaB1J-d8hsw4rhteS}#I2Ak#@dgD%"
    b"*4VAreA#2Wm44S2$Fmm=19m+oiqw%A12zrQf9L#CU$^|+gSg1GMDdGal#=v1FB@Mj1CeE~byUC0fmk;ow_MLsJhk<Pv1lqJW"
    b"pdl;P4-kfGLZicqn;-`Xd%W%S|qewTn95xd&Eky8suzY%}R#a$SQffd7by3d${sS6D;a~"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._blur_effect')
    image, options, events = fixture(spec, np)
    captured, stdout, observed = captured_call(original.blur_effect, image, options, spec['policy'], np)
    validate(spec, captured, observed, np)
    bound = None
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare_records(encode(actual, np), encode(expected, np), spec['nan_mask'], np)


@pytest.mark.parametrize("api", ('blur_effect',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'blur_effect', reference_measure_case,
                          compare_public_result, STANDALONE)


@pytest.mark.parametrize("dtype,window,buffer", [
    ("float32", 6, 128), ("float64", 11, 512), ("float64", 1, 64),
])
def test_cropped_axis_scores_match_numpy_reduction_order(dtype, window, buffer):
    import numpy as np
    from slimcv import measure
    original = pytest.importorskip("skimage.measure")

    # The 101-column crop straddles iterator blocks. Width one must still
    # perform the rolling update, which can lose low bits through cancellation.
    image = np.random.default_rng(482).normal(size=(41, 208)).astype(dtype)[::-1, ::2]
    if window == 1:
        image[::3, 0] = 2.**60
    previous = np.setbufsize(buffer)
    try:
        expected = original.blur_effect(image, window, reduce_func=None)
        actual = measure.blur_effect(image, window, reduce_func=None)
    finally:
        np.setbufsize(previous)
    assert type(actual) is list
    assert [(type(v), v.tobytes()) for v in actual] == [(type(v), v.tobytes()) for v in expected]


def test_finite_blur_reduction_overflow_precedes_reducer():
    import numpy as np
    from slimcv import measure

    # The means and each Sobel value are finite; the cropped sum overflows.
    image = np.full((17, 19), np.finfo(np.float64).max / 16)
    image[2::4] *= -1
    image[3::4] *= -1
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow"):
        measure.blur_effect(image, 3, reduce_func=lambda scores: pytest.fail("reduced after overflow"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.reference_only and sys.flags.optimize == 0
    assert not any(name == 'slimcv' or name.startswith('slimcv.') for name in sys.modules)
    args.output.mkdir()
    np, original, record = runtime()
    (args.output/'runtime.json').write_text(json.dumps(record, indent=2)+'\n')
    rows = []
    with (args.output/'journal.jsonl').open('x') as journal:
        for spec in CASES:
            image, options, events = fixture(spec, np)
            before = encode((image, options), np)
            captured, stdout, observed = captured_call(original.blur_effect, image, options, spec['policy'], np)
            result, error, messages, checks = observed
            row = dict(id=spec['id'], spec=spec, input_before=before,
                       input_after=encode((image, options), np), stages=captured,
                       result=encode(result, np), error=error, warnings=messages,
                       stdout=stdout, checks=checks, events=events)
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            validate(spec, captured, observed, np)
            rows.append(dict(id=spec['id'], error=error, warnings=messages, stages=len(captured)))
    assert not any(name == 'slimcv' or name.startswith('slimcv.') for name in sys.modules)
    summary = dict(cases=len(rows), returns=sum(row['error'] is None for row in rows),
                   errors=sum(row['error'] is not None for row in rows), native_calls=0, rows=rows)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('original-only', len(rows), 'PASS', flush=True)


if __name__ == '__main__':
    main()
