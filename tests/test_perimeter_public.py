"""Perimeter estimates for binary images."""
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
    from .perimeter_cases import API, STAGES, UNASSESSED, cases, fixture, error_limit
    from .test_moments_public import original_runtime, metadata
    from .test_moments_derived_public import observe, result_record
else:
    from perimeter_cases import API, STAGES, UNASSESSED, cases, fixture, error_limit
    from test_moments_public import original_runtime, metadata
    from test_moments_derived_public import observe, result_record

CASES = cases()
SOURCE = 'skimage/measure/_regionprops_utils.py'
SOURCE_SHA256 = 'b659f6b7d84b8ca5df77242ad33fa1d893d7e103e182c957cd7cb3016cd14f21'
SCIPY_PINS = {
    '1.15.3': {'scipy/ndimage/_morphology.py': '2c5f7580a25c1c85a80fd6ad87ff7e63b1e053041b03410baa0558be6d580160',
               'scipy/ndimage/_filters.py': 'e821fbd5ae150dc9fdb616ae5a213504904e5416febcde421739f3fe52769c0c'},
    '1.18.1': {'scipy/ndimage/_morphology.py': '5361c28977347a3bc4ba1240aea0b341a72a803498a5600506c9964a61eeb9ad',
               'scipy/ndimage/_filters.py': 'b90b80d80d038859966aad1b775431fec16f4d45b79150eb8ca385d769584223'},
}


def runtime():
    np, _, record = original_runtime()
    path = Path(importlib.metadata.distribution('scikit-image').locate_file(SOURCE))
    raw = path.read_bytes()
    assert hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == SOURCE_SHA256
    record['perimeter_source'] = dict(path=str(path), raw_sha256=hashlib.sha256(raw).hexdigest(),
                                   canonical_lf_sha256=SOURCE_SHA256)
    backend = {}
    for name, expected in SCIPY_PINS[record['scipy']].items():
        raw = Path(importlib.metadata.distribution('scipy').locate_file(name)).read_bytes()
        assert hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == expected
        backend[name] = dict(raw_sha256=hashlib.sha256(raw).hexdigest(), canonical_lf_sha256=expected)
    record['perimeter_backend_sources'] = backend
    return np, importlib.import_module('skimage.measure._regionprops_utils'), record


def encode(value, np):
    if isinstance(value, np.ndarray) and value.dtype.kind == 'O':
        assert all(type(item) is int for item in value.flat)
        return dict(metadata=metadata(value), values=value.tolist())
    if isinstance(value, (np.ndarray, np.generic)): return result_record(value)
    return value


def reference_case(spec, np, original):
    image, options, events = fixture(spec, np)
    captured = {}; prior = sys.getprofile()
    def capture(frame, event, arg):
        if event == 'return' and frame.f_code is original.perimeter.__code__:
            captured.update(h=frame.f_locals.get('perimeter_histogram'), coefs=frame.f_locals.get('perimeter_weights'), border=frame.f_locals.get('border_image'), codes=frame.f_locals.get('perimeter_image'))
    sys.setprofile(capture)
    try: observed = observe(original.perimeter, image, options, spec['policy'], np)
    finally: sys.setprofile(prior)
    return image, options, events, captured, observed


def validate(spec, captured, observed, np):
    result, error, messages, checks = observed
    assert all(checks.values()), spec['id']
    if spec['outcome'] != 'source':
        assert (error is None) == (spec['outcome'] == 'return'), (spec['id'], error)
    h = captured.get('h')
    if h is not None:
        assert type(h) is np.ndarray and h.ndim == 1 and 50 <= h.size <= 256 and h.dtype == np.dtype(np.intp)
        assert np.all(h >= 0)
    if error is not None: return None
    assert type(result) is np.float64 and np.isfinite(result) and result >= 0
    assert h.shape == (50,)
    return error_limit(h, captured['coefs'])


def compare(actual, expected, bound, np):
    assert type(actual) is type(expected) and metadata(actual) == metadata(expected)
    for mask in (np.isnan, np.isposinf, np.isneginf): assert bool(mask(actual)) == bool(mask(expected))
    if np.isfinite(expected):
        assert abs(float(actual)-float(expected)) <= bound
        if bound == 0: assert actual == expected and np.signbit(actual) == np.signbit(expected)


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-pns&5oNe5CGtJ;habY6Ngm2?4c|5QdK?l676A(hs0g5>BMX{t@`dYG(QcYVJjI<2%C@bV8-TWv_V^;qr)7l+8r2+-mOhjm"
    b"a}#AzR054`e_!i-Vr_BZ}k^@>S78t4IS%Fn@x$+sBvJG?0!Uy)3hfFerih@FSxoEb6Yl*8ADkgO^Zt_U-ePK+(A435trW$c5"
    b"xFd`J|4JY0@Vbt5aLTMBXQrhK)5)4zRi6a#;wmLSV7zvjr0(<~dtRP-%Q*l{?fpm(~t>TqwzxlE;c8&-&i70M0m1v!$1lD^D"
    b"Ajh4h-xp!Z@CI>NA`2YC`Y#IT|VMLIMO8H3n=Z@EabB=3XZuf&;T3gT=bZbBRsuR>h)#VkIBC^NyY#G<qi_{DT&*hF^Z_`u&"
    b"rmT<6*n?DBCb`I;HAmIzr4uhI#d~q~^!vtkbc?gO&zI^MAK^0W>%L6EI5EPYULFKS>V+-Sr>Q|cMkzZ7Udb5?5w$`e7d+x$S"
    b"d*zy@st;{(n#}IL*9mmDCBzBbA4qnJWLPsrv<_dVNG=e8-{$5}0!_wOVA@&{eTA~Y4@8!tn`!@j?x>j}abDg7nQ3GK-IeR;O"
    b"Jkg_{u-P$QX4q`LL^~+A#T{kVj!{SPKAGBa<4;M#P$UB$iBG{y!iLNIXUf{y<2Fb9iB3N``lyuId6|`(eOk0Y<+1Oo*EJhOW"
    b"1`v$F9dfzWv?sjF*WVeX{OjRhL+yaj5$J2+VW*wr+g9TdBLHAbN0)v~1iZtlYMDz5WTlCi|ilQkbb=<v0I-HY)%3Yy9;alJB"
    b"L%"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._regionprops_utils')
    image, options, events, captured, observed = reference_case(spec, np, original)
    bound = validate(spec, captured, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, np)


@pytest.mark.parametrize("api", ('perimeter',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'perimeter', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    assert args.reference_only and sys.flags.optimize == 0
    assert not any(name == 'slimcv' or name.startswith('slimcv.') for name in sys.modules)
    args.output.mkdir(); np, original, record = runtime()
    (args.output/'runtime.json').write_text(json.dumps(record, indent=2)+'\n')
    rows = []
    with (args.output/'journal.jsonl').open('x') as journal:
        for spec in CASES:
            image, options, events, captured, observed = reference_case(spec, np, original)
            expected, error, messages, checks = observed
            row = dict(id=spec['id'], spec=spec, input=encode(image, np), histogram=encode(captured.get('h'), np),
                       coefficients=encode(captured.get('coefs'), np), border=encode(captured.get('border'), np), codes=encode(captured.get('codes'), np), result=encode(expected, np), error=error,
                       warnings=messages, checks=checks, events=events)
            journal.write(json.dumps(row)+'\n'); journal.flush()
            bound = validate(spec, captured, observed, np)
            if error is None: compare(expected, expected, bound, np)
            rows.append(dict(id=spec['id'], error=error, warnings=messages, bound=bound))
    assert not any(name == 'slimcv' or name.startswith('slimcv.') for name in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(rows),
        returns=sum(row['error'] is None for row in rows), errors=sum(row['error'] is not None for row in rows),
        native_calls=0, rows=rows, unassessed=UNASSESSED), indent=2)+'\n')
    print('original-only', len(rows), 'PASS', flush=True)


if __name__ == '__main__': main()
