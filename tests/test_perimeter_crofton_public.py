"""Crofton perimeter estimates."""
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
    from .perimeter_crofton_cases import API, STAGES, UNASSESSED, cases, fixture, error_limit
    from .test_moments_public import original_runtime, metadata
    from .test_moments_derived_public import observe, result_record
else:
    from perimeter_crofton_cases import API, STAGES, UNASSESSED, cases, fixture, error_limit
    from test_moments_public import original_runtime, metadata
    from test_moments_derived_public import observe, result_record

CASES = cases()
SOURCE = 'skimage/measure/_regionprops_utils.py'
SOURCE_SHA256 = 'b659f6b7d84b8ca5df77242ad33fa1d893d7e103e182c957cd7cb3016cd14f21'


def runtime():
    np, _, record = original_runtime()
    path = Path(importlib.metadata.distribution('scikit-image').locate_file(SOURCE))
    raw = path.read_bytes()
    assert hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == SOURCE_SHA256
    record['crofton_source'] = dict(path=str(path), raw_sha256=hashlib.sha256(raw).hexdigest(),
                                   canonical_lf_sha256=SOURCE_SHA256)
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
        if event == 'return' and frame.f_code is original.perimeter_crofton.__code__:
            captured.update(h=frame.f_locals.get('h'), coefs=frame.f_locals.get('coefs'))
    sys.setprofile(capture)
    try: observed = observe(original.perimeter_crofton, image, options, spec['policy'], np)
    finally: sys.setprofile(prior)
    return image, options, events, captured, observed


def validate(spec, captured, observed, np):
    result, error, messages, checks = observed
    assert all(checks.values()), spec['id']
    if spec['outcome'] != 'source':
        assert (error is None) == (spec['outcome'] == 'return'), (spec['id'], error)
    h = captured.get('h')
    if h is not None:
        assert type(h) is np.ndarray and h.shape == (16,) and h.dtype == np.dtype(np.intp)
        assert np.all(h >= 0)
    if error is not None: return None
    assert type(result) is np.float64 and np.isfinite(result) and result >= 0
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
    b"c-pm>KX2PG5XHZX<`@up)W4!jhZgA4p+lD-!-+h(Y9!L7sU&XE?_S2S%~)ogB4#xD5kJ1iv+l&-*^<mi&TbYouG}Wivv=2e8"
    b"iuRu?0r{fSJyXJSw4HRoAavwaYilPf+|vbUH5u9(A!X1gxZm;njEUOs~|7LjLL+p_bMwu9aF8jj}RG1g-|k;GsWec2rQ@|=R"
    b"|3SY19!Y6-wnGnmjLn*K=ss1r_QOn?8IDSxUiJ$?F=0I7!~gpcW^|RgX)fafrn)JJo?gDw>YtY5br9&ang9B}JHZ=@S-h&TA"
    b"-hCfG5vX@bfa(3Yv(W<`tEn3%`11d%tgf>P8#bB}cqR6#qBPrP2cI>M76tBMQo(K)C&k9bgpI^s?L0A6B{m8l&@iI-Rep4wu"
    b"Rc!|YQM1U0(R5f+ONh%O0z$U0doLGz!Uv04)3??r17MZp*TVyo&E06<j%;XlIV#mn+v5QJlOC<Q5Ruw@l_%UtmXq6Ob>5lB0"
    b"k}^sAhN~0XL}m1_NeZ3(Na&ZER8p#+4XDszQfO-pDv4|N!UTu26I|>kxauuQ*BiZFxO)?G>W6c~P?VD85vMY!2dB@NdKy=o$"
    b"F}rF<n4Q!obA3_qC`zEP=Ap%$)Vcl^iCZ;xa3f@7X1gUME|jrykbxA5%ptV$iCq)(MM~I&5oDR&xNxSCEwn2@6qbyXXd#U`)"
    b"yOszE0ZpV~FJ|-}Sn8u{6k83x%If1TBO4u5B4q4!d0sxWkSKpwf)1fgTnsYwmhQvAPRCCXwY5sFkdpQ+>BOsJz`#P5Z+i&^h"
    b"Sy%Mm+!IpX^(g6~myOX2^SeKGFyqx+GxBXv0T-8zf<mi^x{czM~-Z~J-n!8zNvliOGM&tD@mSxN"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._regionprops_utils')
    image, options, events, captured, observed = reference_case(spec, np, original)
    bound = validate(spec, captured, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, np)


@pytest.mark.parametrize("api", ('perimeter_crofton',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'perimeter_crofton', reference_measure_case,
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
                       coefficients=captured.get('coefs'), result=encode(expected, np), error=error,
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
