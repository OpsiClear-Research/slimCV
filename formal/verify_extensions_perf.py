"""Freeze or compare single-worker CPU timings of the installed SlimCV extensions."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

if __package__:
    from . import verify_pipeline_perf as pipeline
    from .pipeline_evidence import _loaded_binary_sha256, _require
    from .verify_gaussian_perf import _Parser, _prepare_receipt
else:
    import verify_pipeline_perf as pipeline
    from pipeline_evidence import _loaded_binary_sha256, _require
    from verify_gaussian_perf import _Parser, _prepare_receipt

EXTRA_CASES = ('fft_prime', 'spatial_boundary_128', 'spatial_boundary_1024', 'spatial_boundary_4096')
_NAMES = ('calib3d', 'fft', 'linalg', 'optimize', 'spatial', 'tracking', 'vision3d', *EXTRA_CASES)
_PRECONDITION_NS = 100_000_000
_WARMUPS, _REPEAT = 7, 15
_TARGET_NS, _MAX_BATCH = 20_000_000, 65536
_LIMIT = pipeline.POLICY['max_baseline_ratio']
_SPREAD = pipeline._STABILITY_LIMITS['max_shared_p75_over_p25']


def _protocol():
    def digest(path):
        return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()

    driver = Path(__file__)
    return dict(clock='perf_counter_ns', workers=1, blas_threads=1, precondition_ns=_PRECONDITION_NS,
                warmups=_WARMUPS, repeat=_REPEAT, target_batch_ns=_TARGET_NS, max_batch=_MAX_BATCH,
                max_baseline_ratio=_LIMIT,
                max_timing_spread=_SPREAD, driver_sha256=digest(driver),
                workload_sha256=digest(driver.with_name('extension_workloads.py')))


def _samples(samples, count, name):
    _require(isinstance(samples, list) and len(samples) == count and
             all(type(ns) is int and 0 < ns < (1 << 63) for ns in samples), f'{name}: invalid timing samples')
    return samples


def _batch_size(row, frozen):
    warmups = _samples(row['warmup_ns'], _WARMUPS, row['name'])
    if frozen is not None:
        return frozen['batch_size']
    return min(_MAX_BATCH, math.ceil(_TARGET_NS / median(warmups)))


def _assess(rows, reference=None):
    """Replay batch totals. A faster candidate never lowers the frozen budget."""
    _require(isinstance(rows, list) and len(rows) == len(_NAMES), 'incomplete extension workload evidence')
    metrics, failures = {}, []
    for index, name in enumerate(_NAMES):
        row = rows[index]
        _require(row['name'] == name and row['correct'] is True, f'{name}: wrong or unverified workload')
        batch = row['batch_size']
        frozen = reference[index] if reference is not None else None
        _require(type(batch) is int and batch == _batch_size(row, frozen), f'{name}: inconsistent batch size')
        samples = _samples(row['batch_samples_ns'], _REPEAT, name)
        total = median(samples)
        metrics[f'{name}_median_ns'] = total / batch
        spread = pipeline._spread(samples)
        if spread > _SPREAD:
            failures.append(f'{name}: unstable warm timings (p75/p25 {spread} > {_SPREAD})')
        if frozen is not None:
            # Equal batch sizes cancel before rounding the per-call durations.
            old = median(frozen['batch_samples_ns'])
            metrics[f'{name}_baseline_ns'] = old / batch
            ratio = metrics[f'{name}_ratio'] = total / old
            if ratio > _LIMIT:
                failures.append(f'{name}: regression vs baseline ({ratio}x > {_LIMIT}x)')
    return metrics, failures


def _baseline(path, report):
    prior = json.loads(path.read_text(encoding='utf-8'))
    _require(isinstance(prior, dict) and prior.get('mode') == 'freeze' and prior.get('passed') is True
             and prior.get('failures') == [], 'expected a passing frozen extension baseline')
    _require(prior.get('frozen_sha256') == pipeline._frozen_digest(prior), 'incorrect frozen baseline SHA-256')
    for field in ('kind', 'schema_version', 'backend', 'protocol', 'host'):
        _require(prior.get(field) == report[field], f'incompatible baseline {field}')
    pipeline._check_digest(prior.get('binary_sha256'), 'baseline binary')
    _require(datetime.fromisoformat(prior['measured_utc']).tzinfo is not None, 'missing baseline timestamp')
    metrics, failures = _assess(prior['rows'])
    _require(not failures, 'invalid baseline: ' + '; '.join(failures))
    _require(metrics == prior['metrics'], 'baseline metrics disagree with raw samples')
    return prior


def _sample(run, check, batch, samples):
    start = perf_counter_ns()
    for _ in range(batch - 1):
        run()
    result = run()
    samples.append(perf_counter_ns() - start)
    check(result)  # Validate the actual last return value, never charge the oracle.


def _verify(report, baseline):
    os.environ.update(SLIMCV_PIPELINE_BACKEND='cpu', OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1',
                      OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    os.environ.pop('SLIMCV_TUNING_PATH', None)
    import numpy as np
    import slimcv as cv

    cv.set_num_threads(1)
    _require(cv.get_num_threads() == 1, 'single-worker cap unavailable')
    if __package__:
        from .extension_workloads import cases
    else:
        from extension_workloads import cases

    profile = json.loads(cv.hardware_report())
    host = report['host'] = dict(key=profile['key'], simd=profile['simd'], affinity=pipeline._affinity(),
                                 os=sys.platform, arch=platform.machine(), python=platform.python_version(),
                                 numpy=np.__version__, openmp=cv._core.has_openmp,
                                 disable_simd=os.environ.get('SLIMCV_DISABLE_SIMD'),
                                 node_sha256=hashlib.sha256(platform.node().encode()).hexdigest())
    _require(host['affinity'], 'cannot observe inherited CPU affinity')
    report.update(binary_sha256=_loaded_binary_sha256(cv._core.__file__), slimcv=cv.__version__,
                  measured_utc=datetime.now(timezone.utc).isoformat())
    reference = None
    if baseline:
        report['baseline'] = _baseline(baseline, report)
        reference = report['baseline']['rows']
    for index, (expected, (name, run, check)) in enumerate(zip(_NAMES, cases(), strict=True)):
        _require(name == expected, f'expected {expected}, got {name}')
        row = dict(name=name, correct=False, warmup_ns=[], batch_samples_ns=[])
        report['rows'].append(row)
        # Pay first-use costs before sustaining this workload for a fixed window.
        # Neither the window nor the sample count depends on observed variability.
        check(run())
        until = perf_counter_ns() + _PRECONDITION_NS
        while perf_counter_ns() < until:
            run()
        for _ in range(_WARMUPS):
            _sample(run, check, 1, row['warmup_ns'])
        batch = row['batch_size'] = _batch_size(row, reference[index] if reference is not None else None)
        for _ in range(_REPEAT):
            _sample(run, check, batch, row['batch_samples_ns'])
        row['correct'] = True
    report['metrics'], report['failures'] = _assess(report['rows'], reference)
    _require(cv.get_num_threads() == 1 and pipeline._affinity() == host['affinity'],
             'worker cap or CPU affinity changed during measurement')


def main(argv=None):
    parser = _Parser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--freeze-baseline', type=Path, help='create a new passing reference, never replace one')
    modes.add_argument('--baseline', type=Path, help='frozen same-host reference')
    parser.add_argument('--receipt', type=Path, help='comparison evidence, including failed measurements')
    report = dict(kind='extensions_perf', schema_version=1, backend='cpu', passed=False, rows=[], metrics={}, failures=[])
    output = None
    try:
        args = parser.parse_args(argv)
        if args.freeze_baseline:
            _require(not args.receipt, '--freeze-baseline replaces --receipt')
            _require(not args.freeze_baseline.exists() and not args.freeze_baseline.is_symlink(),
                     'frozen baseline already exists')
        else:
            _require(args.receipt, 'supply --baseline and --receipt, or --freeze-baseline')
            output = _prepare_receipt(args.receipt, args.baseline)
            _require(args.baseline and args.baseline.is_file(), 'comparison requires an existing --baseline')
        report.update(mode='freeze' if args.freeze_baseline else 'compare', protocol=_protocol())
        _verify(report, args.baseline)
        report['passed'] = not report['failures']
        if args.freeze_baseline and report['passed']:
            report['frozen_sha256'] = pipeline._frozen_digest(report)
            output = args.freeze_baseline
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError,
            OverflowError, AttributeError, AssertionError, MemoryError) as exc:
        last = report['rows'][-1] if report['rows'] else None
        label = f"{last['name']}: " if last and not last['correct'] else ''
        report['failures'].append(f'{label}{type(exc).__name__}: {exc}')
        report['passed'] = False
    if output:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('x', encoding='utf-8') as stream:
                json.dump(report, stream, allow_nan=False, separators=(',', ':'))
        except (OSError, ValueError) as exc:
            report['failures'].append(f'cannot save receipt: {exc}')
            report['passed'], output = False, None
    summary = dict(passed=report['passed'], metrics=report['metrics'], receipt=str(output) if output else None)
    if not report['passed']:
        summary['failures'] = report['failures']
    print(json.dumps(summary, allow_nan=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
