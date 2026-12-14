"""Calibrated Gaussian throughput, worker scaling and CUDA residency verification.

workers is a cap, not a claim about the selected team. peak_bytes is growth of
process peak RSS across the case (warmups, timed calls and output checks);
earlier high-water marks can hide reuse or smaller allocations. CPU scratch_bytes
is scheduled team workspace, not SDK-private storage. Neither measures CUDA VRAM.
CUDA timings are host wall time including API synchronization, not CUDA event
or pure kernel time. Resident samples reuse an upload; paired round trips include
one upload and every download. Both paths use the CUDA-only DeviceImage API.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from itertools import groupby
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import re
from statistics import median
import sys
from threading import Barrier
from time import perf_counter_ns

if __package__:
    from .gaussian_evidence import evidence, fast_error_bound, validate_evidence
    from .verify_pipeline_perf import POLICY, _STABILITY_LIMITS, _affinity, _frozen_digest, _quartile
else:
    from gaussian_evidence import evidence, fast_error_bound, validate_evidence
    from verify_pipeline_perf import POLICY, _STABILITY_LIMITS, _affinity, _frozen_digest, _quartile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_CAPS = (1, 4)
_CONTROLS = {'cpu': ('copy_1', 'add_1', 'copy_4', 'add_4'),
             'cuda': ('copy_1', 'add_1', 'roundtrip', 'resident_invert')}
_CONTROL_WARMUPS = 3
_PRECONDITION_NS = 100_000_000
_COPY_WORDS, _COPY_PASSES = 16 << 20, 8
_ADD_LANES, _ADD_PASSES = 1 << 18, 256
_ROUNDTRIPS, _INVERTS = 32, 256
_PHASES = ('before', 'after')
_TAPS = (5, 9, 17)
_PRECISIONS = ('precise', 'fast')
_BRANCHES = ('gaussian', 'shared', 'independent')
_TIMINGS = {'cpu': ('samples_ns',),
            'cuda': ('samples_ns', 'upload_ns', 'execute_ns', 'download_ns', 'host_samples_ns')}
_RATE = POLICY['max_baseline_ratio']
_RSS_ALLOWANCE = POLICY['max_cpu_peak_above_output_bytes']
_SCHEDULE = re.compile(r'\bhalo=(\d+) workers=(\d+) simd=(\S+) backend=(\S+) scratch_bytes=(\d+)\b')


def _protocol(quick):
    return {'version': 3, 'quick': quick, 'shape': [480, 672] if quick else [1080, 1920],
            'clock': 'perf_counter_ns: synchronous host wall time', 'peak': 'process peak RSS growth',
            'seed': 2026, 'repeat': 7 if quick else 15, 'warmups': 17, 'control_samples': 7,
            'control_warmups': _CONTROL_WARMUPS, 'control_precondition_ns': _PRECONDITION_NS,
            'copy_float32_words': _COPY_WORDS, 'copy_passes': _COPY_PASSES,
            'add_float32_lanes_per_worker': _ADD_LANES, 'add_passes': _ADD_PASSES,
            'cuda_roundtrips_per_sample': _ROUNDTRIPS, 'cuda_inverts_per_sample': _INVERTS,
            'control_clock': 'ns per fixed batch, first worker start to last finish after rendezvous',
            'host_controls': 'fresh spawned process per window, inherited affinity',
            'max_baseline_ratio': _RATE, 'rss_allowance_bytes': _RSS_ALLOWANCE,
            'min_rate_ratio': _STABILITY_LIMITS['min_rate_ratio'],
            'max_rate_ratio': _STABILITY_LIMITS['max_rate_ratio'],
            'max_control_spread': _STABILITY_LIMITS['max_control_p75_over_p25'],
            'max_timing_spread': _STABILITY_LIMITS['max_shared_p75_over_p25']}


def _matrix(backend):
    for taps in _TAPS:
        for precision in _PRECISIONS:
            for variant in (_CAPS if backend == 'cpu' else _BRANCHES):
                suffix = f'cap{variant}' if backend == 'cpu' else variant
                yield {'case': f'{precision}_{taps}tap_{suffix}', 'precision': precision, 'taps': taps,
                       'workers': variant if backend == 'cpu' else 1,
                       'branch': 'gaussian' if backend == 'cpu' else variant}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _samples(values, count, label):
    _require(isinstance(values, list) and len(values) == count and
             all(type(v) is int and v > 0 for v in values), f'{label}: invalid timing samples')
    return values


def _warnings(calibration, backend, protocol, prior=None, rows=()):
    """Check the raw windows, including both endpoints against frozen controls."""
    controls = _CONTROLS[backend]
    warnings = []
    for phase, window in calibration.items():
        _require(set(window) == set(controls), f'{phase}: incomplete calibration')
        for name, times in window.items():
            label = f'{phase} {name}'
            _samples(times, protocol['control_samples'], label)
            if _quartile(times, upper=True) > protocol['max_control_spread'] * _quartile(times):
                warnings.append(f'{label}: unstable calibration spread')
            references = {} if phase == 'before' else {'before': calibration['before']}
            if prior is not None:
                references['baseline'] = prior['stability']['calibration']['before']
            for source, reference in references.items():
                ratio = median(reference[name]) / median(times)
                if not protocol['min_rate_ratio'] <= ratio <= protocol['max_rate_ratio']:
                    warnings.append(f'{label}: calibration rate {ratio:.3g}x {source}')
    # A wide baseline p75 can hide a real slowdown. Do not freeze or compare
    # such a distribution even if the independent controls themselves passed.
    for row in rows:
        for name in _TIMINGS[backend]:
            times = _samples(row[name], protocol['repeat'], row['case'])
            if _quartile(times, upper=True) > protocol['max_timing_spread'] * _quartile(times):
                warnings.append(f"{row['case']} {name}: unstable timing spread")
    return warnings


def _schedule(explain, spec):
    matches = _SCHEDULE.findall(explain)
    _require(len(matches) == 1 and 'fallback' not in explain and
             set(re.findall(r'\bbackend=(\S+)', explain)) == {'cpu'} and
             set(re.findall(r'\bprecision=(\S+)', explain)) == {spec['precision']},
             f"{spec['case']}: missing or conflicting CPU execution evidence")
    radius, team, simd, backend, scratch = matches[0]
    _require(2 * int(radius) + 1 == spec['taps'] and 1 <= int(team) <= spec['workers'],
             f"{spec['case']}: wrong radius or worker cap exceeded")
    return backend, simd, int(scratch)


def _compare(label, times, old):
    # A sustained loss, not a single outlier or a fixed speedup target.
    if _quartile(times) > _RATE * _quartile(old, upper=True):
        raise ValueError(f'{label}: sustained timing regression vs baseline')


def _assess(report, prior=None):
    """Replay controls, memory accounting, schedules and per-case comparisons."""
    backend, protocol = report['backend'], report['protocol']
    _require(backend in ('cpu', 'cuda') and type(protocol['quick']) is bool and
             type(protocol['version']) is int and protocol == _protocol(protocol['quick']),
             'incompatible Gaussian protocol')
    host = report['hardware']
    _require(re.fullmatch('[0-9a-f]{16}', host['key']) and re.fullmatch('[0-9a-f]{64}', host['node_sha256'])
             and host['affinity'] and all(type(i) is int and i >= 0 for i in host['affinity'])
             and all(isinstance(host[k], str) and host[k] for k in ('arch', 'os', 'numpy', 'python', 'simd')),
             'missing hardware identity')
    if backend == 'cpu':
        _require(host['openmp'] is True, 'worker scaling requires OpenMP')
    else:
        gpu = host['gpu']
        _require(type(gpu['ordinal']) is int and gpu['ordinal'] == 0 and
                 re.fullmatch('[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}', gpu['uuid']) and
                 gpu['name'] and type(host['driver_api_version']) is int and host['driver_api_version'] > 0,
                 'missing CUDA device identity')
    _require(re.fullmatch('[0-9a-f]{64}', report['input_sha256']), 'invalid input digest')
    maximum = report['max_abs_input']
    _require(type(maximum) is float and 0 < maximum < 1, 'invalid float32 input magnitude')
    if prior is not None:
        for key in ('hardware', 'protocol', 'backend', 'input_sha256', 'max_abs_input'):
            _require(report[key] == prior[key], f'incompatible baseline {key}')
    stability = report['stability']
    windows = stability['calibration']
    _require(set(windows) == set(_PHASES), 'missing calibration window')
    distributions = report['rows'] if report['baseline']['mode'] != 'none' else ()
    warnings = _warnings(windows, backend, protocol, prior, distributions)
    _require(stability['valid'] is True and stability['warnings'] == [] and not warnings,
             'unstable calibration: ' + '; '.join(warnings))

    repeat = protocol['repeat']
    pixels = math.prod(protocol['shape'])
    frame = pixels * 4
    rows = report['rows']
    metrics = {}
    reference = {}
    for index, (spec, row) in enumerate(zip(_matrix(backend), rows, strict=True)):
        label = spec['case']
        _require(all(type(row[k]) is type(v) and row[k] == v for k, v in spec.items()) and
                 row['passed'] is True and row['backend'] == backend, f'{label}: wrong case or backend')
        samples = _samples(row['samples_ns'], repeat, label)
        elapsed = median(samples)
        _require(type(row['median_ns']) is int and row['median_ns'] == elapsed,
                 f'{label}: median disagrees with samples')
        for field in ('reference_sha256', 'output_sha256', 'gaussian_sha256', 'precise_sha256'):
            _require(re.fullmatch('[0-9a-f]{64}', row[field]), f'{label}: missing {field}')
        _require(row['output_sha256'] == row['reference_sha256'] and
                 (row['gaussian_sha256'] == row['precise_sha256']) == (spec['precision'] == 'precise'),
                 f'{label}: Gaussian or branch reference mismatch')
        if spec['branch'] == 'gaussian':
            _require(row['output_sha256'] == row['gaussian_sha256'], f'{label}: wrong Gaussian output')
        for key, digest in ((spec['taps'], row['precise_sha256']),
                            ((spec['taps'], spec['precision']), row['gaussian_sha256']),
                            ((spec['taps'], spec['precision'], spec['branch'] == 'gaussian'), row['output_sha256'])):
            _require(reference.setdefault(key, digest) == digest, f'{label}: inconsistent output across cases')
        error, absolute = row['max_relative_error'], row['max_abs_error']
        precise = spec['precision'] == 'precise'
        bound = 0. if precise else fast_error_bound(spec['taps'] // 2, maximum)
        _require(type(error) in (int, float) and 0 <= error <= 2e-6 and (error == 0) == precise and
                 type(absolute) in (int, float) and 0 <= absolute <= bound and (absolute == 0) == precise and
                 type(row['error_bound']) in (int, float) and row['error_bound'] == bound,
                 f'{label}: numerical regression')
        output_bytes = frame * (1 if spec['branch'] == 'gaussian' else 2)
        before, after = row['pre_peak_bytes'], row['post_peak_bytes']
        _require(type(before) is int and type(after) is int and 0 < before <= after and
                 type(row['peak_bytes']) is int and row['peak_bytes'] == after - before and
                 row['output_bytes'] == output_bytes and row['peak_bytes'] <= output_bytes + _RSS_ALLOWANCE,
                 f'{label}: peak RSS or output allocation budget exceeded')
        metrics[f'{label}_median_ns'] = elapsed
        metrics[f'{label}_mpixels_s'] = pixels * 1000 / elapsed
        metrics[f'{label}_peak_bytes'] = row['peak_bytes']
        timings = _TIMINGS[backend]
        if backend == 'cpu':
            reports = row['explain']
            _require(isinstance(reports, list) and len(reports) == repeat, f'{label}: missing schedules')
            schedules = [_schedule(text, spec) for text in reports]
            _require(all(simd == row['simd'] for _, simd, _ in schedules) and
                     type(row['scratch_bytes']) is int and row['scratch_bytes'] == max(s[2] for s in schedules)
                     and row['scratch_bytes'] < frame, f'{label}: SIMD mismatch or full-frame intermediate')
            metrics[f'{label}_scratch_bytes'] = row['scratch_bytes']
            if spec['workers'] == 4:
                speedup = rows[index - 1]['median_ns'] / elapsed
                metrics[f'{label}_speedup'] = speedup
                metrics[f'{label}_scaling_efficiency'] = speedup / 4
        else:
            _require(row['resident'] is True and type(row['device']) is int and row['device'] == 0 and
                     type(row['plan_count']) is int and row['plan_count'] == (2 if spec['branch'] == 'independent' else 1)
                     and row['device_output_bytes'] == output_bytes, f'{label}: missing device or branch evidence')
            for key in timings[1:]:
                metrics[f'{label}_{key}'] = median(_samples(row[key], repeat, label))
            total = [sum(t) for t in zip(row['upload_ns'], row['execute_ns'], row['download_ns'], strict=True)]
            _require(total == row['host_samples_ns'], f'{label}: inconsistent transfer timing')
            metrics[f'{label}_host_over_resident'] = median(total) / elapsed
            if spec['branch'] == 'independent':
                metrics[f'{label}_over_shared'] = elapsed / rows[index - 1]['median_ns']
        if prior is not None:
            old = prior['rows'][index]
            _require(old['output_sha256'] == row['output_sha256'] and old.get('simd') == row.get('simd'),
                     f'{label}: baseline output or dispatch mismatch')
            for key in timings:
                _compare(f'{label} {key}', row[key], old[key])
            metrics[f'{label}_over_baseline'] = elapsed / old['median_ns']
            if backend == 'cpu' and spec['workers'] == 4:
                # Caps are measured in separate runs, not paired samples. Even
                # the optimistic new ratio must lose to the pessimistic old one.
                one, old_one = rows[index - 1], prior['rows'][index - 1]
                best = _quartile(samples) / _quartile(one['samples_ns'], upper=True)
                worst_old = _quartile(old['samples_ns'], upper=True) / _quartile(old_one['samples_ns'])
                if elapsed > old['median_ns'] and best > _RATE * worst_old:
                    raise ValueError(f'{label}: sustained scaling regression vs baseline')
    return metrics


def _validate(report, *, frozen=False):
    _require(type(report['schema_version']) is int and report['schema_version'] == 1 and
             report['kind'] == 'gaussian_perf' and report['passed'] is True,
             'expected a passing Gaussian performance receipt')
    baseline = report['baseline']
    mode = baseline['mode']
    _require(mode in ('none', 'freeze', 'compare') and (not frozen or mode == 'freeze'),
             'expected a frozen Gaussian baseline')
    prior = None
    if mode == 'freeze':
        _require(report['frozen_sha256'] == _frozen_digest(report), 'incorrect frozen baseline SHA-256')
        _require(datetime.fromisoformat(report['measured_utc']).tzinfo is not None,
                 'missing frozen baseline timestamp')
    else:
        _require('frozen_sha256' not in report, 'unexpected frozen digest')
    if mode == 'compare':
        prior = baseline['reference']
        _validate(prior, frozen=True)
        _require(baseline['frozen_sha256'] == prior['frozen_sha256'], 'baseline SHA-256 mismatch')
    _require(report['metrics'] == _assess(report, prior), 'metrics disagree with measured rows')


def validate_performance(receipt):
    """Replay archived evidence without importing NumPy, SlimCV or a GPU driver."""
    try:
        _validate(receipt)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'malformed Gaussian performance receipt: {exc}') from exc


def _intervals(fn, count, ready=None):
    # Initial batches pay one-time setup (including CUDA compilation). Then
    # sustain this particular load for a fixed wall-time floor. No observation
    # of throughput or spread controls either warmup or the measurement count.
    for _ in range(_CONTROL_WARMUPS):
        fn()
    if ready is not None:
        ready.wait()
    until = perf_counter_ns() + _PRECONDITION_NS
    while perf_counter_ns() < until:
        fn()
    samples = []
    for _ in range(count):
        if ready is not None:
            ready.wait()
        start = perf_counter_ns()
        fn()
        samples.append((start, perf_counter_ns()))
    return samples


def _elapsed(*workers):
    # Charge start skew and stragglers, without summing overlapping intervals
    # or timing the executor's submission queue and future collection.
    return [max(end for _, end in batch) - min(start for start, _ in batch)
            for batch in zip(*workers, strict=True)]


def _cpu_controls(np, cap, count):
    ready = Barrier(cap, timeout=10) if cap > 1 else None

    def worker():
        # One persistent task per team member. First-touch and reuse private
        # buffers on that thread, without overriding the inherited affinity.
        # Copy has the same total footprint at both caps (as in the pipeline
        # probe); cache-add uses the same independent work per worker.
        src = np.ones(_COPY_WORDS // cap, np.float32)
        dst = np.ones_like(src)
        a, b = src[:_ADD_LANES], dst[:_ADD_LANES]

        def copy():
            for _ in range(_COPY_PASSES):
                np.copyto(dst, src)

        def add():
            for _ in range(_ADD_PASSES):
                np.add(a, b, out=b)

        return _intervals(copy, count, ready), _intervals(add, count, ready)

    if ready is None:
        members = [worker()]
    else:
        with ThreadPoolExecutor(max_workers=cap) as pool:
            tasks = [pool.submit(worker) for _ in range(cap)]
            members = [task.result() for task in tasks]
    copies, additions = zip(*members, strict=True)
    return {f'copy_{cap}': _elapsed(*copies), f'add_{cap}': _elapsed(*additions)}


def _host_controls(backend, count, affinity):
    import numpy as np

    _require(_affinity() == affinity, 'calibration did not inherit CPU affinity')
    results = _cpu_controls(np, 1, count)
    if backend == 'cpu':
        results.update(_cpu_controls(np, 4, count))
    _require(_affinity() == affinity, 'CPU affinity changed during host calibration')
    return results


def _calibrate(cv, image, backend, count, affinity):
    # Two 64 MiB streams avoid the 32 MiB cache transition on the measured
    # host. Isolate their high-water mark so it cannot hide workload RSS growth.
    # Spawn, never fork a process that already owns OpenMP or CUDA state.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
        results = pool.submit(_host_controls, backend, count, affinity).result()
    if backend == 'cuda':
        # One host submitter. Time repeated synchronous API calls; do not
        # infer GPU kernel times by dividing a noisy single-call wall clock.
        p = cv.Pipeline()
        invert = p.compile(p.invert(p.input()))
        device = cv.DeviceImage.upload(image)

        def roundtrip():
            for _ in range(_ROUNDTRIPS):
                cv.DeviceImage.upload(image).download()

        def resident():
            for _ in range(_INVERTS):
                invert.run_device(device)

        results['roundtrip'] = _elapsed(_intervals(roundtrip, count))
        results['resident_invert'] = _elapsed(_intervals(resident, count))
    return results


def _outputs_digest(outputs):
    digest = hashlib.sha256()
    for output in outputs:
        digest.update(output)
    return digest.hexdigest()


def _check_outputs(np, outputs, expected):
    for got, want in zip(outputs, expected, strict=True):
        if (got.shape != want.shape or got.dtype != want.dtype or
                not np.array_equal(got.view(np.uint32), want.view(np.uint32))):
            raise ValueError('timed result differs from validated CPU reference')


def _device_call(cv, plans, source):
    if len(plans) == 2:
        return plans[0].run_device(source), plans[1].run_device(source)
    result = plans[0].run_device(source)
    return result if isinstance(result, tuple) else (result,)


def _device_ordinal(cv, source, outputs):
    ordinal = source.device
    _require(ordinal == 0 and all(isinstance(x, cv.DeviceImage) and x.device == ordinal for x in outputs),
             'expected CUDA DeviceImage outputs on ordinal 0')
    return ordinal


def _measure(cv, np, peak_rss, spec, protocol, image, plans, expected, backend):
    samples = []
    row = dict(spec, samples_ns=samples, reference_sha256=_outputs_digest(expected))
    if backend == 'cpu':
        row['explain'] = []
    else:
        device = cv.DeviceImage.upload(image)
        row.update(resident=True, plan_count=len(plans), upload_ns=[], execute_ns=[], download_ns=[],
                   host_samples_ns=[])
    before = peak_rss()
    for i in range(-protocol['warmups'], protocol['repeat']):
        if backend == 'cpu':
            start = perf_counter_ns()
            value = plans[0].run(image)
            elapsed = perf_counter_ns() - start
            outputs = (value,)
            del value
            explain = plans[0].explain()
            actual, simd, scratch = _schedule(explain, spec)
            if i >= 0:
                row.update(backend=actual, simd=simd, scratch_bytes=max(row.get('scratch_bytes', 0), scratch))
                row['explain'].append(explain)
        else:
            start = perf_counter_ns()
            result = _device_call(cv, plans, device)
            elapsed = perf_counter_ns() - start
            ordinal = _device_ordinal(cv, device, result)
            if i == 0:
                row['device_output_bytes'] = sum(math.prod(x.shape) * np.dtype(x.dtype).itemsize for x in result)
            outputs = tuple(x.download() for x in result)
            del result
            _check_outputs(np, outputs, expected)
            del outputs
            start = perf_counter_ns()
            source = cv.DeviceImage.upload(image)
            uploaded = perf_counter_ns()
            result = _device_call(cv, plans, source)
            computed = perf_counter_ns()
            outputs = tuple(x.download() for x in result)
            finished = perf_counter_ns()
            _require(_device_ordinal(cv, source, result) == ordinal, 'CUDA device changed')
            del result, source
            if i >= 0:
                row.update(backend='cuda', device=ordinal)
                row['upload_ns'].append(uploaded - start)
                row['execute_ns'].append(computed - uploaded)
                row['download_ns'].append(finished - computed)
                row['host_samples_ns'].append(finished - start)
        _check_outputs(np, outputs, expected)
        if i >= 0:
            samples.append(elapsed)
        if i == 0:
            row.update(output_sha256=_outputs_digest(outputs), output_bytes=sum(x.nbytes for x in outputs))
        del outputs
    after = peak_rss()
    row.update(median_ns=median(samples), pre_peak_bytes=before, post_peak_bytes=after,
               peak_bytes=after - before, passed=True)
    return row


def _workloads(cv, np, peak_rss, report, image):
    backend = report['backend']
    for taps, cases in groupby(_matrix(backend), key=lambda spec: spec['taps']):
        cv.set_num_threads(1)
        options = dict(sigma=(taps - 1) / 8, truncate=4., mode='nearest')
        exact = cv._core.gaussian(image, **options)
        _require(exact.shape == image.shape and exact.dtype == image.dtype and np.all(exact > 0),
                 'invalid reference for positive float32 input')
        exact_digest = _digest(exact)
        for precision, variants in groupby(cases, key=lambda spec: spec['precision']):
            cv.set_num_threads(1)
            p = cv.Pipeline()
            blur = p.gaussian(p.input(), precision=precision, **options)
            direct = p.compile(blur)
            # Compare all worker caps and both GPU graphs to the same reference.
            # The error contract here is for these positive inputs, not gradients.
            if precision == 'fast':
                os.environ['SLIMCV_PIPELINE_BACKEND'] = 'cpu'
                try:
                    gaussian = direct.run(image)
                    _schedule(direct.explain(), dict(precision=precision, taps=taps, workers=1, case='fast oracle'))
                finally:
                    os.environ['SLIMCV_PIPELINE_BACKEND'] = backend
                _require(gaussian.dtype == exact.dtype and gaussian.shape == exact.shape, 'wrong fast layout')
                delta = np.subtract(gaussian, exact)
                np.abs(delta, out=delta)
                absolute = float(delta.max())
                bound = fast_error_bound(taps // 2, report['max_abs_input'])
                np.divide(delta, exact, out=delta)
                error = float(delta.max())
                del delta
                _require(0 < error <= 2e-6 and 0 < absolute <= bound,
                         'fast Gaussian exceeds the float32 accuracy contract')
                gaussian_digest = _digest(gaussian)
            else:
                gaussian, gaussian_digest = exact, exact_digest
                error = absolute = bound = 0.
            if backend == 'cuda':
                edges = p.sobel(blur), p.scharr(blur)
                gradients = tuple(cv._core.gradient(gaussian, op) for op in ('sobel', 'scharr'))
            for spec in variants:
                cv.set_num_threads(spec['workers'])
                _require(cv.get_num_threads() == spec['workers'], 'worker cap unavailable')
                if spec['branch'] == 'gaussian':
                    plans, expected = (direct,), (gaussian,)
                else:
                    plans = ((p.compile(*edges),) if spec['branch'] == 'shared'
                             else tuple(p.compile(edge) for edge in edges))
                    expected = gradients
                row = _measure(cv, np, peak_rss, spec, report['protocol'], image, plans, expected, backend)
                row.update(max_relative_error=error, max_abs_error=absolute, error_bound=bound,
                           gaussian_sha256=gaussian_digest, precise_sha256=exact_digest)
                _require(cv.get_num_threads() == spec['workers'], 'worker cap changed during measurement')
                report['rows'].append(row)


def _verify(args, report):
    os.environ.update(SLIMCV_PIPELINE_BACKEND=args.backend, OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    os.environ.pop('SLIMCV_TUNING_PATH', None)
    import numpy as np
    import slimcv as cv
    from benchmarks.pipeline import _peak_rss

    cv.set_num_threads(4 if args.backend == 'cpu' else 1)
    profile = json.loads(cv.hardware_report())
    host = report['hardware'] = dict(key=profile['key'], simd=profile['simd'], affinity=_affinity(),
                                    arch=platform.machine(), os=sys.platform, python=platform.python_version(),
                                    numpy=np.__version__, openmp=cv._core.has_openmp,
                                    disable_simd=os.environ.get('SLIMCV_DISABLE_SIMD'),
                                    node_sha256=_digest(platform.node().encode()))
    _require(host['affinity'], 'cannot observe inherited CPU affinity')
    if args.backend == 'cuda':
        from benchmarks.verify_pipeline_cuda import _discover
        _require(cv.gpu_available(), 'CUDA was requested but is unavailable')
        driver = _discover()
        host.update(gpu=driver['devices'][0], driver_api_version=driver['driver_api_version'])
    else:
        _require(host['openmp'] and cv.get_num_threads() == 4, 'cap 4 requires OpenMP')
    protocol = report['protocol']
    image = np.random.default_rng(protocol['seed']).random(protocol['shape'], dtype=np.float32)
    report['input_sha256'] = _digest(image)
    report['max_abs_input'] = float(image.max())
    prior = None
    if args.baseline:
        prior = json.loads(args.baseline.read_text(encoding='utf-8'))
        _validate(prior, frozen=True)
        validate_evidence(prior)
        for key in ('hardware', 'protocol', 'backend', 'input_sha256', 'max_abs_input'):
            _require(prior[key] == report[key], f'incompatible baseline {key}')
        report['baseline'].update(reference=prior, frozen_sha256=prior['frozen_sha256'])
    stability = report['stability']
    windows = stability['calibration']
    for phase in _PHASES:
        windows[phase] = _calibrate(cv, image, args.backend, protocol['control_samples'], host['affinity'])
        distributions = report['rows'] if args.freeze_baseline or prior is not None else ()
        warnings = stability['warnings'] = _warnings(windows, args.backend, protocol, prior, distributions)
        if _affinity() != host['affinity']:
            warnings.append('CPU affinity changed')
        _require(not warnings, 'unstable calibration: ' + '; '.join(warnings))
        if phase == 'before':
            _workloads(cv, np, _peak_rss, report, image)
            _require(_digest(image) == report['input_sha256'], 'workload mutated input')
    stability['valid'] = True
    report['metrics'] = _assess(report, prior)
    report.update(evidence('gaussian_perf', args.backend, report['rows']))
    report['measured_utc'] = datetime.now(timezone.utc).isoformat()
    if args.freeze_baseline:
        report['frozen_sha256'] = _frozen_digest(report)


def _prepare_receipt(path, baseline):
    if baseline:
        _require(path.resolve() != baseline.resolve() and not
                 (path.exists() and baseline.exists() and path.samefile(baseline)),
                 'receipt and baseline must have distinct paths')
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            old = None
        _require(not isinstance(old, dict) or 'frozen_sha256' not in old, 'cannot overwrite a frozen baseline')
        path.unlink()  # no stale success even if a worker or native library aborts
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None):
    parser = _Parser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--quick', action='store_true', help='compact frames, seven rather than fifteen samples')
    parser.add_argument('--receipt', type=Path)
    baselines = parser.add_mutually_exclusive_group()
    baselines.add_argument('--baseline', type=Path)
    baselines.add_argument('--freeze-baseline', type=Path)
    report = {'schema_version': 1, 'kind': 'gaussian_perf', 'passed': False, 'rows': [],
              'stability': {'valid': False, 'warnings': [], 'calibration': {}}}
    output = None
    try:
        args = parser.parse_args(argv)
        mode = 'compare' if args.baseline else 'freeze' if args.freeze_baseline else 'none'
        report.update(backend=args.backend, protocol=_protocol(args.quick), baseline={'mode': mode})
        if args.receipt or not args.freeze_baseline:
            output = _prepare_receipt(args.receipt or Path('build/verify-receipts/gaussian-perf.json'),
                                      args.baseline or args.freeze_baseline)
        if args.freeze_baseline:
            _require(not args.freeze_baseline.exists() and not args.freeze_baseline.is_symlink(),
                     'frozen baseline already exists')
        _verify(args, report)
        validate_evidence(report, require_cuda=args.backend == 'cuda')
        _validate(report, frozen=args.freeze_baseline is not None)
        data = json.dumps(report, allow_nan=False, separators=(',', ':')) + '\n'
        if args.freeze_baseline:
            args.freeze_baseline.parent.mkdir(parents=True, exist_ok=True)
            with args.freeze_baseline.open('x', encoding='utf-8') as stream:
                stream.write(data)
        if output:
            with output.open('x', encoding='utf-8') as stream:
                stream.write(data)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError,
            OverflowError, AttributeError, AssertionError, MemoryError) as exc:
        report.pop('frozen_sha256', None)
        report.update(passed=False, failures=[f'{type(exc).__name__}: {exc}'],
                      metrics={'completed_case_count': len(report['rows']),
                               'calibration_warning_count': len(report['stability']['warnings'])})
        if output:
            try:
                with output.open('x', encoding='utf-8') as stream:
                    json.dump(report, stream, allow_nan=False)
            except (OSError, ValueError) as error:
                print(f'cannot save failed receipt: {error}', file=sys.stderr)
        print(json.dumps({'passed': False, 'metrics': report['metrics'], 'failures': report['failures']}))
        return 1
    print(json.dumps({'passed': True, 'metrics': report['metrics'], 'receipt': str(output or args.freeze_baseline)},
                     allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
