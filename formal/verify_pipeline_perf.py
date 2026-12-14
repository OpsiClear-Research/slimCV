"""Gate end-to-end installed SlimCV plans against measured host throughput."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'benchmarks' / 'pipeline.py'
SCHEMA_VERSION = 3
_COLD_PAIRS = 5
_WARM_SETS = 5
_EAGER_FIELDS = ('reference_first_ns', 'pre_reference_peak_rss_bytes', 'reference_first_run_peak_rss_bytes')

# Environmental diagnostics are not a change to the frozen performance policy.
_CONTROLS = (('copy_gbps', 'copy_bytes', 'copy_samples_ns'),
             ('fp32_add_gops', 'fp32_add_ops', 'fp32_add_samples_ns'))
_STABILITY_LIMITS = {'min_rate_ratio': 0.8, 'max_rate_ratio': 1.25, 'max_control_p75_over_p25': 1.25,
                     'max_shared_p75_over_p25': 1.5, 'max_background_busy_fraction': 0.25}
_GUIDANCE = ('Stop competing builds and benchmarks; use an idle host with the same CPU affinity and power '
             'profile. Keep this receipt; do not attribute historical timing differences to code changes.')

# Fractions of *measured* streaming-copy/cache-add throughput, not promises
# relative to another library. The compulsory-I/O model omits intermediates,
# address calculations and conversions. Single cold runs include page faults.
POLICY = {'warm_floor': 0.10, 'pointwise_floor': 0.05, 'single_shot_floor': 0.025,
          'max_matched_overhead_ratio': 2.0, 'max_multi_op_overhead_ratio': 1.15,
          'max_baseline_ratio': 1.25,
          'max_single_shot_baseline_ratio': 1.5, 'min_single_shot_delta_ns': 2_000_000,
          'max_cpu_peak_above_output_bytes': 16 << 20}


def _samples(values, count):
    if not isinstance(values, list) or len(values) != count or not all(
        type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values
    ):
        raise ValueError('missing or invalid timing samples')
    return values


def _quartile(values, upper=False):
    return sorted(values, reverse=upper)[len(values) // 4]


def _over_cold_budget(elapsed, reference, ratio):
    # One observation, not a sustained slowdown. Require both a material
    # wall-clock loss and a large relative overrun to tolerate short-run jitter.
    return elapsed - reference > POLICY['min_single_shot_delta_ns'] and elapsed > ratio * reference


def _schedule(row, phase):
    report = row.get(f'{phase}_explain')
    if not isinstance(report, str) or not report.strip():
        raise ValueError(f'missing {phase} schedule evidence')
    row[f'{phase}_backend'] = ('cuda' if 'backend=cuda' in report else
                               'cpu' if 'backend=cpu' in report else 'catalog')
    # The pipeline header and catalog signature say workers=<cap>. Only an
    # image schedule or an explicit worker_budget selection identifies a team.
    teams = re.findall(r'\bworkers=(\d+) simd=\S+ backend=cpu\b', report)
    teams.extend(re.findall(r'\bworker_budget selected=(\d+)', report))
    selected = row[f'{phase}_selected_workers'] = [int(n) for n in teams]
    if any(not 1 <= n <= row['workers'] for n in selected):
        raise ValueError(f'{phase} schedule exceeds worker cap')


def _check_first_peak(row, label, single, failures, *, plan_only=False):
    for side, prefix in (('plan', ''), ('reference', 'reference_')):
        if plan_only and side == 'reference':
            break
        before = row.get(f'pre_{side}_peak_rss_bytes')
        peak = row.get(f'{prefix}first_run_peak_rss_bytes')
        growth_key = f'{prefix}first_run_peak_growth_bytes'
        if type(before) is not int or type(peak) is not int or not 0 < before <= peak:
            row[growth_key] = None
            failures.append(f'{label}: missing or invalid {side} first-run peak RSS evidence')
            continue
        growth = row[growth_key] = peak - before
        # Only large CPU plans have a budget. Include compilation, thread
        # startup and tiled scratch; host RSS cannot bound CUDA device storage.
        if side == 'plan' and single and row['cold_backend'] != 'cuda':
            limit = row['first_run_peak_growth_limit_bytes'] = (
                row['output_bytes'] + POLICY['max_cpu_peak_above_output_bytes'])
            if growth > limit:
                failures.append(f'{label}: first-run peak RSS growth {growth} bytes > {limit} bytes')


def _check_digest(value, label):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError(f'invalid {label} SHA-256')


def _cold_medians(row, label, failures):
    """Keep the actual median calls, not an average or a synthetic RSS/compile time."""
    trials = row.get('cold_trials')
    if not isinstance(trials, list) or len(trials) != _COLD_PAIRS:
        raise ValueError(f'{label}: expected {_COLD_PAIRS} fresh cold pairs')
    for i, trial in enumerate(trials, 1):
        pair = f'{label} cold pair {i}'
        if not isinstance(trial, dict) or trial.get('workers') != row['workers']:
            raise ValueError(f'{pair}: worker cap mismatch')
        _samples([trial.get('compile_ns'), trial.get('cold_ns'), trial.get('reference_first_ns')], 3)
        if any(trial.get(k) != trials[0].get(k) for k in ('output_bytes', 'output_sha256')):
            raise ValueError(f'{pair}: output differs across cold trials')
        _schedule(trial, 'cold')
        if trial['cold_backend'] == 'cuda':
            raise ValueError(f'{pair}: unexpected CUDA dispatch during CPU gate')
        _check_first_peak(trial, pair, True, failures)

    middle = _COLD_PAIRS // 2
    plan = sorted(trials, key=lambda t: t['cold_ns'])[middle]
    eager = sorted(trials, key=lambda t: t['reference_first_ns'])[middle]
    row.update(plan)
    for field in (*_EAGER_FIELDS, 'reference_first_run_peak_growth_bytes'):
        row[field] = eager[field]


def _warm_evidence(row, label, sets, failures):
    if sets == 1 and 'additional_warm_sets' not in row:
        _schedule(row, 'warm')
        return
    extra = row.get('additional_warm_sets')
    if not isinstance(extra, list) or len(extra) != sets - 1:
        raise ValueError(f'{label}: expected {sets} independent warm sets')
    for i in range(sets):
        trial = row if i == 0 else extra[i - 1]
        name = f'{label} warm set {i + 1}'
        if not isinstance(trial, dict) or type(trial.get('loops')) is not int or trial['loops'] <= 0:
            raise ValueError(f'{name}: invalid timing loop count')
        if i:
            if trial.get('workers') != row['workers']:
                raise ValueError(f'{name}: worker cap mismatch')
            if any(trial.get(k) != row[k] for k in ('output_bytes', 'output_sha256')):
                raise ValueError(f'{name}: output differs across warm sets')
            _samples([trial.get('compile_ns'), trial.get('cold_ns')], 2)
            _schedule(trial, 'cold')
            _check_first_peak(trial, name, False, failures, plan_only=True)
        _schedule(trial, 'warm')
        if 'cuda' in (trial['cold_backend'], trial['warm_backend']):
            raise ValueError(f'{name}: unexpected CUDA dispatch during CPU gate')


def _isolated_cost(row):
    # Each warm set starts in a fresh plan process but only the first has an
    # isolated eager counterpart. Never substitute the in-process eager pilot.
    plans = row.get('cold_trials') or (row, *row.get('additional_warm_sets', ()))
    references = row.get('cold_trials') or (row,)
    return {'plan_processes': len(plans), 'eager_processes': len(references),
            'compile_ns': median(p['compile_ns'] for p in plans),
            'first_run_ns': median(p['cold_ns'] for p in plans),
            'compile_and_run_ns': median(p['compile_ns'] + p['cold_ns'] for p in plans),
            'eager_first_ns': median(r['reference_first_ns'] for r in references)}


def _spread(samples):
    return _quartile(samples, upper=True) / _quartile(samples)


def assess(case, host, repeat, baseline=None, *, repeated=False, warm_sets=1):
    """Annotate raw samples and return failures; never pool unrelated cases."""
    single = case['single_shot']
    runs = case['runs']
    caps = host['worker_caps']
    expected = [caps[-1]] if single else caps[::-1]
    if case['correct'] is not True or [r['workers'] for r in runs] != expected:
        raise ValueError('missing correctness or worker evidence')
    if repeated:
        _check_digest(case.get('input_sha256'), 'input')
    if baseline is not None:
        if baseline['correct'] is not True or [r['workers'] for r in baseline['runs']] != expected:
            raise ValueError('missing baseline correctness or worker evidence')
        for field in ('name', 'shape', 'dtype', 'strides', 'input_sha256', 'family', 'single_shot',
                      'input_bytes', 'sites', 'useful_ops'):
            if case[field] != baseline[field]:
                raise ValueError(f'baseline workload mismatch: {field}')
    failures = []
    for i, row in enumerate(runs):
        workers = row['workers']
        label = f"{case['name']} (cap {workers})"
        ceiling = host['ceilings'][str(workers)]
        bandwidth, compute = _samples([ceiling['copy_gbps'], ceiling['fp32_add_gops']], 2)
        if repeated and single:
            _cold_medians(row, label, failures)
        else:
            _schedule(row, 'cold')
            _check_first_peak(row, label, single, failures)
        if repeated:
            _check_digest(row.get('output_sha256'), 'output')
            if row['output_sha256'] != runs[0]['output_sha256']:
                raise ValueError(f'{label}: output differs across worker caps')
        io_bytes = case['input_bytes'] + row['output_bytes']
        # GB/s == bytes/ns, Gop/s == operations/ns. A measured proxy can
        # be exceeded, e.g. by a vectorized cache-resident workload.
        roof_ns = max(io_bytes / bandwidth, case['useful_ops'] / compute)
        compile_ns, cold, first_ref = _samples(
            [row.get('compile_ns'), row.get('cold_ns'), row.get('reference_first_ns')], 3)
        total = compile_ns + cold
        row.update(cold_deficit_ns=max(0, cold - first_ref), cold_plan_over_eager=cold / first_ref,
                   cold_total_ns=total, cold_total_over_eager=total / first_ref)
        if single:
            elapsed, reference = cold, first_ref
            floor = POLICY['single_shot_floor']
            if (row['cold_backend'] != 'cuda'
                    and _over_cold_budget(cold, first_ref, POLICY['max_matched_overhead_ratio'])):
                failures.append(f'{label}: single-shot overhead vs eager ({cold / first_ref:.2f}x time)')
        else:
            _warm_evidence(row, label, warm_sets, failures)
            count = repeat * warm_sets
            plan = _samples(row['warm_samples_ns'], count)
            eager = _samples(row['reference_samples_ns'], count)
            elapsed, reference = median(plan), median(eager)
            floor = POLICY['pointwise_floor' if case['family'] == 'pointwise' else 'warm_floor']
            ratios = [p / r for p, r in zip(plan, eager, strict=True)]
            row.update(warm_ns=elapsed, reference_ns=reference, paired_plan_over_eager=median(ratios))
            # Only single identical CPU primitives isolate planning overhead.
            # Require a persistent loss, not a single preempted measurement.
            if (case['family'] in ('stencil', 'separable', 'reduction') and row['warm_backend'] != 'cuda'
                    and _quartile(ratios) > POLICY['max_matched_overhead_ratio']):
                failures.append(f'{label}: sustained overhead vs matched eager kernel')
            # Compare the whole CPU chain with its eager sequence, not the
            # overhead of dispatching an individual primitive.
            if (case['family'] == 'multi_op' and row['warm_backend'] != 'cuda'
                    and _quartile(ratios) > POLICY['max_multi_op_overhead_ratio']):
                failures.append(f'{label}: sustained warm chain slowdown vs eager')
        cost = row['isolated_cost'] = _isolated_cost(row)
        extra = cost['compile_and_run_ns'] - cost['eager_first_ns']
        cost['extra_ns'] = extra
        if not single:
            savings = median(r - p for p, r in zip(plan, eager, strict=True))
            cost['paired_warm_savings_ns'] = savings
            cost['estimated_break_even_calls'] = (1 if extra <= 0 else
                                                  1 + math.ceil(extra / savings) if savings > 0 else None)
            row['warm_p75_over_p25'] = {'plan': _spread(plan), 'eager': _spread(eager)}
        row.update(roof_ns=roof_ns, min_efficiency=floor, host_efficiency=roof_ns / elapsed,
                   msites_per_s=case['sites'] * 1000 / elapsed, logical_gbps=io_bytes / elapsed,
                   frames_per_s=1e9 / elapsed, reference_over_plan=reference / elapsed)
        if row['host_efficiency'] < floor:
            failures.append(f'{label}: {row["host_efficiency"]:.2%} of host proxy < {floor:.2%}')
        if baseline is not None:
            prior = baseline['runs'][i]
            if prior['output_bytes'] != row['output_bytes'] or prior.get('output_sha256') != row.get('output_sha256'):
                raise ValueError(f'{label}: baseline output size or SHA-256 mismatch')
            limit = POLICY['max_baseline_ratio']
            if single:
                old_cold, = _samples([prior.get('cold_ns')], 1)
                ratio = row['plan_over_baseline'] = cold / old_cold
                if repeated:
                    row['baseline_median_ns'] = old_cold
                    if ratio > limit:
                        failures.append(f'{label}: sustained single-shot regression vs baseline '
                                        f'({_COLD_PAIRS}-pair median {cold} vs {old_cold} ns, {ratio:.2f}x > {limit}x)')
                elif _over_cold_budget(cold, old_cold, POLICY['max_single_shot_baseline_ratio']):
                    failures.append(f'{label}: single-shot regression vs baseline ({ratio:.2f}x time)')
            else:
                old = _samples(prior['warm_samples_ns'], count)
                old_median = median(old)
                row['plan_over_baseline'] = elapsed / old_median
                low, high = _quartile(plan), _quartile(old, upper=True)
                if repeated:
                    row['baseline_median_ns'] = old_median
                if low > limit * high:
                    detail = f' (p25 {low} ns > {limit}x baseline p75 {high} ns)' if repeated else ''
                    failures.append(f'{label}: warm regression vs baseline{detail}')
            # Older non-frozen comparisons may only have recorded warm samples.
            if all(k in prior for k in ('compile_ns', 'cold_ns', 'reference_first_ns')):
                previous = _isolated_cost(prior)
                fields = ('compile_ns', 'first_run_ns', 'compile_and_run_ns', 'eager_first_ns')
                _samples([previous[k] for k in fields], len(fields))
                cost['over_baseline'] = {k: cost[k] / previous[k] for k in fields}
    if not single and len(runs) > 1:
        parallel, serial = runs
        speedup = serial['warm_ns'] / parallel['warm_ns']
        case['scaling'] = {'speedup': speedup, 'efficiency': speedup / parallel['workers']}
    case['passed'] = not failures
    return failures


def _worker(env, *args):
    result = subprocess.run([sys.executable, str(BENCH), *args], env=env,
                            text=True, capture_output=True, timeout=30)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1000:]
        raise RuntimeError(f'benchmark exited {result.returncode}: {detail}')
    return json.loads(result.stdout)


def _cold_pair(plan, eager, workers):
    row, ref = plan['run'], eager['run']
    if row['workers'] != workers or ref['workers'] != workers:
        raise ValueError('cold comparison worker cap mismatch')
    if plan['case'] != eager['case']:
        raise ValueError('cold comparison input mismatch')
    if row['output_bytes'] != ref['output_bytes'] or row['output_sha256'] != ref['output_sha256']:
        raise ValueError('cold plan output differs from isolated eager result')
    for field in _EAGER_FIELDS:
        row[field] = ref[field]
    return row


def _workload(env, name, caps, repeat, *, repeated=False, warm_sets=1):
    # Only large cases repeat both interpreters, alternating launch order.
    # Each warm worker already measures its own paired eager samples.
    case, runs = None, []
    for workers in reversed(caps):
        options = ('--case', name, '--workers', str(workers), '--repeat', str(repeat))
        trials = []
        for i in range(_COLD_PAIRS if repeated else 1):
            if i % 2:
                plan, eager = _worker(env, *options), _worker(env, *options, '--eager')
            else:
                eager, plan = _worker(env, *options, '--eager'), _worker(env, *options)
            if plan['case']['name'] != name or (case is not None and case != plan['case']):
                raise ValueError('wrong workload or different input across worker caps or cold trials')
            case = plan['case']
            trials.append(_cold_pair(plan, eager, workers))
            if not case['single_shot']:
                break
        if case['single_shot']:
            runs.append({'workers': workers, 'cold_trials': trials} if repeated else trials[0])
            break
        row = trials[0]
        if warm_sets > 1:
            extra = row['additional_warm_sets'] = []
            for _ in range(1, warm_sets):
                plan = _worker(env, *options)
                if plan['case'] != case:
                    raise ValueError('different workload or input across warm sets')
                trial = plan['run']
                # Store the pairs only once, in process order. Each set must
                # contribute exactly repeat pairs, not just the right total.
                for key in ('warm_samples_ns', 'reference_samples_ns'):
                    row[key].extend(_samples(trial.pop(key, None), repeat))
                extra.append(trial)
        runs.append(row)
    return dict(case, correct=True, runs=runs)


def _control_ratios(host, reference, source):
    """Report calibration drift without adjusting timings or gate decisions."""
    ratios, warnings = {}, []
    for workers in host['worker_caps']:
        cap = str(workers)
        controls = ratios[cap] = {}
        for metric, _, _ in _CONTROLS:
            # Older receipts need not carry usable calibration evidence.
            # Current ceilings are still checked independently by assess().
            try:
                current, prior = _samples([host['ceilings'][cap][metric],
                                           reference['ceilings'][cap][metric]], 2)
                ratio = current / prior
            except (KeyError, TypeError, ValueError, OverflowError):
                ratio = None
            if ratio is None or not math.isfinite(ratio):
                ratio = None
                warnings.append(f'{workers} workers: {metric} comparison unavailable')
            elif not _STABILITY_LIMITS['min_rate_ratio'] <= ratio <= _STABILITY_LIMITS['max_rate_ratio']:
                warnings.append(f'{workers} workers: {metric} is {ratio:.3g}x {source}; '
                                'possible contention or change in host speed')
            controls[metric] = ratio
    return ratios, warnings


def _control_preflight(host, baseline_host):
    ratios, warnings = _control_ratios(host, baseline_host, 'baseline')
    for workers, controls in ratios.items():
        values = ', '.join(f'{name}={value:.3g}x' if value is not None else f'{name}=unavailable'
                           for name, value in controls.items())
        print(f'Baseline controls (current/baseline, {workers} workers): {values}', file=sys.stderr, flush=True)
    for warning in warnings:
        print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    return {'current_over_baseline': ratios, 'warnings': warnings}


def _check_controls(host):
    _check_digest(host.get('binary_sha256'), 'binary')
    caps = host['worker_caps']
    if (not caps or caps[0] != 1 or len(caps) > 2 or len(set(caps)) != len(caps)
            or any(type(n) is not int or not 1 <= n <= 16 for n in caps)
            or set(host['ceilings']) != {str(n) for n in caps}):
        raise ValueError('invalid CPU calibration worker caps')
    if not host['cases'] or len(set(host['cases'])) != len(host['cases']):
        raise ValueError('missing or duplicate CPU workload names')
    for cap, controls in host['ceilings'].items():
        for metric, work, times in _CONTROLS:
            samples = controls.get(times)
            try:
                rate, units = _samples([controls.get(metric), controls.get(work)], 2)
                observed = units / median(_samples(samples, 5))
            except ValueError as exc:
                raise ValueError(f'invalid {metric} calibration at cap {cap}') from exc
            if not math.isclose(rate, observed, rel_tol=1e-12):
                raise ValueError(f'inconsistent {metric} calibration at cap {cap}')


def _affinity():
    """Observe the inherited CPU mask; never select faster CPUs for a probe."""
    if hasattr(os, 'sched_getaffinity'):
        return sorted(os.sched_getaffinity(0))
    if sys.platform == 'win32':
        import ctypes
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        if ctypes.windll.kernel32.GetProcessAffinityMask(
                ctypes.c_void_p(-1), ctypes.byref(process), ctypes.byref(system)):
            return [n for n in range(process.value.bit_length()) if process.value & (1 << n)]
    return None


def _cpu_counters():
    """Idle and total CPU ticks; Linux counts only CPUs in our affinity mask."""
    if sys.platform == 'win32':
        import ctypes
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return idle.value, kernel.value + user.value  # Windows includes idle in kernel time.
    elif sys.platform == 'linux':
        cpus = {f'cpu{n}' for n in os.sched_getaffinity(0)}
        idle = total = 0
        with open('/proc/stat', encoding='ascii') as stats:
            for line in stats:
                if not line.startswith('cpu'):
                    break
                name, *fields = line.split()
                if name in cpus:
                    ticks = list(map(int, fields[:8]))  # guest ticks already count towards user/nice
                    idle += ticks[3] + ticks[4]
                    total += sum(ticks)
        return idle, total
    return None


def _background_busy():
    # No timed worker is alive during these windows. Do not run a sampler
    # thread alongside the benchmark or count our own load as contention.
    try:
        start = _cpu_counters()
        if start is not None:
            time.sleep(0.2)
            end = _cpu_counters()
            if end is not None and end[1] > start[1]:
                return 1 - (end[0] - start[0]) / (end[1] - start[1])
    except OSError:
        pass  # e.g. /proc/stat unavailable in a sandbox
    return None


def _probe_warnings(report, phase, probe):
    warnings = []
    spreads = report[f'{phase}_p75_over_p25'] = {}
    for cap, controls in probe['ceilings'].items():
        spreads[cap] = {}
        for metric, _, times in _CONTROLS:
            spread = spreads[cap][metric] = _spread(controls[times])
            if spread > _STABILITY_LIMITS['max_control_p75_over_p25']:
                warnings.append(f'{phase} probe, cap {cap}: noisy {metric} (p75/p25 {spread:.3g}x)')
    busy = report['background_busy_fraction'][phase]
    if busy is None and 'affinity' in report:
        warnings.append(f'{phase} probe: background CPU counters unavailable')
    elif busy is not None and busy > _STABILITY_LIMITS['max_background_busy_fraction']:
        warnings.append(f'{phase} probe: background CPU {busy:.0%} busy; possible contention')
    return warnings


def _control_window(receipt, probe, phase):
    report = receipt['stability']
    before = receipt['host']
    report[f'{phase}_ceilings'] = probe['ceilings']
    _check_controls(probe)
    for field in ('worker_caps', 'available_cpus', 'binary_sha256', 'cases'):
        if before[field] != probe[field]:
            raise ValueError(f'host changed during measurement: {field}')
    drift, warnings = _control_ratios(probe, before, 'pre-run calibration')
    report[f'{phase}_over_before'] = drift
    if not report.get('preflight_passed'):
        warnings.extend(_probe_warnings(report, 'before', before))
        available = before['available_cpus']
        if 'affinity' in report:
            available = min(available, len(report['affinity']))
        if before['worker_caps'][-1] > available:
            warnings.append('worker cap exceeds available CPUs; reduce --workers or widen affinity')
    warnings.extend(_probe_warnings(report, phase, probe))
    return warnings


def _finish_stability(receipt, after):
    warnings = _control_window(receipt, after, 'after')
    for case in receipt['workloads']:
        for row in case['runs']:
            spread = row.get('warm_p75_over_p25')
            if spread and min(spread.values()) > _STABILITY_LIMITS['max_shared_p75_over_p25']:
                warnings.append(f"{case['name']} (cap {row['workers']}): both warm plan and eager timings "
                                'vary widely; possible contention during workloads')
    _record_stability(receipt, warnings)


def _record_stability(receipt, warnings):
    report = receipt['stability']
    report['stable'] = not warnings
    for warning in warnings:
        print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    warnings.extend(receipt.get('baseline_preflight', {}).get('warnings', ()))
    report['valid'] = not warnings
    report['warnings'] = warnings
    if warnings:
        report['guidance'] = _GUIDANCE
        print(f'WARNING: {_GUIDANCE}', file=sys.stderr, flush=True)
        if report['strict']:
            receipt['failures'].append('environmental stability required; see stability.warnings')


def _admit_workloads(receipt, confirmation):
    warnings = _control_window(receipt, confirmation, 'preflight')
    if warnings or receipt.get('baseline_preflight', {}).get('warnings'):
        _record_stability(receipt, warnings)
        return False
    receipt['stability']['preflight_passed'] = True
    return True


def _cpu_protocol(receipt, *, warm_sets=_WARM_SETS):
    if receipt['backend'] != 'cpu' or receipt['mode'] == 'smoke':
        raise ValueError('frozen baselines require the full CPU matrix')
    if type(warm_sets) is not int or warm_sets not in (1, _WARM_SETS):
        raise ValueError('incompatible frozen baseline warm set count')
    host = receipt['host']
    _check_controls(host)
    host['affinity'] = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    host['node_sha256'] = hashlib.sha256(platform.node().encode()).hexdigest()
    host['disable_simd'] = os.environ.get('SLIMCV_DISABLE_SIMD')
    receipt['measured_utc'] = datetime.now(timezone.utc).isoformat()
    receipt['driver_sha256'] = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    receipt['cold_pairs'] = _COLD_PAIRS
    receipt['scope'] += (
        f' Single shots use {_COLD_PAIRS} fresh process pairs, eager first then alternating launch order. '
        'cold_ns and reference_first_ns are independent medians; each side retains the matching RSS, '
        'compile and schedule evidence. All trials must pass correctness and memory checks. '
        'The median comparison uses max_baseline_ratio, not the one-observation jitter allowance.')
    if warm_sets > 1:
        receipt['warm_sets'] = warm_sets
        receipt['scope'] += (
            f' Warm workloads pool {warm_sets} independent plan processes per cap, each contributing repeat '
            'paired samples in process order. The main row retains the first process cold call, loop count '
            'and schedules plus one isolated eager cold call. additional_warm_sets holds the remaining '
            'process evidence; warm_explain is the last plan call of each set.')


def _frozen_digest(receipt):
    payload = {k: v for k, v in receipt.items() if k != 'frozen_sha256'}
    data = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(data.encode()).hexdigest()


def _check_frozen(prior, receipt):
    if prior.get('frozen_sha256') != _frozen_digest(prior):
        raise ValueError('missing or incorrect frozen baseline SHA-256')
    # Frozen receipts predating warm process replication have one set.
    warm_sets = prior.get('warm_sets', 1)
    _cpu_protocol(receipt, warm_sets=warm_sets)
    if prior['cold_pairs'] != _COLD_PAIRS or prior['policy'] != POLICY:
        raise ValueError('incompatible frozen baseline measurement policy')
    host = prior['host']
    _check_controls(host)
    for field in ('affinity', 'node_sha256', 'openmp', 'available_cpus', 'disable_simd'):
        if host[field] != receipt['host'][field]:
            raise ValueError(f'incompatible frozen baseline host: {field}')
    if host['hardware']['simd'] != receipt['host']['hardware']['simd']:
        raise ValueError('incompatible frozen baseline SIMD dispatch')
    if prior['failures'] or not any(case['single_shot'] for case in prior['workloads']):
        raise ValueError('frozen CPU baseline must pass the full matrix')
    for case in prior['workloads']:
        if case.get('passed') is not True or assess(case, host, prior['repeat'], repeated=True, warm_sets=warm_sets):
            raise ValueError(f"failed frozen baseline evidence: {case['name']}")


def _baseline(path, receipt, *, confirmation=None):
    prior = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(prior, dict) or prior.get('passed') is not True:
        raise ValueError('baseline must be a passing pipeline receipt')
    for field in ('schema_version', 'mode', 'repeat', 'backend', 'workload_sha256'):
        if prior.get(field) != receipt[field]:
            raise ValueError(f'incompatible baseline: {field}')
    for field in ('worker_caps', 'cases', 'arch', 'os', 'numpy', 'python'):
        if prior['host'][field] != receipt['host'][field]:
            raise ValueError(f'incompatible baseline host: {field}')
    if prior['host']['hardware']['key'] != receipt['host']['hardware']['key']:
        raise ValueError('incompatible baseline hardware')
    if [c['name'] for c in prior['workloads']] != receipt['host']['cases']:
        raise ValueError('incomplete baseline workload evidence')
    if 'frozen_sha256' in prior or 'cold_pairs' in prior:
        _check_frozen(prior, receipt)
        receipt['baseline'] = {'path': str(path), 'frozen_sha256': prior['frozen_sha256'],
                               'measured_utc': prior['measured_utc'], 'binary_sha256': prior['host']['binary_sha256']}
    receipt['baseline_preflight'] = _control_preflight(receipt['host'], prior['host'])
    if confirmation is not None:
        # Two individually small shifts can compound into material drift.
        report = receipt['baseline_preflight']
        ratios, warnings = _control_ratios(confirmation, prior['host'], 'baseline')
        report['preflight_over_baseline'] = ratios
        for warning in warnings:
            report['warnings'].append(f'preflight probe: {warning}')
            print(f'WARNING: preflight probe: {warning}', file=sys.stderr, flush=True)
    if prior.get('stability', {}).get('stable') is False:
        warning = 'baseline was measured under unstable conditions; use a separate stable reference'
        receipt['baseline_preflight']['warnings'].append(warning)
        print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    return prior['workloads']


def verify(args):
    # Apply controls before numerical imports, including in the calibration
    # worker. Don't read or update the developer's persistent tuning database.
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1',
               OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE', SLIMCV_PIPELINE_BACKEND=args.backend)
    env.pop('SLIMCV_TUNING_PATH', None)
    mode = 'smoke' if args.smoke else 'quick' if args.quick else 'standard'
    repeat = {'smoke': 5, 'quick': 7, 'standard': 15}[mode]
    failures, workloads = [], []
    stability = {'strict': args.strict_stability or args.preflight, 'limits': _STABILITY_LIMITS,
                 'stable': False, 'valid': False,
                 'warnings': [], 'background_busy_fraction': {}}
    receipt = {'schema_version': SCHEMA_VERSION, 'mode': mode, 'repeat': repeat, 'backend': args.backend,
               'scope': 'Fresh processes per case, cap and side, without calibration or prewarmed teams. '
                        'cold_ns is first plan.run; cold_total_ns adds graph construction and compilation. '
                        'Both compare to isolated eager first calls, not warm measurements. '
                        'Peak RSS growth through first execution includes plan compilation, not allocation totals. '
                        'Except for single shots, paired allocation-inclusive warm calls follow in the plan process. '
                        'workers is the cap; selected_workers lists reported CPU teams and catalog budgets. '
                        'Warm schedule evidence is the last plan call. All durations are ns per call. '
                        'isolated_cost reports fresh-process medians, summing compilation and execution '
                        'before taking the median. Estimated break-even counts include the first call '
                        'and assume steady paired median warm savings; null means no predicted payback. '
                        'stability.stable covers within-run CPU controls; valid also requires comparable '
                        'baseline controls when supplied. Background busy samples use 200 ms idle windows '
                        '(Linux affinity or Windows system, null if unavailable).',
               'stability': stability,
               'roof': 'max(input+output bytes / stream copy GB/s, useful ops / cache fp32 add Gop/s)',
               'policy': POLICY, 'workloads': workloads, 'cold_deficits_ns': {}, 'failures': failures, 'passed': False}
    try:
        receipt['workload_sha256'] = hashlib.sha256(BENCH.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        options = ['--workers', str(args.workers)] if args.workers else []
        if args.smoke:
            options.append('--smoke')
        if args.preflight:
            stability['preflight_passed'] = False
            stability['affinity'] = _affinity()
            if not stability['affinity']:
                raise ValueError('CPU preflight requires an observable process affinity mask')
            receipt['scope'] += (' Preflight requires two independent opening calibrations on inherited '
                                 'affinity. Only the first sets the ceilings. No retries or sample selection.')

        def calibrate(phase):
            stability['background_busy_fraction'][phase] = _background_busy()
            probe = _worker(env, *options)
            if args.preflight and _affinity() != stability['affinity']:
                raise ValueError(f'CPU affinity changed during {phase} probe')
            return probe

        host = receipt['host'] = calibrate('before')
        if args.freeze_baseline:
            _cpu_protocol(receipt)
        confirmation = calibrate('preflight') if args.preflight else None
        prior = _baseline(args.baseline, receipt, confirmation=confirmation) if args.baseline else None
        repeated = 'cold_pairs' in receipt
        warm_sets = receipt.get('warm_sets', 1)
        if not repeated:
            _check_controls(host)
        if confirmation is not None and not _admit_workloads(receipt, confirmation):
            return receipt
        for i, name in enumerate(host['cases']):
            try:
                case = _workload(env, name, host['worker_caps'], repeat, repeated=repeated, warm_sets=warm_sets)
                workloads.append(case)
                failures.extend(assess(case, host, repeat, prior[i] if prior else None,
                                       repeated=repeated, warm_sets=warm_sets))
                for row in case['runs']:
                    if row['cold_deficit_ns']:
                        receipt['cold_deficits_ns'][f"{name} (cap {row['workers']})"] = row['cold_deficit_ns']
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                failures.append(f'{name}: {exc}')
        if repeated and not any(case['single_shot'] for case in workloads):
            failures.append('missing full-size single-shot CPU workloads')
        used_cuda = any('cuda' in (r.get('cold_backend'), r.get('warm_backend'))
                        for c in workloads for r in c['runs'])
        if args.backend == 'cuda' and not used_cuda:
            failures.append('CUDA requested but no workload ran on CUDA')
        if args.backend == 'cpu' and used_cuda:
            failures.append('unexpected CUDA dispatch during CPU gate')
        # A single independent closing probe is evidence only, never a new
        # ceiling for assess() or a reason to discard/repeat workload samples.
        after = _worker(env, *options)
        stability['background_busy_fraction']['after'] = _background_busy()
        if args.preflight and _affinity() != stability['affinity']:
            raise ValueError('CPU affinity changed during measurement')
        _finish_stability(receipt, after)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired) as exc:
        failures.append(f'{type(exc).__name__}: {exc}')
    receipt['passed'] = not failures
    if args.freeze_baseline and receipt['passed']:
        receipt['frozen_sha256'] = _frozen_digest(receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true', help='compact workloads only, five warm pairs')
    modes.add_argument('--quick', action='store_true', help='seven warm pairs per process plus large single shots')
    parser.add_argument('--workers', type=int, choices=range(1, 17),
                        help='compare this worker cap to 1 (default: up to four available CPUs)')
    parser.add_argument('--backend', choices=('cpu', 'auto', 'cuda'), default='cpu')
    parser.add_argument('--strict-stability', action='store_true',
                        help='also fail on noisy or drifting controls, contention or incomparable baseline controls')
    parser.add_argument('--preflight', action='store_true',
                        help='CPU only: require two quiet, comparable opening calibrations on inherited affinity '
                             'before running workloads; implies --strict-stability, no retries')
    parser.add_argument('--receipt', type=Path, help='output path (default: build/verify-receipts/pipeline-perf.json)')
    baselines = parser.add_mutually_exclusive_group()
    baselines.add_argument('--baseline', type=Path, help='compare with a passing same-host receipt using '
                           'its warm and cold process counts')
    baselines.add_argument('--freeze-baseline', type=Path, metavar='PATH',
                           help=f'write a new passing CPU baseline instead of --receipt; {_WARM_SETS} warm plan '
                                f'processes per cap and {_COLD_PAIRS} fresh pairs per large workload')
    args = parser.parse_args(argv)
    if args.preflight and args.backend != 'cpu':
        parser.error('--preflight requires --backend cpu')
    if args.freeze_baseline and (args.receipt or args.smoke or args.backend != 'cpu'):
        parser.error('--freeze-baseline requires the full CPU matrix and replaces --receipt')
    path = ROOT / (args.freeze_baseline or args.receipt or 'build/verify-receipts/pipeline-perf.json')
    if args.baseline:
        args.baseline = ROOT / args.baseline
        if (args.baseline.resolve() == path.resolve()
                or (path.exists() and args.baseline.exists() and path.samefile(args.baseline))):
            parser.error('baseline must not be overwritten by the receipt')
    exists = path.exists()
    if args.freeze_baseline and (exists or path.is_symlink()):
        parser.error(f'baseline already exists: {path}; choose a new path')
    if exists:
        try:
            previous = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            previous = None
        if isinstance(previous, dict) and 'frozen_sha256' in previous:
            parser.error(f'cannot overwrite frozen baseline: {path}')

    receipt = verify(args)
    save = not args.freeze_baseline or receipt['passed']
    if save:
        data = json.dumps(receipt, allow_nan=False, separators=(',', ':')) + '\n'
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open('w' if exists else 'x', encoding='utf-8') as output:
                output.write(data)
        except FileExistsError:
            parser.error(f'output already exists: {path}; choose a new path')
        if args.freeze_baseline:
            path.chmod(path.stat().st_mode & ~0o222)
    summary = {'passed': receipt['passed'], 'workloads': len(receipt['workloads']),
               'stability': {k: v for k, v in receipt['stability'].items()
                             if k in ('strict', 'preflight_passed', 'stable', 'valid', 'warnings', 'guidance')},
               'cold_deficits_ns': receipt['cold_deficits_ns'], 'failures': receipt['failures'],
               'receipt': str(path) if save else None}
    for field in ('frozen_sha256', 'baseline'):
        if field in receipt:
            summary[field] = receipt[field]
    print(json.dumps(summary))
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
