"""Verify and time all visible CUDA devices, emitting JSON on stdout.

python benchmarks/verify_pipeline_cuda.py --shape 640 1296 --repeat 21 --min-devices 2

Each GPU gets a fresh interpreter. Isolated measurements run serially, then
those same workers time synchronized bursts, one frame per GPU per burst.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from contextlib import ExitStack
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
from statistics import median
from threading import BrokenBarrierError
from time import perf_counter_ns
import uuid


SEED = 2026
WARMUPS = 3
ERRORS = (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, BrokenBarrierError)


def _discover():
    # CUDA, not nvidia-smi, interprets visibility, UUID prefixes and device order.
    library = 'nvcuda.dll' if os.name == 'nt' else 'libcuda.so.1'
    start = perf_counter_ns()
    try:
        driver = ct.WinDLL(library) if os.name == 'nt' else ct.CDLL(library)
    except OSError as exc:
        raise RuntimeError(f'Cannot load the NVIDIA CUDA driver ({library}): {exc}') from exc
    init = driver.cuInit
    loaded = perf_counter_ns()
    status = init(0)
    initialized = perf_counter_ns()

    def check(code, call):
        if code:
            error = ct.c_char_p()
            driver.cuGetErrorName(code, ct.byref(error))
            reason = error.value.decode() if error.value else f'CUDA error {code}'
            if code == 100:  # CUDA_ERROR_NO_DEVICE
                reason += ': no visible CUDA device; check GPU access and CUDA_VISIBLE_DEVICES'
            raise RuntimeError(f'{call}: {reason}')

    check(status, 'cuInit')
    count, version = ct.c_int(), ct.c_int()
    check(driver.cuDriverGetVersion(ct.byref(version)), 'cuDriverGetVersion')
    check(driver.cuDeviceGetCount(ct.byref(count)), 'cuDeviceGetCount')
    get_uuid = getattr(driver, 'cuDeviceGetUuid_v2', None) or driver.cuDeviceGetUuid
    devices = []
    for ordinal in range(count.value):
        device = ct.c_int()
        name, bus, identifier = ct.create_string_buffer(256), ct.create_string_buffer(32), ct.create_string_buffer(16)
        check(driver.cuDeviceGet(ct.byref(device), ordinal), 'cuDeviceGet')
        check(driver.cuDeviceGetName(name, len(name), device), 'cuDeviceGetName')
        check(driver.cuDeviceGetPCIBusId(bus, len(bus), device), 'cuDeviceGetPCIBusId')
        check(get_uuid(identifier, device), 'cuDeviceGetUuid')
        devices.append({'ordinal': ordinal, 'name': name.value.decode(), 'pci_bus_id': bus.value.decode(),
                        'uuid': str(uuid.UUID(bytes=identifier.raw))})
    return {'driver_api_version': version.value, 'driver_load_ns': loaded - start,
            'cu_init_ns': initialized - loaded, 'devices': devices}


def _initialize(visible, barrier, workers):
    # Runs in a spawned interpreter before loading the driver, NumPy or SlimCV.
    global _barrier
    _barrier = barrier
    os.environ.update(CUDA_VISIBLE_DEVICES=visible, SLIMCV_PIPELINE_BACKEND='cuda' if visible else 'cpu',
                      OMP_NUM_THREADS=str(workers), OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE',
                      OPENBLAS_NUM_THREADS='1', BLIS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    os.environ.pop('SLIMCV_TUNING_PATH', None)


def _summary(samples):
    return {'samples_ns': samples, 'median_ns': median(samples),
            'p95_ns': sorted(samples)[math.ceil(len(samples) * .95) - 1], 'max_ns': max(samples)}


def _rates(samples, pixels, devices=1):
    fps = devices * len(samples) * 1e9 / sum(samples)
    return dict(_summary(samples), frames_per_s=fps, mpixels_per_s=fps * pixels / 1e6)


def _measure(cv, name, plans, image, backend, expected, repeat, barrier, *, resident=False):
    samples, starts, upload, execute, download = [], [], [], [], []
    row = {'backend': backend, 'plan_count': len(plans)}
    for index in range(-1 - WARMUPS, repeat):
        if index >= 0 and barrier is not None:
            barrier.wait()
        if resident:
            start = perf_counter_ns()
            device = cv.DeviceImage.upload(image)
            uploaded = perf_counter_ns()
            for plan in plans:
                device = plan.run_device(device)
            computed = perf_counter_ns()
            value = device.download()
            finished = perf_counter_ns()
            # run_device is CUDA-only; it does not update host plan.explain().
            if not isinstance(device, cv.DeviceImage) or device.device != 0:
                raise RuntimeError(f'{name}: expected a DeviceImage on the worker GPU')
            del device
        else:
            value = image
            start = perf_counter_ns()
            for plan in plans:
                value = plan.run(value)
            finished = perf_counter_ns()
            reports = [plan.explain() for plan in plans]
            for report in reports:
                selected = {word for word in report.split() if word.startswith('backend=')}
                if selected != {f'backend={backend}'}:
                    raise RuntimeError(f'{name}: expected {backend}, got {report}')
            if not samples:
                row['explain'] = reports

        output = {'shape': value.shape, 'dtype': value.dtype.str, 'sha256': hashlib.sha256(value).hexdigest()}
        del value
        if expected is None:  # first forced CPU call
            expected = output
        if output != expected:
            raise ValueError(f'{name} {backend} resident={resident} sample {index}: {output} != CPU {expected}')
        if index == -1 - WARMUPS:
            row.update(first_call_ns=finished - start, output=output)
        if index >= 0:
            samples.append(finished - start)
            if barrier is not None:
                starts.append(start)
            if resident:
                upload.append(uploaded - start)
                execute.append(computed - uploaded)
                download.append(finished - computed)
    row.update(_rates(samples, math.prod(expected['shape'])))
    if starts:
        row['starts_ns'] = starts
    if resident:
        row.update(upload=_summary(upload), run_device_loop=_summary(execute), download=_summary(download),
                   device_ordinal=0)
    return row


def _run(args, target=None, reference=None, concurrent=False):
    backend = 'cpu' if target is None else 'cuda'
    row = {'pid': os.getpid(), 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES']}
    if target is not None and not concurrent:
        row['driver'] = _discover()
        # SlimCV uses ordinal zero. Verify the *remapped* device, not just its model name.
        if row['driver']['devices'] != [dict(target, ordinal=0)]:
            raise RuntimeError(f'CUDA visibility mismatch: expected {target}, saw {row["driver"]["devices"]}')

    import numpy as np
    import slimcv as cv
    cv.set_num_threads(args.workers)
    if cv.get_num_threads() != args.workers:
        raise RuntimeError(f'could not set CPU worker cap to {args.workers}')
    row.update(numpy=np.__version__, slimcv=cv.__version__)
    if target is not None and not concurrent:
        start = perf_counter_ns()
        available = cv.gpu_available()
        row['slimcv_gpu_init_ns'] = perf_counter_ns() - start
        if not available:
            raise RuntimeError('SlimCV could not initialize CUDA; check CUDA build, driver and NVRTC support')

    rng = np.random.default_rng(SEED)
    image = rng.random(args.shape, dtype=np.float32)
    gray = rng.integers(256, size=args.shape, dtype=np.uint8)
    rgb = rng.integers(256, size=(*args.shape, 3), dtype=np.uint8)

    def inputs():
        return {name: hashlib.sha256(array).hexdigest() for name, array in
                (('float32', image), ('uint8', gray), ('rgb_uint8', rgb))}

    row['inputs'] = inputs()
    if reference is not None and reference['inputs'] != row['inputs']:
        raise ValueError('GPU and CPU inputs differ')
    p = cv.Pipeline()
    x = p.input()
    blur = p.gaussian(x)
    edges = p.sobel(blur)
    mask = p.greater(edges, .0625)
    cases = (
        ('gaussian', image, blur, 1),
        ('scharr', image, p.scharr(x), 1),
        ('contrast', image, p.invert(p.clamp(p.add(p.scale(x, 1.5), -.25))), 1),
        ('gaussian_sobel', image, edges, 1),
        ('gaussian_sobel_mask', image, mask, 1),
        ('inverted_byte_mask', gray, p.greater(p.invert(x), 127), 1),
        ('rgb_edges', rgb, p.greater(p.sobel(p.gaussian(p.rgb2gray(x))), .0625), 1),
        ('repeated_gaussian_sobel', image, edges, args.steps),
        ('repeated_gaussian_sobel_mask', image, mask, args.steps),
    )
    results = row['cases'] = {}
    barrier = _barrier if concurrent else None
    for name, source, output, steps in cases:
        # Distinct plans retain backend evidence for *every* host call, without
        # inserting explain() or other probes between the steps of a timed loop.
        start = perf_counter_ns()
        plans = tuple(p.compile(blur) for _ in range(steps - 1)) + (p.compile(output),)
        case = results[name] = {'compile_ns': perf_counter_ns() - start}
        expected = reference['outputs'][name] if reference is not None else None
        case['host'] = _measure(cv, name, plans, source, backend, expected, args.repeat, barrier)
        if target is not None and steps > 1:
            case['resident'] = _measure(cv, name, plans, source, backend, expected, args.repeat, barrier,
                                        resident=True)
    if inputs() != row['inputs']:
        raise ValueError('workload mutated its input')
    return row


def _aggregate(rows, pixels):
    # perf_counter_ns uses the same clock across spawned processes on Python 3.10+.
    # Count elapsed wall time of each burst, not a sum of independent GPU rates.
    windows = [zip(row['starts_ns'], row['samples_ns'], strict=True) for row in rows]
    spans, overlap = [], []
    for burst in zip(*windows, strict=True):
        starts, ends = zip(*((start, start + elapsed) for start, elapsed in burst))
        spans.append(max(ends) - min(starts))
        overlap.append(max(0, min(ends) - max(starts)))
    return dict(_rates(spans, pixels, len(rows)), overlapping_bursts=sum(t > 0 for t in overlap),
                all_calls_overlap_ns=overlap)


def _verify(args, report):
    failures = report['failures']
    mask = report['cuda_visible_devices']
    if mask is not None and mask.split(',')[0].strip() in ('', '-1'):
        raise RuntimeError(f'CUDA_VISIBLE_DEVICES={mask!r} hides all GPUs')
    report['discovery'] = _discover()
    devices = report['discovery']['devices']
    if not devices:
        raise RuntimeError('No CUDA devices visible; check GPU access and CUDA_VISIBLE_DEVICES')
    if len({d['uuid'] for d in devices}) != len(devices):
        raise RuntimeError('The CUDA driver did not return distinct device UUIDs')
    # Multiple MIG instances on one PCI device are not evidence of multiple GPUs.
    physical = report['distinct_pci_devices'] = len({d['pci_bus_id'] for d in devices})
    if physical < args.min_devices:
        failures.append(f'Required {args.min_devices} distinct GPUs, only {physical} visible')
    if physical < 2:
        report['concurrent']['reason'] = 'Only one distinct GPU visible; multi-GPU throughput not measured'

    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(len(devices), timeout=60) if physical > 1 else None
    with ProcessPoolExecutor(1, mp_context=ctx, initializer=_initialize, initargs=('', None, args.workers)) as cpu:
        report['cpu'] = cpu.submit(_run, args).result()
    reference = {'inputs': report['cpu']['inputs'], 'outputs':
                 {name: case['host']['output'] for name, case in report['cpu']['cases'].items()}}

    # Preserve the original selector (including reordered lists and MIG IDs).
    # An ordinal inside the parent's mask is not a physical device number.
    selectors = mask.split(',') if mask is not None else [str(d['ordinal']) for d in devices]
    if len(selectors) < len(devices):
        raise RuntimeError('Cannot isolate all visible devices under CUDA_VISIBLE_DEVICES')
    with ExitStack() as stack:
        pools = []
        for device in devices:
            selector = selectors[device['ordinal']]
            pool = stack.enter_context(ProcessPoolExecutor(1, mp_context=ctx, initializer=_initialize,
                                                           initargs=(selector, barrier, args.workers)))
            pools.append(pool)
            gpu = {'device': device}
            report['gpus'].append(gpu)
            try:
                gpu['isolated'] = pool.submit(_run, args, device, reference).result()
            except ERRORS as exc:
                failures.append(f'{device["uuid"]}: {type(exc).__name__}: {exc}')
        if barrier is None:
            return
        if not all('isolated' in gpu for gpu in report['gpus']):
            report['concurrent']['reason'] = 'Not all visible GPUs passed isolated verification'
            return

        jobs = [pool.submit(_run, args, device, reference, True) for pool, device in zip(pools, devices)]
        _, pending = wait(jobs, return_when=FIRST_EXCEPTION)
        if pending:
            barrier.abort()
        for job, gpu in zip(jobs, report['gpus']):
            try:
                gpu['concurrent'] = job.result()
            except ERRORS as exc:
                failures.append(f'{gpu["device"]["uuid"]} concurrent: {type(exc).__name__}: {exc}')
        if not all('concurrent' in gpu for gpu in report['gpus']):
            report['concurrent']['reason'] = 'Concurrent verification failed'
            return

    aggregate = {}
    for name in reference['outputs']:
        cases = [gpu['concurrent']['cases'][name] for gpu in report['gpus']]
        aggregate[name] = {}
        for mode in ('host', 'resident'):
            if mode in cases[0]:
                stats = _aggregate([case[mode] for case in cases], math.prod(args.shape))
                aggregate[name][mode] = stats
                if not stats['overlapping_bursts']:
                    failures.append(f'{name} {mode}: no overlapping GPU calls observed; use larger images')
    report['concurrent'] = {'performed': True, 'cases': aggregate}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shape', nargs=2, type=int, metavar=('HEIGHT', 'WIDTH'), default=(480, 672))
    parser.add_argument('--repeat', type=int, default=21, help='timed samples per case (minimum 3)')
    parser.add_argument('--steps', type=int, default=4, help='Gaussian passes before Sobel in repeated cases')
    parser.add_argument('--workers', type=int, default=1, choices=range(1, 17), help='CPU thread cap')
    parser.add_argument('--min-devices', type=int, default=1, help='minimum distinct visible PCI devices')
    args = parser.parse_args(argv)
    if min(args.shape) < 1 or args.repeat < 3 or args.steps < 2 or args.min_devices < 1:
        parser.error('positive shape and min-devices, repeat >= 3 and steps >= 2 required')
    report = {
        'schema_version': 1, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'platform': platform.platform(), 'python': platform.python_version(),
        'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'), 'cuda_device_order': os.getenv('CUDA_DEVICE_ORDER'),
        'options': vars(args), 'seed': SEED, 'warmups_after_first': WARMUPS,
        'scope': 'Process-cold cuInit and SlimCV gpu_available (context and module) precede first gaussian host call. '
                 'Warm synchronous wall times include output allocation; checks and barriers are excluded. '
                 'Resident totals include one upload, device-only steps and one final download. '
                 'Every output matches forced CPU shape, dtype and raw SHA-256. P95 is nearest rank. '
                 'Rates divide frames by summed call times, or summed earliest-start to latest-return spans for '
                 'concurrent bursts. Overlap refers to host call windows, not a kernel trace.',
        'gpus': [], 'concurrent': {'performed': False}, 'failures': [],
    }
    try:
        _verify(args, report)
    except ERRORS as exc:
        report['failures'].append(f'{type(exc).__name__}: {exc}')
    report['passed'] = not report['failures']
    print(json.dumps(report, allow_nan=False, separators=(',', ':')))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
