"""Export a bounded SlimCV scheduling claim; optionally check it with KernelVerify.

The graph, legal lowerings and logical cost rules are project assumptions, not
proofs about C++ instructions. Only the selected plan (and, with --pairs, the
independent plans) is executed. No latency observation enters the objective.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

try:
    import numpy as np
    import slimcv as cv
    if __package__:
        from .pipeline_evidence import environment
        from .pipeline_execution import _backend, dispatch, equal
    else:
        from pipeline_evidence import environment
        from pipeline_execution import _backend, dispatch, equal
except ImportError:  # Allow --smt Z3 checks without native slimcv/numpy installed.
    np = None  # type: ignore[assignment]
    cv = None  # type: ignore[assignment]


SHAPE = (97, 61)  # Four-row CPU ring, SIMD tails and a partial CUDA ballot block.
FILTERS = (('sobel', 1/32), ('scharr', 1/16))
GAUSSIAN = dict(sigma=1., truncate=4., mode='reflect')
_N = prod(SHAPE)
_PLANE = 4 * _N
_RING = (4 * SHAPE[1] * 4 + 63) // 64 * 64
_BLOCKS = (_N + 255) // 256
_BALLOT = _BLOCKS * 32
# Every internal 256-site block boundary has four valid sites on either side.
_HALO = 2 * 4 * (_BLOCKS - 1)
_SOURCES = ('include/slimcv/pipeline.hpp', 'src/bind_pipeline.cpp', 'src/image.cpp',
            'src/pipeline_batch.cpp', 'src/pipeline_image.cpp', 'src/pipeline_rgb_rows.hpp', 'src/pipeline_gpu.cpp')
_OUTPUTS = ('model.json', 'claim.json', 'timings.json', 'receipt.json', 'evidence.json')


def model(backend='cpu', *, cpu_fusion=True):
    """Describe the entire search space before observing the production schedule."""
    if backend not in ('cpu', 'cuda'):
        raise ValueError('backend must be cpu or cuda')
    graph = [dict(id='input', deps=[]), dict(id='vertical', deps=['input']),
             dict(id='gaussian', deps=['vertical'])]
    axes = dict(placement=['cpu', 'cuda'], residency=['host', 'retain', 'reload'],
                blur=['shared', 'recompute'], storage=['streamed', 'materialized'],
                gradients=['paired', 'independent'])
    for name, _ in FILTERS:
        graph.extend((dict(id=name, deps=['gaussian']), dict(id=name + '_mask', deps=[name])))
        axes[name] = ['fused', 'staged']
    forbid = [dict(placement='cpu', residency='retain'), dict(placement='cpu', residency='reload'),
              dict(placement='cuda', residency='host'), dict(placement='cuda', storage='streamed'),
              dict(placement='cuda', gradients='paired'), dict(blur='shared', residency='reload'),
              dict(blur='recompute', gradients='paired')]
    if backend == 'cuda':
        scope = 'Forced CUDA: CPU placement is excluded.'
        forbid.append(dict(placement='cpu'))
    else:
        scope = 'Both CPU and hypothetical CUDA placement, regardless of local GPU availability.'
        if not cpu_fusion:
            scope += ' Incompatible SDK/predicate SIMD: no CPU mask fusion, pairing or streaming.'
            forbid.extend(dict(placement='cpu', **condition) for condition in (
                dict(storage='streamed'), dict(gradients='paired'), dict(sobel='fused'), dict(scharr='fused')))

    terms = []

    def add(when, **cost):
        terms.append(dict(when=when, cost=cost))

    # Two logical dot products; two magnitudes, one set of differences, two predicates.
    add({}, operations=(2*17 + 2*15 + 6 + 2)*_N, traversals=1, traffic_bytes=_PLANE + 2*_N)
    add(dict(blur='recompute'), operations=2*17*_N, traversals=1, traffic_bytes=_PLANE)
    add(dict(gradients='independent'), operations=6*_N)
    add(dict(storage='streamed'), scratch_bytes=_RING)
    add(dict(storage='materialized'), scratch_bytes=_PLANE, traversals=1, traffic_bytes=2*_PLANE)
    add(dict(storage='materialized', blur='recompute'), traffic_bytes=_PLANE)
    add(dict(storage='materialized', gradients='independent'), traversals=1, traffic_bytes=_PLANE)
    for name, _ in FILTERS:
        add({name: 'staged'}, traversals=1, traffic_bytes=2*_PLANE)
        add({name: 'staged', 'placement': 'cuda'}, launches=1)
    # One gradient slot for any staged comparison. A second is needed only
    # when one traversal writes both magnitudes before either can be consumed.
    add(dict(sobel='staged'), scratch_bytes=_PLANE)
    add(dict(sobel='fused', scharr='staged'), scratch_bytes=_PLANE)
    both = dict(sobel='staged', scharr='staged')
    add(dict(**both, storage='streamed', blur='shared'), scratch_bytes=_PLANE)
    add(dict(**both, storage='materialized', gradients='paired'), scratch_bytes=_PLANE)
    add(dict(placement='cuda'), operations=17*_HALO, launches=3, host_transfer_bytes=_PLANE + 2*_BALLOT)
    add(dict(placement='cuda', blur='recompute'), operations=17*_HALO, launches=1)
    add(dict(residency='reload'), host_transfer_bytes=_PLANE)

    contract = (
        f'{scope} One contiguous finite 97x61 float32 host image, normal FP, host worker cap 1. '
        'Precise sigma=1 truncate=4 reflect Gaussian: vertical then horizontal 9-tap passes, '
        'double accumulation, float32 rounding after each. Repeated-edge float32 normalized '
        'magnitudes. Ordered host bool bytes: Sobel > 1/32, Scharr > 1/16. '
        'Whole graph on one backend. Host is CPU; retain uploads once, reload uploads per independent '
        'CUDA call. Blur once or twice, streamed to consumers or stored; paired gradients share six '
        'differences. Each predicate is fused or reads a stored magnitude. CUDA stores the blur, '
        'launches one paired-axis Gaussian per evaluation and one kernel per gradient and staged '
        'predicate. Its 256-site blocks duplicate four vertical dots on each side of every internal cut. '
        'Operations: 9 multiplies + 8 adds per logical dot before SIMD folding; six differences per '
        'neighborhood, six multiplies + four adds for dx/dy and two squares + add + sqrt + divide '
        'per gradient, one comparison per mask. No setup, casts, indexing or packing. '
        'Traversals count full-image sweeps after fusion; traffic counts one whole read/write per '
        'image stream per sweep, including unpacked mask writes, not tap loads or link traffic. '
        'Scratch cap: two logical float32 planes. Count the 64-byte-rounded four-row CPU ring or '
        'one blur plane, plus simultaneous staged magnitudes; serial consumers reuse slots. '
        'Exclude input/output, other alignment, kernel-local and transfer staging. Host transfers '
        'count uploads and 32 bytes per 256-site ballot block per mask, not weights. '
        'These are schedule axioms, including unimplemented alternatives, not measured costs. '
        'Minimize logical operations only; ties are allowed. No latency or global optimality claim.')
    return dict(schema='kernelverify.optimality.model.v1', name='SlimCV precise Gaussian mask fanout',
                contract=contract, graph=graph, axes=[dict(id=k, values=v) for k, v in axes.items()],
                forbid=forbid, terms=terms, limits=dict(scratch_bytes=2*_PLANE), objective='operations')


def cost(selection):
    """Direct schedule accounting, independent of the exported additive terms."""
    cuda = selection['placement'] == 'cuda'
    stream = selection['storage'] == 'streamed'
    blurs = 1 if selection['blur'] == 'shared' else 2
    neighborhoods = 1 if selection['gradients'] == 'paired' else 2
    staged = sum(selection[name] == 'staged' for name, _ in FILTERS)
    consumers = blurs if stream else neighborhoods
    gradient_planes = staged if consumers == 1 else min(1, staged)
    sweeps = blurs + (0 if stream else neighborhoods) + staged
    dots = blurs * (2*_N + (_HALO if cuda else 0))
    streams = blurs + 2*staged + (0 if stream else blurs + neighborhoods)
    uploads = 2 if selection['residency'] == 'reload' else 1
    return dict(operations=dots*17 + (6*neighborhoods + 2*(15+1))*_N, traversals=sweeps,
                traffic_bytes=streams*_PLANE + 2*_N, scratch_bytes=(_RING if stream else _PLANE) + gradient_planes*_PLANE,
                host_transfer_bytes=uploads*_PLANE + 2*_BALLOT if cuda else 0, launches=sweeps if cuda else 0)


def _feasible(spec):
    domains = {a['id']: a['values'] for a in spec['axes']}
    for values in product(*domains.values()):
        selection = dict(zip(domains, values, strict=True))
        if any(rule.items() <= selection.items() for rule in spec['forbid']):
            continue
        metrics = cost(selection)
        if all(metrics[key] <= limit for key, limit in spec['limits'].items()):
            yield selection, metrics


def _image():
    pixels = np.random.default_rng(707).random(SHAPE, dtype=np.float32)
    # A linear ramp survives the normalized blur at the center. Equal dx,dy
    # make each dyadic threshold an exact tie, exposing >= in either branch.
    axis = np.arange(13, dtype=np.float32)
    ramp = np.add.outer(axis, axis)
    pixels[:13, :13] = ramp / 64
    pixels[-13:, -13:] = ramp / 32
    return pixels


def _reference(pixels):
    blurred = cv._core.gaussian(pixels, **GAUSSIAN)
    masks = []
    for name, threshold in FILTERS:
        edge = cv._core.gradient(blurred, name)
        if not np.any(edge == threshold):
            raise AssertionError(f'{name} reference lacks an exact comparison tie')
        masks.append(edge > threshold)
    if np.array_equal(*masks):
        raise AssertionError('reference cannot distinguish output order')
    return masks


def _check_outputs(actual, expected):
    if not isinstance(actual, tuple) or len(actual) != len(FILTERS):
        raise AssertionError('expected two ordered masks')
    for (name, _), result, reference in zip(FILTERS, actual, expected, strict=True):
        equal(result, reference, name + ' mask vs unfused SDK')


def _selection(report, backend, cpu_fusion):
    """Require executed image-engine evidence, not just graph text or a CPU feature header."""
    dispatch(report, backend)
    cuda = backend == 'cuda'
    batch = re.findall(r'^automatic batch width=2 sources=1 horizontal=2 branch_workers=1 prefix=(\w+)$',
                       report, re.MULTILINE)
    stream = batch == ['streamed']
    paired = 'shared-derivatives' in report
    rows = re.findall(r'\bf32 97x61x1 [^\n]+', report)
    if ((batch != ['grouped'] if cuda else batch not in (['streamed'], ['materialize'])) or
            len(rows) != report.count('backend=') or
            len(rows) != (1 if cuda or stream else 2) or
            'sigma=1 truncate=4 border=reflect precision=precise' not in report):
        raise RuntimeError(f'unexpected Gaussian batch: {report}')
    required = {'horizontal=2', 'workers=1', 'tiles=1', 'halo=5', 'precision=precise'}
    mask = 'fused'
    if cuda:
        required.update(('stages=6', 'passes=3', 'cuda_prefix_stages=1',
                         f'cuda_payload_bytes={_PLANE + 2*((_N+7)//8)}',
                         f'cuda_transfer_bytes={_PLANE + 2*_BALLOT}'))
    elif stream:
        required.update(('stages=5', 'passes=1', 'gaussian=streamed', 'shared-derivatives', f'scratch_bytes={_RING}'))
    else:
        # Do not infer optimality from the independent capability probe.
        # Recognize a stored blur and staged tails even when fusion was legal.
        if not {'stages=1', 'passes=1', 'workers=1', 'halo=4', 'precision=precise'} <= set(rows[0].split()):
            raise RuntimeError(f'unexpected materialized Gaussian: {report}')
        required -= {'halo=5', 'precision=precise'}
        required.update(('halo=1', 'stages=4'))
        if paired:
            required.update(('passes=1', 'scratch_bytes=0'))
        else:
            mask = 'staged'
            required.update(('passes=4', f'scratch_bytes={(_PLANE+63)//64*64}'))
    if (not required <= set(rows[-1].split()) or (paired and (cuda or not cpu_fusion)) or
            ('gaussian=streamed' in report) != stream):
        raise RuntimeError(f'unexpected executed {backend} schedule: {report}')
    return dict(placement=backend, residency='retain' if cuda else 'host', blur='shared',
                storage='streamed' if stream else 'materialized', gradients='paired' if paired else 'independent',
                sobel=mask, scharr=mask)


def _timings(pairs, plan, singles, pixels, expected, backend, cpu_fusion):
    left, right = singles
    calls = {'shared': lambda: plan.run(pixels), 'recompute': lambda: (left.run(pixels), right.run(pixels))}
    samples = []
    for i in range(-2, pairs):
        order = ('shared', 'recompute') if i % 2 == 0 else ('recompute', 'shared')
        row = dict(first=order[0])
        for name in order:
            run = calls[name]
            start = perf_counter_ns()
            outputs = run()
            row[name] = perf_counter_ns() - start
            _check_outputs(outputs, expected)
            del outputs
            if name == 'shared':
                _selection(plan.explain(), backend, cpu_fusion)
            else:
                for single in singles:
                    report = single.explain()
                    dispatch(report, backend)
                    if 'precision=precise' not in report or (backend == 'cpu' and
                            ('gaussian=streamed' in report) != cpu_fusion):
                        raise RuntimeError(f'unexpected independent branch: {report}')
        if i >= 0:
            samples.append(row)
    return dict(schema='slimcv.schedule.timings.v1', backend=backend, warmup_pairs=2, pairs_ns=samples,
                protocol='Alternating allocation-inclusive host calls: one shared plan vs two independent plans. '
                         'Includes CUDA transfers. Compilation, output checks and explain are outside each sample.')


def _execute(backend, pairs):
    if backend == 'cuda' and not cv.gpu_available():
        raise RuntimeError('CUDA verification requires a CUDA-enabled build and a visible device')
    pixels = _image()
    input_sha = sha256(pixels).hexdigest()
    expected = _reference(pixels)
    cpu_fusion = True
    probe = None
    if backend == 'cpu':
        # Resolve the mask backend guard independently, before compiling the fanout.
        q = cv.Pipeline()
        predicate = q.compile(q.greater(q.input(), .5))
        equal(predicate.run(pixels), pixels > .5, 'pointwise probe')
        probe = dispatch(predicate.explain(), 'cpu')
        cpu_fusion = cv._core.has_avx2() == (probe != 'scalar')
    spec = model(backend, cpu_fusion=cpu_fusion)
    p = cv.Pipeline()
    blur = p.gaussian(p.input(), **GAUSSIAN, precision='precise')
    masks = [p.greater(getattr(p, name)(blur), threshold) for name, threshold in FILTERS]
    plan = p.compile(*masks)
    outputs = plan.run(pixels)
    report = plan.explain()
    selection = _selection(report, backend, cpu_fusion)
    _check_outputs(outputs, expected)
    claim = dict(schema='kernelverify.optimality.claim.v1', selection=selection, cost=cost(selection))
    timings = None
    if pairs:
        singles = tuple(p.compile(mask) for mask in masks)
        timings = _timings(pairs, plan, singles, pixels, expected, backend, cpu_fusion)
    if sha256(pixels).hexdigest() != input_sha:
        raise AssertionError('pipeline mutated the input')
    simds = sorted(set(re.findall(r'\bsimd=(\S+) backend=cpu', report)))
    evidence = dict(schema='slimcv.schedule.evidence.v1', backend=backend, worker_cap=1, predicate_simd=probe,
                    environment=environment(backend, simds, _SOURCES), explain=report, input_sha256=input_sha,
                    shape=list(SHAPE), dtype=pixels.dtype.name, bitwise=True, reference='unfused SDK + NumPy strict >',
                    ordered_outputs=[dict(id=name + '_mask', sha256=sha256(result).hexdigest())
                                     for (name, _), result in zip(FILTERS, outputs, strict=True)])
    return spec, claim, evidence, timings


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate KernelVerify receipt field')
    return result


def _validate_receipt(receipt, spec, claim, hashes):
    # Recount the complete domain with direct accounting, not the claim or
    # the checker's witness. Ties must name the first declared minimizer.
    total = prod(len(a['values']) for a in spec['axes'])
    feasible = 0
    best = witness = selected = None
    for choice, metrics in _feasible(spec):
        feasible += 1
        if best is None or metrics['operations'] < best:
            best, witness = metrics['operations'], choice
        if choice == claim['selection']:
            selected = metrics
    if selected != claim['cost'] or selected is None or best != selected['operations']:
        raise ValueError(f'claim is not a feasible logical minimum; minimizing witness: {witness}')
    numbers = dict(total=total, feasible=feasible, optimal_cost=best, selected_cost=best, gap=0)
    keys = {'schema', 'passed', 'reason', 'objective', 'witness', *numbers, *hashes}
    if (not isinstance(receipt, dict) or receipt.keys() != keys or
            receipt['schema'] != 'kernelverify.optimality.receipt.v1' or receipt['passed'] is not True or
            not isinstance(receipt['reason'], str) or receipt['objective'] != spec['objective'] or
            receipt['witness'] != witness or any(receipt[k] != v for k, v in hashes.items()) or
            any(type(receipt[k]) is not int or receipt[k] != v for k, v in numbers.items())):
        raise ValueError('invalid or mismatched KernelVerify optimality receipt')


def _check(executable, folder, spec, claim, hashes):
    receipt = folder / 'receipt.json'
    result = subprocess.run([str(executable.resolve()), 'optimality', '--spec', str(folder / 'model.json'),
                             '--claim', str(folder / 'claim.json'), '--out', str(receipt)],
                            capture_output=True, text=True)
    for name in ('model', 'claim'):
        if sha256((folder / f'{name}.json').read_bytes()).hexdigest() != hashes[name + '_sha256']:
            raise ValueError(f'KernelVerify input changed: {name}.json')
    if result.returncode:
        detail = receipt.read_text(encoding='utf-8') if receipt.exists() else result.stderr or result.stdout
        raise RuntimeError(f'KernelVerify failed ({result.returncode}): {detail}')
    raw = receipt.read_bytes()
    _validate_receipt(json.loads(raw, object_pairs_hook=_unique), spec, claim, hashes)
    return sha256(raw).hexdigest()


def _write(path, payload):
    raw = (json.dumps(payload, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def verify(out, *, backend='cpu', kernelverify=None, pairs=0):
    """Publish only complete runs. Never reuse an earlier proof or timing file."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in _OUTPUTS:
        (out / name).unlink(missing_ok=True)
    if pairs < 0 or backend not in ('cpu', 'cuda'):
        raise ValueError('expected nonnegative pair count and cpu or cuda backend')
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        with _backend(backend):
            spec, claim, evidence, timings = _execute(backend, pairs)
    finally:
        cv.set_num_threads(previous)
    with TemporaryDirectory(dir=out) as stage:
        folder = Path(stage)
        hashes = dict(model_sha256=_write(folder / 'model.json', spec), claim_sha256=_write(folder / 'claim.json', claim))
        evidence.update(hashes, optimality_checked=kernelverify is not None)
        if kernelverify is not None:
            evidence['receipt_sha256'] = _check(Path(kernelverify), folder, spec, claim, hashes)
        if timings is not None:
            evidence['timings_sha256'] = _write(folder / 'timings.json', dict(timings, **hashes))
        _write(folder / 'evidence.json', evidence)
        for name in _OUTPUTS:
            path = folder / name
            if path.exists():
                path.replace(out / name)
    return evidence


def verify_smt():
    """Run Z3 SMT checks for DAG pipeline composition and guided_filter invariants."""
    import z3  # Lazy import so CPU/CUDA schedule tools work without z3 installed.

    rows = []

    def check(name, violation, *, detail, witness=None, negative=False):
        solver = z3.Solver()
        solver.set(timeout=60000)
        solver.add(violation)
        answer = solver.check()
        if answer == z3.unknown:
            status = "UNKNOWN"
            detail += f"; {solver.reason_unknown()}"
        elif answer == z3.unsat:
            status = "MISSED" if negative else "PROVED"
            detail += " (UNSAT)"
        else:
            status = "CAUGHT" if negative else "FAILED"
            detail += " (SAT)"
            if witness:
                detail += " " + witness(solver.model())
        rows.append(dict(
            name=name,
            status=status,
            kind="negative" if negative else "positive",
            detail=detail,
        ))

    # 1. DAG pipeline: remap -> rgb2gray -> gaussian -> sobel > t
    # DTypes: 0=u8, 1=f32, 2=f64, 3=boolean
    h, w, c_in, dtype_in, remap_order, aux_dtype = z3.Ints(
        "h w c_in dtype_in remap_order aux_dtype"
    )
    gauss_radius = z3.Int("gauss_radius")
    fast_prec = z3.Bool("fast_prec")

    valid_input = z3.And(
        h >= 1, w >= 1, c_in == 3,
        z3.Or(dtype_in == 0, dtype_in == 1, dtype_in == 2),
        0 <= remap_order, remap_order <= 6,
        z3.Or(aux_dtype == 1, aux_dtype == 2),
        gauss_radius >= 0,
    )
    # Stage 1: remap preserves shape (h, w, 3), dtype, halo=0
    c_1, dtype_1, halo_1 = c_in, dtype_in, z3.IntVal(0)
    # Stage 2: rgb2gray converts 3 -> 1 channels, promotes u8 -> f64, halo=0
    c_2 = z3.IntVal(1)
    dtype_2 = z3.If(dtype_1 == 0, z3.IntVal(2), dtype_1)
    halo_2 = z3.IntVal(0)
    # Stage 3: gaussian requires fast_prec => dtype_2 == f32; preserves (h, w, 1) & dtype, halo=gauss_radius
    valid_gauss_prec = z3.Implies(fast_prec, dtype_2 == 1)
    c_3, dtype_3, halo_3 = c_2, dtype_2, gauss_radius
    # Stage 4: sobel requires 1 channel & float dtype; preserves (h, w, 1) & dtype, halo=1
    c_4, dtype_4, halo_4 = c_3, dtype_3, z3.IntVal(1)
    # Stage 5: greater(t) produces boolean mask (h, w, 1), halo=0
    c_5, dtype_5, halo_5 = c_4, z3.IntVal(3), z3.IntVal(0)

    halo_total = halo_1 + halo_2 + halo_3 + halo_4 + halo_5
    padded_h = h + 2 * halo_total
    padded_w = w + 2 * halo_total

    dag_ok = z3.And(
        c_1 == 3,
        c_2 == 1, c_3 == 1, c_4 == 1, c_5 == 1,
        z3.Or(dtype_2 == 1, dtype_2 == 2),
        z3.Or(dtype_3 == 1, dtype_3 == 2),
        z3.Or(dtype_4 == 1, dtype_4 == 2),
        dtype_5 == 3,
        z3.Implies(dtype_in == 0, z3.And(dtype_2 == 2, z3.Not(fast_prec))),
        halo_total >= 1,
        h >= 1, w >= 1,
        padded_h >= h, padded_w >= w,
        padded_h >= 3, padded_w >= 3,
    )
    check(
        "schedule.dag_remap_rgb2gray_gaussian_sobel",
        z3.And(valid_input, valid_gauss_prec, z3.Not(dag_ok)),
        detail="remap -> rgb2gray -> gaussian -> sobel > t preserves positive extents, float/bool dtypes, precision guard, and halo >= 1",
    )

    # 2. Fused guided_filter integral-image box variance denominator positivity & output bounds
    i0, i1, var_raw, eps, i_min, i_max, i_cur, mean_i, p_min, p_max, mean_p = z3.Reals(
        "i0 i1 var_raw eps i_min i_max i_cur mean_i p_min p_max mean_p"
    )
    mean_2 = (i0 + i1) / 2
    var_2 = (i0 * i0 + i1 * i1) / 2 - mean_2 * mean_2
    var_clamped = z3.If(var_raw >= 0, var_raw, z3.RealVal(0))
    denom = var_clamped + eps

    # Self-guided convex output bound (p = I) and constant-guide bound (var_I = 0)
    a_self = var_clamped / denom
    q_self = a_self * i_cur + (1 - a_self) * mean_i

    gf_pre = z3.And(
        eps > 0,
        i_min <= i_cur, i_cur <= i_max,
        i_min <= mean_i, mean_i <= i_max,
        p_min <= mean_p, mean_p <= p_max,
    )
    gf_props = z3.And(
        var_2 >= 0,
        denom >= eps,
        denom > 0,
        0 <= a_self, a_self < 1,
        i_min <= q_self, q_self <= i_max,
        # Constant guide patch (var_raw == 0 => a == 0, q == mean_p in [p_min, p_max])
        z3.Implies(var_raw == 0, z3.And(a_self == 0, p_min <= mean_p, mean_p <= p_max)),
    )
    check(
        "schedule.guided_filter_var_eps_and_bounds",
        z3.And(gf_pre, z3.Not(gf_props)),
        detail="guided_filter var + eps >= eps > 0, box variance >= 0, and convex output bounds preserved",
    )

    # Negative control: eps = 0 on a constant patch yields var + eps = 0.
    var_mut, eps_mut = z3.Reals("var_mut eps_mut")
    check(
        "schedule.mutant.guided_filter_zero_eps",
        z3.And(var_mut >= 0, eps_mut >= 0, var_mut + eps_mut == 0),
        negative=True,
        detail="guided_filter with eps = 0 allows zero variance denominator on constant guide patch",
        witness=lambda m: f"var={m.eval(var_mut, True)}, eps={m.eval(eps_mut, True)}",
    )

    passed = bool(rows) and all(r["status"] in ("PROVED", "CAUGHT") for r in rows)
    return dict(tool="verify_schedule", passed=passed, checks=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='directory for model, claim and execution evidence')
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu',
                        help='CPU compares both placements; CUDA checks a forced, host-inclusive CUDA model')
    parser.add_argument('--kernelverify', type=Path, help='opt in to validation with this KernelVerify executable')
    parser.add_argument('--pairs', type=int, default=0, help='optional number of warmed alternating timing pairs')
    parser.add_argument('--smt', action='store_true', help='run Z3 SMT checks for DAG composition and guided_filter')
    parser.add_argument('--json', action='store_true', help='emit JSON output in --smt mode')
    args = parser.parse_args(argv)
    if args.smt:
        result = verify_smt()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            for row in result['checks']:
                print(f"{row['status']:7} {row['name']}  {row['detail']}")
        return int(not result['passed'])
    if args.out is None:
        parser.error('the following arguments are required: --out')
    try:
        evidence = verify(args.out, backend=args.backend, kernelverify=args.kernelverify, pairs=args.pairs)
    except (AssertionError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    print(json.dumps(dict(out=str(args.out), backend=args.backend, bitwise=evidence['bitwise'],
                          optimality_checked=evidence['optimality_checked'], pairs=args.pairs)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
