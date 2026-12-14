"""Benchmark native SlimCV APIs against scikit-image 0.26.0."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback
import warnings


BENCHMARK_DIR = Path(__file__).resolve().parent
REFERENCE_VERSION = "0.26.0"
THREAD_LIMITS = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OMP_WAIT_POLICY": "PASSIVE",
}
CASE_FIELDS = ("api", "size", "dtype", "threads", "reference_ms", "cpp_ms", "speedup")
INPUT_SEED = 2026
NEAR_TIE = 0.05
NOISY_MAD = 0.10
COPY_DRIFT = 0.15


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment(numpy, scipy, skimage, slimcv):
    packages = {}
    for name in ("matplotlib", "scikit-learn", "PyWavelets", "networkx", "imageio", "Pillow"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    clock = time.get_clock_info("perf_counter")
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit_image": skimage.__version__,
        "slimcv": slimcv.__version__,
        "avx2": slimcv.has_avx2(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "cpu_identifier": os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "logical_cpus": os.cpu_count(),
        "reference_thread_limits": {key: os.environ[key] for key in THREAD_LIMITS},
        "openmp": slimcv._core.has_openmp,
        "binary_sha256": _sha256(slimcv._core.__file__),
        "optional_packages": packages,
        "matplotlib_backend": os.environ["MPLBACKEND"],
        "timer": {"implementation": clock.implementation, "resolution_ns": clock.resolution * 1e9},
    }


def _relative_mad(values, median):
    return statistics.median(abs(value - median) for value in values) / median


def _host_sample(np):
    """Single-thread copy probe. Count bytes read and written, not peak DRAM bandwidth."""
    available = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                 else getattr(os, "process_cpu_count", os.cpu_count)())
    src = np.full(16 << 20, 137, dtype=np.uint8)
    dst = np.empty_like(src)
    np.copyto(dst, src)
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        np.copyto(dst, src)
        samples.append(time.perf_counter_ns() - start)
    median = statistics.median(samples)
    return {
        "available_cpus": available,
        "load_average_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
        "copy_bytes": 2 * src.nbytes,
        "copy_samples_ns": samples,
        "copy_gbps": 2 * src.nbytes / median,
        "copy_relative_mad": _relative_mad(samples, median),
    }


def _reliability(before, after, repeat, worker_counts):
    ratio = after["copy_gbps"] / before["copy_gbps"]
    flags = []
    if abs(ratio - 1) > COPY_DRIFT:
        flags.append("copy_rate_drift")
    if max(before["copy_relative_mad"], after["copy_relative_mad"]) > NOISY_MAD:
        flags.append("unstable_copy_samples")
    if before["available_cpus"] != after["available_cpus"]:
        flags.append("cpu_availability_changed")
    if any(sample["available_cpus"] and max(worker_counts) > sample["available_cpus"]
           for sample in (before, after)):
        flags.append("worker_cap_exceeds_available_cpus")
    if repeat < 3:
        flags.append("fewer_than_three_samples")
    return {
        "status": "caution" if flags else "no_flags",
        "flags": flags,
        "before": before,
        "after": after,
        "copy_after_before": ratio,
        "copy_drift_threshold": COPY_DRIFT,
        "relative_mad_threshold": NOISY_MAD,
        "scope": "Warmed one-thread NumPy copy (read + write). No process isolation or hardware baseline.",
    }


def _timing_quality(timing):
    reference, current = timing["samples_ms"]
    ref_mad = _relative_mad(reference, timing["reference_ms"])
    cpp_mad = _relative_mad(current, timing["cpp_ms"])
    return {
        "reference_relative_mad": ref_mad,
        "cpp_relative_mad": cpp_mad,
        "noisy": max(ref_mad, cpp_mad) > NOISY_MAD,
        "near_tie": abs(timing["speedup"] - 1) <= NEAR_TIE,
        "faster_rounds": sum(c < r for r, c in zip(reference, current, strict=True)),
    }


def summarize(total_native, total_selected, results, fallbacks, errors):
    results = sorted(results, key=lambda record: record["speedup"])
    speedups = [record["speedup"] for record in results]
    slowest = [{key: record[key] for key in CASE_FIELDS}
               for record in results if record["speedup"] < 1.0]
    return {
        "total_native": total_native,
        "total_selected": total_selected,
        "measured_count": len(results),
        "verified_count": sum(row["verification"]["status"] == "passed" for row in results),
        "partial_check_count": sum(row["verification"]["status"] == "partial" for row in results),
        "timing_only_count": sum(row["verification"]["status"] == "not_checked" for row in results),
        "near_tie_count": sum(row["timing_quality"]["near_tie"] for row in results),
        "noisy_count": sum(row["timing_quality"]["noisy"] for row in results),
        "faster_count": len(results) - len(slowest),
        "slower_count": len(slowest),
        "fallback_count": len(fallbacks),
        "error_count": len(errors),
        "median_speedup": statistics.median(speedups) if speedups else None,
        "geomean_speedup": statistics.geometric_mean(speedups) if speedups else None,
        "min_speedup": speedups[0] if speedups else None,
        "max_speedup": speedups[-1] if speedups else None,
        "top_speedups": [{key: record[key] for key in CASE_FIELDS}
                         for record in reversed(results[-15:])],
        "slowest_cases": slowest,
    }


def print_summary(summary, output):
    print(f"SlimCV vs scikit-image {REFERENCE_VERSION}\n")
    print("| Metric | Value |\n|---|---:|")
    for key, label in (
        ("total_native", "Native APIs"),
        ("total_selected", "Selected APIs"),
        ("measured_count", "Measured"),
        ("verified_count", "Fixture checks passed"),
        ("partial_check_count", "Partial observations"),
        ("timing_only_count", "Timing only"),
        ("near_tie_count", f"Within {NEAR_TIE:.0%} of 1x"),
        ("noisy_count", f"Relative MAD above {NOISY_MAD:.0%}"),
        ("faster_count", "At least as fast (>= 1x)"),
        ("slower_count", "Slower (< 1x)"),
        ("fallback_count", "Fallback"),
        ("error_count", "Errors"),
        ("median_speedup", "Median speedup"),
        ("geomean_speedup", "Geometric mean speedup"),
        ("min_speedup", "Minimum speedup"),
        ("max_speedup", "Maximum speedup"),
    ):
        value = summary[key]
        if key.endswith("_speedup"):
            value = "-" if value is None else f"{value:.3f}x"
        print(f"| {label} | {value} |")
    if summary["partial_check_count"] or summary["timing_only_count"]:
        print("\nSpeed summaries include rows without full fixture checks; see each row's verification scope.")
    print(f"\nFull report with all slower cases written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=positive_int, default=1, help="SlimCV worker count (default: 1)")
    parser.add_argument("--output", type=Path, default=None,
                        help="JSON output path (default: unique file under build/benchmarks/)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow overwriting an existing --output file")
    parser.add_argument("--repeats", type=positive_int, default=5, help="Timing repeats per case (default: 5)")
    parser.add_argument("--target-ms", type=positive_float, default=15.0, help="Target milliseconds per timing batch")
    parser.add_argument("--size", "--sizes", nargs="+", type=positive_int, default=[256],
                        help="Requested square image sizes (default: %(default)s)")
    parser.add_argument("--modules", nargs="+", help="Select registry modules")
    parser.add_argument("--patterns", nargs="+", help="Select API globs within the selected modules")
    parser.add_argument("--scaling", nargs="+", type=positive_int, help="Additional SlimCV worker counts")
    args = parser.parse_args()

    output_path = args.output
    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_path = Path("build/benchmarks") / f"slimcv-bench-{stamp}-{os.getpid()}.json"
    elif output_path.exists() and not args.overwrite:
        parser.error(f"Refusing to overwrite existing output without --overwrite: {output_path}")

    os.environ.update(THREAD_LIMITS)
    os.environ["MPLBACKEND"] = "Agg"
    benchmark_path = str(BENCHMARK_DIR)
    if sys.path[0] != benchmark_path:
        if benchmark_path in sys.path:
            sys.path.remove(benchmark_path)
        sys.path.insert(0, benchmark_path)

    import numpy as np
    import scipy
    import skimage

    if skimage.__version__ != REFERENCE_VERSION:
        parser.error(f"scikit-image=={REFERENCE_VERSION} is required, found {skimage.__version__}")

    warnings.filterwarnings("ignore", message=r"`binary_.*` is deprecated since version 0.26",
                            category=FutureWarning)
    _tests_dir = str(BENCHMARK_DIR.parent / "tests")
    if _tests_dir not in sys.path:
        sys.path.insert(0, _tests_dir)
    import slimcv
    from coverage import BOUNDED_DEFAULT_SIZES, NativeUnsupported, measure_catalog_case, select_apis
    from provenance import source_fingerprint
    from _coverage_catalog import (
        PYRAMID_FUNCTIONS,
        PYRAMID_GENERATOR_FUNCTIONS,
        native_dtypes,
        native_functions,
        needs_color_input,
    )

    all_apis = native_functions()
    try:
        apis = select_apis(all_apis, args.modules, args.patterns)
    except ValueError as exc:
        parser.error(str(exc))

    worker_counts = list(dict.fromkeys([args.workers, *(args.scaling or [])]))
    bounds = {
        **dict.fromkeys((*PYRAMID_FUNCTIONS, *PYRAMID_GENERATOR_FUNCTIONS), (1, 512)),
        "transform.pyramid_expand": (1, 256),
        "measure.find_contours": (2, 362),
        "draw.random_shapes": (4, 256),
        "util.random_noise": (1, 724),
        **BOUNDED_DEFAULT_SIZES,
    }
    results = []
    fallbacks = []
    errors = []
    before = _host_sample(np)
    for size in args.size:
        inputs = {}
        for api in apis:
            dtypes = native_dtypes(api)
            dtype_name = next((dtype for dtype in ("float64", "uint8") if dtype in dtypes), dtypes[0])
            lo, hi = bounds.get(api, (size, size))
            eff_size = max(lo, min(size, hi))
            is_color = needs_color_input(api)
            key = (eff_size, dtype_name, is_color)
            if key not in inputs:
                shape = (eff_size, eff_size, 3) if is_color else (eff_size, eff_size)
                # A narrow rerun must see the same pixels as the complete catalog.
                base = np.random.default_rng(INPUT_SEED).integers(0, 256, shape, dtype=np.uint8)
                dtype = np.dtype(dtype_name)
                if dtype_name == "uint8":
                    inputs[key] = base
                elif dtype_name == "bool":
                    inputs[key] = base >= 128
                elif np.issubdtype(dtype, np.floating):
                    inputs[key] = (base / 255.0).astype(dtype, copy=False)
                else:
                    inputs[key] = base.astype(dtype)
            data = inputs[key]

            for threads in worker_counts:
                case = {"api": api, "size": eff_size, "dtype": dtype_name, "threads": threads}
                label = f"{api} [{eff_size}, {dtype_name}, {threads} workers]"
                try:
                    slimcv.set_num_threads(threads)
                    timing = measure_catalog_case(api, data, threads, args.repeats, args.target_ms)
                    results.append({**case, "timing_quality": _timing_quality(timing), **timing})
                except NativeUnsupported as exc:
                    fallbacks.append({**case, "reason": str(exc)})
                    print(f"{label} fallback: {exc}", file=sys.stderr)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    errors.append({**case, "error": error, "traceback": traceback.format_exc()})
                    print(f"{label} error: {error}", file=sys.stderr)
                else:
                    print(f"{label} {timing['speedup']:.3f}x", file=sys.stderr)

    reliability = _reliability(before, _host_sample(np), args.repeats, worker_counts)
    summary = summarize(len(all_apis), len(apis), results, fallbacks, errors)
    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "reference": skimage.__version__,
            "fallback_enabled": False,
            "selected_apis": apis,
            "worker_counts": worker_counts,
            "sizes": args.size,
            "repeat": args.repeats,
            "target_ms": args.target_ms,
            "input_seed": INPUT_SEED,
            "case_inputs": "Size and dtype describe the carrier. Some APIs use prepared, fixed or file-backed inputs.",
            "explicit_api_workers": {"feature.multiscale_basic_features": 1, "restoration.cycle_spin": 1},
            "timing": "Warmed allocation-inclusive Python calls. Setup, stack maintenance and figure cleanup excluded.",
            "verification": ("Checks compare the declared fixture outputs before timing. "
                             "See each row for exact or numerical criteria and scope; "
                             "not_checked rows provide timing only."),
            "near_tie_threshold": NEAR_TIE,
            "fixture_sha256": {
                name: _sha256(BENCHMARK_DIR.parent / name) for name in (
                    "benchmarks/run_slimcv_bench.py", "benchmarks/run.py", "benchmarks/coverage.py",
                    "tests/_coverage_catalog.py",
                )
            },
        },
        "source_fingerprint": source_fingerprint(BENCHMARK_DIR.parent, package="slimcv"),
        "environment": {**collect_environment(np, scipy, skimage, slimcv), "reliability": reliability},
        "summary": summary,
        "results": results,
        "fallbacks": fallbacks,
        "errors": errors,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if reliability["flags"]:
        print("Timing caution: " + ", ".join(reliability["flags"]), file=sys.stderr)
    print_summary(summary, output_path)
    if errors or fallbacks:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
