"""Benchmark native SlimCV APIs against scikit-image 0.26.0."""

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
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


def collect_environment(numpy, scipy, skimage, slimcv):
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
        "reference_thread_limits": THREAD_LIMITS,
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
    from coverage import BOUNDED_DEFAULT_SIZES, select_apis
    from provenance import source_fingerprint
    from run import measure
    from _coverage_catalog import (
        PYRAMID_FUNCTIONS,
        PYRAMID_GENERATOR_FUNCTIONS,
        default_call,
        execution_kind,
        native_dtypes,
        native_functions,
        needs_color_input,
        set_color_default_result,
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
    rng = np.random.default_rng(2026)
    inputs = {}
    results = []
    fallbacks = []
    errors = []
    for size in args.size:
        for api in apis:
            dtypes = native_dtypes(api)
            dtype_name = next((dtype for dtype in ("float64", "uint8") if dtype in dtypes), dtypes[0])
            lo, hi = bounds.get(api, (size, size))
            eff_size = max(lo, min(size, hi))
            is_color = needs_color_input(api)
            key = (eff_size, dtype_name, is_color)
            if key not in inputs:
                shape = (eff_size, eff_size, 3) if is_color else (eff_size, eff_size)
                base = rng.integers(0, 256, shape, dtype=np.uint8)
                dtype = np.dtype(dtype_name)
                if dtype_name == "uint8":
                    inputs[key] = base
                elif dtype_name == "bool":
                    inputs[key] = base >= 128
                elif np.issubdtype(dtype, np.floating):
                    inputs[key] = (base / 255.0).astype(dtype)
                else:
                    inputs[key] = base.astype(dtype)
            data = inputs[key]

            for threads in worker_counts:
                case = {"api": api, "size": eff_size, "dtype": dtype_name, "threads": threads}
                label = f"{api} [{eff_size}, {dtype_name}, {threads} workers]"
                try:
                    slimcv.set_num_threads(threads)
                    module, name = api.rsplit(".", 1)
                    native = getattr(importlib.import_module("slimcv." + module), name)
                    reference = getattr(importlib.import_module("skimage." + module), name)
                    call_args, options = default_call(api, data)
                    if api == "draw.set_color":
                        ref_fn = lambda: set_color_default_result(reference, call_args, options)
                        nat_fn = lambda: set_color_default_result(native, call_args, options)
                    elif api in PYRAMID_GENERATOR_FUNCTIONS or api == "transform.order_angles_golden_ratio":
                        ref_fn = lambda: list(reference(*call_args, **options))
                        nat_fn = lambda: list(native(*call_args, **options))
                    else:
                        ref_fn = lambda: reference(*call_args, **options)
                        nat_fn = lambda: native(*call_args, **options)

                    ref_fn()
                    nat_fn()
                    assert slimcv.get_num_threads() == threads
                    timing = measure(ref_fn, nat_fn, args.repeats, args.target_ms)
                    assert slimcv.get_num_threads() == threads
                    results.append({**case, "backend": execution_kind(api), **timing})
                except NotImplementedError as exc:
                    fallbacks.append({**case, "reason": str(exc)})
                    print(f"{label} fallback: {exc}", file=sys.stderr)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    errors.append({**case, "error": error})
                    print(f"{label} error: {error}", file=sys.stderr)
                else:
                    print(f"{label} {timing['speedup']:.3f}x", file=sys.stderr)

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
            "timing": "Allocation-inclusive, warmed Python calls",
        },
        "source_fingerprint": source_fingerprint(BENCHMARK_DIR.parent, package="slimcv"),
        "environment": collect_environment(np, scipy, skimage, slimcv),
        "summary": summary,
        "results": results,
        "fallbacks": fallbacks,
        "errors": errors,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_summary(summary, output_path)


if __name__ == "__main__":
    main()
