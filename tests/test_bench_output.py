import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "run_slimcv_bench.py"


def _require_skimage():
    if importlib.util.find_spec("skimage") is None:
        pytest.skip("scikit-image required for benchmark CLI tests")


def test_bench_unique_default_output_and_overwrite_guard(tmp_path):
    _require_skimage()
    existing = tmp_path / "receipt.json"
    sentinel = b'{"keep": true}\n'
    existing.write_bytes(sentinel)
    sentinel_hash = hashlib.sha256(sentinel).hexdigest()

    # Refusing to overwrite existing --output without --overwrite
    res_fail = subprocess.run(
        [sys.executable, str(BENCH_SCRIPT), "--output", str(existing)],
        capture_output=True,
        text=True,
    )
    assert res_fail.returncode != 0
    assert hashlib.sha256(existing.read_bytes()).hexdigest() == sentinel_hash

    # --overwrite allows replacing an existing file
    res_ok = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--modules", "transform",
            "--patterns", "transform.order_angles_golden_ratio",
            "--size", "32",
            "--repeats", "1",
            "--target-ms", "1.0",
            "--output", str(existing),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(existing.read_text(encoding="utf-8"))
    assert data["summary"]["measured_count"] == 1
    assert len(data["results"]) == 1
    assert data["results"][0]["api"] == "transform.order_angles_golden_ratio"
    assert data["results"][0]["reference_ms"] > 0
    assert data["results"][0]["cpp_ms"] > 0
    assert "Full report" in res_ok.stdout


def test_bench_default_outputs_are_distinct(tmp_path):
    _require_skimage()
    # Run inside tmp_path so default build/benchmarks/ is isolated from repo build/
    outputs = []
    for _ in range(2):
        res = subprocess.run(
            [
                sys.executable,
                str(BENCH_SCRIPT),
                "--modules", "transform",
                "--patterns", "transform.order_angles_golden_ratio",
                "--size", "32",
                "--repeats", "1",
                "--target-ms", "1.0",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = [ln for ln in res.stdout.splitlines() if "Full report with all slower cases written to " in ln][-1]
        out_path = Path(last_line.split("written to ", 1)[1].strip())
        assert out_path.parts[:2] == ("build", "benchmarks")
        assert (tmp_path / out_path).is_file()
        outputs.append(out_path)
    assert outputs[0] != outputs[1]
