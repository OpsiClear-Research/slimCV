"""Run strict-FP C++ witnesses and import their exact binary64 results into Z3."""

from pathlib import Path
import re
import subprocess
import tempfile

import z3

if __package__:
    from .llvm_ir import IRError, bv, find_clang, fp
else:
    from llvm_ir import IRError, bv, find_clang, fp


_PREAMBLE = r"""
#include <bit>
#include <cstdio>
#include <limits>
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53);
static void emit(double x) {
    std::printf("%016llx\n", std::bit_cast<unsigned long long>(x));
}
"""


def run_binary64(source, driver, *, count):
    compiler = find_clang()
    if not compiler:
        raise IRError("clang++ not found")
    # Optimize the pin, but keep the driver calls from folding into constants.
    main = "\n[[clang::optnone]] int main() {\n" + driver + "\n}\n"
    with tempfile.TemporaryDirectory(prefix="slimcv-smt-") as temp:
        harness = Path(temp) / "harness.cpp"
        exe = harness.with_suffix(".exe")
        harness.write_text(_PREAMBLE + source + main, encoding="utf-8")
        command = [compiler, "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                   str(harness), "-o", str(exe)]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=60)
            output = subprocess.run([str(exe)], check=True, capture_output=True, timeout=10).stdout
        except subprocess.CalledProcessError as exc:
            raise IRError(f"{exc}: {exc.stderr.decode(errors='replace').strip()}") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise IRError(f"binary64 harness failed: {exc}") from exc
    words = output.splitlines(keepends=True)
    if len(words) != count or any(not re.fullmatch(rb"[0-9a-f]{16}\r?\n", word) for word in words):
        raise IRError(f"invalid binary64 harness output: expected {count} hexadecimal words")
    return tuple(fp(bv(int(word, 16), 64)) for word in words)


def matches(value, expected, atol=0.0):
    """Compare to an independent finite reference; unordered results always fail."""
    if not atol:
        return z3.fpEQ(value, z3.FPVal(expected, z3.Float64()))
    return z3.And(z3.fpGEQ(value, z3.FPVal(expected - atol, z3.Float64())),
                  z3.fpLEQ(value, z3.FPVal(expected + atol, z3.Float64())))
