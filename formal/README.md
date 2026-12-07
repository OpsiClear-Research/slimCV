# SlimCV Formal Verification (`Basis` Structural & Refinement Layers)

`formal/` implements the non-overlapping machine-checked proof layers of SlimCV's **Basis** 4-Invariant Framework:

1. **Structural & Memory Soundness (`formal/lean/` — Lean 4 core, zero Mathlib):**
   - `PartitionOmp.lean`: Proves contiguity, disjointness, bounds safety, and exact length summation of [execution.cpp](../src/execution.cpp)'s OpenMP thread partitioner for all `length` and `team > 0`.
   - `CheckOverlap.lean`: Proves equivalence and 64-bit wrap-safety of [pixel_ops.cpp](../src/pixel_ops.cpp)'s overflow-free pointer interval distance check (including exact characterization of zero-length edge aliasing).
   - `NormalizeIndex.lean`: Proves negative axis normalization roundtrips and bounds invariants.
   - `AxiomsCheck.lean`: Audits every exported theorem with `#print axioms` (forbids `sorryAx` and non-standard axioms).
   - **Hardening Check #1 ([source_pins.json](source_pins.json)):** Pins canonical-LF SHA-256 hashes of verified C++ regions in `src/execution.cpp` and `src/pixel_ops.cpp` so any unverified C++ edit fails CI immediately.

2. **Compiler-in-the-Loop Bit-Exact Refinement (`formal/smt/` — Clang LLVM-IR -> Z3 SMT):**
   - `verify_resize_cast.py`: Compiles [resize_cast.hpp](../src/resize_cast.hpp) to LLVM IR and proves bit-exact truncation/mask behavior over all `2^64` IEEE-754 `double` patterns.
   - `verify_fft_angle.py`: Compiles [fft_angle.hpp](../src/fft_angle.hpp) and verifies IEEE-754 `double` angle exponent/mantissa construction.
   - `verify_simd_equiv.py`: Compiles [simd_integer_avx2.hpp](../src/simd_integer_avx2.hpp) and AVX2 channel ops (`-mavx2 -O2 -S -emit-llvm`) and proves 256-bit vector vs scalar equivalence plus negative mutant catching.
   - **Hardening Check #2:** Fail-closed LLVM-IR parser, UB/poison checks, negative bug-injection controls (`CAUGHT`), and differential native execution checks.

## Usage

Run all Lean 4 + LLVM-IR/Z3 proofs and emit a structured receipt (Linux / WSL / CI):

```bash
python3 formal/run_formal.py --all --require-tools --receipt build/verify-receipts/formal-verify.json
```

Run hermetic runner and contract checks cleanly on any OS (see [test_formal_runner.py](../tests/test_formal_runner.py)):

```bash
pytest -q tests/test_formal_runner.py tests/test_repo_contracts.py
```

`formal/` is excluded from runtime wheels ([pyproject.toml](../pyproject.toml)) and the native SDK ([CMakeLists.txt](../CMakeLists.txt)). Layer 4 performance checks live in `formal/verify_perf.py` and are orchestrated with all layers via `kernelverify run --config kernelverify.toml --require-tools`. See [run_formal.py](run_formal.py) for environment overrides.
