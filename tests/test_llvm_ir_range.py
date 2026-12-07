"""Clang integer range attributes at LLVM function and intrinsic boundaries."""

import pytest

z3 = pytest.importorskip("z3")
from formal.smt import llvm_ir, verify_fft_angle


def function(signature, *body):
    return llvm_ir.Function(f"define {signature} {{\n" + "\n".join(body) + "\n}", "f")


@pytest.mark.parametrize("site", ["parameter", "return", "call_argument", "call_result"])
@pytest.mark.parametrize(("lo", "hi", "allowed"), [
    (2, 5, {2, 3, 4}),
    (-2, 2, {254, 255, 0, 1}),
])
def test_range_boundaries(site, lo, hi, allowed):
    attr = f"range(i8 {lo}, {hi}) "
    arg = attr if site == "parameter" else ""
    ret = attr if site == "return" else ""
    operand = attr if site == "call_argument" else ""
    result = attr if site == "call_result" else ""
    f = function(f"dso_local {ret}i8 @f(i8 {arg}%x, i8 %limit)",
                 f"%v = call {result}i8 @llvm.umin.i8(i8 {operand}%x, i8 %limit)",
                 "ret i8 %v")
    x = z3.BitVec("x", 8)
    outcome = f.run(x, 255)
    solver = z3.Solver()
    solver.add(z3.Or(outcome.defined != z3.Or(*(x == k for k in allowed)),
                     z3.And(outcome.defined, outcome.bits != x)))
    assert solver.check() == z3.unsat


@pytest.mark.parametrize(("x", "zero_poison", "result"), [
    (0, "false", 64), (0, "true", None), (1, "true", 63), (1 << 63, "false", 0),
])
def test_clang_ctlz_range(x, zero_poison, result):
    f = function("i64 @f(i64 noundef %x)",
                 f"%v = tail call range(i64 0, 65) i64 @llvm.ctlz.i64(i64 %x, i1 {zero_poison})",
                 "ret i64 %v")
    outcome = f.run(x)
    if result is None:
        assert z3.is_false(outcome.defined)
    else:
        assert z3.is_true(outcome.defined) and outcome.bits.as_long() == result


@pytest.mark.parametrize("attrs", ["range(i8 0, 4)", "noundef range(i8 0, 4)", "range(i8 0, 4) noundef"])
@pytest.mark.parametrize("site", ["parameter", "call_argument", "call_result"])
def test_unused_poison_and_noundef(site, attrs):
    arg = attrs if site == "parameter" else ""
    operand = attrs if site == "call_argument" else ""
    result = attrs if site == "call_result" else ""
    f = function(f"i8 @f(i8 {arg} %x)",
                 f"%unused = call {result} i8 @llvm.umax.i8(i8 {operand} %x, i8 0)",
                 "ret i8 42")
    assert z3.is_true(f.run(3).defined)
    assert z3.is_true(f.run(4).defined) == ("noundef" not in attrs)


def test_vector_range_is_lane_wise_and_preserves_poison():
    f = function("i8 @f(<2 x i8> range(i8 1, 4) %v, i32 %i)",
                 "%x = call range(i8 2, 5) <2 x i8> @llvm.umax.v2i8(<2 x i8> %v, <2 x i8> zeroinitializer)",
                 "%lane = extractelement <2 x i8> %x, i32 %i", "ret i8 %lane")
    assert z3.is_true(f.run(0x0402, 0).defined)
    assert z3.is_false(f.run(0x0402, 1).defined)  # parameter poison, within result range
    assert z3.is_false(f.run(0x0102, 1).defined)  # outside result range


@pytest.mark.parametrize(("signature", "body"), [
    ("i8 @f(i8 range(i16 0, 4) %x)", ["ret i8 %x"]),
    ("range(i16 0, 4) i8 @f(i8 %x)", ["ret i8 %x"]),
    ("float @f(float range(i32 0, 4) %x)", ["ret float %x"]),
    ("i8 @f(i8 %x)", ["%r = call range(i16 0, 4) i8 @llvm.umin.i8(i8 %x, i8 2)", "ret i8 %r"]),
    ("i8 @f(i8 %x)", ["%r = call i8 @llvm.umin.i8(i8 range(i16 0, 4) %x, i8 2)", "ret i8 %r"]),
    ("i8 @f(i8 range(i8 -1, 255) %x)", ["ret i8 %x"]),
])
def test_invalid_range(signature, body):
    with pytest.raises(llvm_ir.IRError, match="range"):
        function(signature, *body).run(2)


def test_compiled_fft_angle_and_exponent_mutant():
    if not llvm_ir.find_clang():
        pytest.skip("set SLIMCV_FORMAL_CLANG or put clang++ on PATH")
    checks = llvm_ir.Checks()
    verify_fft_angle.verify(checks)
    assert len(checks.rows) == 10
    assert all(row["status"] == "PROVED" for row in checks.rows if row["kind"] == "positive"), checks.rows
    assert [(row["name"], row["status"]) for row in checks.rows if row["kind"] == "negative"] == [
        ("fft_angle_nearest.exponent_mutant", "CAUGHT")
    ]
