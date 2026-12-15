"""Binary64 IR execution, an actual unsorted counterexample and production drift."""

import json

import pytest

z3 = pytest.importorskip("z3")
from formal.smt import llvm_ir, verify_exact_predicates as predicates
from formal.smt.cycle5_checks import EXACT_PRED_CONTROLS, EXACT_PRED_PROOFS

requires_clang = pytest.mark.skipif(not llvm_ir.find_clang(), reason="requires clang++ for predicate IR")


def test_binary64_multiply_rounds_ties_with_gradual_underflow():
    multiply = llvm_ir.Function("""define double @mul(double %a, double %b) {
        %product = fmul double %a, %b
        ret double %product
}
""", "mul")
    # Halfway between adjacent subnormals, including -0 and the first one.
    for magnitude, rounded in ((1, 0), (3, 2), (5, 2)):
        for sign in (0, 1 << 63):
            out = multiply.run(sign | magnitude, 0x3FE0000000000000)
            assert z3.is_true(out.defined) and out.bits.as_long() == sign | rounded


def test_binary64_fabs_clears_only_the_sign_bit():
    absolute = llvm_ir.Function("""define double @abs(double %a) {
        %result = call double @llvm.fabs.f64(double %a)
        ret double %result
}
""", "abs")
    for value in (0, 1, 0x3FF0000000000000, 0x7FF0000000000000, 0x7FF8000000001234):
        out = absolute.run((1 << 63) | value)
        assert z3.is_true(out.defined) and out.bits.as_long() == value


@requires_clang
def test_unsorted_fast_two_sum_recovers_one_at_53_but_loses_it_at_54():
    ir = predicates._compile_predicates()
    for exponent, residual in ((53, 1), (54, 0)):
        large = predicates._word(2**exponent)
        hi, lo = predicates._eft(ir, "fast_two_sum", predicates._word(1), large)
        assert z3.is_true(hi.defined) and hi.bits.as_long() == large.as_long()
        assert z3.is_true(lo.defined) and lo.bits.as_long() == predicates._word(residual).as_long()


@requires_clang
def test_compiled_predicate_evidence(capsys):
    status = predicates.main(["--kernelverify"])
    payload = json.loads(capsys.readouterr().out)
    assert status == 0 and payload["passed"] is True, payload
    results = {row["name"]: row["status"] for row in payload["checks"]}
    assert all(results[name] == "proved" for name in EXACT_PRED_PROOFS)
    assert all(results[name] == "caught" for name in EXACT_PRED_CONTROLS)


@requires_clang
def test_compiled_arithmetic_and_guard_regressions_fail_despite_caught_control(tmp_path, monkeypatch, capsys):
    # Drop the first operand's roundoff in both expansions. Also accept all
    # nonzero rounded determinants, even those inside the uncertainty bound.
    path = "src/spatial_geometry.cpp"
    source = (predicates.ROOT / path).read_text(encoding="utf-8")
    source = source.replace("y = around + bround;", "y = bround;")
    source = source.replace("kCcwErrBoundA * detsum", "0.0")
    (tmp_path / path).parent.mkdir()
    (tmp_path / path).write_text(source, encoding="utf-8")
    monkeypatch.setattr(predicates, "ROOT", tmp_path)
    status = predicates.main(["--json"])
    payload = json.loads(capsys.readouterr().out)
    assert status != 0 and payload["passed"] is False, payload
    results = {row["name"]: row["status"] for row in payload["checks"]}
    assert all(results.get(name) == "FAILED" for name in EXACT_PRED_PROOFS), payload
    assert all(results.get(name) == "CAUGHT" for name in EXACT_PRED_CONTROLS), payload
