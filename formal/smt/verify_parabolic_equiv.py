"""Verify integer parabolic lower-envelope intersection predicate against 128-bit math."""

import z3

if __package__:
    from .parabolic_checks import PARABOLIC_CONTROLS, PARABOLIC_PROOFS, valid_parabolic_checks
    from .llvm_ir import Function, IRError, bv, compile_ir, run_cli, truth_bit
else:
    from parabolic_checks import PARABOLIC_CONTROLS, PARABOLIC_PROOFS, valid_parabolic_checks
    from llvm_ir import Function, IRError, bv, compile_ir, run_cli, truth_bit


def harness() -> str:
    return """
#include <cstdint>
#include "parabolic_envelope_detail.hpp"

extern "C" bool parabolic_hidden_int_kernel(
    std::int64_t a_pos, std::int64_t b_pos, std::int64_t c_pos,
    std::int64_t a_cost, std::int64_t b_cost, std::int64_t c_cost) noexcept {
    return slimcv::detail::parabolic_hidden_int(a_pos, b_pos, c_pos, a_cost, b_cost, c_cost);
}

extern "C" bool parabolic_hidden_strict_gt_mutant(
    std::int64_t a_pos, std::int64_t b_pos, std::int64_t c_pos,
    std::int64_t a_cost, std::int64_t b_cost, std::int64_t c_cost) noexcept {
    const std::int64_t dx_ab = b_pos - a_pos;
    const std::int64_t dx_bc = c_pos - b_pos;
    const std::int64_t lhs = (b_cost - a_cost + (b_pos * b_pos - a_pos * a_pos)) * dx_bc;
    const std::int64_t rhs = (c_cost - b_cost + (c_pos * c_pos - b_pos * b_pos)) * dx_ab;
    return lhs > rhs;
}
"""


class _IntLifter:
    """Translate BitVec LLVM-IR DAGs to exact Z3 Ints with per-op signed overflow guards.

    Every arithmetic node of width `w` records `-(2^(w-1)) <= val <= 2^(w-1) - 1`.
    When all recorded guards are proved across the domain (UNSAT on negation),
    the integer translation is bit-exact for two's-complement arithmetic.
    """

    def __init__(self, env: dict[z3.BitVecRef, z3.ArithRef]):
        self.env = env
        self.guards: list[z3.BoolRef] = []
        self.cache: dict[tuple[str, int], z3.ExprRef] = {}

    @staticmethod
    def _is_signbit(bit_expr: z3.BitVecRef, inner: z3.BitVecRef) -> bool:
        if bit_expr.decl().kind() != z3.Z3_OP_EXTRACT:
            return False
        hi, lo = bit_expr.params()
        w = inner.size()
        return hi == w - 1 and lo == w - 1 and bit_expr.arg(0).eq(inner)

    @staticmethod
    def _unsigned(signed_val: z3.ArithRef, width: int) -> z3.ArithRef:
        return z3.If(signed_val >= 0, signed_val, signed_val + (1 << width))

    def lift_bv(self, expr: z3.BitVecRef) -> z3.ArithRef:
        key = ("bv", expr.get_id())
        if key in self.cache:
            return self.cache[key]  # type: ignore[return-value]
        w = expr.size()
        if w == 1:
            val: z3.ArithRef = z3.If(self.lift_i1(expr), z3.IntVal(1), z3.IntVal(0))
            self.cache[key] = val
            return val
        if z3.is_bv_value(expr):
            u = expr.as_long()
            s = u - (1 << w) if u >= (1 << (w - 1)) else u
            val = z3.IntVal(s)
            self.cache[key] = val
            return val
        decl = expr.decl()
        kind = decl.kind()
        args = expr.children()
        if kind == z3.Z3_OP_UNINTERPRETED and not args:
            val = self.env[expr]
            self.cache[key] = val
            return val
        if kind in (z3.Z3_OP_BADD, z3.Z3_OP_BSUB, z3.Z3_OP_BMUL):
            val = self.lift_bv(args[0])
            for extra in args[1:]:
                rhs = self.lift_bv(extra)
                if kind == z3.Z3_OP_BADD:
                    val = val + rhs
                elif kind == z3.Z3_OP_BSUB:
                    val = val - rhs
                else:
                    val = val * rhs
            lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
            self.guards.append(z3.And(lo <= val, val <= hi))
        elif kind == z3.Z3_OP_BNEG:
            val = -self.lift_bv(args[0])
            lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
            self.guards.append(z3.And(lo <= val, val <= hi))
        elif kind == z3.Z3_OP_SIGN_EXT:
            val = self.lift_bv(args[0])
        elif kind == z3.Z3_OP_ZERO_EXT:
            val = self._unsigned(self.lift_bv(args[0]), args[0].size())
        elif kind == z3.Z3_OP_EXTRACT:
            hi, lo = expr.params()
            inner = args[0]
            if hi == inner.size() - 1 and lo == 0:
                val = self.lift_bv(inner)
            else:
                raise IRError(f"unsupported Extract({hi}, {lo}) in {expr}")
        elif kind == z3.Z3_OP_CONCAT:
            tail = args[-1]
            if all(self._is_signbit(a, tail) for a in args[:-1]):
                val = self.lift_bv(tail)
            elif all(z3.is_bv_value(a) and a.as_long() == 0 for a in args[:-1]):
                val = self._unsigned(self.lift_bv(tail), tail.size())
            else:
                raise IRError(f"unsupported Concat in {expr}")
        elif kind == z3.Z3_OP_ITE:
            val = z3.If(self.lift_bool(args[0]), self.lift_bv(args[1]), self.lift_bv(args[2]))
        else:
            raise IRError(f"unsupported BitVec op {decl} ({kind}) in {expr}")
        self.cache[key] = val
        return val

    def lift_i1(self, expr: z3.BitVecRef) -> z3.BoolRef:
        key = ("i1", expr.get_id())
        if key in self.cache:
            return self.cache[key]  # type: ignore[return-value]
        if expr.size() != 1:
            raise IRError(f"expected i1 bitvector, got width {expr.size()}")
        if z3.is_bv_value(expr):
            val = z3.BoolVal(expr.as_long() == 1)
            self.cache[key] = val
            return val
        decl = expr.decl()
        kind = decl.kind()
        args = expr.children()
        if kind == z3.Z3_OP_ITE:
            val = z3.If(self.lift_bool(args[0]), self.lift_i1(args[1]), self.lift_i1(args[2]))
        else:
            raise IRError(f"unsupported i1 op {decl} ({kind}) in {expr}")
        self.cache[key] = val
        return val

    def lift_bool(self, expr: z3.BoolRef) -> z3.BoolRef:
        key = ("bool", expr.get_id())
        if key in self.cache:
            return self.cache[key]  # type: ignore[return-value]
        if z3.is_true(expr):
            return z3.BoolVal(True)
        if z3.is_false(expr):
            return z3.BoolVal(False)
        decl = expr.decl()
        kind = decl.kind()
        args = expr.children()
        if kind == z3.Z3_OP_AND:
            val = z3.And(*(self.lift_bool(a) for a in args))
        elif kind == z3.Z3_OP_OR:
            val = z3.Or(*(self.lift_bool(a) for a in args))
        elif kind == z3.Z3_OP_NOT:
            val = z3.Not(self.lift_bool(args[0]))
        elif kind == z3.Z3_OP_XOR:
            val = z3.Xor(self.lift_bool(args[0]), self.lift_bool(args[1]))
        elif kind == z3.Z3_OP_IMPLIES:
            val = z3.Implies(self.lift_bool(args[0]), self.lift_bool(args[1]))
        elif kind == z3.Z3_OP_ITE:
            val = z3.If(self.lift_bool(args[0]), self.lift_bool(args[1]), self.lift_bool(args[2]))
        elif kind == z3.Z3_OP_EQ:
            if z3.is_bv(args[0]):
                if args[0].size() == 1:
                    val = self.lift_i1(args[0]) == self.lift_i1(args[1])
                else:
                    val = self.lift_bv(args[0]) == self.lift_bv(args[1])
            else:
                val = self.lift_bool(args[0]) == self.lift_bool(args[1])
        elif kind in (z3.Z3_OP_SLEQ, z3.Z3_OP_SLT, z3.Z3_OP_SGEQ, z3.Z3_OP_SGT):
            a, b = self.lift_bv(args[0]), self.lift_bv(args[1])
            val = {
                z3.Z3_OP_SLEQ: a <= b,
                z3.Z3_OP_SLT: a < b,
                z3.Z3_OP_SGEQ: a >= b,
                z3.Z3_OP_SGT: a > b,
            }[kind]
        elif kind in (z3.Z3_OP_ULEQ, z3.Z3_OP_ULT, z3.Z3_OP_UGEQ, z3.Z3_OP_UGT):
            w = args[0].size()
            ua = self._unsigned(self.lift_bv(args[0]), w)
            ub = self._unsigned(self.lift_bv(args[1]), w)
            val = {
                z3.Z3_OP_ULEQ: ua <= ub,
                z3.Z3_OP_ULT: ua < ub,
                z3.Z3_OP_UGEQ: ua >= ub,
                z3.Z3_OP_UGT: ua > ub,
            }[kind]
        else:
            raise IRError(f"unsupported Bool op {decl} ({kind}) in {expr}")
        self.cache[key] = val
        return val


def verify(checks):
    """Prove parabolic_hidden_int matches 128-bit intersection math without signed overflow."""
    ir = compile_ir(harness())
    bv_vars = z3.BitVecs("a_pos b_pos c_pos a_cost b_cost c_cost", 64)
    a_p, b_p, c_p, a_c, b_c, c_c = bv_vars
    int_vars = z3.Ints("a_pos b_pos c_pos a_cost b_cost c_cost")
    ap_i, bp_i, cp_i, ac_i, bc_i, cc_i = int_vars
    env = dict(zip(bv_vars, int_vars))

    res = Function(ir, "parabolic_hidden_int_kernel").run(*bv_vars)
    mutant = Function(ir, "parabolic_hidden_strict_gt_mutant").run(*bv_vars)

    # Independent bit-exact 128-bit mathematical intersection inequality s_ab >= s_bc:
    # ((b_cost + b_pos^2) - (a_cost + a_pos^2)) / (2*(b_pos - a_pos)) >=
    # ((c_cost + c_pos^2) - (b_cost + b_pos^2)) / (2*(c_pos - b_pos))
    ext = lambda x: z3.SignExt(64, x)
    ap128, bp128, cp128 = ext(a_p), ext(b_p), ext(c_p)
    ac128, bc128, cc128 = ext(a_c), ext(b_c), ext(c_c)
    lhs_128 = ((bc128 + bp128 * bp128) - (ac128 + ap128 * ap128)) * (cp128 - bp128)
    rhs_128 = ((cc128 + cp128 * cp128) - (bc128 + bp128 * bp128)) * (bp128 - ap128)
    expected_bv = truth_bit(lhs_128 >= rhs_128)

    lifter = _IntLifter(env)
    res_defined = lifter.lift_bool(res.defined)
    res_bits = lifter.lift_i1(res.bits)
    expected_i = lifter.lift_i1(expected_bv)
    no_overflow = z3.And(*lifter.guards, res_defined)

    mut_lifter = _IntLifter(env)
    mut_defined = mut_lifter.lift_bool(mutant.defined)
    mut_bits = mut_lifter.lift_i1(mutant.bits)
    mut_no_overflow = z3.And(*mut_lifter.guards, mut_defined)

    domain = z3.And(
        0 <= ap_i,
        ap_i < bp_i,
        bp_i < cp_i,
        cp_i < 65536,
        0 <= ac_i,
        ac_i <= (1 << 32),
        0 <= bc_i,
        bc_i <= (1 << 32),
        0 <= cc_i,
        cc_i <= (1 << 32),
    )

    def show_int_witness(model):
        vals = {v.decl().name(): model.eval(v, model_completion=True).as_long() for v in int_vars}
        return (
            f"a_pos={vals['a_pos']}, b_pos={vals['b_pos']}, c_pos={vals['c_pos']}, "
            f"a_cost={vals['a_cost']}, b_cost={vals['b_cost']}, c_cost={vals['c_cost']}"
        )

    checks.check(
        "parabolic.no_signed_overflow",
        z3.And(domain, z3.Not(no_overflow)),
        detail="zero signed int64_t/int128_t overflow across all 0 <= a_pos < b_pos < c_pos < 65536 and costs <= 2^32",
        witness=show_int_witness,
    )
    checks.check(
        "parabolic.hidden_int",
        z3.And(domain, z3.Or(z3.Not(no_overflow), res_bits != expected_i)),
        detail="compiled parabolic_hidden_int equals exact 128-bit intersection inequality s_ab >= s_bc",
        witness=show_int_witness,
    )

    # Direct concrete BitVec sanity check on boundary & collinear vectors against raw LLVM-IR BitVecs.
    edge_vectors = [
        (0, 1, 2, 0, 0, 0),
        (0, 1, 2, 2, 2, 0),  # collinear tie: s_ab == s_bc
        (65533, 65534, 65535, 4294967294, 1 << 32, 1 << 32),  # max-coord collinear tie
        (0, 32768, 65535, 1 << 32, 0, 1 << 32),
        (0, 1, 65535, 0, 1 << 32, 0),
        (0, 65534, 65535, 1 << 32, 0, 1 << 32),
    ]
    bv_mismatch = []
    for vec in edge_vectors:
        subs = list(zip(bv_vars, (bv(v, 64) for v in vec)))
        ap, bp, cp, ac, bc, cc = vec
        want = ((bc + bp * bp) - (ac + ap * ap)) * (cp - bp) >= ((cc + cp * cp) - (bc + bp * bp)) * (bp - ap)
        got = z3.simplify(z3.substitute(res.differs(bv(int(want), 1)), *subs))
        bv_mismatch.append(got)
    checks.check(
        "parabolic.differential_bv",
        z3.Or(*bv_mismatch),
        detail=f"raw 64-bit/128-bit BitVec LLVM-IR agrees on {len(edge_vectors)} boundary and collinear edge vectors",
    )

    checks.check(
        "parabolic.mutant.strict_gt",
        z3.And(domain, mut_no_overflow, mut_bits != expected_i),
        negative=True,
        detail="compiled strict-greater mutant (lhs > rhs) misclassifies collinear parabolas",
        witness=show_int_witness,
    )


def main(argv=None):
    return run_cli("verify_parabolic_equiv", verify, validator=valid_parabolic_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
