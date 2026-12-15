"""Lift the register-only LLVM IR used by the SlimCV harnesses to Z3.

Inputs and results are little-endian bit strings, including floating-point
encodings. Each SSA lane carries its own non-poison predicate. Branches and
division can also make an entire execution undefined. Unsupported IR raises
an error, and a loop needs a concrete control path and an explicit bound.
"""

import argparse
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
import json
import operator
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import z3


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


class IRError(ValueError):
    """Unsupported IR or a harness which could not be compiled."""


def find_clang():
    return shutil.which(os.environ.get("SLIMCV_FORMAL_CLANG") or "clang++")


def compile_ir(source, *, avx2=False, optimization="-O2"):
    compiler = find_clang()
    if not compiler:
        raise IRError("clang++ not found")
    with tempfile.TemporaryDirectory(prefix="slimcv-smt-") as temp:
        harness = Path(temp) / "harness.cpp"
        output = harness.with_suffix(".ll")
        harness.write_text(source, encoding="utf-8")
        command = [compiler, "-std=c++20", "-S", "-emit-llvm",
                   "-fno-discard-value-names", optimization,
                   "-I", str(SRC), "-I", str(ROOT / "include")]
        if avx2:
            command.append("-mavx2")
        proc = subprocess.run(command + [str(harness), "-o", str(output)],
                              capture_output=True, text=True)
        if proc.returncode:
            raise IRError(proc.stderr.strip() or "clang++ failed")
        ir = output.read_text(encoding="utf-8")
    if re.search(r'^target datalayout = "E', ir, re.M):
        raise IRError("big-endian vector layout is unsupported")
    return ir


def bv(number, width):
    return z3.BitVecVal(number, width)


def pack(lanes):
    """LLVM lane 0 occupies the least significant bits on our targets."""
    return lanes[0] if len(lanes) == 1 else z3.Concat(*reversed(lanes))


def unpack(word, width):
    if word.size() % width:
        raise IRError("unequal bitcast sizes")
    if word.size() == width:
        return (word,)
    return tuple(z3.Extract(i + width - 1, i, word)
                 for i in range(0, word.size(), width))


def fp_sort(width):
    return {32: z3.Float32, 64: z3.Float64}[width]()


def fp(word):
    return z3.fpBVToFP(word, fp_sort(word.size()))


def fp_bits(number):
    # SMT-LIB leaves fp.to_ieee_bv(NaN) unspecified. Permit any NaN
    # encoding there, while preserving all original bits on plain bitcasts.
    raw = z3.fpToIEEEBV(number)
    fraction = number.sort().sbits() - 1
    choice = z3.FreshConst(raw.sort(), "nan_encoding")
    payload = z3.Extract(fraction - 1, 0, choice)
    nan = z3.Concat(z3.Extract(raw.size() - 1, raw.size() - 1, choice),
                    bv(-1, number.sort().ebits()),
                    z3.If(payload == 0, bv(1, fraction), payload))
    return z3.If(z3.fpIsNaN(number), nan, raw)


@dataclass(frozen=True)
class Type:
    atom: str
    count: int = 1

    @property
    def width(self):
        return int(self.atom[1:]) if self.atom.startswith("i") else (
            32 if self.atom == "float" else 64)


_ATOM = r"(?:i[1-9]\d*|float|double)"
_TYPE = rf"(?:<\s*\d+\s+x\s+{_ATOM}\s*>|{_ATOM})"
_NAME = r"[-\w.$]+"


def read_type(text):
    match = re.match(rf"({_TYPE})(?:\s+|$)(.*)", text.strip())
    if not match:
        raise IRError(f"expected LLVM type in {text!r}")
    name, rest = match.groups()
    vector = re.fullmatch(rf"<\s*(\d+)\s+x\s+({_ATOM})\s*>", name)
    ty = Type(vector[2], int(vector[1])) if vector else Type(name)
    return ty, rest


def operands(text):
    """Split comma-separated operands, preserving vector literals and phis."""
    parts = []
    start = depth = 0
    for i, char in enumerate(text):
        if char in "<[(":
            depth += 1
        elif char in ">])":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return parts


@dataclass(frozen=True)
class Value:
    ty: Type
    lanes: tuple
    valid: tuple

    @classmethod
    def from_bits(cls, ty, bits):
        if bits.size() != ty.width * ty.count:
            raise IRError(f"wrong bit width for {ty}")
        return cls(ty, unpack(bits, ty.width), (True,) * ty.count)

    @property
    def bits(self):
        return pack(self.lanes)


@dataclass(frozen=True)
class ValueAttrs:
    noundef: bool
    bounds: tuple | None

    def apply(self, value):
        if self.bounds is not None:
            lo, hi = self.bounds
            valid = tuple(z3.And(ok, z3.ULT(x - lo, hi - lo))
                          for x, ok in zip(value.lanes, value.valid))
            value = Value(value.ty, value.lanes, valid)
        return value, z3.And(*value.valid) if self.noundef else True


def read_attributes(text, ty):
    """Read leading parameter/return attributes, leaving the operand intact."""
    noundef = False
    bounds = None
    while match := re.match(r"(noundef|zeroext|signext|inreg|range\(([^()]*)\))(?=\s|$)\s*", text):
        text = text[match.end():]
        if match[1] == "noundef":
            noundef = True
        elif match[2] is not None:
            parts = operands(match[2])
            if len(parts) != 2 or bounds is not None:
                raise IRError(f"malformed range attribute {match[1]}")
            bound_type, lo = read_type(parts[0])
            if not ty.atom.startswith("i") or bound_type != Type(ty.atom):
                raise IRError(f"range type {bound_type} does not match integer lanes of {ty}")
            limits = (lo, parts[1])
            if not all(re.fullmatch(r"-?\d+|true|false", token) for token in limits):
                raise IRError(f"expected integer range bounds in {match[1]}")
            bounds = tuple(literal(bound_type, token, {}).bits for token in limits)
            if bounds[0].as_long() == bounds[1].as_long():
                raise IRError(f"equal range bounds in {match[1]}")
    return ValueAttrs(noundef, bounds), text


def return_type(text, *, definition=False):
    match = re.search(rf"(?<!\S)({_TYPE})$", text)
    if not match:
        raise IRError(f"expected return type in {text!r}")
    ty, _ = read_type(match[1])
    prefix = text[:match.start()].strip()
    if definition:
        # Linkage, visibility and calling convention precede return attributes.
        first = re.search(r"\b(?:noundef|range)\b", prefix)
        prefix = prefix[first.start():] if first else ""
    attrs, rest = read_attributes(prefix, ty)
    if rest:
        raise IRError(f"unsupported return attributes {rest!r}")
    return ty, attrs


def choose(condition, yes, no):
    if yes.ty != no.ty:
        raise IRError("type mismatch at control-flow join")
    return Value(yes.ty, tuple(z3.If(condition, a, b) for a, b in zip(yes.lanes, no.lanes)),
                 tuple(z3.If(condition, a, b) for a, b in zip(yes.valid, no.valid)))


def literal(ty, token, env):
    if token.startswith("%"):
        value = env[token]
        if value.ty != ty:
            raise IRError(f"incorrect type for {token}")
        return value
    if token in ("poison", "zeroinitializer"):
        return Value(ty, (bv(0, ty.width),) * ty.count, (token != "poison",) * ty.count)
    if token == "undef":
        raise IRError("undef requires per-use nondeterminism")
    if token.startswith("splat (") and token.endswith(")"):
        item = typed(token[7:-1], env)
        return Value(ty, item.lanes * ty.count, item.valid * ty.count)
    if token.startswith("<") and token.endswith(">"):
        items = [typed(s, env) for s in operands(token[1:-1])]
        if len(items) != ty.count or any(v.ty != Type(ty.atom) for v in items):
            raise IRError("malformed vector literal")
        return Value(ty, tuple(v.lanes[0] for v in items), tuple(v.valid[0] for v in items))
    if ty.count != 1:
        raise IRError(f"expected vector constant in {token!r}")
    if ty.atom.startswith("i"):
        bits = int(token == "true") if token in ("false", "true") else int(token, 0)
    elif token.startswith("0x"):
        bits = int(token, 16)  # LLVM spells a hexadecimal float as a double.
        if ty.width == 32:
            number = struct.unpack(">d", bits.to_bytes(8, "big"))[0]
            bits = int.from_bytes(struct.pack(">f", number), "big")
    else:
        bits = int.from_bytes(struct.pack(">d" if ty.width == 64 else ">f", float(token)), "big")
    return Value.from_bits(ty, bv(bits, ty.width))


def typed(text, env):
    ty, rest = read_type(text)
    return literal(ty, rest, env)


_INT_OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
            "and": operator.and_, "or": operator.or_, "xor": operator.xor,
            "shl": operator.lshift, "lshr": z3.LShR, "ashr": operator.rshift,
            "sdiv": operator.truediv, "udiv": z3.UDiv, "urem": z3.URem, "srem": z3.SRem}
_ICMP = {"eq": operator.eq, "ne": operator.ne, "slt": operator.lt, "sle": operator.le,
         "sgt": operator.gt, "sge": operator.ge, "ult": z3.ULT, "ule": z3.ULE,
         "ugt": z3.UGT, "uge": z3.UGE}
_FP_OPS = {"fadd": z3.fpAdd, "fsub": z3.fpSub, "fmul": z3.fpMul}
_FCMP = {"eq": z3.fpEQ, "lt": z3.fpLT, "le": z3.fpLEQ, "gt": z3.fpGT,
         "ge": z3.fpGEQ, "ne": lambda a, b: z3.Not(z3.fpEQ(a, b))}


def fcmp(pred, a, b):
    a, b = fp(a), fp(b)
    unordered = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
    if pred in ("ord", "uno"):
        return unordered if pred == "uno" else z3.Not(unordered)
    if pred in ("true", "false"):
        return z3.BoolVal(pred == "true")
    comparison = _FCMP[pred[1:]](a, b)
    if pred.startswith("u"):
        return z3.Or(unordered, comparison)
    if pred.startswith("o"):
        return z3.And(z3.Not(unordered), comparison)
    raise IRError(f"unknown fcmp predicate {pred}")


def truth_bit(condition):
    return z3.If(condition, bv(1, 1), bv(0, 1))


def int_op(op, a, b, flags):
    """Return the word, the non-poison condition and the immediate UB guard."""
    result = _INT_OPS[op](a, b)
    width = a.size()
    ok = []
    safe = []
    if op in ("sdiv", "udiv", "srem", "urem"):
        safe.append(b != 0)
        if op.startswith("s"):
            safe.append(z3.Or(a != 1 << (width - 1), b != -1))
        if "exact" in flags:
            ok.append(result * b == a)
    if op in ("shl", "lshr", "ashr"):
        ok.append(z3.ULT(b, width))
        if "exact" in flags:
            ok.append(result << b == a)
    for flag, extend in (("nsw", z3.SignExt), ("nuw", z3.ZeroExt)):
        if flag in flags:
            rhs = z3.ZeroExt(width, b) if op == "shl" else extend(width, b)
            wide = _INT_OPS[op](extend(width, a), rhs)
            ok.append(extend(width, result) == wide)
    if "disjoint" in flags:
        ok.append((a & b) == 0)
    return result, z3.And(*ok), z3.And(*safe)


def conversion(op, a, target, flags):
    width = target.width
    if op in ("trunc", "zext", "sext"):
        if op == "trunc":
            value = z3.Extract(width - 1, 0, a)
            ok = []
            for flag, extend in (("nsw", z3.SignExt), ("nuw", z3.ZeroExt)):
                if flag in flags:
                    ok.append(extend(a.size() - width, value) == a)
            return value, z3.And(*ok)
        extend = z3.SignExt if op == "sext" else z3.ZeroExt
        return extend(width - a.size(), a), a >= 0 if "nneg" in flags else True
    if op in ("fptoui", "fptosi"):
        number = fp(a)
        signed = op == "fptosi"
        limit = 1 << (width - int(signed))
        # RTZ admits fractions above min-1. If min-1 is not representable,
        # the next floating-point number below min is already out of range.
        if signed and width > number.sort().sbits():
            above_lower = z3.fpGEQ(number, z3.FPVal(-limit, number.sort()))
        else:
            lower = z3.FPVal(-limit - 1 if signed else -1, number.sort())
            above_lower = z3.fpGT(number, lower)
        upper = z3.FPVal(limit, number.sort())
        ok = z3.And(above_lower, z3.fpLT(number, upper), z3.Not(z3.fpIsInf(number)))
        convert = z3.fpToSBV if signed else z3.fpToUBV
        return convert(z3.RTZ(), number, z3.BitVecSort(width)), ok
    convert = z3.fpSignedToFP if op == "sitofp" else z3.fpUnsignedToFP
    value = convert(z3.RNE(), a, fp_sort(width))
    return z3.fpToIEEEBV(value), a >= 0 if "nneg" in flags else True


def bitcast(source, target):
    if source.ty.width * source.ty.count != target.width * target.count:
        raise IRError("bitcast changes total width")
    lanes = unpack(source.bits, target.width)
    valid = []
    for i in range(target.count):
        first = i * target.width // source.ty.width
        last = ((i + 1) * target.width - 1) // source.ty.width
        valid.append(z3.And(*source.valid[first:last + 1]))
    return Value(target, lanes, tuple(valid))


def intrinsic(name, result_type, args):
    """Scalar or lane-wise semantics of generic and x86 AVX2 intrinsics."""
    if name.startswith("llvm.fabs."):
        width = result_type.width
        prefix = "" if result_type.count == 1 else f"v{result_type.count}"
        if (result_type.atom not in ("float", "double") or name != f"llvm.fabs.{prefix}f{width}"
                or len(args) != 1 or args[0].ty != result_type):
            raise IRError(f"malformed intrinsic {name}")
        # Bitwise sign clearing preserves signed-zero and NaN payload semantics.
        mask = bv((1 << (width - 1)) - 1, width)
        return Value(result_type, tuple(x & mask for x in args[0].lanes), args[0].valid)
    if name.startswith("llvm.x86.avx2."):
        tag = name.removeprefix("llvm.x86.avx2.")
        if tag == "pblendvb":
            tag = "blend"
        else:
            match = re.fullmatch(r"(pminu|pmins|pmaxu|pmaxs|paddus|psubus)\.([bwd])", tag)
            if not match or {"b": 8, "w": 16, "d": 32}[match[2]] != result_type.width:
                raise IRError(f"unsupported x86 intrinsic {name}")
            tag = {"pminu": "umin", "pmins": "smin", "pmaxu": "umax",
                   "pmaxs": "smax", "paddus": "uadd.sat", "psubus": "usub.sat"}[match[1]]
    else:
        match = re.fullmatch(r"llvm\.(.+)\.(?:v\d+)?i\d+", name)
        if not match:
            raise IRError(f"unsupported intrinsic {name}")
        tag = match[1]
    data, valid = [], []
    for i in range(result_type.count):
        indexed = [(v.lanes[i if v.ty.count > 1 else 0], v.valid[i if v.ty.count > 1 else 0])
                   for v in args]
        words, ok = zip(*indexed)
        a, b = words[:2]
        width = a.size()
        if tag in ("smin", "umin", "smax", "umax"):
            less = z3.ULT(a, b) if tag.startswith("u") else a < b
            value = z3.If(less, a, b) if tag.endswith("min") else z3.If(less, b, a)
        elif tag == "uadd.sat":
            value = z3.If(z3.ULT(a + b, a), bv(-1, width), a + b)
        elif tag == "usub.sat":
            value = z3.If(z3.ULT(a, b), bv(0, width), a - b)
        elif tag == "blend":
            mask = words[2]
            value = z3.If(mask < 0, b, a)
            ok = (ok[2], z3.If(mask < 0, ok[1], ok[0]))
        elif tag in ("cttz", "ctlz"):
            value = bv(width, width)
            for j in reversed(range(width)):
                bit = j if tag == "cttz" else width - 1 - j
                value = z3.If(z3.Extract(bit, bit, a) == 1, bv(j, width), value)
            ok += (z3.Or(b == 0, a != 0),)
        elif tag in ("fshl", "fshr"):
            amount = z3.ZeroExt(width, z3.URem(words[2], width))
            pair = z3.Concat(a, b)
            value = (z3.Extract(2 * width - 1, width, pair << amount) if tag == "fshl"
                     else z3.Extract(width - 1, 0, z3.LShR(pair, amount)))
        elif tag == "abs":
            value = z3.If(a < 0, -a, a)
            ok += (z3.Or(b == 0, a != 1 << (width - 1)),)
        else:
            raise IRError(f"unsupported intrinsic {name}")
        data.append(value)
        valid.append(z3.And(*ok))
    return Value(result_type, tuple(data), tuple(valid))


_FLAGS = {"nsw", "nuw", "exact", "disjoint", "nneg", "samesign"}
_CASTS = {"trunc", "zext", "sext", "bitcast", "fptoui", "fptosi", "uitofp", "sitofp"}


def instruction(text, env):
    op, rest = text.split(None, 1)
    if op in ("tail", "musttail", "notail"):
        op, rest = rest.split(None, 1)
    flags = set()
    while rest.partition(" ")[0] in _FLAGS:
        flag, rest = rest.split(None, 1)
        flags.add(flag)
    if op in _CASTS:
        source, dest = rest.rsplit(" to ", 1)
        source = typed(source, env)
        target, trailing = read_type(dest)
        if trailing:
            raise IRError(f"unexpected conversion suffix {trailing}")
        if op == "bitcast":
            return bitcast(source, target), True
        if target.count != source.ty.count:
            raise IRError("conversion changes lane count")
        words, valid = [], []
        for a, ok in zip(source.lanes, source.valid):
            result, guard = conversion(op, a, target, flags)
            words.append(result)
            valid.append(z3.And(ok, guard))
        return Value(target, tuple(words), tuple(valid)), True
    if op in ("icmp", "fcmp") or op in _INT_OPS or op in _FP_OPS:
        if op in ("icmp", "fcmp"):
            pred, rest = rest.split(None, 1)
        first, second = operands(rest)
        a = typed(first, env)
        b = literal(a.ty, second, env)
        target = Type("i1", a.ty.count) if op in ("icmp", "fcmp") else a.ty
        words, valid, safety = [], [], []
        for x, y, x_ok, y_ok in zip(a.lanes, b.lanes, a.valid, b.valid):
            guard = True
            if op in _INT_OPS:
                word, guard, safe = int_op(op, x, y, flags)
                safety.append(safe)
                if op in ("sdiv", "udiv", "srem", "urem"):
                    safety.append(y_ok)  # a poison divisor is immediate UB
            elif op == "icmp":
                word = truth_bit(_ICMP[pred](x, y))
                if "samesign" in flags:
                    guard = (x < 0) == (y < 0)
            elif op == "fcmp":
                word = truth_bit(fcmp(pred, x, y))
            else:
                word = fp_bits(_FP_OPS[op](z3.RNE(), fp(x), fp(y)))
            words.append(word)
            valid.append(z3.And(x_ok, y_ok, guard))
        return Value(target, tuple(words), tuple(valid)), z3.And(*safety)
    if op == "select":
        cond, yes, no = (typed(s, env) for s in operands(rest))
        if yes.ty != no.ty or cond.ty.atom != "i1" or cond.ty.count not in (1, yes.ty.count):
            raise IRError("malformed select")
        words, valid = [], []
        for i in range(yes.ty.count):
            j = 0 if cond.ty.count == 1 else i
            pick = cond.lanes[j] == 1
            words.append(z3.If(pick, yes.lanes[i], no.lanes[i]))
            valid.append(z3.And(cond.valid[j], z3.If(pick, yes.valid[i], no.valid[i])))
        return Value(yes.ty, tuple(words), tuple(valid)), True
    if op in ("extractelement", "insertelement"):
        parts = operands(rest)
        vec, idx = typed(parts[0], env), typed(parts[-1], env)
        index = idx.bits
        index = z3.ZeroExt(max(0, vec.ty.count.bit_length() - index.size()), index)
        in_range = z3.And(idx.valid[0], z3.ULT(index, vec.ty.count))
        if op == "extractelement":
            word, ok = vec.lanes[0], vec.valid[0]
            for i in range(1, vec.ty.count):
                word = z3.If(index == i, vec.lanes[i], word)
                ok = z3.If(index == i, vec.valid[i], ok)
            return Value(Type(vec.ty.atom), (word,), (z3.And(in_range, ok),)), True
        item = typed(parts[1], env)
        words = tuple(z3.If(index == i, item.bits, x) for i, x in enumerate(vec.lanes))
        valid = tuple(z3.And(in_range, z3.If(index == i, item.valid[0], ok))
                      for i, ok in enumerate(vec.valid))
        return Value(vec.ty, words, valid), True
    if op == "shufflevector":
        a, b, mask = (typed(s, env) for s in operands(rest))
        lanes = a.lanes + b.lanes
        guards = a.valid + b.valid
        words, valid = [], []
        for index, ok in zip(mask.lanes, mask.valid):
            i = z3.simplify(index).as_long()
            if i >= len(lanes):
                raise IRError("shufflevector index out of range")
            words.append(lanes[i])
            valid.append(z3.And(ok, guards[i]))
        return Value(Type(a.ty.atom, mask.ty.count), tuple(words), tuple(valid)), True
    if op == "call":
        match = re.fullmatch(r"([^@]+) @(llvm\.[\w.]+)\((.*)\)(?: #\d+)?", rest)
        if not match:
            raise IRError(f"expected an inlined function or supported intrinsic in {text}")
        result_type, result_attrs = return_type(match[1])
        args, safety = [], []
        for part in operands(match[3]):
            ty, arg = read_type(part)
            attrs, token = read_attributes(arg, ty)
            value, safe = attrs.apply(literal(ty, token, env))
            args.append(value)
            safety.append(safe)
        result, safe = result_attrs.apply(intrinsic(match[2], result_type, args))
        return result, z3.And(safe, *safety)
    if op == "freeze":
        value = typed(rest, env)
        lanes = tuple(z3.If(ok, x, z3.FreshConst(x.sort(), "frozen"))
                      for ok, x in zip(value.valid, value.lanes))
        return Value(value.ty, lanes, (True,) * value.ty.count), True
    raise IRError(f"unsupported LLVM instruction {text!r}")


@dataclass(frozen=True)
class Execution:
    bits: z3.BitVecRef
    defined: z3.BoolRef

    def differs(self, expected):
        return z3.Or(z3.Not(self.defined), self.bits != expected)


class Function:
    def __init__(self, ir, name):
        pattern = (rf"^define ([^@\n]+) @{re.escape(name)}\(((?:[^()\n]|\([^()\n]*\))*)\)"
                   rf"[^{{\n]*\{{\s*\n(.*?)^}}")
        match = re.search(pattern, ir, re.M | re.S)
        if not match:
            raise IRError(f"missing LLVM definition @{name}")
        self.name = name
        self.result, self.result_attrs = return_type(match[1], definition=True)
        self.args = []
        for part in operands(match[2]) if match[2].strip() else []:
            ty, arg = read_type(part)
            attrs, token = read_attributes(arg, ty)
            if not re.fullmatch(rf"%{_NAME}", token):
                raise IRError(f"unsupported parameter {part!r} in @{name}")
            self.args.append((token, ty, attrs))
        blocks = {}
        current = str(sum(k[1:].isdigit() for k, _, _ in self.args))
        for line in match[3].splitlines():
            line = line.partition(";")[0].strip()
            if not line:
                continue
            if re.fullmatch(rf"{_NAME}:", line):
                current = line[:-1]
            else:
                # Control-flow metadata is advisory for these pure functions.
                line = re.sub(r", !(?:llvm\.loop|prof|dbg) !\d+.*$", "", line)
                blocks.setdefault(current, []).append(line)
        self.blocks = blocks
        self.entry = next(iter(blocks))
        graph = TopologicalSorter()
        for label, lines in blocks.items():
            graph.add(label)
            for dest in re.findall(rf"label %({_NAME})", lines[-1]):
                graph.add(dest, label)
        try:
            self.order = tuple(graph.static_order())
        except CycleError:
            self.order = None

    def _block(self, label, incoming, env, concrete):
        reach = z3.simplify(z3.Or(*(guard for _, guard in incoming)))
        lines = self.blocks[label]
        # Read every phi from the predecessor's SSA state before assigning
        # any phi in the new block (important on a loop back edge).
        phis = {}
        for line in lines[:-1]:
            if " = phi " not in line:
                break
            dest, rhs = line.split(" = phi ", 1)
            ty, rhs = read_type(rhs)
            choices = {}
            for pair in operands(rhs):
                val, pred = operands(pair[1:-1])
                choices[pred.removeprefix("%")] = val
            selected = None
            for pred, guard in incoming:
                value = literal(ty, choices[pred], env)
                selected = value if selected is None else choose(guard, value, selected)
            phis[dest] = selected
        env.update(phis)
        for line in lines[len(phis):-1]:
            if " = " not in line:
                raise IRError(f"unsupported effect in @{self.name}: {line}")
            dest, rhs = line.split(" = ", 1)
            value, safe = instruction(rhs, env)
            if concrete:
                value = Value(value.ty, tuple(z3.simplify(x) for x in value.lanes),
                              tuple(z3.simplify(z3.BoolVal(x) if isinstance(x, bool) else x)
                                    for x in value.valid))
            env[dest] = value
            reach = z3.simplify(z3.And(reach, safe))
            if z3.is_false(reach):
                return [], None
        end = lines[-1]
        if end.startswith("ret "):
            value = typed(end[4:], env)
            if value.ty != self.result:
                raise IRError(f"wrong return type in @{self.name}")
            value, _ = self.result_attrs.apply(value)
            return [], (z3.And(reach, *value.valid), value.bits)
        if end == "unreachable":
            return [], None
        if end.startswith("br label %"):
            return [(end.split("%")[1], reach)], None
        if end.startswith("br "):
            test, yes, no = operands(end[3:])
            cond = typed(test, env)
            if cond.ty != Type("i1"):
                raise IRError("branch needs i1")
            reach = z3.And(reach, cond.valid[0])
            return [(yes.removeprefix("label %"), z3.simplify(z3.And(reach, cond.bits == 1))),
                    (no.removeprefix("label %"), z3.simplify(z3.And(reach, cond.bits == 0)))], None
        raise IRError(f"unsupported terminator in @{self.name}: {end}")

    def run(self, *args, max_blocks=0):
        """Symbolically merge DAG edges, or follow a bounded concrete loop."""
        if len(args) != len(self.args):
            raise IRError(f"wrong number of arguments to @{self.name}")
        env = {}
        safety = []
        for (name, ty, attrs), raw in zip(self.args, args):
            word = bv(raw, ty.count * ty.width) if isinstance(raw, int) else raw
            env[name], safe = attrs.apply(Value.from_bits(ty, word))
            safety.append(safe)
        start = [(None, z3.simplify(z3.And(*safety)))]
        exits = []
        if self.order is not None:
            incoming = {self.entry: start}
            for label in self.order:
                if label not in incoming:
                    continue
                edges, result = self._block(label, incoming[label], env, False)
                for dest, guard in edges:
                    if not z3.is_false(guard):
                        incoming.setdefault(dest, []).append((label, guard))
                if result is not None:
                    exits.append(result)
        else:
            label, edges_in = self.entry, start
            for _ in range(max_blocks):
                edges, result = self._block(label, edges_in, env, True)
                if result is not None:
                    exits.append(result)
                edges = [(dest, g) for dest, g in edges if not z3.is_false(g)]
                if not edges:
                    break
                if len(edges) != 1 or not z3.is_true(edges[0][1]):
                    raise IRError(f"symbolic loop branch in @{self.name}")
                label, edges_in = edges[0][0], [(label, edges[0][1])]
            else:
                raise IRError(f"block bound {max_blocks} exhausted in @{self.name}")
        # Bits on an undefined path are irrelevant. The last return value
        # is a sufficient default and keeps validity guards out of the data.
        bits = exits[-1][1] if exits else bv(0, self.result.count * self.result.width)
        for guard, word in exits[:-1]:
            bits = z3.If(guard, word, bits)
        return Execution(z3.simplify(bits), z3.simplify(z3.Or(*(g for g, _ in exits))))


class Checks:
    """Check for a violation. Only a solver UNSAT can establish a proof."""

    def __init__(self):
        self.rows = []

    def check(self, name, violation, *, detail, witness=None, negative=False):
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
        self.rows.append(dict(name=name, status=status, kind="negative" if negative else "positive",
                              detail=detail))


def run_cli(tool, verify, *, validator=None, argv=None):
    parser = argparse.ArgumentParser(description=verify.__doc__)
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    if validator is None:
        parser.add_argument("--skip-missing-clang", action="store_true",
                            help="report SKIPPED and exit successfully if clang++ is unavailable")
    else:
        parser.add_argument("--kernelverify", action="store_true", help="emit KernelVerify lowercase statuses")
    options = parser.parse_args(argv)
    checks = Checks()
    try:
        if validator is None and options.skip_missing_clang and not find_clang():
            checks.rows.append(dict(name="compiler", status="SKIPPED", kind="setup",
                                    detail="clang++ not found"))
        else:
            verify(checks)
    except (IRError, z3.Z3Exception, OSError, KeyError, ValueError, IndexError) as exc:
        checks.rows.append(dict(name=tool, status="ERROR", kind="setup", detail=str(exc)))
    if validator is None:
        passed = bool(checks.rows) and all(row["status"] in ("PROVED", "CAUGHT", "SKIPPED") for row in checks.rows)
    else:
        passed = validator(checks.rows)
    if validator is not None and options.kernelverify:
        for row in checks.rows:
            row["status"] = row["status"].lower()
        print(json.dumps(dict(passed=passed, checks=checks.rows)))
    elif options.json:
        print(json.dumps(dict(tool=tool, passed=passed, checks=checks.rows), indent=2))
    else:
        for row in checks.rows:
            print(f"{row['status']:7} {row['name']}  {row['detail']}")
    return int(not passed)
