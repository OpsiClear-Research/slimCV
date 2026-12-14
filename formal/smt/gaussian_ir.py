"""Straight-line, constant-offset memory and IEEE operations for Gaussian windows.

Unlike llvm_ir.Function's register-only harnesses, these wrappers load overlapping
windows and store the computed lanes. Never infer an output from an unlifted op.
"""

import re

import z3

if __package__:
    from .llvm_ir import IRError, fp, fp_sort, literal, operands, read_type
else:
    from llvm_ir import IRError, fp, fp_sort, literal, operands, read_type


def rounded(x, width):
    return z3.fpToFP(z3.RNE(), x, fp_sort(width))


def binary(op, a, b):
    # Clang may commute the inputs. Both IEEE operations are commutative at
    # RNE, including signed zeros. NaN payloads are not modeled by SMT FP;
    # the separate refill proof checks that exceptional inputs force replay.
    if a.get_id() > b.get_id():
        a, b = b, a
    return op(z3.RNE(), a, b)


def _value(ty, text, env):
    if text.startswith("%"):
        lanes = env[text]
        if len(lanes) != ty.count:
            raise IRError(f"wrong lane count: {text}")
        return lanes
    if text in ("poison", "undef"):
        return (None,) * ty.count
    value = literal(ty, text, {})
    if ty.atom.startswith("i"):
        return tuple(z3.simplify(v).as_long() for v in value.lanes)
    return tuple(z3.simplify(fp(v)) for v in value.lanes)


def _live(lanes):
    if any(lane is None for lane in lanes):
        raise IRError("undefined Gaussian lane consumed")
    return lanes


def _arithmetic(op, rest, env):
    def typed(text):
        ty, token = read_type(text)
        return _value(ty, token, env)

    # Clang can lower _mm256_cvtpd_ps to an x86 intrinsic instead of
    # fptrunc. Under the standard-FP replay guard both round to nearest even.
    if op == "tail":
        op, rest = rest.split(None, 1)
    if op == "call":
        match = re.fullmatch(r"(?:noundef )?<4 x float> @llvm\.x86\.avx\.cvt\.pd2\.ps\.256"
                             r"\((<4 x double> %[-\w.$]+)\)(?: #\d+)?", rest)
        if not match:
            raise IRError(f"unsupported Gaussian call: {rest}")
        return tuple(rounded(v, 32) for v in _live(typed(match[1])))
    if op in ("fptrunc", "fpext"):
        arg, target = rest.split(" to ")
        ty, trailing = read_type(target)
        data = _live(typed(arg))
        if trailing or ty.count != len(data):
            raise IRError(f"unexpected Gaussian conversion {rest}")
        return tuple(rounded(lane, ty.width) for lane in data)
    args = operands(rest)
    if op in ("fmul", "fadd"):
        ty, lhs = read_type(args[0])
        x, y = (_live(_value(ty, token, env)) for token in (lhs, args[1]))
        f = z3.fpMul if op == "fmul" else z3.fpAdd
        return tuple(binary(f, a, b) for a, b in zip(x, y, strict=True))
    if op == "shufflevector":
        a, b, mask = map(typed, args)
        lanes = a + b
        return tuple(lanes[i] if i is not None else None for i in mask)
    if op == "insertelement":
        vec, (v,), (i,) = map(typed, args)
        if not 0 <= i < len(vec):
            raise IRError("invalid insertelement index")
        return vec[:i] + (v,) + vec[i+1:]
    if op == "extractelement":
        vec, (i,) = map(typed, args)
        return (vec[i],)
    raise IRError(f"unsupported Gaussian instruction: {op} {rest}")


def window(ir, name, inputs, output, count):
    """Lift a fixed window. Inputs map argument names to lists of FP lanes.

    A pair writes into its retiring input rows; track those stores in order.
    Reject missing, excess, overlapping or out-of-range stores.
    """
    match = re.search(rf"^define [^@\n]*void @{name}\([^\n]*\)[^{{\n]*\{{\s*\n(.*?)^}}", ir, re.M | re.S)
    if not match:
        raise IRError(f"missing Gaussian LLVM definition @{name}")
    memory = dict(inputs)
    if output not in memory:
        memory[output] = [None] * count
    pointers = {f"%{arg}": (arg, 0) for arg in memory}
    env, written = {}, set()

    def address(text):
        if not text.startswith("ptr "):
            raise IRError(f"expected opaque pointer in @{name}: {text}")
        return pointers[text[4:]]

    # Inlining can leave the callee's exit label as the single entry block.
    lines = [raw.partition(";")[0].strip() for raw in match[1].splitlines()]
    if not lines or lines.pop() != "ret void":
        raise IRError(f"missing return in @{name}")
    for index, line in enumerate(lines):
        if not line or (index == 0 and re.fullmatch(r'[-\w.$]+:|"[^"]+":', line)):
            continue
        lhs, _, rhs = line.rpartition(" = ")
        op, rest = rhs.split(None, 1)
        if op == "getelementptr":
            elem, base, offset = operands(rest)[:3]
            ty, trailing = read_type(re.sub(r"^(?:(?:inbounds|nuw|nusw) )+", "", elem))
            if trailing or not re.fullmatch(r"i\d+ -?\d+", offset):
                raise IRError(f"nonconstant Gaussian pointer: {line}")
            arg, pos = address(base)
            pointers[lhs] = arg, pos + int(offset.split()[1]) * ty.width * ty.count // 8
        elif op in ("load", "store"):
            value, base = operands(rest)[:2]
            ty, token = read_type(value)
            arg, pos = address(base)
            data = memory[arg]
            first, misaligned = divmod(pos, ty.width // 8)
            last = first + ty.count
            if misaligned or first < 0 or last > len(data) or ty.atom not in ("double", "float"):
                raise IRError(f"invalid Gaussian memory access: {line}")
            if op == "load":
                lanes = _live(tuple(data[first:last]))
                if any(lane.sort() != fp_sort(ty.width) for lane in lanes):
                    raise IRError(f"invalid Gaussian load type: {line}")
                env[lhs] = lanes
            else:
                indices = range(first, last)
                if arg != output or not written.isdisjoint(indices):
                    raise IRError(f"unexpected Gaussian store: {line}")
                written.update(indices)
                data[first:last] = _live(_value(ty, token, env))
        else:
            env[lhs] = _arithmetic(op, rest, env)
    if written != set(range(count)):
        raise IRError(f"wrong output coverage in @{name}: {sorted(written)}")
    return memory[output][:count]
