#include "slimcv/gpu_kernels.hpp"
#include "pipeline_vulkan_detail.hpp"
#include "checked_math.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace slimcv::pipeline::backend {

#if !defined(__EMSCRIPTEN__) && (!defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN)

namespace {

// FORMAL_PIN_START:VULKAN_HOOK_DISPATCH
constexpr std::size_t kVulkanSgmMaxDisp = 512;

inline bool vulkan_valid_sgm_dims(std::size_t height, std::size_t width, std::size_t disp_count) noexcept {
    return height > 0 && width > 0 && disp_count > 0 && disp_count <= kVulkanSgmMaxDisp;
}

inline bool vulkan_valid_grid_dims(std::size_t h, std::size_t w) noexcept {
    return h > 0 && w > 0;
}

inline bool vulkan_valid_line_dims(std::size_t outer, std::size_t line_len, std::size_t inner) noexcept {
    return outer > 0 && line_len > 0 && inner > 0;
}

inline bool vulkan_valid_knn_dims(std::size_t n_queries, std::size_t n_db, std::size_t dim, std::size_t k) noexcept {
    return n_queries > 0 && n_db > 0 && dim > 0 && k > 0 && k <= 64;
}

inline std::uint32_t vulkan_safe_dispatch_x(std::size_t n, std::uint32_t local_size) noexcept {
    if (n == 0 || local_size == 0) return 0;
    const std::uint64_t n64 = static_cast<std::uint64_t>(n);
    const std::uint64_t l64 = static_cast<std::uint64_t>(local_size);
    const std::uint64_t groups = (n64 - 1u) / l64 + 1u;
    if (groups == 0 || groups > 0xFFFFFFFFull) return 0;
    return static_cast<std::uint32_t>(groups);
}
// FORMAL_PIN_END:VULKAN_HOOK_DISPATCH

// Minimal SPIR-V 1.3 Compute Shader Generator for high-level GPU hooks.
struct SpvGen {
    static constexpr std::uint32_t OpExtInstImport = 11;
    static constexpr std::uint32_t OpExtInst = 12;
    static constexpr std::uint32_t OpMemoryModel = 14;
    static constexpr std::uint32_t OpEntryPoint = 15;
    static constexpr std::uint32_t OpExecutionMode = 16;
    static constexpr std::uint32_t OpCapability = 17;
    static constexpr std::uint32_t OpTypeVoid = 19;
    static constexpr std::uint32_t OpTypeBool = 20;
    static constexpr std::uint32_t OpTypeInt = 21;
    static constexpr std::uint32_t OpTypeFloat = 22;
    static constexpr std::uint32_t OpTypeVector = 23;
    static constexpr std::uint32_t OpTypeArray = 28;
    static constexpr std::uint32_t OpTypeRuntimeArray = 29;
    static constexpr std::uint32_t OpTypeStruct = 30;
    static constexpr std::uint32_t OpTypePointer = 32;
    static constexpr std::uint32_t OpTypeFunction = 33;
    static constexpr std::uint32_t OpConstantTrue = 41;
    static constexpr std::uint32_t OpConstantFalse = 42;
    static constexpr std::uint32_t OpConstant = 43;
    static constexpr std::uint32_t OpFunction = 54;
    static constexpr std::uint32_t OpFunctionEnd = 56;
    static constexpr std::uint32_t OpVariable = 59;
    static constexpr std::uint32_t OpLoad = 61;
    static constexpr std::uint32_t OpStore = 62;
    static constexpr std::uint32_t OpAccessChain = 65;
    static constexpr std::uint32_t OpDecorate = 71;
    static constexpr std::uint32_t OpMemberDecorate = 72;
    static constexpr std::uint32_t OpCompositeExtract = 81;
    static constexpr std::uint32_t OpConvertFToU = 109;
    static constexpr std::uint32_t OpConvertFToS = 110;
    static constexpr std::uint32_t OpConvertSToF = 111;
    static constexpr std::uint32_t OpConvertUToF = 112;
    static constexpr std::uint32_t OpFConvert = 115;
    static constexpr std::uint32_t OpBitcast = 124;
    static constexpr std::uint32_t OpFNegate = 127;
    static constexpr std::uint32_t OpIAdd = 128;
    static constexpr std::uint32_t OpFAdd = 129;
    static constexpr std::uint32_t OpISub = 130;
    static constexpr std::uint32_t OpFSub = 131;
    static constexpr std::uint32_t OpIMul = 132;
    static constexpr std::uint32_t OpFMul = 133;
    static constexpr std::uint32_t OpSDiv = 135;
    static constexpr std::uint32_t OpFDiv = 136;
    static constexpr std::uint32_t OpSRem = 138;
    static constexpr std::uint32_t OpFRem = 140;
    static constexpr std::uint32_t OpLogicalOr = 166;
    static constexpr std::uint32_t OpLogicalAnd = 167;
    static constexpr std::uint32_t OpLogicalNot = 168;
    static constexpr std::uint32_t OpSelect = 169;
    static constexpr std::uint32_t OpIEqual = 170;
    static constexpr std::uint32_t OpINotEqual = 171;
    static constexpr std::uint32_t OpUGreaterThan = 172;
    static constexpr std::uint32_t OpSGreaterThan = 173;
    static constexpr std::uint32_t OpSGreaterThanEqual = 175;
    static constexpr std::uint32_t OpULessThan = 176;
    static constexpr std::uint32_t OpSLessThan = 177;
    static constexpr std::uint32_t OpSLessThanEqual = 179;
    static constexpr std::uint32_t OpFOrdEqual = 180;
    static constexpr std::uint32_t OpFOrdNotEqual = 182;
    static constexpr std::uint32_t OpFOrdLessThan = 184;
    static constexpr std::uint32_t OpFOrdGreaterThan = 186;
    static constexpr std::uint32_t OpFOrdLessThanEqual = 188;
    static constexpr std::uint32_t OpFOrdGreaterThanEqual = 190;
    static constexpr std::uint32_t OpShiftRightLogical = 194;
    static constexpr std::uint32_t OpShiftRightArithmetic = 195;
    static constexpr std::uint32_t OpShiftLeftLogical = 196;
    static constexpr std::uint32_t OpBitwiseOr = 197;
    static constexpr std::uint32_t OpBitwiseXor = 198;
    static constexpr std::uint32_t OpBitwiseAnd = 199;
    static constexpr std::uint32_t OpBitCount = 205;
    static constexpr std::uint32_t OpControlBarrier = 224;
    static constexpr std::uint32_t OpLoopMerge = 246;
    static constexpr std::uint32_t OpSelectionMerge = 247;
    static constexpr std::uint32_t OpLabel = 248;
    static constexpr std::uint32_t OpBranch = 249;
    static constexpr std::uint32_t OpBranchConditional = 250;
    static constexpr std::uint32_t OpReturn = 253;

    static constexpr std::uint32_t ExtRoundEven = 2;
    static constexpr std::uint32_t ExtFloor = 8;
    static constexpr std::uint32_t ExtUMin = 38;
    static constexpr std::uint32_t ExtSMin = 39;
    static constexpr std::uint32_t ExtFClamp = 43;
    static constexpr std::uint32_t ExtSClamp = 45;

    static constexpr std::uint32_t SC_Input = 1;
    static constexpr std::uint32_t SC_Workgroup = 4;
    static constexpr std::uint32_t SC_Function = 7;
    static constexpr std::uint32_t SC_PushConstant = 9;
    static constexpr std::uint32_t SC_StorageBuffer = 12;

    std::uint32_t next_id = 1;
    std::vector<std::uint32_t> caps, ext, mem, entry, exec_mode, dec, types, globals, code;

    std::uint32_t glsl_ext = 0;
    std::uint32_t ty_void = 0, ty_bool = 0, ty_u32 = 0, ty_i32 = 0, ty_f32 = 0, ty_f64 = 0, ty_uvec2 = 0, ty_uvec3 = 0;
    std::uint32_t ty_fn_void = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> u32_consts, i32_consts, f32_consts;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> f64_consts;
    std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>> ptr_cache;
    std::uint32_t c_true = 0, c_false = 0;

    std::uint32_t id() { return next_id++; }

    static void push_inst(std::vector<std::uint32_t>& dst, std::uint32_t op,
                          std::initializer_list<std::uint32_t> args) {
        dst.push_back((static_cast<std::uint32_t>(args.size() + 1) << 16) | op);
        dst.insert(dst.end(), args.begin(), args.end());
    }

    static void push_str(std::vector<std::uint32_t>& dst, const char* s) {
        const std::size_t len = std::strlen(s) + 1;
        const std::size_t words = (len + 3) / 4;
        for (std::size_t w = 0; w < words; ++w) {
            std::uint32_t val = 0;
            for (std::size_t b = 0; b < 4; ++b) {
                const std::size_t idx = w * 4 + b;
                if (idx < len) val |= static_cast<std::uint32_t>(static_cast<unsigned char>(s[idx])) << (b * 8);
            }
            dst.push_back(val);
        }
    }

    void init_header(std::uint32_t lx, std::uint32_t ly, std::uint32_t lz,
                     std::uint32_t main_fn, std::initializer_list<std::uint32_t> interfaces,
                     bool float64 = false) {
        push_inst(caps, OpCapability, {1}); // Shader
        if (float64) push_inst(caps, OpCapability, {10}); // Float64
        glsl_ext = id();
        const std::uint32_t str_words = static_cast<std::uint32_t>((std::strlen("GLSL.std.450") + 4) / 4);
        ext.push_back(((2u + str_words) << 16) | OpExtInstImport);
        ext.push_back(glsl_ext);
        push_str(ext, "GLSL.std.450");
        push_inst(mem, OpMemoryModel, {0, 1}); // Logical, GLSL450

        const std::uint32_t name_words = static_cast<std::uint32_t>((std::strlen("main") + 4) / 4);
        entry.push_back(((3u + name_words + static_cast<std::uint32_t>(interfaces.size())) << 16) | OpEntryPoint);
        entry.push_back(5); // GLCompute
        entry.push_back(main_fn);
        push_str(entry, "main");
        for (auto v : interfaces) entry.push_back(v);

        push_inst(exec_mode, OpExecutionMode, {main_fn, 17, lx, ly, lz}); // LocalSize
    }

    std::uint32_t t_void() { if (!ty_void) { ty_void = id(); push_inst(types, OpTypeVoid, {ty_void}); } return ty_void; }
    std::uint32_t t_bool() { if (!ty_bool) { ty_bool = id(); push_inst(types, OpTypeBool, {ty_bool}); } return ty_bool; }
    std::uint32_t t_u32() { if (!ty_u32) { ty_u32 = id(); push_inst(types, OpTypeInt, {ty_u32, 32, 0}); } return ty_u32; }
    std::uint32_t t_i32() { if (!ty_i32) { ty_i32 = id(); push_inst(types, OpTypeInt, {ty_i32, 32, 1}); } return ty_i32; }
    std::uint32_t t_f32() { if (!ty_f32) { ty_f32 = id(); push_inst(types, OpTypeFloat, {ty_f32, 32}); } return ty_f32; }
    std::uint32_t t_f64() { if (!ty_f64) { ty_f64 = id(); push_inst(types, OpTypeFloat, {ty_f64, 64}); } return ty_f64; }
    std::uint32_t t_uvec2() { if (!ty_uvec2) { ty_uvec2 = id(); push_inst(types, OpTypeVector, {ty_uvec2, t_u32(), 2}); } return ty_uvec2; }
    std::uint32_t t_uvec3() { if (!ty_uvec3) { ty_uvec3 = id(); push_inst(types, OpTypeVector, {ty_uvec3, t_u32(), 3}); } return ty_uvec3; }
    std::uint32_t t_fn_void() { if (!ty_fn_void) { ty_fn_void = id(); push_inst(types, OpTypeFunction, {ty_fn_void, t_void()}); } return ty_fn_void; }

    std::uint32_t t_ptr(std::uint32_t sc, std::uint32_t elem) {
        for (const auto& t : ptr_cache) {
            if (std::get<0>(t) == sc && std::get<1>(t) == elem) return std::get<2>(t);
        }
        const auto r = id();
        push_inst(types, OpTypePointer, {r, sc, elem});
        ptr_cache.emplace_back(sc, elem, r);
        return r;
    }

    std::uint32_t t_rarray(std::uint32_t elem, std::uint32_t stride) {
        const auto r = id();
        push_inst(types, OpTypeRuntimeArray, {r, elem});
        push_inst(dec, OpDecorate, {r, 6, stride}); // ArrayStride
        return r;
    }

    std::uint32_t t_array(std::uint32_t elem, std::uint32_t len_const) {
        const auto r = id();
        push_inst(types, OpTypeArray, {r, elem, len_const});
        return r;
    }

    std::uint32_t c_u32(std::uint32_t v) {
        for (auto [k, cid] : u32_consts) if (k == v) return cid;
        const auto r = id();
        push_inst(types, OpConstant, {t_u32(), r, v});
        u32_consts.push_back({v, r});
        return r;
    }

    std::uint32_t c_i32(std::int32_t v) {
        const auto u = static_cast<std::uint32_t>(v);
        for (auto [k, cid] : i32_consts) if (k == u) return cid;
        const auto r = id();
        push_inst(types, OpConstant, {t_i32(), r, u});
        i32_consts.push_back({u, r});
        return r;
    }

    std::uint32_t c_f32(float v) {
        const auto u = std::bit_cast<std::uint32_t>(v);
        for (auto [k, cid] : f32_consts) if (k == u) return cid;
        const auto r = id();
        push_inst(types, OpConstant, {t_f32(), r, u});
        f32_consts.push_back({u, r});
        return r;
    }

    std::uint32_t c_f64(double v) {
        const auto u = std::bit_cast<std::uint64_t>(v);
        for (auto [k, cid] : f64_consts) if (k == u) return cid;
        const auto r = id();
        const auto lo = static_cast<std::uint32_t>(u & 0xFFFFFFFFull);
        const auto hi = static_cast<std::uint32_t>(u >> 32);
        push_inst(types, OpConstant, {t_f64(), r, lo, hi});
        f64_consts.push_back({u, r});
        return r;
    }

    std::uint32_t c_b(bool v) {
        if (v) { if (!c_true) { c_true = id(); push_inst(types, OpConstantTrue, {t_bool(), c_true}); } return c_true; }
        if (!c_false) { c_false = id(); push_inst(types, OpConstantFalse, {t_bool(), c_false}); } return c_false;
    }

    std::uint32_t make_ssbo(std::uint32_t binding, std::uint32_t elem_ty, bool readonly, std::uint32_t stride = 4) {
        const auto arr = t_rarray(elem_ty, stride);
        const auto st = id();
        push_inst(types, OpTypeStruct, {st, arr});
        push_inst(dec, OpDecorate, {st, 2}); // Block
        push_inst(dec, OpMemberDecorate, {st, 0, 35, 0}); // Offset 0
        if (readonly) push_inst(dec, OpMemberDecorate, {st, 0, 24}); // NonWritable
        const auto ptr = t_ptr(SC_StorageBuffer, st);
        const auto var = id();
        push_inst(globals, OpVariable, {ptr, var, SC_StorageBuffer});
        push_inst(dec, OpDecorate, {var, 34, 0}); // DescriptorSet 0
        push_inst(dec, OpDecorate, {var, 33, binding}); // Binding
        return var;
    }

    std::uint32_t make_pc(std::initializer_list<std::pair<std::uint32_t, std::uint32_t>> fields) {
        const auto st = id();
        types.push_back(((2u + static_cast<std::uint32_t>(fields.size())) << 16) | OpTypeStruct);
        types.push_back(st);
        std::uint32_t m = 0;
        for (auto [ty, off] : fields) {
            types.push_back(ty);
            push_inst(dec, OpMemberDecorate, {st, m++, 35, off}); // Offset
        }
        push_inst(dec, OpDecorate, {st, 2}); // Block
        const auto var = id();
        push_inst(globals, OpVariable, {t_ptr(SC_PushConstant, st), var, SC_PushConstant});
        return var;
    }

    std::uint32_t make_builtin(std::uint32_t builtin_id) {
        const auto var = id();
        push_inst(globals, OpVariable, {t_ptr(SC_Input, t_uvec3()), var, SC_Input});
        push_inst(dec, OpDecorate, {var, 11, builtin_id}); // BuiltIn
        return var;
    }

    std::uint32_t make_shared_array(std::uint32_t elem_ty, std::uint32_t len) {
        const auto arr_ty = t_array(elem_ty, c_u32(len));
        const auto var = id();
        push_inst(globals, OpVariable, {t_ptr(SC_Workgroup, arr_ty), var, SC_Workgroup});
        return var;
    }

    std::uint32_t op(std::uint32_t opcode, std::uint32_t res_ty, std::initializer_list<std::uint32_t> args) {
        const auto r = id();
        code.push_back(((3u + static_cast<std::uint32_t>(args.size())) << 16) | opcode);
        code.push_back(res_ty);
        code.push_back(r);
        code.insert(code.end(), args.begin(), args.end());
        return r;
    }

    std::uint32_t ext_op(std::uint32_t res_ty, std::uint32_t ext_opcode, std::initializer_list<std::uint32_t> args) {
        const auto r = id();
        code.push_back(((5u + static_cast<std::uint32_t>(args.size())) << 16) | OpExtInst);
        code.push_back(res_ty);
        code.push_back(r);
        code.push_back(glsl_ext);
        code.push_back(ext_opcode);
        code.insert(code.end(), args.begin(), args.end());
        return r;
    }

    std::uint32_t load_pc(std::uint32_t pc_var, std::uint32_t member_idx, std::uint32_t ty) {
        const auto ptr = op(OpAccessChain, t_ptr(SC_PushConstant, ty), {pc_var, c_i32(static_cast<std::int32_t>(member_idx))});
        return op(OpLoad, ty, {ptr});
    }

    std::uint32_t load_ssbo(std::uint32_t ssbo, std::uint32_t ty, std::uint32_t idx) {
        const auto ptr = op(OpAccessChain, t_ptr(SC_StorageBuffer, ty), {ssbo, c_i32(0), idx});
        return op(OpLoad, ty, {ptr});
    }

    void store_ssbo(std::uint32_t ssbo, std::uint32_t ty, std::uint32_t idx, std::uint32_t val) {
        const auto ptr = op(OpAccessChain, t_ptr(SC_StorageBuffer, ty), {ssbo, c_i32(0), idx});
        push_inst(code, OpStore, {ptr, val});
    }

    std::uint32_t load_wg(std::uint32_t arr, std::uint32_t ty, std::uint32_t idx) {
        const auto ptr = op(OpAccessChain, t_ptr(SC_Workgroup, ty), {arr, idx});
        return op(OpLoad, ty, {ptr});
    }

    void store_wg(std::uint32_t arr, std::uint32_t ty, std::uint32_t idx, std::uint32_t val) {
        const auto ptr = op(OpAccessChain, t_ptr(SC_Workgroup, ty), {arr, idx});
        push_inst(code, OpStore, {ptr, val});
    }

    void barrier_wg() {
        push_inst(code, OpControlBarrier, {c_u32(2), c_u32(2), c_u32(0x108)});
    }

    template <class Fn>
    void if_block(std::uint32_t cond, Fn&& then_fn) {
        const auto l_then = id(), l_end = id();
        push_inst(code, OpSelectionMerge, {l_end, 0});
        push_inst(code, OpBranchConditional, {cond, l_then, l_end});
        push_inst(code, OpLabel, {l_then});
        then_fn();
        push_inst(code, OpBranch, {l_end});
        push_inst(code, OpLabel, {l_end});
    }

    template <class ThenFn, class ElseFn>
    void if_else_block(std::uint32_t cond, ThenFn&& then_fn, ElseFn&& else_fn) {
        const auto l_then = id(), l_else = id(), l_end = id();
        push_inst(code, OpSelectionMerge, {l_end, 0});
        push_inst(code, OpBranchConditional, {cond, l_then, l_else});
        push_inst(code, OpLabel, {l_then});
        then_fn();
        push_inst(code, OpBranch, {l_end});
        push_inst(code, OpLabel, {l_else});
        else_fn();
        push_inst(code, OpBranch, {l_end});
        push_inst(code, OpLabel, {l_end});
    }

    template <class CondFn, class StepFn, class BodyFn>
    void for_loop(std::uint32_t var_i, std::uint32_t init_val, CondFn&& cond_fn, StepFn&& step_fn, BodyFn&& body_fn) {
        push_inst(code, OpStore, {var_i, init_val});
        const auto lh = id(), lb = id(), lc = id(), le = id();
        push_inst(code, OpBranch, {lh});
        push_inst(code, OpLabel, {lh});
        const auto cond = cond_fn();
        push_inst(code, OpLoopMerge, {le, lc, 0});
        push_inst(code, OpBranchConditional, {cond, lb, le});
        push_inst(code, OpLabel, {lb});
        body_fn();
        push_inst(code, OpBranch, {lc});
        push_inst(code, OpLabel, {lc});
        step_fn();
        push_inst(code, OpBranch, {lh});
        push_inst(code, OpLabel, {le});
    }

    std::vector<std::uint32_t> finish() const {
        std::vector<std::uint32_t> spv;
        spv.reserve(64 + caps.size() + ext.size() + mem.size() + entry.size() + exec_mode.size() +
                    dec.size() + types.size() + globals.size() + code.size());
        spv.push_back(0x07230203u); // Magic
        spv.push_back(0x00010300u); // SPIR-V 1.3
        spv.push_back(0x00000000u); // Generator
        spv.push_back(next_id);     // Bound
        spv.push_back(0x00000000u); // Schema
        auto append = [&](const std::vector<std::uint32_t>& v) { spv.insert(spv.end(), v.begin(), v.end()); };
        append(caps); append(ext); append(mem); append(entry); append(exec_mode);
        append(dec); append(types); append(globals); append(code);
        return spv;
    }
};

std::uint32_t emit_is_nan_f32(SpvGen& b, std::uint32_t fval) {
    const auto bits = b.op(SpvGen::OpBitcast, b.t_u32(), {fval});
    const auto abs_bits = b.op(SpvGen::OpBitwiseAnd, b.t_u32(), {bits, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvGen::OpUGreaterThan, b.t_bool(), {abs_bits, b.c_u32(0x7F800000u)});
}

std::uint32_t emit_is_nan_f64(SpvGen& b, std::uint32_t dval) {
    const auto u2 = b.op(SpvGen::OpBitcast, b.t_uvec2(), {dval});
    const auto lo = b.op(SpvGen::OpCompositeExtract, b.t_u32(), {u2, 0});
    const auto hi = b.op(SpvGen::OpCompositeExtract, b.t_u32(), {u2, 1});
    const auto abs_hi = b.op(SpvGen::OpBitwiseAnd, b.t_u32(), {hi, b.c_u32(0x7FFFFFFFu)});
    const auto gt = b.op(SpvGen::OpUGreaterThan, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
    const auto eq = b.op(SpvGen::OpIEqual, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
    const auto lo_nz = b.op(SpvGen::OpINotEqual, b.t_bool(), {lo, b.c_u32(0)});
    return b.op(SpvGen::OpLogicalOr, b.t_bool(),
                {gt, b.op(SpvGen::OpLogicalAnd, b.t_bool(), {eq, lo_nz})});
}

std::uint32_t emit_is_finite_f32(SpvGen& b, std::uint32_t fval) {
    const auto bits = b.op(SpvGen::OpBitcast, b.t_u32(), {fval});
    const auto abs_bits = b.op(SpvGen::OpBitwiseAnd, b.t_u32(), {bits, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvGen::OpULessThan, b.t_bool(), {abs_bits, b.c_u32(0x7F800000u)});
}

std::uint32_t emit_is_finite_f64(SpvGen& b, std::uint32_t dval) {
    const auto u2 = b.op(SpvGen::OpBitcast, b.t_uvec2(), {dval});
    const auto hi = b.op(SpvGen::OpCompositeExtract, b.t_u32(), {u2, 1});
    const auto abs_hi = b.op(SpvGen::OpBitwiseAnd, b.t_u32(), {hi, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvGen::OpULessThan, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
}

// =============================================================================
// 1) Remap 2D SPIR-V 1.3 Shader
// =============================================================================
std::vector<std::uint32_t> emit_remap_2d_kernel_spv(
    DType src_dtype, DType map_dtype, DType dst_dtype,
    RemapInterp interp, RemapBorder border) {
    const bool use_f64 = (src_dtype == DType::f64 || map_dtype == DType::f64 || dst_dtype == DType::f64);

    SpvGen b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28); // GlobalInvocationId
    const auto ssbo_src = (src_dtype == DType::f64)
        ? b.make_ssbo(0, b.t_f64(), true, 8)
        : b.make_ssbo(0, b.t_u32(), true, 4);
    const auto ssbo_my = (map_dtype == DType::f64)
        ? b.make_ssbo(1, b.t_f64(), true, 8)
        : b.make_ssbo(1, b.t_u32(), true, 4);
    const auto ssbo_mx = (map_dtype == DType::f64)
        ? b.make_ssbo(2, b.t_f64(), true, 8)
        : b.make_ssbo(2, b.t_u32(), true, 4);
    const auto ssbo_dst = (dst_dtype == DType::f64)
        ? b.make_ssbo(3, b.t_f64(), false, 8)
        : b.make_ssbo(3, b.t_u32(), false, 4);

    // Push constants:
    // use_f64:  { i32 src_h(0), src_w(4), channels(8), dst_h(12), dst_w(16), pad(20), f64 cval(24) } = 32 bytes
    // !use_f64: { i32 src_h(0), src_w(4), channels(8), dst_h(12), dst_w(16), f32 cval(20) } = 24 bytes
    const auto pc_var = use_f64
        ? b.make_pc({{b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12},
                     {b.t_i32(), 16}, {b.t_i32(), 20}, {b.t_f64(), 24}})
        : b.make_pc({{b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12},
                     {b.t_i32(), 16}, {b.t_f32(), 20}});

    b.init_header(256, 1, 1, main_fn, {v_gid}, use_f64);

    const auto fty = use_f64 ? b.t_f64() : b.t_f32();
    const auto p_fty_fn = b.t_ptr(SpvGen::SC_Function, fty);
    const auto p_i32_fn = b.t_ptr(SpvGen::SC_Function, b.t_i32());
    auto c_flt = [&](double v) { return use_f64 ? b.c_f64(v) : b.c_f32(static_cast<float>(v)); };

    SpvGen::push_inst(b.code, SpvGen::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvGen::push_inst(b.code, SpvGen::OpLabel, {b.id()});
    const auto var_k = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_r = b.op(SpvGen::OpVariable, p_fty_fn, {SpvGen::SC_Function});

    const auto gid = b.op(SpvGen::OpLoad, b.t_uvec3(), {v_gid});
    const auto idx = b.op(SpvGen::OpBitcast, b.t_i32(), {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {gid, 0})});

    const auto src_h = b.load_pc(pc_var, 0, b.t_i32());
    const auto src_w = b.load_pc(pc_var, 1, b.t_i32());
    const auto channels = b.load_pc(pc_var, 2, b.t_i32());
    const auto dst_h = b.load_pc(pc_var, 3, b.t_i32());
    const auto dst_w = b.load_pc(pc_var, 4, b.t_i32());
    const auto cval = b.load_pc(pc_var, use_f64 ? 6u : 5u, fty);

    const auto dst_px = b.op(SpvGen::OpIMul, b.t_i32(), {dst_h, dst_w});
    const auto valid = b.op(SpvGen::OpSLessThan, b.t_bool(), {idx, dst_px});

    auto write_elem = [&](std::uint32_t out_idx, std::uint32_t fval) {
        if (dst_dtype == DType::f64) {
            b.store_ssbo(ssbo_dst, b.t_f64(), out_idx, fval);
        } else if (dst_dtype == DType::f32) {
            const auto f32v = use_f64 ? b.op(SpvGen::OpFConvert, b.t_f32(), {fval}) : fval;
            const auto bits = b.op(SpvGen::OpBitcast, b.t_u32(), {f32v});
            b.store_ssbo(ssbo_dst, b.t_u32(), out_idx, bits);
        } else {
            const auto is_nan = use_f64 ? emit_is_nan_f64(b, fval) : emit_is_nan_f32(b, fval);
            const auto le_z = b.op(SpvGen::OpFOrdLessThanEqual, b.t_bool(), {fval, c_flt(0.0)});
            const auto ge_255 = b.op(SpvGen::OpFOrdGreaterThanEqual, b.t_bool(), {fval, c_flt(255.0)});
            const auto zero_or_nan = b.op(SpvGen::OpLogicalOr, b.t_bool(), {is_nan, le_z});
            const auto rounded = b.ext_op(fty, SpvGen::ExtRoundEven, {fval});
            const auto clamped = b.ext_op(fty, SpvGen::ExtFClamp, {rounded, c_flt(0.0), c_flt(255.0)});
            const auto uval = b.op(SpvGen::OpConvertFToU, b.t_u32(), {clamped});
            const auto sel1 = b.op(SpvGen::OpSelect, b.t_u32(), {ge_255, b.c_u32(255), uval});
            const auto sel0 = b.op(SpvGen::OpSelect, b.t_u32(), {zero_or_nan, b.c_u32(0), sel1});
            b.store_ssbo(ssbo_dst, b.t_u32(), out_idx, sel0);
        }
    };

    auto read_src = [&](std::uint32_t sidx) -> std::uint32_t {
        if (src_dtype == DType::f64) {
            return b.load_ssbo(ssbo_src, b.t_f64(), sidx);
        }
        if (src_dtype == DType::f32) {
            const auto raw = b.load_ssbo(ssbo_src, b.t_u32(), sidx);
            const auto f = b.op(SpvGen::OpBitcast, b.t_f32(), {raw});
            return use_f64 ? b.op(SpvGen::OpFConvert, b.t_f64(), {f}) : f;
        }
        // DType::u8 packed in u32 words
        const auto uidx = b.op(SpvGen::OpBitcast, b.t_u32(), {sidx});
        const auto widx = b.op(SpvGen::OpShiftRightLogical, b.t_u32(), {uidx, b.c_u32(2)});
        const auto word = b.load_ssbo(ssbo_src, b.t_u32(), widx);
        const auto lane = b.op(SpvGen::OpBitwiseAnd, b.t_u32(), {uidx, b.c_u32(3)});
        const auto shift = b.op(SpvGen::OpShiftLeftLogical, b.t_u32(), {lane, b.c_u32(3)});
        const auto byte_v = b.op(SpvGen::OpBitwiseAnd, b.t_u32(),
                                 {b.op(SpvGen::OpShiftRightLogical, b.t_u32(), {word, shift}), b.c_u32(0xFFu)});
        return b.op(SpvGen::OpConvertUToF, fty, {byte_v});
    };

    auto fill_cval = [&](std::uint32_t dbase) {
        b.for_loop(var_k, b.c_i32(0),
            [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_k}), channels}); },
            [&]() {
                const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_k, b.op(SpvGen::OpIAdd, b.t_i32(), {kv, b.c_i32(1)})});
            },
            [&]() {
                const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                write_elem(b.op(SpvGen::OpIAdd, b.t_i32(), {dbase, kv}), cval);
            });
    };

    auto extend_coord = [&](std::uint32_t c, std::uint32_t len_i) -> std::uint32_t {
        if (border == RemapBorder::constant) return c;
        const auto len_f = b.op(SpvGen::OpConvertSToF, fty, {len_i});
        const auto len_m1 = b.op(SpvGen::OpFSub, fty, {len_f, c_flt(1.0)});
        const auto le1 = b.op(SpvGen::OpSLessThanEqual, b.t_bool(), {len_i, b.c_i32(1)});
        if (border == RemapBorder::nearest) {
            const auto clamped = b.ext_op(fty, SpvGen::ExtFClamp, {c, c_flt(0.0), len_m1});
            return b.op(SpvGen::OpSelect, fty, {le1, c_flt(0.0), clamped});
        }
        // RemapBorder::reflect
        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_r, c});
        const auto in_range = b.op(SpvGen::OpLogicalAnd, b.t_bool(),
                                   {b.op(SpvGen::OpFOrdGreaterThanEqual, b.t_bool(), {c, c_flt(0.0)}),
                                    b.op(SpvGen::OpFOrdLessThanEqual, b.t_bool(), {c, len_m1})});
        b.if_else_block(le1,
            [&]() { SpvGen::push_inst(b.code, SpvGen::OpStore, {var_r, c_flt(0.0)}); },
            [&]() {
                const auto out_of_range = b.op(SpvGen::OpLogicalNot, b.t_bool(), {in_range});
                b.if_block(out_of_range, [&]() {
                    const auto period = b.op(SpvGen::OpFMul, fty, {len_f, c_flt(2.0)});
                    const auto is_neg = b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {c, c_flt(0.0)});
                    b.if_else_block(is_neg,
                        [&]() {
                            const auto neg_period = b.op(SpvGen::OpFNegate, fty, {period});
                            const auto lt_np = b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {c, neg_period});
                            const auto c_mod = b.op(SpvGen::OpFRem, fty, {c, period});
                            const auto cn = b.op(SpvGen::OpSelect, fty, {lt_np, c_mod, c});
                            const auto neg_len = b.op(SpvGen::OpFNegate, fty, {len_f});
                            const auto lt_nl = b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {cn, neg_len});
                            const auto wrapped_n = b.op(SpvGen::OpFAdd, fty, {cn, period});
                            const auto gt_eps = b.op(SpvGen::OpFOrdGreaterThan, b.t_bool(), {cn, c_flt(-1e-15)});
                            const auto neg_cn = b.op(SpvGen::OpFNegate, fty, {cn});
                            const auto refl_n = b.op(SpvGen::OpFSub, fty,
                                {b.op(SpvGen::OpSelect, fty, {gt_eps, c_flt(1e-15), neg_cn}), c_flt(1.0)});
                            SpvGen::push_inst(b.code, SpvGen::OpStore,
                                {var_r, b.op(SpvGen::OpSelect, fty, {lt_nl, wrapped_n, refl_n})});
                        },
                        [&]() {
                            const auto cp = b.op(SpvGen::OpFRem, fty, {c, period});
                            const auto ge_l = b.op(SpvGen::OpFOrdGreaterThanEqual, b.t_bool(), {cp, len_f});
                            const auto refl_p = b.op(SpvGen::OpFSub, fty,
                                {b.op(SpvGen::OpFSub, fty, {period, cp}), c_flt(1.0)});
                            SpvGen::push_inst(b.code, SpvGen::OpStore,
                                {var_r, b.op(SpvGen::OpSelect, fty, {ge_l, refl_p, cp})});
                        });
                });
            });
        return b.op(SpvGen::OpLoad, fty, {var_r});
    };

    auto map_border_idx = [&](std::uint32_t coord, std::uint32_t len_i) -> std::uint32_t {
        const auto in_bounds = b.op(SpvGen::OpLogicalAnd, b.t_bool(),
            {b.op(SpvGen::OpSGreaterThanEqual, b.t_bool(), {coord, b.c_i32(0)}),
             b.op(SpvGen::OpSLessThan, b.t_bool(), {coord, len_i})});
        if (border == RemapBorder::constant) {
            return b.op(SpvGen::OpSelect, b.t_i32(), {in_bounds, coord, b.c_i32(-1)});
        }
        const auto lm1 = b.op(SpvGen::OpISub, b.t_i32(), {len_i, b.c_i32(1)});
        if (border == RemapBorder::nearest) {
            return b.ext_op(b.t_i32(), SpvGen::ExtSClamp, {coord, b.c_i32(0), lm1});
        }
        // RemapBorder::reflect
        const auto le1 = b.op(SpvGen::OpSLessThanEqual, b.t_bool(), {len_i, b.c_i32(1)});
        const auto period = b.op(SpvGen::OpIMul, b.t_i32(), {len_i, b.c_i32(2)});
        const auto is_neg = b.op(SpvGen::OpSLessThan, b.t_bool(), {coord, b.c_i32(0)});
        const auto u = b.op(SpvGen::OpSelect, b.t_i32(),
            {is_neg, b.op(SpvGen::OpISub, b.t_i32(), {b.c_i32(-1), coord}), coord});
        const auto rem = b.op(SpvGen::OpSRem, b.t_i32(), {u, period});
        const auto in_n = b.op(SpvGen::OpSLessThan, b.t_bool(), {rem, len_i});
        const auto pm1 = b.op(SpvGen::OpISub, b.t_i32(), {period, b.c_i32(1)});
        const auto refl = b.op(SpvGen::OpSelect, b.t_i32(),
            {in_n, rem, b.op(SpvGen::OpISub, b.t_i32(), {pm1, rem})});
        const auto refl_safe = b.op(SpvGen::OpSelect, b.t_i32(), {le1, b.c_i32(0), refl});
        return b.op(SpvGen::OpSelect, b.t_i32(), {in_bounds, coord, refl_safe});
    };

    auto load_map = [&](std::uint32_t ssbo) -> std::uint32_t {
        if (map_dtype == DType::f64) {
            return b.load_ssbo(ssbo, b.t_f64(), idx);
        }
        const auto raw = b.load_ssbo(ssbo, b.t_u32(), idx);
        const auto f = b.op(SpvGen::OpBitcast, b.t_f32(), {raw});
        return use_f64 ? b.op(SpvGen::OpFConvert, b.t_f64(), {f}) : f;
    };

    b.if_block(valid, [&]() {
        const auto dbase = b.op(SpvGen::OpIMul, b.t_i32(), {idx, channels});
        const auto raw_y = load_map(ssbo_my);
        const auto raw_x = load_map(ssbo_mx);
        const auto fin_y = use_f64 ? emit_is_finite_f64(b, raw_y) : emit_is_finite_f32(b, raw_y);
        const auto fin_x = use_f64 ? emit_is_finite_f64(b, raw_x) : emit_is_finite_f32(b, raw_x);
        const auto coords_fin = b.op(SpvGen::OpLogicalAnd, b.t_bool(), {fin_y, fin_x});

        b.if_else_block(coords_fin,
            [&]() {
                const auto cy = extend_coord(raw_y, src_h);
                const auto cx = extend_coord(raw_x, src_w);
                const auto oob = [&]() -> std::uint32_t {
                    if (border != RemapBorder::constant) return b.c_b(false);
                    const auto hf = b.op(SpvGen::OpConvertSToF, fty, {src_h});
                    const auto wf = b.op(SpvGen::OpConvertSToF, fty, {src_w});
                    const auto oob_y = b.op(SpvGen::OpLogicalOr, b.t_bool(),
                        {b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {cy, c_flt(-1.0)}),
                         b.op(SpvGen::OpFOrdGreaterThan, b.t_bool(), {cy, hf})});
                    const auto oob_x = b.op(SpvGen::OpLogicalOr, b.t_bool(),
                        {b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {cx, c_flt(-1.0)}),
                         b.op(SpvGen::OpFOrdGreaterThan, b.t_bool(), {cx, wf})});
                    return b.op(SpvGen::OpLogicalOr, b.t_bool(), {oob_y, oob_x});
                }();

                const auto row_elems = b.op(SpvGen::OpIMul, b.t_i32(), {src_w, channels});

                b.if_else_block(oob,
                    [&]() { fill_cval(dbase); },
                    [&]() {
                        if (interp == RemapInterp::nearest) {
                            const auto fy = b.ext_op(fty, SpvGen::ExtFloor, {b.op(SpvGen::OpFAdd, fty, {cy, c_flt(0.5)})});
                            const auto fx = b.ext_op(fty, SpvGen::ExtFloor, {b.op(SpvGen::OpFAdd, fty, {cx, c_flt(0.5)})});
                            const auto iy_s = b.op(SpvGen::OpSelect, b.t_i32(),
                                {b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {fy, c_flt(0.0)}),
                                 b.c_i32(-1), b.op(SpvGen::OpConvertFToS, b.t_i32(), {fy})});
                            const auto ix_s = b.op(SpvGen::OpSelect, b.t_i32(),
                                {b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {fx, c_flt(0.0)}),
                                 b.c_i32(-1), b.op(SpvGen::OpConvertFToS, b.t_i32(), {fx})});
                            const auto my = map_border_idx(iy_s, src_h);
                            const auto mx = map_border_idx(ix_s, src_w);
                            const auto bad = b.op(SpvGen::OpLogicalOr, b.t_bool(),
                                {b.op(SpvGen::OpSLessThan, b.t_bool(), {my, b.c_i32(0)}),
                                 b.op(SpvGen::OpSLessThan, b.t_bool(), {mx, b.c_i32(0)})});
                            b.if_else_block(bad,
                                [&]() { fill_cval(dbase); },
                                [&]() {
                                    const auto sbase = b.op(SpvGen::OpIAdd, b.t_i32(),
                                        {b.op(SpvGen::OpIMul, b.t_i32(), {my, row_elems}),
                                         b.op(SpvGen::OpIMul, b.t_i32(), {mx, channels})});
                                    b.for_loop(var_k, b.c_i32(0),
                                        [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_k}), channels}); },
                                        [&]() {
                                            const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_k, b.op(SpvGen::OpIAdd, b.t_i32(), {kv, b.c_i32(1)})});
                                        },
                                        [&]() {
                                            const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                                            const auto v = read_src(b.op(SpvGen::OpIAdd, b.t_i32(), {sbase, kv}));
                                            write_elem(b.op(SpvGen::OpIAdd, b.t_i32(), {dbase, kv}), v);
                                        });
                                });
                        } else {
                            const auto fy = b.ext_op(fty, SpvGen::ExtFloor, {cy});
                            const auto fx = b.ext_op(fty, SpvGen::ExtFloor, {cx});
                            const auto dy = b.op(SpvGen::OpFSub, fty, {cy, fy});
                            const auto dx = b.op(SpvGen::OpFSub, fty, {cx, fx});
                            const auto omy = b.op(SpvGen::OpFSub, fty, {c_flt(1.0), dy});
                            const auto omx = b.op(SpvGen::OpFSub, fty, {c_flt(1.0), dx});
                            const auto iy = b.op(SpvGen::OpSelect, b.t_i32(),
                                {b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {fy, c_flt(0.0)}),
                                 b.c_i32(-1), b.op(SpvGen::OpConvertFToS, b.t_i32(), {fy})});
                            const auto ix = b.op(SpvGen::OpSelect, b.t_i32(),
                                {b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {fx, c_flt(0.0)}),
                                 b.c_i32(-1), b.op(SpvGen::OpConvertFToS, b.t_i32(), {fx})});
                            const auto y0 = map_border_idx(iy, src_h);
                            const auto y1 = map_border_idx(b.op(SpvGen::OpIAdd, b.t_i32(), {iy, b.c_i32(1)}), src_h);
                            const auto x0 = map_border_idx(ix, src_w);
                            const auto x1 = map_border_idx(b.op(SpvGen::OpIAdd, b.t_i32(), {ix, b.c_i32(1)}), src_w);
                            const auto y0_bad = b.op(SpvGen::OpSLessThan, b.t_bool(), {y0, b.c_i32(0)});
                            const auto y1_bad = b.op(SpvGen::OpSLessThan, b.t_bool(), {y1, b.c_i32(0)});
                            const auto x0_bad = b.op(SpvGen::OpSLessThan, b.t_bool(), {x0, b.c_i32(0)});
                            const auto x1_bad = b.op(SpvGen::OpSLessThan, b.t_bool(), {x1, b.c_i32(0)});

                            b.for_loop(var_k, b.c_i32(0),
                                [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_k}), channels}); },
                                [&]() {
                                    const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_k, b.op(SpvGen::OpIAdd, b.t_i32(), {kv, b.c_i32(1)})});
                                },
                                [&]() {
                                    const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                                    auto sample_corner = [&](std::uint32_t yy, std::uint32_t xx,
                                                             std::uint32_t y_bad, std::uint32_t x_bad) -> std::uint32_t {
                                        const auto any_bad = b.op(SpvGen::OpLogicalOr, b.t_bool(), {y_bad, x_bad});
                                        const auto var_v = var_r; // safe reuse after coordinate extension
                                        b.if_else_block(any_bad,
                                            [&]() { SpvGen::push_inst(b.code, SpvGen::OpStore, {var_v, cval}); },
                                            [&]() {
                                                const auto sidx = b.op(SpvGen::OpIAdd, b.t_i32(),
                                                    {b.op(SpvGen::OpIAdd, b.t_i32(),
                                                        {b.op(SpvGen::OpIMul, b.t_i32(), {yy, row_elems}),
                                                         b.op(SpvGen::OpIMul, b.t_i32(), {xx, channels})}),
                                                     kv});
                                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_v, read_src(sidx)});
                                            });
                                        return b.op(SpvGen::OpLoad, fty, {var_v});
                                    };
                                    const auto v00 = sample_corner(y0, x0, y0_bad, x0_bad);
                                    const auto v01 = sample_corner(y0, x1, y0_bad, x1_bad);
                                    const auto v10 = sample_corner(y1, x0, y1_bad, x0_bad);
                                    const auto v11 = sample_corner(y1, x1, y1_bad, x1_bad);
                                    const auto top = b.op(SpvGen::OpFAdd, fty,
                                        {b.op(SpvGen::OpFMul, fty, {omx, v00}), b.op(SpvGen::OpFMul, fty, {dx, v01})});
                                    const auto bot = b.op(SpvGen::OpFAdd, fty,
                                        {b.op(SpvGen::OpFMul, fty, {omx, v10}), b.op(SpvGen::OpFMul, fty, {dx, v11})});
                                    const auto val = b.op(SpvGen::OpFAdd, fty,
                                        {b.op(SpvGen::OpFMul, fty, {omy, top}), b.op(SpvGen::OpFMul, fty, {dy, bot})});
                                    write_elem(b.op(SpvGen::OpIAdd, b.t_i32(), {dbase, kv}), val);
                                });
                        }
                    });
            },
            [&]() { fill_cval(dbase); });
    });

    SpvGen::push_inst(b.code, SpvGen::OpReturn, {});
    SpvGen::push_inst(b.code, SpvGen::OpFunctionEnd, {});
    return b.finish();
}

// =============================================================================
// 2) 1D Parabolic Envelope SPIR-V 1.3 Shader (f32 or f64)
// =============================================================================
std::vector<std::uint32_t> emit_parabolic_line_spv(bool use_f64) {
    SpvGen b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto fty = use_f64 ? b.t_f64() : b.t_f32();
    const std::uint32_t fstride = use_f64 ? 8u : 4u;

    const auto ssbo_src = b.make_ssbo(0, fty, true, fstride);
    const auto ssbo_dst = b.make_ssbo(1, fty, false, fstride);
    const auto ssbo_v = b.make_ssbo(2, b.t_i32(), false, 4);
    const auto ssbo_z = b.make_ssbo(3, fty, false, fstride);

    // Push constant: { i32 outer(0), line_len(4), inner(8), lower_env(12), [f32|f64] scale(16) }
    const auto pc_var = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {fty, 16}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, use_f64);

    const auto p_i32_fn = b.t_ptr(SpvGen::SC_Function, b.t_i32());
    const auto p_fty_fn = b.t_ptr(SpvGen::SC_Function, fty);
    const auto p_bool_fn = b.t_ptr(SpvGen::SC_Function, b.t_bool());
    auto c_flt = [&](double v) { return use_f64 ? b.c_f64(v) : b.c_f32(static_cast<float>(v)); };

    SpvGen::push_inst(b.code, SpvGen::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvGen::push_inst(b.code, SpvGen::OpLabel, {b.id()});
    const auto var_q = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_k = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_idx = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_s = b.op(SpvGen::OpVariable, p_fty_fn, {SpvGen::SC_Function});
    const auto var_best = b.op(SpvGen::OpVariable, p_fty_fn, {SpvGen::SC_Function});
    const auto var_nan = b.op(SpvGen::OpVariable, p_bool_fn, {SpvGen::SC_Function});
    const auto var_ninf = b.op(SpvGen::OpVariable, p_bool_fn, {SpvGen::SC_Function});
    const auto var_hull = b.op(SpvGen::OpVariable, p_bool_fn, {SpvGen::SC_Function});
    const auto var_brk = b.op(SpvGen::OpVariable, p_bool_fn, {SpvGen::SC_Function});

    const auto gid = b.op(SpvGen::OpLoad, b.t_uvec3(), {v_gid});
    const auto line = b.op(SpvGen::OpBitcast, b.t_i32(), {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {gid, 0})});
    const auto outer = b.load_pc(pc_var, 0, b.t_i32());
    const auto line_len = b.load_pc(pc_var, 1, b.t_i32());
    const auto inner = b.load_pc(pc_var, 2, b.t_i32());
    const auto lower_env = b.load_pc(pc_var, 3, b.t_i32());
    const auto scale = b.load_pc(pc_var, 4, fty);

    const auto num_lines = b.op(SpvGen::OpIMul, b.t_i32(), {outer, inner});
    const auto valid = b.op(SpvGen::OpLogicalAnd, b.t_bool(),
        {b.op(SpvGen::OpSLessThan, b.t_bool(), {line, num_lines}),
         b.op(SpvGen::OpSGreaterThan, b.t_bool(), {line_len, b.c_i32(0)})});

    b.if_block(valid, [&]() {
        const auto l_blk = b.op(SpvGen::OpSRem, b.t_i32(), {line, inner});
        const auto l_div = b.op(SpvGen::OpSDiv, b.t_i32(), {line, inner});
        const auto span = b.op(SpvGen::OpIMul, b.t_i32(), {line_len, inner});
        const auto base = b.op(SpvGen::OpIAdd, b.t_i32(), {b.op(SpvGen::OpIMul, b.t_i32(), {l_div, span}), l_blk});
        const auto is_lower = b.op(SpvGen::OpINotEqual, b.t_bool(), {lower_env, b.c_i32(0)});
        const auto pinf = c_flt(std::numeric_limits<double>::infinity());
        const auto ninf = c_flt(-std::numeric_limits<double>::infinity());
        const auto qnan = c_flt(std::numeric_limits<double>::quiet_NaN());

        auto read_f = [&](std::uint32_t q) {
            const auto sidx = b.op(SpvGen::OpIAdd, b.t_i32(), {base, b.op(SpvGen::OpIMul, b.t_i32(), {q, inner})});
            const auto val = b.load_ssbo(ssbo_src, fty, sidx);
            return b.op(SpvGen::OpSelect, fty, {is_lower, val, b.op(SpvGen::OpFNegate, fty, {val})});
        };
        auto write_out = [&](std::uint32_t q, std::uint32_t val) {
            const auto rv = b.op(SpvGen::OpSelect, fty, {is_lower, val, b.op(SpvGen::OpFNegate, fty, {val})});
            const auto sidx = b.op(SpvGen::OpIAdd, b.t_i32(), {base, b.op(SpvGen::OpIMul, b.t_i32(), {q, inner})});
            b.store_ssbo(ssbo_dst, fty, sidx, rv);
        };
        auto step_q = [&]() {
            const auto qv = b.op(SpvGen::OpLoad, b.t_i32(), {var_q});
            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_q, b.op(SpvGen::OpIAdd, b.t_i32(), {qv, b.c_i32(1)})});
        };
        auto cond_q_lt_len = [&]() {
            return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_q}), line_len});
        };

        // Scan for NaN or -inf
        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_nan, b.c_b(false)});
        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ninf, b.c_b(false)});
        b.for_loop(var_q, b.c_i32(0),
            [&]() {
                const auto not_nan = b.op(SpvGen::OpLogicalNot, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_bool(), {var_nan})});
                return b.op(SpvGen::OpLogicalAnd, b.t_bool(), {cond_q_lt_len(), not_nan});
            },
            step_q,
            [&]() {
                const auto fq = read_f(b.op(SpvGen::OpLoad, b.t_i32(), {var_q}));
                const auto q_nan = use_f64 ? emit_is_nan_f64(b, fq) : emit_is_nan_f32(b, fq);
                const auto q_ninf = b.op(SpvGen::OpFOrdEqual, b.t_bool(), {fq, ninf});
                SpvGen::push_inst(b.code, SpvGen::OpStore,
                    {var_nan, b.op(SpvGen::OpLogicalOr, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_bool(), {var_nan}), q_nan})});
                SpvGen::push_inst(b.code, SpvGen::OpStore,
                    {var_ninf, b.op(SpvGen::OpLogicalOr, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_bool(), {var_ninf}), q_ninf})});
            });

        const auto has_nan = b.op(SpvGen::OpLoad, b.t_bool(), {var_nan});
        b.if_else_block(has_nan,
            [&]() {
                b.for_loop(var_q, b.c_i32(0), cond_q_lt_len, step_q, [&]() {
                    const auto q = b.op(SpvGen::OpLoad, b.t_i32(), {var_q});
                    const auto sidx = b.op(SpvGen::OpIAdd, b.t_i32(), {base, b.op(SpvGen::OpIMul, b.t_i32(), {q, inner})});
                    b.store_ssbo(ssbo_dst, fty, sidx, qnan);
                });
            },
            [&]() {
                const auto has_ninf = b.op(SpvGen::OpLoad, b.t_bool(), {var_ninf});
                b.if_else_block(has_ninf,
                    [&]() {
                        b.for_loop(var_q, b.c_i32(0), cond_q_lt_len, step_q, [&]() {
                            write_out(b.op(SpvGen::OpLoad, b.t_i32(), {var_q}), ninf);
                        });
                    },
                    [&]() {
                        const auto is_s0 = b.op(SpvGen::OpFOrdEqual, b.t_bool(), {scale, c_flt(0.0)});
                        b.if_else_block(is_s0,
                            [&]() {
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_best, pinf});
                                b.for_loop(var_q, b.c_i32(0), cond_q_lt_len, step_q, [&]() {
                                    const auto fq = read_f(b.op(SpvGen::OpLoad, b.t_i32(), {var_q}));
                                    const auto ob = b.op(SpvGen::OpLoad, fty, {var_best});
                                    const auto lt = b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {fq, ob});
                                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_best, b.op(SpvGen::OpSelect, fty, {lt, fq, ob})});
                                });
                                const auto best_v = b.op(SpvGen::OpLoad, fty, {var_best});
                                b.for_loop(var_q, b.c_i32(0), cond_q_lt_len, step_q, [&]() {
                                    write_out(b.op(SpvGen::OpLoad, b.t_i32(), {var_q}), best_v);
                                });
                            },
                            [&]() {
                                const auto v_base = b.op(SpvGen::OpIMul, b.t_i32(), {line, line_len});
                                const auto z_base = b.op(SpvGen::OpIMul, b.t_i32(),
                                    {line, b.op(SpvGen::OpIAdd, b.t_i32(), {line_len, b.c_i32(1)})});
                                auto load_v = [&](std::uint32_t i) {
                                    return b.load_ssbo(ssbo_v, b.t_i32(), b.op(SpvGen::OpIAdd, b.t_i32(), {v_base, i}));
                                };
                                auto store_v = [&](std::uint32_t i, std::uint32_t val) {
                                    b.store_ssbo(ssbo_v, b.t_i32(), b.op(SpvGen::OpIAdd, b.t_i32(), {v_base, i}), val);
                                };
                                auto load_z = [&](std::uint32_t i) {
                                    return b.load_ssbo(ssbo_z, fty, b.op(SpvGen::OpIAdd, b.t_i32(), {z_base, i}));
                                };
                                auto store_z = [&](std::uint32_t i, std::uint32_t val) {
                                    b.store_ssbo(ssbo_z, fty, b.op(SpvGen::OpIAdd, b.t_i32(), {z_base, i}), val);
                                };

                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_k, b.c_i32(0)});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_hull, b.c_b(false)});

                                b.for_loop(var_q, b.c_i32(0), cond_q_lt_len, step_q, [&]() {
                                    const auto q = b.op(SpvGen::OpLoad, b.t_i32(), {var_q});
                                    const auto fq = read_f(q);
                                    const auto not_pinf = b.op(SpvGen::OpFOrdNotEqual, b.t_bool(), {fq, pinf});
                                    b.if_block(not_pinf, [&]() {
                                        const auto hull_now = b.op(SpvGen::OpLoad, b.t_bool(), {var_hull});
                                        b.if_else_block(hull_now,
                                            [&]() {
                                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_s, c_flt(0.0)});
                                                b.for_loop(var_brk, b.c_b(false),
                                                    [&]() { return b.op(SpvGen::OpLogicalNot, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_bool(), {var_brk})}); },
                                                    [&]() {},
                                                    [&]() {
                                                        const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                                                        const auto pv = load_v(kv);
                                                        const auto fp = read_f(pv);
                                                        const auto dp = b.op(SpvGen::OpConvertSToF, fty, {pv});
                                                        const auto dq = b.op(SpvGen::OpConvertSToF, fty, {q});
                                                        const auto sum_qp = b.op(SpvGen::OpFAdd, fty, {dq, dp});
                                                        const auto num = b.op(SpvGen::OpFSub, fty, {fq, fp});
                                                        const auto den = b.op(SpvGen::OpFMul, fty, {scale, b.op(SpvGen::OpFSub, fty, {dq, dp})});
                                                        const auto sv = b.op(SpvGen::OpFMul, fty,
                                                            {c_flt(0.5), b.op(SpvGen::OpFAdd, fty, {sum_qp, b.op(SpvGen::OpFDiv, fty, {num, den})})});
                                                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_s, sv});
                                                        const auto zk = load_z(kv);
                                                        const auto stop = b.op(SpvGen::OpLogicalOr, b.t_bool(),
                                                            {b.op(SpvGen::OpFOrdGreaterThan, b.t_bool(), {sv, zk}),
                                                             b.op(SpvGen::OpIEqual, b.t_bool(), {kv, b.c_i32(0)})});
                                                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_brk, stop});
                                                        const auto next_k = b.op(SpvGen::OpSelect, b.t_i32(),
                                                            {stop, kv, b.op(SpvGen::OpISub, b.t_i32(), {kv, b.c_i32(1)})});
                                                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_k, next_k});
                                                    });
                                                const auto kv = b.op(SpvGen::OpLoad, b.t_i32(), {var_k});
                                                const auto sv = b.op(SpvGen::OpLoad, fty, {var_s});
                                                const auto s_le_zk = b.op(SpvGen::OpFOrdLessThanEqual, b.t_bool(), {sv, load_z(kv)});
                                                b.if_else_block(s_le_zk,
                                                    [&]() {
                                                        store_v(b.c_i32(0), q);
                                                        store_z(b.c_i32(0), ninf);
                                                        store_z(b.c_i32(1), pinf);
                                                    },
                                                    [&]() {
                                                        const auto kp1 = b.op(SpvGen::OpIAdd, b.t_i32(), {kv, b.c_i32(1)});
                                                        const auto kp2 = b.op(SpvGen::OpIAdd, b.t_i32(), {kv, b.c_i32(2)});
                                                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_k, kp1});
                                                        store_v(kp1, q);
                                                        store_z(kp1, sv);
                                                        store_z(kp2, pinf);
                                                    });
                                            },
                                            [&]() {
                                                store_v(b.c_i32(0), q);
                                                store_z(b.c_i32(0), ninf);
                                                store_z(b.c_i32(1), pinf);
                                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_hull, b.c_b(true)});
                                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_k, b.c_i32(0)});
                                            });
                                    });
                                });

                                const auto has_hull = b.op(SpvGen::OpLoad, b.t_bool(), {var_hull});
                                b.if_else_block(has_hull,
                                    [&]() {
                                        // As in the pipeline shader, line_len > 0. Test at the back edge
                                        // to avoid a fully masked nested z lookup on divergent lines.
                                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_idx, b.c_i32(0)});
                                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_q, b.c_i32(0)});
                                        const auto qh = b.id(), qb = b.id(), qc = b.id(), qe = b.id();
                                        SpvGen::push_inst(b.code, SpvGen::OpBranch, {qh});
                                        SpvGen::push_inst(b.code, SpvGen::OpLabel, {qh});
                                        const auto q = b.op(SpvGen::OpLoad, b.t_i32(), {var_q});
                                        SpvGen::push_inst(b.code, SpvGen::OpLoopMerge, {qe, qc, 0});
                                        SpvGen::push_inst(b.code, SpvGen::OpBranch, {qb});
                                        SpvGen::push_inst(b.code, SpvGen::OpLabel, {qb});
                                        const auto dq = b.op(SpvGen::OpConvertSToF, fty, {q});
                                        {
                                            const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
                                            SpvGen::push_inst(b.code, SpvGen::OpBranch, {lh});
                                            SpvGen::push_inst(b.code, SpvGen::OpLabel, {lh});
                                            const auto iv = b.op(SpvGen::OpLoad, b.t_i32(), {var_idx});
                                            const auto zv = load_z(b.op(SpvGen::OpIAdd, b.t_i32(), {iv, b.c_i32(1)}));
                                            const auto wcond = b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {zv, dq});
                                            SpvGen::push_inst(b.code, SpvGen::OpLoopMerge, {le, lc, 0});
                                            SpvGen::push_inst(b.code, SpvGen::OpBranchConditional, {wcond, lb, le});
                                            SpvGen::push_inst(b.code, SpvGen::OpLabel, {lb});
                                            SpvGen::push_inst(b.code, SpvGen::OpBranch, {lc});
                                            SpvGen::push_inst(b.code, SpvGen::OpLabel, {lc});
                                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_idx, b.op(SpvGen::OpIAdd, b.t_i32(), {iv, b.c_i32(1)})});
                                            SpvGen::push_inst(b.code, SpvGen::OpBranch, {lh});
                                            SpvGen::push_inst(b.code, SpvGen::OpLabel, {le});
                                        }
                                        const auto pv = load_v(b.op(SpvGen::OpLoad, b.t_i32(), {var_idx}));
                                        const auto diff = b.op(SpvGen::OpFSub, fty, {dq, b.op(SpvGen::OpConvertSToF, fty, {pv})});
                                        const auto val = b.op(SpvGen::OpFAdd, fty,
                                            {read_f(pv), b.op(SpvGen::OpFMul, fty,
                                                {scale, b.op(SpvGen::OpFMul, fty, {diff, diff})})});
                                        write_out(q, val);
                                        SpvGen::push_inst(b.code, SpvGen::OpBranch, {qc});
                                        SpvGen::push_inst(b.code, SpvGen::OpLabel, {qc});
                                        const auto next_q = b.op(SpvGen::OpIAdd, b.t_i32(), {q, b.c_i32(1)});
                                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_q, next_q});
                                        const auto more = b.op(SpvGen::OpSLessThan, b.t_bool(), {next_q, line_len});
                                        SpvGen::push_inst(b.code, SpvGen::OpBranchConditional, {more, qh, qe});
                                        SpvGen::push_inst(b.code, SpvGen::OpLabel, {qe});
                                    },
                                    [&]() {
                                        b.for_loop(var_q, b.c_i32(0), cond_q_lt_len, step_q, [&]() {
                                            write_out(b.op(SpvGen::OpLoad, b.t_i32(), {var_q}), pinf);
                                        });
                                    });
                            });
                    });
            });
    });

    SpvGen::push_inst(b.code, SpvGen::OpReturn, {});
    SpvGen::push_inst(b.code, SpvGen::OpFunctionEnd, {});
    return b.finish();
}

// =============================================================================
// 3) SGM Cost Aggregation Pass SPIR-V 1.3 Shader
// =============================================================================
std::vector<std::uint32_t> emit_sgm_pass_spv() {
    SpvGen b;
    const auto main_fn = b.id();
    const auto v_wgid = b.make_builtin(26); // WorkgroupId
    const auto v_lid = b.make_builtin(27);  // LocalInvocationId

    // Binding 0: packed uint16_t cost in u32[]; Binding 1: u32 agg[]
    const auto ssbo_cost = b.make_ssbo(0, b.t_u32(), true, 4);
    const auto ssbo_agg = b.make_ssbo(1, b.t_u32(), false, 4);

    // Push constant: { i32 height(0), i32 width(4), i32 disp_count(8), i32 dx(12), i32 dy(16), u32 p1(20), u32 p2(24) }
    const auto pc_var = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8},
        {b.t_i32(), 12}, {b.t_i32(), 16}, {b.t_u32(), 20}, {b.t_u32(), 24}
    });

    const auto s_prev = b.make_shared_array(b.t_u32(), static_cast<std::uint32_t>(kVulkanSgmMaxDisp));
    const auto s_curr = b.make_shared_array(b.t_u32(), static_cast<std::uint32_t>(kVulkanSgmMaxDisp));
    const auto s_red = b.make_shared_array(b.t_u32(), 128);

    b.init_header(128, 1, 1, main_fn, {v_wgid, v_lid}, false);

    const auto p_i32_fn = b.t_ptr(SpvGen::SC_Function, b.t_i32());
    const auto p_u32_fn = b.t_ptr(SpvGen::SC_Function, b.t_u32());

    SpvGen::push_inst(b.code, SpvGen::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvGen::push_inst(b.code, SpvGen::OpLabel, {b.id()});
    const auto var_x0 = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_y0 = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_ok = b.op(SpvGen::OpVariable, b.t_ptr(SpvGen::SC_Function, b.t_bool()), {SpvGen::SC_Function});
    const auto var_d = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_t = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_lmin = b.op(SpvGen::OpVariable, p_u32_fn, {SpvGen::SC_Function});
    const auto var_stride = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});

    const auto s = b.op(SpvGen::OpBitcast, b.t_i32(),
        {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {b.op(SpvGen::OpLoad, b.t_uvec3(), {v_wgid}), 0})});
    const auto tid = b.op(SpvGen::OpBitcast, b.t_i32(),
        {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {b.op(SpvGen::OpLoad, b.t_uvec3(), {v_lid}), 0})});

    const auto height = b.load_pc(pc_var, 0, b.t_i32());
    const auto width = b.load_pc(pc_var, 1, b.t_i32());
    const auto disp_count = b.load_pc(pc_var, 2, b.t_i32());
    const auto dx = b.load_pc(pc_var, 3, b.t_i32());
    const auto dy = b.load_pc(pc_var, 4, b.t_i32());
    const auto p1 = b.load_pc(pc_var, 5, b.t_u32());
    const auto p2 = b.load_pc(pc_var, 6, b.t_u32());

    const auto wm1 = b.op(SpvGen::OpISub, b.t_i32(), {width, b.c_i32(1)});
    const auto hm1 = b.op(SpvGen::OpISub, b.t_i32(), {height, b.c_i32(1)});
    const auto dx_pos = b.op(SpvGen::OpSGreaterThan, b.t_bool(), {dx, b.c_i32(0)});
    const auto dy_pos = b.op(SpvGen::OpSGreaterThan, b.t_bool(), {dy, b.c_i32(0)});

    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_x0, b.c_i32(0)});
    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_y0, b.c_i32(0)});
    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ok, b.c_b(true)});

    const auto dy_zero = b.op(SpvGen::OpIEqual, b.t_bool(), {dy, b.c_i32(0)});
    const auto dx_zero = b.op(SpvGen::OpIEqual, b.t_bool(), {dx, b.c_i32(0)});

    b.if_else_block(dy_zero,
        [&]() {
            const auto ok = b.op(SpvGen::OpSLessThan, b.t_bool(), {s, height});
            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ok, ok});
            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_y0, s});
            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_x0, b.op(SpvGen::OpSelect, b.t_i32(), {dx_pos, b.c_i32(0), wm1})});
        },
        [&]() {
            b.if_else_block(dx_zero,
                [&]() {
                    const auto ok = b.op(SpvGen::OpSLessThan, b.t_bool(), {s, width});
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ok, ok});
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_x0, s});
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_y0, b.op(SpvGen::OpSelect, b.t_i32(), {dy_pos, b.c_i32(0), hm1})});
                },
                [&]() {
                    const auto tot_diag = b.op(SpvGen::OpISub, b.t_i32(),
                        {b.op(SpvGen::OpIAdd, b.t_i32(), {width, height}), b.c_i32(1)});
                    const auto ok = b.op(SpvGen::OpSLessThan, b.t_bool(), {s, tot_diag});
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ok, ok});
                    const auto s_lt_w = b.op(SpvGen::OpSLessThan, b.t_bool(), {s, width});
                    b.if_else_block(s_lt_w,
                        [&]() {
                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_x0, s});
                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_y0, b.op(SpvGen::OpSelect, b.t_i32(), {dy_pos, b.c_i32(0), hm1})});
                        },
                        [&]() {
                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_x0, b.op(SpvGen::OpSelect, b.t_i32(), {dx_pos, b.c_i32(0), wm1})});
                            const auto y_base = b.op(SpvGen::OpSelect, b.t_i32(), {dy_pos, b.c_i32(1), b.c_i32(0)});
                            const auto y_off = b.op(SpvGen::OpISub, b.t_i32(), {s, width});
                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_y0, b.op(SpvGen::OpIAdd, b.t_i32(), {y_base, y_off})});
                        });
                });
        });

    auto load_cost = [&](std::uint32_t cidx) -> std::uint32_t {
        const auto uidx = b.op(SpvGen::OpBitcast, b.t_u32(), {cidx});
        const auto widx = b.op(SpvGen::OpShiftRightLogical, b.t_u32(), {uidx, b.c_u32(1)});
        const auto word = b.load_ssbo(ssbo_cost, b.t_u32(), widx);
        const auto half_sel = b.op(SpvGen::OpBitwiseAnd, b.t_u32(), {uidx, b.c_u32(1)});
        const auto shift = b.op(SpvGen::OpShiftLeftLogical, b.t_u32(), {half_sel, b.c_u32(4)});
        return b.op(SpvGen::OpBitwiseAnd, b.t_u32(),
            {b.op(SpvGen::OpShiftRightLogical, b.t_u32(), {word, shift}), b.c_u32(0xFFFFu)});
    };

    const auto ok_val = b.op(SpvGen::OpLoad, b.t_bool(), {var_ok});
    b.if_block(ok_val, [&]() {
        const auto x0 = b.op(SpvGen::OpLoad, b.t_i32(), {var_x0});
        const auto y0 = b.op(SpvGen::OpLoad, b.t_i32(), {var_y0});
        const auto dx_neg = b.op(SpvGen::OpSLessThan, b.t_bool(), {dx, b.c_i32(0)});
        const auto dy_neg = b.op(SpvGen::OpSLessThan, b.t_bool(), {dy, b.c_i32(0)});
        const auto sx = b.op(SpvGen::OpSelect, b.t_i32(),
            {dx_pos, b.op(SpvGen::OpISub, b.t_i32(), {wm1, x0}),
             b.op(SpvGen::OpSelect, b.t_i32(), {dx_neg, x0, width})});
        const auto sy = b.op(SpvGen::OpSelect, b.t_i32(),
            {dy_pos, b.op(SpvGen::OpISub, b.t_i32(), {hm1, y0}),
             b.op(SpvGen::OpSelect, b.t_i32(), {dy_neg, y0, height})});
        const auto smin_xy = b.ext_op(b.t_i32(), SpvGen::ExtSMin, {sx, sy});
        const auto span_d = b.op(SpvGen::OpSelect, b.t_i32(),
            {dx_zero, sy, b.op(SpvGen::OpSelect, b.t_i32(), {dy_zero, sx, smin_xy})});
        const auto len = b.op(SpvGen::OpIAdd, b.t_i32(), {b.c_i32(1), span_d});

        const auto off0 = b.op(SpvGen::OpIMul, b.t_i32(),
            {b.op(SpvGen::OpIAdd, b.t_i32(), {b.op(SpvGen::OpIMul, b.t_i32(), {y0, width}), x0}), disp_count});

        auto cond_d = [&]() {
            return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_d}), disp_count});
        };
        auto step_d = [&]() {
            const auto dv = b.op(SpvGen::OpLoad, b.t_i32(), {var_d});
            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_d, b.op(SpvGen::OpIAdd, b.t_i32(), {dv, b.c_i32(128)})});
        };

        // Init t = 0
        b.for_loop(var_d, tid, cond_d, step_d, [&]() {
            const auto d = b.op(SpvGen::OpLoad, b.t_i32(), {var_d});
            const auto idx = b.op(SpvGen::OpIAdd, b.t_i32(), {off0, d});
            const auto c = load_cost(idx);
            b.store_wg(s_prev, b.t_u32(), d, c);
            const auto old_a = b.load_ssbo(ssbo_agg, b.t_u32(), idx);
            b.store_ssbo(ssbo_agg, b.t_u32(), idx, b.op(SpvGen::OpIAdd, b.t_u32(), {old_a, c}));
        });
        b.barrier_wg();

        // DP steps t = 1 .. len - 1
        b.for_loop(var_t, b.c_i32(1),
            [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_t}), len}); },
            [&]() {
                const auto tv = b.op(SpvGen::OpLoad, b.t_i32(), {var_t});
                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_t, b.op(SpvGen::OpIAdd, b.t_i32(), {tv, b.c_i32(1)})});
            },
            [&]() {
                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_lmin, b.c_u32(0xFFFFu)});
                b.for_loop(var_d, tid, cond_d, step_d, [&]() {
                    const auto d = b.op(SpvGen::OpLoad, b.t_i32(), {var_d});
                    const auto pv = b.load_wg(s_prev, b.t_u32(), d);
                    const auto old_m = b.op(SpvGen::OpLoad, b.t_u32(), {var_lmin});
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_lmin, b.ext_op(b.t_u32(), SpvGen::ExtUMin, {old_m, pv})});
                });
                b.store_wg(s_red, b.t_u32(), tid, b.op(SpvGen::OpLoad, b.t_u32(), {var_lmin}));
                b.barrier_wg();

                b.for_loop(var_stride, b.c_i32(64),
                    [&]() { return b.op(SpvGen::OpSGreaterThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_stride}), b.c_i32(0)}); },
                    [&]() {
                        const auto sv = b.op(SpvGen::OpLoad, b.t_i32(), {var_stride});
                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_stride, b.op(SpvGen::OpShiftRightArithmetic, b.t_i32(), {sv, b.c_i32(1)})});
                    },
                    [&]() {
                        const auto sv = b.op(SpvGen::OpLoad, b.t_i32(), {var_stride});
                        const auto active = b.op(SpvGen::OpSLessThan, b.t_bool(), {tid, sv});
                        b.if_block(active, [&]() {
                            const auto a = b.load_wg(s_red, b.t_u32(), tid);
                            const auto other = b.load_wg(s_red, b.t_u32(), b.op(SpvGen::OpIAdd, b.t_i32(), {tid, sv}));
                            b.store_wg(s_red, b.t_u32(), tid, b.ext_op(b.t_u32(), SpvGen::ExtUMin, {a, other}));
                        });
                        b.barrier_wg();
                    });

                const auto m_prev = b.load_wg(s_red, b.t_u32(), b.c_i32(0));
                const auto p2_base = b.ext_op(b.t_u32(), SpvGen::ExtUMin,
                    {b.op(SpvGen::OpIAdd, b.t_u32(), {m_prev, p2}), b.c_u32(0xFFFFu)});
                const auto tv = b.op(SpvGen::OpLoad, b.t_i32(), {var_t});
                const auto x = b.op(SpvGen::OpIAdd, b.t_i32(), {x0, b.op(SpvGen::OpIMul, b.t_i32(), {tv, dx})});
                const auto y = b.op(SpvGen::OpIAdd, b.t_i32(), {y0, b.op(SpvGen::OpIMul, b.t_i32(), {tv, dy})});
                const auto off = b.op(SpvGen::OpIMul, b.t_i32(),
                    {b.op(SpvGen::OpIAdd, b.t_i32(), {b.op(SpvGen::OpIMul, b.t_i32(), {y, width}), x}), disp_count});

                b.for_loop(var_d, tid, cond_d, step_d, [&]() {
                    const auto d = b.op(SpvGen::OpLoad, b.t_i32(), {var_d});
                    const auto c0 = b.load_wg(s_prev, b.t_u32(), d);
                    const auto dm1 = b.op(SpvGen::OpISub, b.t_i32(), {d, b.c_i32(1)});
                    const auto dp1 = b.op(SpvGen::OpIAdd, b.t_i32(), {d, b.c_i32(1)});
                    const auto has_l = b.op(SpvGen::OpSGreaterThan, b.t_bool(), {d, b.c_i32(0)});
                    const auto has_r = b.op(SpvGen::OpSLessThan, b.t_bool(), {dp1, disp_count});
                    const auto safe_l = b.op(SpvGen::OpSelect, b.t_i32(), {has_l, dm1, b.c_i32(0)});
                    const auto safe_r = b.op(SpvGen::OpSelect, b.t_i32(), {has_r, dp1, b.c_i32(0)});
                    const auto cl_raw = b.ext_op(b.t_u32(), SpvGen::ExtUMin,
                        {b.op(SpvGen::OpIAdd, b.t_u32(), {b.load_wg(s_prev, b.t_u32(), safe_l), p1}), b.c_u32(0xFFFFu)});
                    const auto cr_raw = b.ext_op(b.t_u32(), SpvGen::ExtUMin,
                        {b.op(SpvGen::OpIAdd, b.t_u32(), {b.load_wg(s_prev, b.t_u32(), safe_r), p1}), b.c_u32(0xFFFFu)});
                    const auto cl = b.op(SpvGen::OpSelect, b.t_u32(), {has_l, cl_raw, b.c_u32(0xFFFFu)});
                    const auto cr = b.op(SpvGen::OpSelect, b.t_u32(), {has_r, cr_raw, b.c_u32(0xFFFFu)});
                    const auto m0 = b.ext_op(b.t_u32(), SpvGen::ExtUMin, {c0, p2_base});
                    const auto m1 = b.ext_op(b.t_u32(), SpvGen::ExtUMin, {cl, cr});
                    const auto m_step = b.ext_op(b.t_u32(), SpvGen::ExtUMin, {m0, m1});
                    const auto idx = b.op(SpvGen::OpIAdd, b.t_i32(), {off, d});
                    const auto val = b.ext_op(b.t_u32(), SpvGen::ExtUMin,
                        {b.op(SpvGen::OpIAdd, b.t_u32(),
                            {load_cost(idx), b.op(SpvGen::OpISub, b.t_u32(), {m_step, m_prev})}),
                         b.c_u32(0xFFFFu)});
                    b.store_wg(s_curr, b.t_u32(), d, val);
                    const auto old_a = b.load_ssbo(ssbo_agg, b.t_u32(), idx);
                    b.store_ssbo(ssbo_agg, b.t_u32(), idx, b.op(SpvGen::OpIAdd, b.t_u32(), {old_a, val}));
                });
                b.barrier_wg();

                b.for_loop(var_d, tid, cond_d, step_d, [&]() {
                    const auto d = b.op(SpvGen::OpLoad, b.t_i32(), {var_d});
                    b.store_wg(s_prev, b.t_u32(), d, b.load_wg(s_curr, b.t_u32(), d));
                });
                b.barrier_wg();
            });
    });

    SpvGen::push_inst(b.code, SpvGen::OpReturn, {});
    SpvGen::push_inst(b.code, SpvGen::OpFunctionEnd, {});
    return b.finish();
}

// =============================================================================
// 4) Tiled Shared-Memory k-NN (L2/L2^2 f32 + OpBitCount Hamming u8) SPIR-V 1.3
// =============================================================================
std::vector<std::uint32_t> emit_tiled_knn_spv(KnnMetric metric, std::uint32_t k, bool aligned4) {
    const bool is_hamming = (metric == KnnMetric::hamming);

    SpvGen b;
    const auto main_fn = b.id();
    const auto v_wgid = b.make_builtin(26);
    const auto v_lid = b.make_builtin(27);

    const auto dty = is_hamming ? b.t_u32() : b.t_f32();
    const auto in_ty = is_hamming ? b.t_u32() : b.t_f32();

    const auto ssbo_q = b.make_ssbo(0, in_ty, true, 4);
    const auto ssbo_db = b.make_ssbo(1, in_ty, true, 4);
    const auto ssbo_idx = b.make_ssbo(2, b.t_i32(), false, 4);
    const auto ssbo_dist = b.make_ssbo(3, dty, false, 4);

    // Push constant: { i32 n_queries(0), i32 n_db(4), i32 dim(8) }
    const auto pc_var = b.make_pc({{b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}});

    const auto s_tile = b.make_shared_array(dty, 256); // 16x16
    const auto s_q = b.make_shared_array(in_ty, is_hamming ? 128u : 512u);
    const auto s_d = b.make_shared_array(in_ty, is_hamming ? 128u : 512u);

    b.init_header(16, 16, 1, main_fn, {v_wgid, v_lid}, false);

    const auto p_i32_fn = b.t_ptr(SpvGen::SC_Function, b.t_i32());
    const auto p_dty_fn = b.t_ptr(SpvGen::SC_Function, dty);
    const auto p_bool_fn = b.t_ptr(SpvGen::SC_Function, b.t_bool());
    const auto arr_d_ty = b.t_array(dty, b.c_u32(k));
    const auto arr_i_ty = b.t_array(b.t_i32(), b.c_u32(k));
    const auto p_arr_d_fn = b.t_ptr(SpvGen::SC_Function, arr_d_ty);
    const auto p_arr_i_fn = b.t_ptr(SpvGen::SC_Function, arr_i_ty);

    SpvGen::push_inst(b.code, SpvGen::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvGen::push_inst(b.code, SpvGen::OpLabel, {b.id()});
    const auto best_d = b.op(SpvGen::OpVariable, p_arr_d_fn, {SpvGen::SC_Function});
    const auto best_i = b.op(SpvGen::OpVariable, p_arr_i_fn, {SpvGen::SC_Function});
    const auto var_count = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_db_base = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_d_base = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_c = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_j = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_pos = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});
    const auto var_acc = b.op(SpvGen::OpVariable, p_dty_fn, {SpvGen::SC_Function});
    const auto var_tmp = b.op(SpvGen::OpVariable, p_dty_fn, {SpvGen::SC_Function});
    const auto var_ins = b.op(SpvGen::OpVariable, p_bool_fn, {SpvGen::SC_Function});
    const auto var_brk = b.op(SpvGen::OpVariable, p_bool_fn, {SpvGen::SC_Function});
    const auto var_word = b.op(SpvGen::OpVariable, b.t_ptr(SpvGen::SC_Function, b.t_u32()), {SpvGen::SC_Function});
    const auto var_b = b.op(SpvGen::OpVariable, p_i32_fn, {SpvGen::SC_Function});

    const auto wgid_x = b.op(SpvGen::OpBitcast, b.t_i32(),
        {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {b.op(SpvGen::OpLoad, b.t_uvec3(), {v_wgid}), 0})});
    const auto lid_vec = b.op(SpvGen::OpLoad, b.t_uvec3(), {v_lid});
    const auto tx = b.op(SpvGen::OpBitcast, b.t_i32(), {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {lid_vec, 0})});
    const auto ty = b.op(SpvGen::OpBitcast, b.t_i32(), {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {lid_vec, 1})});

    const auto n_queries = b.load_pc(pc_var, 0, b.t_i32());
    const auto n_db = b.load_pc(pc_var, 1, b.t_i32());
    const auto dim = b.load_pc(pc_var, 2, b.t_i32());
    const auto k_i32 = b.c_i32(static_cast<std::int32_t>(k));

    const auto q_idx = b.op(SpvGen::OpIAdd, b.t_i32(), {b.op(SpvGen::OpIMul, b.t_i32(), {wgid_x, b.c_i32(16)}), ty});
    const auto is_tx0 = b.op(SpvGen::OpIEqual, b.t_bool(), {tx, b.c_i32(0)});
    const auto q_valid = b.op(SpvGen::OpSLessThan, b.t_bool(), {q_idx, n_queries});
    const auto is_leader = b.op(SpvGen::OpLogicalAnd, b.t_bool(), {is_tx0, q_valid});

    auto load_bd = [&](std::uint32_t idx) {
        return b.op(SpvGen::OpLoad, dty, {b.op(SpvGen::OpAccessChain, p_dty_fn, {best_d, idx})});
    };
    auto store_bd = [&](std::uint32_t idx, std::uint32_t val) {
        SpvGen::push_inst(b.code, SpvGen::OpStore, {b.op(SpvGen::OpAccessChain, p_dty_fn, {best_d, idx}), val});
    };
    auto load_bi = [&](std::uint32_t idx) {
        return b.op(SpvGen::OpLoad, b.t_i32(), {b.op(SpvGen::OpAccessChain, p_i32_fn, {best_i, idx})});
    };
    auto store_bi = [&](std::uint32_t idx, std::uint32_t val) {
        SpvGen::push_inst(b.code, SpvGen::OpStore, {b.op(SpvGen::OpAccessChain, p_i32_fn, {best_i, idx}), val});
    };

    const auto d_init = is_hamming ? b.c_u32(0xFFFFFFFFu) : b.c_f32(std::numeric_limits<float>::infinity());
    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_count, b.c_i32(0)});
    b.if_block(is_leader, [&]() {
        b.for_loop(var_c, b.c_i32(0),
            [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_c}), k_i32}); },
            [&]() {
                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_c, b.op(SpvGen::OpIAdd, b.t_i32(), {cv, b.c_i32(1)})});
            },
            [&]() {
                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                store_bd(cv, d_init);
                store_bi(cv, b.c_i32(-1));
            });
    });

    auto is_better = [&](std::uint32_t d, std::uint32_t idx, std::uint32_t bd, std::uint32_t bi) {
        const auto d_lt = is_hamming
            ? b.op(SpvGen::OpULessThan, b.t_bool(), {d, bd})
            : b.op(SpvGen::OpFOrdLessThan, b.t_bool(), {d, bd});
        const auto d_eq = is_hamming
            ? b.op(SpvGen::OpIEqual, b.t_bool(), {d, bd})
            : b.op(SpvGen::OpFOrdEqual, b.t_bool(), {d, bd});
        const auto i_lt = b.op(SpvGen::OpSLessThan, b.t_bool(), {idx, bi});
        return b.op(SpvGen::OpLogicalOr, b.t_bool(),
            {d_lt, b.op(SpvGen::OpLogicalAnd, b.t_bool(), {d_eq, i_lt})});
    };

    b.for_loop(var_db_base, b.c_i32(0),
        [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_db_base}), n_db}); },
        [&]() {
            const auto db = b.op(SpvGen::OpLoad, b.t_i32(), {var_db_base});
            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_db_base, b.op(SpvGen::OpIAdd, b.t_i32(), {db, b.c_i32(16)})});
        },
        [&]() {
            const auto db_base = b.op(SpvGen::OpLoad, b.t_i32(), {var_db_base});
            const auto rem_db = b.op(SpvGen::OpISub, b.t_i32(), {n_db, db_base});
            const auto bd = b.ext_op(b.t_i32(), SpvGen::ExtSMin, {rem_db, b.c_i32(16)});
            const auto db_row = b.op(SpvGen::OpIAdd, b.t_i32(), {db_base, ty});
            const auto db_valid = b.op(SpvGen::OpSLessThan, b.t_bool(), {db_row, n_db});

            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_acc, is_hamming ? b.c_u32(0) : b.c_f32(0.0f)});

            b.for_loop(var_d_base, b.c_i32(0),
                [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_d_base}), dim}); },
                [&]() {
                    const auto d0 = b.op(SpvGen::OpLoad, b.t_i32(), {var_d_base});
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_d_base, b.op(SpvGen::OpIAdd, b.t_i32(), {d0, b.c_i32(32)})});
                },
                [&]() {
                    const auto d_base = b.op(SpvGen::OpLoad, b.t_i32(), {var_d_base});
                    const auto remain = b.op(SpvGen::OpISub, b.t_i32(), {dim, d_base});
                    if (is_hamming) {
                        const auto words_rem = b.op(SpvGen::OpShiftRightArithmetic, b.t_i32(),
                            {b.op(SpvGen::OpIAdd, b.t_i32(), {remain, b.c_i32(3)}), b.c_i32(2)});
                        const auto words = b.ext_op(b.t_i32(), SpvGen::ExtSMin, {words_rem, b.c_i32(8)});
                        const auto do_load = b.op(SpvGen::OpSLessThan, b.t_bool(), {tx, words});

                        auto read_pack4 = [&](std::uint32_t ssbo, std::uint32_t row_ok, std::uint32_t row, std::uint32_t byte_off) {
                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_word, b.c_u32(0)});
                            b.if_block(row_ok, [&]() {
                                if (aligned4) {
                                    const auto b_idx = b.op(SpvGen::OpIAdd, b.t_i32(),
                                        {b.op(SpvGen::OpIMul, b.t_i32(), {row, dim}), byte_off});
                                    const auto w_idx = b.op(SpvGen::OpShiftRightArithmetic, b.t_i32(), {b_idx, b.c_i32(2)});
                                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_word, b.load_ssbo(ssbo, b.t_u32(), w_idx)});
                                } else {
                                    const auto row_base = b.op(SpvGen::OpIAdd, b.t_i32(),
                                        {b.op(SpvGen::OpIMul, b.t_i32(), {row, dim}), byte_off});
                                    b.for_loop(var_b, b.c_i32(0),
                                        [&]() {
                                            const auto bv = b.op(SpvGen::OpLoad, b.t_i32(), {var_b});
                                            const auto in4 = b.op(SpvGen::OpSLessThan, b.t_bool(), {bv, b.c_i32(4)});
                                            const auto indim = b.op(SpvGen::OpSLessThan, b.t_bool(),
                                                {b.op(SpvGen::OpIAdd, b.t_i32(), {byte_off, bv}), dim});
                                            return b.op(SpvGen::OpLogicalAnd, b.t_bool(), {in4, indim});
                                        },
                                        [&]() {
                                            const auto bv = b.op(SpvGen::OpLoad, b.t_i32(), {var_b});
                                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_b, b.op(SpvGen::OpIAdd, b.t_i32(), {bv, b.c_i32(1)})});
                                        },
                                        [&]() {
                                            const auto bv = b.op(SpvGen::OpLoad, b.t_i32(), {var_b});
                                            const auto bidx = b.op(SpvGen::OpBitcast, b.t_u32(),
                                                {b.op(SpvGen::OpIAdd, b.t_i32(), {row_base, bv})});
                                            const auto widx = b.op(SpvGen::OpShiftRightLogical, b.t_u32(), {bidx, b.c_u32(2)});
                                            const auto w = b.load_ssbo(ssbo, b.t_u32(), widx);
                                            const auto lane = b.op(SpvGen::OpBitwiseAnd, b.t_u32(), {bidx, b.c_u32(3)});
                                            const auto sh_r = b.op(SpvGen::OpShiftLeftLogical, b.t_u32(), {lane, b.c_u32(3)});
                                            const auto byte_v = b.op(SpvGen::OpBitwiseAnd, b.t_u32(),
                                                {b.op(SpvGen::OpShiftRightLogical, b.t_u32(), {w, sh_r}), b.c_u32(0xFFu)});
                                            const auto sh_l = b.op(SpvGen::OpShiftLeftLogical, b.t_u32(),
                                                {b.op(SpvGen::OpBitcast, b.t_u32(), {bv}), b.c_u32(3)});
                                            const auto old_w = b.op(SpvGen::OpLoad, b.t_u32(), {var_word});
                                            SpvGen::push_inst(b.code, SpvGen::OpStore,
                                                {var_word, b.op(SpvGen::OpBitwiseOr, b.t_u32(),
                                                    {old_w, b.op(SpvGen::OpShiftLeftLogical, b.t_u32(), {byte_v, sh_l})})});
                                        });
                                }
                            });
                            return b.op(SpvGen::OpLoad, b.t_u32(), {var_word});
                        };

                        b.if_block(do_load, [&]() {
                            const auto byte_off = b.op(SpvGen::OpIAdd, b.t_i32(),
                                {d_base, b.op(SpvGen::OpShiftLeftLogical, b.t_i32(), {tx, b.c_i32(2)})});
                            const auto wg_idx = b.op(SpvGen::OpIAdd, b.t_i32(),
                                {b.op(SpvGen::OpIMul, b.t_i32(), {ty, b.c_i32(8)}), tx});
                            const auto qw = read_pack4(ssbo_q, q_valid, q_idx, byte_off);
                            b.store_wg(s_q, b.t_u32(), wg_idx, qw);
                            const auto dw = read_pack4(ssbo_db, db_valid, db_row, byte_off);
                            b.store_wg(s_d, b.t_u32(), wg_idx, dw);
                        });
                        b.barrier_wg();

                        b.for_loop(var_c, b.c_i32(0),
                            [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_c}), words}); },
                            [&]() {
                                const auto wv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_c, b.op(SpvGen::OpIAdd, b.t_i32(), {wv, b.c_i32(1)})});
                            },
                            [&]() {
                                const auto wv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                                const auto qv = b.load_wg(s_q, b.t_u32(), b.op(SpvGen::OpIAdd, b.t_i32(),
                                    {b.op(SpvGen::OpIMul, b.t_i32(), {ty, b.c_i32(8)}), wv}));
                                const auto dv = b.load_wg(s_d, b.t_u32(), b.op(SpvGen::OpIAdd, b.t_i32(),
                                    {b.op(SpvGen::OpIMul, b.t_i32(), {tx, b.c_i32(8)}), wv}));
                                const auto xr = b.op(SpvGen::OpBitwiseXor, b.t_u32(), {qv, dv});
                                const auto bc = b.op(SpvGen::OpBitCount, b.t_u32(), {xr});
                                const auto old_a = b.op(SpvGen::OpLoad, b.t_u32(), {var_acc});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_acc, b.op(SpvGen::OpIAdd, b.t_u32(), {old_a, bc})});
                            });
                        b.barrier_wg();
                    } else {
                        const auto chunk = b.ext_op(b.t_i32(), SpvGen::ExtSMin, {remain, b.c_i32(32)});
                        b.for_loop(var_c, tx,
                            [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_c}), chunk}); },
                            [&]() {
                                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_c, b.op(SpvGen::OpIAdd, b.t_i32(), {cv, b.c_i32(16)})});
                            },
                            [&]() {
                                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                                const auto wg_idx = b.op(SpvGen::OpIAdd, b.t_i32(),
                                    {b.op(SpvGen::OpIMul, b.t_i32(), {ty, b.c_i32(32)}), cv});
                                const auto d_off = b.op(SpvGen::OpIAdd, b.t_i32(), {d_base, cv});

                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_tmp, b.c_f32(0.0f)});
                                b.if_block(q_valid, [&]() {
                                    const auto qidx = b.op(SpvGen::OpIAdd, b.t_i32(),
                                        {b.op(SpvGen::OpIMul, b.t_i32(), {q_idx, dim}), d_off});
                                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_tmp, b.load_ssbo(ssbo_q, b.t_f32(), qidx)});
                                });
                                b.store_wg(s_q, b.t_f32(), wg_idx, b.op(SpvGen::OpLoad, b.t_f32(), {var_tmp}));

                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_tmp, b.c_f32(0.0f)});
                                b.if_block(db_valid, [&]() {
                                    const auto dbidx = b.op(SpvGen::OpIAdd, b.t_i32(),
                                        {b.op(SpvGen::OpIMul, b.t_i32(), {db_row, dim}), d_off});
                                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_tmp, b.load_ssbo(ssbo_db, b.t_f32(), dbidx)});
                                });
                                b.store_wg(s_d, b.t_f32(), wg_idx, b.op(SpvGen::OpLoad, b.t_f32(), {var_tmp}));
                            });
                        b.barrier_wg();

                        b.for_loop(var_c, b.c_i32(0),
                            [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_c}), chunk}); },
                            [&]() {
                                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_c, b.op(SpvGen::OpIAdd, b.t_i32(), {cv, b.c_i32(1)})});
                            },
                            [&]() {
                                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                                const auto qv = b.load_wg(s_q, b.t_f32(), b.op(SpvGen::OpIAdd, b.t_i32(),
                                    {b.op(SpvGen::OpIMul, b.t_i32(), {ty, b.c_i32(32)}), cv}));
                                const auto dv = b.load_wg(s_d, b.t_f32(), b.op(SpvGen::OpIAdd, b.t_i32(),
                                    {b.op(SpvGen::OpIMul, b.t_i32(), {tx, b.c_i32(32)}), cv}));
                                const auto diff = b.op(SpvGen::OpFSub, b.t_f32(), {qv, dv});
                                const auto d2 = b.op(SpvGen::OpFMul, b.t_f32(), {diff, diff});
                                const auto old_a = b.op(SpvGen::OpLoad, b.t_f32(), {var_acc});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_acc, b.op(SpvGen::OpFAdd, b.t_f32(), {old_a, d2})});
                            });
                        b.barrier_wg();
                    }
                });

            const auto tile_idx = b.op(SpvGen::OpIAdd, b.t_i32(),
                {b.op(SpvGen::OpIMul, b.t_i32(), {ty, b.c_i32(16)}), tx});
            b.store_wg(s_tile, dty, tile_idx, b.op(SpvGen::OpLoad, dty, {var_acc}));
            b.barrier_wg();

            b.if_block(is_leader, [&]() {
                b.for_loop(var_j, b.c_i32(0),
                    [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_j}), bd}); },
                    [&]() {
                        const auto jv = b.op(SpvGen::OpLoad, b.t_i32(), {var_j});
                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_j, b.op(SpvGen::OpIAdd, b.t_i32(), {jv, b.c_i32(1)})});
                    },
                    [&]() {
                        const auto jv = b.op(SpvGen::OpLoad, b.t_i32(), {var_j});
                        const auto d = b.load_wg(s_tile, dty, b.op(SpvGen::OpIAdd, b.t_i32(),
                            {b.op(SpvGen::OpIMul, b.t_i32(), {ty, b.c_i32(16)}), jv}));
                        const auto cand_idx = b.op(SpvGen::OpIAdd, b.t_i32(), {db_base, jv});
                        const auto cnt = b.op(SpvGen::OpLoad, b.t_i32(), {var_count});
                        const auto has_room = b.op(SpvGen::OpSLessThan, b.t_bool(), {cnt, k_i32});

                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ins, b.c_b(false)});
                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_pos, b.c_i32(0)});
                        b.if_else_block(has_room,
                            [&]() {
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_pos, cnt});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_count, b.op(SpvGen::OpIAdd, b.t_i32(), {cnt, b.c_i32(1)})});
                                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ins, b.c_b(true)});
                            },
                            [&]() {
                                const auto km1 = b.c_i32(static_cast<std::int32_t>(k) - 1);
                                const auto better = is_better(d, cand_idx, load_bd(km1), load_bi(km1));
                                b.if_block(better, [&]() {
                                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_pos, km1});
                                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_ins, b.c_b(true)});
                                });
                            });

                        const auto do_ins = b.op(SpvGen::OpLoad, b.t_bool(), {var_ins});
                        b.if_block(do_ins, [&]() {
                            b.for_loop(var_brk, b.c_b(false),
                                [&]() {
                                    const auto not_brk = b.op(SpvGen::OpLogicalNot, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_bool(), {var_brk})});
                                    const auto pos_gt0 = b.op(SpvGen::OpSGreaterThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_pos}), b.c_i32(0)});
                                    return b.op(SpvGen::OpLogicalAnd, b.t_bool(), {not_brk, pos_gt0});
                                },
                                [&]() {},
                                [&]() {
                                    const auto pv = b.op(SpvGen::OpLoad, b.t_i32(), {var_pos});
                                    const auto pm1 = b.op(SpvGen::OpISub, b.t_i32(), {pv, b.c_i32(1)});
                                    const auto pd = load_bd(pm1);
                                    const auto pi = load_bi(pm1);
                                    const auto better = is_better(d, cand_idx, pd, pi);
                                    b.if_else_block(better,
                                        [&]() {
                                            store_bd(pv, pd);
                                            store_bi(pv, pi);
                                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_pos, pm1});
                                        },
                                        [&]() {
                                            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_brk, b.c_b(true)});
                                        });
                                });
                            const auto final_pos = b.op(SpvGen::OpLoad, b.t_i32(), {var_pos});
                            store_bd(final_pos, d);
                            store_bi(final_pos, cand_idx);
                        });
                    });
            });
            b.barrier_wg();
        });

    b.if_block(is_leader, [&]() {
        const auto out_off = b.op(SpvGen::OpIMul, b.t_i32(), {q_idx, k_i32});
        b.for_loop(var_c, b.c_i32(0),
            [&]() { return b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpLoad, b.t_i32(), {var_c}), k_i32}); },
            [&]() {
                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                SpvGen::push_inst(b.code, SpvGen::OpStore, {var_c, b.op(SpvGen::OpIAdd, b.t_i32(), {cv, b.c_i32(1)})});
            },
            [&]() {
                const auto cv = b.op(SpvGen::OpLoad, b.t_i32(), {var_c});
                const auto oidx = b.op(SpvGen::OpIAdd, b.t_i32(), {out_off, cv});
                b.store_ssbo(ssbo_idx, b.t_i32(), oidx, load_bi(cv));
                b.store_ssbo(ssbo_dist, dty, oidx, load_bd(cv));
            });
    });

    SpvGen::push_inst(b.code, SpvGen::OpReturn, {});
    SpvGen::push_inst(b.code, SpvGen::OpFunctionEnd, {});
    return b.finish();
}

// =============================================================================
// 5) 2D Poisson GMG Prolongation & Red-Black Gauss-Seidel SPIR-V 1.3 Shaders
// =============================================================================
std::vector<std::uint32_t> emit_gmg_prolong_spv(bool use_f64) {
    SpvGen b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto fty = use_f64 ? b.t_f64() : b.t_f32();
    const std::uint32_t fstride = use_f64 ? 8u : 4u;

    const auto ssbo_u = b.make_ssbo(0, fty, false, fstride);
    const auto ssbo_uc = b.make_ssbo(1, fty, true, fstride);

    // Push constant: { i32 h(0), i32 w(4), i32 hc(8), i32 wc(12), i32 dirichlet_bc(16) }
    const auto pc_var = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, use_f64);

    const auto p_fty_fn = b.t_ptr(SpvGen::SC_Function, fty);
    auto c_flt = [&](double v) { return use_f64 ? b.c_f64(v) : b.c_f32(static_cast<float>(v)); };

    SpvGen::push_inst(b.code, SpvGen::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvGen::push_inst(b.code, SpvGen::OpLabel, {b.id()});
    const auto var_tmp = b.op(SpvGen::OpVariable, p_fty_fn, {SpvGen::SC_Function});
    const auto var_corr = b.op(SpvGen::OpVariable, p_fty_fn, {SpvGen::SC_Function});

    const auto idx = b.op(SpvGen::OpBitcast, b.t_i32(),
        {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {b.op(SpvGen::OpLoad, b.t_uvec3(), {v_gid}), 0})});
    const auto h = b.load_pc(pc_var, 0, b.t_i32());
    const auto w = b.load_pc(pc_var, 1, b.t_i32());
    const auto hc = b.load_pc(pc_var, 2, b.t_i32());
    const auto wc = b.load_pc(pc_var, 3, b.t_i32());
    const auto dbc = b.load_pc(pc_var, 4, b.t_i32());

    const auto valid = b.op(SpvGen::OpSLessThan, b.t_bool(), {idx, b.op(SpvGen::OpIMul, b.t_i32(), {h, w})});
    b.if_block(valid, [&]() {
        const auto row = b.op(SpvGen::OpSDiv, b.t_i32(), {idx, w});
        const auto col = b.op(SpvGen::OpSRem, b.t_i32(), {idx, w});
        const auto r_odd = b.op(SpvGen::OpINotEqual, b.t_bool(),
            {b.op(SpvGen::OpBitwiseAnd, b.t_i32(), {row, b.c_i32(1)}), b.c_i32(0)});
        const auto c_odd = b.op(SpvGen::OpINotEqual, b.t_bool(),
            {b.op(SpvGen::OpBitwiseAnd, b.t_i32(), {col, b.c_i32(1)}), b.c_i32(0)});
        const auto rc0 = b.op(SpvGen::OpISub, b.t_i32(),
            {b.op(SpvGen::OpShiftRightArithmetic, b.t_i32(), {row, b.c_i32(1)}),
             b.op(SpvGen::OpSelect, b.t_i32(), {r_odd, b.c_i32(0), b.c_i32(1)})});
        const auto cc0 = b.op(SpvGen::OpISub, b.t_i32(),
            {b.op(SpvGen::OpShiftRightArithmetic, b.t_i32(), {col, b.c_i32(1)}),
             b.op(SpvGen::OpSelect, b.t_i32(), {c_odd, b.c_i32(0), b.c_i32(1)})});
        const auto is_dbc = b.op(SpvGen::OpINotEqual, b.t_bool(), {dbc, b.c_i32(0)});
        const auto hcm1 = b.op(SpvGen::OpISub, b.t_i32(), {hc, b.c_i32(1)});
        const auto wcm1 = b.op(SpvGen::OpISub, b.t_i32(), {wc, b.c_i32(1)});

        auto sample_c = [&](std::uint32_t rc, std::uint32_t cc) -> std::uint32_t {
            const auto oob_r = b.op(SpvGen::OpLogicalOr, b.t_bool(),
                {b.op(SpvGen::OpSLessThan, b.t_bool(), {rc, b.c_i32(0)}),
                 b.op(SpvGen::OpSGreaterThanEqual, b.t_bool(), {rc, hc})});
            const auto oob_c = b.op(SpvGen::OpLogicalOr, b.t_bool(),
                {b.op(SpvGen::OpSLessThan, b.t_bool(), {cc, b.c_i32(0)}),
                 b.op(SpvGen::OpSGreaterThanEqual, b.t_bool(), {cc, wc})});
            const auto oob = b.op(SpvGen::OpLogicalOr, b.t_bool(), {oob_r, oob_c});
            const auto zero_oob = b.op(SpvGen::OpLogicalAnd, b.t_bool(), {oob, is_dbc});
            const auto rr = b.ext_op(b.t_i32(), SpvGen::ExtSClamp, {rc, b.c_i32(0), hcm1});
            const auto cr = b.ext_op(b.t_i32(), SpvGen::ExtSClamp, {cc, b.c_i32(0), wcm1});
            b.if_else_block(zero_oob,
                [&]() { SpvGen::push_inst(b.code, SpvGen::OpStore, {var_tmp, c_flt(0.0)}); },
                [&]() {
                    const auto cidx = b.op(SpvGen::OpIAdd, b.t_i32(),
                        {b.op(SpvGen::OpIMul, b.t_i32(), {rr, wc}), cr});
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_tmp, b.load_ssbo(ssbo_uc, fty, cidx)});
                });
            return b.op(SpvGen::OpLoad, fty, {var_tmp});
        };

        const auto rc1 = b.op(SpvGen::OpIAdd, b.t_i32(), {rc0, b.c_i32(1)});
        const auto cc1 = b.op(SpvGen::OpIAdd, b.t_i32(), {cc0, b.c_i32(1)});

        b.if_else_block(r_odd,
            [&]() {
                b.if_else_block(c_odd,
                    [&]() {
                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_corr, sample_c(rc0, cc0)});
                    },
                    [&]() {
                        const auto sum = b.op(SpvGen::OpFAdd, fty, {sample_c(rc0, cc0), sample_c(rc0, cc1)});
                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_corr, b.op(SpvGen::OpFMul, fty, {c_flt(0.5), sum})});
                    });
            },
            [&]() {
                b.if_else_block(c_odd,
                    [&]() {
                        const auto sum = b.op(SpvGen::OpFAdd, fty, {sample_c(rc0, cc0), sample_c(rc1, cc0)});
                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_corr, b.op(SpvGen::OpFMul, fty, {c_flt(0.5), sum})});
                    },
                    [&]() {
                        const auto s0 = b.op(SpvGen::OpFAdd, fty, {sample_c(rc0, cc0), sample_c(rc0, cc1)});
                        const auto s1 = b.op(SpvGen::OpFAdd, fty, {sample_c(rc1, cc0), sample_c(rc1, cc1)});
                        const auto sum = b.op(SpvGen::OpFAdd, fty, {s0, s1});
                        SpvGen::push_inst(b.code, SpvGen::OpStore, {var_corr, b.op(SpvGen::OpFMul, fty, {c_flt(0.25), sum})});
                    });
            });

        const auto cur_u = b.load_ssbo(ssbo_u, fty, idx);
        const auto corr = b.op(SpvGen::OpLoad, fty, {var_corr});
        b.store_ssbo(ssbo_u, fty, idx, b.op(SpvGen::OpFAdd, fty, {cur_u, corr}));
    });

    SpvGen::push_inst(b.code, SpvGen::OpReturn, {});
    SpvGen::push_inst(b.code, SpvGen::OpFunctionEnd, {});
    return b.finish();
}

std::vector<std::uint32_t> emit_gmg_rb_sweep_spv(bool use_f64) {
    SpvGen b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto fty = use_f64 ? b.t_f64() : b.t_f32();
    const std::uint32_t fstride = use_f64 ? 8u : 4u;

    const auto ssbo_u = b.make_ssbo(0, fty, false, fstride);
    const auto ssbo_rhs = b.make_ssbo(1, fty, true, fstride);

    // Push constants:
    // { i32 h(0), w(4), dirichlet_bc(8), color(12), [f32/f64] alpha(16), inv_h2(20/24), inv_h2_end_r(24/32), inv_h2_end_c(28/40) }
    const auto pc_var = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12},
        {fty, 16}, {fty, 16u + fstride}, {fty, 16u + 2u * fstride}, {fty, 16u + 3u * fstride}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, use_f64);

    const auto p_fty_fn = b.t_ptr(SpvGen::SC_Function, fty);
    auto c_flt = [&](double v) { return use_f64 ? b.c_f64(v) : b.c_f32(static_cast<float>(v)); };

    SpvGen::push_inst(b.code, SpvGen::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvGen::push_inst(b.code, SpvGen::OpLabel, {b.id()});
    const auto var_nbr = b.op(SpvGen::OpVariable, p_fty_fn, {SpvGen::SC_Function});

    const auto idx = b.op(SpvGen::OpBitcast, b.t_i32(),
        {b.op(SpvGen::OpCompositeExtract, b.t_u32(), {b.op(SpvGen::OpLoad, b.t_uvec3(), {v_gid}), 0})});
    const auto h = b.load_pc(pc_var, 0, b.t_i32());
    const auto w = b.load_pc(pc_var, 1, b.t_i32());
    const auto dbc = b.load_pc(pc_var, 2, b.t_i32());
    const auto color = b.load_pc(pc_var, 3, b.t_i32());
    const auto alpha = b.load_pc(pc_var, 4, fty);
    const auto inv_h2 = b.load_pc(pc_var, 5, fty);
    const auto inv_h2_er = b.load_pc(pc_var, 6, fty);
    const auto inv_h2_ec = b.load_pc(pc_var, 7, fty);

    const auto valid = b.op(SpvGen::OpSLessThan, b.t_bool(), {idx, b.op(SpvGen::OpIMul, b.t_i32(), {h, w})});
    b.if_block(valid, [&]() {
        const auto row = b.op(SpvGen::OpSDiv, b.t_i32(), {idx, w});
        const auto col = b.op(SpvGen::OpSRem, b.t_i32(), {idx, w});
        const auto rc_xor = b.op(SpvGen::OpBitwiseAnd, b.t_i32(),
            {b.op(SpvGen::OpBitwiseXor, b.t_i32(), {row, col}), b.c_i32(1)});
        const auto is_color = b.op(SpvGen::OpIEqual, b.t_bool(), {rc_xor, color});

        b.if_block(is_color, [&]() {
            SpvGen::push_inst(b.code, SpvGen::OpStore, {var_nbr, c_flt(0.0)});
            const auto has_up = b.op(SpvGen::OpSGreaterThan, b.t_bool(), {row, b.c_i32(0)});
            const auto has_dn = b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpIAdd, b.t_i32(), {row, b.c_i32(1)}), h});
            const auto has_lt = b.op(SpvGen::OpSGreaterThan, b.t_bool(), {col, b.c_i32(0)});
            const auto has_rt = b.op(SpvGen::OpSLessThan, b.t_bool(), {b.op(SpvGen::OpIAdd, b.t_i32(), {col, b.c_i32(1)}), w});

            auto accum_nbr = [&](std::uint32_t cond, std::uint32_t nidx) {
                b.if_block(cond, [&]() {
                    const auto old_n = b.op(SpvGen::OpLoad, fty, {var_nbr});
                    const auto v = b.load_ssbo(ssbo_u, fty, nidx);
                    SpvGen::push_inst(b.code, SpvGen::OpStore, {var_nbr, b.op(SpvGen::OpFAdd, fty, {old_n, v})});
                });
            };
            accum_nbr(has_up, b.op(SpvGen::OpISub, b.t_i32(), {idx, w}));
            accum_nbr(has_dn, b.op(SpvGen::OpIAdd, b.t_i32(), {idx, w}));
            accum_nbr(has_lt, b.op(SpvGen::OpISub, b.t_i32(), {idx, b.c_i32(1)}));
            accum_nbr(has_rt, b.op(SpvGen::OpIAdd, b.t_i32(), {idx, b.c_i32(1)}));

            const auto is_dbc = b.op(SpvGen::OpINotEqual, b.t_bool(), {dbc, b.c_i32(0)});
            const auto r_beg = b.op(SpvGen::OpSelect, fty,
                {b.op(SpvGen::OpLogicalOr, b.t_bool(), {has_up, is_dbc}), inv_h2, c_flt(0.0)});
            const auto r_end = b.op(SpvGen::OpSelect, fty,
                {has_dn, inv_h2, b.op(SpvGen::OpSelect, fty, {is_dbc, inv_h2_er, c_flt(0.0)})});
            const auto c_beg = b.op(SpvGen::OpSelect, fty,
                {b.op(SpvGen::OpLogicalOr, b.t_bool(), {has_lt, is_dbc}), inv_h2, c_flt(0.0)});
            const auto c_end = b.op(SpvGen::OpSelect, fty,
                {has_rt, inv_h2, b.op(SpvGen::OpSelect, fty, {is_dbc, inv_h2_ec, c_flt(0.0)})});

            const auto diag0 = b.op(SpvGen::OpFAdd, fty, {alpha, r_beg});
            const auto diag1 = b.op(SpvGen::OpFAdd, fty, {r_end, c_beg});
            const auto diag = b.op(SpvGen::OpFAdd, fty, {b.op(SpvGen::OpFAdd, fty, {diag0, diag1}), c_end});

            const auto nbr = b.op(SpvGen::OpLoad, fty, {var_nbr});
            const auto rhs = b.load_ssbo(ssbo_rhs, fty, idx);
            const auto num = b.op(SpvGen::OpFAdd, fty, {rhs, b.op(SpvGen::OpFMul, fty, {inv_h2, nbr})});
            b.store_ssbo(ssbo_u, fty, idx, b.op(SpvGen::OpFDiv, fty, {num, diag}));
        });
    });

    SpvGen::push_inst(b.code, SpvGen::OpReturn, {});
    SpvGen::push_inst(b.code, SpvGen::OpFunctionEnd, {});
    return b.finish();
}

std::size_t dtype_byte_size(DType dt) noexcept {
    switch (dt) {
        case DType::u8: return 1;
        case DType::f32: return 4;
        case DType::f64: return 8;
        case DType::boolean: return 1;
    }
    return 0;
}

} // namespace

bool vulkan_remap_2d(
    const void* src, const void* map_y, const void* map_x, void* dst,
    DType src_dtype, DType map_dtype, DType dst_dtype,
    std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t dst_h, std::size_t dst_w,
    RemapInterp interp, RemapBorder border, double cval) {
    if (!src || !map_y || !map_x || !dst || !channels) return false;
    if (!vulkan_valid_grid_dims(src_h, src_w) || !vulkan_valid_grid_dims(dst_h, dst_w)) return false;
    if (src_dtype == DType::boolean || dst_dtype == DType::boolean) return false;
    if (map_dtype != DType::f32 && map_dtype != DType::f64) return false;
    if (interp != RemapInterp::nearest && interp != RemapInterp::bilinear) return false;
    if (border != RemapBorder::constant && border != RemapBorder::reflect && border != RemapBorder::nearest) return false;

    constexpr std::size_t int_lim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t src_px = 0, src_elems = 0, dst_px = 0, dst_elems = 0;
    std::size_t src_bytes = 0, map_bytes = 0, dst_bytes = 0;
    if (!slimcv::detail::try_multiply(src_h, src_w, int_lim, src_px) ||
        !slimcv::detail::try_multiply(src_px, channels, int_lim, src_elems) ||
        !slimcv::detail::try_multiply(src_elems, dtype_byte_size(src_dtype), std::numeric_limits<std::size_t>::max(), src_bytes) ||
        !slimcv::detail::try_multiply(dst_h, dst_w, int_lim, dst_px) ||
        !slimcv::detail::try_multiply(dst_px, channels, int_lim, dst_elems) ||
        !slimcv::detail::try_multiply(dst_elems, dtype_byte_size(dst_dtype), std::numeric_limits<std::size_t>::max(), dst_bytes) ||
        !slimcv::detail::try_multiply(dst_px, dtype_byte_size(map_dtype), std::numeric_limits<std::size_t>::max(), map_bytes)) {
        return false;
    }

    const std::uint32_t gx = vulkan_safe_dispatch_x(dst_px, 256u);
    if (gx == 0) return false;

    // Pad u8 source to 4-byte multiple so u32 SSBO word reads are always in-bounds.
    std::vector<std::uint8_t> src_padded;
    const void* src_upload = src;
    std::size_t src_upload_bytes = src_bytes;
    if (src_dtype == DType::u8 && (src_bytes % 4u) != 0u) {
        src_upload_bytes = ((src_bytes + 3u) / 4u) * 4u;
        src_padded.assign(src_upload_bytes, 0u);
        std::memcpy(src_padded.data(), src, src_bytes);
        src_upload = src_padded.data();
    }

    // For u8 output, shader writes 1 u32 per element (race-free), then host narrows to uint8_t.
    std::vector<std::uint32_t> dst_u32;
    void* dst_download = dst;
    std::size_t dst_download_bytes = dst_bytes;
    if (dst_dtype == DType::u8) {
        if (dst_elems > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) return false;
        dst_u32.resize(dst_elems);
        dst_download = dst_u32.data();
        dst_download_bytes = dst_elems * sizeof(std::uint32_t);
    }

    const bool use_f64 = (src_dtype == DType::f64 || map_dtype == DType::f64 || dst_dtype == DType::f64);
    const auto spv = emit_remap_2d_kernel_spv(src_dtype, map_dtype, dst_dtype, interp, border);
    const std::array<VulkanBufBinding, 4> bindings{{
        {src_upload, nullptr, src_upload_bytes},
        {map_y, nullptr, map_bytes},
        {map_x, nullptr, map_bytes},
        {nullptr, dst_download, dst_download_bytes}
    }};

    bool ok = false;
    if (use_f64) {
        struct PcF64 {
            std::int32_t src_h, src_w, channels, dst_h, dst_w, pad;
            double cval;
        } pc{
            static_cast<std::int32_t>(src_h), static_cast<std::int32_t>(src_w),
            static_cast<std::int32_t>(channels), static_cast<std::int32_t>(dst_h),
            static_cast<std::int32_t>(dst_w), 0, cval
        };
        ok = vulkan_dispatch_spv(spv, bindings, &pc, sizeof(pc), gx, 1, 1, true);
    } else {
        struct PcF32 {
            std::int32_t src_h, src_w, channels, dst_h, dst_w;
            float cval;
        } pc{
            static_cast<std::int32_t>(src_h), static_cast<std::int32_t>(src_w),
            static_cast<std::int32_t>(channels), static_cast<std::int32_t>(dst_h),
            static_cast<std::int32_t>(dst_w), static_cast<float>(cval)
        };
        ok = vulkan_dispatch_spv(spv, bindings, &pc, sizeof(pc), gx, 1, 1, false);
    }

    if (ok && dst_dtype == DType::u8) {
        auto* out_u8 = static_cast<std::uint8_t*>(dst);
        for (std::size_t i = 0; i < dst_elems; ++i) {
            out_u8[i] = static_cast<std::uint8_t>(dst_u32[i]);
        }
    }
    return ok;
}

bool vulkan_parabolic_line(
    const void* src, void* dst,
    DType dtype,
    std::size_t outer, std::size_t line_len, std::size_t inner,
    double scale, bool lower_envelope) {
    if (!src || !dst || !(scale >= 0.0) || !std::isfinite(scale)) return false;
    if (!vulkan_valid_line_dims(outer, line_len, inner)) return false;
    if (dtype != DType::f32 && dtype != DType::f64) return false;

    constexpr std::size_t int_lim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (line_len >= int_lim) return false;
    std::size_t num_lines = 0, total_elems = 0, z_elems = 0;
    std::size_t elem_bytes = 0, v_bytes = 0, z_bytes = 0;
    const bool use_f64 = (dtype == DType::f64);
    const std::size_t fsz = use_f64 ? sizeof(double) : sizeof(float);

    if (!slimcv::detail::try_multiply(outer, inner, int_lim, num_lines) ||
        !slimcv::detail::try_multiply(num_lines, line_len, int_lim, total_elems) ||
        !slimcv::detail::try_multiply(num_lines, line_len + 1u, int_lim, z_elems) ||
        !slimcv::detail::try_multiply(total_elems, fsz, std::numeric_limits<std::size_t>::max(), elem_bytes) ||
        !slimcv::detail::try_multiply(total_elems, sizeof(std::int32_t), std::numeric_limits<std::size_t>::max(), v_bytes) ||
        !slimcv::detail::try_multiply(z_elems, fsz, std::numeric_limits<std::size_t>::max(), z_bytes)) {
        return false;
    }

    const std::uint32_t gx = vulkan_safe_dispatch_x(num_lines, 256u);
    if (gx == 0) return false;

    const auto spv = emit_parabolic_line_spv(use_f64);
    const std::array<VulkanBufBinding, 4> bindings{{
        {src, nullptr, elem_bytes},
        {nullptr, dst, elem_bytes},
        {nullptr, nullptr, v_bytes},
        {nullptr, nullptr, z_bytes}
    }};

    if (use_f64) {
        struct PcF64 {
            std::int32_t outer, line_len, inner, lower_env;
            double scale;
        } pc{
            static_cast<std::int32_t>(outer), static_cast<std::int32_t>(line_len),
            static_cast<std::int32_t>(inner), lower_envelope ? 1 : 0, scale
        };
        return vulkan_dispatch_spv(spv, bindings, &pc, sizeof(pc), gx, 1, 1, true);
    }

    struct PcF32 {
        std::int32_t outer, line_len, inner, lower_env;
        float scale;
    } pc{
        static_cast<std::int32_t>(outer), static_cast<std::int32_t>(line_len),
        static_cast<std::int32_t>(inner), lower_envelope ? 1 : 0, static_cast<float>(scale)
    };
    return vulkan_dispatch_spv(spv, bindings, &pc, sizeof(pc), gx, 1, 1, false);
}

bool vulkan_sgm_pass(
    const std::uint16_t* cost, std::uint32_t* agg,
    std::size_t height, std::size_t width, std::size_t disp_count,
    int dx, int dy,
    std::uint16_t p1, std::uint16_t p2) {
    if (!cost || !agg) return false;
    if (!vulkan_valid_sgm_dims(height, width, disp_count)) return false;
    if (dx < -1 || dx > 1 || dy < -1 || dy > 1 || (dx == 0 && dy == 0)) return false;

    constexpr std::size_t int_lim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t pixels = 0, total = 0, cost_bytes = 0, agg_bytes = 0;
    if (!slimcv::detail::try_multiply(height, width, int_lim, pixels) ||
        !slimcv::detail::try_multiply(pixels, disp_count, int_lim, total) ||
        !slimcv::detail::try_multiply(total, sizeof(std::uint16_t), std::numeric_limits<std::size_t>::max(), cost_bytes) ||
        !slimcv::detail::try_multiply(total, sizeof(std::uint32_t), std::numeric_limits<std::size_t>::max(), agg_bytes)) {
        return false;
    }

    const std::size_t num_lines = (dy == 0) ? height : (dx == 0) ? width : (width + height - 1u);
    const std::uint32_t gx = vulkan_safe_dispatch_x(num_lines, 1u);
    if (gx == 0) return false;

    std::vector<std::uint16_t> cost_padded;
    const void* cost_upload = cost;
    std::size_t cost_upload_bytes = cost_bytes;
    if ((cost_bytes % 4u) != 0u) {
        cost_upload_bytes = cost_bytes + sizeof(std::uint16_t);
        cost_padded.resize(total + 1u, 0u);
        std::memcpy(cost_padded.data(), cost, cost_bytes);
        cost_upload = cost_padded.data();
    }

    const auto spv = emit_sgm_pass_spv();
    const std::array<VulkanBufBinding, 2> bindings{{
        {cost_upload, nullptr, cost_upload_bytes},
        {agg, agg, agg_bytes}
    }};
    struct PcSgm {
        std::int32_t height, width, disp_count, dx, dy;
        std::uint32_t p1, p2;
    } pc{
        static_cast<std::int32_t>(height), static_cast<std::int32_t>(width),
        static_cast<std::int32_t>(disp_count), dx, dy,
        static_cast<std::uint32_t>(p1), static_cast<std::uint32_t>(p2)
    };
    return vulkan_dispatch_spv(spv, bindings, &pc, sizeof(pc), gx, 1, 1, false);
}

bool vulkan_tiled_knn_l2_popcnt(
    const void* queries, std::size_t n_queries,
    const void* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    KnnMetric metric,
    std::int64_t* out_indices,
    double* out_distances) {
    if (!k || k > 64) return false;
    if (!n_queries) return true;
    if (!queries || !out_indices || !out_distances) return false;
    if (!n_db) {
        const double inf = std::numeric_limits<double>::infinity();
        std::fill_n(out_indices, n_queries * k, std::int64_t{-1});
        std::fill_n(out_distances, n_queries * k, inf);
        return true;
    }
    if (!database || !vulkan_valid_knn_dims(n_queries, n_db, dim, k)) return false;
    if (metric != KnnMetric::l2 && metric != KnnMetric::l2_sq && metric != KnnMetric::hamming) return false;

    constexpr std::size_t int_lim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (n_queries > int_lim || n_db > int_lim || dim > int_lim) return false;
    std::size_t q_elems = 0, db_elems = 0, out_elems = 0;
    const std::size_t elem_sz = (metric == KnnMetric::hamming) ? sizeof(std::uint8_t) : sizeof(float);
    std::size_t q_bytes = 0, db_bytes = 0, idx_u32_bytes = 0, dist_u32_bytes = 0;
    if (!slimcv::detail::try_multiply(n_queries, dim, int_lim, q_elems) ||
        !slimcv::detail::try_multiply(n_db, dim, int_lim, db_elems) ||
        !slimcv::detail::try_multiply(n_queries, k, int_lim, out_elems) ||
        !slimcv::detail::try_multiply(q_elems, elem_sz, std::numeric_limits<std::size_t>::max(), q_bytes) ||
        !slimcv::detail::try_multiply(db_elems, elem_sz, std::numeric_limits<std::size_t>::max(), db_bytes) ||
        !slimcv::detail::try_multiply(out_elems, sizeof(std::int32_t), std::numeric_limits<std::size_t>::max(), idx_u32_bytes) ||
        !slimcv::detail::try_multiply(out_elems, sizeof(std::uint32_t), std::numeric_limits<std::size_t>::max(), dist_u32_bytes)) {
        return false;
    }

    const std::uint32_t gx = vulkan_safe_dispatch_x(n_queries, 16u);
    if (gx == 0) return false;

    const bool aligned4 = (metric != KnnMetric::hamming) || ((dim % 4u) == 0u);
    std::vector<std::uint8_t> q_pad, db_pad;
    const void* q_upload = queries;
    const void* db_upload = database;
    std::size_t q_upload_bytes = q_bytes;
    std::size_t db_upload_bytes = db_bytes;
    if (metric == KnnMetric::hamming) {
        if ((q_bytes % 4u) != 0u) {
            q_upload_bytes = ((q_bytes + 3u) / 4u) * 4u;
            q_pad.assign(q_upload_bytes, 0u);
            std::memcpy(q_pad.data(), queries, q_bytes);
            q_upload = q_pad.data();
        }
        if ((db_bytes % 4u) != 0u) {
            db_upload_bytes = ((db_bytes + 3u) / 4u) * 4u;
            db_pad.assign(db_upload_bytes, 0u);
            std::memcpy(db_pad.data(), database, db_bytes);
            db_upload = db_pad.data();
        }
    }

    std::vector<std::int32_t> tmp_idx(out_elems);
    std::vector<std::uint32_t> tmp_dist(out_elems);

    const auto spv = emit_tiled_knn_spv(metric, static_cast<std::uint32_t>(k), aligned4);
    const std::array<VulkanBufBinding, 4> bindings{{
        {q_upload, nullptr, q_upload_bytes},
        {db_upload, nullptr, db_upload_bytes},
        {nullptr, tmp_idx.data(), idx_u32_bytes},
        {nullptr, tmp_dist.data(), dist_u32_bytes}
    }};
    struct PcKnn {
        std::int32_t n_queries, n_db, dim;
    } pc{
        static_cast<std::int32_t>(n_queries),
        static_cast<std::int32_t>(n_db),
        static_cast<std::int32_t>(dim)
    };
    if (!vulkan_dispatch_spv(spv, bindings, &pc, sizeof(pc), gx, 1, 1, false)) {
        return false;
    }

    for (std::size_t i = 0; i < out_elems; ++i) {
        out_indices[i] = static_cast<std::int64_t>(tmp_idx[i]);
        if (metric == KnnMetric::hamming) {
            out_distances[i] = static_cast<double>(tmp_dist[i]);
        } else {
            const float f = std::bit_cast<float>(tmp_dist[i]);
            const double d = static_cast<double>(f);
            out_distances[i] = (metric == KnnMetric::l2 && tmp_idx[i] >= 0)
                ? std::sqrt(std::max(0.0, d))
                : d;
        }
    }
    return true;
}

bool vulkan_gmg_rb_smooth(
    void* u_fine, const void* rhs_fine,
    DType dtype,
    std::size_t h, std::size_t w,
    double alpha, double inv_h2,
    double inv_h2_end_r, double inv_h2_end_c,
    bool dirichlet_bc, int sweeps,
    const void* u_coarse, std::size_t hc, std::size_t wc) {
    if (!u_fine || !rhs_fine || !vulkan_valid_grid_dims(h, w) || sweeps < 0) return false;
    if (dtype != DType::f32 && dtype != DType::f64) return false;
    if (u_coarse && (!hc || !wc)) return false;

    constexpr std::size_t int_lim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const bool use_f64 = (dtype == DType::f64);
    const std::size_t elem_sz = use_f64 ? sizeof(double) : sizeof(float);
    std::size_t n_fine = 0, fine_bytes = 0, n_coarse = 0, coarse_bytes = 0;
    if (!slimcv::detail::try_multiply(h, w, int_lim, n_fine) ||
        !slimcv::detail::try_multiply(n_fine, elem_sz, std::numeric_limits<std::size_t>::max(), fine_bytes)) {
        return false;
    }
    if (u_coarse) {
        if (!slimcv::detail::try_multiply(hc, wc, int_lim, n_coarse) ||
            !slimcv::detail::try_multiply(n_coarse, elem_sz, std::numeric_limits<std::size_t>::max(), coarse_bytes)) {
            return false;
        }
    }

    const std::uint32_t gx = vulkan_safe_dispatch_x(n_fine, 256u);
    if (gx == 0) return false;

    if (u_coarse) {
        const auto spv_prolong = emit_gmg_prolong_spv(use_f64);
        const std::array<VulkanBufBinding, 2> bindings{{
            {u_fine, u_fine, fine_bytes},
            {u_coarse, nullptr, coarse_bytes}
        }};
        struct PcProlong {
            std::int32_t h, w, hc, wc, dirichlet_bc;
        } pc{
            static_cast<std::int32_t>(h), static_cast<std::int32_t>(w),
            static_cast<std::int32_t>(hc), static_cast<std::int32_t>(wc),
            dirichlet_bc ? 1 : 0
        };
        if (!vulkan_dispatch_spv(spv_prolong, bindings, &pc, sizeof(pc), gx, 1, 1, use_f64)) {
            return false;
        }
    }

    if (sweeps > 0) {
        const auto spv_sweep = emit_gmg_rb_sweep_spv(use_f64);
        const std::array<VulkanBufBinding, 2> bindings{{
            {u_fine, u_fine, fine_bytes},
            {rhs_fine, nullptr, fine_bytes}
        }};
        for (int s = 0; s < sweeps; ++s) {
            for (int color = 0; color < 2; ++color) {
                if (use_f64) {
                    struct PcRbF64 {
                        std::int32_t h, w, dirichlet_bc, color;
                        double alpha, inv_h2, inv_h2_end_r, inv_h2_end_c;
                    } pc{
                        static_cast<std::int32_t>(h), static_cast<std::int32_t>(w),
                        dirichlet_bc ? 1 : 0, color,
                        alpha, inv_h2, inv_h2_end_r, inv_h2_end_c
                    };
                    if (!vulkan_dispatch_spv(spv_sweep, bindings, &pc, sizeof(pc), gx, 1, 1, true)) {
                        return false;
                    }
                } else {
                    struct PcRbF32 {
                        std::int32_t h, w, dirichlet_bc, color;
                        float alpha, inv_h2, inv_h2_end_r, inv_h2_end_c;
                    } pc{
                        static_cast<std::int32_t>(h), static_cast<std::int32_t>(w),
                        dirichlet_bc ? 1 : 0, color,
                        static_cast<float>(alpha), static_cast<float>(inv_h2),
                        static_cast<float>(inv_h2_end_r), static_cast<float>(inv_h2_end_c)
                    };
                    if (!vulkan_dispatch_spv(spv_sweep, bindings, &pc, sizeof(pc), gx, 1, 1, false)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

#else

bool vulkan_remap_2d(
    const void*, const void*, const void*, void*,
    DType, DType, DType,
    std::size_t, std::size_t, std::size_t,
    std::size_t, std::size_t,
    RemapInterp, RemapBorder, double) {
    return false;
}

bool vulkan_parabolic_line(
    const void*, void*, DType,
    std::size_t, std::size_t, std::size_t,
    double, bool) {
    return false;
}

bool vulkan_sgm_pass(
    const std::uint16_t*, std::uint32_t*,
    std::size_t, std::size_t, std::size_t,
    int, int, std::uint16_t, std::uint16_t) {
    return false;
}

bool vulkan_tiled_knn_l2_popcnt(
    const void*, std::size_t, const void*, std::size_t,
    std::size_t, std::size_t, KnnMetric,
    std::int64_t*, double*) {
    return false;
}

bool vulkan_gmg_rb_smooth(
    void*, const void*, DType,
    std::size_t, std::size_t,
    double, double, double, double,
    bool, int, const void*, std::size_t, std::size_t) {
    return false;
}

#endif

} // namespace slimcv::pipeline::backend
