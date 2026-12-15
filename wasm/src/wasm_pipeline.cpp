#include "slimcv/pipeline.hpp"
#include "slimcv/pipeline_cost.hpp"
#include "slimcv/pipeline_ir.hpp"
#include "slimcv/pipeline_tuning.hpp"
#include "wasm_ndarray.hpp"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace slimcv::wasm {
namespace {
using emscripten::val;
namespace pipe = slimcv::pipeline;

// Never let a JS throw skip C++ destructors (including emval reference releases)
// or the scheduler's worker-budget restoration. Preserve the thrown value itself.
struct CallbackError { val error; };

template<class... Args>
val invoke_js(const val& fn, Args&&... args) {
    const val result = fn(std::forward<Args>(args)...);
    if (!result[0u].isTrue()) throw CallbackError{result[1u]};
    return result[1u];
}

constexpr std::pair<WasmDType, pipe::DType> image_types[] = {
    {WasmDType::UInt8, pipe::DType::u8}, {WasmDType::Float32, pipe::DType::f32},
    {WasmDType::Float64, pipe::DType::f64}, {WasmDType::Bool, pipe::DType::boolean},
};

pipe::DType image_type(int code) {
    for (const auto& [wasm, native] : image_types)
        if (static_cast<int>(wasm) == code) return native;
    throw std::invalid_argument("Unsupported pipeline image dtype");
}

int wasm_type(pipe::DType dtype) {
    for (const auto& [wasm, native] : image_types)
        if (native == dtype) return static_cast<int>(wasm);
    throw std::invalid_argument("Unsupported pipeline image dtype");
}

// Keep images native across branches. On first exposure to JS, replace the
// shared result with its owning NDArray: aliases (including duplicate outputs)
// must see the same object, and subsequent chains must see any JS mutations.
class Value {
    struct Result {
        std::variant<pipe::Image, val> data;
        val export_array;
    };
    std::variant<val, std::shared_ptr<Result>> data_;

public:
    explicit Value(val js) : data_(std::move(js)) {}
    Value(pipe::Image image, const val& export_array)
        : data_(std::make_shared<Result>(std::move(image), export_array)) {}

    const pipe::Image* image() const {
        const auto* result = std::get_if<std::shared_ptr<Result>>(&data_);
        return result ? std::get_if<pipe::Image>(&(*result)->data) : nullptr;
    }

    const val& js() const {
        if (const auto* value = std::get_if<val>(&data_)) return *value;
        auto& result = *std::get<std::shared_ptr<Result>>(data_);
        if (const auto* native = std::get_if<pipe::Image>(&result.data)) {
            const auto view = native->view();
            const auto shape = view.shape();
            result.data = invoke_js(result.export_array, reinterpret_cast<std::uintptr_t>(view.data),
                                    val(emscripten::typed_memory_view(view.rank(), shape.data())),
                                    view.height * view.width, wasm_type(view.dtype));
        }
        return std::get<val>(result.data);
    }
};

bool consumes_rgb(std::span<const pipe::Transform> ops) {
    return !ops.empty() && ops.front().op == pipe::Op::rgb2gray;
}

// importImage snapshots the checked layout in one crossing. In particular,
// don't read mutable JS extents a second time after a data getter has run.
struct ImageMetadata {
    std::array<std::size_t, 7> fields{}; // pointer, dtype, spatial rank, up to four extents

    val buffer() { return val(emscripten::typed_memory_view(fields.size(), fields.data())); }

    pipe::View view(bool rgb) const {
        if (fields[2] > 4) throw std::invalid_argument("Invalid pipeline image shape");
        return pipe::View::from_shape(reinterpret_cast<const void*>(fields[0]),
                                      {fields.data() + 3, fields[2]}, image_type(static_cast<int>(fields[1])),
                                      rgb ? 3 : 1);
    }
};

pipe::View native_view(const pipe::Image& image, bool rgb) {
    return rgb ? pipe::as_rgb(image.view()) : image.view();
}

void transfer(pipe::View& view, const val& bytes, AlignedByteBuffer& scratch) {
    // Only off-heap inputs need a transfer. Create the destination view
    // after allocating scratch, since that allocation can grow memory.
    scratch.resize(bytes["byteLength"].as<std::size_t>());
    val(emscripten::typed_memory_view(scratch.size(), scratch.data())).call<void>("set", bytes);
    view.data = scratch.data();
}

pipe::View input_view(const val& unpack, const val& input, std::span<const pipe::Transform> ops,
                      AlignedByteBuffer& scratch) {
    ImageMetadata meta;
    const bool rgb = consumes_rgb(ops);
    const val bytes = invoke_js(unpack, input, meta.buffer(), false, rgb);
    auto view = meta.view(rgb);
    if (!view.data) transfer(view, bytes, scratch);
    return view;
}

pipe::Chain<Value> image_chain(val import_array, val export_array) {
    return [unpack = std::move(import_array), pack = std::move(export_array)](
               const Value& input, std::span<const pipe::Transform> ops, pipe::ImageEngine& engine) {
        if (const auto* image = input.image())
            return Value(engine.run(native_view(*image, consumes_rgb(ops)), ops), pack);
        AlignedByteBuffer scratch;
        return Value(engine.run(input_view(unpack, input.js(), ops, scratch), ops), pack);
    };
}

using Inputs = std::span<const Value* const>;

pipe::BatchChain<Value> image_batch(val unpack, val pack) {
    return [unpack = std::move(unpack), pack = std::move(pack)](
               Inputs sources, const pipe::ImageBatch& batch) -> std::vector<Value> {
        // A common source is read just once. Decline before conversion if a
        // getter, proxy or other JS protocol could observe that change.
        std::vector<pipe::View> views(sources.size());
        // RGB and spatial consumers may have distinct layouts of the same
        // graph value. Share only its transferred bytes, not its shape.
        std::unordered_map<const Value*, std::pair<val, AlignedByteBuffer>> transfers;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto slot = batch.source_index(i);
            auto& view = views[slot];
            if (view.width) continue;
            const auto* source = sources[slot];
            const bool rgb = consumes_rgb(batch.ops(i));
            if (const auto* native = source->image()) {
                view = native_view(*native, rgb);
            } else {
                ImageMetadata meta;
                const val probe = unpack(source->js(), meta.buffer(), false, rgb, true);
                if (!probe[0u].isTrue() || probe[1u].isUndefined()) return {};
                view = meta.view(rgb);
                if (!view.data) transfers.try_emplace(source, probe[1u], AlignedByteBuffer{});
            }
        }
        for (std::size_t i = 0; i < views.size(); ++i) {
            if (views[i].data) continue;
            auto& [bytes, scratch] = transfers.at(sources[i]);
            if (scratch.empty()) transfer(views[i], bytes, scratch);
            else views[i].data = scratch.data();
        }
        // Source owners and JS handles remain on the caller thread. Only
        // native views and independent result buffers reach worker threads.
        auto images = batch.run(views);
        std::vector<Value> outputs;
        outputs.reserve(images.size());
        for (auto& image : images) outputs.emplace_back(std::move(image), pack);
        return outputs;
    };
}

val arguments(Inputs inputs) {
    auto args = val::array();
    for (std::size_t i = 0; i < inputs.size(); ++i) args.set(i, inputs[i]->js());
    return args;
}

pipe::Fn<Value> callback(val fn) {
    return [fn = std::move(fn)](Inputs inputs) { return Value(invoke_js(fn, arguments(inputs))); };
}

pipe::CatalogGuard<Value> catalog_guard(pipe::InputRule rule, std::size_t count, unsigned nested, val check) {
    if (check.isUndefined() || !pipe::valid_arity(rule, count)) return {};
    // JS overloads may pack the trailing scalar slots in an options object.
    // Use the IR's canonical names and constraints, but only for SDK forms
    // which actually support this overload. A positional rank output is
    // never a mask; only the named {mask} overload can qualify.
    using R = pipe::InputRule;
    const bool options_only = rule == R::chambolle || rule == R::bregman || rule == R::wavelet ||
                              rule == R::pyramid_up || rule == R::pyramid_down || rule == R::rolling;
    if (options_only && count > 2) return {};
    const bool required = (count == 2 && options_only) ||
        (count == 3 && (rule == R::resize || rule == R::rescale || rule == R::rotate || rule == R::warp ||
                        rule == R::ssim || rule == R::flow || rule == R::flow_ilk || rule == R::rank));
    if (!required && pipe::option_only(rule, count - 1) && rule != R::remove_small) return {};
    val options = val::undefined();
    if (required || (count == 3 && rule == R::downscale) ||
        (count == 2 && (rule == R::gamma || rule == R::log_gain || rule == R::sigmoid || rule == R::contrast ||
                        rule == R::equalize || rule == R::clahe || rule == R::gaussian || rule == R::remove_small))) {
        options = val::object();
        options.set("required", required);
        options.set("first", std::string(pipe::option_name(rule, count - 1)));
        options.set("second", count < pipe::max_catalog_arity ? std::string(pipe::option_name(rule, count)) : std::string{});
    }
    unsigned shapes = 0;
    for (std::size_t i = 0; i < count; ++i)
        if (pipe::accepts_shape(rule, i)) shapes |= 1u << i;
    // Only shape and recognized option slots may contain nested references.
    if (nested & ~(shapes | (options.isUndefined() ? 0u : 1u << (count - 1)))) return {};
    return [rule, shapes, check = std::move(check), options = std::move(options)](Inputs inputs) -> pipe::GuardResult {
        // One boundary crossing for all arguments, including captured literals.
        // catalogKey writes (dtype,raw rank,extents...), (-1,number,integer)
        // or (-2/-3,length,integer/real vector...), then the expanded arity.
        constexpr std::size_t stride = 7;
        std::array<double, stride * pipe::max_catalog_arity + 1> fields{};
        const val args = arguments(inputs);
        const val probe = check(args, val(emscripten::typed_memory_view(fields.size(), fields.data())), shapes, options);
        if (!probe[0u].isTrue() || probe[1u].isUndefined()) return {};
        const auto count = static_cast<std::size_t>(fields.back());
        if (!pipe::valid_arity(rule, count)) return {};
        std::array<pipe::ArrayInfo, pipe::max_catalog_arity> info{};
        std::size_t alignment = 1;
        for (std::size_t i = 0; i < count; ++i) {
            const auto* row = fields.data() + stride * i;
            const auto code = static_cast<int>(row[0]);
            std::array<std::size_t, stride - 2> extents;
            if (code == -1) {
                if (i == 1 && rule == R::downscale && row[2] && row[1] > 0 && row[1] <= 0x7fffffff) {
                    extents.fill(static_cast<std::size_t>(row[1]));
                    info[i] = pipe::ArrayInfo::shape({extents.data(), info[0].rank()});
                } else {
                    info[i] = pipe::ArrayInfo::number(row[1], row[2] != 0);
                }
                continue;
            }
            const auto rank = static_cast<std::size_t>(row[1]);
            if (!rank || rank > extents.size()) return {};
            if (code == -3) {
                info[i] = pipe::ArrayInfo::values({row + 2, rank});
                continue;
            }
            for (std::size_t j = 0; j < rank; ++j) extents[j] = static_cast<std::size_t>(row[2 + j]);
            const std::span<const std::size_t> shape{extents.data(), rank};
            if (code == -2) {
                info[i] = pipe::ArrayInfo::shape(shape);
            } else {
                info[i] = pipe::ArrayInfo::array(image_type(code), shape, true);
                if (!i) alignment = dtype_size(static_cast<WasmDType>(code));
            }
        }
        const std::span<const pipe::ArrayInfo> layout{info.data(), count};
        if (!pipe::eligible(rule, layout)) return {};
        return {probe[1u].as<std::string>(), pipe::work_pixels(rule, layout), alignment};
    };
}

class WasmPlan {
    pipe::Plan<Value> plan_;
    val unpack_;
    std::vector<std::shared_ptr<AlignedByteBuffer>> aux_buffers_;

public:
    WasmPlan(pipe::Plan<Value> plan, val unpack, std::vector<std::shared_ptr<AlignedByteBuffer>> aux_buffers = {})
        : plan_(std::move(plan)), unpack_(std::move(unpack)), aux_buffers_(std::move(aux_buffers)) {}

    val run(const val& inputs) const {
        return execute([&] {
            const auto n = inputs["length"].as<std::size_t>();
            std::vector<Value> values;
            values.reserve(n);
            for (std::size_t i = 0; i < n; ++i) values.emplace_back(inputs[i]);
            const auto outputs = plan_.run(values);
            auto result = val::array();
            for (std::size_t i = 0; i < outputs.size(); ++i) result.set(i, outputs[i].js());
            return result;
        });
    }

    val run_into(const val& out, const val& inputs) const {
        return execute([&] {
            const auto ops = plan_.image_input_ops();
            if (ops.empty() || inputs["length"].as<std::size_t>() != 1)
                throw std::invalid_argument("runInto requires a single image chain, one input and one output");
            AlignedByteBuffer scratch;
            const auto input = input_view(unpack_, inputs[0u], ops, scratch);
            const auto expected = plan_.image_output_spec(input);
            // Input conversion can run JS, dispose out or grow memory. Qualify
            // the destination last, with no further callbacks before the write.
            ImageMetadata meta;
            invoke_js(unpack_, out, meta.buffer(), true, false);
            const auto target = meta.view(false);
            if (!target.data || target.rank() != expected.rank() || target.shape() != expected.shape() ||
                target.channels != expected.channels || target.dtype != expected.dtype)
                throw std::invalid_argument("runInto output must match the result shape and dtype");
            plan_.run_image_into(input, const_cast<void*>(target.data));
            return val::undefined();
        });
    }

    std::string explain() const { return plan_.explain(); }

private:
    template<class F> static val execute(F&& fn) {
        try {
            return fn();
        } catch (const CallbackError& error) {
            return failure(error.error);
        } catch (const std::exception& error) {
            return failure(val::global("Error").new_(std::string(error.what())));
        }
    }

    static val failure(const val& error) {
        auto result = val::object();
        result.set("error", error);
        return result;
    }
};

class WasmPipeline {
    val unpack_;
    pipe::Pipeline<Value> graph_;
    std::vector<pipe::Node> nodes_;
    pipe::Signature<Value> signature_;
    std::vector<std::shared_ptr<AlignedByteBuffer>> aux_buffers_;

    const void* unpack_aux(const val& arr, pipe::DType& out_dtype) {
        ImageMetadata meta;
        const val bytes = invoke_js(unpack_, arr, meta.buffer(), false, false);
        auto view = meta.view(false);
        auto buf = std::make_shared<AlignedByteBuffer>();
        if (!view.data) {
            transfer(view, bytes, *buf);
        } else {
            const auto nbytes = pipe::ImageEngine::byte_size(view);
            buf->resize(nbytes);
            std::memcpy(buf->data(), view.data, nbytes);
        }
        out_dtype = view.dtype;
        aux_buffers_.push_back(buf);
        return buf->data();
    }

    // A JS node is just a graph-checked index, not a separate Embind allocation.
    std::size_t store(pipe::Node node) {
        nodes_.push_back(std::move(node));
        return nodes_.size() - 1;
    }

    std::vector<pipe::Node> nodes(const val& ids) const {
        const auto n = ids["length"].as<std::size_t>();
        std::vector<pipe::Node> result;
        result.reserve(n);
        for (std::size_t i = 0; i < n; ++i) result.push_back(nodes_.at(ids[i].as<std::size_t>()));
        return result;
    }

public:
    WasmPipeline(val import_array, val export_array, val signature)
        : unpack_(std::move(import_array)),
          graph_(image_chain(unpack_, export_array), pipe::ChainPolicy::guarded_image,
                 image_batch(unpack_, export_array)),
          signature_([fn = std::move(signature)](Inputs inputs) {
              return invoke_js(fn, arguments(inputs)).as<std::string>();
          }) {}

    std::size_t input() { return store(graph_.input()); }

    std::size_t constant(val value) {
        const auto type = value.typeOf().as<std::string>();
        if ((type == "object" && !value.isNull()) || type == "function")
            throw std::invalid_argument("Pipeline constants must be immutable primitives");
        return store(graph_.constant(Value(std::move(value))));
    }

    std::size_t call(std::string name, const val& ids, val fn, bool pure) {
        auto deps = nodes(ids);
        if (!pure) return store(graph_.call(std::move(name), std::move(deps), callback(std::move(fn))));
        if (deps.empty()) return store(graph_.pure(std::move(name), {}, callback(std::move(fn))));
        return store(graph_.pure(std::move(name), std::move(deps), callback(std::move(fn)), signature_));
    }

    std::size_t catalog(std::string path, const val& ids, val fn, val check, std::size_t arity, unsigned nested) {
        auto deps = nodes(ids);
        for (const auto& entry : pipe::catalog_entries) {
            if (entry.name != path) continue;
            auto guard = catalog_guard(entry.rule, arity, nested, std::move(check));
            return store(graph_.catalog(entry, std::move(deps), callback(std::move(fn)), std::move(guard), arity));
        }
        return store(graph_.call(std::move(path), std::move(deps), callback(std::move(fn))));
    }

    std::size_t variants(std::string name, const val& ids, const val& functions) {
        const auto n = functions["length"].as<std::size_t>();
        std::vector<pipe::Fn<Value>> choices;
        choices.reserve(n);
        for (std::size_t i = 0; i < n; ++i) choices.push_back(callback(functions[i]));
        return store(graph_.variants(std::move(name), nodes(ids), std::move(choices), signature_));
    }

    std::size_t transform(std::size_t id, const std::string& name, double parameter,
                          bool reflect, double truncate, bool fast) {
        pipe::Op op;
        if (name == "rgb2gray") op = pipe::Op::rgb2gray;
        else if (name == "gaussian") op = pipe::Op::gaussian;
        else if (name == "sobel") op = pipe::Op::sobel;
        else if (name == "prewitt") op = pipe::Op::prewitt;
        else if (name == "scharr") op = pipe::Op::scharr;
        else if (name == "float32") op = pipe::Op::cast_f32;
        else if (name == "float64") op = pipe::Op::cast_f64;
        else if (name == "scale") op = pipe::Op::scale;
        else if (name == "add") op = pipe::Op::add;
        else if (name == "clamp") op = pipe::Op::clamp;
        else if (name == "greater") op = pipe::Op::greater;
        else if (name == "invert") op = pipe::Op::invert;
        else if (name == "box_filter") op = pipe::Op::box_filter;
        else if (name == "iir_gaussian") op = pipe::Op::iir_gaussian;
        else if (name == "parabolic_envelope") op = pipe::Op::parabolic_envelope;
        else if (name == "integral") op = pipe::Op::integral;
        else throw std::invalid_argument("Unknown pipeline transform");
        const auto border = reflect ? Border::reflect : Border::nearest;
        const auto precision = fast ? pipe::GaussianPrecision::fast : pipe::GaussianPrecision::precise;
        return store(graph_.transform(nodes_.at(id), {op, parameter, border, truncate, precision}));
    }

    std::size_t box_filter(std::size_t id, double radius, bool reflect) {
        const auto border = reflect ? Border::reflect : Border::nearest;
        return store(graph_.transform(nodes_.at(id), {pipe::Op::box_filter, radius, border}));
    }

    std::size_t iir_gaussian(std::size_t id, double sigma, bool reflect) {
        const auto border = reflect ? Border::reflect : Border::nearest;
        return store(graph_.transform(nodes_.at(id), {pipe::Op::iir_gaussian, sigma, border}));
    }

    std::size_t remap(std::size_t id, val map_y, val map_x, int order, bool reflect, double cval) {
        pipe::DType dt_y = pipe::DType::f64;
        pipe::DType dt_x = pipe::DType::f64;
        const void* ptr_y = unpack_aux(map_y, dt_y);
        const void* ptr_x = unpack_aux(map_x, dt_x);
        if (dt_y != dt_x) throw std::invalid_argument("remap coordinate maps must have matching dtypes");
        const auto border = reflect ? Border::reflect : Border::nearest;
        pipe::Transform t{pipe::Op::remap, 0.0, border, 4.0, pipe::GaussianPrecision::precise,
                          pipe::BinaryOp::sub, ptr_y, ptr_x, dt_y, order, cval};
        return store(graph_.transform(nodes_.at(id), t));
    }

    std::size_t parabolic_envelope(std::size_t id, double scale, bool lower) {
        pipe::Transform t{pipe::Op::parabolic_envelope, scale, Border::nearest, 4.0,
                          pipe::GaussianPrecision::precise, pipe::BinaryOp::sub,
                          nullptr, nullptr, pipe::DType::f64, lower ? 1 : 0, 0.0};
        return store(graph_.transform(nodes_.at(id), t));
    }

    std::size_t integral(std::size_t id) {
        return store(graph_.transform(nodes_.at(id), {pipe::Op::integral}));
    }

    std::size_t binary_pointwise(std::size_t id, val other, const std::string& op) {
        pipe::BinaryOp bop;
        if (op == "sub") bop = pipe::BinaryOp::sub;
        else if (op == "mul") bop = pipe::BinaryOp::mul;
        else if (op == "div") bop = pipe::BinaryOp::div;
        else if (op == "min") bop = pipe::BinaryOp::min;
        else if (op == "max") bop = pipe::BinaryOp::max;
        else throw std::invalid_argument("Unknown binary_pointwise operator");
        pipe::DType aux_dt = pipe::DType::f64;
        const void* ptr = unpack_aux(other, aux_dt);
        pipe::Transform t{pipe::Op::binary_pointwise, 0.0, Border::nearest, 4.0,
                          pipe::GaussianPrecision::precise, bop, ptr, nullptr, aux_dt, 1, 0.0};
        return store(graph_.transform(nodes_.at(id), t));
    }

    WasmPlan compile(const val& outputs) const {
        return WasmPlan(graph_.compile(nodes(outputs)), unpack_, aux_buffers_);
    }
};
} // namespace
} // namespace slimcv::wasm

EMSCRIPTEN_BINDINGS(slimcv_pipeline) {
    using namespace emscripten;
    using namespace slimcv::wasm;
    function("hardwareReport", &slimcv::pipeline::hardware_report);
    function("tuningReport", &slimcv::pipeline::tuning_report);
    function("exportTuning", &slimcv::pipeline::export_tuning);
    function("importTuning", &slimcv::pipeline::import_tuning);
    class_<WasmPlan>("PipelinePlan")
        .function("run", &WasmPlan::run)
        .function("runInto", &WasmPlan::run_into)
        .function("explain", &WasmPlan::explain);
    class_<WasmPipeline>("Pipeline")
        .constructor<val, val, val>()
        .function("input", &WasmPipeline::input)
        .function("constant", &WasmPipeline::constant)
        .function("call", &WasmPipeline::call)
        .function("catalog", &WasmPipeline::catalog)
        .function("variants", &WasmPipeline::variants)
        .function("transform", &WasmPipeline::transform)
        .function("boxFilter", &WasmPipeline::box_filter)
        .function("iirGaussian", &WasmPipeline::iir_gaussian)
        .function("remap", &WasmPipeline::remap)
        .function("parabolicEnvelope", &WasmPipeline::parabolic_envelope)
        .function("integral", &WasmPipeline::integral)
        .function("binaryPointwise", &WasmPipeline::binary_pointwise)
        .function("compile", &WasmPipeline::compile);
}
