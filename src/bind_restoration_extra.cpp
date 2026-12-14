#include "slimcv/runtime.hpp"
#include <slimcv/tv_bregman.hpp>
#include "execution.hpp"
#include "tv_denoise_internal.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_restoration_extra.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <vector>

namespace slimcv {
template<class T>
std::array<double, 3> restoration_gibbs_accumulate(const std::complex<T>*,
    const std::complex<T>*, const T*, const T*, const T*, T, T, const double*,
    std::size_t, std::size_t, std::size_t, std::complex<T>*, bool);

void restoration_interpolate_phase(const float*, std::size_t, std::size_t,
                                   std::array<std::size_t, 2>, std::size_t, float*);
void restoration_interpolate_phase(const double*, std::size_t, std::size_t,
                                   std::array<std::size_t, 2>, std::size_t, double*);

template<class T>
void restoration_replace_phase(const T*, std::size_t, std::size_t,
                               std::array<std::size_t, 2>, std::size_t, T*);

}

namespace nb = nanobind;
namespace {
using slimcv::RestorationShape;
using slimcv::bindings::array;
using slimcv::bindings::dtype;
using slimcv::bindings::shapes_equal;
using slimcv::bindings::spans_overlap;

const void* dense_data(const array& input, int typenum, std::size_t alignment) {
    const auto dt = input.dtype();
    if (dt.num() != typenum || !slimcv::bindings::is_native_byteorder(dt) ||
        !slimcv::bindings::is_aligned_c(input) || input.size() == 0 ||
        reinterpret_cast<std::uintptr_t>(input.data()) % alignment)
        throw nb::value_error("restoration requires a nonempty native aligned dense array");
    slimcv::bindings::check_array_storage(input);
    return input.data();
}

template<class T> const T* dense(const array& input) {
    return static_cast<const T*>(dense_data(input, dtype::num_of<T>(), alignof(T)));
}

RestorationShape shape_of(const slimcv::bindings::array& input) {
    if (input.ndim() == 0) throw nb::value_error("restoration requires an array with axes");
    return {input.shape(), input.shape() + input.ndim()};
}

template<class T>
const T* revalidate_dense(const array& input, const RestorationShape& shape, const char* message) {
    const auto* data = dense<T>(input);
    if (input.ndim() == 0) throw nb::value_error("restoration requires an array with axes");
    if (std::size_t(input.ndim()) != shape.size() ||
        !std::equal(shape.begin(), shape.end(), input.shape()))
        throw nb::value_error(message);
    return data;
}

template<class T>
struct GibbsInputs {
    const std::complex<T>* data;
    const std::complex<T>* transfer;
    const T* power;
    const T* reg_power;
};

template<class T>
GibbsInputs<T> gibbs_inputs(const array& data, const array& transfer, const array& power,
                           const array& reg_power) {
    return {dense<std::complex<T>>(data), dense<std::complex<T>>(transfer),
            dense<T>(power), dense<T>(reg_power)};
}

std::vector<Py_ssize_t> numpy_shape(const RestorationShape& shape) {
    return {shape.begin(), shape.end()};
}

RestorationShape spectrum_of(RestorationShape shape) {
    if (shape.empty()) throw nb::value_error("restoration requires an array with axes");
    shape.back() = shape.back() / 2 + 1;
    return shape;
}

template<class Fn> auto real_dispatch(const array& input, Fn&& fn) {
    if (input.dtype().num() == dtype::num_of<float>())
        return fn(dense<float>(input));
    return fn(dense<double>(input));
}

template<class T>
void report_roll_add_errors(int errors) {
    if (!errors) return;
    // Let NumPy apply its active errstate once, as for one in-place add.
    // The actual accumulator is private to cycle spinning.
    slimcv::bindings::array_t<T> lhs(2), rhs(2);
    auto* a = lhs.mutable_data();
    auto* b = rhs.mutable_data();
    a[0] = b[0] = errors & FE_OVERFLOW ? std::numeric_limits<T>::max() : T(0);
    a[1] = errors & FE_INVALID ? std::numeric_limits<T>::infinity() : T(0);
    b[1] = -a[1];
    lhs.attr("__iadd__")(rhs);
}

using Phase = slimcv::bindings::RestorationPhase;
using slimcv::bindings::RestorationBatchScratch;

std::size_t phase_extent(std::size_t extent, std::size_t offset, std::size_t stride) {
    return offset < extent ? 1 + (extent - 1 - offset) / stride : 0;
}

void check_phase(const RestorationShape& shape, Phase phase, std::size_t stride) {
    if (shape.size() != 2 || !stride || std::max(phase[0], phase[1]) >= stride ||
        std::max(shape[0], shape[1]) > std::numeric_limits<std::size_t>::max() - stride)
        throw nb::value_error("invalid restoration mask phase");
}

RestorationShape phase_shape(const RestorationShape& shape, Phase phase, std::size_t stride) {
    return {phase_extent(shape[0], phase[0], stride), phase_extent(shape[1], phase[1], stride)};
}

template<class Action>
void visit_phase(const RestorationShape& shape, Phase phase, std::size_t stride, Action action) {
    std::size_t compact = 0;
    for (auto row = phase[0]; row < shape[0]; row += stride) {
        const auto start = row * shape[1];
        for (auto col = phase[1]; col < shape[1]; col += stride)
            action(start + col, compact++);
    }
}

template<class T>
T* batch_storage(RestorationBatchScratch& scratch, std::size_t elements) {
    const auto bytes = elements * sizeof(T);
    if (scratch.capacity < bytes) {
        scratch.storage.reset(new std::byte[bytes]);
        scratch.capacity = bytes;
    }
    return reinterpret_cast<T*>(scratch.storage.get());
}

template<class T, class Denoise>
bool masked_jobs(const T* input, const T* interp, const RestorationShape& shape,
                 std::span<const Phase> jobs, std::size_t stride, T* shifted, T* output,
                 bool compact, bool compact_interp, Denoise denoise) {
    const auto height = shape[0], width = shape[1], size = height * width;
    if (stride != 1) std::copy_n(input, size, shifted);
    for (const auto& job : jobs) {
        if (interp) {
            visit_phase(shape, job, stride, [&](auto i, auto j) {
                shifted[i] = interp[compact_interp ? j : i];
            });
        } else {
            slimcv::restoration_replace_phase(input, height, width, job, stride, shifted);
        }
        const auto* denoised = denoise(shifted);
        if (!denoised) return false;
        const bool restore = &job != &jobs.back();
        visit_phase(shape, job, stride, [&](auto i, auto j) {
            output[compact ? j : i] = denoised[i];
            if (restore) shifted[i] = input[i];
        });
    }
    return true;
}

// Only exact, stateless native solvers reach this loop. Repeated reduced
// offsets may share a solve, but each addition must occur in product order.
template<class T, class Denoise>
bool cycle_jobs(const T* input, const RestorationShape& shape, const std::vector<Phase>& jobs,
                T* storage, std::size_t slot_size, T* output, int team, Denoise denoise) {
    struct Slot {
        RestorationShape shift = RestorationShape(2);
        std::size_t first, end;
        const T* result;
    };
    std::vector<Slot> slots(static_cast<std::size_t>(team));
    for (std::size_t next = 0; next < jobs.size();) {
        std::size_t count = 0;
        while (count < slots.size() && next < jobs.size()) {
            auto& slot = slots[count++];
            slot.first = next;
            slot.shift[0] = jobs[next][0];
            slot.shift[1] = jobs[next][1];
            do { ++next; } while (next < jobs.size() && jobs[next] == jobs[slot.first]);
            slot.end = next;
        }
        slimcv::detail::partition(count, int(count), [&](auto begin, auto end, auto) {
            for (auto k = begin; k < end; ++k) {
                auto& slot = slots[k];
                const bool shifted = slot.shift[0] || slot.shift[1];
                const T* source = input;
                if (shifted) {
                    auto* buffer = storage + k * slot_size;
                    slimcv::restoration_roll(input, shape, slot.shift, buffer, false);
                    source = buffer;
                    for (std::size_t d = 0; d < 2; ++d)
                        if (slot.shift[d]) slot.shift[d] = shape[d] - slot.shift[d];
                }
                T* direct = !shifted && slot.end == 1 ? output : nullptr;
                slot.result = denoise(source, k, direct);
            }
        });
        for (std::size_t k = 0; k < count; ++k) {
            const auto& slot = slots[k];
            if (!slot.result) return false;
            if (slot.result != output)
                for (auto j = slot.first; j < slot.end; ++j)
                    slimcv::restoration_roll(slot.result, shape, slot.shift, output, j != 0);
        }
    }
    return true;
}

template<class T>
bool tv_batch(const T* input, const T* interp, const RestorationShape& shape,
              const std::vector<Phase>& jobs, std::size_t stride,
              const slimcv::TvDenoiseParameters& parameters, T* output,
              bool masked, bool compact, bool compact_interp, RestorationBatchScratch& scratch) {
    using namespace slimcv;
    const auto height = shape[0], width = shape[1], size = height * width;
    const auto type = std::is_same_v<T, float> ? TvScalarType::float32 : TvScalarType::float64;
    if (!detail::tv_batch_eligible({input, type, shape, {std::ptrdiff_t(width * sizeof(T)), sizeof(T)}},
                                   parameters)) return false;
    if (interp) {
        const auto count = compact_interp
            ? phase_extent(height, jobs.front()[0], stride) * phase_extent(width, jobs.front()[1], stride)
            : size;
        for (std::size_t i = 0; i < count; ++i)
            if (!(std::abs(interp[i]) <= T(1048576))) return false;
    }
#ifdef _OPENMP
    const auto workers = std::size_t(detail::worker_limit());
#else
    constexpr std::size_t workers = 1;
#endif
    auto team = std::min(workers, jobs.size());
    if (!masked && team > 1) {
        std::size_t runs = 1;
        for (std::size_t i = 1; i < jobs.size() && runs < team; ++i)
            runs += jobs[i] != jobs[i - 1];
        team = runs;
    }
    const int inner = team == 1 && size >= detail::parallel_min ? int(workers) : 1;
    // One shifted input, four solver planes and one result per active job.
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(T) / 6 / team)
        throw std::bad_array_new_length();
    const auto slot_size = 6 * size;
    T* storage = batch_storage<T>(scratch, slot_size * team);
    const auto solve = [&](const T* values, std::size_t slot, T* direct) {
        auto* work = storage + slot_size * slot + size;
        return detail::tv_chambolle_batch_2d(values, height, width, work,
            direct ? direct : work + 4 * size, parameters, inner);
    };
    if (!masked)
        return cycle_jobs(input, shape, jobs, storage, slot_size, output, int(team), solve);
    detail::partition(jobs.size(), int(team), [&](auto begin, auto end, auto slot) {
        masked_jobs(input, interp, shape, std::span<const Phase>(jobs).subspan(begin, end - begin),
                    stride, storage + slot_size * slot, output, compact, compact_interp,
                    [&](const T* values) { return solve(values, slot, nullptr); });
    });
    return true;
}

template<class T>
bool bregman_batch(const T* input, const T* interp, const RestorationShape& shape,
                   const std::vector<Phase>& jobs, std::size_t stride,
                   slimcv::TvBregmanParameters parameters, T* output,
                   bool masked, bool compact, bool compact_interp, RestorationBatchScratch& scratch) {
    using namespace slimcv;
    const auto height = shape[0], width = shape[1], size = height * width;
    if (height < 2 || width < 2) return false;
    const auto limit = std::numeric_limits<std::size_t>::max() / sizeof(T) / 7;
    if (height + 2 > limit / (width + 2)) throw std::bad_array_new_length();
    const auto padded = (height + 2) * (width + 2);
    auto* shifted = batch_storage<T>(scratch, 5 * padded + 2 * size);
    auto* out = shifted + 2 * size;
    const TvBregmanWorkspace workspace{
        {out, padded}, {out + padded, padded}, {out + 2 * padded, padded},
        {out + 3 * padded, padded}, {out + 4 * padded, padded}};
    const auto type = std::is_same_v<T, float> ? TvBregmanType::float32 : TvBregmanType::float64;
    const auto solve = [&](const T* values, std::size_t, T* direct) -> const T* {
        auto* denoised = direct ? direct : shifted + size;
        std::fill_n(out, padded, T(0));
        // The native solver rejects an unsupported input before writing.
        try {
            tv_bregman_into({values, type, height, width, 1, size}, workspace, parameters);
        } catch (const std::invalid_argument&) {
            return nullptr;
        }
        for (std::size_t row = 0; row < height; ++row) {
            const auto* interior = out + (row + 1) * (width + 2) + 1;
            for (std::size_t col = 0; col < width; ++col) {
                const auto value = interior[col];
                // Keep exceptional cycle-spin additions on NumPy's errstate path.
                if (!(std::abs(value) <= T(1048576))) return nullptr;
                denoised[row * width + col] = value;
            }
        }
        return denoised;
    };
    if (!masked)
        return cycle_jobs(input, shape, jobs, shifted, 0, output, 1, solve);
    return masked_jobs(input, interp, shape, jobs, stride, shifted, output, compact, compact_interp,
                       [&](const T* values) { return solve(values, 0, nullptr); });
}
} // namespace
namespace slimcv::bindings {
nb::object restoration_denoise_batch_impl(
    const array& image, const nb::object& interpolation,
    std::vector<std::array<std::size_t, 2>> jobs, std::size_t stride,
    bool masked, bool compact, bool bregman, double weight, double eps,
    int iterations, bool profile_or_isotropic, std::size_t buffer_elements,
    RestorationBatchScratch* reusable) {
    using namespace slimcv;
    const auto shape = shape_of(image);
    if (shape.size() != 2 || !stride || stride > 64 || iterations < 1 ||
        std::max(shape[0], shape[1]) > std::numeric_limits<std::size_t>::max() - stride)
        throw nb::value_error("invalid restoration denoise batch");
    auto output_shape = shape;
    const bool partial = masked && !jobs.empty() && !compact && stride != 1;
    if (masked && jobs.empty() && !compact) {
        // An empty phase cannot contribute a pixel. Python callbacks, unlike
        // these native jobs, must still see every phase.
        const auto rows = std::min(stride, shape[0]), cols = std::min(stride, shape[1]);
        jobs.reserve(rows * cols);
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t col = 0; col < cols; ++col)
                jobs.push_back({row, col});
    } else if (masked && jobs.size() == 1) {
        check_phase(shape, jobs.front(), stride);
        if (compact) output_shape = phase_shape(shape, jobs.front(), stride);
    } else if (masked || compact || jobs.empty()) {
        throw nb::value_error("invalid restoration denoise jobs");
    } else {
        for (const auto& job : jobs)
            if (job[0] >= shape[0] || job[1] >= shape[1])
                throw nb::value_error("restoration denoise shift is not reduced");
    }
    const bool has_interp = !interpolation.is_none();
    const auto interp = has_interp ? slimcv::bindings::cast_array(interpolation) : nb::steal<slimcv::bindings::array>(nullptr);
    const bool compact_interp = has_interp && !shapes_equal(image, interp);
    if (has_interp && (!masked || (compact_interp && (!compact || shape_of(interp) != output_shape))))
        throw nb::value_error("restoration denoise interpolation shape mismatch");
    const auto profile = profile_or_isotropic ? TvReductionProfile::numpy_254_aligned_contiguous
                                              : TvReductionProfile::numpy_1244_buffered;
    const TvDenoiseParameters tv{weight, eps, std::size_t(iterations),
                                 {profile, buffer_elements}};
    const TvBregmanParameters bg{weight, iterations, eps, profile_or_isotropic};
    return real_dispatch(image, [&]<class T>(const T* input) -> nb::object {
        const auto* values = has_interp ? dense<T>(interp) : nullptr;
        slimcv::bindings::array_t<T> output(numpy_shape(output_shape));
        input = revalidate_dense<T>(image, shape,
            "restoration denoise image changed during allocation");
        if (has_interp) {
            values = revalidate_dense<T>(interp, compact_interp ? output_shape : shape,
                "restoration denoise interpolation changed during allocation");
        }
        auto* out = output.mutable_data();
        bool success;
        {
            nb::gil_scoped_release release;
            RestorationBatchScratch local;
            auto& scratch = reusable ? *reusable : local;
            if (partial) std::fill_n(out, shape[0] * shape[1], T(0));
            success = bregman
                ? bregman_batch(input, values, shape, jobs, stride, bg, out, masked, compact, compact_interp, scratch)
                : tv_batch(input, values, shape, jobs, stride, tv, out, masked, compact, compact_interp, scratch);
        }
        if (!success) return nb::none();
        return output;
    });
}

array restoration_phase_input(const array& image, const array& interp, Phase phase, std::size_t stride) {
    const auto shape = shape_of(image);
    check_phase(shape, phase, stride);
    const bool compact = !shapes_equal(image, interp);
    const auto compact_shape = compact ? phase_shape(shape, phase, stride) : RestorationShape{};
    if (compact && shape_of(interp) != compact_shape)
        throw nb::value_error("restoration interpolation shape mismatch");
    const auto size = std::size_t(image.size());
    return real_dispatch(image, [&]<class T>(const T* input) -> array {
        const auto* interpolated = dense<T>(interp);
        array_t<T> output(std::array<Py_ssize_t, 2>{Py_ssize_t(shape[0]), Py_ssize_t(shape[1])});
        input = revalidate_dense<T>(image, shape, "restoration phase input changed during allocation");
        interpolated = revalidate_dense<T>(interp, compact ? compact_shape : shape,
            "restoration phase interpolation changed during allocation");
        auto* out = output.mutable_data();
        {
            nb::gil_scoped_release release;
            if (stride == 1) {
                std::copy_n(interpolated, size, out);
            } else {
                std::copy_n(input, size, out);
                visit_phase(shape, phase, stride, [&](auto i, auto j) {
                    out[i] = interpolated[compact ? j : i];
                });
            }
        }
        return output;
    });
}

void restoration_phase_store(const array& denoised, array& output, Phase phase,
                             std::size_t stride, bool compact) {
    const auto shape = shape_of(denoised);
    check_phase(shape, phase, stride);
    if (compact ? shape_of(output) != phase_shape(shape, phase, stride) : !shapes_equal(denoised, output))
        throw nb::value_error("invalid restoration mask destination");
    real_dispatch(denoised, [&]<class T>(const T* input) {
        dense<T>(output);
        if (!output.writeable() || spans_overlap(denoised, output))
            throw nb::value_error("invalid restoration mask destination");
        auto* out = static_cast<T*>(output.mutable_data());
        nb::gil_scoped_release release;
        visit_phase(shape, phase, stride, [&](auto i, auto j) { out[compact ? j : i] = input[i]; });
    });
}

array restoration_roll_array(const array& input, const RestorationShape& shape,
                             const RestorationShape& shift, nb::handle accumulator) {
    return real_dispatch(input, [&]<class T>(const T* source) -> array {
        const bool add = !accumulator.is_none();
        auto output = add ? cast_array(accumulator) : array(dtype::of<T>(), numpy_shape(shape));
        if (add) {
            dense<T>(output);
            if (!output.owndata() || !output.writeable() || !shapes_equal(input, output))
                throw nb::value_error("restoration roll requires an owning writable accumulator");
        }
        source = revalidate_dense<T>(input, shape, "restoration roll input changed during allocation");
        if (add && spans_overlap(input, output))
            throw nb::value_error("restoration roll buffers overlap");
        auto* out = static_cast<T*>(output.mutable_data());
        int errors = 0;
        bool rolled = false;
        {
            nb::gil_scoped_release release;
            if (!add) {
                slimcv::restoration_roll(source, shape, shift, out, false);
                rolled = true;
            } else {
                std::fenv_t original;
                if (std::feholdexcept(&original) == 0) {
                    try {
                        slimcv::restoration_roll(source, shape, shift, out, true);
                    } catch (...) {
                        std::fesetenv(&original);
                        throw;
                    }
                    errors = std::fetestexcept(FE_OVERFLOW | FE_INVALID);
                    std::fesetenv(&original);
                    rolled = true;
                }
            }
        }
        if (!rolled) {
            array_t<T> aligned(numpy_shape(shape));
            source = revalidate_dense<T>(input, shape, "restoration roll input changed during allocation");
            auto* dst = aligned.mutable_data();
            {
                nb::gil_scoped_release release;
                slimcv::restoration_roll(source, shape, shift, dst, false);
            }
            output.attr("__iadd__")(aligned);
        }
        report_roll_add_errors<T>(errors);
        return output;
    });
}
} // namespace slimcv::bindings

void bind_restoration_extra(nb::module_& module) {
    module.def("restoration_extra_transfer", [](const slimcv::bindings::array& input, const RestorationShape& shape) {
        return real_dispatch(input, [&]<class T>(const T* kernel) -> slimcv::bindings::array {
            const auto kernel_shape = shape_of(input);
            slimcv::bindings::array_t<std::complex<T>> output(numpy_shape(spectrum_of(shape)));
            kernel = revalidate_dense<T>(input, kernel_shape,
                "restoration transfer input changed during allocation");
            auto* out = output.mutable_data();
            const int workers = slimcv::get_num_threads();
            {
                nb::gil_scoped_release release;
                slimcv::restoration_transfer(kernel, kernel_shape, shape, out, workers);
            }
            return output;
        });
    }, nb::arg("input").noconvert(), nb::arg("shape"));

    module.def("restoration_extra_laplacian", [](const RestorationShape& shape, bool single) -> slimcv::bindings::array {
        if (single) {
            slimcv::bindings::array_t<float> output(numpy_shape(spectrum_of(shape)));
            auto* out = output.mutable_data();
            {
                nb::gil_scoped_release release;
                slimcv::restoration_laplacian(shape, out);
            }
            return output;
        }
        slimcv::bindings::array_t<double> output(numpy_shape(spectrum_of(shape)));
        auto* out = output.mutable_data();
        {
            nb::gil_scoped_release release;
            slimcv::restoration_laplacian(shape, out);
        }
        return output;
    });

    module.def("restoration_extra_wiener", [](const slimcv::bindings::array& image, const slimcv::bindings::array& transfer,
                                              const nb::object& reg, double balance, bool clip) {
        return real_dispatch(image, [&]<class T>(const T* source) -> nb::object {
            const auto shape = shape_of(image);
            const auto spectrum = spectrum_of(shape);
            if (shape_of(transfer) != spectrum)
                throw nb::value_error("restoration spectrum shape mismatch");
            const auto* tf = dense<std::complex<T>>(transfer);
            slimcv::bindings::array reg_storage;
            const T* regularizer = nullptr;
            if (!reg.is_none()) {
                reg_storage = slimcv::bindings::cast_array(reg);
                if (shape_of(reg_storage) != spectrum)
                    throw nb::value_error("restoration regularizer shape mismatch");
                regularizer = dense<T>(reg_storage);
            }
            slimcv::bindings::array_t<T> output(numpy_shape(shape));
            source = revalidate_dense<T>(image, shape,
                "restoration wiener image changed during allocation");
            tf = revalidate_dense<std::complex<T>>(transfer, spectrum,
                "restoration wiener transfer changed during allocation");
            if (!reg.is_none()) {
                regularizer = revalidate_dense<T>(reg_storage, spectrum,
                    "restoration wiener regularizer changed during allocation");
            }
            auto* out = output.mutable_data();
            const int workers = slimcv::get_num_threads();
            bool success;
            {
                nb::gil_scoped_release release;
                success = slimcv::restoration_wiener(source, shape, tf, regularizer,
                                                       T(balance), clip, out, workers);
            }
            if (!success) return nb::none();
            return output;
        });
    }, nb::arg("image").noconvert(), nb::arg("transfer").noconvert(),
       nb::arg("reg").none(), nb::arg("balance"), nb::arg("clip"));

    module.def("restoration_extra_gibbs_forward", [](const slimcv::bindings::array& image) {
        return real_dispatch(image, [&]<class T>(const T* source) -> slimcv::bindings::array {
            const auto shape = shape_of(image);
            slimcv::bindings::array_t<std::complex<T>> output(numpy_shape(spectrum_of(shape)));
            source = revalidate_dense<T>(image, shape,
                "restoration Gibbs forward input changed during allocation");
            auto* out = output.mutable_data();
            const int workers = slimcv::get_num_threads();
            {
                nb::gil_scoped_release release;
                slimcv::restoration_gibbs_forward(source, shape, out, workers);
            }
            return output;
        });
    }, nb::arg("image").noconvert());

    module.def("restoration_extra_gibbs_inverse", [](const slimcv::bindings::array& data, const RestorationShape& shape) {
        const auto spectrum = spectrum_of(shape);
        if (shape_of(data) != spectrum)
            throw nb::value_error("restoration Gibbs spectrum shape mismatch");
        const auto inverse = [&](auto tag) -> slimcv::bindings::array {
            using T = decltype(tag);
            const auto* source = dense<std::complex<T>>(data);
            slimcv::bindings::array_t<T> output(numpy_shape(shape));
            source = revalidate_dense<std::complex<T>>(data, spectrum,
                "restoration Gibbs inverse input changed during allocation");
            auto* out = output.mutable_data();
            const int workers = slimcv::get_num_threads();
            {
                nb::gil_scoped_release release;
                slimcv::restoration_gibbs_inverse(source, shape, out, workers);
            }
            return output;
        };
        if (data.dtype().num() == slimcv::bindings::dtype::of<std::complex<float>>().num()) return inverse(float{});
        return inverse(double{});
    }, nb::arg("data").noconvert(), nb::arg("shape"));

    module.def("restoration_extra_gibbs_accumulate", [](
        const slimcv::bindings::array& data, const slimcv::bindings::array& transfer, const slimcv::bindings::array& reg,
        const slimcv::bindings::array& power, const slimcv::bindings::array& reg_power, double noise, double prior,
        const slimcv::bindings::array& normals, slimcv::bindings::array& total, std::size_t count, bool measure_delta) {
        if (data.ndim() != 2 || data.shape(0) <= 0 || data.shape(1) <= 0 ||
            !shapes_equal(data, transfer) || !shapes_equal(data, reg) ||
            !shapes_equal(data, power) || !shapes_equal(data, reg_power) || !shapes_equal(data, total) ||
            normals.ndim() != 3 || normals.shape(0) != 2 || normals.shape(1) != data.shape(0) ||
            normals.shape(2) != data.shape(1))
            throw nb::value_error("restoration Gibbs workspace shape mismatch");
        for (const auto* input : {&data, &transfer, &reg, &power, &reg_power, &normals})
            slimcv::bindings::check_array_storage(*input);
        slimcv::bindings::check_array_storage(total);
        for (const auto* input : {&data, &transfer, &reg, &power, &reg_power, &normals})
            if (spans_overlap(*input, total))
                throw nb::value_error("restoration Gibbs input and output overlap");
        const auto* draws = dense<double>(normals);
        const auto height = std::size_t(data.shape(0)), width = std::size_t(data.shape(1));
        return real_dispatch(reg, [&]<class T>(const T* regularizer) {
            using C = std::complex<T>;
            const auto [y, h, p, rp] = gibbs_inputs<T>(data, transfer, power, reg_power);
            dense<C>(total);
            auto* out = static_cast<C*>(total.mutable_data());
            nb::gil_scoped_release release;
            return slimcv::restoration_gibbs_accumulate(y, h, regularizer, p, rp,
                T(noise), T(prior), draws, height, width, count, out, measure_delta);
        });
    }, nb::arg("data").noconvert(), nb::arg("transfer").noconvert(), nb::arg("reg").noconvert(),
       nb::arg("power").noconvert(), nb::arg("reg_power").noconvert(), nb::arg("noise"),
       nb::arg("prior"), nb::arg("normals").noconvert(), nb::arg("total").noconvert(), nb::arg("count"),
       nb::arg("measure_delta") = true);

    module.def("restoration_extra_denoise_batch", [](const slimcv::bindings::array& image,
        const nb::object& interpolation, std::vector<Phase> jobs, std::size_t stride, bool masked, bool compact,
        bool bregman, double weight, double eps, int iterations,
        bool profile_or_isotropic, std::size_t buffer_elements) -> nb::object {
        return slimcv::bindings::restoration_denoise_batch_impl(
            image, interpolation, std::move(jobs), stride, masked, compact, bregman,
            weight, eps, iterations, profile_or_isotropic, buffer_elements, nullptr);
    }, nb::arg("image").noconvert(), nb::arg("interpolation").none(), nb::arg("jobs"), nb::arg("stride"), nb::arg("masked"),
       nb::arg("compact"), nb::arg("bregman"), nb::arg("weight"), nb::arg("eps"),
       nb::arg("iterations"), nb::arg("profile_or_isotropic"), nb::arg("buffer_elements"));

    module.def("restoration_extra_phase_input", &slimcv::bindings::restoration_phase_input);
    module.def("restoration_extra_phase_store", &slimcv::bindings::restoration_phase_store);

    module.def("restoration_extra_squared_error", [](const slimcv::bindings::array& image, const slimcv::bindings::array& denoised,
        Phase phase, std::size_t stride, bool modern_mean) -> nb::object {
        using namespace slimcv;
        const auto shape = shape_of(image);
        check_phase(shape, phase, stride);
        const auto expected = phase_shape(shape, phase, stride);
        if (shape_of(denoised) != expected)
            throw nb::value_error("restoration loss shape mismatch");
        const auto size = std::size_t(denoised.size());
        return real_dispatch(image, [&]<class T>(const T* input) -> nb::object {
            const auto* values = dense<T>(denoised);
            slimcv::bindings::array_t<T> squared(size);
            input = revalidate_dense<T>(image, shape,
                "restoration loss image changed during allocation");
            values = revalidate_dense<T>(denoised, expected,
                "restoration loss denoised changed during allocation");
            auto* out = squared.mutable_data();
            bool success = false;
            double mean = 0;
            const bool reduce = modern_mean && std::is_same_v<T, double>;
            {
                nb::gil_scoped_release release;
                std::fenv_t original;
                if (std::feholdexcept(&original) == 0) {
                    visit_phase(shape, phase, stride, [&](auto i, auto j) {
                        const T diff = input[i] - values[j];
                        out[j] = diff * diff;
                    });
                    success = !std::fetestexcept(FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW);
                    std::fesetenv(&original);
                }
                if (success && reduce) {
                    // Match the audited contiguous float64 NumPy sum association.
                    try {
                        const auto sum = tv_sum_contiguous({out, size, TvReductionType::float64},
                            {TvReductionProfile::numpy_254_aligned_contiguous, size});
                        double value;
                        std::memcpy(&value, &sum.bits, sizeof(value));
                        const auto count = static_cast<double>(size);
                        success = sum.fp_status == 0 &&
                            (value == 0 || value >= std::numeric_limits<double>::min() * count);
                        if (success) mean = value / count;
                    } catch (const std::invalid_argument&) {
                        // Keep NumPy's reducer for unsupported floating environments.
                        success = false;
                    }
                }
            }
            if (!success) return nb::none();
            if (reduce) return nb::float_(mean);
            return squared;
        });
    });

    module.def("restoration_extra_interpolate", [](const slimcv::bindings::array& image, std::size_t spatial_rank) {
        return real_dispatch(image, [&]<class T>(const T* source) -> slimcv::bindings::array {
            const auto shape = shape_of(image);
            slimcv::bindings::array_t<T> output(numpy_shape(shape));
            source = revalidate_dense<T>(image, shape,
                "restoration interpolate input changed during allocation");
            auto* out = output.mutable_data();
            {
                nb::gil_scoped_release release;
                slimcv::restoration_interpolate(source, shape, spatial_rank, out);
            }
            return output;
        });
    }, nb::arg("image").noconvert(), nb::arg("spatial_rank"));

    module.def("restoration_extra_interpolate_phase", [](const slimcv::bindings::array& image, Phase phase,
                                                          std::size_t stride) {
        const auto shape = shape_of(image);
        check_phase(shape, phase, stride);
        const auto height = shape[0], width = shape[1];
        return real_dispatch(image, [&]<class T>(const T* source) -> slimcv::bindings::array {
            slimcv::bindings::array_t<T> output(numpy_shape(phase_shape(shape, phase, stride)));
            source = revalidate_dense<T>(image, shape,
                "restoration interpolate phase input changed during allocation");
            auto* out = output.mutable_data();
            {
                nb::gil_scoped_release release;
                slimcv::restoration_interpolate_phase(source, height, width, phase, stride, out);
            }
            return output;
        });
    }, nb::arg("image").noconvert(), nb::arg("phase"), nb::arg("stride"));

    module.def("restoration_extra_roll", [](const slimcv::bindings::array& input, RestorationShape shift,
                                            const nb::object& accumulator, bool inverse) {
        const auto shape = shape_of(input);
        if (inverse) {
            if (shift.size() != shape.size())
                throw nb::value_error("restoration roll shift rank mismatch");
            for (std::size_t axis = 0; axis < shape.size(); ++axis) {
                if (shift[axis] >= shape[axis])
                    throw nb::value_error("restoration roll shift is not reduced");
                if (shift[axis]) shift[axis] = shape[axis] - shift[axis];
            }
        }
        return slimcv::bindings::restoration_roll_array(input, shape, shift, accumulator);
    }, nb::arg("input").noconvert(), nb::arg("shift"), nb::arg("accumulator") = nb::none(),
       nb::arg("inverse") = false);
}
