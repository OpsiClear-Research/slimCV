#pragma once
#include "bind_numpy.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv::bindings {
namespace nb = nanobind;

// Metadata-only construction and validation. Unknown allocation owners remain
// an explicit provider boundary; a known owner with escaping bytes is rejected.
// Strong references and direct ndarray C metadata never call Python .base.
class LiU16Intake {
    struct Stamp {
        array arr;
        void* data;
        PyObject* base;
        PyObject* dt;
        int flags;
        Py_ssize_t itemsize;
        std::vector<Py_ssize_t> shape, strides;
    };
    std::vector<nb::object> owners_;
    std::vector<Stamp> stamps_;
    std::uintptr_t allocation_ = 0;
    std::size_t allocation_bytes_ = 0, count_ = 0;
    bool supported_ = false, swap_ = false;

    static std::size_t count(const Stamp& stamp) {
        for (auto length : stamp.shape)
            if (length < 0) throw nb::value_error("Li uint16 negative array dimension");
        if (std::find(stamp.shape.begin(), stamp.shape.end(), 0) != stamp.shape.end()) return 0;
        std::size_t total = 1;
        for (auto length : stamp.shape) {
            if (std::size_t(length) > std::numeric_limits<std::size_t>::max() / total)
                throw nb::value_error("Li uint16 array dimensions overflow");
            total *= std::size_t(length);
        }
        return total;
    }

public:
    static constexpr std::size_t maximum_samples = 2147483647;

    explicit LiU16Intake(const array& image) {
        if (image.dtype().kind() != 'u' || image.itemsize() != 2)
            throw nb::type_error("Li uint16 intake requires uint16 storage");
        const char order = image.dtype().byteorder();
        const std::uint16_t native = 1;
        const bool little = *reinterpret_cast<const unsigned char*>(&native) != 0;
        swap_ = order == '>' ? little : order == '<' ? !little : false;
        nb::object current = image;
        for (unsigned depth = 0; depth < 64; ++depth) {
            if (std::any_of(owners_.begin(), owners_.end(), [&](const auto& owner) { return owner.ptr() == current.ptr(); }))
                throw nb::value_error("Li uint16 array owner cycle");
            owners_.push_back(current);
            if (!nb::isinstance<array>(current)) return;
            auto cur = nb::borrow<array>(current);
            const auto* raw = cur.array_ptr();
            PyObject* base_ptr = PyArray_BASE(raw);
            int cur_flags = PyArray_FLAGS(raw);
            void* cur_data = PyArray_DATA(raw);
            Stamp stamp{cur, cur_data, base_ptr, reinterpret_cast<PyObject*>(PyArray_DESCR(raw)), cur_flags,
                        cur.itemsize(), {}, {}};
            for (Py_ssize_t axis = 0; axis < cur.ndim(); ++axis) {
                stamp.shape.push_back(cur.shape(axis));
                stamp.strides.push_back(cur.strides(axis));
            }
            stamps_.push_back(std::move(stamp));
            if (base_ptr) { current = nb::borrow<nb::object>(base_ptr); continue; }
            if (!(cur_flags & NPY_ARRAY_OWNDATA) ||
                !(cur_flags & (array::c_style | array::f_style))) return;
            const auto root_count = count(stamps_.back());
            if (cur.itemsize() < 0 || (root_count && std::size_t(cur.itemsize()) > std::numeric_limits<std::size_t>::max() / root_count))
                throw nb::value_error("Li uint16 root allocation size overflows");
            allocation_ = reinterpret_cast<std::uintptr_t>(cur_data);
            allocation_bytes_ = root_count * std::size_t(cur.itemsize());
            count_ = count(stamps_.front());
            supported_ = true;
            validate();
            if (count_ > maximum_samples) supported_ = false;
            return;
        }
        throw nb::value_error("Li uint16 array owner chain exceeds bound");
    }

    bool supported() const noexcept { return supported_; }
    std::size_t size() const noexcept { return count_; }

    void validate() const {
        if (!supported_) return;
        const auto limit = std::numeric_limits<std::uintptr_t>::max();
        if (allocation_bytes_ && !allocation_)
            throw nb::value_error("Li uint16 nonempty root has null storage");
        if (allocation_bytes_ > limit - allocation_)
            throw nb::value_error("Li uint16 root allocation address overflows");
        for (const auto& stamp : stamps_) {
            const auto* raw = stamp.arr.array_ptr();
            if (PyArray_DATA(raw) != stamp.data || PyArray_BASE(raw) != stamp.base ||
                reinterpret_cast<PyObject*>(PyArray_DESCR(raw)) != stamp.dt ||
                PyArray_FLAGS(raw) != stamp.flags || stamp.arr.itemsize() != stamp.itemsize ||
                stamp.arr.ndim() != Py_ssize_t(stamp.shape.size()))
                throw nb::value_error("Li uint16 owner metadata changed during admission");
            for (Py_ssize_t axis = 0; axis < stamp.arr.ndim(); ++axis)
                if (stamp.arr.shape(axis) != stamp.shape[std::size_t(axis)] || stamp.arr.strides(axis) != stamp.strides[std::size_t(axis)])
                    throw nb::value_error("Li uint16 owner metadata changed during admission");
            if (!count(stamp)) continue;
            std::uintptr_t negative = 0, positive = 0;
            for (std::size_t axis = 0; axis < stamp.shape.size(); ++axis) {
                const auto stride = stamp.strides[axis];
                const auto magnitude = stride < 0 ? std::uintptr_t(-(stride + 1)) + 1 : std::uintptr_t(stride);
                const auto length = std::uintptr_t(stamp.shape[axis] - 1);
                auto& extent = stride < 0 ? negative : positive;
                if (length && magnitude > (limit - extent) / length)
                    throw nb::value_error("Li uint16 byte extent overflows");
                extent += length * magnitude;
            }
            if (stamp.itemsize < 0) throw nb::value_error("Li uint16 negative element size");
            const auto pointer = reinterpret_cast<std::uintptr_t>(stamp.data);
            const auto itemsize = std::uintptr_t(stamp.itemsize);
            if (negative > pointer || positive > limit - pointer || itemsize > limit - pointer - positive ||
                pointer - negative < allocation_ || pointer + positive + itemsize > allocation_ + allocation_bytes_)
                throw nb::value_error("Li uint16 view escapes its current owner allocation");
        }
    }

    // Call only after validate(), retaining this object across released-GIL work.
    // All indexing uses stored metadata; no Python API or conversion provider.
    std::vector<std::uint16_t> copy_logical() const {
        if (!supported_) throw std::logic_error("unsupported Li uint16 owner");
        std::vector<std::uint16_t> output(count_);
        const auto& view = stamps_.front();
        const auto origin = reinterpret_cast<std::uintptr_t>(view.data);
        for (std::size_t index = 0; index < count_; ++index) {
            auto remaining = index;
            std::uintptr_t positive = 0, negative = 0;
            for (std::size_t axis = view.shape.size(); axis-- > 0;) {
                const auto coordinate = remaining % std::size_t(view.shape[axis]);
                remaining /= std::size_t(view.shape[axis]);
                const auto stride = view.strides[axis];
                if (stride < 0) negative += coordinate * (std::uintptr_t(-(stride + 1)) + 1);
                else positive += coordinate * std::uintptr_t(stride);
            }
            std::uint16_t value;
            std::memcpy(&value, reinterpret_cast<const void*>(origin + positive - negative), sizeof(value));
            output[index] = swap_ ? std::uint16_t((value >> 8) | (value << 8)) : value;
        }
        return output;
    }
};
} // namespace slimcv::bindings
