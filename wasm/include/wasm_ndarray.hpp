#pragma once

#include "slimcv/convert.hpp"
#include "slimcv/image.hpp"
#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace slimcv::wasm {

enum class WasmDType : int {
    Bool = 0,
    UInt8 = 1,
    Int8 = 2,
    UInt16 = 3,
    Int16 = 4,
    UInt32 = 5,
    Int32 = 6,
    UInt64 = 7,
    Int64 = 8,
    Float32 = 9,
    Float64 = 10,
    Complex64 = 11,
    Complex128 = 12,
};

inline std::size_t dtype_size(WasmDType dt) {
    switch (dt) {
        case WasmDType::Bool:
        case WasmDType::UInt8:
        case WasmDType::Int8: return 1;
        case WasmDType::UInt16:
        case WasmDType::Int16: return 2;
        case WasmDType::UInt32:
        case WasmDType::Int32:
        case WasmDType::Float32: return 4;
        case WasmDType::UInt64:
        case WasmDType::Int64:
        case WasmDType::Float64:
        case WasmDType::Complex64: return 8;
        case WasmDType::Complex128: return 16;
    }
    throw std::invalid_argument("Unsupported WasmDType");
}

inline std::pair<double, double> real_dtype_bounds(WasmDType dt) {
    switch (dt) {
        case WasmDType::Bool: return {0.0, 1.0};
        case WasmDType::UInt8: return {0.0, 255.0};
        case WasmDType::Int8: return {-128.0, 127.0};
        case WasmDType::UInt16: return {0.0, 65535.0};
        case WasmDType::Int16: return {-32768.0, 32767.0};
        case WasmDType::UInt32: return {0.0, 4294967295.0};
        case WasmDType::Int32: return {-2147483648.0, 2147483647.0};
        case WasmDType::UInt64: return {0.0, 18446744073709551615.0};
        case WasmDType::Int64: return {-9223372036854775808.0, 9223372036854775807.0};
        case WasmDType::Float32:
        case WasmDType::Float64: return {-1.0, 1.0};
        default: throw std::invalid_argument("Unsupported dtype");
    }
}

inline PixelType to_pixel_type(WasmDType dt) {
    switch (dt) {
        case WasmDType::Bool: return PixelType::boolean;
        case WasmDType::UInt8: return PixelType::uint8;
        case WasmDType::Int8: return PixelType::int8;
        case WasmDType::UInt16: return PixelType::uint16;
        case WasmDType::Int16: return PixelType::int16;
        case WasmDType::UInt32: return PixelType::uint32;
        case WasmDType::Int32: return PixelType::int32;
        case WasmDType::UInt64: return PixelType::uint64;
        case WasmDType::Int64: return PixelType::int64;
        case WasmDType::Float32: return PixelType::float32;
        case WasmDType::Float64: return PixelType::float64;
        case WasmDType::Complex64:
        case WasmDType::Complex128:
            throw std::invalid_argument("Complex dtype has no real PixelType");
    }
    throw std::invalid_argument("Unsupported WasmDType");
}

inline WasmDType from_pixel_type(PixelType pt) {
    switch (pt) {
        case PixelType::boolean: return WasmDType::Bool;
        case PixelType::uint8: return WasmDType::UInt8;
        case PixelType::int8: return WasmDType::Int8;
        case PixelType::uint16: return WasmDType::UInt16;
        case PixelType::int16: return WasmDType::Int16;
        case PixelType::uint32: return WasmDType::UInt32;
        case PixelType::int32: return WasmDType::Int32;
        case PixelType::uint64: return WasmDType::UInt64;
        case PixelType::int64: return WasmDType::Int64;
        case PixelType::float32: return WasmDType::Float32;
        case PixelType::float64: return WasmDType::Float64;
    }
    throw std::invalid_argument("Unsupported PixelType");
}

template <typename T> constexpr WasmDType cpp_dtype();
template <> inline constexpr WasmDType cpp_dtype<bool>() { return WasmDType::Bool; }
template <> inline constexpr WasmDType cpp_dtype<std::uint8_t>() { return WasmDType::UInt8; }
template <> inline constexpr WasmDType cpp_dtype<std::int8_t>() { return WasmDType::Int8; }
template <> inline constexpr WasmDType cpp_dtype<std::uint16_t>() { return WasmDType::UInt16; }
template <> inline constexpr WasmDType cpp_dtype<std::int16_t>() { return WasmDType::Int16; }
template <> inline constexpr WasmDType cpp_dtype<std::uint32_t>() { return WasmDType::UInt32; }
template <> inline constexpr WasmDType cpp_dtype<std::int32_t>() { return WasmDType::Int32; }
template <> inline constexpr WasmDType cpp_dtype<std::uint64_t>() { return WasmDType::UInt64; }
template <> inline constexpr WasmDType cpp_dtype<std::int64_t>() { return WasmDType::Int64; }
template <> inline constexpr WasmDType cpp_dtype<float>() { return WasmDType::Float32; }
template <> inline constexpr WasmDType cpp_dtype<double>() { return WasmDType::Float64; }
template <> inline constexpr WasmDType cpp_dtype<std::complex<float>>() { return WasmDType::Complex64; }
template <> inline constexpr WasmDType cpp_dtype<std::complex<double>>() { return WasmDType::Complex128; }

inline std::size_t checked_numel(const std::vector<std::size_t>& shape) {
    std::size_t n = 1;
    for (std::size_t d : shape) {
        if (d == 0) return 0;
        if (n > std::numeric_limits<std::size_t>::max() / d) {
            throw std::overflow_error("Array element count overflows size_t");
        }
        n *= d;
    }
    return n;
}

inline std::vector<std::ptrdiff_t> c_ptrdiff_byte_strides(const std::vector<std::size_t>& shape, std::size_t itemsize) {
    std::vector<std::ptrdiff_t> strides(shape.size(), static_cast<std::ptrdiff_t>(itemsize));
    std::size_t step = itemsize;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = static_cast<std::ptrdiff_t>(step);
        step *= shape[i];
    }
    return strides;
}

inline std::vector<std::size_t> c_element_strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    for (std::size_t i = shape.size(); i-- > 1;) {
        strides[i - 1] = strides[i] * shape[i];
    }
    return strides;
}

inline std::vector<std::size_t> cast_shape(const std::vector<double>& shape_js) {
    std::vector<std::size_t> out;
    out.reserve(shape_js.size());
    for (double v : shape_js) {
        if (v < 0 || v > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
            throw std::invalid_argument("Invalid negative or overflowing shape axis");
        }
        out.push_back(static_cast<std::size_t>(v));
    }
    return out;
}

// 16-byte aligned uninitialized byte buffer preserving std::vector<std::uint8_t> source compatibility
// (.data(), .size(), .empty(), .resize(n), std::swap) without zero-initializing allocated memory.
class AlignedByteBuffer {
public:
    static constexpr std::size_t kAlignment = 16;

    AlignedByteBuffer() noexcept = default;

    ~AlignedByteBuffer() {
        deallocate();
    }

    AlignedByteBuffer(const AlignedByteBuffer& other) {
        if (other.size_ > 0) {
            ptr_ = allocate_aligned(other.size_);
            size_ = other.size_;
            cap_ = other.size_;
            std::memcpy(ptr_, other.ptr_, size_);
        }
    }

    AlignedByteBuffer& operator=(const AlignedByteBuffer& other) {
        if (this == &other) return *this;
        if (other.size_ > cap_) {
            std::uint8_t* next = allocate_aligned(other.size_);
            deallocate();
            ptr_ = next;
            cap_ = other.size_;
        }
        size_ = other.size_;
        if (size_ > 0) {
            std::memcpy(ptr_, other.ptr_, size_);
        }
        return *this;
    }

    AlignedByteBuffer(AlignedByteBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), cap_(other.cap_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
    }

    AlignedByteBuffer& operator=(AlignedByteBuffer&& other) noexcept {
        if (this != &other) {
            deallocate();
            ptr_ = other.ptr_;
            size_ = other.size_;
            cap_ = other.cap_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    void swap(AlignedByteBuffer& other) noexcept {
        std::swap(ptr_, other.ptr_);
        std::swap(size_, other.size_);
        std::swap(cap_, other.cap_);
    }

    friend void swap(AlignedByteBuffer& a, AlignedByteBuffer& b) noexcept {
        a.swap(b);
    }

    void resize(std::size_t n) {
        if (n <= cap_) {
            size_ = n;
            return;
        }
        const std::size_t new_cap = (cap_ == 0) ? n : std::max(n, cap_ * 2);
        std::uint8_t* next = allocate_aligned(new_cap);
        if (ptr_ && size_ > 0) {
            std::memcpy(next, ptr_, size_);
        }
        deallocate();
        ptr_ = next;
        size_ = n;
        cap_ = new_cap;
    }

    void clear() noexcept { size_ = 0; }
    std::uint8_t* data() noexcept { return ptr_; }
    const std::uint8_t* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    std::uint8_t& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const std::uint8_t& operator[](std::size_t i) const noexcept { return ptr_[i]; }
    std::uint8_t* begin() noexcept { return ptr_; }
    std::uint8_t* end() noexcept { return ptr_ + size_; }
    const std::uint8_t* begin() const noexcept { return ptr_; }
    const std::uint8_t* end() const noexcept { return ptr_ + size_; }

private:
    static std::uint8_t* allocate_aligned(std::size_t n) {
        return static_cast<std::uint8_t*>(::operator new(n, std::align_val_t{kAlignment}));
    }

    void deallocate() noexcept {
        if (ptr_) {
            ::operator delete(ptr_, std::align_val_t{kAlignment});
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    std::uint8_t* ptr_ = nullptr;
    std::size_t size_ = 0;
    std::size_t cap_ = 0;
};

// Contiguous owning array exposed across Embind by std::shared_ptr or value.
// Aligned to 16 bytes for WASM SIMD128 & double operations without zero-initializing outputs.
struct WasmArray {
    WasmDType dtype = WasmDType::Float64;
    std::vector<std::size_t> shape;
    AlignedByteBuffer bytes;

    WasmArray() = default;

    WasmArray(WasmDType dt, std::vector<std::size_t> sh)
        : dtype(dt), shape(std::move(sh)) {
        const std::size_t n = checked_numel(shape);
        const std::size_t b = dtype_size(dtype);
        if (n > 0 && n > std::numeric_limits<std::size_t>::max() / b) {
            throw std::overflow_error("Array byte size overflows size_t");
        }
        bytes.resize(n * b);
    }

    template <typename T>
    static WasmArray create(std::vector<std::size_t> sh) {
        return WasmArray(cpp_dtype<T>(), std::move(sh));
    }

    template <typename T>
    static WasmArray from_vector(const std::vector<T>& vec, std::vector<std::size_t> sh) {
        WasmArray arr = create<T>(std::move(sh));
        if (arr.numel() != vec.size()) {
            throw std::invalid_argument("Shape does not match vector size");
        }
        if (!vec.empty()) {
            std::memcpy(arr.bytes.data(), vec.data(), vec.size() * sizeof(T));
        }
        return arr;
    }

    std::size_t ndim() const { return shape.size(); }
    std::size_t numel() const { return checked_numel(shape); }
    std::size_t byte_length() const { return bytes.size(); }

    // Safe 32-bit integer getters for JS TypedArray copy
    std::uintptr_t data_ptr() const {
        return reinterpret_cast<std::uintptr_t>(bytes.data());
    }
    int dtype_code() const { return static_cast<int>(dtype); }
    double shape_at(std::size_t i) const {
        if (i >= shape.size()) {
            throw std::out_of_range("WasmArray::shape_at index out of bounds");
        }
        return static_cast<double>(shape[i]);
    }
    std::vector<double> shape_js() const {
        std::vector<double> s;
        s.reserve(shape.size());
        for (std::size_t d : shape) s.push_back(static_cast<double>(d));
        return s;
    }

    int meta_into(std::uintptr_t meta_ptr, std::size_t max_dims) const noexcept {
        if (meta_ptr == 0 || shape.size() > max_dims) {
            return -1;
        }
        auto* meta = reinterpret_cast<double*>(meta_ptr);
        meta[0] = static_cast<double>(dtype_code());
        meta[1] = static_cast<double>(shape.size());
        meta[2] = static_cast<double>(data_ptr());
        meta[3] = static_cast<double>(byte_length());
        meta[4] = static_cast<double>(numel());
        for (std::size_t i = 0; i < shape.size(); ++i) {
            meta[5 + i] = static_cast<double>(shape[i]);
        }
        return static_cast<int>(shape.size());
    }

    template <typename T> T* mut_ptr() {
        return reinterpret_cast<T*>(bytes.data());
    }
    template <typename T> const T* ptr() const {
        return reinterpret_cast<const T*>(bytes.data());
    }
};

// Lightweight non-owning view of caller's WASM heap input buffer passed from JS.
struct WasmInputView {
    const void* ptr = nullptr;
    WasmDType dtype = WasmDType::Float64;
    std::vector<std::size_t> shape;
    std::size_t n = 0;

    static WasmInputView from_wasm_heap(std::uintptr_t addr, int dtype_code, const std::vector<double>& shape_js) {
        WasmInputView v;
        v.dtype = static_cast<WasmDType>(dtype_code);
        v.shape = cast_shape(shape_js);
        v.n = checked_numel(v.shape);
        v.ptr = reinterpret_cast<const void*>(addr);
        if (v.n > 0 && !v.ptr) {
            throw std::invalid_argument("Null WASM buffer pointer for non-empty array");
        }
        return v;
    }

    template <typename T> const T* as_typed() const {
        return static_cast<const T*>(ptr);
    }

    WasmArray to_owned() const {
        WasmArray out(dtype, shape);
        if (!out.bytes.empty() && ptr) {
            std::memcpy(out.bytes.data(), ptr, out.bytes.size());
        }
        return out;
    }
};

// Convert any real input buffer into typed vector<T> cleanly (numeric cast or normalize? Raw numeric cast).
template <typename OutT>
inline std::vector<OutT> copy_cast_real(const void* src, std::size_t count, WasmDType src_dt) {
    std::vector<OutT> dst(count);
    if (count == 0) return dst;
    switch (src_dt) {
        case WasmDType::Bool:
        case WasmDType::UInt8: {
            const auto* p = static_cast<const std::uint8_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::Int8: {
            const auto* p = static_cast<const std::int8_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::UInt16: {
            const auto* p = static_cast<const std::uint16_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::Int16: {
            const auto* p = static_cast<const std::int16_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::UInt32: {
            const auto* p = static_cast<const std::uint32_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::Int32: {
            const auto* p = static_cast<const std::int32_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::UInt64: {
            const auto* p = static_cast<const std::uint64_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::Int64: {
            const auto* p = static_cast<const std::int64_t*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::Float32: {
            const auto* p = static_cast<const float*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        case WasmDType::Float64: {
            const auto* p = static_cast<const double*>(src);
            for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<OutT>(p[i]);
            break;
        }
        default:
            throw std::invalid_argument("Expected real numeric dtype");
    }
    return dst;
}

// Zero-copy typed view over WasmInputView when dtype already matches T;
// falls back to copy_cast_real<T> only when numeric conversion is required.
template <typename T>
class ConstTypedView {
public:
    ConstTypedView() noexcept = default;

    explicit ConstTypedView(const WasmInputView& view) {
        if (view.dtype == cpp_dtype<T>()) {
            ptr_ = view.as_typed<T>();
            len_ = view.n;
        } else {
            if constexpr (std::is_same_v<T, std::complex<float>> ||
                          std::is_same_v<T, std::complex<double>>) {
                throw std::invalid_argument("Complex dtype mismatch");
            } else {
                owned_ = copy_cast_real<T>(view.ptr, view.n, view.dtype);
                ptr_ = owned_.data();
                len_ = owned_.size();
            }
        }
    }

    ConstTypedView(const ConstTypedView& other)
        : owned_(other.owned_), len_(other.len_) {
        ptr_ = owned_.empty() ? other.ptr_ : owned_.data();
    }

    ConstTypedView& operator=(const ConstTypedView& other) {
        if (this != &other) {
            owned_ = other.owned_;
            len_ = other.len_;
            ptr_ = owned_.empty() ? other.ptr_ : owned_.data();
        }
        return *this;
    }

    ConstTypedView(ConstTypedView&& other) noexcept
        : owned_(std::move(other.owned_)), len_(other.len_) {
        ptr_ = owned_.empty() ? other.ptr_ : owned_.data();
        other.ptr_ = nullptr;
        other.len_ = 0;
    }

    ConstTypedView& operator=(ConstTypedView&& other) noexcept {
        if (this != &other) {
            owned_ = std::move(other.owned_);
            len_ = other.len_;
            ptr_ = owned_.empty() ? other.ptr_ : owned_.data();
            other.ptr_ = nullptr;
            other.len_ = 0;
        }
        return *this;
    }

    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return len_; }
    bool empty() const noexcept { return len_ == 0; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }
    const T* begin() const noexcept { return ptr_; }
    const T* end() const noexcept { return ptr_ + len_; }

private:
    std::vector<T> owned_{};
    const T* ptr_ = nullptr;
    std::size_t len_ = 0;
};

template <typename T>
inline ConstTypedView<T> view_as_const(const WasmInputView& view) {
    return ConstTypedView<T>(view);
}

} // namespace slimcv::wasm
