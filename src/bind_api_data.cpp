#include "bind_api_common.hpp"

#include "slimcv/contrast.hpp"
#include "slimcv/data_checkerboard.hpp"
#include "slimcv/data_shepp_logan_phantom.hpp"
#include "slimcv/gaussian_nd.hpp"
#include <nanobind/stl/string.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <memory>

namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace {

b::array checkerboard() {
    auto result = b::alloc_c_array<std::uint8_t>({slimcv::data_checkerboard_rows, slimcv::data_checkerboard_columns});
    {
        nb::gil_scoped_release release;
        if (!slimcv::data_checkerboard_u8_into(result.mutable_data(), result.size()))
            throw std::runtime_error("checkerboard generation failed");
    }
    return result;
}

b::array shepp_logan_phantom() {
    auto result = b::alloc_c_array<double>({slimcv::data_shepp_logan_phantom_rows, slimcv::data_shepp_logan_phantom_columns});
    {
        nb::gil_scoped_release release;
        if (!slimcv::data_shepp_logan_phantom_f64_into(result.mutable_data(), result.size()))
            throw std::runtime_error("phantom generation failed");
    }
    return result;
}

std::size_t element_count(std::size_t side, int rank) {
    std::size_t count = 1;
    for (int axis = 0; axis < rank; ++axis) {
        if (count > PY_SSIZE_T_MAX / sizeof(double) / side) throw nb::value_error("blob field is too large");
        count *= side;
    }
    return count;
}

b::array binary_blobs(Py_ssize_t length, double fraction, int n_dim, double volume_fraction,
                      nb::handle rng, const std::string& boundary_mode) {
    if (boundary_mode != "nearest" && boundary_mode != "wrap")
        throw nb::value_error("boundary_mode must be 'nearest' or 'wrap'");
    if (length < 1 || n_dim < 1 || n_dim > NPY_MAXDIMS) throw nb::value_error("invalid binary_blobs dimensions");
    if (!(volume_fraction >= 0 && volume_fraction <= 1)) throw nb::value_error("volume_fraction must be in [0, 1]");
    if (!(fraction > 0) || !std::isfinite(fraction)) throw nb::value_error("blob_size_fraction must be finite and positive");
    if (fraction * length < 0.1) {
        if (PyErr_WarnEx(PyExc_RuntimeWarning, "Clamping the blob size to 0.1 pixels", 1) < 0) throw nb::python_error();
        fraction = 0.1 / length;
    }
    const auto pixels = element_count(length, n_dim);
    const double across = std::max(1., std::floor(1. / fraction));
    if (across >= double(PY_SSIZE_T_MAX)) throw nb::value_error("too many blob seeds");
    const auto seeds = element_count(static_cast<std::size_t>(across), n_dim);
    const double sigma = .25 * length * fraction;
    const double radius = std::floor(4. * sigma + .5);
    if (radius >= double(PY_SSIZE_T_MAX / (2 * sizeof(double)))) throw nb::value_error("Gaussian kernel is too large");
    const auto half = static_cast<Py_ssize_t>(radius);
    auto exponents = b::alloc_c_array<double>({2 * half + 1});
    const double inv = -.5 / (sigma * sigma);
    for (Py_ssize_t x = -half; x <= half; ++x)
        exponents.mutable_data()[x + half] = inv * (double(x) * double(x));
    // A last-bit change to a coefficient can move tied pixels across the
    // percentile. Use the NumPy runtime's native exp and pairwise reduction.
    auto weights = b::as_c_array<double>(nb::module_::import_("numpy").attr("exp")(exponents));
    const double sum = nb::cast<double>(weights.attr("sum")());
    for (Py_ssize_t i = 0; i < weights.size(); ++i) weights.mutable_data()[i] /= sum;

    // Consume the caller's NumPy bit generator in axis-major order, just as
    // a C-contiguous random((n_dim, n_points)) draw would.
    nb::object random = nb::module_::import_("numpy.random").attr("default_rng")(rng).attr("random");
    std::vector<std::size_t> offsets(seeds);
    for (int axis = 0; axis < n_dim; ++axis) {
        auto samples = b::as_c_array<double>(random(seeds));
        if (samples.ndim() != 1 || std::size_t(samples.size()) != seeds)
            throw nb::value_error("random generator returned an unexpected shape");
        for (std::size_t i = 0; i < seeds; ++i) {
            const double pos = samples.data()[i] * length;
            if (!(pos >= 0 && pos < length)) throw nb::value_error("invalid random seed coordinate");
            offsets[i] = offsets[i] * length + static_cast<std::size_t>(pos);
        }
    }
    std::vector<std::size_t> shape(n_dim, length);
    auto result = b::alloc_c_array<bool>(std::vector<Py_ssize_t>(n_dim, length));
    auto* output = result.mutable_data();
    const auto border = boundary_mode == "nearest" ? slimcv::GaussianBorder::nearest : slimcv::GaussianBorder::wrap;
    {
        nb::gil_scoped_release release;
        std::vector<double> mask(pixels), field(pixels);
        for (auto pos : offsets) mask[pos] = 1;
        slimcv::gaussian_nd_uniform_into(mask.data(), field.data(), slimcv::PixelType::float64, slimcv::PixelType::float64,
                                         shape.data(), shape.size(), weights.data(), weights.size(), border, 0);
        slimcv::ContrastView view;
        view.data = field.data();
        view.shape = shape;
        view.strides.resize(n_dim);
        std::ptrdiff_t stride = sizeof(double);
        for (int axis = n_dim - 1; axis >= 0; --axis) {
            view.strides[axis] = stride;
            stride *= length;
        }
        const double percentile = 100 * (1 - volume_fraction);
        const double rank = double(pixels - 1) * (percentile / 100);
        std::array<double, 2> thresholds;
        if (!slimcv::contrast_percentiles(view, {rank, rank}, thresholds))
            throw std::runtime_error("binary_blobs percentile failed");
        for (std::size_t i = 0; i < pixels; ++i) output[i] = field[i] >= thresholds[0];
    }
    return result;
}

struct FileHashCache {
    nb::object sha256;
    nb::object sha512;
    nb::object blake2b;
    nb::object blake2s;
    nb::object openssl_new;
    nb::object file_io;
    nb::frozenset md_names;
    bool initialized = false;

    void ensure_init() {
        if (initialized) return;
        auto openssl = nb::module_::import_("_hashlib");
        openssl_new = openssl.attr("new");
        md_names = nb::cast<nb::frozenset>(openssl.attr("openssl_md_meth_names"));
        if (nb::hasattr(openssl, "openssl_sha256")) sha256 = openssl.attr("openssl_sha256");
        if (nb::hasattr(openssl, "openssl_sha512")) sha512 = openssl.attr("openssl_sha512");
        initialized = true;
    }
};

struct FileGuard {
    std::FILE* fp = nullptr;
    ~FileGuard() {
        if (fp) std::fclose(fp);
    }
};

struct PyFileGuard {
    nb::object file;
    void close() {
        if (file.is_valid()) {
            nb::object f = std::move(file);
            f.attr("close")();
        }
    }
    ~PyFileGuard() {
        if (file.is_valid()) {
#if PY_VERSION_HEX >= 0x030C0000
            PyObject* exc = PyErr_GetRaisedException();
            PyObject* res = PyObject_CallMethod(file.ptr(), "close", nullptr);
            Py_XDECREF(res);
            PyErr_Clear();
            PyErr_SetRaisedException(exc);
#else
            PyObject *et = nullptr, *ev = nullptr, *etb = nullptr;
            PyErr_Fetch(&et, &ev, &etb);
            PyObject* res = PyObject_CallMethod(file.ptr(), "close", nullptr);
            Py_XDECREF(res);
            PyErr_Clear();
            PyErr_Restore(et, ev, etb);
#endif
        }
    }
};

#ifdef _WIN32
struct PyMemGuard {
    wchar_t* ptr = nullptr;
    ~PyMemGuard() {
        if (ptr) PyMem_Free(ptr);
    }
};
#endif

std::string file_hash(FileHashCache& cache, nb::handle fname, const std::string& alg) {
    cache.ensure_init();
    nb::object hasher;
    if (alg == "sha256") {
        hasher = cache.sha256.is_valid() ? cache.sha256() : cache.openssl_new("sha256");
    } else if (alg == "sha512") {
        hasher = cache.sha512.is_valid() ? cache.sha512() : cache.openssl_new("sha512");
    } else if (alg == "blake2b") {
        if (!cache.blake2b.is_valid()) cache.blake2b = nb::module_::import_("_blake2").attr("blake2b");
        hasher = cache.blake2b();
    } else if (alg == "blake2s") {
        if (!cache.blake2s.is_valid()) cache.blake2s = nb::module_::import_("_blake2").attr("blake2s");
        hasher = cache.blake2s();
    } else {
        if (!cache.md_names.contains(alg))
            throw nb::value_error(("Algorithm '" + alg + "' not available in hashlib").c_str());
        hasher = cache.openssl_new(alg);
    }

    nb::object update = hasher.attr("update");
    constexpr std::size_t kChunk = 262144;

    if (!PyLong_Check(fname.ptr())) {
        PyObject* fspath_raw = PyOS_FSPath(fname.ptr());
        if (!fspath_raw) throw nb::python_error();
        nb::object fspath = nb::steal<nb::object>(fspath_raw);

        FileGuard guard;
        bool use_native = false;
#ifdef _WIN32
        if (PyUnicode_Check(fspath.ptr())) {
            use_native = true;
            PyMemGuard wpath{PyUnicode_AsWideCharString(fspath.ptr(), nullptr)};
            if (!wpath.ptr) throw nb::python_error();
#ifdef _MSC_VER
            const errno_t err = _wfopen_s(&guard.fp, wpath.ptr, L"rb");
            if (err != 0 || !guard.fp) {
                errno = err;
                PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, fspath.ptr());
                throw nb::python_error();
            }
#else
            guard.fp = _wfopen(wpath.ptr, L"rb");
            if (!guard.fp) {
                PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, fspath.ptr());
                throw nb::python_error();
            }
#endif
        }
#else
        use_native = true;
        PyObject* fsbytes_raw = nullptr;
        if (!PyUnicode_FSConverter(fspath.ptr(), &fsbytes_raw)) throw nb::python_error();
        nb::object fsbytes = nb::steal<nb::object>(fsbytes_raw);
        guard.fp = std::fopen(PyBytes_AS_STRING(fsbytes.ptr()), "rb");
        if (!guard.fp) {
            PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, fspath.ptr());
            throw nb::python_error();
        }
#endif
        if (use_native) {
            std::unique_ptr<char[]> buf(new char[kChunk]);
            while (true) {
                std::size_t n = 0;
                int read_err = 0;
                {
                    nb::gil_scoped_release release;
                    errno = 0;
                    n = std::fread(buf.get(), 1, kChunk, guard.fp);
                    if (n < kChunk && std::ferror(guard.fp)) read_err = errno ? errno : EIO;
                }
                if (n > 0) {
                    PyObject* mv_raw = PyMemoryView_FromMemory(buf.get(), static_cast<Py_ssize_t>(n), PyBUF_READ);
                    if (!mv_raw) throw nb::python_error();
                    PyObject* res = PyObject_CallOneArg(update.ptr(), mv_raw);
                    Py_DECREF(mv_raw);
                    if (!res) throw nb::python_error();
                    Py_DECREF(res);
                }
                if (n < kChunk) {
                    if (read_err) {
                        errno = read_err;
                        PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, fspath.ptr());
                        throw nb::python_error();
                    }
                    break;
                }
            }
            std::fclose(guard.fp);
            guard.fp = nullptr;
            return nb::cast<std::string>(hasher.attr("hexdigest")());
        }
    }

    if (!cache.file_io.is_valid()) cache.file_io = nb::module_::import_("_io").attr("FileIO");
    PyFileGuard py_guard{cache.file_io(fname, "rb")};
    nb::object read = py_guard.file.attr("read");
    while (true) {
        auto chunk = nb::cast<nb::bytes>(read(static_cast<Py_ssize_t>(kChunk)));
        if (!chunk.size()) break;
        PyObject* res = PyObject_CallOneArg(update.ptr(), chunk.ptr());
        if (!res) throw nb::python_error();
        Py_DECREF(res);
    }
    py_guard.close();
    return nb::cast<std::string>(hasher.attr("hexdigest")());
}
} // namespace

void bind_api_data(nb::module_& m) {
    using namespace nb::literals;
    auto sub = m.def_submodule("data");
    sub.attr("__file__") = nb::none();
    sub.def("binary_blobs", &binary_blobs, "length"_a = 512, "blob_size_fraction"_a = 0.1, "n_dim"_a = 2,
            "volume_fraction"_a = 0.5, "rng"_a = nb::none(), nb::kw_only(), "boundary_mode"_a = "nearest");
    sub.def("checkerboard", &checkerboard);
    sub.def("shepp_logan_phantom", &shepp_logan_phantom);
    auto hash_cache = std::make_shared<FileHashCache>();
    sub.def("file_hash",
            [hash_cache](nb::handle fname, const std::string& alg) { return file_hash(*hash_cache, fname, alg); },
            "fname"_a, "alg"_a = "sha256");
    sub.attr("__all__") = nb::make_tuple("binary_blobs", "checkerboard", "shepp_logan_phantom", "file_hash");
}
