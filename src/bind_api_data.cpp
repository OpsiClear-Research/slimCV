#include "bind_api_common.hpp"

#include "slimcv/contrast.hpp"
#include "slimcv/data_checkerboard.hpp"
#include "slimcv/data_loaders_a.hpp"
#include "slimcv/data_shepp_logan_phantom.hpp"
#include "slimcv/gaussian_nd.hpp"
#include <nanobind/stl/string.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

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

// Streaming form of the SHA-256/512 compression used in wasm_io_data_future.
// SHA-256 uses the high 32 bits of the first 64 SHA-512 round constants.
constexpr std::uint64_t round_constants[]{
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

template<class Word> class Sha2 {
    static constexpr bool wide = sizeof(Word) == 8;
    static constexpr std::size_t block_size = 16 * sizeof(Word);
    static constexpr unsigned rounds = wide ? 80 : 64;
    std::array<Word, 8> state{};
    std::array<std::uint8_t, block_size> tail{};
    std::uint64_t total = 0;

    static constexpr Word word(std::uint64_t x) { return static_cast<Word>(wide ? x : x >> 32); }

    void compress(const std::uint8_t* block) {
        std::array<Word, rounds> w{};
        for (unsigned i = 0; i < 16; ++i)
            for (unsigned j = 0; j < sizeof(Word); ++j) w[i] = (w[i] << 8) | block[i * sizeof(Word) + j];
        for (unsigned i = 16; i < rounds; ++i) {
            const Word x = w[i - 15], y = w[i - 2];
            const Word s0 = std::rotr(x, wide ? 1 : 7) ^ std::rotr(x, wide ? 8 : 18) ^ (x >> (wide ? 7 : 3));
            const Word s1 = std::rotr(y, wide ? 19 : 17) ^ std::rotr(y, wide ? 61 : 19) ^ (y >> (wide ? 6 : 10));
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (unsigned i = 0; i < rounds; ++i) {
            const Word s1 = std::rotr(e, wide ? 14 : 6) ^ std::rotr(e, wide ? 18 : 11) ^ std::rotr(e, wide ? 41 : 25);
            const Word t1 = h + s1 + ((e & f) ^ (~e & g)) + word(round_constants[i]) + w[i];
            const Word s0 = std::rotr(a, wide ? 28 : 2) ^ std::rotr(a, wide ? 34 : 13) ^ std::rotr(a, wide ? 39 : 22);
            const Word t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        const std::array<Word, 8> values{a, b, c, d, e, f, g, h};
        for (unsigned i = 0; i < 8; ++i) state[i] += values[i];
    }

public:
    Sha2() {
        constexpr std::uint64_t initial[]{0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
            0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
        std::transform(std::begin(initial), std::end(initial), state.begin(), word);
    }

    void update(std::span<const std::uint8_t> data) {
        auto used = std::size_t(total % block_size);
        total += data.size();
        if (used) {
            const auto n = std::min(block_size - used, data.size());
            std::copy_n(data.data(), n, tail.data() + used);
            data = data.subspan(n);
            if (used + n < block_size) return;
            compress(tail.data());
        }
        while (data.size() >= block_size) {
            compress(data.data());
            data = data.subspan(block_size);
        }
        std::copy(data.begin(), data.end(), tail.begin());
    }

    std::string finish() {
        std::array<std::uint8_t, 2 * block_size> padding{0x80};
        auto n = block_size - std::size_t(total % block_size);
        if (n <= 2 * sizeof(Word)) n += block_size;
        for (unsigned i = 0; i < 8; ++i) padding[n - 1 - i] = std::uint8_t((total << 3) >> (8 * i));
        if constexpr (wide) padding[n - 9] = std::uint8_t(total >> 61);
        update({padding.data(), n});
        std::string hex;
        constexpr char digits[] = "0123456789abcdef";
        for (auto x : state) {
            for (int shift = sizeof(Word) * 8 - 4; shift >= 0; shift -= 4)
                hex.push_back(digits[(x >> shift) & 15]);
        }
        return hex;
    }
};

std::string file_hash(nb::handle fname, const std::string& alg) {
    Sha2<std::uint32_t> sha256;
    Sha2<std::uint64_t> sha512;
    nb::object other;
    if (alg != "sha256" && alg != "sha512") {
        // Extra algorithms are the same native digest engines exposed by CPython.
        if (alg == "blake2b" || alg == "blake2s") other = nb::module_::import_("_blake2").attr(alg.c_str())();
        else {
            auto openssl = nb::module_::import_("_hashlib");
            if (!nb::borrow<nb::frozenset>(openssl.attr("openssl_md_meth_names")).contains(alg))
                throw nb::value_error(("Algorithm '" + alg + "' not available in hashlib").c_str());
            other = openssl.attr("new")(alg);
        }
    }
    // FileIO is CPython's native binary stream. It also handles PathLike,
    // Windows Unicode paths, descriptors and platform-specific IO exceptions.
    auto file = nb::module_::import_("_io").attr("FileIO")(fname, "rb");
    while (true) {
        auto chunk = nb::cast<nb::bytes>(file.attr("read")(262144));
        if (!chunk.size()) break;
        std::span bytes(reinterpret_cast<const std::uint8_t*>(chunk.data()), chunk.size());
        if (other.is_valid()) other.attr("update")(chunk);
        else {
            nb::gil_scoped_release release;
            if (alg == "sha256") sha256.update(bytes);
            else sha512.update(bytes);
        }
    }
    file.attr("close")();
    if (other.is_valid()) return nb::cast<std::string>(other.attr("hexdigest")());
    return alg == "sha256" ? sha256.finish() : sha512.finish();
}
std::filesystem::path resolve_asset_path(const char* filename) {
    auto slimcv_mod = nb::module_::import_("slimcv");
    if (nb::hasattr(slimcv_mod, "__file__") && !slimcv_mod.attr("__file__").is_none()) {
        std::filesystem::path pkg_dir = std::filesystem::path(nb::cast<std::string>(slimcv_mod.attr("__file__"))).parent_path();
        auto candidate = pkg_dir / "_data_assets" / filename;
        if (std::filesystem::exists(candidate)) return candidate;
    }
    std::filesystem::path fallback = std::filesystem::path("python") / "slimcv" / "_data_assets" / filename;
    if (std::filesystem::exists(fallback)) return fallback;
    throw std::runtime_error(std::string("Bundled data asset not found: ") + filename);
}

b::array load_sample_asset(const char* filename, std::initializer_list<Py_ssize_t> shape, int typenum) {
    std::size_t count = 1;
    for (Py_ssize_t dim : shape) count *= static_cast<std::size_t>(dim);
    const auto path = resolve_asset_path(filename);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error(std::string("Unable to open data asset: ") + path.string());
    const auto file_size = input.tellg();
    if (file_size < 0 || static_cast<std::size_t>(file_size) != count)
        throw std::runtime_error(std::string("Unexpected data asset byte size for ") + filename);
    std::vector<std::uint8_t> raw(count);
    input.seekg(0, std::ios::beg);
    if (!input.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(count)))
        throw std::runtime_error(std::string("Failed reading data asset: ") + filename);
    auto dt = nb::steal<b::dtype>(reinterpret_cast<PyObject*>(PyArray_DescrFromType(typenum)));
    if (!dt.is_valid()) throw nb::python_error();
    std::vector<Py_ssize_t> shape_vec(shape);
    auto out = b::empty_c_array(dt, shape_vec.data(), static_cast<int>(shape_vec.size()));
    {
        nb::gil_scoped_release release;
        slimcv::copy_sample_data_into(raw.data(), count, out.mutable_data(), count);
    }
    return out;
}

b::array brick() { return load_sample_asset("brick.gray", {512, 512}, NPY_UINT8); }
b::array camera() { return load_sample_asset("camera.gray", {512, 512}, NPY_UINT8); }
b::array chelsea() { return load_sample_asset("chelsea.rgb", {300, 451, 3}, NPY_UINT8); }
b::array cat() { return chelsea(); }
b::array clock_img() { return load_sample_asset("clock.gray", {300, 400}, NPY_UINT8); }
b::array coffee() { return load_sample_asset("coffee.rgb", {400, 600, 3}, NPY_UINT8); }
b::array grass() { return load_sample_asset("grass.gray", {512, 512}, NPY_UINT8); }
b::array gravel() { return load_sample_asset("gravel.gray", {512, 512}, NPY_UINT8); }
b::array horse() { return load_sample_asset("horse.bool", {328, 400}, NPY_BOOL); }
b::array text_img() { return load_sample_asset("text.gray", {172, 448}, NPY_UINT8); }
} // namespace

void bind_api_data(nb::module_& m) {
    using namespace nb::literals;
    auto sub = m.def_submodule("data");
    sub.attr("__file__") = nb::none();
    sub.def("binary_blobs", &binary_blobs, "length"_a = 512, "blob_size_fraction"_a = 0.1, "n_dim"_a = 2,
            "volume_fraction"_a = 0.5, "rng"_a = nb::none(), nb::kw_only(), "boundary_mode"_a = "nearest");
    sub.def("brick", &brick);
    sub.def("camera", &camera);
    sub.def("cat", &cat);
    sub.def("checkerboard", &checkerboard);
    sub.def("chelsea", &chelsea);
    sub.def("clock", &clock_img);
    sub.def("coffee", &coffee);
    sub.def("file_hash", &file_hash, "fname"_a, "alg"_a = "sha256");
    sub.def("grass", &grass);
    sub.def("gravel", &gravel);
    sub.def("horse", &horse);
    sub.def("shepp_logan_phantom", &shepp_logan_phantom);
    sub.def("text", &text_img);
    sub.attr("__all__") = nb::make_tuple(
        "binary_blobs", "brick", "camera", "cat", "checkerboard", "chelsea",
        "clock", "coffee", "file_hash", "grass", "gravel", "horse",
        "shepp_logan_phantom", "text");
}
