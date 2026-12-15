#include "bind_api_common.hpp"
#include "bind_io_png.hpp"

#include "slimcv/codecs_png_jpeg.hpp"
#include "slimcv/codecs_tiff_hdr.hpp"
#include "slimcv/data_loaders_b.hpp"
#include "slimcv/io_suite.hpp"
#include "execution.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

inline std::uint16_t read_le16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

inline std::uint32_t read_le32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0])
         | (static_cast<std::uint32_t>(p[1]) << 8)
         | (static_cast<std::uint32_t>(p[2]) << 16)
         | (static_cast<std::uint32_t>(p[3]) << 24);
}

inline std::int32_t read_le_i32(const std::uint8_t* p) {
    const std::uint32_t u = read_le32(p);
    std::int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

inline void write_le16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xffu);
}

inline void write_le32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xffu);
}

inline void write_le_i32(std::uint8_t* p, std::int32_t v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    write_le32(p, u);
}

std::string ascii_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string fspath_str(nb::handle obj) {
    return nb::cast<std::string>(nb::module_::import_("os").attr("fspath")(obj));
}

nb::bytes read_binary_file(nb::handle fname) {
    auto file = nb::module_::import_("_io").attr("FileIO")(fname, "rb");
    nb::object data = file.attr("readall")();
    file.attr("close")();
    return nb::cast<nb::bytes>(data);
}

std::string read_file_bytes(nb::handle fname) {
    auto raw = read_binary_file(fname);
    return std::string(raw.c_str(), raw.size());
}

void write_file_bytes(nb::handle fname, const std::uint8_t* ptr, std::size_t size) {
    auto file = nb::module_::import_("_io").attr("FileIO")(fname, "wb");
    auto view = nb::bytes(reinterpret_cast<const char*>(ptr), size);
    file.attr("write")(view);
    file.attr("close")();
}

bool decode_bmp_bytes(std::string_view raw_sv, b::array& out) {
    if (raw_sv.size() < 54) return false;
    const auto* raw = reinterpret_cast<const std::uint8_t*>(raw_sv.data());
    if (raw[0] != 'B' || raw[1] != 'M') return false;
    const std::size_t len = raw_sv.size();
    const std::uint32_t data_offset = read_le32(raw + 10);
    const std::uint32_t dib_size = read_le32(raw + 14);
    if (dib_size < 40 || data_offset > len) throw nb::value_error("Unsupported BMP DIB header");
    const std::int32_t width_i = read_le_i32(raw + 18);
    const std::int32_t height_i = read_le_i32(raw + 22);
    const std::uint16_t planes = read_le16(raw + 26);
    const std::uint16_t bpp = read_le16(raw + 28);
    const std::uint32_t compression = read_le32(raw + 30);
    if (width_i <= 0 || height_i == 0 || planes != 1) throw nb::value_error("Invalid BMP dimensions");
    if (compression != 0 && !(compression == 3 && bpp == 32))
        throw nb::value_error("Only uncompressed BMP is supported");
    if (bpp != 8 && bpp != 24 && bpp != 32)
        throw nb::value_error("Unsupported BMP bit depth (expected 8, 24, or 32)");
    const std::size_t w = static_cast<std::size_t>(width_i);
    const std::size_t h = static_cast<std::size_t>(height_i < 0 ? -static_cast<std::int64_t>(height_i) : height_i);
    const auto order = height_i > 0 ? slimcv::DataRowOrder::bottom_up : slimcv::DataRowOrder::top_down;
    const std::size_t src_ch = bpp / 8;
    const std::size_t row_bytes = w * src_ch;
    const std::size_t padded_row = ((w * bpp + 31) / 32) * 4;
    if (padded_row > (len - data_offset) / h) throw nb::value_error("Truncated BMP pixel data");

    std::vector<std::uint8_t> tight(h * row_bytes);
    if (padded_row == row_bytes) {
        slimcv::copy_data_rows(raw + data_offset, h * row_bytes, tight.data(), h * row_bytes, h, row_bytes, order);
    } else {
        for (std::size_t r = 0; r < h; ++r) {
            const std::size_t src_row = (order == slimcv::DataRowOrder::bottom_up) ? (h - 1 - r) : r;
            std::memcpy(tight.data() + r * row_bytes, raw + data_offset + src_row * padded_row, row_bytes);
        }
    }

    if (bpp == 8) {
        const std::size_t pal_off = 14 + dib_size;
        const std::uint32_t colors_used = read_le32(raw + 46);
        const std::size_t pal_entries = colors_used == 0 ? 256 : std::min<std::size_t>(colors_used, 256);
        bool is_gray = true;
        if (pal_off + pal_entries * 4 <= data_offset) {
            const std::uint8_t* pal = raw + pal_off;
            for (std::size_t i = 0; i < pal_entries; ++i) {
                if (pal[4 * i] != i || pal[4 * i + 1] != i || pal[4 * i + 2] != i) {
                    is_gray = false;
                    break;
                }
            }
            if (!is_gray) {
                auto rgb = b::alloc_c_array<std::uint8_t>({static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), 3});
                auto* dst = rgb.mutable_data();
                for (std::size_t i = 0; i < h * w; ++i) {
                    const std::size_t idx = std::min<std::size_t>(tight[i], pal_entries - 1);
                    dst[3 * i] = pal[4 * idx + 2];
                    dst[3 * i + 1] = pal[4 * idx + 1];
                    dst[3 * i + 2] = pal[4 * idx];
                }
                out = std::move(rgb);
                return true;
            }
        }
        auto gray = b::alloc_c_array<std::uint8_t>({static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)});
        std::memcpy(gray.mutable_data(), tight.data(), h * w);
        out = std::move(gray);
        return true;
    }

    auto color = b::alloc_c_array<std::uint8_t>(
        {static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(src_ch)});
    auto* dst = color.mutable_data();
    const std::size_t npix = h * w;
    if (src_ch == 3) {
        for (std::size_t i = 0; i < npix; ++i) {
            dst[3 * i] = tight[3 * i + 2];
            dst[3 * i + 1] = tight[3 * i + 1];
            dst[3 * i + 2] = tight[3 * i];
        }
    } else {
        for (std::size_t i = 0; i < npix; ++i) {
            dst[4 * i] = tight[4 * i + 2];
            dst[4 * i + 1] = tight[4 * i + 1];
            dst[4 * i + 2] = tight[4 * i];
            dst[4 * i + 3] = tight[4 * i + 3];
        }
    }
    out = std::move(color);
    return true;
}

bool decode_ascii_netpbm_bytes(std::string_view text, b::array& out) {
    auto next_token = [&](std::string_view& tok) -> bool {
        while (!text.empty()) {
            const char c = text.front();
            if (c == '#') {
                const auto nl = text.find('\n');
                text = (nl == std::string_view::npos) ? std::string_view{} : text.substr(nl + 1);
            } else if (std::isspace(static_cast<unsigned char>(c))) {
                text.remove_prefix(1);
            } else {
                break;
            }
        }
        if (text.empty()) return false;
        std::size_t len = 0;
        while (len < text.size() && !std::isspace(static_cast<unsigned char>(text[len])) && text[len] != '#') ++len;
        tok = text.substr(0, len);
        text.remove_prefix(len);
        return true;
    };
    auto parse_u = [](std::string_view tok, std::size_t& v) -> bool {
        const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), v);
        return res.ec == std::errc{} && res.ptr == tok.data() + tok.size();
    };
    std::string_view magic, w_tok, h_tok, m_tok;
    if (!next_token(magic) || (magic != "P2" && magic != "P3")) return false;
    std::size_t w = 0, h = 0, maxval = 0;
    if (!next_token(w_tok) || !next_token(h_tok) || !next_token(m_tok)
        || !parse_u(w_tok, w) || !parse_u(h_tok, h) || !parse_u(m_tok, maxval)
        || w == 0 || h == 0 || maxval == 0 || maxval > 255) {
        throw nb::value_error("Invalid ASCII Netpbm header");
    }
    const std::size_t ch = magic == "P3" ? 3 : 1;
    std::vector<Py_ssize_t> shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};
    if (ch == 3) shape.push_back(3);
    auto arr = b::alloc_c_array<std::uint8_t>(shape);
    auto* dst = arr.mutable_data();
    const std::size_t total = w * h * ch;
    for (std::size_t i = 0; i < total; ++i) {
        std::string_view tok;
        std::size_t v = 0;
        if (!next_token(tok) || !parse_u(tok, v) || v > maxval)
            throw nb::value_error("Invalid or truncated ASCII Netpbm pixel data");
        dst[i] = maxval == 255 ? static_cast<std::uint8_t>(v)
                               : static_cast<std::uint8_t>((v * 255 + maxval / 2) / maxval);
    }
    out = std::move(arr);
    return true;
}

std::vector<std::uint8_t> encode_bmp_bytes(const b::array_t<std::uint8_t, b::array::c_style>& img) {
    if (img.ndim() != 2 && !(img.ndim() == 3 && (img.shape(2) == 1 || img.shape(2) == 3 || img.shape(2) == 4)))
        throw nb::value_error("BMP encoder expects (H, W), (H, W, 3), or (H, W, 4) uint8 image");
    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = img.ndim() == 2 ? 1 : static_cast<std::size_t>(img.shape(2));
    if (h == 0 || w == 0) throw nb::value_error("BMP encoder requires nonempty image");
    const std::uint16_t bpp = static_cast<std::uint16_t>(ch * 8);
    const std::size_t pal_bytes = ch == 1 ? 1024 : 0;
    const std::size_t data_offset = 54 + pal_bytes;
    const std::size_t padded_row = ((w * bpp + 31) / 32) * 4;
    const std::size_t pixel_bytes = padded_row * h;
    const std::size_t total = data_offset + pixel_bytes;

    std::vector<std::uint8_t> buf(total, 0);
    std::uint8_t* dst = buf.data();
    dst[0] = 'B';
    dst[1] = 'M';
    write_le32(dst + 2, static_cast<std::uint32_t>(total));
    write_le32(dst + 10, static_cast<std::uint32_t>(data_offset));
    write_le32(dst + 14, 40);
    write_le_i32(dst + 18, static_cast<std::int32_t>(w));
    write_le_i32(dst + 22, static_cast<std::int32_t>(h));
    write_le16(dst + 26, 1);
    write_le16(dst + 28, bpp);
    write_le32(dst + 34, static_cast<std::uint32_t>(pixel_bytes));
    write_le32(dst + 38, 2835);
    write_le32(dst + 42, 2835);
    if (ch == 1) {
        write_le32(dst + 46, 256);
        for (std::size_t i = 0; i < 256; ++i) {
            dst[54 + 4 * i] = static_cast<std::uint8_t>(i);
            dst[54 + 4 * i + 1] = static_cast<std::uint8_t>(i);
            dst[54 + 4 * i + 2] = static_cast<std::uint8_t>(i);
        }
    }
    const auto* src = img.data();
    for (std::size_t r = 0; r < h; ++r) {
        const std::size_t src_row = h - 1 - r;
        const std::uint8_t* srow = src + src_row * w * ch;
        std::uint8_t* drow = dst + data_offset + r * padded_row;
        if (ch == 1) {
            std::memcpy(drow, srow, w);
        } else if (ch == 3) {
            for (std::size_t c = 0; c < w; ++c) {
                drow[3 * c] = srow[3 * c + 2];
                drow[3 * c + 1] = srow[3 * c + 1];
                drow[3 * c + 2] = srow[3 * c];
            }
        } else {
            for (std::size_t c = 0; c < w; ++c) {
                drow[4 * c] = srow[4 * c + 2];
                drow[4 * c + 1] = srow[4 * c + 1];
                drow[4 * c + 2] = srow[4 * c];
                drow[4 * c + 3] = srow[4 * c + 3];
            }
        }
    }
    return buf;
}

nb::object imread_impl(nb::handle fname, bool as_gray, nb::handle /*plugin*/, const nb::kwargs& /*plugin_args*/) {
    const auto file = read_binary_file(fname);
    const std::string_view bytes(file.c_str(), file.size());
    if (bytes.empty()) throw nb::value_error("Cannot read empty image file");

    nb::object result;
    b::array decoded;
    if (bytes.starts_with(b::png::signature)) {
        result = b::png::decode(file, as_gray);
    } else if (bytes.size() >= 6 && std::memcmp(bytes.data(), "\x93NUMPY", 6) == 0) {
        result = nb::module_::import_("numpy").attr("load")(fname, "allow_pickle"_a = false);
    } else if (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M' && decode_bmp_bytes(bytes, decoded)) {
        result = std::move(decoded);
    } else if (auto pbm = slimcv::io::netpbm_view(bytes); pbm.has_value()) {
        std::vector<Py_ssize_t> shape{static_cast<Py_ssize_t>(pbm->height), static_cast<Py_ssize_t>(pbm->width)};
        if (pbm->channels == 3) shape.push_back(3);
        auto arr = b::alloc_c_array<std::uint8_t>(shape);
        {
            nb::gil_scoped_release release;
            std::memcpy(arr.mutable_data(), pbm->pixels.data(), pbm->pixels.size());
        }
        result = std::move(arr);
    } else if (decode_ascii_netpbm_bytes(bytes, decoded)) {
        result = std::move(decoded);
    } else if (bytes.size() >= 3 && static_cast<std::uint8_t>(bytes[0]) == 0xffu &&
               static_cast<std::uint8_t>(bytes[1]) == 0xd8u && static_cast<std::uint8_t>(bytes[2]) == 0xffu) {
        auto jpg = slimcv::io::decode_jpeg_bytes(
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
        std::vector<Py_ssize_t> shape{static_cast<Py_ssize_t>(jpg.height), static_cast<Py_ssize_t>(jpg.width)};
        if (jpg.channels > 1) shape.push_back(static_cast<Py_ssize_t>(jpg.channels));
        auto arr = b::alloc_c_array<std::uint8_t>(shape);
        if (!jpg.data.empty()) std::memcpy(arr.mutable_data(), jpg.data.data(), jpg.data.size());
        result = std::move(arr);
    } else if (bytes.size() >= 4 && ((std::memcmp(bytes.data(), "II\x2a\x00", 4) == 0) ||
                                     (std::memcmp(bytes.data(), "MM\x00\x2a", 4) == 0))) {
        auto tiff = slimcv::io::decode_tiff(
            reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
        std::vector<Py_ssize_t> shape;
        if (tiff.is_stack) shape.push_back(static_cast<Py_ssize_t>(tiff.depth));
        shape.push_back(static_cast<Py_ssize_t>(tiff.height));
        shape.push_back(static_cast<Py_ssize_t>(tiff.width));
        if (tiff.channels > 1) shape.push_back(static_cast<Py_ssize_t>(tiff.channels));
        b::array arr;
        switch (tiff.dtype) {
            case slimcv::PixelType::uint8: arr = b::alloc_c_array<std::uint8_t>(shape); break;
            case slimcv::PixelType::uint16: arr = b::alloc_c_array<std::uint16_t>(shape); break;
            case slimcv::PixelType::int16: arr = b::alloc_c_array<std::int16_t>(shape); break;
            case slimcv::PixelType::float32: arr = b::alloc_c_array<float>(shape); break;
            case slimcv::PixelType::float64: arr = b::alloc_c_array<double>(shape); break;
            default: throw nb::value_error("Unsupported TIFF sample dtype");
        }
        if (!tiff.data.empty()) std::memcpy(arr.mutable_data(), tiff.data.data(), tiff.data.size());
        result = std::move(arr);
    } else if (bytes.size() >= 10 &&
               (bytes.starts_with("#?RADIANCE") || bytes.starts_with("#?RGBE"))) {
        auto hdr = slimcv::io::decode_hdr(
            reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
        auto arr = b::alloc_c_array<float>({static_cast<Py_ssize_t>(hdr.height), static_cast<Py_ssize_t>(hdr.width), 3});
        if (!hdr.data.empty()) std::memcpy(arr.mutable_data(), hdr.data.data(), hdr.data.size() * sizeof(float));
        result = std::move(arr);
    } else if (bytes.size() >= 4 && static_cast<std::uint8_t>(bytes[0]) == 0x76u &&
               static_cast<std::uint8_t>(bytes[1]) == 0x2fu && static_cast<std::uint8_t>(bytes[2]) == 0x31u &&
               static_cast<std::uint8_t>(bytes[3]) == 0x01u) {
        auto exr = slimcv::io::decode_exr(
            reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
        std::vector<Py_ssize_t> shape{static_cast<Py_ssize_t>(exr.height), static_cast<Py_ssize_t>(exr.width)};
        if (exr.channels > 1) shape.push_back(static_cast<Py_ssize_t>(exr.channels));
        auto arr = b::alloc_c_array<float>(shape);
        if (!exr.data.empty()) std::memcpy(arr.mutable_data(), exr.data.data(), exr.data.size() * sizeof(float));
        result = std::move(arr);
    } else {
        throw nb::value_error(
            ("Unsupported image format in native slimcv.io.imread (supported: PNG, JPEG, TIFF, HDR, EXR, BMP, Netpbm P2/P3/P5/P6, NPY): "
             + fspath_str(fname)).c_str());
    }

    if (as_gray) {
        auto arr = b::as_array(result);
        if (arr.ndim() == 3 && arr.shape(2) >= 3) {
            auto core = nb::module_::import_("slimcv._core");
            auto color = core.attr("color");
            if (arr.shape(2) == 4) {
                arr = b::as_array(color.attr("rgba2rgb")(arr));
            }
            return color.attr("rgb2gray")(arr);
        }
        if (arr.ndim() == 3 && arr.shape(2) == 1) {
            return arr.attr("squeeze")("axis"_a = 2);
        }
    }
    return result;
}

void imsave_impl(nb::handle fname, nb::handle arr_obj, nb::handle /*plugin*/, bool check_contrast,
                 const nb::kwargs& plugin_args) {
    auto arr = b::as_array(arr_obj);
    b::check_array_storage_with_buffers(arr);
    const std::string path_str = fspath_str(fname);
    std::string fmt;
    if (plugin_args.contains("format") && !plugin_args["format"].is_none()) {
        fmt = ascii_lower(nb::cast<std::string>(plugin_args["format"]));
    } else {
        const auto dot = path_str.find_last_of('.');
        const auto sep = path_str.find_last_of("/\\");
        if (dot != std::string::npos && (sep == std::string::npos || dot > sep)) {
            fmt = ascii_lower(path_str.substr(dot + 1));
        }
    }

    // Reject oversized broadcast views before contrast or conversion can
    // materialize them. The encoder also checks any palette expansion.
    if (fmt == "png" && (!arr.size() || std::size_t(arr.size()) >
                        b::png::max_image_bytes / (arr.dtype().num() == NPY_UINT16 ? 2 : 1)))
        throw nb::value_error("Invalid or oversized PNG dimensions");

    if (check_contrast) {
        auto core = nb::module_::import_("slimcv._core");
        nb::object low_obj = core.attr("exposure").attr("is_low_contrast")(arr);
        const int is_low = PyObject_IsTrue(low_obj.ptr());
        if (is_low < 0) throw nb::python_error();
        if (is_low > 0) {
            std::string msg = path_str + " is a low contrast image";
            if (PyErr_WarnEx(PyExc_UserWarning, msg.c_str(), 1) < 0) throw nb::python_error();
        }
    }

    if (fmt == "npy") {
        nb::module_::import_("numpy").attr("save")(fname, arr, "allow_pickle"_a = false);
        return;
    }

    if (fmt == "png") {
        if (arr.dtype().num() != NPY_UINT8 && arr.dtype().num() != NPY_UINT16) {
            if (plugin_args.contains("palette") && !plugin_args["palette"].is_none())
                throw nb::value_error("PNG palette indices must be uint8");
            auto util = nb::module_::import_("slimcv._core").attr("util");
            arr = b::as_array(util.attr("img_as_ubyte")(arr));
        }
        const auto chunks = b::png::encode(arr, plugin_args);
        auto file = nb::module_::import_("_io").attr("open")(fname, "wb");
        file.attr("writelines")(chunks);
        file.attr("close")();
        return;
    }

    if (fmt == "tif" || fmt == "tiff") {
        const auto& enc = nb::module_::import_("slimcv._core").attr("io").attr("encode_tiff");
        std::string comp = "none";
        if (plugin_args.contains("compression") && !plugin_args["compression"].is_none())
            comp = nb::cast<std::string>(plugin_args["compression"]);
        auto bytes_obj = nb::cast<nb::bytes>(enc(arr, "compression"_a = comp));
        write_file_bytes(fname, reinterpret_cast<const std::uint8_t*>(bytes_obj.c_str()), bytes_obj.size());
        return;
    }

    if (fmt == "hdr") {
        const auto& enc = nb::module_::import_("slimcv._core").attr("io").attr("encode_hdr");
        auto bytes_obj = nb::cast<nb::bytes>(enc(arr));
        write_file_bytes(fname, reinterpret_cast<const std::uint8_t*>(bytes_obj.c_str()), bytes_obj.size());
        return;
    }

    if (fmt == "exr") {
        const auto& enc = nb::module_::import_("slimcv._core").attr("io").attr("encode_exr");
        std::string pt = "half", comp = "rle";
        if (plugin_args.contains("pixel_type") && !plugin_args["pixel_type"].is_none())
            pt = nb::cast<std::string>(plugin_args["pixel_type"]);
        if (plugin_args.contains("compression") && !plugin_args["compression"].is_none())
            comp = nb::cast<std::string>(plugin_args["compression"]);
        auto bytes_obj = nb::cast<nb::bytes>(enc(arr, "pixel_type"_a = pt, "compression"_a = comp));
        write_file_bytes(fname, reinterpret_cast<const std::uint8_t*>(bytes_obj.c_str()), bytes_obj.size());
        return;
    }

    auto core = nb::module_::import_("slimcv._core");
    auto u8_obj = (arr.dtype().num() == NPY_UINT8) ? nb::object(arr) : core.attr("util").attr("img_as_ubyte")(arr);
    auto u8 = b::as_c_array<std::uint8_t>(u8_obj, true, "imsave expects uint8-convertible image array");
    if (u8.ndim() != 2 && !(u8.ndim() == 3 && (u8.shape(2) == 1 || u8.shape(2) == 3 || u8.shape(2) == 4)))
        throw nb::value_error("imsave expects a 2D grayscale or (H, W, 1|3|4) color image");

    if (fmt == "jpg" || fmt == "jpeg") {
        int quality = 90;
        std::string subsampling = "420";
        if (plugin_args.contains("quality") && !plugin_args["quality"].is_none())
            quality = nb::cast<int>(plugin_args["quality"]);
        if (plugin_args.contains("subsampling") && !plugin_args["subsampling"].is_none())
            subsampling = nb::cast<std::string>(plugin_args["subsampling"]);
        const std::size_t ch = u8.ndim() == 2 ? 1 : static_cast<std::size_t>(u8.shape(2));
        auto buf = slimcv::io::encode_jpeg_bytes(
            u8.data(), static_cast<std::size_t>(u8.shape(0)), static_cast<std::size_t>(u8.shape(1)), ch, quality, subsampling);
        write_file_bytes(fname, buf.data(), buf.size());
        return;
    }

    if (fmt == "bmp") {
        auto buf = encode_bmp_bytes(u8);
        write_file_bytes(fname, buf.data(), buf.size());
        return;
    }

    if (fmt == "pgm" || fmt == "ppm" || fmt == "pnm" || fmt.empty()) {
        std::size_t ch = u8.ndim() == 2 ? 1 : static_cast<std::size_t>(u8.shape(2));
        if (fmt == "pgm" && ch != 1) {
            if (ch == 4) u8_obj = core.attr("color").attr("rgba2rgb")(u8);
            u8_obj = core.attr("util").attr("img_as_ubyte")(core.attr("color").attr("rgb2gray")(u8_obj));
            u8 = b::as_c_array<std::uint8_t>(u8_obj);
            ch = 1;
        } else if (fmt == "ppm" && ch == 1) {
            u8_obj = core.attr("color").attr("gray2rgb")(u8.ndim() == 3 ? b::as_array(u8.attr("squeeze")(2)) : u8);
            u8 = b::as_c_array<std::uint8_t>(u8_obj);
            ch = 3;
        }
        if (ch == 4) {
            auto buf = encode_bmp_bytes(u8);
            write_file_bytes(fname, buf.data(), buf.size());
            return;
        }
        const auto h = static_cast<std::size_t>(u8.shape(0));
        const auto w = static_cast<std::size_t>(u8.shape(1));
        const auto hdr = slimcv::io::netpbm_header(w, h, ch);
        const std::size_t pix_bytes = h * w * ch;
        std::vector<std::uint8_t> buf(hdr.size() + pix_bytes);
        std::memcpy(buf.data(), hdr.data(), hdr.size());
        std::memcpy(buf.data() + hdr.size(), u8.data(), pix_bytes);
        write_file_bytes(fname, buf.data(), buf.size());
        return;
    }

    throw nb::value_error(
        ("Unsupported image format '" + fmt + "' in native slimcv.io.imsave (supported: png, jpg/jpeg, tif/tiff, hdr, exr, bmp, pgm, ppm, pnm, npy)").c_str());
}

nb::object imdecode_impl(nb::bytes data, bool as_gray) {
    const std::string_view bytes(data.c_str(), data.size());
    if (bytes.empty()) throw nb::value_error("imdecode received empty byte buffer");
    nb::object result;
    b::array decoded;
    const auto core_io = nb::module_::import_("slimcv._core").attr("io");
    if (bytes.size() >= 8 && std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) == 0) {
        result = core_io.attr("decode_png")(data);
    } else if (bytes.size() >= 3 && static_cast<std::uint8_t>(bytes[0]) == 0xffu &&
               static_cast<std::uint8_t>(bytes[1]) == 0xd8u && static_cast<std::uint8_t>(bytes[2]) == 0xffu) {
        result = core_io.attr("decode_jpeg")(data);
    } else if (bytes.size() >= 4 && ((std::memcmp(bytes.data(), "II\x2a\x00", 4) == 0) ||
                                     (std::memcmp(bytes.data(), "MM\x00\x2a", 4) == 0))) {
        result = core_io.attr("decode_tiff")(data);
    } else if (bytes.size() >= 10 &&
               (bytes.starts_with("#?RADIANCE") || bytes.starts_with("#?RGBE"))) {
        result = core_io.attr("decode_hdr")(data);
    } else if (bytes.size() >= 4 && static_cast<std::uint8_t>(bytes[0]) == 0x76u &&
               static_cast<std::uint8_t>(bytes[1]) == 0x2fu && static_cast<std::uint8_t>(bytes[2]) == 0x31u &&
               static_cast<std::uint8_t>(bytes[3]) == 0x01u) {
        result = core_io.attr("decode_exr")(data);
    } else if (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M' && decode_bmp_bytes(bytes, decoded)) {
        result = std::move(decoded);
    } else if (auto pbm = slimcv::io::netpbm_view(bytes); pbm.has_value()) {
        std::vector<Py_ssize_t> shape{static_cast<Py_ssize_t>(pbm->height), static_cast<Py_ssize_t>(pbm->width)};
        if (pbm->channels == 3) shape.push_back(3);
        auto arr = b::alloc_c_array<std::uint8_t>(shape);
        if (!pbm->pixels.empty()) std::memcpy(arr.mutable_data(), pbm->pixels.data(), pbm->pixels.size());
        result = std::move(arr);
    } else if (decode_ascii_netpbm_bytes(bytes, decoded)) {
        result = std::move(decoded);
    } else {
        throw nb::value_error("imdecode could not recognize encoded image format");
    }

    if (as_gray) {
        auto arr = b::as_array(result);
        if (arr.ndim() == 3 && arr.shape(2) >= 3) {
            auto color = nb::module_::import_("slimcv._core").attr("color");
            if (arr.shape(2) == 4) arr = b::as_array(color.attr("rgba2rgb")(arr));
            return color.attr("rgb2gray")(arr);
        }
        if (arr.ndim() == 3 && arr.shape(2) == 1) {
            return arr.attr("squeeze")("axis"_a = 2);
        }
    }
    return result;
}

nb::bytes imencode_impl(const std::string& ext, nb::handle arr_obj, const nb::kwargs& kwargs) {
    std::string fmt = ascii_lower(ext);
    if (!fmt.empty() && fmt.front() == '.') fmt.erase(fmt.begin());
    const auto core = nb::module_::import_("slimcv._core");
    const auto core_io = core.attr("io");
    auto arr = b::as_array(arr_obj);
    b::check_array_storage_with_buffers(arr);
    if (fmt == "png") {
        int level = 6;
        if (kwargs.contains("compression_level") && !kwargs["compression_level"].is_none())
            level = nb::cast<int>(kwargs["compression_level"]);
        return nb::cast<nb::bytes>(core_io.attr("encode_png")(arr, "compression_level"_a = level));
    }
    if (fmt == "jpg" || fmt == "jpeg") {
        int quality = 90;
        std::string subsampling = "420";
        if (kwargs.contains("quality") && !kwargs["quality"].is_none())
            quality = nb::cast<int>(kwargs["quality"]);
        if (kwargs.contains("subsampling") && !kwargs["subsampling"].is_none())
            subsampling = nb::cast<std::string>(kwargs["subsampling"]);
        return nb::cast<nb::bytes>(core_io.attr("encode_jpeg")(arr, "quality"_a = quality, "subsampling"_a = subsampling));
    }
    if (fmt == "tif" || fmt == "tiff") {
        std::string comp = "none";
        if (kwargs.contains("compression") && !kwargs["compression"].is_none())
            comp = nb::cast<std::string>(kwargs["compression"]);
        return nb::cast<nb::bytes>(core_io.attr("encode_tiff")(arr, "compression"_a = comp));
    }
    if (fmt == "hdr") {
        return nb::cast<nb::bytes>(core_io.attr("encode_hdr")(arr));
    }
    if (fmt == "exr") {
        std::string pt = "half", comp = "rle";
        if (kwargs.contains("pixel_type") && !kwargs["pixel_type"].is_none())
            pt = nb::cast<std::string>(kwargs["pixel_type"]);
        if (kwargs.contains("compression") && !kwargs["compression"].is_none())
            comp = nb::cast<std::string>(kwargs["compression"]);
        return nb::cast<nb::bytes>(core_io.attr("encode_exr")(arr, "pixel_type"_a = pt, "compression"_a = comp));
    }
    auto u8_obj = (arr.dtype().num() == NPY_UINT8) ? nb::object(arr) : core.attr("util").attr("img_as_ubyte")(arr);
    auto u8 = b::as_c_array<std::uint8_t>(u8_obj, true, "imencode expects uint8-convertible image array");
    if (fmt == "bmp") {
        auto buf = encode_bmp_bytes(u8);
        return nb::bytes(reinterpret_cast<const char*>(buf.data()), buf.size());
    }
    if (fmt == "pgm" || fmt == "ppm" || fmt == "pnm") {
        std::size_t ch = u8.ndim() == 2 ? 1 : static_cast<std::size_t>(u8.shape(2));
        if (fmt == "pgm" && ch != 1) {
            if (ch == 4) u8_obj = core.attr("color").attr("rgba2rgb")(u8);
            u8_obj = core.attr("util").attr("img_as_ubyte")(core.attr("color").attr("rgb2gray")(u8_obj));
            u8 = b::as_c_array<std::uint8_t>(u8_obj);
            ch = 1;
        } else if (fmt == "ppm" && ch == 1) {
            u8_obj = core.attr("color").attr("gray2rgb")(u8.ndim() == 3 ? b::as_array(u8.attr("squeeze")(2)) : u8);
            u8 = b::as_c_array<std::uint8_t>(u8_obj);
            ch = 3;
        }
        const auto h = static_cast<std::size_t>(u8.shape(0));
        const auto w = static_cast<std::size_t>(u8.shape(1));
        const auto hdr = slimcv::io::netpbm_header(w, h, ch);
        const std::size_t pix_bytes = h * w * ch;
        std::vector<std::uint8_t> buf(hdr.size() + pix_bytes);
        std::memcpy(buf.data(), hdr.data(), hdr.size());
        std::memcpy(buf.data() + hdr.size(), u8.data(), pix_bytes);
        return nb::bytes(reinterpret_cast<const char*>(buf.data()), buf.size());
    }
    throw nb::value_error(("Unsupported imencode format: " + ext).c_str());
}

b::array concatenate_images_impl(nb::handle ic) {
    // A batch is already one ndarray. Iterating would construct and validate
    // a view per image. Keep 1-D iteration (NumPy scalars) on the normal path.
    if (b::is_exact_ndarray(ic)) {
        auto batch = nb::borrow<b::array>(ic);
        if (batch.ndim() >= 2 && batch.shape(0) != 0) {
            b::check_array_storage_with_buffers(batch);
            if (batch.size() == 0)
                return b::empty_c_array(batch.dtype(), batch.shape(), static_cast<int>(batch.ndim()));
            return b::copy_array(batch);
        }
    }

    struct Frame {
        b::array image;
        const char* data;
        Py_ssize_t row_stride;
    };
    constexpr std::size_t kInlineFrames = 8;
    Frame local[kInlineFrames];
    std::vector<Frame> heap;
    Frame* frames = local;
    std::size_t count = 0;
    if (PyList_CheckExact(ic.ptr()) || PyTuple_CheckExact(ic.ptr())) {
        count = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(ic.ptr()));
        if (count > kInlineFrames) {
            heap.resize(count);
            frames = heap.data();
        }
        auto** items = PySequence_Fast_ITEMS(ic.ptr());
        for (std::size_t i = 0; i < count; ++i) {
            if (!PyArray_Check(items[i])) {
                // __array__ may mutate the original list. Snapshot only when
                // conversion can call Python, never for ordinary ndarray lists.
                auto snapshot = b::snapshot_sequence_tuple(ic, "expected a sequence of images");
                for (; i < count; ++i)
                    frames[i].image = b::as_array(nb::handle(PyTuple_GET_ITEM(snapshot.ptr(), i)));
                break;
            }
            frames[i].image = nb::borrow<b::array>(items[i]);
        }
    } else {
        for (auto item : ic) {
            auto arr = b::as_array(item);
            if (count < kInlineFrames) {
                local[count].image = std::move(arr);
            } else {
                if (count == kInlineFrames) {
                    heap.reserve(2 * kInlineFrames);
                    for (auto& frame : local) heap.push_back({std::move(frame.image), nullptr, 0});
                }
                heap.push_back({std::move(arr), nullptr, 0});
            }
            ++count;
        }
        if (!heap.empty()) frames = heap.data();
    }
    if (count == 0) throw nb::value_error("concatenate_images requires at least one image");

    const auto& first = frames[0].image;
    b::check_array_storage_with_buffers(first);
    const auto dt = first.dtype();
    const int ndim = static_cast<int>(first.ndim());
    if (ndim >= b::numpy_max_rank)
        throw nb::value_error("output exceeds maximum NumPy dimensions");
    Py_ssize_t shape[b::numpy_max_rank];
    shape[0] = static_cast<Py_ssize_t>(count);
    std::copy_n(first.shape(), ndim, shape + 1);

    auto numeric = [](int type) { return type == NPY_BOOL || PyTypeNum_ISNUMBER(type); };
    // Never byte-copy references or non-legacy dtypes with managed storage.
    bool numpy_copy = !numeric(dt.num());
    bool row_copy = false;
    for (std::size_t i = 0; i < count; ++i) {
        auto& frame = frames[i];
        auto& image = frame.image;
        if (i) {
            b::check_array_storage_with_buffers(image);
            if (image.ndim() != ndim)
                throw nb::value_error("all input arrays must have the same number of dimensions");
            if (!b::shapes_equal(image, shape + 1, ndim))
                throw nb::value_error("all input arrays must have the same shape");
            if (PyArray_DESCR(image.array_ptr()) != dt.descr()) {
                // Numeric ndarray casts go directly into the destination. Keep
                // custom astype and nonnumeric conversion semantics otherwise.
                if (!b::is_exact_ndarray(image) || !numeric(dt.num()) || !numeric(PyArray_TYPE(image.array_ptr())))
                    image = b::as_array(image.attr("astype")(dt));
                numpy_copy = true;
            }
        }
        if (numpy_copy) continue;
        frame.data = static_cast<const char*>(image.data());
        frame.row_stride = ndim ? image.strides(0) : 0;
        if (!b::is_c_contiguous(image)) {
            if (ndim < 2) {
                numpy_copy = true;
                continue;
            }
            auto block = dt.itemsize();
            for (int d = ndim - 1; d > 0; --d) {
                if (shape[d + 1] > 1 && image.strides(d) != block) {
                    numpy_copy = true;
                    break;
                }
                block *= shape[d + 1];
            }
            row_copy = true;
        }
    }

    auto out = b::empty_c_array(dt, shape, ndim + 1);
    const auto total = static_cast<std::size_t>(out.nbytes());
    if (!total) return out;
    const auto frame_bytes = total / count;
    auto* dst = static_cast<char*>(out.mutable_data());
    if (numpy_copy) {
        // NumPy's strided transfer loops also perform the first-frame dtype
        // cast (unsafe, as for astype) and own the reference-count protocol.
        for (std::size_t i = 0; i < count; ++i) {
            auto view = b::numpy_detail::wrap_array_view(
                out, shape + 1, out.strides() + 1, ndim, dst + i * frame_bytes);
            const auto& image = frames[i].image;
            if (!b::shapes_equal(image, shape + 1, ndim))
                throw nb::value_error("all input arrays must have the same shape");
            b::check_array_storage_with_buffers(image);
            if (PyArray_CopyInto(view.array_ptr(), image.array_ptr()) < 0) throw nb::python_error();
        }
        return out;
    }

    b::optional_gil_release release(total >= 65536);
    const int workers = slimcv::detail::active_workers(total);
    if (!row_copy && workers == 1) {
        for (std::size_t i = 0; i < count; ++i)
            std::memcpy(dst + i * frame_bytes, frames[i].data, frame_bytes);
        return out;
    }

    // Partition even a single large frame. Dense runs copy in one call;
    // reversed, padded, and broadcast rows require only one copy per row.
    const auto units = row_copy ? static_cast<std::size_t>(shape[1]) : frame_bytes;
    const auto unit_bytes = row_copy ? frame_bytes / units : 1;
    slimcv::detail::partition(count * units, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        while (begin < end) {
            const auto& frame = frames[begin / units];
            const auto off = begin % units;
            const auto length = std::min(end - begin, units - off);
            auto* target = dst + begin * unit_bytes;
            if (!row_copy || frame.row_stride == static_cast<Py_ssize_t>(unit_bytes)) {
                std::memcpy(target, frame.data + off * unit_bytes, length * unit_bytes);
            } else {
                for (std::size_t r = 0; r < length; ++r)
                    std::memcpy(target + r * unit_bytes,
                                frame.data + static_cast<Py_ssize_t>(off + r) * frame.row_stride, unit_bytes);
            }
            begin += length;
        }
    });
    return out;
}

class ImageCollection {
public:
    ImageCollection(nb::object load_pattern, bool conserve_memory = true, nb::object load_func = nb::none(),
                    nb::kwargs load_func_kwargs = {})
        : conserve_memory_(conserve_memory),
          load_func_(std::move(load_func)),
          load_func_kwargs_(load_func_kwargs.is_valid() ? nb::dict(load_func_kwargs) : nb::dict()) {
        resolve_files(load_pattern);
        if (load_func_.is_none()) {
            load_func_ = nb::module_::import_("slimcv._core").attr("io").attr("imread");
        }
        cached_.resize(files_.size(), nb::none());
    }

    const std::vector<std::string>& files() const { return files_; }
    bool conserve_memory() const { return conserve_memory_; }
    nb::object load_func() const { return load_func_; }

    nb::list data() {
        nb::list out;
        for (const auto& item : cached_) out.append(item);
        return out;
    }

    Py_ssize_t size() const { return static_cast<Py_ssize_t>(files_.size()); }

    nb::object get_item(nb::handle key) {
        if (PySlice_Check(key.ptr())) {
            Py_ssize_t start = 0, stop = 0, step = 0, slicelength = 0;
            if (PySlice_Unpack(key.ptr(), &start, &stop, &step) < 0) throw nb::python_error();
            slicelength = PySlice_AdjustIndices(static_cast<Py_ssize_t>(files_.size()), &start, &stop, step);
            nb::list subfiles;
            for (Py_ssize_t i = 0, idx = start; i < slicelength; ++i, idx += step) {
                subfiles.append(files_[static_cast<std::size_t>(idx)]);
            }
            nb::dict kw = load_func_kwargs_;
            auto sliced = ImageCollection(std::move(subfiles), conserve_memory_, load_func_, nb::kwargs());
            sliced.load_func_kwargs_ = kw;
            return nb::cast(std::move(sliced));
        }
        Py_ssize_t idx = nb::cast<Py_ssize_t>(key);
        const Py_ssize_t n = static_cast<Py_ssize_t>(files_.size());
        if (idx < 0) idx += n;
        if (idx < 0 || idx >= n) throw nb::index_error("ImageCollection index out of range");
        const auto u = static_cast<std::size_t>(idx);
        if (!conserve_memory_ && !cached_[u].is_none()) return cached_[u];
        nb::object img = load_single(files_[u]);
        if (!conserve_memory_) cached_[u] = img;
        else {
            std::fill(cached_.begin(), cached_.end(), nb::none());
            cached_[u] = img;
        }
        return img;
    }

    void reload(nb::object n = nb::none()) {
        if (n.is_none()) {
            std::fill(cached_.begin(), cached_.end(), nb::none());
            if (!conserve_memory_) {
                for (std::size_t i = 0; i < files_.size(); ++i) cached_[i] = load_single(files_[i]);
            }
            return;
        }
        Py_ssize_t idx = nb::cast<Py_ssize_t>(n);
        const Py_ssize_t len = static_cast<Py_ssize_t>(files_.size());
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw nb::index_error("ImageCollection index out of range");
        const auto u = static_cast<std::size_t>(idx);
        cached_[u] = conserve_memory_ ? nb::none() : load_single(files_[u]);
    }

    b::array concatenate() {
        nb::list frames;
        for (Py_ssize_t i = 0; i < size(); ++i) frames.append(get_item(nb::int_(i)));
        return concatenate_images_impl(frames);
    }

    nb::object iter() {
        nb::list frames;
        for (Py_ssize_t i = 0; i < size(); ++i) frames.append(get_item(nb::int_(i)));
        return frames.attr("__iter__")();
    }

protected:
    std::vector<std::string> files_;
    bool conserve_memory_;
    nb::object load_func_;
    nb::dict load_func_kwargs_;
    std::vector<nb::object> cached_;

    virtual nb::object load_single(const std::string& file) {
        return load_func_(file, **load_func_kwargs_);
    }

    void resolve_files(nb::handle load_pattern) {
        auto os = nb::module_::import_("os");
        if (nb::isinstance<nb::str>(load_pattern) || nb::hasattr(load_pattern, "__fspath__")) {
            auto pat = nb::cast<std::string>(os.attr("fspath")(load_pattern));
            const auto pathsep = nb::cast<std::string>(os.attr("pathsep"));
            auto glob = nb::module_::import_("glob");
            nb::list parts = nb::list(nb::str(pat.c_str()).attr("split")(pathsep));
            for (auto part : parts) {
                auto matches = glob.attr("glob")(part);
                std::vector<std::string> sorted_part;
                for (auto m : matches) sorted_part.push_back(nb::cast<std::string>(m));
                std::sort(sorted_part.begin(), sorted_part.end());
                files_.insert(files_.end(), sorted_part.begin(), sorted_part.end());
            }
            return;
        }
        for (auto item : load_pattern) {
            files_.push_back(nb::cast<std::string>(os.attr("fspath")(item)));
        }
    }
};

class MultiImage : public ImageCollection {
public:
    MultiImage(nb::object filename, bool conserve_memory = true, nb::object dtype = nb::none(),
               nb::kwargs imread_kwargs = {})
        : ImageCollection(
              [&]() {
                  nb::list single;
                  single.append(fspath_str(filename));
                  return single;
              }(),
              conserve_memory,
              nb::none(),
              std::move(imread_kwargs)),
          filename_(fspath_str(filename)),
          dtype_(std::move(dtype)) {}

    const std::string& filename() const { return filename_; }

protected:
    nb::object load_single(const std::string& file) override {
        nb::object img = ImageCollection::load_single(file);
        if (!dtype_.is_none()) img = img.attr("astype")(dtype_);
        return img;
    }

private:
    std::string filename_;
    nb::object dtype_;
};

class ImreadCollectionWrapper {
public:
    explicit ImreadCollectionWrapper(nb::object imread_fn) : imread_fn_(std::move(imread_fn)) {}

    ImageCollection operator()(nb::object load_pattern, bool conserve_memory = true) const {
        return ImageCollection(std::move(load_pattern), conserve_memory, imread_fn_);
    }

private:
    nb::object imread_fn_;
};

std::string read_text_source(nb::handle f) {
    if (nb::isinstance<nb::bytes>(f)) {
        auto b_obj = nb::borrow<nb::bytes>(f);
        return std::string(b_obj.c_str(), b_obj.size());
    }
    if (nb::hasattr(f, "read")) {
        auto raw = f.attr("read")();
        if (nb::isinstance<nb::bytes>(raw)) {
            auto b_obj = nb::borrow<nb::bytes>(raw);
            return std::string(b_obj.c_str(), b_obj.size());
        }
        return nb::cast<std::string>(raw);
    }
    return read_file_bytes(f);
}

nb::object load_features_impl(nb::handle f, bool is_surf) {
    const std::string text = read_text_source(f);
    const auto fmt = is_surf ? slimcv::io::FeatureFormat::surf : slimcv::io::FeatureFormat::sift;
    const auto layout = slimcv::io::feature_layout(text, fmt);
    if (!layout || layout->descriptor_size > static_cast<std::size_t>(std::numeric_limits<int>::max()) / sizeof(double)
        || layout->count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(double) / layout->values_per_record) {
        throw nb::value_error("Invalid SIFT/SURF feature header");
    }
    const std::size_t total = layout->count * layout->values_per_record;
    std::vector<double> values(total);
    if (total > 0) {
        nb::gil_scoped_release release;
        if (!slimcv::io::read_feature_values(layout->values, values.data(), total)) {
            throw std::invalid_argument("Invalid SIFT/SURF feature values");
        }
    }

    auto np = nb::module_::import_("numpy");
    nb::list fields;
    if (is_surf) {
        fields.append(nb::make_tuple("column", "f8"));
        fields.append(nb::make_tuple("row", "f8"));
        fields.append(nb::make_tuple("second_moment", "f8", nb::make_tuple(3)));
        fields.append(nb::make_tuple("sign", "f8"));
    } else {
        fields.append(nb::make_tuple("row", "f8"));
        fields.append(nb::make_tuple("column", "f8"));
        fields.append(nb::make_tuple("scale", "f8"));
        fields.append(nb::make_tuple("orientation", "f8"));
    }
    fields.append(nb::make_tuple("data", "f8", nb::make_tuple(static_cast<Py_ssize_t>(layout->descriptor_size))));
    nb::object rec_dtype = np.attr("dtype")(fields);
    nb::object out_obj = np.attr("empty")(static_cast<Py_ssize_t>(layout->count), "dtype"_a = rec_dtype);
    auto out_arr = b::as_array(out_obj);
    if (total > 0) {
        std::memcpy(out_arr.mutable_data(), values.data(), total * sizeof(double));
    }
    return out_obj;
}

} // namespace

void bind_api_io(nb::module_& m) {
    auto sub = m.def_submodule("io");
    sub.attr("__file__") = nb::none();

    nb::class_<ImageCollection>(sub, "ImageCollection")
        .def(nb::init<nb::object, bool, nb::object, nb::kwargs>(),
             "load_pattern"_a, "conserve_memory"_a = true, "load_func"_a = nb::none(), "load_func_kwargs"_a)
        .def_prop_ro("files", &ImageCollection::files)
        .def_prop_ro("conserve_memory", &ImageCollection::conserve_memory)
        .def_prop_ro("load_func", &ImageCollection::load_func)
        .def_prop_ro("data", &ImageCollection::data)
        .def("__len__", &ImageCollection::size)
        .def("__getitem__", &ImageCollection::get_item)
        .def("__iter__", &ImageCollection::iter)
        .def("reload", &ImageCollection::reload, "n"_a = nb::none())
        .def("concatenate", &ImageCollection::concatenate);

    nb::class_<MultiImage, ImageCollection>(sub, "MultiImage")
        .def(nb::init<nb::object, bool, nb::object, nb::kwargs>(),
             "filename"_a, "conserve_memory"_a = true, "dtype"_a = nb::none(), "imread_kwargs"_a)
        .def_prop_ro("filename", &MultiImage::filename);

    nb::class_<ImreadCollectionWrapper> wrapper(sub, "_ImreadCollectionWrapper");
    wrapper.def("__call__", &ImreadCollectionWrapper::operator(),
                "load_pattern"_a, "conserve_memory"_a = true);

    sub.def("imread", &imread_impl,
            "fname"_a, "as_gray"_a = false, "plugin"_a = nb::none(), "plugin_args"_a);
    sub.def("imsave", &imsave_impl,
            "fname"_a, "arr"_a, "plugin"_a = nb::none(), nb::kw_only(), "check_contrast"_a = true,
            "plugin_args"_a);
    sub.def("concatenate_images", &concatenate_images_impl, "ic"_a);
    sub.def("imread_collection",
            [](nb::object load_pattern, bool conserve_memory, nb::handle /*plugin*/, nb::kwargs plugin_args) {
                return ImageCollection(std::move(load_pattern), conserve_memory, nb::none(), std::move(plugin_args));
            },
            "load_pattern"_a, "conserve_memory"_a = true, "plugin"_a = nb::none(), "plugin_args"_a);
    sub.def("imread_collection_wrapper",
            [wrapper](nb::object imread_fn) -> nb::typed<nb::object, ImreadCollectionWrapper> {
                // Construct in the known Python type's storage, without a C++ return-value lookup and move.
                auto result = nb::inst_alloc(wrapper);
                std::construct_at(nb::inst_ptr<ImreadCollectionWrapper>(result), std::move(imread_fn));
                nb::inst_mark_ready(result);
                return result;
            },
            "imread"_a);
    sub.def("load_sift", [](nb::handle f) { return load_features_impl(f, false); }, "f"_a);
    sub.def("load_surf", [](nb::handle f) { return load_features_impl(f, true); }, "f"_a);

    // Both functions own the module-local stack and access it only with the GIL held.
    auto stack = std::make_shared<std::vector<nb::object>>();
    sub.def("push", [stack](nb::object img) { stack->push_back(std::move(img)); }, "img"_a);
    sub.def("pop", [stack]() {
        if (stack->empty()) throw nb::index_error("pop from empty list");
        auto img = std::move(stack->back());
        stack->pop_back();
        return img;
    });

    sub.def("imdecode", &imdecode_impl, "data"_a, "as_gray"_a = false);
    sub.def("imencode", &imencode_impl, "ext"_a, "image"_a, "kwargs"_a);
    static PyMethodDef io_sigs[] = {
        SLIMCV_EXPOSE_SIGNATURE(imdecode, "data, as_gray=False"),
        SLIMCV_EXPOSE_SIGNATURE(imencode, "ext, image, **kwargs"),
    };
    b::expose_signature(sub, io_sigs[0]);
    b::expose_signature(sub, io_sigs[1]);

    nb::list all;
    for (const char* name : {
             "ImageCollection", "MultiImage", "concatenate_images",
             "imread", "imread_collection", "imread_collection_wrapper",
             "imsave", "load_sift", "load_surf", "pop", "push",
             "imdecode", "imencode"}) {
        all.append(name);
    }
    bind_codecs_a_io(sub, all);
    bind_codecs_b_io(sub, all);
    sub.attr("__all__") = nb::tuple(all);
}
