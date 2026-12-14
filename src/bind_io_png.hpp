#pragma once

#include "bind_api_common.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace slimcv::bindings::png {
namespace nb = nanobind;
using Byte = std::uint8_t;

inline constexpr std::string_view signature = "\x89PNG\r\n\x1a\n";
inline constexpr std::size_t max_image_bytes = 512u << 20;

inline unsigned be16(const void* data) {
    const auto* p = static_cast<const Byte*>(data);
    return (unsigned(p[0]) << 8) | p[1];
}

inline std::uint32_t be32(const void* data) {
    const auto* p = static_cast<const Byte*>(data);
    return (std::uint32_t(be16(p)) << 16) | be16(p + 2);
}

inline void append32(std::string& s, std::uint32_t n) {
    for (int shift : {24, 16, 8, 0}) s.push_back(static_cast<char>(n >> shift));
}

inline nb::bytes new_bytes(std::size_t size) {
    auto* p = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size));
    if (!p) throw nb::python_error();
    return nb::steal<nb::bytes>(p);
}

struct Pass {
    std::size_t x, y, dx, dy;
};

struct Image {
    std::size_t width, height;
    unsigned depth, color;
    bool interlace;
    std::string_view palette, transparency;

    unsigned channels() const {
        switch (color) {
        case 0: case 3: return 1;
        case 2: return 3;
        case 4: return 2;
        case 6: return 4;
        default: throw nb::value_error("Invalid PNG color type");
        }
    }

    unsigned output_channels() const {
        return (color == 3 ? 3u : channels()) + !transparency.empty();
    }

    void validate() const {
        const bool packed = depth == 1 || depth == 2 || depth == 4;
        if (!(depth == 8 || (depth == 16 && color != 3) || (packed && (color == 0 || color == 3))))
            throw nb::value_error("Invalid PNG bit depth for color type");
        // Bound the expanded image, not just the compressed or packed bytes. Each
        // nonempty pass row adds one tag, so the filtered stream fits in 1 GiB.
        if (!height || !width || width > max_image_bytes / height / output_channels() / (depth == 16 ? 2 : 1))
            throw nb::value_error("Invalid or oversized PNG dimensions");
    }

    std::size_t row_bytes(std::size_t w) const {
        return depth < 8 ? (w * depth + 7) / 8 : w * channels() * (depth / 8);
    }

    template<class F>
    void passes(F visit) const {
        constexpr Pass adam7[] = {{0,0,8,8}, {4,0,8,8}, {0,4,4,8}, {2,0,4,4},
                                  {0,2,2,4}, {1,0,2,2}, {0,1,1,2}};
        if (!interlace) {
            visit(Pass{0, 0, 1, 1}, width, height, row_bytes(width));
            return;
        }
        for (auto p : adam7) {
            if (width <= p.x || height <= p.y) continue;
            const auto w = (width - p.x + p.dx - 1) / p.dx;
            const auto h = (height - p.y + p.dy - 1) / p.dy;
            visit(p, w, h, row_bytes(w));
        }
    }

    std::size_t filtered_size() const {
        std::size_t size = 0;
        passes([&](Pass, std::size_t, std::size_t h, std::size_t n) { size += h * (n + 1); });
        return size;
    }
};

// IDAT payloads form one zlib stream. Keep the common single chunk as a
// borrowed slice; for fragmented files gather only the compressed bytes.
inline nb::bytes inflate(const nb::module_& zlib, nb::handle view, std::string_view file,
                         std::size_t first, std::size_t size, std::size_t expected) {
    nb::object compressed;
    if (be32(file.data() + first) == size) {
        compressed = view[nb::slice(first + 8, first + 8 + size)];
    } else {
        auto joined = new_bytes(size);
        auto* dst = PyBytes_AS_STRING(joined.ptr());
        std::size_t offset = 0;
        while (offset < size) {
            const std::size_t n = be32(file.data() + first);
            std::memcpy(dst + offset, file.data() + first + 8, n);
            first += n + 12;
            offset += n;
        }
        compressed = std::move(joined);
    }
    auto stream = zlib.attr("decompressobj")();
    nb::bytes raw;
    try {
        // One byte of headroom detects excess output and lets zlib consume the
        // trailer. Never call flush(), which has no hard output limit.
        raw = nb::cast<nb::bytes>(stream.attr("decompress")(compressed, expected + 1));
    } catch (nb::python_error& e) {
        if (!e.matches(zlib.attr("error"))) throw;
        throw nb::value_error("Invalid PNG zlib stream");
    }
    if (raw.size() != expected || !nb::cast<bool>(stream.attr("eof")) ||
        nb::cast<nb::bytes>(stream.attr("unused_data")).size() ||
        nb::cast<nb::bytes>(stream.attr("unconsumed_tail")).size())
        throw nb::value_error("Invalid or truncated PNG pixel data");
    return raw;
}

inline nb::bytes parse(const nb::bytes& source, Image& image) {
    auto zlib = nb::module_::import_("zlib");
    auto crc32 = zlib.attr("crc32");
    auto* mv = PyMemoryView_FromObject(source.ptr());
    if (!mv) throw nb::python_error();
    auto view = nb::steal<nb::object>(mv);
    const std::string_view file(source.c_str(), source.size());
    std::size_t pos = signature.size(), first_data = 0, end_data = 0, data_size = 0;
    while (file.size() - pos >= 12) {
        const auto start = pos;
        const std::size_t n = be32(file.data() + pos);
        if (n > 0x7fffffffu || n > file.size() - pos - 12)
            throw nb::value_error("Truncated or oversized PNG chunk");
        const auto type = file.substr(pos + 4, 4);
        const auto data = file.substr(pos + 8, n);
        pos += n + 12;
        for (char c : type) {
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')))
                throw nb::value_error("Invalid PNG chunk name");
        }
        if (type[2] >= 'a') throw nb::value_error("Invalid PNG reserved chunk bit");
        const auto crc = nb::cast<std::uint32_t>(crc32(view[nb::slice(start + 4, pos - 4)]));
        if (crc != be32(file.data() + pos - 4)) throw nb::value_error("Invalid PNG chunk CRC");

        if (start == signature.size()) {
            if (type != "IHDR" || n != 13 || data[10] || data[11] || Byte(data[12]) > 1)
                throw nb::value_error("Invalid PNG header");
            image = {be32(data.data()), be32(data.data() + 4), Byte(data[8]), Byte(data[9]), data[12] != 0, {}, {}};
            image.validate();
        } else if (type == "PLTE") {
            if (first_data || !image.palette.empty() || !image.transparency.empty() ||
                image.color == 0 || image.color == 4 || !n || n > 768 || n % 3 ||
                (image.color == 3 && n / 3 > (1u << image.depth)))
                throw nb::value_error("Invalid PNG palette");
            image.palette = data;
        } else if (type == "tRNS") {
            if (first_data || !image.transparency.empty() || !n ||
                (image.color == 3 ? n > image.palette.size() / 3 :
                 (image.color != 0 && image.color != 2) || n != 2 * image.channels()))
                throw nb::value_error("Invalid PNG transparency");
            if (image.color != 3) {
                for (std::size_t i = 0; i < n; i += 2)
                    if (be16(data.data() + i) >= (1u << image.depth))
                        throw nb::value_error("Invalid PNG transparency key");
            }
            image.transparency = data;
        } else if (type == "IDAT") {
            if ((first_data && end_data != start) || (image.color == 3 && image.palette.empty()))
                throw nb::value_error("Invalid PNG image data sequence");
            if (!first_data) first_data = start;
            end_data = pos;
            data_size += n;
        } else if (type == "IEND") {
            if (n || !data_size || pos != file.size()) throw nb::value_error("Invalid PNG end chunk");
            image.validate(); // includes any added transparency channel
            return inflate(zlib, view, file, first_data, data_size, image.filtered_size());
        } else if (type[0] < 'a') {
            throw nb::value_error("Unexpected critical PNG chunk");
        }
        // Ancillary metadata is CRC-checked but never inflated or applied to samples.
    }
    throw nb::value_error("Truncated PNG file");
}

inline int paeth(int a, int b, int c) {
    const int da = std::abs(b - c), db = std::abs(a - c), dc = std::abs(a + b - 2 * c);
    return da <= db && da <= dc ? a : db <= dc ? b : c;
}

inline void unfilter(Byte* out, const Byte* raw, const Byte* prev, std::size_t n, std::size_t bpp) {
    unsigned filter = *raw++;
    if (!prev && filter == 2) filter = 0;
    if (!prev && filter == 4) filter = 1;
    switch (filter) {
    case 0:
        std::memcpy(out, raw, n);
        break;
    case 1:
        std::memcpy(out, raw, bpp);
        for (std::size_t i = bpp; i < n; ++i) out[i] = Byte(raw[i] + out[i - bpp]);
        break;
    case 2:
        for (std::size_t i = 0; i < n; ++i) out[i] = Byte(raw[i] + prev[i]);
        break;
    case 3:
        for (std::size_t i = 0; i < n; ++i)
            out[i] = Byte(raw[i] + ((i < bpp ? 0 : out[i - bpp]) + (prev ? prev[i] : 0)) / 2);
        break;
    case 4:
        for (std::size_t i = 0; i < bpp; ++i) out[i] = Byte(raw[i] + prev[i]);
        for (std::size_t i = bpp; i < n; ++i)
            out[i] = Byte(raw[i] + paeth(out[i - bpp], prev[i], prev[i - bpp]));
        break;
    default: throw std::invalid_argument("Invalid PNG scanline filter");
    }
}

template<class T>
inline void unpack(const Image& image, const Byte* row, T* dst, std::size_t w, std::size_t dx) {
    const auto channels = image.channels(), out = image.output_channels();
    const auto depth = image.depth;
    const unsigned mask = (1u << depth) - 1;
    const auto alpha = image.transparency;
    for (std::size_t x = 0; x < w; ++x) {
        auto* pixel = dst + x * dx * out;
        if (image.color == 3 || depth < 8) {
            const auto sample = (row[x * depth / 8] >> (8 - depth - x * depth % 8)) & mask;
            if (image.color == 3) {
                if (sample >= image.palette.size() / 3) throw std::invalid_argument("Invalid PNG palette index");
                for (unsigned c = 0; c < 3; ++c) pixel[c] = Byte(image.palette[3 * sample + c]);
                if (!alpha.empty()) pixel[3] = sample < alpha.size() ? Byte(alpha[sample]) : 255;
            } else {
                pixel[0] = T(sample * 255 / mask);
                if (!alpha.empty()) pixel[1] = sample == be16(alpha.data()) ? 0 : 255;
            }
        } else {
            bool transparent = !alpha.empty();
            for (unsigned c = 0; c < channels; ++c, row += sizeof(T)) {
                const auto sample = sizeof(T) == 1 ? *row : be16(row);
                pixel[c] = T(sample);
                if (transparent && sample != be16(alpha.data() + 2 * c)) transparent = false;
            }
            if (!alpha.empty()) pixel[channels] = T(transparent ? 0 : mask);
        }
    }
}

template<class T>
inline array decode_pixels(const Image& image, const Byte* raw, bool as_gray) {
    const auto ch = image.output_channels();
    const Py_ssize_t shape[]{Py_ssize_t(image.height), Py_ssize_t(image.width), Py_ssize_t(ch)};
    auto result = empty_c_array<T>(shape, ch == 1 ? 2 : 3);
    auto* pixels = result.mutable_data();
    const bool direct = !image.interlace && image.depth == 8 && image.color != 3 && image.transparency.empty();
    const auto bpp = image.row_bytes(1);
    {
        optional_gil_release release(image.height * image.width >= 16384);
        std::unique_ptr<Byte[]> scratch;
        image.passes([&](Pass p, std::size_t w, std::size_t h, std::size_t n) {
            const Byte* prev = nullptr;
            for (std::size_t y = 0; y < h; ++y, raw += n + 1) {
                auto* dst = pixels + ((p.y + y * p.dy) * image.width + p.x) * ch;
                if (direct) {
                    auto* row = reinterpret_cast<Byte*>(dst);
                    unfilter(row, raw, prev, n, bpp);
                    prev = row;
                } else {
                    const Byte* row = raw + 1;
                    if (*raw) {
                        if (!scratch) scratch = std::make_unique_for_overwrite<Byte[]>(
                            image.row_bytes(image.width) * (image.height > 1 ? 2 : 1));
                        auto* unpacked = scratch.get() + (y % 2) * n;
                        unfilter(unpacked, raw, prev, n, bpp);
                        row = unpacked;
                    }
                    unpack(image, row, dst, w, p.dx);
                    prev = row;
                }
            }
        });
    }
    if (as_gray && ch == 2) {
        // Gray + alpha uses the same white background as rgba2rgb, without
        // expanding each gray sample to three identical color channels.
        auto gray = empty_c_array<double>(shape, 2);
        auto* dst = gray.mutable_data();
        const auto count = image.width * image.height;
        constexpr double scale = 1.0 / (sizeof(T) == 1 ? 255 : 65535);
        {
            optional_gil_release release(count >= 16384);
            for (std::size_t i = 0; i < count; ++i) {
                const double a = pixels[2 * i + 1] * scale;
                dst[i] = (1 - a) + a * (pixels[2 * i] * scale);
            }
        }
        return gray;
    }
    return result;
}

inline array decode(const nb::bytes& file, bool as_gray) {
    Image image{};
    const auto bytes = parse(file, image);
    const auto* raw = reinterpret_cast<const Byte*>(bytes.c_str());
    return image.depth == 16 ? decode_pixels<std::uint16_t>(image, raw, as_gray)
                             : decode_pixels<Byte>(image, raw, as_gray);
}

inline int option(const nb::kwargs& args, const char* name, int fallback, int lo, int hi) {
    if (!args.contains(name)) return fallback;
    const long value = PyLong_AsLong(args[name].ptr());
    if (value == -1 && PyErr_Occurred()) throw nb::python_error();
    if (value < lo || value > hi) throw nb::value_error((std::string("Invalid PNG ") + name).c_str());
    return static_cast<int>(value);
}

struct Input {
    const Byte* pixels;
    Py_ssize_t row, column, channel;
    bool swap;
};

inline void pack(const Image& image, const Input& input, const Byte* src, Byte* dst,
                 std::size_t w, std::size_t dx, std::size_t n) {
    const auto depth = image.depth;
    const auto channels = image.channels();
    if (depth < 8) std::memset(dst, 0, n);
    for (std::size_t x = 0; x < w; ++x) {
        const auto* pixel = src + Py_ssize_t(x * dx) * input.column;
        if (image.color == 3 && *pixel >= image.palette.size() / 3)
            throw std::invalid_argument("Invalid PNG palette index");
        if (depth < 8) {
            const unsigned v = image.color == 3 ? *pixel : (*pixel * ((1u << depth) - 1) + 127) / 255;
            dst[x * depth / 8] |= Byte(v << (8 - depth - x * depth % 8));
        } else {
            for (unsigned c = 0; c < channels; ++c) {
                const auto* sample = pixel + Py_ssize_t(c) * input.channel;
                *dst++ = sample[input.swap];
                if (depth == 16) *dst++ = sample[!input.swap];
            }
        }
    }
}

inline void filter_rows(const Image& image, const Input& input, Byte* dst, bool compress) {
    const auto bpp = image.row_bytes(1);
    const bool filter = compress && image.depth >= 8 && image.color != 3;
    const bool contiguous = image.depth >= 8 && image.color != 3 && !input.swap &&
                            input.column == Py_ssize_t(bpp) && input.channel == Py_ssize_t(image.depth / 8);
    image.passes([&](Pass p, std::size_t w, std::size_t h, std::size_t n) {
        const bool direct = contiguous && p.dx == 1;
        // Gather only when packing, swapping bytes or handling a strided pass.
        // Up runs backwards so the previous scanline is still unfiltered.
        const auto* origin = input.pixels + Py_ssize_t(p.y) * input.row + Py_ssize_t(p.x) * input.column;
        if (!direct) {
            for (std::size_t y = 0; y < h; ++y)
                pack(image, input, origin + Py_ssize_t(y * p.dy) * input.row,
                     dst + y * (n + 1) + 1, w, p.dx, n);
        }
        for (std::size_t y = h; y-- > 0;) {
            auto* out = dst + y * (n + 1) + 1;
            const auto* src = direct ? origin + Py_ssize_t(y * p.dy) * input.row : out;
            if (!filter) {
                out[-1] = 0;
                if (direct) std::memcpy(out, src, n);
            } else if (y) {
                out[-1] = 2;
                const auto* prev = direct ? src - Py_ssize_t(p.dy) * input.row : src - (n + 1);
                for (std::size_t i = 0; i < n; ++i) out[i] = Byte(src[i] - prev[i]);
            } else {
                out[-1] = 1;
                for (std::size_t i = n; i-- > bpp;) out[i] = Byte(src[i] - src[i - bpp]);
                if (direct) std::memcpy(out, src, bpp);
            }
        }
        dst += h * (n + 1);
    });
}

inline nb::tuple encode(const array& arr, const nb::kwargs& args) {
    const int level = option(args, "compress_level", -1, -1, 9);
    const bool interlace = option(args, "interlace", 0, 0, 1) != 0;
    std::string palette, transparency;
    if (args.contains("palette") && !args["palette"].is_none()) {
        const auto colors = as_array(args["palette"]);
        if (colors.ndim() != 2 || colors.shape(0) < 1 || colors.shape(0) > 256 ||
            (colors.shape(1) != 3 && colors.shape(1) != 4) || colors.dtype().num() != NPY_UINT8)
            throw nb::value_error("PNG palette must be an (N, 3|4) uint8 array with 1 to 256 colors");
        const auto entries = as_c_array<Byte>(colors);
        for (Py_ssize_t i = 0; i < entries.shape(0); ++i) {
            const auto* p = entries.data() + i * entries.shape(1);
            palette.append(reinterpret_cast<const char*>(p), 3);
            if (entries.shape(1) == 4) transparency.push_back(static_cast<char>(p[3]));
        }
    }
    const int bits = option(args, "bits", 0, 1, 16);
    if (arr.ndim() != 2 && !(arr.ndim() == 3 && arr.shape(2) >= 1 && arr.shape(2) <= 4))
        throw nb::value_error("PNG encoder expects (H, W) or (H, W, 1|2|3|4)");
    const unsigned channels = arr.ndim() == 2 ? 1 : unsigned(arr.shape(2));
    const auto dt = arr.dtype();
    const bool wide = dt.num() == NPY_UINT16;
    if (!wide && dt.num() != NPY_UINT8) throw nb::value_error("PNG samples must be uint8 or uint16");
    const auto depth = unsigned(bits ? bits : wide ? 16 : 8);
    if ((depth == 16) != wide) throw nb::value_error("PNG bit depth does not match input dtype");
    if (!palette.empty() && (channels != 1 || wide || palette.size() / 3 > (1u << depth)))
        throw nb::value_error("PNG palette requires single-channel indices and sufficient bit depth");
    constexpr unsigned types[]{0, 4, 2, 6};
    Image image{std::size_t(arr.shape(1)), std::size_t(arr.shape(0)), depth,
                palette.empty() ? types[channels - 1] : 3u, interlace, palette, transparency};
    image.validate();
    const ValidatedView view(arr, dt, "PNG input changed during encoding",
                             {.require_c_style = false, .require_aligned = false, .require_native = false});
    auto zlib = nb::module_::import_("zlib");
    nb::bytes compressed;
    {
        auto raw = new_bytes(image.filtered_size());
        auto* dst = reinterpret_cast<Byte*>(PyBytes_AS_STRING(raw.ptr()));
        view.validate();
        const bool swap = wide && (dt.byteorder() == '<' ||
                          (dt.byteorder() == '=' && std::endian::native == std::endian::little));
        const Input input{static_cast<const Byte*>(arr.data()), arr.strides(0), arr.strides(1),
                          channels > 1 ? arr.strides(2) : dt.itemsize(), swap};
        {
            optional_gil_release release(raw.size() >= 65536);
            filter_rows(image, input, dst, level != 0);
        }
        compressed = nb::cast<nb::bytes>(zlib.attr("compress")(raw, level));
    }

    // Write the compressed payload as-is between the small framing buffers.
    auto crc32 = zlib.attr("crc32");
    auto chunk = [&](std::string& dest, std::string_view type, std::string_view data) {
        append32(dest, static_cast<std::uint32_t>(data.size()));
        auto start = dest.size();
        dest += type;
        dest += data;
        append32(dest, nb::cast<std::uint32_t>(crc32(nb::bytes(dest.data() + start, 4 + data.size()))));
    };
    std::string prefix(signature), header, suffix;
    append32(header, static_cast<std::uint32_t>(image.width));
    append32(header, static_cast<std::uint32_t>(image.height));
    header.push_back(static_cast<char>(depth));
    header.push_back(static_cast<char>(image.color));
    header.append(2, '\0');
    header.push_back(static_cast<char>(interlace));
    chunk(prefix, "IHDR", header);
    if (!palette.empty()) chunk(prefix, "PLTE", palette);
    if (!transparency.empty()) chunk(prefix, "tRNS", transparency);
    append32(prefix, static_cast<std::uint32_t>(compressed.size()));
    prefix += "IDAT";
    append32(suffix, nb::cast<std::uint32_t>(crc32(compressed, crc32(nb::bytes("IDAT", 4)))));
    chunk(suffix, "IEND", {});
    return nb::make_tuple(nb::bytes(prefix.data(), prefix.size()), compressed, nb::bytes(suffix.data(), suffix.size()));
}

} // namespace slimcv::bindings::png
