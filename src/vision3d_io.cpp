#include "slimcv/vision3d_io.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace slimcv::vision3d {
namespace {

inline bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && is_ascii_space(sv.front())) sv.remove_prefix(1);
    while (!sv.empty() && is_ascii_space(sv.back())) sv.remove_suffix(1);
    return sv;
}

std::vector<std::string_view> split_ws(std::string_view sv) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < sv.size()) {
        while (i < sv.size() && is_ascii_space(sv[i])) ++i;
        if (i >= sv.size()) break;
        std::size_t j = i;
        while (j < sv.size() && !is_ascii_space(sv[j])) ++j;
        out.push_back(sv.substr(i, j - i));
        i = j;
    }
    return out;
}

bool parse_i64(std::string_view sv, std::int64_t& out) noexcept {
    if (sv.empty()) return false;
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    return res.ec == std::errc{} && res.ptr == sv.data() + sv.size();
}

bool parse_f64(std::string_view sv, double& out) noexcept {
    if (sv.empty()) return false;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    if (res.ec == std::errc{} && res.ptr == sv.data() + sv.size()) {
        return true;
    }
#endif
    char buf[128];
    if (sv.size() < sizeof(buf)) {
        std::memcpy(buf, sv.data(), sv.size());
        buf[sv.size()] = '\0';
        char* end = nullptr;
        out = std::strtod(buf, &end);
        return end == buf + sv.size();
    }
    std::string tmp(sv);
    char* end = nullptr;
    out = std::strtod(tmp.c_str(), &end);
    return end == tmp.c_str() + tmp.size();
}

// ---------- PLY Helpers ----------

enum class PlyFormat {
    ascii,
    binary_le,
    binary_be,
};

enum class PlyScalarType {
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    f32,
    f64,
};

PlyScalarType parse_ply_type(std::string_view s) {
    if (s == "char" || s == "int8") return PlyScalarType::i8;
    if (s == "uchar" || s == "uint8") return PlyScalarType::u8;
    if (s == "short" || s == "int16") return PlyScalarType::i16;
    if (s == "ushort" || s == "uint16") return PlyScalarType::u16;
    if (s == "int" || s == "int32") return PlyScalarType::i32;
    if (s == "uint" || s == "uint32") return PlyScalarType::u32;
    if (s == "float" || s == "float32") return PlyScalarType::f32;
    if (s == "double" || s == "float64") return PlyScalarType::f64;
    throw std::runtime_error("Unsupported PLY property type: " + std::string(s));
}

std::size_t ply_type_size(PlyScalarType t) noexcept {
    switch (t) {
        case PlyScalarType::i8:
        case PlyScalarType::u8: return 1;
        case PlyScalarType::i16:
        case PlyScalarType::u16: return 2;
        case PlyScalarType::i32:
        case PlyScalarType::u32:
        case PlyScalarType::f32: return 4;
        case PlyScalarType::f64: return 8;
    }
    return 0;
}

template <typename T>
T read_endian(const std::uint8_t* p, bool big_endian) noexcept {
    std::array<std::uint8_t, sizeof(T)> buf{};
    if (big_endian) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            buf[i] = p[sizeof(T) - 1 - i];
        }
    } else {
        std::memcpy(buf.data(), p, sizeof(T));
    }
    T val{};
    std::memcpy(&val, buf.data(), sizeof(T));
    return val;
}

double read_ply_binary_as_double(
    const std::uint8_t* data, std::size_t size, std::size_t& pos,
    PlyScalarType t, bool big_endian) {
    const std::size_t sz = ply_type_size(t);
    if (pos + sz > size) {
        throw std::runtime_error("Truncated binary PLY payload");
    }
    const std::uint8_t* p = data + pos;
    pos += sz;
    switch (t) {
        case PlyScalarType::i8: return static_cast<double>(static_cast<std::int8_t>(p[0]));
        case PlyScalarType::u8: return static_cast<double>(p[0]);
        case PlyScalarType::i16: return static_cast<double>(read_endian<std::int16_t>(p, big_endian));
        case PlyScalarType::u16: return static_cast<double>(read_endian<std::uint16_t>(p, big_endian));
        case PlyScalarType::i32: return static_cast<double>(read_endian<std::int32_t>(p, big_endian));
        case PlyScalarType::u32: return static_cast<double>(read_endian<std::uint32_t>(p, big_endian));
        case PlyScalarType::f32: return static_cast<double>(read_endian<float>(p, big_endian));
        case PlyScalarType::f64: return read_endian<double>(p, big_endian);
    }
    return 0.0;
}

std::int64_t read_ply_binary_as_i64(
    const std::uint8_t* data, std::size_t size, std::size_t& pos,
    PlyScalarType t, bool big_endian) {
    const std::size_t sz = ply_type_size(t);
    if (pos + sz > size) {
        throw std::runtime_error("Truncated binary PLY payload");
    }
    const std::uint8_t* p = data + pos;
    pos += sz;
    switch (t) {
        case PlyScalarType::i8: return static_cast<std::int64_t>(static_cast<std::int8_t>(p[0]));
        case PlyScalarType::u8: return static_cast<std::int64_t>(p[0]);
        case PlyScalarType::i16: return static_cast<std::int64_t>(read_endian<std::int16_t>(p, big_endian));
        case PlyScalarType::u16: return static_cast<std::int64_t>(read_endian<std::uint16_t>(p, big_endian));
        case PlyScalarType::i32: return static_cast<std::int64_t>(read_endian<std::int32_t>(p, big_endian));
        case PlyScalarType::u32: return static_cast<std::int64_t>(read_endian<std::uint32_t>(p, big_endian));
        case PlyScalarType::f32: return static_cast<std::int64_t>(read_endian<float>(p, big_endian));
        case PlyScalarType::f64: return static_cast<std::int64_t>(read_endian<double>(p, big_endian));
    }
    return 0;
}

struct PlyProperty {
    std::string name;
    bool is_list = false;
    PlyScalarType count_type = PlyScalarType::u8;
    PlyScalarType value_type = PlyScalarType::f32;
};

struct PlyElement {
    std::string name;
    std::size_t count = 0;
    std::vector<PlyProperty> props;
};

double normalize_ply_color(double raw, PlyScalarType t) noexcept {
    if (t == PlyScalarType::u8) return raw / 255.0;
    if (t == PlyScalarType::u16) return raw / 65535.0;
    return raw;
}

void validate_write_mesh_args(
    const double* verts, std::size_t n_verts,
    const std::int64_t* faces, std::size_t n_faces,
    const double* normals, const double* colors) {
    if (n_verts > 0 && !verts) {
        throw std::invalid_argument("verts pointer must not be null");
    }
    if (n_faces > 0 && !faces) {
        throw std::invalid_argument("faces pointer must not be null");
    }
    const auto nv = static_cast<std::int64_t>(n_verts);
    for (std::size_t i = 0; i < n_faces * 3; ++i) {
        if (faces[i] < 0 || faces[i] >= nv) {
            throw std::out_of_range("face vertex index out of range");
        }
    }
    (void)normals;
    (void)colors;
}

std::string read_file_binary_str(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open file for reading: " + path);
    }
    const auto end_pos = ifs.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("Failed to determine file size: " + path);
    }
    const auto sz = static_cast<std::size_t>(end_pos);
    std::string buf(sz, '\0');
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(buf.data(), static_cast<std::streamsize>(sz))) {
        throw std::runtime_error("Failed to read file: " + path);
    }
    return buf;
}

void write_file_binary_bytes(const std::string& path, const char* data, std::size_t size) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open file for writing: " + path);
    }
    if (size > 0 && !ofs.write(data, static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Failed to write file: " + path);
    }
}

}  // namespace

PlyMeshData read_ply_bytes(const std::uint8_t* data, std::size_t size) {
    if (!data || size == 0) {
        throw std::runtime_error("Empty PLY input");
    }
    const std::string_view raw(reinterpret_cast<const char*>(data), size);

    std::size_t pos = 0;
    auto next_line = [&](std::string_view& line_out) -> bool {
        if (pos >= raw.size()) return false;
        const std::size_t nl = raw.find('\n', pos);
        if (nl == std::string_view::npos) {
            line_out = raw.substr(pos);
            pos = raw.size();
        } else {
            line_out = raw.substr(pos, nl - pos);
            pos = nl + 1;
        }
        if (!line_out.empty() && line_out.back() == '\r') {
            line_out.remove_suffix(1);
        }
        return true;
    };

    std::string_view first_line;
    if (!next_line(first_line) || trim_sv(first_line) != "ply") {
        throw std::runtime_error("Invalid PLY header: missing 'ply' magic");
    }

    PlyFormat fmt = PlyFormat::ascii;
    bool have_format = false;
    bool have_end_header = false;
    std::vector<PlyElement> elements;

    std::string_view line;
    while (next_line(line)) {
        const auto tokens = split_ws(line);
        if (tokens.empty()) continue;
        const std::string_view kw = tokens[0];
        if (kw == "comment" || kw == "obj_info") {
            continue;
        }
        if (kw == "end_header") {
            have_end_header = true;
            break;
        }
        if (kw == "format") {
            if (tokens.size() < 2) throw std::runtime_error("Invalid PLY format line");
            if (tokens[1] == "ascii") fmt = PlyFormat::ascii;
            else if (tokens[1] == "binary_little_endian") fmt = PlyFormat::binary_le;
            else if (tokens[1] == "binary_big_endian") fmt = PlyFormat::binary_be;
            else throw std::runtime_error("Unsupported PLY format: " + std::string(tokens[1]));
            have_format = true;
        } else if (kw == "element") {
            if (tokens.size() < 3) throw std::runtime_error("Invalid PLY element line");
            std::int64_t cnt = 0;
            if (!parse_i64(tokens[2], cnt) || cnt < 0) {
                throw std::runtime_error("Invalid PLY element count");
            }
            elements.push_back(PlyElement{std::string(tokens[1]), static_cast<std::size_t>(cnt), {}});
        } else if (kw == "property") {
            if (elements.empty()) {
                throw std::runtime_error("PLY property before any element");
            }
            if (tokens.size() >= 5 && tokens[1] == "list") {
                PlyProperty prop;
                prop.is_list = true;
                prop.count_type = parse_ply_type(tokens[2]);
                prop.value_type = parse_ply_type(tokens[3]);
                prop.name = std::string(tokens[4]);
                elements.back().props.push_back(std::move(prop));
            } else if (tokens.size() >= 3) {
                PlyProperty prop;
                prop.is_list = false;
                prop.value_type = parse_ply_type(tokens[1]);
                prop.name = std::string(tokens[2]);
                elements.back().props.push_back(std::move(prop));
            } else {
                throw std::runtime_error("Invalid PLY property line");
            }
        }
    }

    if (!have_format || !have_end_header) {
        throw std::runtime_error("Incomplete PLY header");
    }

    PlyMeshData mesh;
    std::size_t n_verts = 0;

    // Locate vertex property indices if present.
    auto find_prop = [](const PlyElement& el, std::string_view n1, std::string_view n2 = "") -> int {
        for (std::size_t i = 0; i < el.props.size(); ++i) {
            if (!el.props[i].is_list &&
                (el.props[i].name == n1 || (!n2.empty() && el.props[i].name == n2))) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };

    if (fmt == PlyFormat::ascii) {
        std::size_t cursor = pos;
        auto next_tok = [&](std::string_view& tok_out) -> bool {
            while (cursor < raw.size() && is_ascii_space(raw[cursor])) ++cursor;
            if (cursor >= raw.size()) return false;
            std::size_t j = cursor;
            while (j < raw.size() && !is_ascii_space(raw[j])) ++j;
            tok_out = raw.substr(cursor, j - cursor);
            cursor = j;
            return true;
        };
        auto next_f64 = [&]() -> double {
            std::string_view tok;
            double v = 0.0;
            if (!next_tok(tok) || !parse_f64(tok, v)) {
                throw std::runtime_error("Truncated or malformed ASCII PLY number");
            }
            return v;
        };
        auto next_i64 = [&]() -> std::int64_t {
            std::string_view tok;
            std::int64_t v = 0;
            if (!next_tok(tok) || !parse_i64(tok, v)) {
                throw std::runtime_error("Truncated or malformed ASCII PLY integer");
            }
            return v;
        };

        for (const auto& el : elements) {
            if (el.name == "vertex") {
                n_verts = el.count;
                const int ix = find_prop(el, "x");
                const int iy = find_prop(el, "y");
                const int iz = find_prop(el, "z");
                const int inx = find_prop(el, "nx");
                const int iny = find_prop(el, "ny");
                const int inz = find_prop(el, "nz");
                const int ir = find_prop(el, "red", "r");
                const int ig = find_prop(el, "green", "g");
                const int ib = find_prop(el, "blue", "b");

                const bool has_xyz = (ix >= 0 && iy >= 0 && iz >= 0);
                mesh.has_normals = (inx >= 0 && iny >= 0 && inz >= 0);
                mesh.has_colors = (ir >= 0 && ig >= 0 && ib >= 0);
                mesh.vertices.resize(n_verts * 3, 0.0);
                if (mesh.has_normals) mesh.normals.resize(n_verts * 3, 0.0);
                if (mesh.has_colors) mesh.colors.resize(n_verts * 3, 0.0);

                for (std::size_t vi = 0; vi < n_verts; ++vi) {
                    for (std::size_t pi = 0; pi < el.props.size(); ++pi) {
                        const auto& pr = el.props[pi];
                        if (pr.is_list) {
                            const std::int64_t cnt = next_i64();
                            for (std::int64_t k = 0; k < cnt; ++k) (void)next_f64();
                            continue;
                        }
                        const double val = next_f64();
                        const int ip = static_cast<int>(pi);
                        if (has_xyz) {
                            if (ip == ix) mesh.vertices[vi * 3 + 0] = val;
                            else if (ip == iy) mesh.vertices[vi * 3 + 1] = val;
                            else if (ip == iz) mesh.vertices[vi * 3 + 2] = val;
                        }
                        if (mesh.has_normals) {
                            if (ip == inx) mesh.normals[vi * 3 + 0] = val;
                            else if (ip == iny) mesh.normals[vi * 3 + 1] = val;
                            else if (ip == inz) mesh.normals[vi * 3 + 2] = val;
                        }
                        if (mesh.has_colors) {
                            if (ip == ir) mesh.colors[vi * 3 + 0] = normalize_ply_color(val, pr.value_type);
                            else if (ip == ig) mesh.colors[vi * 3 + 1] = normalize_ply_color(val, pr.value_type);
                            else if (ip == ib) mesh.colors[vi * 3 + 2] = normalize_ply_color(val, pr.value_type);
                        }
                    }
                }
            } else if (el.name == "face") {
                std::vector<std::int64_t> poly;
                for (std::size_t fi = 0; fi < el.count; ++fi) {
                    for (const auto& pr : el.props) {
                        if (pr.is_list) {
                            const std::int64_t cnt = next_i64();
                            if (cnt < 0) throw std::runtime_error("Negative face vertex count in PLY");
                            const bool is_vidx = (pr.name == "vertex_indices" || pr.name == "vertex_index");
                            poly.clear();
                            for (std::int64_t k = 0; k < cnt; ++k) {
                                const std::int64_t v = next_i64();
                                if (is_vidx) {
                                    if (v < 0 || static_cast<std::size_t>(v) >= n_verts) {
                                        throw std::out_of_range("PLY face vertex index out of range");
                                    }
                                    poly.push_back(v);
                                }
                            }
                            if (is_vidx && poly.size() >= 3) {
                                for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                                    mesh.faces.push_back(poly[0]);
                                    mesh.faces.push_back(poly[k]);
                                    mesh.faces.push_back(poly[k + 1]);
                                }
                            }
                        } else {
                            (void)next_f64();
                        }
                    }
                }
            } else {
                for (std::size_t ei = 0; ei < el.count; ++ei) {
                    for (const auto& pr : el.props) {
                        if (pr.is_list) {
                            const std::int64_t cnt = next_i64();
                            for (std::int64_t k = 0; k < cnt; ++k) (void)next_f64();
                        } else {
                            (void)next_f64();
                        }
                    }
                }
            }
        }
    } else {
        const bool big_endian = (fmt == PlyFormat::binary_be);
        std::size_t cursor = pos;
        for (const auto& el : elements) {
            if (el.name == "vertex") {
                n_verts = el.count;
                const int ix = find_prop(el, "x");
                const int iy = find_prop(el, "y");
                const int iz = find_prop(el, "z");
                const int inx = find_prop(el, "nx");
                const int iny = find_prop(el, "ny");
                const int inz = find_prop(el, "nz");
                const int ir = find_prop(el, "red", "r");
                const int ig = find_prop(el, "green", "g");
                const int ib = find_prop(el, "blue", "b");

                const bool has_xyz = (ix >= 0 && iy >= 0 && iz >= 0);
                mesh.has_normals = (inx >= 0 && iny >= 0 && inz >= 0);
                mesh.has_colors = (ir >= 0 && ig >= 0 && ib >= 0);
                mesh.vertices.resize(n_verts * 3, 0.0);
                if (mesh.has_normals) mesh.normals.resize(n_verts * 3, 0.0);
                if (mesh.has_colors) mesh.colors.resize(n_verts * 3, 0.0);

                for (std::size_t vi = 0; vi < n_verts; ++vi) {
                    for (std::size_t pi = 0; pi < el.props.size(); ++pi) {
                        const auto& pr = el.props[pi];
                        if (pr.is_list) {
                            const std::int64_t cnt = read_ply_binary_as_i64(data, size, cursor, pr.count_type, big_endian);
                            const std::size_t skip = static_cast<std::size_t>(std::max<std::int64_t>(0, cnt)) *
                                                     ply_type_size(pr.value_type);
                            if (cursor + skip > size) throw std::runtime_error("Truncated binary PLY payload");
                            cursor += skip;
                            continue;
                        }
                        const double val = read_ply_binary_as_double(data, size, cursor, pr.value_type, big_endian);
                        const int ip = static_cast<int>(pi);
                        if (has_xyz) {
                            if (ip == ix) mesh.vertices[vi * 3 + 0] = val;
                            else if (ip == iy) mesh.vertices[vi * 3 + 1] = val;
                            else if (ip == iz) mesh.vertices[vi * 3 + 2] = val;
                        }
                        if (mesh.has_normals) {
                            if (ip == inx) mesh.normals[vi * 3 + 0] = val;
                            else if (ip == iny) mesh.normals[vi * 3 + 1] = val;
                            else if (ip == inz) mesh.normals[vi * 3 + 2] = val;
                        }
                        if (mesh.has_colors) {
                            if (ip == ir) mesh.colors[vi * 3 + 0] = normalize_ply_color(val, pr.value_type);
                            else if (ip == ig) mesh.colors[vi * 3 + 1] = normalize_ply_color(val, pr.value_type);
                            else if (ip == ib) mesh.colors[vi * 3 + 2] = normalize_ply_color(val, pr.value_type);
                        }
                    }
                }
            } else if (el.name == "face") {
                std::vector<std::int64_t> poly;
                for (std::size_t fi = 0; fi < el.count; ++fi) {
                    for (const auto& pr : el.props) {
                        if (pr.is_list) {
                            const std::int64_t cnt = read_ply_binary_as_i64(data, size, cursor, pr.count_type, big_endian);
                            if (cnt < 0) throw std::runtime_error("Negative face vertex count in PLY");
                            const bool is_vidx = (pr.name == "vertex_indices" || pr.name == "vertex_index");
                            if (!is_vidx) {
                                const std::size_t skip = static_cast<std::size_t>(cnt) * ply_type_size(pr.value_type);
                                if (cursor + skip > size) throw std::runtime_error("Truncated binary PLY payload");
                                cursor += skip;
                                continue;
                            }
                            poly.clear();
                            for (std::int64_t k = 0; k < cnt; ++k) {
                                const std::int64_t v = read_ply_binary_as_i64(data, size, cursor, pr.value_type, big_endian);
                                if (v < 0 || static_cast<std::size_t>(v) >= n_verts) {
                                    throw std::out_of_range("PLY face vertex index out of range");
                                }
                                poly.push_back(v);
                            }
                            if (poly.size() >= 3) {
                                for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                                    mesh.faces.push_back(poly[0]);
                                    mesh.faces.push_back(poly[k]);
                                    mesh.faces.push_back(poly[k + 1]);
                                }
                            }
                        } else {
                            (void)read_ply_binary_as_double(data, size, cursor, pr.value_type, big_endian);
                        }
                    }
                }
            } else {
                for (std::size_t ei = 0; ei < el.count; ++ei) {
                    for (const auto& pr : el.props) {
                        if (pr.is_list) {
                            const std::int64_t cnt = read_ply_binary_as_i64(data, size, cursor, pr.count_type, big_endian);
                            const std::size_t skip = static_cast<std::size_t>(std::max<std::int64_t>(0, cnt)) *
                                                     ply_type_size(pr.value_type);
                            if (cursor + skip > size) throw std::runtime_error("Truncated binary PLY payload");
                            cursor += skip;
                        } else {
                            (void)read_ply_binary_as_double(data, size, cursor, pr.value_type, big_endian);
                        }
                    }
                }
            }
        }
    }

    return mesh;
}

PlyMeshData read_ply_file(const std::string& path) {
    const std::string bytes = read_file_binary_str(path);
    return read_ply_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
}

std::vector<std::uint8_t> write_ply_bytes(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const double* normals,
    const double* colors,
    bool colors_u8,
    bool binary) {
    validate_write_mesh_args(verts, n_verts, faces, n_faces, normals, colors);

    std::ostringstream hdr;
    hdr.imbue(std::locale::classic());
    hdr << "ply\n";
    hdr << (binary ? "format binary_little_endian 1.0\n" : "format ascii 1.0\n");
    hdr << "element vertex " << n_verts << "\n";
    hdr << "property float x\n";
    hdr << "property float y\n";
    hdr << "property float z\n";
    if (normals != nullptr) {
        hdr << "property float nx\n";
        hdr << "property float ny\n";
        hdr << "property float nz\n";
    }
    if (colors != nullptr) {
        if (colors_u8) {
            hdr << "property uchar red\n";
            hdr << "property uchar green\n";
            hdr << "property uchar blue\n";
        } else {
            hdr << "property float red\n";
            hdr << "property float green\n";
            hdr << "property float blue\n";
        }
    }
    if (n_faces > 0) {
        hdr << "element face " << n_faces << "\n";
        hdr << "property list uchar int vertex_indices\n";
    }
    hdr << "end_header\n";

    const std::string hdr_str = hdr.str();
    std::vector<std::uint8_t> out;

    if (binary) {
        const std::size_t vert_stride = 12 + (normals ? 12 : 0) + (colors ? (colors_u8 ? 3 : 12) : 0);
        const std::size_t face_stride = 1 + 12;
        out.reserve(hdr_str.size() + n_verts * vert_stride + n_faces * face_stride);
        out.insert(out.end(), hdr_str.begin(), hdr_str.end());

        auto append_f32 = [&](double v) {
            const float f = static_cast<float>(v);
            const auto* p = reinterpret_cast<const std::uint8_t*>(&f);
            out.insert(out.end(), p, p + sizeof(float));
        };
        auto append_i32 = [&](std::int64_t v) {
            const auto i = static_cast<std::int32_t>(v);
            const auto* p = reinterpret_cast<const std::uint8_t*>(&i);
            out.insert(out.end(), p, p + sizeof(std::int32_t));
        };

        for (std::size_t i = 0; i < n_verts; ++i) {
            append_f32(verts[i * 3 + 0]);
            append_f32(verts[i * 3 + 1]);
            append_f32(verts[i * 3 + 2]);
            if (normals) {
                append_f32(normals[i * 3 + 0]);
                append_f32(normals[i * 3 + 1]);
                append_f32(normals[i * 3 + 2]);
            }
            if (colors) {
                if (colors_u8) {
                    for (int c = 0; c < 3; ++c) {
                        const double clamped = std::clamp(colors[i * 3 + c], 0.0, 255.0);
                        out.push_back(static_cast<std::uint8_t>(std::lround(clamped)));
                    }
                } else {
                    append_f32(colors[i * 3 + 0]);
                    append_f32(colors[i * 3 + 1]);
                    append_f32(colors[i * 3 + 2]);
                }
            }
        }
        for (std::size_t f = 0; f < n_faces; ++f) {
            out.push_back(std::uint8_t{3});
            append_i32(faces[f * 3 + 0]);
            append_i32(faces[f * 3 + 1]);
            append_i32(faces[f * 3 + 2]);
        }
    } else {
        std::ostringstream body;
        body.imbue(std::locale::classic());
        body << std::setprecision(9);
        for (std::size_t i = 0; i < n_verts; ++i) {
            body << verts[i * 3 + 0] << ' ' << verts[i * 3 + 1] << ' ' << verts[i * 3 + 2];
            if (normals) {
                body << ' ' << normals[i * 3 + 0] << ' ' << normals[i * 3 + 1] << ' ' << normals[i * 3 + 2];
            }
            if (colors) {
                if (colors_u8) {
                    const int r = static_cast<int>(std::lround(std::clamp(colors[i * 3 + 0], 0.0, 255.0)));
                    const int g = static_cast<int>(std::lround(std::clamp(colors[i * 3 + 1], 0.0, 255.0)));
                    const int b = static_cast<int>(std::lround(std::clamp(colors[i * 3 + 2], 0.0, 255.0)));
                    body << ' ' << r << ' ' << g << ' ' << b;
                } else {
                    body << ' ' << colors[i * 3 + 0] << ' ' << colors[i * 3 + 1] << ' ' << colors[i * 3 + 2];
                }
            }
            body << '\n';
        }
        for (std::size_t f = 0; f < n_faces; ++f) {
            body << "3 " << faces[f * 3 + 0] << ' ' << faces[f * 3 + 1] << ' ' << faces[f * 3 + 2] << '\n';
        }
        const std::string body_str = body.str();
        out.reserve(hdr_str.size() + body_str.size());
        out.insert(out.end(), hdr_str.begin(), hdr_str.end());
        out.insert(out.end(), body_str.begin(), body_str.end());
    }
    return out;
}

void write_ply_file(
    const std::string& path,
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const double* normals,
    const double* colors,
    bool colors_u8,
    bool binary) {
    const auto bytes = write_ply_bytes(verts, n_verts, faces, n_faces, normals, colors, colors_u8, binary);
    write_file_binary_bytes(path, reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

// ---------- OBJ Reader & Writer ----------

ObjMeshData read_obj_str(std::string_view text) {
    ObjMeshData mesh;
    std::vector<double> raw_vn;
    std::vector<std::array<std::int64_t, 2>> face_vert_norm_pairs;  // (v_idx, vn_idx)

    auto resolve_index = [](std::int64_t raw_idx, std::size_t count, const char* kind) -> std::int64_t {
        std::int64_t idx = (raw_idx > 0) ? (raw_idx - 1) : (static_cast<std::int64_t>(count) + raw_idx);
        if (idx < 0 || static_cast<std::size_t>(idx) >= count) {
            throw std::out_of_range(std::string("OBJ ") + kind + " index out of range");
        }
        return idx;
    };

    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t nl = text.find('\n', pos);
        std::string_view line = (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        pos = (nl == std::string_view::npos) ? text.size() : (nl + 1);

        const std::size_t hash = line.find('#');
        if (hash != std::string_view::npos) {
            line = line.substr(0, hash);
        }
        const auto tokens = split_ws(line);
        if (tokens.empty()) continue;

        const std::string_view tag = tokens[0];
        if (tag == "v") {
            if (tokens.size() < 4) throw std::runtime_error("Malformed OBJ vertex line");
            double x = 0.0, y = 0.0, z = 0.0;
            if (!parse_f64(tokens[1], x) || !parse_f64(tokens[2], y) || !parse_f64(tokens[3], z)) {
                throw std::runtime_error("Invalid OBJ vertex coordinates");
            }
            mesh.vertices.push_back(x);
            mesh.vertices.push_back(y);
            mesh.vertices.push_back(z);
        } else if (tag == "vn") {
            if (tokens.size() < 4) throw std::runtime_error("Malformed OBJ normal line");
            double nx = 0.0, ny = 0.0, nz = 0.0;
            if (!parse_f64(tokens[1], nx) || !parse_f64(tokens[2], ny) || !parse_f64(tokens[3], nz)) {
                throw std::runtime_error("Invalid OBJ normal coordinates");
            }
            raw_vn.push_back(nx);
            raw_vn.push_back(ny);
            raw_vn.push_back(nz);
        } else if (tag == "f") {
            if (tokens.size() < 4) continue;
            const std::size_t n_verts_cur = mesh.vertices.size() / 3;
            const std::size_t n_vn_cur = raw_vn.size() / 3;
            std::vector<std::int64_t> poly_v;
            poly_v.reserve(tokens.size() - 1);

            for (std::size_t ti = 1; ti < tokens.size(); ++ti) {
                const std::string_view tok = tokens[ti];
                const std::size_t s1 = tok.find('/');
                const std::string_view v_sv = (s1 == std::string_view::npos) ? tok : tok.substr(0, s1);
                std::int64_t v_raw = 0;
                if (!parse_i64(v_sv, v_raw) || v_raw == 0) {
                    throw std::runtime_error("Invalid OBJ face vertex index");
                }
                const std::int64_t v_idx = resolve_index(v_raw, n_verts_cur, "vertex");
                poly_v.push_back(v_idx);

                if (s1 != std::string_view::npos) {
                    const std::size_t s2 = tok.find('/', s1 + 1);
                    if (s2 != std::string_view::npos && s2 + 1 < tok.size()) {
                        const std::string_view vn_sv = tok.substr(s2 + 1);
                        std::int64_t vn_raw = 0;
                        if (!parse_i64(vn_sv, vn_raw) || vn_raw == 0) {
                            throw std::runtime_error("Invalid OBJ face normal index");
                        }
                        const std::int64_t vn_idx = resolve_index(vn_raw, n_vn_cur, "normal");
                        face_vert_norm_pairs.push_back({v_idx, vn_idx});
                    }
                }
            }

            for (std::size_t k = 1; k + 1 < poly_v.size(); ++k) {
                mesh.faces.push_back(poly_v[0]);
                mesh.faces.push_back(poly_v[k]);
                mesh.faces.push_back(poly_v[k + 1]);
            }
        }
    }

    const std::size_t n_verts = mesh.vertices.size() / 3;
    const std::size_t n_vn = raw_vn.size() / 3;
    if (n_vn > 0) {
        mesh.has_normals = true;
        if (!face_vert_norm_pairs.empty()) {
            mesh.normals.assign(n_verts * 3, 0.0);
            std::vector<std::size_t> counts(n_verts, 0);
            for (const auto& p : face_vert_norm_pairs) {
                const auto vi = static_cast<std::size_t>(p[0]);
                const auto vni = static_cast<std::size_t>(p[1]);
                mesh.normals[vi * 3 + 0] += raw_vn[vni * 3 + 0];
                mesh.normals[vi * 3 + 1] += raw_vn[vni * 3 + 1];
                mesh.normals[vi * 3 + 2] += raw_vn[vni * 3 + 2];
                counts[vi] += 1;
            }
            for (std::size_t i = 0; i < n_verts; ++i) {
                if (counts[i] > 1) {
                    const double nx = mesh.normals[i * 3 + 0];
                    const double ny = mesh.normals[i * 3 + 1];
                    const double nz = mesh.normals[i * 3 + 2];
                    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 0.0) {
                        const double inv = 1.0 / len;
                        mesh.normals[i * 3 + 0] = nx * inv;
                        mesh.normals[i * 3 + 1] = ny * inv;
                        mesh.normals[i * 3 + 2] = nz * inv;
                    }
                }
            }
        } else if (n_vn == n_verts) {
            mesh.normals = std::move(raw_vn);
        } else {
            mesh.normals.assign(n_verts * 3, 0.0);
            const std::size_t copy_n = std::min(n_verts, n_vn);
            std::copy_n(raw_vn.begin(), copy_n * 3, mesh.normals.begin());
        }
    }

    return mesh;
}

ObjMeshData read_obj_file(const std::string& path) {
    const std::string text = read_file_binary_str(path);
    return read_obj_str(text);
}

std::string write_obj_str(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const double* normals) {
    validate_write_mesh_args(verts, n_verts, faces, n_faces, normals, nullptr);

    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(10);

    for (std::size_t i = 0; i < n_verts; ++i) {
        oss << "v " << verts[i * 3 + 0] << ' ' << verts[i * 3 + 1] << ' ' << verts[i * 3 + 2] << '\n';
    }
    if (normals != nullptr) {
        for (std::size_t i = 0; i < n_verts; ++i) {
            oss << "vn " << normals[i * 3 + 0] << ' ' << normals[i * 3 + 1] << ' ' << normals[i * 3 + 2] << '\n';
        }
    }
    for (std::size_t f = 0; f < n_faces; ++f) {
        const std::int64_t i0 = faces[f * 3 + 0] + 1;
        const std::int64_t i1 = faces[f * 3 + 1] + 1;
        const std::int64_t i2 = faces[f * 3 + 2] + 1;
        if (normals != nullptr) {
            oss << "f " << i0 << "//" << i0 << ' ' << i1 << "//" << i1 << ' ' << i2 << "//" << i2 << '\n';
        } else {
            oss << "f " << i0 << ' ' << i1 << ' ' << i2 << '\n';
        }
    }
    return oss.str();
}

void write_obj_file(
    const std::string& path,
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const double* normals) {
    const std::string text = write_obj_str(verts, n_verts, faces, n_faces, normals);
    write_file_binary_bytes(path, text.data(), text.size());
}

}  // namespace slimcv::vision3d
