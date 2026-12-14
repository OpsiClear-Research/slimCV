#include "slimcv/cascade.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#if defined(__EMSCRIPTEN__)
#include <cstdio>
#else
#include <fstream>
#include <iterator>
#endif
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace slimcv {
namespace {

struct XmlNode {
    std::string_view name, value;
    std::vector<XmlNode> children;

    const XmlNode* find(std::string_view key) const {
        const auto item = std::find_if(children.begin(), children.end(),
                                       [key](const auto& child) { return child.name == key; });
        return item == children.end() ? nullptr : &*item;
    }

    const XmlNode& get(std::string_view key) const {
        if (const auto* node = find(key)) return *node;
        throw std::invalid_argument("Missing cascade element: " + std::string(key));
    }
};

std::string_view trim(std::string_view input) {
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return input.substr(first, input.find_last_not_of(" \t\r\n") - first + 1);
}

class XmlReader {
public:
    explicit XmlReader(std::string_view xml) : xml_(xml) {}

    XmlNode read() {
        take("\xef\xbb\xbf");
        skip();
        auto root = element(0);
        skip();
        if (!xml_.empty()) fail("Trailing XML content");
        return root;
    }

private:
    std::string_view xml_;
    std::size_t offset_ = 0;

    [[noreturn]] void fail(const char* message) const {
        throw CascadeXmlError(std::string(message) + " at byte " + std::to_string(offset_));
    }

    void advance(std::size_t length) {
        xml_.remove_prefix(length);
        offset_ += length;
    }

    bool take(std::string_view token) {
        if (xml_.substr(0, token.size()) != token) return false;
        advance(token.size());
        return true;
    }

    void spaces() {
        const auto first = xml_.find_first_not_of(" \t\r\n");
        advance(first == std::string_view::npos ? xml_.size() : first);
    }

    void through(std::string_view end) {
        const auto pos = xml_.find(end);
        if (pos == std::string_view::npos) fail("Unterminated XML construct");
        advance(pos + end.size());
    }

    void skip() {
        for (;;) {
            spaces();
            if (take("<!--")) through("-->");
            else if (take("<?")) through("?>");
            else return;
        }
    }

    std::string_view name() {
        std::size_t len = 0;
        for (const char value : xml_) {
            const auto ch = static_cast<unsigned char>(value);
            if (!std::isalnum(ch) && ch != '_' && ch != '-' && ch != ':' && ch != '.') break;
            ++len;
        }
        if (!len) fail("Expected XML name");
        const auto result = xml_.substr(0, len);
        advance(len);
        return result;
    }

    XmlNode element(int depth) {
        if (depth >= 64 || !take("<")) fail("Expected cascade XML element");
        XmlNode node{name(), {}, {}};
        spaces();
        while (!take(">")) {
            if (take("/>")) return node;
            name();
            spaces();
            if (!take("=")) fail("Expected XML attribute value");
            spaces();
            if (take("\"")) through("\"");
            else if (take("'")) through("'");
            else fail("Expected quoted XML attribute");
            spaces();
        }
        skip();
        while (!take("</")) {
            if (xml_.empty()) fail("Unclosed XML element");
            if (xml_.front() == '<') {
                node.children.push_back(element(depth + 1));
            } else {
                const auto end = xml_.find('<');
                if (end == std::string_view::npos) fail("Unclosed XML element");
                if (!node.value.empty()) fail("Mixed cascade XML text");
                node.value = trim(xml_.substr(0, end));
                advance(end);
            }
            skip();
        }
        if (name() != node.name) fail("Mismatched XML element");
        spaces();
        if (!take(">")) fail("Expected end of XML element");
        return node;
    }
};

struct NumberScanner {
    std::string_view sv;
};

NumberScanner words(std::string_view text) {
    return {text};
}

void skip_ascii_ws(std::string_view& sv) {
    while (!sv.empty()) {
        const unsigned char ch = static_cast<unsigned char>(sv.front());
        if (ch != ' ' && (ch < 0x09 || ch > 0x0d)) break;
        sv.remove_prefix(1);
    }
}

template<class T>
T number(NumberScanner& input) {
    skip_ascii_ws(input.sv);
    if (input.sv.empty()) throw std::invalid_argument("Invalid numeric value in cascade XML");
    T value{};
    const char* begin = input.sv.data();
    const char* end = begin + input.sv.size();
    if (*begin == '+') {
        ++begin;
        if (begin == end || *begin == '-' || *begin == '+') {
            throw std::invalid_argument("Invalid numeric value in cascade XML");
        }
    }
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr == begin) {
        throw std::invalid_argument("Invalid numeric value in cascade XML");
    }
    input.sv = std::string_view(ptr, static_cast<std::size_t>(end - ptr));
    return value;
}

void end_of_numbers(NumberScanner& input) {
    skip_ascii_ws(input.sv);
    if (!input.sv.empty()) {
        throw std::invalid_argument("Unexpected numeric values in cascade XML");
    }
}

template<class T>
T scalar(const XmlNode& node) {
    auto input = words(node.value);
    const auto value = number<T>(input);
    end_of_numbers(input);
    return value;
}

struct Rectangle {
    int x, y, width, height;
    float weight;
};

struct HaarStump {
    std::uint32_t rect_count;
    float threshold;
    float left;
    float right;
};

struct LbpStump {
    std::uint32_t feature;
    float left;
    float right;
    std::array<std::uint32_t, 8> lut{};
};

struct Stage {
    std::size_t begin, end;
    std::size_t rect_begin, rect_end;
    float threshold;
};

struct Cluster {
    std::int64_t r, c, width, height, count;
    CascadeDetection mean;

    void add(const CascadeDetection& box) {
        r += box.r;
        c += box.c;
        width += box.width;
        height += box.height;
        ++count;
        mean = {static_cast<int>(r / count), static_cast<int>(c / count),
                static_cast<int>(width / count), static_cast<int>(height / count)};
    }
};

float intersection(const CascadeDetection& a, const CascadeDetection& b) {
    const int width = std::min(a.c + a.width, b.c + b.width) - std::max(a.c, b.c);
    const int height = std::min(a.r + a.height, b.r + b.height) - std::max(a.r, b.r);
    if (width <= 0 || height <= 0) return 0;
    const auto smaller_area = std::min(static_cast<float>(a.width) * static_cast<float>(a.height),
                                       static_cast<float>(b.width) * static_cast<float>(b.height));
    return static_cast<float>(width) * static_cast<float>(height) / smaller_area;
}

void add_detection(std::vector<Cluster>& clusters, const CascadeDetection& box, float threshold) {
    Cluster* best = nullptr;
    for (auto& cluster : clusters) {
        const auto score = intersection(box, cluster.mean);
        if (score > threshold) {
            threshold = score;
            best = &cluster;
        }
    }
    if (best) best->add(box);
    else clusters.push_back({box.r, box.c, box.width, box.height, 1, box});
}

using Offset = std::ptrdiff_t;

template<class Off>
struct Corners {
    Off bottom_right, top_left, top_right, bottom_left;
};

template<class Off>
Corners<Off> corners(int x, int y, int width, int height, Off stride) {
    const Off top = stride * static_cast<Off>(y);
    const Off bottom = stride * static_cast<Off>(y + height);
    return {bottom + static_cast<Off>(x + width), top + static_cast<Off>(x),
            top + static_cast<Off>(x + width), bottom + static_cast<Off>(x)};
}

template<class T, class Off>
T area_sum(const T* origin, const Corners<Off>& a) {
    const T sum = origin[a.bottom_right] + origin[a.top_left];
    return (sum - origin[a.top_right]) - origin[a.bottom_left];
}

template<class Off>
struct LbpGrid {
    std::array<Off, 4> x, y;
};

template<class Off>
unsigned lbp_code(const float* img, const LbpGrid<Off>& grid) {
    const auto& x = grid.x;
    const auto& y = grid.y;
    const auto* p0 = img + y[0];
    const auto* p1 = img + y[1];
    const auto* p2 = img + y[2];
    const auto* p3 = img + y[3];
    const auto block = [&x](const float* top, const float* bottom, std::size_t col) {
        return ((bottom[x[col + 1]] + top[x[col]]) - top[x[col + 1]]) - bottom[x[col]];
    };
    const float center = block(p1, p2, 1);
    return (static_cast<unsigned>(block(p0, p1, 0) >= center) << 7)
         | (static_cast<unsigned>(block(p0, p1, 1) >= center) << 6)
         | (static_cast<unsigned>(block(p0, p1, 2) >= center) << 5)
         | (static_cast<unsigned>(block(p1, p2, 2) >= center) << 4)
         | (static_cast<unsigned>(block(p2, p3, 2) >= center) << 3)
         | (static_cast<unsigned>(block(p2, p3, 1) >= center) << 2)
         | (static_cast<unsigned>(block(p2, p3, 0) >= center) << 1)
         | static_cast<unsigned>(block(p1, p2, 0) >= center);
}

int scaled(int length, float scale) {
    return static_cast<int>(static_cast<float>(length) * scale);
}

template<class Off>
struct HaarRectangle {
    Corners<Off> area;
    float weight;
};
} // namespace

struct Cascade::Model {
    int height = 0, width = 0;
    bool haar = false;
    std::vector<Rectangle> lbp_rectangles;
    std::vector<Rectangle> haar_stump_rects;
    std::vector<Stage> stages;
    std::vector<HaarStump> haar_stumps;
    std::vector<LbpStump> lbp_stumps;
    std::size_t total_features = 0;

    explicit Model(std::string_view xml) {
        const auto root = XmlReader(xml).read();
        const auto* child = root.find("cascade");
        const auto& cascade = child ? *child : root;
        if (const auto* kind = cascade.find("featureType")) {
            if (kind->value != "LBP" && kind->value != "HAAR") {
                throw std::invalid_argument("Unsupported cascade feature type");
            }
            haar = kind->value == "HAAR";
        }
        height = scalar<int>(cascade.get("height"));
        width = scalar<int>(cascade.get("width"));
        if (height <= (haar ? 2 : 0) || width <= (haar ? 2 : 0)) {
            throw std::invalid_argument("Invalid cascade window");
        }
        const auto& features = cascade.get("features").children;
        total_features = features.size();
        if (total_features > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::invalid_argument("Too many cascade features");
        }
        std::vector<Rectangle> haar_rectangles;
        std::vector<std::size_t> haar_feature_offsets;
        if (haar) haar_feature_offsets.push_back(0);
        for (const auto& feature : features) {
            if (!haar) {
                lbp_rectangles.push_back(rectangle(feature.get("rect"), false));
                continue;
            }
            if (const auto* tilted = feature.find("tilted"); tilted && scalar<int>(*tilted) != 0) {
                throw std::invalid_argument("Tilted Haar cascade features are unsupported");
            }
            const auto& rectangles = feature.get("rects").children;
            if (rectangles.empty()) throw std::invalid_argument("Empty Haar feature");
            for (const auto& rect : rectangles) haar_rectangles.push_back(rectangle(rect, true));
            haar_feature_offsets.push_back(haar_rectangles.size());
        }
        const auto& source_stages = cascade.get("stages").children;
        const auto count = scalar<std::ptrdiff_t>(cascade.get("stageNum"));
        if (count < 0 || static_cast<std::size_t>(count) > source_stages.size()) {
            throw std::invalid_argument("Invalid cascade stage count");
        }
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const auto& stage = source_stages[static_cast<std::size_t>(i)];
            const auto& weak = stage.get("weakClassifiers").children;
            const auto weak_count = scalar<std::ptrdiff_t>(stage.get("maxWeakCount"));
            if (weak_count < 0 || static_cast<std::size_t>(weak_count) > weak.size()) {
                throw std::invalid_argument("Invalid cascade stump count");
            }
            const auto begin = haar ? haar_stumps.size() : lbp_stumps.size();
            const auto rect_begin = haar_stump_rects.size();
            for (std::ptrdiff_t j = 0; j < weak_count; ++j) {
                parse_stump(weak[static_cast<std::size_t>(j)], haar_rectangles, haar_feature_offsets);
            }
            const auto end = haar ? haar_stumps.size() : lbp_stumps.size();
            stages.push_back({begin, end, rect_begin, haar_stump_rects.size(),
                              scalar<float>(stage.get("stageThreshold"))});
        }
    }

private:
    Rectangle rectangle(const XmlNode& node, bool weighted) const {
        auto input = words(node.value);
        Rectangle result{number<int>(input), number<int>(input), number<int>(input), number<int>(input),
                         weighted ? number<float>(input) : 0.f};
        end_of_numbers(input);
        const int cells = weighted ? 1 : 3;
        if (result.x < 0 || result.x >= width || result.y < 0 || result.y >= height ||
            result.width <= 0 || result.width > (width - result.x) / cells ||
            result.height <= 0 || result.height > (height - result.y) / cells) {
            throw std::invalid_argument("Cascade feature lies outside its window");
        }
        return result;
    }

    void parse_stump(const XmlNode& node,
                     const std::vector<Rectangle>& haar_rectangles,
                     const std::vector<std::size_t>& haar_feature_offsets) {
        auto input = words(node.get("internalNodes").value);
        const auto left_child = number<int>(input);
        const auto right_child = number<int>(input);
        if (left_child != 0 || right_child != -1) {
            throw std::invalid_argument("Cascade requires decision stumps");
        }
        const auto feature = number<std::size_t>(input);
        if (feature >= total_features) throw std::invalid_argument("Invalid cascade feature index");
        auto leaves = words(node.get("leafValues").value);
        const float left = number<float>(leaves);
        const float right = number<float>(leaves);
        if (haar) {
            const float thresh = number<float>(input);
            const auto rb = haar_feature_offsets[feature];
            const auto re = haar_feature_offsets[feature + 1];
            if (re - rb > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
                throw std::invalid_argument("Too many Haar feature rectangles");
            }
            for (auto k = rb; k < re; ++k) haar_stump_rects.push_back(haar_rectangles[k]);
            haar_stumps.push_back({static_cast<std::uint32_t>(re - rb), thresh, left, right});
        } else {
            LbpStump stump{static_cast<std::uint32_t>(feature), left, right, {}};
            for (auto& bits : stump.lut) bits = static_cast<std::uint32_t>(number<std::int64_t>(input));
            lbp_stumps.push_back(stump);
        }
        end_of_numbers(input);
        end_of_numbers(leaves);
    }
};

Cascade::Cascade(std::string_view xml, float tolerance)
    : eps(tolerance), model_(std::make_shared<Model>(xml)) {
    window_height = model_->height;
    window_width = model_->width;
    stages_number = static_cast<std::ptrdiff_t>(model_->stages.size());
    stumps_number = static_cast<std::ptrdiff_t>(model_->haar ? model_->haar_stumps.size() : model_->lbp_stumps.size());
    features_number = static_cast<std::ptrdiff_t>(model_->total_features);
}

Cascade Cascade::from_file(const std::filesystem::path& path, float eps) {
#if defined(__EMSCRIPTEN__)
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open cascade XML");
    std::string contents;
    char buf[4096];
    while (true) {
        const std::size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n > 0) contents.append(buf, n);
        if (n < sizeof(buf)) {
            if (std::ferror(fp)) {
                std::fclose(fp);
                throw std::runtime_error("Cannot open cascade XML");
            }
            break;
        }
    }
    std::fclose(fp);
    return Cascade(contents, eps);
#else
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::ios_base::failure("Cannot open cascade XML");
    const std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    return Cascade(contents, eps);
#endif
}

std::vector<CascadeDetection> Cascade::detect(const float* integral, int rows, int columns,
                                              const std::vector<float>& scales, float step_ratio,
                                              int min_neighbor_number, float threshold) const {
    if (rows < 0 || columns < 0 || (rows && columns && !integral)) {
        throw std::invalid_argument("Invalid cascade integral image");
    }
    if (!model_ || window_height < model_->height || window_width < model_->width ||
        window_height > std::numeric_limits<int>::max() || window_width > std::numeric_limits<int>::max() ||
        stages_number < 0 || stages_number > static_cast<std::ptrdiff_t>(model_->stages.size())) {
        throw std::invalid_argument("Invalid cascade detection configuration");
    }
    if (scales.empty() || !rows || !columns) return {};

    const auto stride = static_cast<Offset>(columns) + 1;
    const auto padded_rows = static_cast<std::size_t>(rows) + 1;
    if (static_cast<std::size_t>(stride) > static_cast<std::size_t>(std::numeric_limits<Offset>::max()) / padded_rows) {
        throw std::length_error("Cascade integral image exceeds addressable storage");
    }
    const auto pixel_count = padded_rows * static_cast<std::size_t>(stride);
    std::unique_ptr<float[]> padded(new float[pixel_count]);
    std::fill_n(padded.get(), static_cast<std::size_t>(stride), 0.f);

    std::unique_ptr<double[]> squared;
    if (model_->haar) {
        // Recover source pixels from the supplied integral image to construct
        // the squared integral required for Haar variance normalization.
        squared.reset(new double[pixel_count]);
        std::fill_n(squared.get(), static_cast<std::size_t>(stride), 0.0);
        for (int r = 0; r < rows; ++r) {
            const auto row_offset = static_cast<Offset>(r) * stride;
            const auto* src = integral + static_cast<Offset>(r) * columns;
            const auto* top = padded.get() + row_offset;
            auto* bottom = padded.get() + row_offset + stride;
            const auto* squared_top = squared.get() + row_offset;
            auto* squared_bottom = squared.get() + row_offset + stride;
            bottom[0] = 0.f;
            squared_bottom[0] = 0.0;
            double accumulated = 0.0;
            float prev_b = 0.f;
            for (int c = 0; c < columns; ++c) {
                const float cur_b = src[c];
                bottom[c + 1] = cur_b;
                const float pixel = ((cur_b + top[c]) - top[c + 1]) - prev_b;
                prev_b = cur_b;
                accumulated += static_cast<double>(pixel) * pixel;
                squared_bottom[c + 1] = accumulated + squared_top[c + 1];
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            auto* dst = padded.get() + (static_cast<Offset>(r) + 1) * stride;
            dst[0] = 0.f;
            std::copy_n(integral + static_cast<Offset>(r) * columns, columns, dst + 1);
        }
    }

    std::vector<float> stage_cutoffs(static_cast<std::size_t>(stages_number));
    for (std::ptrdiff_t i = 0; i < stages_number; ++i) {
        stage_cutoffs[static_cast<std::size_t>(i)] =
            model_->stages[static_cast<std::size_t>(i)].threshold - eps;
    }

    std::vector<Cluster> clusters;
    const auto run_scales = [&](auto off_tag, auto is_haar) {
        using Off = decltype(off_tag);
        constexpr bool haar = decltype(is_haar)::value;
        const auto stride_off = static_cast<Off>(stride);
        std::vector<LbpGrid<Off>> lbp_grids;
        std::vector<HaarRectangle<Off>> haar_rects;
        if constexpr (haar) {
            haar_rects.resize(model_->haar_stump_rects.size());
        } else {
            lbp_grids.resize(model_->lbp_stumps.size());
        }

        for (const float scale : scales) {
            if (!std::isfinite(scale) || scale < 1) throw std::invalid_argument("Invalid cascade scale");
            const auto height = static_cast<float>(window_height) * scale;
            const auto width = static_cast<float>(window_width) * scale;
            if (static_cast<double>(height) >= rows || static_cast<double>(width) >= columns) continue;
            const int current_height = static_cast<int>(height);
            const int current_width = static_cast<int>(width);
            const int max_r = rows - current_height;
            const int max_c = columns - current_width;
            const float requested_step = std::round(scale * step_ratio);
            if (!std::isfinite(requested_step) || requested_step < 1) {
                throw std::invalid_argument("Cascade search step must be positive");
            }
            const int step = static_cast<double>(requested_step) >= std::max(max_r, max_c)
                ? std::max(max_r, max_c) : static_cast<int>(requested_step);

            [[maybe_unused]] Corners<Off> norm_area{};
            [[maybe_unused]] double norm_pixels = 0;
            if constexpr (haar) {
                const int border = scaled(1, scale);
                const int norm_width = scaled(model_->width - 2, scale);
                const int norm_height = scaled(model_->height - 2, scale);
                norm_area = corners<Off>(border, border, norm_width, norm_height, stride_off);
                norm_pixels = static_cast<double>(norm_width) * norm_height;
            }

            std::ptrdiff_t prepared_stages = 0;
            const auto prepare_stage = [&](const Stage& stage) {
                if constexpr (haar) {
                    for (auto k = stage.rect_begin; k < stage.rect_end; ++k) {
                        const auto& rect = model_->haar_stump_rects[k];
                        haar_rects[k] = {
                            corners<Off>(scaled(rect.x, scale), scaled(rect.y, scale),
                                         scaled(rect.width, scale), scaled(rect.height, scale), stride_off),
                            rect.weight};
                    }
                } else {
                    for (auto j = stage.begin; j < stage.end; ++j) {
                        const auto& rect = model_->lbp_rectangles[model_->lbp_stumps[j].feature];
                        const Off x = static_cast<Off>(scaled(rect.x, scale));
                        const Off y = static_cast<Off>(scaled(rect.y, scale));
                        const Off w = static_cast<Off>(scaled(rect.width, scale));
                        const Off h = static_cast<Off>(scaled(rect.height, scale));
                        auto& grid = lbp_grids[j];
                        for (int k = 0; k != 4; ++k) {
                            grid.x[static_cast<std::size_t>(k)] = x + static_cast<Off>(k) * w;
                            grid.y[static_cast<std::size_t>(k)] = (y + static_cast<Off>(k) * h) * stride_off;
                        }
                    }
                }
            };

            const auto* const padded_ptr = padded.get();
            [[maybe_unused]] const double* const squared_ptr = squared.get();
            const auto* const cutoffs = stage_cutoffs.data();
            for (Offset r = 0; r < max_r; r += step) {
                const auto row_offset = r * stride;
                const auto* image_row = padded_ptr + row_offset;
                [[maybe_unused]] const double* squared_row = nullptr;
                if constexpr (haar) squared_row = squared_ptr + row_offset;
                for (Offset c = 0; c < max_c; c += step) {
                    const auto* origin = image_row + c;
                    [[maybe_unused]] float variance_norm = 1.f;
                    if constexpr (haar) {
                        const double sum = area_sum(origin, norm_area);
                        const double sum_squares = area_sum(squared_row + c, norm_area);
                        const double variance = norm_pixels * sum_squares - sum * sum;
                        if (variance > 0) variance_norm = static_cast<float>(std::sqrt(variance));
                    }
                    bool passed = true;
                    for (std::ptrdiff_t i = 0; i < stages_number; ++i) {
                        const auto& stage = model_->stages[static_cast<std::size_t>(i)];
                        if (i == prepared_stages) [[unlikely]] {
                            prepare_stage(stage);
                            ++prepared_stages;
                        }
                        float score = 0;
                        if constexpr (haar) {
                            const auto* rect = haar_rects.data() + stage.rect_begin;
                            const auto* const stumps = model_->haar_stumps.data();
                            for (auto j = stage.begin; j < stage.end; ++j) {
                                const auto& stump = stumps[j];
                                float value = 0;
                                const auto* const end = rect + stump.rect_count;
                                for (; rect != end; ++rect) {
                                    value += area_sum(origin, rect->area) * rect->weight;
                                }
                                score += (value < stump.threshold * variance_norm) ? stump.left : stump.right;
                            }
                        } else {
                            const auto* const stumps = model_->lbp_stumps.data();
                            const auto* const grids = lbp_grids.data();
                            for (auto j = stage.begin; j < stage.end; ++j) {
                                const auto& stump = stumps[j];
                                const unsigned code = lbp_code(origin, grids[j]);
                                const bool left = ((stump.lut[code >> 5] >> (code & 31)) & 1U) != 0;
                                score += left ? stump.left : stump.right;
                            }
                        }
                        if (score < cutoffs[static_cast<std::size_t>(i)]) {
                            passed = false;
                            break;
                        }
                    }
                    if (passed) add_detection(clusters, {static_cast<int>(r), static_cast<int>(c),
                                                         current_width, current_height}, threshold);
                }
            }
        }
    };

    if constexpr (sizeof(Offset) <= sizeof(std::int32_t)) {
        if (model_->haar) run_scales(std::int32_t{}, std::true_type{});
        else run_scales(std::int32_t{}, std::false_type{});
    } else if (pixel_count <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        if (model_->haar) run_scales(std::int32_t{}, std::true_type{});
        else run_scales(std::int32_t{}, std::false_type{});
    } else {
        if (model_->haar) run_scales(Offset{}, std::true_type{});
        else run_scales(Offset{}, std::false_type{});
    }

    std::vector<CascadeDetection> result;
    for (const auto& cluster : clusters) {
        if (cluster.count >= min_neighbor_number) result.push_back(cluster.mean);
    }
    return result;
}

}
