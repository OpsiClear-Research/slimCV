#include "slimcv/convex_hull_object.hpp"

#include "slimcv/components.hpp"
#include "slimcv/convex_hull_image.hpp"

#include <algorithm>
#include <vector>

namespace slimcv {
namespace {

template<class Label>
bool component_hulls(const std::uint8_t* image, std::size_t h, std::size_t w, int connectivity,
                     bool bounded_work, std::uint8_t* output) {
    std::vector<detail::HullRow> spans;
    std::vector<std::size_t> heads;
    {
        std::vector<Label> labels(h * w);
        const auto count = components_label_bool_into(image, labels.data(), sizeof(Label) > 4,
                                                     {h, w}, 0, connectivity);
        heads.resize(count, detail::hull_end);
        std::vector<std::size_t> tails(count, detail::hull_end);
        for (std::size_t row = 0; row < h; ++row) {
            const auto* line = labels.data() + row * w;
            for (std::size_t col = 0; col < w; ++col) {
                if (!line[col]) continue;
                const auto label = static_cast<std::size_t>(line[col] - 1);
                auto& tail = tails[label];
                if (tail != detail::hull_end && spans[tail].row == row) {
                    spans[tail].last = col;
                } else {
                    if (tail == detail::hull_end) heads[label] = spans.size();
                    else spans[tail].next = spans.size();
                    tail = spans.size();
                    spans.push_back({row, col, col, detail::hull_end});
                }
            }
        }
    }
    if (bounded_work) {
        // Preserve the SDK's pre-write admission bound, not a public image-size cliff.
        auto remaining = 8 * (h * w);
        for (auto head : heads) {
            const auto top = spans[head].row;
            auto bottom = top, left = spans[head].first, right = spans[head].last;
            for (auto i = spans[head].next; i != detail::hull_end; i = spans[i].next) {
                bottom = spans[i].row;
                left = std::min(left, spans[i].first);
                right = std::max(right, spans[i].last);
            }
            const auto area = (bottom - top + 1) * (right - left + 1);
            if (area > remaining) return false;
            remaining -= area;
        }
    }
    // All centers belong to their offset hull. Rasterize additional pixels
    // straight into the union; never materialize a component's cropped mask.
    std::copy_n(image, h * w, output);
    return detail::rasterize_hull_rows(spans, heads, h, w, true, true, true, output);
}
} // namespace

bool detail::hull_object_into(const std::uint8_t* image, std::size_t height, std::size_t width,
                              int connectivity, bool require_canonical, bool bounded_work,
                              std::uint8_t* output) {
    if (!image || !output || !height || !width || (connectivity != 1 && connectivity != 2)) return false;
    check_hull_extent(height, width);
    const auto area = height * width;
    std::vector<std::uint8_t> normalized;
    if (std::any_of(image, image + area, [](auto v) { return v > 1; })) {
        if (require_canonical) return false;
        normalized.resize(area);
        std::transform(image, image + area, normalized.begin(), [](auto v) { return v != 0; });
        image = normalized.data();
    }
    if (area <= static_cast<std::size_t>(INT32_MAX))
        return component_hulls<std::int32_t>(image, height, width, connectivity, bounded_work, output);
    return component_hulls<std::intptr_t>(image, height, width, connectivity, bounded_work, output);
}

bool convex_hull_object_into(const std::uint8_t* image, std::size_t height,
                             std::size_t width, int connectivity, std::uint8_t* output) {
    return height <= convex_hull_image_max_extent && width <= convex_hull_image_max_extent &&
           detail::hull_object_into(image, height, width, connectivity, true, true, output);
}

} // namespace slimcv
