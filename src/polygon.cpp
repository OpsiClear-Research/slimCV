#include "polygon.hpp"
#include "slimcv/draw_polygon.hpp"
#include "execution.hpp"
#include <atomic>
#include <cfenv>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace slimcv::detail {
// Literal dual-ray classifier from scikit-image 0.26 geometry.pyx.
// See third_party/scikit-image-LICENSE.txt. Keep the two divisions ordered;
// a cross-product predicate or a canonical boolean changes source behavior.
std::uint8_t polygon_label(const PolygonView& polygon, double x, double y) noexcept {
    constexpr double eps = 1e-12;
    unsigned int left = 0, right = 0;
    double x1 = polygon.x[polygon.vertices-1]-x;
    double y1 = polygon.y[polygon.vertices-1]-y;
    for (std::size_t i=0; i<polygon.vertices; ++i) {
        const double x0 = polygon.x[i]-x;
        const double y0 = polygon.y[i]-y;
        if ((-eps < x0 && x0 < eps) && (-eps < y0 && y0 < eps)) return 2;
        if ((y0 > 0) != (y1 > 0))
            if ((x0*y1-x1*y0)/(y1-y0) > 0) ++right;
        if ((y0 < 0) != (y1 < 0))
            if ((x0*y1-x1*y0)/(y1-y0) < 0) ++left;
        x1 = x0;
        y1 = y0;
    }
    if ((right&1) != (left&1)) return 3;
    return (right&1) ? 1 : 0;
}

namespace {
class Capture {
#if defined(__SSE2__) || defined(_M_X64)
    unsigned saved_csr_ = 0;
    bool fast_sse_ = false;
#endif
    std::fenv_t saved_{};
    bool valid_ = false;
public:
    explicit Capture(int rounding) {
#if defined(__SSE2__) || defined(_M_X64)
        if (rounding == FE_TONEAREST && std::fegetround() == FE_TONEAREST) {
            saved_csr_ = _mm_getcsr();
            if (saved_csr_ & ((1u << 15) | (1u << 6) | (3u << 13) | 0x3fu))
                _mm_setcsr(saved_csr_ & ~((1u << 15) | (1u << 6) | (3u << 13) | 0x3fu));
            fast_sse_ = true;
            valid_ = true;
            return;
        }
#endif
        valid_ = std::feholdexcept(&saved_) == 0;
        if (valid_) std::fesetround(rounding);
    }
    ~Capture() {
        if (!valid_) return;
#if defined(__SSE2__) || defined(_M_X64)
        if (fast_sse_) { _mm_setcsr(saved_csr_); return; }
#endif
        std::fesetenv(&saved_);
    }
    bool valid() const { return valid_; }
};
constexpr auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
void validate(const PolygonView& polygon, std::size_t count, std::uint8_t* output, int workers) {
    if (workers<1 || workers>1024) throw std::invalid_argument("polygon worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if (workers!=1) throw std::invalid_argument("this build has no OpenMP support");
#endif
    if (polygon.vertices>limit/sizeof(double) || count>limit)
        throw std::invalid_argument("polygon buffer extent overflow");
    if (count && (!polygon.vertices || !polygon.x || !polygon.y || !output))
        throw std::invalid_argument("polygon requires vertices and nonnull buffers for nonempty work");
}
template<class F> void run(std::size_t count, int workers, F body) {
    if (!count) return;
    const int rounding = std::fegetround();
    std::atomic<bool> capture_failed{false};
    partition(count,count>=parallel_min?workers:1,[&](std::size_t begin,std::size_t end,std::size_t) {
        Capture capture(rounding);
        if (!capture.valid()) { capture_failed.store(true,std::memory_order_relaxed); return; }
        body(begin,end);
    });
    if (capture_failed.load(std::memory_order_relaxed))
        throw std::runtime_error("cannot capture polygon floating environment");
}
}

void rasterize_polygon(const PolygonView& polygon, DrawPolygonPlan& plan, int workers) {
    if (workers == 1 && plan.labels.size() <= 64 && polygon.vertices <= 8) {
        Capture capture(FE_TONEAREST);
        if (!capture.valid()) throw std::runtime_error("cannot capture polygon floating environment");
        const auto width = plan.shape[1];
        for (std::size_t row = 0; row < plan.shape[0]; ++row) {
            const double y = double(plan.first[0] + std::intptr_t(row));
            std::size_t found = 0;
            for (std::size_t col = 0; col < width; ++col) {
                const double x = double(plan.first[1] + std::intptr_t(col));
                const auto label = polygon_label(polygon, x, y);
                plan.labels[row * width + col] = label;
                found += label != 0;
            }
            plan.row_offsets[row + 1] = found;
        }
        return;
    }
    struct Edge {
        std::size_t low, high;
    };
    std::vector<Edge> edges;
    std::vector<unsigned char> vertex_rows(plan.shape[0]);
    {
        Capture capture(FE_TONEAREST);
        if (!capture.valid()) throw std::runtime_error("cannot capture polygon floating environment");
        edges.reserve(polygon.vertices);
        for (std::size_t i = 0, previous = polygon.vertices - 1; i < polygon.vertices; previous = i++) {
            const double y = polygon.y[i];
            const auto nearest = std::intptr_t(std::floor(y + 0.5));
            const auto row = nearest - plan.first[0];
            if (row >= 0 && std::size_t(row) < plan.shape[0] && std::abs(y - double(nearest)) <= 1e-12)
                vertex_rows[row] = 1;
            if (y < polygon.y[previous]) edges.push_back({i, previous});
            if (y > polygon.y[previous]) edges.push_back({previous, i});
        }
        std::sort(edges.begin(), edges.end(), [&](const Edge& a, const Edge& b) {
            return polygon.y[a.low] < polygon.y[b.low];
        });
    }

    struct Scratch {
        std::vector<Edge> active;
        std::vector<double> crossings;
    };
    std::vector<Scratch> scratch(std::size_t(workers), Scratch{});
    for (auto& local : scratch) {
        local.active.reserve(edges.size());
        local.crossings.reserve(edges.size());
    }
    const auto width = plan.shape[1];
    const double first = double(plan.first[1]);
    std::atomic<bool> capture_failed{false};
    partition(plan.shape[0], workers, [&](auto begin, auto end, auto worker) {
        if (begin == end) return;
        Capture capture(FE_TONEAREST);
        if (!capture.valid()) { capture_failed.store(true, std::memory_order_relaxed); return; }
        auto& [active, crossings] = scratch[worker];
        auto next = edges.begin();
        // The draw domain bounds vertices and sample coordinates by 2^20.
        // Off endpoint rows, the crossing uses positive interpolation weights.
        // Bound the rounding of that interpolation and of the scalar products
        // and subtraction by a multiple of epsilon times the coordinate scale.
        constexpr double ambiguity = 1e-12 + 32 * std::numeric_limits<double>::epsilon() * (1 << 20);
        const auto clip = [&](double column) {
            return std::size_t(std::clamp(column - first, 0., double(width)));
        };
        for (auto row = begin; row < end; ++row) {
            const double y = double(plan.first[0] + std::intptr_t(row));
            active.erase(std::remove_if(active.begin(), active.end(), [&](const Edge& edge) {
                return polygon.y[edge.high] <= y;
            }), active.end());
            while (next != edges.end() && polygon.y[next->low] < y) {
                if (polygon.y[next->high] > y) active.push_back(*next);
                ++next;
            }
            auto* output = plan.labels.data() + row * width;
            std::size_t column = 0, found = 0;
            const auto exact = [&](std::size_t stop) {
                for (; column < stop; ++column) {
                    output[column] = polygon_label(polygon, first + double(column), y);
                    found += output[column] != 0;
                }
            };
            if (vertex_rows[row]) {
                exact(width);
            } else {
                crossings.clear();
                for (const auto& edge : active) {
                    const double below = y - polygon.y[edge.low], above = polygon.y[edge.high] - y;
                    crossings.push_back((polygon.x[edge.low] * above + polygon.x[edge.high] * below)
                                        / (below + above));
                }
                std::sort(crossings.begin(), crossings.end());
                bool inside = false;
                const auto span = [&](std::size_t stop) {
                    if (inside && stop > column) {
                        std::fill(output + column, output + stop, std::uint8_t(1));
                        found += stop - column;
                    }
                    column = std::max(column, stop);
                };
                for (const auto crossing : crossings) {
                    span(clip(std::ceil(crossing - ambiguity)));
                    exact(clip(std::floor(crossing + ambiguity) + 1));
                    inside = !inside;
                }
                span(width);
            }
            plan.row_offsets[row + 1] = found;
        }
    });
    if (capture_failed.load(std::memory_order_relaxed))
        throw std::runtime_error("cannot capture polygon floating environment");
}

void points_in_poly(const PolygonView& polygon, const double* x, const double* y,
                    std::size_t count, std::uint8_t* output, int workers) {
    validate(polygon,count,output,workers);
    if (count>limit/sizeof(double)) throw std::invalid_argument("polygon query extent overflow");
    if (count && (!x || !y)) throw std::invalid_argument("polygon requires nonnull query columns");
    const bool vectorized = has_avx2();
    run(count,workers,[&](std::size_t begin,std::size_t end) {
#ifdef SLIMCV_AVX2
        if (vectorized) { simd::polygon_points(polygon,x,y,output,begin,end); return; }
#else
        (void)vectorized;
#endif
        for (auto i=begin; i<end; ++i) output[i]=polygon_label(polygon,x[i],y[i]);
    });
}

void grid_points_in_poly(const PolygonView& polygon, std::size_t rows, std::size_t columns,
                         std::uint8_t* output, int workers) {
    if (rows>limit || columns>limit || (columns && rows>limit/columns))
        throw std::invalid_argument("polygon grid extent overflow");
    const auto count=rows*columns;
    validate(polygon,count,output,workers);
    const bool vectorized = has_avx2();
    run(count,workers,[&](std::size_t begin,std::size_t end) {
#ifdef SLIMCV_AVX2
        if (vectorized) { simd::polygon_grid(polygon,columns,output,begin,end); return; }
#else
        (void)vectorized;
#endif
        for (auto i=begin; i<end; ++i)
            output[i]=polygon_label(polygon,static_cast<double>(i/columns),static_cast<double>(i%columns));
    });
}
}
