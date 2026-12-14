#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/hausdorff.hpp"
#include "slimcv/label_pair_metrics.hpp"
#include "slimcv/metrics.hpp"
#include "slimcv/normalized_mutual_information.hpp"
#include "slimcv/structural_similarity.hpp"
#include "slimcv/variation_of_information.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

namespace nb = nanobind;
using namespace nb::literals;
namespace {
using namespace slimcv;
using namespace slimcv::bindings;

array input_array(nb::handle value) {
    auto a = as_array(value);
    check_array_storage_with_buffers(a);
    return a;
}

void same_shape(const array& a, const array& b) {
    if (!shapes_equal(a, b))
        throw nb::value_error("Input images must have the same dimensions.");
}

bool single_precision(const array& a) {
    return a.dtype().kind() == 'f' && a.itemsize() <= 4;
}

void require_real(const array& a) {
    if (a.dtype().kind() == 'c')
        throw nb::value_error("complex valued input is not supported");
    if (!single_precision(a)) pixel_type(a.dtype(), false);
}

void warn(const std::string& message) {
    if (PyErr_WarnEx(PyExc_UserWarning, message.c_str(), 1) < 0) throw nb::python_error();
}

std::pair<double, double> limits(const array& a) {
    const char kind = a.dtype().kind();
    if (kind == 'b') return {0, 1};
    if (kind == 'f') return {-1, 1};
    const int bits = static_cast<int>(8 * a.itemsize());
    if (kind == 'u') return {0, std::ldexp(1.0, bits) - 1};
    if (kind == 'i') return {-std::ldexp(1.0, bits - 1), std::ldexp(1.0, bits - 1) - 1};
    throw nb::type_error("expected a real image dtype");
}

MetricImageView metric_view(const array& a) {
    MetricImageView v;
    v.data = a.data();
    v.half = a.dtype().num() == NPY_HALF;
    v.type = v.half ? PixelType::uint16 : pixel_type(a.dtype(), false);
    v.swap = !is_native_byteorder(a);
    v.shape.assign(a.shape(), a.shape() + a.ndim());
    v.strides.assign(a.strides(), a.strides() + a.ndim());
    return v;
}

nb::object f64(double value) {
    return dtype::of<double>().attr("type")(value);
}

Py_ssize_t integer_value(nb::handle obj) {
    auto value = PyNumber_AsSsize_t(obj.ptr(), PyExc_OverflowError);
    if (PyErr_Occurred()) throw nb::python_error();
    return value;
}

std::optional<MetricSums> finite_sums(const array& a, const array& b, bool single, MetricNormalization mode) {
    if (!a.size() || !a.ndim() || !shapes_equal(a, b)) return std::nullopt;
    auto av = metric_view(a), bv = metric_view(b);
    if ((a.flags() & b.flags() & NPY_ARRAY_F_CONTIGUOUS) && !is_c_contiguous(a)) {
        std::reverse(av.shape.begin(), av.shape.end());
        std::reverse(av.strides.begin(), av.strides.end());
        std::reverse(bv.shape.begin(), bv.shape.end());
        std::reverse(bv.strides.begin(), bv.strides.end());
    }
    const bool underflow_check = !nb::module_::import_("numpy").attr("geterr")()["under"].equal(nb::str("ignore"));
    optional_gil_release release(a.size() >= 16384);
    auto sums = metric_sums(av, bv, single, mode, underflow_check);
    const unsigned bad = sums.cast0_flags | sums.cast1_flags | sums.subtract_flags |
        sums.square_flags | sums.error_reduce_flags | sums.energy_flags |
        sums.energy_reduce_flags | sums.mean_reduce_flags;
    if (sums.nonfinite || (bad & (underflow_check ? ~0u : ~2u))) return std::nullopt;
    return sums;
}

nb::object mse(const array& a, const array& b) {
    same_shape(a, b);
    require_real(a);
    require_real(b);
    const bool single = single_precision(a) && single_precision(b);
    if (auto sums = finite_sums(a, b, single, MetricNormalization::none))
        return f64(sums->error / double(a.size()));

    // Let NumPy's native arithmetic deliver exceptional floating-point results
    // at the cast, subtraction, power and reduction where they occur.
    auto dt = single ? dtype::of<float>() : dtype::of<double>();
    nb::object x = a.attr("astype")(dt, "copy"_a=false);
    nb::object y = b.attr("astype")(dt, "copy"_a=false);
    nb::object delta = x - y;
    auto raw = PyNumber_Power(delta.ptr(), nb::int_(2).ptr(), Py_None);
    if (!raw) throw nb::python_error();
    return nb::steal<nb::object>(raw).attr("mean")("dtype"_a=dtype::of<double>());
}

nb::object nrmse(nb::handle first, nb::handle second, nb::object normalization) {
    auto a = input_array(first), b = input_array(second);
    same_shape(a, b);
    require_real(a);
    require_real(b);
    auto dt = single_precision(a) && single_precision(b) ? dtype::of<float>() : dtype::of<double>();
    auto x = nb::cast<array>(a.attr("astype")(dt, "copy"_a=false));
    auto y = nb::cast<array>(b.attr("astype")(dt, "copy"_a=false));
    if (!nb::hasattr(normalization, "lower")) throw nb::type_error("normalization must be a string");
    auto norm = normalization.attr("lower")();
    auto np = nb::module_::import_("numpy");
    auto mode = MetricNormalization::none;
    if (norm.equal(nb::str("euclidean"))) mode = MetricNormalization::euclidean;
    if (norm.equal(nb::str("mean"))) mode = MetricNormalization::mean;
    if (norm.equal(nb::str("min-max"))) mode = MetricNormalization::min_max;
    if (mode == MetricNormalization::none) throw nb::value_error("Unsupported norm_type");
    // The denominator's reduction order is independent of the other image.
    // Share its scan with MSE when both operands have the same dense layout.
    if ((x.flags() & y.flags()) & (NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS)) {
        if (auto sums = finite_sums(x, y, dt.num() == NPY_FLOAT, mode)) {
            nb::object denominator;
            if (mode == MetricNormalization::euclidean) denominator = f64(std::sqrt(sums->energy / x.size()));
            else if (mode == MetricNormalization::mean) denominator = dt.attr("type")(sums->mean / x.size());
            else denominator = dt.attr("type")(sums->high) - dt.attr("type")(sums->low);
            return f64(std::sqrt(sums->error / x.size())) / denominator;
        }
    }
    nb::object denominator;
    if (mode == MetricNormalization::euclidean)
        denominator = np.attr("sqrt")((x * x).attr("mean")("dtype"_a=dtype::of<double>()));
    else if (mode == MetricNormalization::mean) denominator = x.attr("mean")();
    else {
        auto high = x.attr("max")();
        denominator = high - x.attr("min")();
    }
    return np.attr("sqrt")(mse(x, y)) / denominator;
}

nb::object psnr(nb::handle first, nb::handle second, nb::object range) {
    auto a = input_array(first), b = input_array(second);
    same_shape(a, b);
    if (range.is_none()) {
        if (!a.dtype().equal(b.dtype()))
            warn("Inputs have mismatched dtype.  Setting data_range based on image_true.");
        const auto [lo, hi] = limits(a);
        const double low = nb::cast<double>(a.attr("min")());
        const double high = nb::cast<double>(a.attr("max")());
        if (low < lo || high > hi)
            throw nb::value_error("image_true has intensity values outside the range expected for its data type. Please manually specify the data_range.");
        range = f64(low >= 0 ? hi : hi - lo);
    }
    require_real(a); require_real(b);
    auto dt = single_precision(a) && single_precision(b) ? dtype::of<float>() : dtype::of<double>();
    auto x = nb::cast<array>(a.attr("astype")(dt, "copy"_a=false));
    auto y = nb::cast<array>(b.attr("astype")(dt, "copy"_a=false));
    auto err = mse(x, y);
    auto r = dtype::of<double>().attr("type")(range);
    return nb::int_(10) * nb::module_::import_("numpy").attr("log10")(r * r / err);
}

using detail::LabelPairCsr;
using index_t = std::int64_t;

template<class T>
array_t<T> vector_array(const std::vector<T>& v) {
    auto result = alloc_c_array<T>({static_cast<Py_ssize_t>(v.size())});
    std::copy(v.begin(), v.end(), result.mutable_data());
    return result;
}

array_t<index_t, array::c_style> integers(nb::handle obj) {
    auto a = input_array(obj);
    if (a.size() && a.dtype().kind() != 'i' && a.dtype().kind() != 'u' && a.dtype().kind() != 'b')
        throw nb::type_error("labels and CSR indices must be integers");
    return as_c_array<index_t>(a);
}

LabelPairCsr counts(const array& a, const array& b, nb::handle ignore, bool normalize, bool compact = false) {
    if (a.size() != b.size()) throw nb::value_error("label images must have equal sizes");
    auto truth = integers(a), test = integers(b);
    auto omit = integers(ignore.is_none() ? nb::tuple() : nb::borrow<nb::object>(ignore));
    const size_t n = static_cast<size_t>(a.size());
    detail::LabelPairInput input{truth.data(), test.data(), n, omit.data(),
                                static_cast<size_t>(omit.size()), normalize};
    LabelPairCsr csr;
    nb::gil_scoped_release release;
    if (detail::label_pair_counts(input, csr)) return csr;

    // The SDK fast path is bounded. Aggregate larger or empty inputs in
    // original label coordinates without allocating a dense contingency table.
    std::vector<index_t> ignored(omit.data(), omit.data() + omit.size());
    std::sort(ignored.begin(), ignored.end());
    std::map<std::pair<index_t, index_t>, size_t> cells;
    size_t kept = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto r = truth.data()[i], c = test.data()[i];
        if (r < 0 || c < 0 || r == INT64_MAX || c == INT64_MAX)
            throw std::invalid_argument("label coordinates must be non-negative and fit in an array dimension");
        csr.rows = std::max(csr.rows, size_t(r) + 1);
        csr.columns = std::max(csr.columns, size_t(c) + 1);
        ++cells[{r, c}];
        kept += !std::binary_search(ignored.begin(), ignored.end(), r);
    }
    // Metrics depend only on the grouping. Avoid allocating by a large label
    // value when no public table with those coordinates was requested.
    std::map<index_t, index_t> row_ids, col_ids;
    if (compact) {
        for (const auto& [cell, count] : cells) {
            row_ids.emplace(cell.first, 0);
            col_ids.emplace(cell.second, 0);
        }
        csr.rows = csr.columns = 0;
        for (auto& kv : row_ids) kv.second = csr.rows++;
        for (auto& kv : col_ids) kv.second = csr.columns++;
    }
    csr.indptr.resize(csr.rows + 1);
    for (auto [cell, count] : cells) {
        double weight = std::binary_search(ignored.begin(), ignored.end(), cell.first) ? 0. : 1.;
        if (normalize) weight /= double(kept);
        double value = weight;
        if (!normalize) value *= double(count);
        else for (size_t i = 1; i < count; ++i) value += weight;
        csr.data.push_back(value);
        csr.indices.push_back(compact ? col_ids.at(cell.second) : cell.second);
        ++csr.indptr[size_t(compact ? row_ids.at(cell.first) : cell.first) + 1];
    }
    std::partial_sum(csr.indptr.begin(), csr.indptr.end(), csr.indptr.begin());
    return csr;
}

struct NativeCSRMatrix {
    array data, indices, indptr;
    Py_ssize_t rows, columns;
};

NativeCSRMatrix csr_arrays(const LabelPairCsr& csr) {
    return {vector_array(csr.data), vector_array(csr.indices), vector_array(csr.indptr),
            static_cast<Py_ssize_t>(csr.rows), static_cast<Py_ssize_t>(csr.columns)};
}

struct CsrView {
    array_t<double, array::c_style> data;
    array_t<index_t, array::c_style> indices, indptr;
    Py_ssize_t rows, columns;
};

CsrView checked_csr(const NativeCSRMatrix& m) {
    const char kind = m.data.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b')
        throw nb::type_error("CSR data must be real");
    CsrView v{as_c_array<double>(m.data), integers(m.indices), integers(m.indptr), m.rows, m.columns};
    if (v.rows < 0 || v.columns < 0 || v.data.ndim() != 1 || v.indices.ndim() != 1 ||
        v.indptr.ndim() != 1 || v.data.size() != v.indices.size() ||
        v.indptr.size() - 1 != v.rows || v.indptr.data()[0] != 0 ||
        v.indptr.data()[v.rows] != v.data.size() ||
        !std::is_sorted(v.indptr.data(), v.indptr.data() + v.indptr.size()))
        throw nb::value_error("invalid CSR shape or row pointers");
    for (Py_ssize_t k = 0; k < v.indices.size(); ++k)
        if (v.indices.data()[k] < 0 || v.indices.data()[k] >= v.columns)
            throw nb::value_error("CSR column index out of bounds");
    return v;
}

NativeCSRMatrix unpack_csr(nb::handle supplied) {
    if (nb::isinstance<NativeCSRMatrix>(supplied)) return nb::cast<const NativeCSRMatrix&>(supplied);
    if (PyArray_Check(supplied.ptr())) {
        auto a = input_array(supplied);
        require_real(a);
        if (a.ndim() != 2) throw nb::value_error("a dense contingency table must be two-dimensional");
        auto values = as_c_array<double>(a);
        LabelPairCsr csr;
        csr.rows = a.shape(0); csr.columns = a.shape(1);
        csr.indptr.push_back(0);
        for (size_t r = 0; r < csr.rows; ++r) {
            for (size_t c = 0; c < csr.columns; ++c) {
                double x = values.data()[r*csr.columns+c];
                if (x == 0.) continue;
                csr.indices.push_back(c); csr.data.push_back(x);
            }
            csr.indptr.push_back(csr.data.size());
        }
        return csr_arrays(csr);
    }
    nb::object data, indices, indptr, shape;
    if (PyTuple_Check(supplied.ptr()) && nb::len(supplied) == 4) {
        auto tuple = nb::borrow<nb::tuple>(supplied);
        data = tuple[0]; indices = tuple[1]; indptr = tuple[2]; shape = tuple[3];
    } else {
        for (const char* name : {"data", "indices", "indptr", "shape"})
            if (!nb::hasattr(supplied, name))
                throw nb::type_error("table must supply CSR data, indices, indptr, and shape");
        if (nb::hasattr(supplied, "format") && !supplied.attr("format").equal(nb::str("csr")))
            throw nb::value_error("expected a CSR table");
        data = supplied.attr("data"); indices = supplied.attr("indices");
        indptr = supplied.attr("indptr"); shape = supplied.attr("shape");
    }
    std::vector<Py_ssize_t> dims;
    if (!nb::try_cast(shape, dims) || dims.size() != 2) throw nb::value_error("CSR shape must have two integer dimensions");
    return {input_array(data), input_array(indices), input_array(indptr), dims[0], dims[1]};
}

array csr_dense(const NativeCSRMatrix& m) {
    auto v = checked_csr(m);
    auto result = alloc_c_array<double>({v.rows, v.columns});
    std::fill_n(result.mutable_data(), result.size(), 0.);
    for (Py_ssize_t r = 0; r < v.rows; ++r)
        for (auto k = v.indptr.data()[r]; k < v.indptr.data()[r+1]; ++k)
            result.mutable_data()[r * v.columns + v.indices.data()[k]] += v.data.data()[k];
    return result;
}

nb::object csr_sum(const NativeCSRMatrix& m, nb::object axis, nb::object dt, nb::object out) {
    auto v = checked_csr(m);
    if (axis.is_none()) return v.data.attr("sum")("dtype"_a=dt, "out"_a=out);
    const bool by_row = normalize_axis(integer_value(axis), 2) == 1;
    const auto size = by_row ? v.rows : v.columns;
    array result;
    if (dt.is_none() || dtype::from_args(dt).equal(dtype::of<double>())) {
        auto values = alloc_c_array<double>({size});
        std::fill_n(values.mutable_data(), size, 0.);
        for (Py_ssize_t r = 0; r < v.rows; ++r)
            for (auto k = v.indptr.data()[r]; k < v.indptr.data()[r+1]; ++k)
                values.mutable_data()[by_row ? r : v.indices.data()[k]] += v.data.data()[k];
        result = std::move(values);
    } else {
        auto np = nb::module_::import_("numpy");
        result = nb::cast<array>(np.attr("zeros")(size, dt));
        array keys = v.indices;
        if (by_row) {
            auto ids = alloc_c_array<index_t>({v.data.size()});
            for (Py_ssize_t r = 0; r < v.rows; ++r)
                std::fill(ids.mutable_data()+v.indptr.data()[r], ids.mutable_data()+v.indptr.data()[r+1], r);
            keys = std::move(ids);
        }
        np.attr("add").attr("at")(result, keys, v.data.attr("astype")(dt));
    }
    if (out.is_none()) return result;
    auto target = validate_out_array(out, {size}, NPY_NOTYPE);
    target[nb::ellipsis()] = result;
    return target;
}

NativeCSRMatrix metric_table(nb::handle first, nb::handle second, nb::handle supplied,
                             nb::handle ignore, bool normalize) {
    if (!first.is_none() && !second.is_none()) {
        auto a = input_array(first), b = input_array(second);
        same_shape(a, b);
        if (supplied.is_none()) return csr_arrays(counts(a, b, ignore, normalize, true));
    }
    if (supplied.is_none()) throw nb::value_error("provide two label images or a CSR table");
    return unpack_csr(supplied);
}

nb::tuple rand_error(nb::object first, nb::object second, nb::object table, nb::object ignore, double alpha) {
    if (!(alpha >= 0 && alpha <= 1)) throw nb::value_error("alpha must be between 0 and 1");
    auto v = checked_csr(metric_table(first, second, table, ignore, false));
    const bool sparse_columns = v.columns > std::max<Py_ssize_t>(1024, v.data.size());
    std::vector<double> cols(sparse_columns ? 0 : v.columns);
    std::map<index_t, double> occupied;
    double total = 0, joint = 0, rows = 0;
    for (Py_ssize_t r = 0; r < v.rows; ++r) {
        double row = 0;
        for (auto k = v.indptr.data()[r]; k < v.indptr.data()[r+1]; ++k) {
            const double x = v.data.data()[k];
            const auto column = v.indices.data()[k];
            auto& marginal = sparse_columns ? occupied[column] : cols[column];
            marginal += x;
            joint += x*x;
            row += x;
        }
        rows += row*row; total += row;
    }
    double columns = std::inner_product(cols.begin(), cols.end(), cols.begin(), 0.0);
    for (const auto& entry : occupied) columns += entry.second * entry.second;
    columns -= total;
    rows -= total; joint -= total;
    auto j = f64(joint);
    auto precision = j / f64(rows);
    auto recall = j / f64(columns);
    auto error = f64(1) - j / f64(alpha*rows + (1-alpha)*columns);
    return nb::make_tuple(error, precision, recall);
}

array variation(nb::object first, nb::object second, nb::object table, nb::object ignore) {
    auto v = checked_csr(metric_table(first, second, table, ignore, true));
    VariationTableView view{v.data.data(), v.indices.data(), v.indptr.data(), size_t(v.rows),
                            size_t(v.columns), size_t(v.data.size())};
    VariationInformation info;
    if (!variation_of_information(view, info)) {
        // General sparse conditional entropy, including empty shapes and tables
        // exceeding the SDK's bounded workspace. Coalesce duplicate columns.
        std::map<index_t, double> columns;
        for (Py_ssize_t k = 0; k < v.data.size(); ++k) {
            double x = v.data.data()[k];
            if (x < 0 || std::isinf(x)) throw nb::value_error("contingency weights must be nonnegative and finite");
            columns[v.indices.data()[k]] += x;
        }
        for (Py_ssize_t r = 0; r < v.rows; ++r) {
            std::map<index_t,double> row;
            double sum = 0;
            for (auto k = v.indptr.data()[r]; k < v.indptr.data()[r+1]; ++k) {
                sum += v.data.data()[k];
                row[v.indices.data()[k]] += v.data.data()[k];
            }
            for (auto [c, x] : row) if (x != 0.) {
                info.values[0] += x * std::log2(sum / x);
                info.values[1] += x * std::log2(columns.at(c) / x);
            }
        }
    }
    return vector_array(std::vector<double>{info.values[0], info.values[1]});
}

double entropy(const std::vector<double>& weights) {
    const double total = std::accumulate(weights.begin(), weights.end(), 0.);
    if (!std::isfinite(total) || total == 0.) return std::numeric_limits<double>::quiet_NaN();
    double h = 0;
    for (double w : weights) if (w > 0) h -= (w / total) * std::log(w / total);
    return h;
}

nb::object mutual_information(nb::object first, nb::object second, nb::object bins) {
    auto a = input_array(first), b = input_array(second);
    if (a.ndim() != b.ndim())
        throw nb::value_error("NMI requires images of same number of dimensions.");
    require_real(a);
    require_real(b);
    auto np = nb::module_::import_("numpy");
    if (!shapes_equal(a, b)) {
        nb::list pa, pb;
        for (Py_ssize_t i = 0; i < a.ndim(); ++i) {
            const auto extent = std::max(a.shape(i), b.shape(i));
            pa.append(nb::make_tuple(0, extent-a.shape(i)));
            pb.append(nb::make_tuple(0, extent-b.shape(i)));
        }
        a = nb::cast<array>(np.attr("pad")(a, pa));
        b = nb::cast<array>(np.attr("pad")(b, pb));
    }
    const auto common = np.attr("result_type")(a.dtype(), b.dtype());
    a = nb::cast<array>(a.attr("astype")(common, "copy"_a=false));
    b = nb::cast<array>(b.attr("astype")(common, "copy"_a=false));
    nb::tuple pair;
    auto bin_count = [](nb::handle spec) {
        return PyIndex_Check(spec.ptr()) && (!PyArray_Check(spec.ptr()) || nb::borrow<array>(spec).ndim() == 0);
    };
    if (bin_count(bins)) pair = nb::make_tuple(bins, bins);
    else {
        pair = snapshot_sequence_tuple(bins, "bins must be an integer or a pair of bin specifications");
        if (pair.size() != 2) throw nb::value_error("bins must have one entry per image");
    }
    std::array<std::vector<double>, 2> edges, widths;
    for (int axis = 0; axis < 2; ++axis) {
        auto spec = pair[axis];
        nb::object edge;
        auto image = axis == 0 ? a : b;
        if (bin_count(spec)) {
            auto n = PyNumber_AsSsize_t(spec.ptr(), PyExc_OverflowError);
            if (PyErr_Occurred()) throw nb::python_error();
            if (n < 1 || n == PY_SSIZE_T_MAX) throw nb::value_error("bin counts must be positive");
            nb::object low = image.size() ? image.attr("min")() : nb::float_(0.);
            nb::object high = image.size() ? image.attr("max")() : nb::float_(1.);
            if (!std::isfinite(nb::cast<double>(low)) || !std::isfinite(nb::cast<double>(high)))
                throw nb::value_error("autodetected histogram range is not finite");
            if (low.equal(high)) { low = low - nb::float_(0.5); high = high + nb::float_(0.5); }
            edge = np.attr("linspace")(low, high, n+1);
        } else edge = input_array(spec);
        auto e = as_c_array<double>(edge);
        if (e.ndim() != 1 || e.size() < 2 || !std::is_sorted(e.data(), e.data()+e.size()))
            throw nb::value_error("bin edges must be a non-decreasing one-dimensional array");
        edges[axis].assign(e.data(), e.data()+e.size());
        auto w = as_c_array<double>(np.attr("diff")(edge));
        widths[axis].assign(w.data(), w.data()+w.size());
    }
    auto av = metric_view(a), bv = metric_view(b);
    const auto rows = widths[0].size(), cols = widths[1].size();
    if (rows > std::vector<double>().max_size()/cols) throw nb::value_error("histogram is too large");
    auto bounded_widths = [](const std::vector<double>& w) {
        return std::all_of(w.begin(), w.end(), [](double d){return d >= 1.e-100 && d <= 1.e100;});
    };
    if (rows <= 4096 && cols <= 4096 && rows*cols <= 1048576 &&
        bounded_widths(widths[0]) && bounded_widths(widths[1]) && nmi_prepare(av, bv).admitted) {
        auto stats = nmi_statistics(av, bv, edges[0], edges[1], widths[0], widths[1]);
        if (stats.admitted)
            return f64(stats.entropy[0] + stats.entropy[1]) / f64(stats.entropy[2]);
    }
    auto x = as_c_array<double>(a), y = as_c_array<double>(b);
    std::vector<double> hist(rows*cols), marginal0(rows), marginal1(cols);
    auto interval = [&](int axis, double value) {
        const auto& e = edges[axis];
        if (value == e.back()) return static_cast<Py_ssize_t>(e.size())-2;
        return static_cast<Py_ssize_t>(std::upper_bound(e.begin(), e.end(), value)-e.begin())-1;
    };
    for (Py_ssize_t k = 0; k < x.size(); ++k) {
        auto i = interval(0, x.data()[k]), j = interval(1, y.data()[k]);
        if (size_t(i) < rows && size_t(j) < cols) ++hist[size_t(i)*cols+j];
    }
    for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < cols; ++j) {
        auto& value = hist[i*cols+j];
        value = value / widths[0][i] / widths[1][j];
        marginal0[i] += value; marginal1[j] += value;
    }
    return f64(entropy(marginal0) + entropy(marginal1)) / f64(entropy(hist));
}

// A balanced k-d tree handles masks beyond the small-mask SDK kernel.
struct PointTree {
    const Py_ssize_t* points;
    Py_ssize_t rank;
    std::vector<size_t> order;

    PointTree(const array_t<Py_ssize_t, array::c_style>& a)
        : points(a.data()), rank(a.shape(1)), order(a.shape(0)) {
        std::iota(order.begin(), order.end(), size_t{0});
        build(0, order.size(), 0);
    }
    void build(size_t lo, size_t hi, Py_ssize_t axis) {
        if (hi-lo <= 1) return;
        auto mid = lo+(hi-lo)/2;
        std::nth_element(order.begin()+lo, order.begin()+mid, order.begin()+hi, [&](size_t a, size_t b) {
            return points[a*rank+axis] < points[b*rank+axis];
        });
        build(lo, mid, (axis+1)%rank);
        build(mid+1, hi, (axis+1)%rank);
    }
    void nearest(const Py_ssize_t* p, size_t lo, size_t hi, Py_ssize_t axis, double& best, size_t& index) const {
        if (lo == hi) return;
        auto mid = lo+(hi-lo)/2, at = order[mid];
        auto q = points+rank*at;
        double sq = 0;
        for (Py_ssize_t i = 0; i < rank; ++i) { double d = double(p[i]-q[i]); sq += d*d; }
        if (sq < best || (sq == best && at < index)) { best = sq; index = at; }
        const double delta = double(p[axis]-q[axis]);
        auto next = (axis+1)%rank;
        if (delta < 0) {
            nearest(p, lo, mid, next, best, index);
            if (delta*delta <= best) nearest(p, mid+1, hi, next, best, index);
        } else {
            nearest(p, mid+1, hi, next, best, index);
            if (delta*delta <= best) nearest(p, lo, mid, next, best, index);
        }
    }
};

nb::object mask_metric(nb::handle a0, nb::handle b0, HausdorffOperation op) {
    auto a = as_c_array<bool>(input_array(a0)), b = as_c_array<bool>(input_array(b0));
    if (a.ndim() < 1 || a.ndim() != b.ndim()) throw nb::value_error("mask ranks must match and be positive");
    const bool pair = op == HausdorffOperation::pair;
    auto empty = [&]() -> nb::object {
        warn("One or both of the images is empty.");
        return nb::make_tuple(nb::tuple(), nb::tuple());
    };
    if (a.ndim() <= 4) {
        HausdorffMask left{static_cast<const uint8_t*>(static_cast<const void*>(a.data())), {}};
        HausdorffMask right{static_cast<const uint8_t*>(static_cast<const void*>(b.data())), {}};
        std::copy_n(a.shape(), a.ndim(), left.shape.begin());
        std::copy_n(b.shape(), b.ndim(), right.shape.begin());
        HausdorffResult r;
        if (hausdorff(left, right, size_t(a.ndim()), op, r)) {
            if (!pair) return f64(r.distance);
            if (!r.count[0] || !r.count[1]) return empty();
            nb::list points;
            for (int side = 0; side < 2; ++side) {
                auto p = r.points[side][r.attaining[side]];
                points.append(vector_array(std::vector<Py_ssize_t>(p.begin(), p.begin()+a.ndim())));
            }
            return nb::tuple(points);
        }
    }
    auto argwhere = nb::module_::import_("numpy").attr("argwhere");
    auto p = as_c_array<Py_ssize_t>(argwhere(a)), q = as_c_array<Py_ssize_t>(argwhere(b));
    if (!p.size() || !q.size()) {
        if (pair) return empty();
        return f64(p.size() == q.size() ? 0. : std::numeric_limits<double>::infinity());
    }
    double distance = -1.;
    size_t first = 0, second = 0;
    {
        nb::gil_scoped_release release;
        for (int side : {1, 0}) {
            const auto& queries = side ? q : p;
            PointTree tree(side ? p : q);
            double total = 0;
            for (Py_ssize_t i = 0; i < queries.shape(0); ++i) {
                double best = std::numeric_limits<double>::infinity();
                size_t match = 0;
                tree.nearest(queries.data()+i*tree.rank, 0, tree.order.size(), 0, best, match);
                const double d = std::sqrt(best);
                if (op == HausdorffOperation::modified) total += d;
                else if (d > distance) {
                    distance = d;
                    first = side ? match : size_t(i); second = side ? size_t(i) : match;
                }
            }
            if (op == HausdorffOperation::modified)
                distance = std::max(distance, total/double(queries.shape(0)));
        }
    }
    if (pair) return nb::make_tuple(p[nb::int_(first)], q[nb::int_(second)]);
    return f64(distance);
}

struct SsimOptions {
    Py_ssize_t window;
    double range, k1, k2, sigma;
    bool gaussian, sample, gradient, full;
};

template<class T>
std::vector<T> local_mean(std::vector<T> values, const std::vector<size_t>& shape,
                          const SsimOptions& options, const std::vector<double>& weights) {
    std::vector<T> tmp(values.size());
    if (options.gaussian) {
        const auto type = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
        gaussian_nd_uniform_into(values.data(), tmp.data(), type, type, shape.data(), shape.size(),
                                 weights.data(), weights.size(), GaussianBorder::reflect, 0., true);
        return tmp;
    }
    // Match uniform_filter's double-precision sliding sum and per-axis cast.
    size_t stride = values.size();
    const auto radius = options.window/2;
    for (auto length : shape) {
        stride /= length;
        auto reflect = [length](Py_ssize_t i) -> size_t {
            auto n = static_cast<Py_ssize_t>(length);
            if (i < 0) return size_t(-1-i);
            return size_t(i < n ? i : 2*n-1-i);
        };
        for (size_t start = 0; start < values.size(); start += length*stride) {
            for (size_t j = 0; j < stride; ++j) {
                auto base = start+j;
                double sum = 0;
                for (Py_ssize_t k = -radius; k <= radius; ++k) sum += values[base+reflect(k)*stride];
                for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(length); ++i) {
                    if (i) sum += double(values[base+reflect(i+radius)*stride]) -
                                  double(values[base+reflect(i-radius-1)*stride]);
                    tmp[base+size_t(i)*stride] = T(sum/double(options.window));
                }
            }
        }
        values.swap(tmp);
    }
    return values;
}

struct SsimResult {
    nb::object score, gradient, map;
    nb::object pack(const SsimOptions& o) const {
        if (o.gradient && o.full) return nb::make_tuple(score, gradient, map);
        if (o.gradient) return nb::make_tuple(score, gradient);
        if (o.full) return nb::make_tuple(score, map);
        return score;
    }
};

template<class T>
SsimResult ssim_channel(const array& a, const array& b, const SsimOptions& o) {
    auto x = as_c_array<T>(a), y = as_c_array<T>(b);
    const size_t n = x.size();
    const std::vector<size_t> shape(x.shape(), x.shape()+x.ndim());
    if (shape.empty() || std::any_of(shape.begin(), shape.end(), [&](size_t s){return s < size_t(o.window);}))
        throw nb::value_error("win_size exceeds image extent.");
    const auto type = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
    if (shape.size() <= 4 && o.window >= 3 && o.window <= 255 && !o.gaussian && !o.gradient && !o.full &&
        o.k1 == .01 && o.k2 == .03) {
        const auto* left = x.data();
        const auto* right = y.data();
        double score;
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted = structural_similarity_score(left, right, type, shape, o.window, o.range, o.sample, score);
        }
        if (accepted) return {f64(score), nb::none(), nb::none()};
    }

    std::vector<double> weights;
    if (o.gaussian) {
        auto radius = static_cast<int>(3.5*o.sigma+0.5);
        for (int k = -radius; k <= radius; ++k)
            weights.push_back(k == 0 ? 1. : std::exp(-0.5*double(k)*k/(o.sigma*o.sigma)));
        auto sum = std::accumulate(weights.begin(), weights.end(), 0.);
        for (auto& w : weights) w /= sum;
    }
    auto mean = [&](std::vector<T> values) { return local_mean(std::move(values), shape, o, weights); };
    std::vector<T> xx(n), yy(n), xy(n);
    auto map = alloc_c_array<T>(std::vector<Py_ssize_t>(x.shape(), x.shape()+x.ndim()));
    array_t<T> grad = o.gradient ? alloc_c_array<T>(std::vector<Py_ssize_t>(x.shape(), x.shape()+x.ndim())) : array_t<T>();
    {
        nb::gil_scoped_release release;
        auto ux = mean({x.data(), x.data()+n}), uy = mean({y.data(), y.data()+n});
        for (size_t i = 0; i < n; ++i) {
            xx[i] = x.data()[i]*x.data()[i];
            yy[i] = y.data()[i]*y.data()[i];
            xy[i] = x.data()[i]*y.data()[i];
        }
        xx = mean(std::move(xx)); yy = mean(std::move(yy)); xy = mean(std::move(xy));
        double count = std::pow(double(o.window), double(shape.size()));
        T norm = o.sample ? T(count/(count-1)) : T(1);
        T c1 = T(std::pow(o.k1*o.range, 2)), c2 = T(std::pow(o.k2*o.range, 2));
        for (size_t i = 0; i < n; ++i) {
            T vx = norm*(xx[i]-ux[i]*ux[i]), vy = norm*(yy[i]-uy[i]*uy[i]);
            T vxy = norm*(xy[i]-ux[i]*uy[i]);
            T a1 = 2*ux[i]*uy[i]+c1, a2 = 2*vxy+c2;
            T b1 = ux[i]*ux[i]+uy[i]*uy[i]+c1, b2 = vx+vy+c2, d = b1*b2;
            T s = a1*a2/d;
            map.mutable_data()[i] = s;
            if (o.gradient) {
                xx[i] = a1/d; yy[i] = -s/b2;
                xy[i] = (ux[i]*(a2-a1)-uy[i]*(b2-b1)*s)/d;
            }
        }
        if (o.gradient) {
            xx = mean(std::move(xx)); yy = mean(std::move(yy)); xy = mean(std::move(xy));
            for (size_t i = 0; i < n; ++i)
                grad.mutable_data()[i] = (xx[i]*x.data()[i]+yy[i]*y.data()[i]+xy[i])*T(2./n);
        }
    }
    const Py_ssize_t pad = o.window/2;
    nb::list slices;
    for (auto length : shape) slices.append(nb::slice(nb::int_(pad), nb::int_(Py_ssize_t(length)-pad), nb::int_(1)));
    auto score_value = map[nb::tuple(slices)].attr("mean")("dtype"_a=dtype::of<double>());
    return {score_value, grad, map};
}

nb::object ssim(nb::object first, nb::object second, nb::object window, bool gradient, nb::object range,
                nb::object channel, bool gaussian, bool full, double k1, double k2, double sigma, bool sample) {
    auto a = input_array(first), b = input_array(second);
    require_real(a); require_real(b); same_shape(a, b);
    if (!(k1 >= 0 && k2 >= 0 && sigma >= 0 && sigma < (INT_MAX-1)/7.))
        throw nb::value_error("K1, K2 and sigma must be nonnegative and sigma must fit the filter");
    auto win = window.is_none() ? (gaussian ? 2*Py_ssize_t(3.5*sigma+.5)+1 : 7) : integer_value(window);
    if (win < 1 || win%2 != 1) throw nb::value_error("Window size must be positive and odd.");
    if (sample && win == 1) throw nb::value_error("sample covariance needs more than one pixel");
    double dr;
    if (!range.is_none()) {
        if (!nb::try_cast(range, dr)) throw nb::type_error("data_range must be a real scalar");
    }
    else {
        if (a.dtype().kind() == 'f' || b.dtype().kind() == 'f')
            throw nb::value_error("Since image dtype is floating point, you must specify the data_range parameter.");
        if (!a.dtype().equal(b.dtype())) warn("Inputs have mismatched dtypes. Setting data_range based on im1.dtype.");
        auto [lo, hi] = limits(a); dr = hi-lo;
        if (a.dtype().num() != NPY_UINT8 && a.dtype().kind() != 'b')
            warn("Setting data_range based on im1.dtype. Please specify data_range explicitly to avoid mistakes.");
    }
    SsimOptions o{win, dr, k1, k2, sigma, gaussian, sample, gradient, full};
    auto run = single_precision(a) ? &ssim_channel<float> : &ssim_channel<double>;
    if (channel.is_none()) return run(a, b, o).pack(o);
    auto axis = normalize_axis(integer_value(channel), a.ndim());
    auto np = nb::module_::import_("numpy");
    auto left = np.attr("moveaxis")(a, axis, 0), right = np.attr("moveaxis")(b, axis, 0);
    nb::list scores, gradients, maps;
    for (Py_ssize_t c = 0; c < a.shape(axis); ++c) {
        auto r = run(nb::cast<array>(left[nb::int_(c)]), nb::cast<array>(right[nb::int_(c)]), o);
        scores.append(r.score);
        if (gradient) gradients.append(r.gradient);
        if (full) maps.append(r.map);
    }
    auto dt = single_precision(a) ? dtype::of<float>() : dtype::of<double>();
    auto stack = [&](nb::list items) -> nb::object {
        if (items.size()) return np.attr("stack")(items, "axis"_a=axis);
        return np.attr("empty")(a.attr("shape"), dt);
    };
    return SsimResult{np.attr("asarray")(scores, dt).attr("mean")(), gradient ? stack(gradients) : nb::none(),
                      full ? stack(maps) : nb::none()}.pack(o);
}
} // namespace

void bind_api_metrics(nb::module_& m) {
    auto sub = m.def_submodule("metrics");
    sub.attr("__file__") = nb::none();
    nb::class_<NativeCSRMatrix>(sub, "NativeCSRMatrix", "A two-dimensional compressed sparse row array with NumPy-owned buffers.")
        .def(nb::new_([](nb::object data, nb::object indices, nb::object indptr, nb::object shape) {
            auto v = checked_csr(unpack_csr(nb::make_tuple(data, indices, indptr, shape)));
            return NativeCSRMatrix{v.data, v.indices, v.indptr, v.rows, v.columns};
        }), "data"_a, "indices"_a, "indptr"_a, "shape"_a)
        .def_ro("data", &NativeCSRMatrix::data)
        .def_ro("indices", &NativeCSRMatrix::indices)
        .def_ro("indptr", &NativeCSRMatrix::indptr)
        .def_prop_ro("shape", [](const NativeCSRMatrix& t){return nb::make_tuple(t.rows, t.columns);})
        .def_prop_ro("dtype", [](const NativeCSRMatrix& t){return t.data.dtype();})
        .def_prop_ro("nnz", [](const NativeCSRMatrix& t){return t.data.size();})
        .def_prop_ro("ndim", [](const NativeCSRMatrix&){return 2;})
        .def_prop_ro("format", [](const NativeCSRMatrix&){return "csr";})
        .def("toarray", &csr_dense).def("todense", &csr_dense)
        .def("sum", &csr_sum, "axis"_a=nb::none(), "dtype"_a=nb::none(), "out"_a=nb::none(),
             "Sum stored values. An axis reduction returns a one-dimensional array.");
    sub.def("contingency_table", [](nb::object a, nb::object b, nb::object ignore, bool normalize, bool sparse) -> nb::object {
        auto csr = csr_arrays(counts(input_array(a), input_array(b), ignore, normalize));
        return sparse ? nb::cast(std::move(csr)) : csr_dense(csr);
    }, "im_true"_a, "im_test"_a, nb::kw_only(), "ignore_labels"_a=nb::none(), "normalize"_a=false, "sparse"_a=false,
       "Count label pairs by true label (row) and test label (column). Set sparse=True for NativeCSRMatrix.");
    sub.def("adapted_rand_error", &rand_error, "image_true"_a=nb::none(), "image_test"_a=nb::none(), nb::kw_only(),
            "table"_a=nb::none(), "ignore_labels"_a.none()=nb::make_tuple(0), "alpha"_a=.5,
            "Return adapted Rand error, precision and recall from labels or a contingency table of counts.");
    sub.def("variation_of_information", &variation, "image0"_a=nb::none(), "image1"_a=nb::none(), nb::kw_only(),
            "table"_a=nb::none(), "ignore_labels"_a.none()=nb::tuple(),
            "Return the two conditional entropies from labels or a normalized contingency table.");
    sub.def("mean_squared_error", [](nb::object a, nb::object b){return mse(input_array(a), input_array(b));}, "image0"_a, "image1"_a);
    sub.def("normalized_root_mse", &nrmse, "image_true"_a, "image_test"_a, nb::kw_only(), "normalization"_a="euclidean");
    sub.def("peak_signal_noise_ratio", &psnr, "image_true"_a, "image_test"_a, nb::kw_only(), "data_range"_a=nb::none());
    sub.def("normalized_mutual_information", &mutual_information, "image0"_a, "image1"_a, nb::kw_only(), "bins"_a=100);
    sub.def("hausdorff_distance", [](nb::object a, nb::object b, const std::string& method) {
        if (method != "standard" && method != "modified") throw nb::value_error("unrecognized Hausdorff method");
        return mask_metric(a, b, method == "standard" ? HausdorffOperation::standard : HausdorffOperation::modified);
    }, "image0"_a, "image1"_a, "method"_a="standard");
    sub.def("hausdorff_pair", [](nb::object a, nb::object b){return mask_metric(a, b, HausdorffOperation::pair);}, "image0"_a, "image1"_a);
    sub.def("structural_similarity", &ssim, "im1"_a, "im2"_a, nb::kw_only(), "win_size"_a=nb::none(), "gradient"_a=false,
            "data_range"_a=nb::none(), "channel_axis"_a=nb::none(), "gaussian_weights"_a=false, "full"_a=false,
            "K1"_a=.01, "K2"_a=.03, "sigma"_a=1.5, "use_sample_covariance"_a=true);
    nb::list names;
    for (const char* name : {"mean_squared_error", "normalized_root_mse", "peak_signal_noise_ratio",
                             "normalized_mutual_information", "adapted_rand_error", "contingency_table",
                             "variation_of_information", "structural_similarity", "hausdorff_distance", "hausdorff_pair"})
        names.append(name);
    sub.attr("__all__") = names;
}
