#include <slimcv/draw_haar_like_feature.hpp>
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include <cfenv>
#include <cstring>
#include <limits>
#include <utility>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {
using slimcv::HaarFeature;
using slimcv::HaarFeatures;
using slimcv::PixelType;

constexpr std::size_t max_pixels = 1 << 22;
constexpr std::size_t max_features = 4096;
constexpr std::size_t max_rectangles_per_feature = 16;
constexpr std::int64_t coordinate_limit = 1LL << 30;

bool sequence(nb::handle value) {
    return PyList_CheckExact(value.ptr()) || PyTuple_CheckExact(value.ptr());
}

Py_ssize_t sequence_size(nb::handle value) {
    return PyList_CheckExact(value.ptr()) ? PyList_GET_SIZE(value.ptr()) : PyTuple_GET_SIZE(value.ptr());
}

nb::handle item(nb::handle value, Py_ssize_t index) {
    return PyList_CheckExact(value.ptr()) ? PyList_GET_ITEM(value.ptr(), index)
                                        : PyTuple_GET_ITEM(value.ptr(), index);
}

bool integer(nb::handle value, std::int64_t& out) {
    if (!PyLong_CheckExact(value.ptr())) return false;
    int overflow=0;
    const auto number=PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (PyErr_Occurred()) throw nb::python_error();
    if (overflow || number < -coordinate_limit || number > coordinate_limit) return false;
    out=number;
    return true;
}

bool endpoint(nb::handle object, std::int64_t& r, std::int64_t& c) {
    return sequence(object) && sequence_size(object)==2
        && integer(item(object,0),r) && integer(item(object,1),c);
}

bool feature(nb::handle value, std::int64_t r, std::int64_t c, HaarFeature& output) {
    if (!sequence(value) || std::size_t(sequence_size(value)) > max_rectangles_per_feature) return false;
    for (Py_ssize_t i=0; i<sequence_size(value); ++i) {
        const auto rect=item(value,i);
        slimcv::HaarRectangle coordinates{};
        if (!sequence(rect) || sequence_size(rect)!=2
            || !endpoint(item(rect,0),coordinates.row_start,coordinates.column_start)
            || !endpoint(item(rect,1),coordinates.row_end,coordinates.column_end))
            return false;
        coordinates.row_start+=r; coordinates.row_end+=r;
        coordinates.column_start+=c; coordinates.column_end+=c;
        output.push_back(coordinates);
    }
    return true;
}

// Validate the borrowed C-contiguous span before reading any words.
bool bounded_contiguous(const slimcv::bindings::array& array) {
    if (!(array.flags() & slimcv::bindings::array::c_style)) return false;
    try {
        bindings::check_array_storage(array);
        return true;
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
}

bool parse_features(nb::handle value, std::int64_t row, std::int64_t column, HaarFeatures& output) {
    if (sequence(value)) {
        const auto n=sequence_size(value);
        if (std::size_t(n)>max_features) return false;
        output.resize(n);
        for (Py_ssize_t i=0; i<n; ++i)
            if (!feature(item(value,i),row,column,output[i])) return false;
        return true;
    }
    if (!nb::isinstance<slimcv::bindings::array>(value)) return false;
    const auto array=nb::borrow<slimcv::bindings::array>(value);
    if (!bounded_contiguous(array) || !bindings::is_aligned(array) || !array.ndim()
        || std::size_t(array.shape(0))>max_features) return false;
    if (array.ndim()==1 && array.dtype().kind()=='O') {
        const auto* words=static_cast<PyObject* const*>(array.data());
        output.resize(array.shape(0));
        for (Py_ssize_t i=0; i<array.shape(0); ++i)
            if (!words[i] || !feature(nb::handle(words[i]),row,column,output[i])) return false;
        return true;
    }
    if (array.ndim()!=4 || !array.dtype().is(slimcv::bindings::dtype::of<std::int64_t>())
        || std::size_t(array.shape(1))>max_rectangles_per_feature
        || array.shape(2)!=2 || array.shape(3)!=2)
        return false;
    const auto* words=static_cast<const std::int64_t*>(array.data());
    output.resize(array.shape(0));
    for (auto& dst : output) for (Py_ssize_t j=0; j<array.shape(1); ++j, words+=4) {
        for (int i=0; i<4; ++i) if (words[i] < -coordinate_limit || words[i] > coordinate_limit) return false;
        dst.push_back({row+words[0],column+words[1],row+words[2],column+words[3]});
    }
    return true;
}

template<class Word>
bool finite_image(const void* data, std::size_t count, Word low, Word high) {
    const auto* bytes=static_cast<const unsigned char*>(data);
    for (std::size_t i=0; i<count; ++i) {
        Word bits;
        std::memcpy(&bits,bytes+i*sizeof(bits),sizeof(bits));
        const auto magnitude=bits & (std::numeric_limits<Word>::max() >> 1);
        if (magnitude && (magnitude<low || magnitude>high)) return false;
    }
    return true;
}

struct Drawing {
    slimcv::bindings::array source;
    slimcv::bindings::dtype dtype;
    const void* source_data;
    PixelType type;
    std::size_t rows,columns,channels;
    HaarFeatures features;
};

nb::object prepare(const slimcv::bindings::array& image,nb::handle r,nb::handle c,nb::handle coordinates) {
    if (std::fegetround()!=FE_TONEAREST || (image.ndim()!=2 && image.ndim()!=3)) return nb::none();
    const auto rows=std::size_t(image.shape(0)), columns=std::size_t(image.shape(1));
    if (!rows || !columns || rows>max_pixels/columns || (image.ndim()==3 && image.shape(2)!=3)
        || !bounded_contiguous(image)) return nb::none();
    const auto channels=image.ndim()==2 ? 1u : 3u;
    const auto count=rows*columns*channels;
    const auto alignment=reinterpret_cast<std::uintptr_t>(image.data());
    const auto dtype=image.dtype();
    if (dtype.char_()=='g') return nb::none();
    PixelType type;
    try { type=bindings::pixel_type(dtype); }
    catch (const nanobind::builtin_exception& ) { return nb::none(); }
    if (type==PixelType::uint8 || type==PixelType::boolean) {
    } else if (type==PixelType::float32 && !(alignment%alignof(float))
               && finite_image(image.data(),count,0x33800000u,0x49742400u)) {
    } else if (type==PixelType::float64 && !(alignment%alignof(double))
               && finite_image(image.data(),count,UINT64_C(0x3e70000000000000),UINT64_C(0x412e848000000000))) {
    } else return nb::none();
    std::int64_t row,column;
    HaarFeatures features;
    if (!integer(r,row) || !integer(c,column) || !parse_features(coordinates,row,column,features)
        || !slimcv::detail::haar_coordinates_in_bounds(rows,columns,features))
        return nb::none();
    std::size_t rectangles=0;
    for (const auto& group : features) rectangles+=group.size();
    if (rectangles>(type==PixelType::float32 ? 16u : 128u)) return nb::none();
    return nb::cast(Drawing{image,dtype,image.data(),type,rows,columns,channels,std::move(features)});
}

template<class Output>
slimcv::bindings::array render(const Drawing& drawing, const std::vector<std::size_t>* selected,
                 const std::array<double,3>& positive, const std::array<double,3>& negative, double alpha) {
    const auto& image=drawing.source;
    auto check_source=[&]() {
        if (!bounded_contiguous(image) || !image.dtype().is(drawing.dtype) || image.data()!=drawing.source_data
            || image.ndim()!=(drawing.channels==1 ? 2 : 3)
            || std::size_t(image.shape(0))!=drawing.rows || std::size_t(image.shape(1))!=drawing.columns
            || (drawing.channels==3 && image.shape(2)!=3))
            throw nb::value_error("prepared Haar input changed");
    };
    check_source();
    const Py_ssize_t shape[]{Py_ssize_t(drawing.rows),Py_ssize_t(drawing.columns),Py_ssize_t(3)};
    // The stock RGB float path copies the input dtype through img_as_float.
    const bool preserve_dtype=drawing.channels==3
        && (drawing.type==PixelType::float32 || drawing.type==PixelType::float64);
    slimcv::bindings::array output = bindings::empty_c_array(preserve_dtype ? drawing.dtype : slimcv::bindings::dtype::of<Output>(), shape, 3);
    check_source();
    const auto* source_ptr = image.data();
    const auto source_size = image.size();
    auto* result = output.mutable_data();
    const auto size = output.size();
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::draw_haar_like_feature_into(
            source_ptr, source_size, drawing.type, drawing.rows, drawing.columns,
            drawing.channels, result, size, drawing.features, selected, positive, negative, alpha);
    }
    if (!supported) throw nb::value_error("invalid prepared Haar drawing");
    return output;
}

}

void bind_draw_haar_like_feature(nb::module_& module) {
    nb::class_<Drawing>(module,"HaarDrawing")
        .def_prop_ro("size",[](const Drawing& drawing){return drawing.features.size();});
    module.def("_prepare_haar_drawing",&prepare,nb::arg("image").noconvert(),nb::arg("r"),
               nb::arg("c"),nb::arg("coordinates"));
    module.def("_draw_haar_prepared",[](const Drawing& drawing, const nb::object& selection,
                const std::array<double,3>& positive,const std::array<double,3>& negative,double alpha)->slimcv::bindings::array {
        std::vector<std::size_t> indices;
        if (!selection.is_none()) {
            if (!nb::isinstance<slimcv::bindings::array_t<Py_ssize_t>>(selection))
                throw nb::value_error("invalid prepared Haar selection dtype");
            const auto array=nb::borrow<slimcv::bindings::array_t<Py_ssize_t>>(selection);
            if (array.ndim()!=1 || !bounded_contiguous(array) || !bindings::is_aligned(array))
                throw nb::value_error("invalid prepared Haar selection layout");
            for (Py_ssize_t i=0; i<array.size(); ++i) {
                const auto index=array.data()[i];
                if (index<0 || std::size_t(index)>=drawing.features.size())
                    throw nb::value_error("invalid prepared Haar selection index");
                indices.push_back(static_cast<std::size_t>(index));
            }
        }
        const auto* selected=selection.is_none() ? nullptr : &indices;
        return drawing.type==PixelType::float32 ? render<float>(drawing,selected,positive,negative,alpha)
                                                : render<double>(drawing,selected,positive,negative,alpha);
    });
}
