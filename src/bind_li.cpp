#include "bind_numpy.hpp"
#include <numpy/ufuncobject.h>

#include "slimcv/li.hpp"
#include "simd_li_avx2.hpp"
#include "li_u16_intake.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
using slimcv::bindings::dtype_matches;
using slimcv::bindings::pixel_type;
namespace {
std::shared_ptr<slimcv::LiImage> prepare_uint16(const slimcv::bindings::array& image) {
    slimcv::bindings::LiU16Intake intake(image);
    if (!intake.supported()) return {};
    intake.validate();
    std::shared_ptr<slimcv::LiImage> result;
    {
        nb::gil_scoped_release release;
        const auto values = intake.copy_logical();
        result = std::make_shared<slimcv::LiImage>(values.data(), values.size(), slimcv::PixelType::uint16);
    }
    return result;
}
struct NumpyLiLog {
    struct Loop {PyUFuncGenericFunction function;void* data;};
    nb::object owner;
    Loop loops[2];
    static Loop select(const nb::object& object,int type) {
        if(!PyObject_TypeCheck(object.ptr(),&PyUFunc_Type))throw std::runtime_error("native logarithm ufunc required");
        const auto* u=reinterpret_cast<PyUFuncObject*>(object.ptr());
        if(u->nargs==2)for(int i=0;i<u->ntypes;++i)if(u->types[2*i]==type && u->types[2*i+1]==type)
            return {u->functions[i],u->data ? u->data[i] : nullptr};
        throw std::runtime_error("native floating logarithm unavailable");
    }
    NumpyLiLog():owner(nb::module_::import_("numpy").attr("log")),loops{select(owner,NPY_DOUBLE),select(owner,NPY_FLOAT)} {}
    template<class T> static double run(const Loop& loop,double value) {
        alignas(64) T input=T(value);
        alignas(64) T output;
        char* args[]={reinterpret_cast<char*>(&input),reinterpret_cast<char*>(&output)};
        const npy_intp n=1,steps[]={sizeof(T),sizeof(T)};
        loop.function(args,&n,steps,loop.data);return double(output);
    }
    template<class T> static void run_pair(const Loop& loop,double a,double b,double& out_a,double& out_b) {
        alignas(64) T inputs[2]={T(a),T(b)};
        alignas(64) T outputs[2];
        char* args[]={reinterpret_cast<char*>(inputs),reinterpret_cast<char*>(outputs)};
        const npy_intp n=2,steps[]={sizeof(T),sizeof(T)};
        loop.function(args,&n,steps,loop.data);
        out_a=double(outputs[0]);
        out_b=double(outputs[1]);
    }
    static double logarithm(double value,bool single,void* context) {
        const auto& loop=static_cast<NumpyLiLog*>(context)->loops[int(single)];
        return single ? run<float>(loop,value) : run<double>(loop,value);
    }
    static void log_pair(double a,double b,bool single,void* context,double& out_a,double& out_b) {
        const auto& loop=static_cast<NumpyLiLog*>(context)->loops[int(single)];
        if(single)run_pair<float>(loop,a,b,out_a,out_b);
        else run_pair<double>(loop,a,b,out_a,out_b);
    }
    static void poll(void*) {nb::gil_scoped_acquire acquire;if(PyErr_CheckSignals()<0)throw nb::python_error();}
    static void poll_held(void*) {if(PyErr_CheckSignals()<0)throw nb::python_error();}
};

using LiKeywordMethod = PyObject* (*)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*);

inline PyCFunction li_keyword_method(LiKeywordMethod method) {
    return reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(method));
}

PyObject* threshold_li_fastcall(PyObject* state, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* orig = PyTuple_GET_ITEM(state, 0);
    if (nargs != 1 || (kwnames && PyTuple_GET_SIZE(kwnames) != 0))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    PyObject* img_obj = args[0];
    if (Py_TYPE(img_obj) != &PyArray_Type)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const auto* raw = reinterpret_cast<const PyArrayObject*>(img_obj);
    constexpr int req_flags = NPY_ARRAY_OWNDATA | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
    auto* base = PyArray_BASE(raw);
    if ((PyArray_FLAGS(raw) & req_flags) != req_flags || (base && base != Py_None))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);

    auto* descr_u8 = reinterpret_cast<PyArray_Descr*>(PyTuple_GET_ITEM(state, 6));
    auto* descr_f32 = reinterpret_cast<PyArray_Descr*>(PyTuple_GET_ITEM(state, 7));
    auto* descr_f64 = reinterpret_cast<PyArray_Descr*>(PyTuple_GET_ITEM(state, 8));
    auto* in_descr = PyArray_DESCR(raw);
    slimcv::PixelType type;
    std::size_t align = 1, elem_size = 1;
    if (in_descr == descr_f64) { type = slimcv::PixelType::float64; align = alignof(double); elem_size = sizeof(double); }
    else if (in_descr == descr_f32) { type = slimcv::PixelType::float32; align = alignof(float); elem_size = sizeof(float); }
    else if (in_descr == descr_u8) { type = slimcv::PixelType::uint8; align = 1; elem_size = 1; }
    else return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);

    std::size_t count = 1;
    const auto* dims = PyArray_DIMS(raw);
    const auto ndim = PyArray_NDIM(raw);
    for (int d = 0; d < ndim; ++d) {
        const auto ext = dims[d];
        if (ext <= 0 || ext > 1024 || count > 1024 / static_cast<std::size_t>(ext))
            return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
        count *= static_cast<std::size_t>(ext);
    }
    const void* data = PyArray_DATA(raw);
    const auto addr = reinterpret_cast<std::uintptr_t>(data);
    if ((addr % align) != 0 || count * elem_size > std::numeric_limits<std::uintptr_t>::max() - addr)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);

    bool under_ok = false;
    PyObject* extobj_ctx = PyTuple_GET_ITEM(state, 2);
    if (extobj_ctx != Py_None) {
        PyObject* cap = nullptr;
        if (PyContextVar_Get(extobj_ctx, Py_None, &cap) < 0) return nullptr;
        PyObject* cache_list = PyTuple_GET_ITEM(state, 3);
        if (cap == PyList_GET_ITEM(cache_list, 0)) {
            under_ok = (PyList_GET_ITEM(cache_list, 1) == Py_True);
            Py_DECREF(cap);
        } else {
            PyObject* res = PyObject_CallNoArgs(PyTuple_GET_ITEM(state, 1));
            if (!res) { Py_DECREF(cap); return nullptr; }
            const int is_true = PyObject_IsTrue(res);
            Py_DECREF(res);
            if (is_true < 0) { Py_DECREF(cap); return nullptr; }
            under_ok = (is_true != 0);
            PyObject* py_ok = under_ok ? Py_True : Py_False;
            Py_INCREF(py_ok);
            PyList_SetItem(cache_list, 0, cap);
            PyList_SetItem(cache_list, 1, py_ok);
        }
    } else {
        PyObject* res = PyObject_CallNoArgs(PyTuple_GET_ITEM(state, 1));
        if (!res) return nullptr;
        const int is_true = PyObject_IsTrue(res);
        Py_DECREF(res);
        if (is_true < 0) return nullptr;
        under_ok = (is_true != 0);
    }
    if (!under_ok)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);

    std::size_t block = 0;
    if (PyTuple_GET_ITEM(state, 5) == Py_True) {
        PyObject* buf_res = PyObject_CallNoArgs(PyTuple_GET_ITEM(state, 4));
        if (!buf_res) return nullptr;
        block = PyLong_AsSize_t(buf_res);
        Py_DECREF(buf_res);
        if (block == static_cast<std::size_t>(-1) && PyErr_Occurred()) return nullptr;
    }

    // Revalidate array after Python queries before touching raw pointer.
    std::size_t recheck_count = 1;
    dims = PyArray_DIMS(raw);
    const auto recheck_ndim = PyArray_NDIM(raw);
    for (int d = 0; d < recheck_ndim; ++d) {
        const auto ext = dims[d];
        if (ext <= 0 || ext > 1024 || recheck_count > 1024 / static_cast<std::size_t>(ext))
            return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
        recheck_count *= static_cast<std::size_t>(ext);
    }
    base = PyArray_BASE(raw);
    if (PyArray_DATA(raw) != data || PyArray_DESCR(raw) != in_descr || recheck_count != count ||
        (PyArray_FLAGS(raw) & req_flags) != req_flags || (base && base != Py_None)) {
        PyErr_SetString(PyExc_ValueError, "threshold_li input changed during policy check");
        return nullptr;
    }

    try {
        auto* li_log = static_cast<const std::shared_ptr<NumpyLiLog>*>(
            PyCapsule_GetPointer(PyTuple_GET_ITEM(state, 9), nullptr));
        const slimcv::LiMath math{
            [](double value, bool single, void* ctx) {
                return NumpyLiLog::logarithm(value, single, static_cast<NumpyLiLog*>(ctx));
            },
            NumpyLiLog::poll_held,
            li_log->get(), nullptr, block};
        const auto result = slimcv::detail::threshold_li_direct_with_log_pair(
            data, count, type, &math, NumpyLiLog::log_pair);

        if (result.kind == slimcv::LiKind::constant) {
            if (type == slimcv::PixelType::uint8) {
                auto v = static_cast<std::uint8_t>(result.value);
                return PyArray_Scalar(&v, descr_u8, nullptr);
            }
            if (type == slimcv::PixelType::float32) {
                auto v = static_cast<float>(result.value);
                return PyArray_Scalar(&v, descr_f32, nullptr);
            }
            double v = result.value;
            return PyArray_Scalar(&v, descr_f64, nullptr);
        }
        if (result.kind != slimcv::LiKind::ready || result.spacing_nan || result.status != 0)
            return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
        if (type == slimcv::PixelType::float32) {
            auto v = static_cast<float>(result.value);
            return PyArray_Scalar(&v, descr_f32, nullptr);
        }
        double v = result.value;
        return PyArray_Scalar(&v, descr_f64, nullptr);
    } catch (nb::python_error& e) {
        e.restore();
        return nullptr;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}
} // namespace

void bind_li(nb::module_& m) {
    const auto li_log=std::make_shared<NumpyLiLog>();
    nb::class_<slimcv::LiImage>(m,"_LiImage")
        .def_prop_ro("kind",[](const slimcv::LiImage& image){return int(image.kind());})
        .def_prop_ro("value",&slimcv::LiImage::value)
        .def_prop_ro("minimum",&slimcv::LiImage::minimum)
        .def_prop_ro("maximum",&slimcv::LiImage::maximum)
        .def("spacing",&slimcv::LiImage::spacing,nb::call_guard<nb::gil_scoped_release>())
        .def("run",[li_log](const slimcv::LiImage& image,double tolerance,bool has_guess,double guess,nb::object trace,std::size_t reduction_block){
            struct Call {NumpyLiLog* logarithms;nb::object trace;};
            Call context{li_log.get(),trace};
            const slimcv::LiMath math{
                [](double value,bool single,void* data){return NumpyLiLog::logarithm(value,single,static_cast<Call*>(data)->logarithms);},
                NumpyLiLog::poll,&context,
                trace.is_none() ? nullptr : +[](double value,bool updated,void* data){nb::gil_scoped_acquire acquire;static_cast<Call*>(data)->trace(value,updated);},reduction_block};
            slimcv::LiResult result;
            auto pair_cb=[](double a,double b,bool single,void* data,double& oa,double& ob){
                NumpyLiLog::log_pair(a,b,single,static_cast<Call*>(data)->logarithms,oa,ob);
            };
            {nb::gil_scoped_release release;result=slimcv::detail::li_run_with_log_pair(image,tolerance,has_guess,guess,&math,pair_cb);}
            return nb::make_tuple(result.value,result.updated,result.status);
        },nb::arg("tolerance"),nb::arg("has_guess"),nb::arg("guess"),nb::arg("trace")=nb::none(),nb::arg("reduction_block")=0);
    m.def("li_prepare",[](slimcv::bindings::array image){
        if(image.dtype().kind()=='u' && image.itemsize()==2)return prepare_uint16(image);
        auto prepare=[&](auto dummy){
            slimcv::bindings::check_array_storage_with_buffers(image);
            using T=decltype(dummy);auto a=slimcv::bindings::array_t<T,slimcv::bindings::array::c_style>::ensure(image);
            if(!a)throw nb::type_error("Li input conversion failed");
            if(reinterpret_cast<std::uintptr_t>(a.data())%alignof(T))a=slimcv::bindings::copy_array(a);
            const auto type=pixel_type(a.dtype());const auto* data=a.data();const auto count=std::size_t(a.size());
            nb::gil_scoped_release release;
            return std::make_shared<slimcv::LiImage>(data,count,type);
        };
        if(dtype_matches(image.dtype(),slimcv::bindings::dtype::of<bool>()))return prepare(bool{});
        if(dtype_matches(image.dtype(),slimcv::bindings::dtype::of<std::uint8_t>()))return prepare(std::uint8_t{});
        if(image.dtype().kind()=='f' && image.itemsize()==4)return prepare(float{});
        if(image.dtype().kind()=='f' && image.itemsize()==8)return prepare(double{});
        throw nb::type_error("Li input types are boolean, uint8, float32 and float64");
    });
    m.def("threshold_li_fast",[li_log](slimcv::bindings::array image,bool has_tolerance,nb::object tolerance_obj,
                                       bool has_guess,nb::object guess_obj,bool can_run,
                                       std::size_t reduction_block) -> nb::tuple {
        using slimcv::LiImage;
        using slimcv::LiKind;
        using slimcv::PixelType;
        std::optional<LiImage> li;
        std::size_t count=0;
        bool release_gil=false;
        bool is_int=false;
        bool is_f32=false;
        const auto in_dtype=image.dtype();
        if(in_dtype.kind()=='u' && in_dtype.itemsize()==2) {
            slimcv::bindings::LiU16Intake intake(image);
            if(!intake.supported())return nb::make_tuple(int(LiKind::unsupported),0.0,false,0u,false,0.0,0.0);
            intake.validate();
            count=intake.size();
            release_gil=count>=4096;
            is_int=true;
            slimcv::bindings::optional_gil_release release(release_gil);
            const auto values=intake.copy_logical();
            li.emplace(values.data(),values.size(),PixelType::uint16);
        } else {
            auto prepare_fast=[&](auto dummy) {
                using T=decltype(dummy);
                slimcv::bindings::check_array_storage_with_buffers(image);
                slimcv::bindings::array a = nb::steal<slimcv::bindings::array>(nullptr);
                if (slimcv::bindings::is_aligned_c(image) &&
                    (sizeof(T) == 1 || slimcv::bindings::is_native_byteorder(in_dtype))) {
                    a = image;
                } else {
                    auto ensured = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style>::ensure(image);
                    if (!ensured) throw nb::type_error("Li input conversion failed");
                    a = std::move(ensured);
                }
                if(!slimcv::bindings::is_aligned(a) ||
                   reinterpret_cast<std::uintptr_t>(a.data())%alignof(T))
                    a=slimcv::bindings::copy_array(a);
                const auto type=pixel_type(a.dtype());
                const auto* data=a.data();
                count=std::size_t(a.size());
                release_gil=count>=4096;
                is_int=(type==PixelType::uint8);
                is_f32=(type==PixelType::float32);
                slimcv::bindings::optional_gil_release release(release_gil);
                li.emplace(data,count,type);
            };
            const int num=in_dtype.num();
            if(num==slimcv::bindings::dtype::num_of<bool>())prepare_fast(bool{});
            else if(num==slimcv::bindings::dtype::num_of<std::uint8_t>())prepare_fast(std::uint8_t{});
            else if(num==slimcv::bindings::dtype::num_of<float>())prepare_fast(float{});
            else if(num==slimcv::bindings::dtype::num_of<double>())prepare_fast(double{});
            else throw nb::type_error("Li input types are boolean, uint8, float32 and float64");
        }
        const auto kind=li->kind();
        if(kind!=LiKind::ready)return nb::make_tuple(int(kind),li->value(),false,0u,false,0.0,0.0);
        if(!can_run)return nb::make_tuple(0,0.0,false,0u,false,li->minimum(),li->maximum());
        double resolved=0.0;
        if(!has_tolerance) {
            if(is_int) {
                resolved=0.5;
            } else {
                double sp=0.0;
                {
                    slimcv::bindings::optional_gil_release release(release_gil);
                    sp=li->spacing();
                }
                if(std::isnan(sp))
                    return nb::make_tuple(0,0.0,false,0u,true,li->minimum(),li->maximum());
                if(is_f32 && sp<2.0*static_cast<double>(std::numeric_limits<float>::min()))
                    return nb::make_tuple(0,sp,false,128u,false,li->minimum(),li->maximum());
                resolved=sp*0.5;
            }
        } else {
            resolved=PyFloat_AsDouble(tolerance_obj.ptr());
            if(PyErr_Occurred())throw nb::python_error();
            if(resolved<0.0)return nb::make_tuple(int(LiKind::unsupported),0.0,false,0u,false,0.0,0.0);
        }
        double guess=0.0;
        if(has_guess) {
            const double raw_guess=PyFloat_AsDouble(guess_obj.ptr());
            if(PyErr_Occurred())throw nb::python_error();
            const double low=li->minimum(),high=li->maximum();
            const double shifted=raw_guess-low;
            if(!(0.0<shifted && shifted<high))
                return nb::make_tuple(0,0.0,false,64u,false,low,high);
            if(is_f32)guess=double(float(shifted));
            else if(is_int)guess=double(std::uint16_t(shifted));
            else guess=shifted;
        }
        const slimcv::LiMath math{
            [](double value,bool single,void* data){return NumpyLiLog::logarithm(value,single,static_cast<NumpyLiLog*>(data));},
            release_gil ? NumpyLiLog::poll : NumpyLiLog::poll_held,
            li_log.get(),nullptr,reduction_block};
        slimcv::LiResult result;
        {
            slimcv::bindings::optional_gil_release release(release_gil);
            result=slimcv::detail::li_run_with_log_pair(*li,resolved,has_guess,guess,&math,NumpyLiLog::log_pair);
        }
        return nb::make_tuple(0,result.value,result.updated,result.status,false,li->minimum(),li->maximum());
    },nb::arg("image"),nb::arg("has_tolerance"),nb::arg("tolerance"),
      nb::arg("has_guess"),nb::arg("guess"),nb::arg("can_run"),nb::arg("reduction_block")=0);
    m.def("threshold_li_default",[li_log](slimcv::bindings::array image,std::size_t reduction_block) -> nb::object {
        if(!slimcv::bindings::is_exact_ndarray(image) ||
           !slimcv::bindings::is_aligned_c(image))
            return nb::none();
        const auto in_dtype=image.dtype();
        if(!slimcv::bindings::is_native_byteorder(in_dtype))
            return nb::none();
        const auto count=std::size_t(image.size());
        if(!count || count>1024)
            return nb::none();
        const int num=in_dtype.num();
        slimcv::PixelType type;
        std::size_t align=1;
        if(num==slimcv::bindings::dtype::num_of<std::uint8_t>()) {type=slimcv::PixelType::uint8;align=1;}
        else if(num==slimcv::bindings::dtype::num_of<float>()) {type=slimcv::PixelType::float32;align=alignof(float);}
        else if(num==slimcv::bindings::dtype::num_of<double>()) {type=slimcv::PixelType::float64;align=alignof(double);}
        else return nb::none();
        slimcv::bindings::check_array_storage_with_buffers(image);
        const auto* data=image.data();
        if(reinterpret_cast<std::uintptr_t>(data)%align)
            return nb::none();
        const slimcv::LiMath math{
            [](double value,bool single,void* ctx){return NumpyLiLog::logarithm(value,single,static_cast<NumpyLiLog*>(ctx));},
            NumpyLiLog::poll_held,
            li_log.get(),nullptr,reduction_block};
        const auto result=slimcv::detail::threshold_li_direct_with_log_pair(data,count,type,&math,NumpyLiLog::log_pair);
        auto make_scalar=[](auto value) -> nb::object {
            using S=decltype(value);
            auto dt=slimcv::bindings::dtype::of<S>();
            auto* s=PyArray_Scalar(&value,dt.descr(),nullptr);
            if(!s)throw nb::python_error();
            return nb::steal<nb::object>(s);
        };
        if(result.kind==slimcv::LiKind::constant) {
            if(type==slimcv::PixelType::uint8)return make_scalar(static_cast<std::uint8_t>(result.value));
            if(type==slimcv::PixelType::float32)return make_scalar(static_cast<float>(result.value));
            return make_scalar(result.value);
        }
        if(result.kind!=slimcv::LiKind::ready || result.spacing_nan || result.status!=0)
            return nb::none();
        if(type==slimcv::PixelType::float32)return make_scalar(static_cast<float>(result.value));
        return make_scalar(result.value);
    },nb::arg("image"),nb::arg("reduction_block")=0);

    m.def("_make_threshold_li_fastcall", [li_log](nb::object orig, nb::object under_ok_fn,
                                                 nb::object extobj_ctx, nb::object getbufsize_fn,
                                                 bool buffered_reduce) {
        static PyMethodDef def = {
            "threshold_li", li_keyword_method(threshold_li_fastcall), METH_FASTCALL | METH_KEYWORDS,
            "threshold_li($module, /, image, *, tolerance=None, initial_guess=None, iter_callback=None)\n--\n\n"};
        auto cache = bindings::sized_list(2);
        bindings::list_set_item(cache, 0, nb::none());
        bindings::list_set_item(cache, 1, nb::bool_(false));
        nb::capsule log_cap(new std::shared_ptr<NumpyLiLog>(li_log),
            [](void* p) noexcept { delete static_cast<std::shared_ptr<NumpyLiLog>*>(p); });
        auto state = nb::make_tuple(
            std::move(orig), std::move(under_ok_fn), std::move(extobj_ctx), std::move(cache),
            std::move(getbufsize_fn), nb::bool_(buffered_reduce),
            slimcv::bindings::dtype::of<std::uint8_t>(), slimcv::bindings::dtype::of<float>(), slimcv::bindings::dtype::of<double>(),
            std::move(log_cap));
        auto origin = nb::str("slimcv.filters");
        auto fn = nb::steal<nb::object>(PyCFunction_NewEx(&def, state.ptr(), origin.ptr()));
        if (!fn) throw nb::python_error();
        return fn;
    });
}
