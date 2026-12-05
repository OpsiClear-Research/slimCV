#include "slimcv/matrix_transform.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <atomic>
namespace nb = nanobind;
namespace {
std::atomic<std::uint64_t> completed{0}, completed_v2{0}, completed_v3{0};
bool owner(const slimcv::bindings::array& a,slimcv::MatrixReadView& v) {
    slimcv::bindings::array root=a;
    for(int depth=0;depth<64;++depth) {
        if(root.owndata()) {
            if(!(root.flags()&(slimcv::bindings::array::c_style|slimcv::bindings::array::f_style)))return false;
            v={a.data(),std::size_t(a.shape(0)),std::size_t(a.shape(1)),
                a.strides(0),a.strides(1),root.data(),std::size_t(root.nbytes())};
            return true;
        }
        const auto base=root.base();
        if(!base)return false;
        if(nb::isinstance<slimcv::bindings::array>(base)) {
            root=nb::borrow<slimcv::bindings::array>(base);
        }else if(PyMemoryView_Check(base.ptr())) {
            // C-level memoryview owner only. Do not call .obj or arbitrary
            // buffer providers; recurse only through an actual ndarray base.
            auto* object=PyMemoryView_GET_BASE(base.ptr());
            if(!object || !nb::isinstance<slimcv::bindings::array>(nb::handle(object)))return false;
            root=nb::borrow<slimcv::bindings::array>(object);
        }else return false;
    }
    return false;
}
nb::tuple run_impl(slimcv::bindings::array points,slimcv::bindings::array matrix,unsigned profile,unsigned version) {
    for(const auto& a:{points,matrix}) {
        if(a.dtype().kind()!='f' || a.itemsize()!=8 || !nb::cast<bool>(a.dtype().attr("isnative")))
            throw nb::type_error("matrix transform requires native float64 arrays");
        if(a.ndim()!=2)throw nb::value_error("matrix transform requires two-dimensional arrays");
    }
    slimcv::MatrixReadView p{},m{};
    if(!owner(points,p) || !owner(matrix,m))
        return nb::make_tuple(nb::none(),unsigned(slimcv::MatrixMapStatus::invalid_view));
    // Allocate only after all Python metadata is acquired. No NumPy APIs run
    // under released GIL, and no convenience conversion changes profile layout.
    slimcv::bindings::array_t<double> output({points.shape(0),points.shape(1)});
    const slimcv::MatrixWriteView o{output.mutable_data(),p.rows,p.columns,std::size_t(output.nbytes())};
    slimcv::MatrixMapStatus status;
    {nb::gil_scoped_release release;
        status=version==3 ? slimcv::matrix_transform_into_v3(p,m,o,slimcv::MatrixArithmeticProfile(profile))
              : version==2 ? slimcv::matrix_transform_into_v2(p,m,o,slimcv::MatrixArithmeticProfile(profile))
                  : slimcv::matrix_transform_into(p,m,o,slimcv::MatrixArithmeticProfile(profile));}
    if(status!=slimcv::MatrixMapStatus::ok)return nb::make_tuple(nb::none(),unsigned(status));
    completed.fetch_add(1,std::memory_order_relaxed);
    if(version==2)completed_v2.fetch_add(1,std::memory_order_relaxed);
    if(version==3)completed_v3.fetch_add(1,std::memory_order_relaxed);
    return nb::make_tuple(output,0u);
}
nb::tuple run(slimcv::bindings::array p,slimcv::bindings::array m,unsigned profile) {return run_impl(p,m,profile,1);}
nb::tuple run_v2(slimcv::bindings::array p,slimcv::bindings::array m,unsigned profile) {return run_impl(p,m,profile,2);}
nb::tuple run_v3(slimcv::bindings::array p,slimcv::bindings::array m,unsigned profile) {return run_impl(p,m,profile,3);}
}
void bind_matrix_transform(nb::module_& m) {
    m.attr("matrix_transform_interface")="matrix-transform-math-v1";
    m.attr("matrix_transform_capabilities")=31;
    m.def("matrix_transform_run",&run,nb::arg("points").noconvert(),nb::arg("matrix").noconvert(),nb::arg("profile"));
    m.attr("matrix_transform_v2_interface")=slimcv::matrix_transform_math_v2_interface;
    m.attr("matrix_transform_v2_capabilities")=slimcv::matrix_transform_math_v2_capabilities;
    m.def("matrix_transform_run_v2",&run_v2,nb::arg("points").noconvert(),nb::arg("matrix").noconvert(),nb::arg("profile"));
    m.def("matrix_transform_v2_completed",[]{return completed_v2.load(std::memory_order_relaxed);});
    m.attr("matrix_transform_v3_interface")=slimcv::matrix_transform_math_v3_interface;
    m.attr("matrix_transform_v3_capabilities")=slimcv::matrix_transform_math_v3_capabilities;
    m.def("matrix_transform_run_v3",&run_v3,nb::arg("points").noconvert(),nb::arg("matrix").noconvert(),nb::arg("profile"));
    m.def("matrix_transform_v3_completed",[]{return completed_v3.load(std::memory_order_relaxed);});
    m.def("matrix_transform_completed",[]{return completed.load(std::memory_order_relaxed);});
}
