#include <slimcv/variation_of_information.hpp>
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
struct TableSnapshot {
    const slimcv::bindings::array& data;
    const slimcv::bindings::array& indices;
    const slimcv::bindings::array& indptr;
    slimcv::bindings::dtype data_dtype;
    slimcv::bindings::dtype indices_dtype;
    slimcv::bindings::dtype indptr_dtype;
    Py_ssize_t nnz;
    Py_ssize_t indptr_size;
    const void* data_ptr;
    const void* indices_ptr;
    const void* indptr_ptr;

    void revalidate() const {
        bindings::revalidate_array(data, data_dtype, &nnz, 1, true, true, false, false,
                                   "VI CSR data changed during provider callback");
        bindings::revalidate_array(indices, indices_dtype, &nnz, 1, true, true, false, false,
                                   "VI CSR indices changed during provider callback");
        bindings::revalidate_array(indptr, indptr_dtype, &indptr_size, 1, true, true, false, false,
                                   "VI CSR indptr changed during provider callback");
        if (data.data() != data_ptr || indices.data() != indices_ptr || indptr.data() != indptr_ptr)
            throw nb::value_error("VI CSR storage pointer changed during provider callback");
    }
};
struct Log2Provider {
    nb::object callable;
    const TableSnapshot* snapshot;
    static bool batch(const double* values,double* logarithms,std::size_t count,void* context) {
        // Native entropy stays on the calling thread. Enter the caller's Python
        // context only for the explicitly supplied public whole-array provider.
        nb::gil_scoped_acquire acquire;
        if(count>static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max()))
            throw nb::value_error("VI log2 batch size overflows");
        const auto& owner=*static_cast<Log2Provider*>(context);
        slimcv::bindings::array_t<double> input(static_cast<Py_ssize_t>(count));
        if(count)std::memcpy(input.mutable_data(),values,count*sizeof(double));
        PyObject* returned=PyObject_CallOneArg(owner.callable.ptr(),input.ptr());
        if(!returned)throw nb::python_error();
        auto result=nb::steal<nb::object>(returned);
        if(!bindings::is_exact_ndarray(result))
            throw nb::type_error("VI log2 provider must return a plain ndarray");
        auto array=nb::borrow<slimcv::bindings::array>(result);
        if(array.ndim()!=1||array.size()!=static_cast<Py_ssize_t>(count)
           ||array.itemsize()!=8||array.dtype().kind()!='f'
           ||!bindings::is_native_byteorder(array.dtype())
           ||!(array.flags()&slimcv::bindings::array::c_style)||!array.owndata()
           ||!bindings::is_aligned(array)
           ||(count&&array.strides(0)!=static_cast<Py_ssize_t>(sizeof(double))))
            throw nb::type_error("VI log2 provider must return owned contiguous native float64 words");
        bindings::check_array_storage(array);
        owner.snapshot->revalidate();
        if(count)std::memcpy(logarithms,array.data(),count*sizeof(double));
        return true;
    }
};
struct ScalarBuffer {
    explicit ScalarBuffer(nb::handle result) {
        if (PyObject_GetBuffer(result.ptr(), &view, PyBUF_FORMAT | PyBUF_STRIDES) < 0)
            throw nb::python_error();
    }

    ~ScalarBuffer() { PyBuffer_Release(&view); }
    ScalarBuffer(const ScalarBuffer&) = delete;
    ScalarBuffer& operator=(const ScalarBuffer&) = delete;

    Py_buffer view{};
};
struct InnerProductProvider {
    nb::object callable;
    const TableSnapshot* snapshot;
    static bool product(const double* left,const double* right,std::size_t count,
        double* output,void* context) {
        nb::gil_scoped_acquire acquire;
        if(count>static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max()))
            throw nb::value_error("VI matmul batch size overflows");
        const auto& owner=*static_cast<InnerProductProvider*>(context);
        slimcv::bindings::array_t<double> a(static_cast<Py_ssize_t>(count)),b(static_cast<Py_ssize_t>(count));
        if(count) {
            std::memcpy(a.mutable_data(),left,count*sizeof(double));
            std::memcpy(b.mutable_data(),right,count*sizeof(double));
        }
        PyObject* returned=PyObject_CallFunctionObjArgs(owner.callable.ptr(),a.ptr(),b.ptr(),nullptr);
        if(!returned)throw nb::python_error();
        auto result=nb::steal<nb::object>(returned);
        // np.matmul on two plain 1D f64 arrays returns a plain np.float64.
        // Public dtype/type and buffer protocol transport its exact scalar
        // word without conversion, private NumPy layouts or Python arithmetic.
        if(reinterpret_cast<PyObject*>(Py_TYPE(result.ptr()))!=bindings::dtype_typeobj(a.dtype()).ptr())
            throw nb::type_error("VI matmul provider must return a plain native float64 scalar");
        const ScalarBuffer buffer(result);
        const auto& view = buffer.view;
        const std::string_view format = view.format ? view.format : "";
        const bool native_double = format == "d" || format == "=d" ||
            (format == "<d" && bindings::is_native_byteorder('<')) ||
            (format == ">d" && bindings::is_native_byteorder('>'));
        if (view.ndim != 0 || view.len != sizeof(double) || view.itemsize != sizeof(double)
            || !view.buf || !native_double)
            throw nb::type_error("VI matmul provider must return one native float64 buffer word");
        owner.snapshot->revalidate();
        std::memcpy(output, view.buf, sizeof(double));
        return true;
    }
};
}

void bind_variation_of_information(nb::module_& module) {
    module.def("variation_of_information_csr",[](const slimcv::bindings::array& data,
        const slimcv::bindings::array& indices,const slimcv::bindings::array& indptr,std::size_t rows,
        std::size_t columns,int workers,nb::object log2_provider,nb::object matmul_provider)->nb::object {
        // Stable typed buffers cross this independently callable native ABI.
        for(const auto* array:{&data,&indices,&indptr}) {
            const bool floating=array==&data;
            if(array->ndim()!=1||array->itemsize()!=8||array->dtype().kind()!=(floating?'f':'i')
                ||!bindings::is_native_byteorder(array->dtype())
                ||!(array->flags()&slimcv::bindings::array::c_style)
                ||!bindings::is_aligned(*array))return nb::none();
            bindings::check_array_storage(*array);
        }
        if(indices.size()!=data.size()||rows==0||
           rows>=static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max())||
           indptr.size()!=static_cast<Py_ssize_t>(rows+1))return nb::none();
        if(!log2_provider.is_none()&&!PyCallable_Check(log2_provider.ptr()))
            throw nb::type_error("VI log2 provider must be callable");
        if(!matmul_provider.is_none()&&!PyCallable_Check(matmul_provider.ptr()))
            throw nb::type_error("VI matmul provider must be callable");
        if(!matmul_provider.is_none()&&log2_provider.is_none())
            throw nb::type_error("VI matmul provider requires an explicit log2 provider");
        const TableSnapshot snapshot{
            data, indices, indptr,
            data.dtype(), indices.dtype(), indptr.dtype(),
            data.size(), indptr.size(),
            data.data(), indices.data(), indptr.data()
        };
        Log2Provider provider{std::move(log2_provider), &snapshot};
        InnerProductProvider product{std::move(matmul_provider), &snapshot};
        const bool supplied=!provider.callable.is_none();
        const bool product_supplied=!product.callable.is_none();
        slimcv::VariationInformation result;bool accepted;
        {
            nb::gil_scoped_release release;
            slimcv::VariationTableView table{static_cast<const double*>(data.data()),
                static_cast<const std::int64_t*>(indices.data()),static_cast<const std::int64_t*>(indptr.data()),
                rows,columns,static_cast<std::size_t>(data.size())};
            if(product_supplied)
                accepted=slimcv::variation_of_information_compatible(table,result,
                    {Log2Provider::batch,&provider},{InnerProductProvider::product,&product},workers);
            else accepted=supplied
                    ?slimcv::variation_of_information_compatible(table,result,{Log2Provider::batch,&provider},workers)
                    :slimcv::variation_of_information(table,result,workers);
        }
        if(!accepted)return nb::none();
        slimcv::bindings::array_t<double> out(2);std::memcpy(out.mutable_data(),result.values.data(),2*sizeof(double));
        return out;
    },nb::arg("data").noconvert(),nb::arg("indices").noconvert(),nb::arg("indptr").noconvert(),
      nb::arg("rows"),nb::arg("columns"),nb::arg("workers")=0,
      nb::arg("log2_provider")=nb::none(),nb::arg("matmul_provider")=nb::none());
}
