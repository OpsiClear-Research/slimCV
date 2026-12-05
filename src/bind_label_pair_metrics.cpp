#include <slimcv/label_pair_metrics.hpp>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <cstring>
namespace nb = nanobind;
namespace {
nb::object rand_scalar(const slimcv::detail::LabelPairScalar64& result) {
    auto bits=result.bits;auto dtype=slimcv::bindings::dtype::of<double>();
    auto* scalar=PyArray_Scalar(&bits,dtype.descr(),nullptr);
    if(!scalar)throw nb::python_error();
    return nb::make_tuple(nb::steal<nb::object>(scalar),result.fp_status,bits);
}
}

void bind_label_pair_metrics(nb::module_& module) {
    // Validate the source buffer before NumPy reshape/conversion may copy it.
    // The existing typed entries validate their own independently callable ABI.
    module.def("label_pair_check_storage",&slimcv::bindings::check_array_storage,
               nb::arg("array").noconvert());
    module.def("label_pair_counts",[](const slimcv::bindings::array& truth,const slimcv::bindings::array& test,
        const slimcv::bindings::array& ignored,bool normalize,int workers)->nb::object {
        // External NumPy representation/storage boundary; the SDK entry owns
        // value/count/FP validation once and then uses established invariants.
        for(const auto* value:{&truth,&test,&ignored}) {
            if(value->ndim()!=1||value->dtype().kind()!='i'||value->itemsize()!=8
               ||!slimcv::bindings::is_native_byteorder(*value)
               ||!slimcv::bindings::is_aligned_c(*value))return nb::none();
            slimcv::bindings::check_array_storage(*value);
        }
        if(truth.size()!=test.size())return nb::none();
        const slimcv::detail::LabelPairInput input{
            static_cast<const std::int64_t*>(truth.data()),static_cast<const std::int64_t*>(test.data()),
            static_cast<std::size_t>(truth.size()),static_cast<const std::int64_t*>(ignored.data()),
            static_cast<std::size_t>(ignored.size()),normalize};
        slimcv::detail::LabelPairCsr counts;bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=slimcv::detail::label_pair_counts(input,counts,workers);
        }
        if(!accepted)return nb::none();
        slimcv::bindings::array_t<std::int64_t> indptr(static_cast<Py_ssize_t>(counts.indptr.size()));
        slimcv::bindings::array_t<std::int64_t> indices(static_cast<Py_ssize_t>(counts.indices.size()));
        slimcv::bindings::array_t<double> data(static_cast<Py_ssize_t>(counts.data.size()));
        auto* indptr_ptr=indptr.mutable_data();auto* indices_ptr=indices.mutable_data();auto* data_ptr=data.mutable_data();
        {
            nb::gil_scoped_release release;
            std::memcpy(indptr_ptr,counts.indptr.data(),counts.indptr.size()*sizeof(std::int64_t));
            std::memcpy(indices_ptr,counts.indices.data(),counts.indices.size()*sizeof(std::int64_t));
            std::memcpy(data_ptr,counts.data.data(),counts.data.size()*sizeof(double));
        }
        return nb::make_tuple(nb::make_tuple(counts.rows,counts.columns),indptr,indices,data,
                              counts.kept_samples,counts.normalization_fp_status);
    },nb::arg("truth").noconvert(),nb::arg("test").noconvert(),nb::arg("ignored").noconvert(),
      nb::arg("normalize"),nb::arg("workers")=0);
    module.def("label_pair_rand_terms",[](const slimcv::bindings::array& truth,const slimcv::bindings::array& test,
        const slimcv::bindings::array& ignored,int workers)->nb::object {
        for(const auto* value:{&truth,&test,&ignored}) {
            if(value->ndim()!=1||value->dtype().kind()!='i'||value->itemsize()!=8
               ||!slimcv::bindings::is_native_byteorder(*value)
               ||!slimcv::bindings::is_aligned_c(*value))return nb::none();
            slimcv::bindings::check_array_storage(*value);
        }
        if(truth.size()!=test.size())return nb::none();
        const slimcv::detail::LabelPairInput input{
            static_cast<const std::int64_t*>(truth.data()),static_cast<const std::int64_t*>(test.data()),
            static_cast<std::size_t>(truth.size()),static_cast<const std::int64_t*>(ignored.data()),
            static_cast<std::size_t>(ignored.size()),false};
        slimcv::detail::LabelPairRandTerms terms;bool accepted;
        {nb::gil_scoped_release release;accepted=slimcv::detail::label_pair_rand_terms(input,terms,workers);}
        if(!accepted)return nb::none();
        return nb::make_tuple(terms.joint,terms.row,terms.column);
    },nb::arg("truth").noconvert(),nb::arg("test").noconvert(),nb::arg("ignored").noconvert(),nb::arg("workers")=0);
    module.def("label_pair_rand_divide",[](double first,double second)->nb::object {
        slimcv::detail::LabelPairScalar64 result;
        if(!slimcv::detail::label_pair_rand_divide(first,second,result))return nb::none();
        return rand_scalar(result);
    });
    module.def("label_pair_rand_fscore",[](double joint,double row,double column,double alpha)->nb::object {
        slimcv::detail::LabelPairScalar64 result;
        if(!slimcv::detail::label_pair_rand_fscore({joint,row,column},alpha,result))return nb::none();
        return rand_scalar(result);
    });
    module.def("label_pair_rand_error",[](std::uint64_t bits)->nb::object {
        slimcv::detail::LabelPairScalar64 result;
        if(!slimcv::detail::label_pair_rand_error(bits,result))return nb::none();
        return rand_scalar(result);
    });
    module.def("label_pair_counts_preweighted",[](const slimcv::bindings::array& truth,const slimcv::bindings::array& test,
        const slimcv::bindings::array& weights,int workers)->nb::object {
        for(const auto* value:{&truth,&test,&weights}) {
            const bool floating=value==&weights;
            if(value->ndim()!=1||value->dtype().kind()!=(floating?'f':'i')||value->itemsize()!=8
               ||!slimcv::bindings::is_native_byteorder(*value)
               ||!slimcv::bindings::is_aligned_c(*value))return nb::none();
            slimcv::bindings::check_array_storage(*value);
        }
        if(truth.size()!=test.size()||truth.size()!=weights.size())return nb::none();
        const auto* truth_ptr=static_cast<const std::int64_t*>(truth.data());
        const auto* test_ptr=static_cast<const std::int64_t*>(test.data());
        const auto* weights_ptr=static_cast<const double*>(weights.data());
        const auto count=static_cast<std::size_t>(truth.size());
        slimcv::detail::LabelPairCsrStorage result;bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=slimcv::detail::label_pair_counts_preweighted({
                truth_ptr,test_ptr,weights_ptr,count},result,workers);
        }
        if(!accepted)return nb::none();
        slimcv::bindings::array_t<std::int64_t> indptr(static_cast<Py_ssize_t>(result.indptr.size()));
        slimcv::bindings::array_t<std::int64_t> indices(static_cast<Py_ssize_t>(result.indices.size()));
        slimcv::bindings::array_t<double> data(static_cast<Py_ssize_t>(result.data.size()));
        auto* indptr_ptr=indptr.mutable_data();auto* indices_ptr=indices.mutable_data();auto* data_ptr=data.mutable_data();
        {
            nb::gil_scoped_release release;
            std::memcpy(indptr_ptr,result.indptr.data(),result.indptr.size()*sizeof(std::int64_t));
            std::memcpy(indices_ptr,result.indices.data(),result.indices.size()*sizeof(std::int64_t));
            std::memcpy(data_ptr,result.data.data(),result.data.size()*sizeof(double));
        }
        return nb::make_tuple(nb::make_tuple(result.rows,result.columns),indptr,indices,data);
    },nb::arg("truth").noconvert(),nb::arg("test").noconvert(),nb::arg("weights").noconvert(),nb::arg("workers")=0);
}
