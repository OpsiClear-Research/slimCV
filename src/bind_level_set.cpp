#include "level_set.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace {
struct Grid {
    std::vector<Py_ssize_t> shape;
    std::vector<std::size_t> dimensions;
    std::size_t count=1;
    explicit Grid(const nb::tuple& supplied) {
        for(const auto value:supplied) {
            const auto size=nb::cast<Py_ssize_t>(value);
            if(size<0)throw nb::value_error("negative dimensions are not allowed");
            shape.push_back(size);dimensions.push_back(std::size_t(size));
        }
        for(const auto size:dimensions)if(!size){count=0;break;}
        if(count)for(const auto size:dimensions) {
            if(size>std::size_t(std::numeric_limits<Py_ssize_t>::max())/count)
                throw std::overflow_error("level-set shape exceeds addressable storage");
            count*=size;
        }
    }
    slimcv::detail::LevelSetShape view()const{return {dimensions.data(),dimensions.size(),count};}
    slimcv::bindings::array_t<std::int8_t> allocate()const {
        if(!count)return slimcv::bindings::array_t<std::int8_t>(shape,std::vector<Py_ssize_t>(shape.size(),0));
        return slimcv::bindings::array_t<std::int8_t>(shape);
    }
};
nb::object result(slimcv::bindings::array_t<std::int8_t>& output,bool scalar) {
    if(scalar)return output.attr("__getitem__")(nb::tuple());
    return output;
}
void workers_valid(int workers) {
    if(workers<1 || workers>1024)throw nb::value_error("level-set worker snapshot outside [1,1024]");
}
}

void bind_level_set(nb::module_& module) {
    module.def("level_set_checkerboard",[](const nb::tuple& shape,std::int64_t square_size,int workers)->nb::object {
        workers_valid(workers);Grid grid(shape);
        if(!square_size)throw nb::value_error("native checkerboard requires nonzero square size");
        auto output=grid.allocate();auto* destination=output.mutable_data();
        {
            nb::gil_scoped_release release;
            slimcv::detail::checkerboard_level_set_into(grid.view(),square_size,destination,workers);
        }
        return result(output,grid.shape.empty());
    },nb::arg("shape").noconvert(),nb::arg("square_size"),nb::arg("workers"));
    module.def("level_set_disk",[](const nb::tuple& shape,const nb::tuple& center,double radius,int workers)->nb::object {
        workers_valid(workers);Grid grid(shape);
        if(center.size()!=1 && center.size()!=grid.dimensions.size())
            throw nb::value_error("native disk requires one center coordinate per axis or one broadcast coordinate");
        std::vector<std::int64_t> coordinates(grid.dimensions.size());
        for(std::size_t axis=0;axis<coordinates.size();++axis)
            coordinates[axis]=nb::cast<std::int64_t>(center[center.size()==1?0:axis]);
        if(!slimcv::detail::disk_level_set_geometry_admissible(grid.view(),coordinates.data(),radius))return nb::none();
        auto output=grid.allocate();auto* destination=output.mutable_data();bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=slimcv::detail::disk_level_set_into(grid.view(),coordinates.data(),radius,destination,workers);
        }
        if(!accepted)return nb::none();
        return result(output,grid.shape.empty());
    },nb::arg("shape").noconvert(),nb::arg("center").noconvert(),nb::arg("radius"),nb::arg("workers"));
}
