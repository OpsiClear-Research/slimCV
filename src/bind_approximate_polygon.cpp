#include <slimcv/approximate_polygon.hpp>
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;
namespace {
using Coordinates = slimcv::bindings::array_t<double, slimcv::bindings::array::c_style>;
using Mask = slimcv::bindings::array_t<bool, slimcv::bindings::array::c_style>;

slimcv::detail::ApproximatePolygonTrig scalar_trig(void* context, double dr, double dc) {
    nb::gil_scoped_acquire acquire;
    const auto values = nb::cast<nb::tuple>((*static_cast<const nb::callable*>(context))(dr, dc));
    if (values.size() != 2) throw nb::value_error("polygon trig provider requires two scalars");
    return {nb::cast<double>(values[0]), nb::cast<double>(values[1])};
}
}

void bind_approximate_polygon(nb::module_& module) {
    module.def("approximate_polygon_apply", [](const slimcv::bindings::array& coordinates, double tolerance,
               slimcv::bindings::array keep, slimcv::bindings::array distances, int workers, nb::callable trig) {
        if (workers < 1 || workers > 1024)
            throw nb::value_error("polygon worker snapshot outside [1,1024]");
        if (!Coordinates::check_(coordinates) || coordinates.ndim() != 2
                || coordinates.shape(1) != 2 || coordinates.shape(0) < 1
                || reinterpret_cast<std::uintptr_t>(coordinates.data()) % alignof(double)
                || !Mask::check_(keep) || keep.ndim() != 1
                || keep.size() != coordinates.shape(0) || !keep.writeable() || !keep.owndata()
                || !Coordinates::check_(distances) || distances.ndim() != 1
                || distances.size() != coordinates.shape(0) || !distances.writeable()
                || !distances.owndata()
                || reinterpret_cast<std::uintptr_t>(distances.data()) % alignof(double)) return false;
        slimcv::bindings::check_array_storage(coordinates);
        slimcv::bindings::check_array_storage(keep);
        slimcv::bindings::check_array_storage(distances);
        const auto overlaps = [](const slimcv::bindings::array& a, const slimcv::bindings::array& b) {
            const auto first = reinterpret_cast<std::uintptr_t>(a.data());
            const auto second = reinterpret_cast<std::uintptr_t>(b.data());
            return first < second + b.nbytes() && second < first + a.nbytes();
        };
        if (overlaps(coordinates, keep) || overlaps(coordinates, distances)
                || overlaps(keep, distances)) return false;
        const auto count=std::size_t(coordinates.shape(0));
        std::vector<double> points(2*count),scratch(count);
        std::vector<std::uint8_t> mask(count);
        std::memcpy(points.data(),coordinates.data(),points.size()*sizeof(double));
        std::memcpy(mask.data(),keep.data(),mask.size());
        std::memcpy(scratch.data(),distances.data(),scratch.size()*sizeof(double));
        const slimcv::detail::ApproximatePolygonInput input{points.data(),count,2,1};
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=slimcv::detail::approximate_polygon_select(
                input,tolerance,mask.data(),scratch.data(),workers,scalar_trig,&trig);
        }
        if(!Mask::check_(keep) || keep.ndim()!=1 || std::size_t(keep.size())!=count
                || !keep.writeable() || !keep.owndata() || !Coordinates::check_(distances)
                || distances.ndim()!=1 || std::size_t(distances.size())!=count
                || !distances.writeable() || !distances.owndata())
            throw nb::value_error("polygon output layout changed during trig callback");
        slimcv::bindings::check_array_storage(keep);
        slimcv::bindings::check_array_storage(distances);
        if(overlaps(keep,distances))throw nb::value_error("polygon outputs overlap after trig callback");
        std::memcpy(keep.mutable_data(),mask.data(),mask.size());
        std::memcpy(distances.mutable_data(),scratch.data(),scratch.size()*sizeof(double));
        return accepted;
    }, nb::arg("coordinates").noconvert(), nb::arg("tolerance"),
       nb::arg("keep").noconvert(), nb::arg("distances").noconvert(),
       nb::arg("workers"), nb::arg("trig"));
}
