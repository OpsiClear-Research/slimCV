#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
void bind_gabor(nanobind::module_&);
void bind_symmetric_eigen(nanobind::module_&);
void bind_structure_tensor(nanobind::module_&);
void bind_corner_response(nanobind::module_&);
void bind_kitchen(nanobind::module_&);
void bind_hessian(nanobind::module_&);
void bind_shape_index(nanobind::module_&);
void bind_hessian_det(nanobind::module_&);
void bind_sato(nanobind::module_&);
void bind_frangi(nanobind::module_&);
void bind_meijering(nanobind::module_&);
void bind_resample(nanobind::module_&);

// Keep new binding groups in their own translation units. Adding a kernel
// does not require recompiling the original, large binding implementation.
void bind_extra(nanobind::module_& module) {
    bind_gabor(module);
    bind_symmetric_eigen(module);
    bind_structure_tensor(module);
    bind_corner_response(module);
    bind_kitchen(module);
    bind_hessian(module);
    bind_shape_index(module);
    bind_hessian_det(module);
    bind_sato(module);
    bind_frangi(module);
    bind_meijering(module);
    bind_resample(module);
}
