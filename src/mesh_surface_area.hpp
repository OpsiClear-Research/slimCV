#pragma once
#include "slimcv/colocalization.hpp"

namespace slimcv::detail {
// Private prepared input: aligned native-C float32/64, shape(F,K,3), K>=3.
// NumPy has already gathered ALL face indices. Only the first three vertices
// enter arithmetic; the caller owns and pins the complete readable allocation.
struct MeshAreaInput {
    const void* data;
    ColocType type;
    std::size_t faces,vertices_per_face;
};
// Raw typed sum BEFORE the source's final scalar /2.0 provider. The existing
// ColocProviderRequired exception means no scalar was published: replay the
// remaining NumPy primitives on the same gathered snapshot. Other exceptions
// propagate. Refuse nonfinite/subnormal arithmetic and raised NumPy FP flags;
// restore each participating thread's complete floating environment.
ColocScalar mesh_surface_area(const MeshAreaInput&,ColocReductionPlan,int workers);

// Vertices are native contiguous triples. The index view may be strided;
// its caller pins and validates the entire readable allocation. All K indices
// are checked, even though only the first three participate in the norm.
struct IndexedMeshAreaInput {
    const void* vertices;
    const void* indices;
    ColocType type;
    std::size_t vertex_count, faces, vertices_per_face, index_bytes;
    std::ptrdiff_t face_stride, index_stride; // bytes
    bool signed_indices, swapped_indices;
};
ColocScalar mesh_surface_area_indexed(const IndexedMeshAreaInput&, ColocReductionPlan, int workers);
}

namespace slimcv::simd {
// Consume a packet prefix; stride is elements between gathered faces.
std::size_t mesh_face_norms(const void*,ColocType,std::size_t count,
    std::size_t stride,void* output,bool& accepted);
}
