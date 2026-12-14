#include "slimcv/marching_cubes.hpp"

#include <cmath>
#include <vector>

int main() {
    const std::array<float, 27> volume{
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 2, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    for (bool classic : {false, true}) {
        const auto mesh = slimcv::marching_cubes(volume.data(), {3, 3, 3}, 1, 1, classic);
        if (mesh.vertices.size() != 6 || mesh.faces.size() != 8 ||
            mesh.normals.size() != 6 || mesh.values.size() != 6) return 1;
        for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
            const auto& point = mesh.vertices[i];
            if (std::abs(point[0] - 1) + std::abs(point[1] - 1) + std::abs(point[2] - 1) != 0.5 ||
                mesh.values[i] != 2) return 2;
        }
    }
    // Regression for past-the-end pointer increment when step_size=2 on 3x3x3 and wide rows.
    for (bool classic : {false, true}) {
        const auto coarse = slimcv::marching_cubes(volume.data(), {3, 3, 3}, 1, 2, classic);
        if (coarse.vertices.size() != coarse.normals.size() ||
            coarse.vertices.size() != coarse.values.size()) return 4;
    }
    std::vector<float> wide(3 * 3 * 130, 0.0f);
    wide[1 * 3 * 130 + 1 * 130 + 64] = 2.0f;
    const auto wide_mesh = slimcv::marching_cubes(wide.data(), {3, 3, 130}, 1, 2, false);
    if (wide_mesh.vertices.size() != wide_mesh.normals.size()) return 5;
    const std::array<std::uint8_t, 27> mask{};
    return slimcv::marching_cubes(volume.data(), {3, 3, 3}, 1, 1, false, mask.data()).faces.empty()
        ? 0 : 3;
}
