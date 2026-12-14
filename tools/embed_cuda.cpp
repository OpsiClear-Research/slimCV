#include "../gpu/pipeline_cuda.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: slimcv_embed_cuda <numeric SM> <output file>\n";
        return 1;
    }
    slimcv::pipeline::backend::cuda::Program program;
    const auto status = program.compile(argv[1], true);
    if (status != NVRTC_SUCCESS) {
        std::cerr << "NVRTC failed to build SlimCV for sm_" << argv[1] << ": " << nvrtcGetErrorString(status) << '\n';
        if (status == NVRTC_ERROR_INVALID_OPTION)
            std::cerr << "Set SLIMCV_CUDA_ARCH to an SM supported by this CUDA toolkit or leave it empty.\n";
        std::size_t size;
        if (program.handle && nvrtcGetProgramLogSize(program.handle, &size) == NVRTC_SUCCESS && size > 1) {
            std::string log(size, '\0');
            if (nvrtcGetProgramLog(program.handle, log.data()) == NVRTC_SUCCESS) std::cerr << log.c_str();
        }
        return 1;
    }

    // Numeric initializers avoid compiler limits on long string literals.
    std::ofstream out(argv[2], std::ios::binary);
    const auto* bytes = reinterpret_cast<const unsigned char*>(program.image.get());
    for (std::size_t i = 0; i < program.bytes; ++i) {
        out << unsigned(bytes[i]) << ',';
        if (i%32 == 31) out << '\n';
    }
    out << '\n';
    out.close();
    if (!out) {
        std::cerr << "Cannot write SlimCV CUDA image to " << argv[2] << '\n';
        return 1;
    }
}
