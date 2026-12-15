#pragma once

#include <complex>
#include <cstddef>
#include <span>

namespace slimcv {

enum class DctNorm {
    backward,
    ortho,
    forward,
};

std::size_t next_fast_len(std::size_t target, bool real = false);

void fftn_into(const std::complex<float>* input, std::complex<float>* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
               bool norm_ortho = false, bool forward_norm = false);
void fftn_into(const std::complex<double>* input, std::complex<double>* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
               bool norm_ortho = false, bool forward_norm = false);

void ifftn_into(const std::complex<float>* input, std::complex<float>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                bool norm_ortho = false, bool forward_norm = false);
void ifftn_into(const std::complex<double>* input, std::complex<double>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                bool norm_ortho = false, bool forward_norm = false);

void rfftn_into(const float* input, std::complex<float>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                bool norm_ortho = false, bool forward_norm = false);
void rfftn_into(const double* input, std::complex<double>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                bool norm_ortho = false, bool forward_norm = false);

void irfftn_into(const std::complex<float>* input, float* output,
                 std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                 bool norm_ortho = false, bool forward_norm = false);
void irfftn_into(const std::complex<double>* input, double* output,
                 std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                 bool norm_ortho = false, bool forward_norm = false);

void dctn_into(const float* input, float* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
               int type = 2, DctNorm norm = DctNorm::backward);
void dctn_into(const double* input, double* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
               int type = 2, DctNorm norm = DctNorm::backward);

void idctn_into(const float* input, float* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                int type = 2, DctNorm norm = DctNorm::backward);
void idctn_into(const double* input, double* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                int type = 2, DctNorm norm = DctNorm::backward);

void dstn_into(const float* input, float* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
               int type = 2, DctNorm norm = DctNorm::backward);
void dstn_into(const double* input, double* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
               int type = 2, DctNorm norm = DctNorm::backward);

void idstn_into(const float* input, float* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                int type = 2, DctNorm norm = DctNorm::backward);
void idstn_into(const double* input, double* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes = {},
                int type = 2, DctNorm norm = DctNorm::backward);

}  // namespace slimcv
