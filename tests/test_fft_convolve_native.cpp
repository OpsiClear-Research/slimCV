#include "slimcv/fft.hpp"
#include "slimcv/convolve.hpp"
#include <cassert>
#include <cmath>
#include <complex>
#include <vector>

int main() {
    // 1. Verify next_fast_len
    assert(slimcv::next_fast_len(17, true) == 18);
    assert(slimcv::next_fast_len(13, false) >= 13);

    // 2. Verify DCT / IDCT round-trip across types 1-4 and norms
    std::vector<double> x{1.0, -2.5, 3.25, 0.5, -1.75, 4.0};
    std::vector<double> y(x.size()), z(x.size());
    std::vector<std::size_t> shape{2, 3};
    for (int type = 1; type <= 4; ++type) {
        for (auto norm : {slimcv::DctNorm::backward, slimcv::DctNorm::ortho, slimcv::DctNorm::forward}) {
            slimcv::dctn_into(x.data(), y.data(), shape, {}, type, norm);
            slimcv::idctn_into(y.data(), z.data(), shape, {}, type, norm);
            for (std::size_t i = 0; i < x.size(); ++i) {
                assert(std::abs(x[i] - z[i]) < 1e-12);
            }
            slimcv::dstn_into(x.data(), y.data(), shape, {}, type, norm);
            slimcv::idstn_into(y.data(), z.data(), shape, {}, type, norm);
            for (std::size_t i = 0; i < x.size(); ++i) {
                assert(std::abs(x[i] - z[i]) < 1e-12);
            }
        }
    }

    // 3. Verify Parseval energy for ortho fftn / ifftn
    std::vector<std::complex<double>> cx(x.size()), cy(x.size()), cz(x.size());
    double energy_in = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        cx[i] = {x[i], 0.5 * double(i)};
        energy_in += std::norm(cx[i]);
    }
    slimcv::fftn_into(cx.data(), cy.data(), shape, {}, true, false);
    double energy_out = 0.0;
    for (const auto& v : cy) energy_out += std::norm(v);
    assert(std::abs(energy_in - energy_out) < 1e-11);
    slimcv::ifftn_into(cy.data(), cz.data(), shape, {}, true, false);
    for (std::size_t i = 0; i < x.size(); ++i) {
        assert(std::abs(cx[i] - cz[i]) < 1e-12);
    }

    // 4. Verify fftconvolve vs oaconvolve vs spatial convolve
    std::vector<double> img(64 * 48);
    for (std::size_t i = 0; i < img.size(); ++i) img[i] = std::sin(0.1 * double(i));
    std::vector<double> kern(5 * 5, 1.0 / 25.0);
    std::vector<std::size_t> s1{64, 48}, s2{5, 5};
    std::vector<double> out_fft(64 * 48), out_oa(64 * 48), out_sp(64 * 48);
    slimcv::fftconvolve_into(img.data(), s1, kern.data(), s2, out_fft.data(), slimcv::ConvolveMode::same);
    slimcv::oaconvolve_into(img.data(), s1, kern.data(), s2, out_oa.data(), slimcv::ConvolveMode::same);
    slimcv::convolve_into(img.data(), s1, kern.data(), s2, out_sp.data(), slimcv::ConvolveBorder::constant, 0.0);
    for (std::size_t i = 0; i < out_fft.size(); ++i) {
        assert(std::abs(out_fft[i] - out_oa[i]) < 1e-11);
        assert(std::abs(out_fft[i] - out_sp[i]) < 1e-11);
    }
    return 0;
}
