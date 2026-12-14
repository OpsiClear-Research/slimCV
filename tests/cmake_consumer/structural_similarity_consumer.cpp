#include "slimcv/structural_similarity.hpp"
#include "slimcv/image.hpp"
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class T>
void score_matches(slimcv::PixelType dtype, double expected, double tolerance) {
    constexpr std::size_t rows = 3, cols = 3;
    std::vector<T> left(rows * cols), right(rows * cols);
    for (int i = 0; i < 9; ++i) {
        left[i] = T((i * 19 % 127 - 63) / 128.0);
        right[i] = T((i * 29 % 151 - 75) / 152.0);
    }
    double score = 42;
    require(std::feclearexcept(FE_ALL_EXCEPT) == 0 && std::feraiseexcept(FE_INVALID) == 0,
            "cannot prime floating status");
    const int initial_flags = std::fetestexcept(FE_ALL_EXCEPT);
    const auto valid = slimcv::structural_similarity_score(left.data(), right.data(), dtype,
                                                              rows, cols, 3, 0.5, true, score);
    const int final_flags = std::fetestexcept(FE_ALL_EXCEPT);
    require(std::feclearexcept(FE_ALL_EXCEPT) == 0, "cannot clear floating status");
    require(valid, "declined valid score");
    require(initial_flags == final_flags, "valid score changed caller floating status");
    require(std::abs(score - expected) <= tolerance, "score differs from original reference");
    require(slimcv::structural_similarity_score(left.data(), left.data(), dtype,
                                                    rows, cols, 3, 0.5, false, score)
            && score == 1, "equal aliased inputs must score one");
    for (std::size_t rank : {1u, 3u, 4u}) {
        const std::vector<std::size_t> shape(rank, 3);
        std::size_t volume = 1;
        for (auto length : shape) volume *= length;
        std::vector<T> impulse(volume), zero(volume);
        impulse[0] = T(0.5);
        const double mean = 0.5 / volume, variance = 0.25 / volume;
        const double reference = 0.0001 * 0.0009 / ((mean * mean + 0.0001) * (variance + 0.0009));
        require(slimcv::structural_similarity_score(impulse.data(), zero.data(), dtype, shape,
                                                    3, 1.0, true, score)
                && std::abs(score - reference) <= tolerance, "wrong full-window sample covariance");
    }
    score = 42;
    require(std::fesetround(FE_DOWNWARD) == 0, "cannot set downward rounding");
    const auto accepted = slimcv::structural_similarity_score(left.data(), right.data(), dtype,
                                                                 rows, cols, 3, 0.5, true, score);
    const bool preserved_rounding = std::fegetround() == FE_DOWNWARD;
    require(std::fesetround(FE_TONEAREST) == 0, "cannot restore nearest rounding");
    require(!accepted && score == 42 && preserved_rounding, "unsupported rounding modified outputs");
    right[0] = T(1e-12);
    require(!slimcv::structural_similarity_score(left.data(), right.data(), dtype,
                                                     rows, cols, 3, 0.5, true, score)
            && score == 42, "out-of-domain result must remain unchanged");
}

} // namespace

int main(int argc, char** argv) try {
    require(argc == 3, "provide original float32 and float64 scores as hexadecimal arguments");
    require(slimcv::get_num_threads() == 1, "expected default worker count to be one");
    score_matches<float>(slimcv::PixelType::float32, std::stod(argv[1]), 2e-7);
    score_matches<double>(slimcv::PixelType::float64, std::stod(argv[2]), 1e-13);
    std::cout << "SSIM SDK oracle checks passed\n";
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
}
