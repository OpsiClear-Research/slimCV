#include <slimcv/slic.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition) {
    if (!condition)
        throw std::runtime_error("SLIC installed SDK contract differs");
}
}

int main() {
    using Label = std::ptrdiff_t;
    const std::array<std::size_t, 4> plane{1, 2, 4, 1};
    const std::array<std::uint8_t, 8> pixels{0, 0, 255, 255, 0, 0, 255, 255};
    std::array<Label, 8> output{};
    slimcv::SlicOptions options;
    options.n_segments = 2;
    options.max_num_iter = 3;
    require(slimcv::slic_into(pixels.data(), pixels.size(), plane, options, output.data(), output.size()));
    require(output == std::array<Label, 8>{1, 1, 2, 2, 1, 1, 2, 2});

    const std::array<float, 8> features{0, 0, .1f, .1f, 0, 0, .1f, .1f};
    require(slimcv::slic_prepared_into(features.data(), features.size(), plane, options,
                                         output.data(), output.size()));
    require(output == std::array<Label, 8>{1, 1, 2, 2, 1, 1, 2, 2});
    options.max_size_factor = .25;
    require(slimcv::slic_into(pixels.data(), pixels.size(), plane, options, output.data(), output.size()));
    require(output == std::array<Label, 8>{1, 1, 1, 1, 1, 1, 1, 1});

    const std::array<std::size_t, 4> volume{3, 3, 4, 1};
    std::array<float, 36> ramp{};
    std::array<Label, 36> labels{};
    for (std::size_t i = 0; i < ramp.size(); ++i)
        ramp[i] = static_cast<float>(i);
    options.n_segments = 4;
    options.max_size_factor = 3;
    options.compactness = .25;
    options.spacing = {1.5, .75, 1.};
    options.slic_zero = true;
    options.start_label = 0;
    require(slimcv::slic_into(ramp.data(), ramp.size(), volume, options, labels.data(), labels.size()));
    require(labels == std::array<Label, 36>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
                                            0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1,
                                            0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1});
    try {
        slimcv::slic_into(ramp.data(), ramp.size(), volume, options, labels.data(), labels.size() - 1);
        require(false);
    } catch (const std::invalid_argument&) {}

    // The dynamic shape excludes the channel count, including for signals.
    const std::vector<std::size_t> signal_shape{8};
    const std::array<std::uint8_t, 16> signal{0, 0, 0, 0, 0, 0, 0, 255,
                                              0, 255, 0, 255, 0, 255, 0, 255};
    options = {};
    options.n_segments = 2;
    options.compactness = .25;
    options.max_num_iter = 3;
    options.start_label = 0;
    require(slimcv::slic_into(signal.data(), signal.size(), signal_shape, 2, options,
                              output.data(), output.size()));
    require(output == std::array<Label, 8>{0, 0, 0, 1, 1, 1, 1, 1});
    options.spacing[0] = 8.;
    require(slimcv::slic_into(signal.data(), signal.size(), signal_shape, 2, options,
                              output.data(), output.size()));
    require(output == std::array<Label, 8>{0, 0, 0, 0, 1, 1, 1, 1});

    const std::array<std::size_t, 4> field_shape{8, 2, 2, 2};
    std::array<float, 64> field{};
    std::array<double, 128> interleaved{}, planar{};
    std::array<Label, 64> field_labels{};
    for (std::size_t i = 24; i < field.size(); ++i) {
        field[i] = 1;
        interleaved[i * 2 + 1] = 4.;
        planar[field.size() + i] = 4.;
    }
    const auto check_boundary = [&](std::size_t boundary) {
        for (std::size_t i = 0; i < field.size(); ++i)
            require(field_labels[i] == Label(i / 8 >= boundary));
    };
    options.min_size_factor = 0.;
    require(slimcv::slic_into(field.data(), field.size(), field_shape, 1, options,
                              field_labels.data(), field_labels.size()));
    check_boundary(4);
    options.spacing[0] = 1.;
    require(slimcv::slic_prepared_into(interleaved.data(), interleaved.size(), field_shape, 2,
                                       options, field_labels.data(), field_labels.size()));
    check_boundary(3);
    require(slimcv::slic_prepared_into(planar.data(), planar.size(), field_shape, 2,
                                       options, field_labels.data(), field_labels.size(), true));
    check_boundary(3);

    const auto rejects = [&](std::vector<std::size_t> shape, std::size_t channels,
                             std::size_t values, std::size_t count) {
        try {
            slimcv::slic_into(field.data(), values, shape, channels, options, field_labels.data(), count);
            require(false);
        } catch (const std::invalid_argument&) {}
    };
    rejects({8, 2, 2, 2}, 1, 63, 64);
    rejects({8, 2, 2, 2}, 1, 64, 63);
    rejects({8, 2, 2, 2}, 2, 64, 64);
    rejects({8, 2, 2, 2, 1}, 1, 64, 64);
    rejects({8, 2, 0, 2}, 1, 0, 0);
    rejects({64}, 0, 0, 64);
    rejects({1u << 20, 1u << 20}, 1, 64, 64);
}
