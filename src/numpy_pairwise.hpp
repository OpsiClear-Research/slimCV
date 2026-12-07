#pragma once

#include <cstddef>

namespace slimcv::detail {

// Association adapted from NumPy v1.24.4 and v2.5.4 loops_utils.h.src;
// NumPy's BSD notice is retained in third_party/numpy-LICENSE.txt.
// PW_BLOCKSIZE=128. Do not reassociate or contract.
template <class Acc, class Read>
inline Acc pairwise_sum_impl(std::size_t begin, std::size_t count, Read& read) {
    if (count < 8) {
        Acc sum = Acc(-0.0);
        for (std::size_t i = 0; i < count; ++i)
            sum = Acc(sum + read(begin + i));
        return sum;
    }
    if (count <= 128) {
        Acc r[8];
        for (std::size_t j = 0; j < 8; ++j)
            r[j] = read(begin + j);

        std::size_t i = 8;
        for (; i < count - count % 8; i += 8)
            for (std::size_t j = 0; j < 8; ++j)
                r[j] = Acc(r[j] + read(begin + i + j));

        Acc sum = Acc(Acc(Acc(r[0] + r[1]) + Acc(r[2] + r[3])) +
                      Acc(Acc(r[4] + r[5]) + Acc(r[6] + r[7])));
        for (std::size_t j = 0; j < count % 8; ++j)
            sum = Acc(sum + read(begin + i + j));
        return sum;
    }

    const auto half = (count / 2) & ~std::size_t(7);
    const Acc lhs = pairwise_sum_impl<Acc>(begin, half, read);
    const Acc rhs = pairwise_sum_impl<Acc>(begin + half, count - half, read);
    return Acc(lhs + rhs);
}

template <class Acc, class Read>
inline Acc pairwise_sum(std::size_t count, Read&& read) {
    return pairwise_sum_impl<Acc>(0, count, read);
}

} // namespace slimcv::detail
