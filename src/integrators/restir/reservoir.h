#pragma once

#include <mitsuba/mitsuba.h>

MTS_NAMESPACE_BEGIN

/// Weighted reservoir sampling, Bitterli et al. (2020), Algorithm 2.
/// After each update the probability of holding candidate i is w_i / sum(w).
/// A reservoir with zero total weight has no selected sample.
template <typename T> struct Reservoir {
    T sample{};
    Float weightSum = 0;
    int count = 0;

    void update(const T &candidate, Float weight, Float u) {
        ++count;
        weightSum += weight;
        if (u * weightSum < weight)
            sample = candidate;
    }
};

MTS_NAMESPACE_END
