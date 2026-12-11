#include "reduce.hpp"
#include <cmath>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace adc014 {
namespace {
std::size_t packed_bytes(std::size_t length) { return (length + 7) / 8; }

void check_masked(const MaskedView& view) {
    if (view.mask_bytes.size() != packed_bytes(view.data.size()))
        throw std::invalid_argument("mask size does not match view length");
}

inline bool bit_on(std::span<const std::uint8_t> mask, std::size_t i) {
    return (mask[i >> 3] >> (i & 7u)) & 1u;
}
}  // namespace

double masked_reference(const MaskedView& view) {
    check_masked(view);
    double sum = 0.0;
    const std::size_t n = view.data.size();
    for (std::size_t i = 0; i < n; ++i) {
        // Invalid lanes are never dereferenced: their value is irrelevant even
        // when it is non-finite or backed by an unreadable page.
        if (bit_on(view.mask_bytes, i)) sum += view.data[i];
    }
    return sum;
}

long masked_first_nonfinite(const MaskedView& view) {
    check_masked(view);
    const std::size_t n = view.data.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (!bit_on(view.mask_bytes, i)) continue;
        if (!std::isfinite(view.data[i]))
            return static_cast<long>(i);  // original-view index, not rank
    }
    return -1;
}

double masked_reduce(const MaskedView& view) {
    check_masked(view);
    const std::size_t n = view.data.size();
    const float* data = view.data.data();
    const auto mask = view.mask_bytes;
    double sum = 0.0;
    std::size_t i = 0;
#if defined(__aarch64__)
    float64x2_t low = vdupq_n_f64(0.0);
    float64x2_t high = vdupq_n_f64(0.0);
    for (; i + 4 <= n; i += 4) {
        // Groups start at 4-aligned indices, so the four bits always live in
        // one mask byte (offset within the byte is 0 or 4).
        const std::uint8_t nibble =
            (mask[i >> 3] >> (i & 7u)) & 0x0Fu;
        if (nibble == 0x0Fu) {
            // All four lanes valid: a continuous load stays inside the view.
            const float32x4_t values = vld1q_f32(data + i);
            low = vaddq_f64(low, vcvt_f64_f32(vget_low_f32(values)));
            high = vaddq_f64(high, vcvt_f64_f32(vget_high_f32(values)));
        } else {
            // At least one invalid lane: load valid lanes individually so an
            // invalid position is never read, even directly before a guard
            // page. Invalid lanes stay at the +0.0 initial value, so adding
            // them cannot raise a floating-point exception or pollute NaNs.
            float32x4_t lanes = vdupq_n_f32(0.0f);
            if (nibble & 0x1u) lanes = vld1q_lane_f32(data + i, lanes, 0);
            if (nibble & 0x2u) lanes = vld1q_lane_f32(data + i + 1, lanes, 1);
            if (nibble & 0x4u) lanes = vld1q_lane_f32(data + i + 2, lanes, 2);
            if (nibble & 0x8u) lanes = vld1q_lane_f32(data + i + 3, lanes, 3);
            low = vaddq_f64(low, vcvt_f64_f32(vget_low_f32(lanes)));
            high = vaddq_f64(high, vcvt_f64_f32(vget_high_f32(lanes)));
        }
    }
    sum += vgetq_lane_f64(low, 0) + vgetq_lane_f64(low, 1) +
           vgetq_lane_f64(high, 0) + vgetq_lane_f64(high, 1);
#endif
    // Scalar tail (and the whole reduction on non-AArch64 builds): valid
    // elements only, in original order, matching masked_reference.
    for (; i < n; ++i) {
        if (bit_on(mask, i)) sum += data[i];
    }
    return sum;
}

std::vector<double> reduce_many_masked(std::span<const float> data,
                                       std::span<const MaskedTask> views) {
    std::vector<double> output;
    output.reserve(views.size());
    for (const auto& view : views) {
        if (view.begin > data.size() || view.length > data.size() - view.begin)
            throw std::out_of_range("view exceeds input");
        if (view.mask_bytes.size() != packed_bytes(view.length))
            throw std::invalid_argument("mask size does not match view length");
        const MaskedView local{data.subspan(view.begin, view.length),
                               view.mask_bytes};
        output.push_back(masked_reduce(local));
    }
    return output;
}
}  // namespace adc014
