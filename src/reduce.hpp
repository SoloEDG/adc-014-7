#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adc014 {
struct ParallelResult {
    double sum;
    std::vector<std::size_t> completion_order;
};
struct ViewTask { std::size_t begin; std::size_t length; };
// Packed validity-bit view over a float span. Bit i of mask_bytes[i/8] (LSB
// first) selects data[i]; cleared bits are invalid and must never be loaded.
struct MaskedView {
    std::span<const float> data;
    std::span<const std::uint8_t> mask_bytes;
};
// One masked view in a batch, located on a shared underlying array.
struct MaskedTask {
    std::size_t begin;
    std::size_t length;
    // mask_bytes.size() == (length + 7) / 8, bits local to the view.
    std::span<const std::uint8_t> mask_bytes;
};
using Reducer = double (*)(std::span<const float>);
std::vector<float> workload(std::size_t count);
double reference(std::span<const float> data);
double scalar_tail(std::span<const float> data);
double masked_tail(std::span<const float> data);
double segmented_tail(std::span<const float> data);
double vector_prefix(std::span<const float> data, std::size_t& consumed);
void guard_check();
ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends);
// Deterministic timing fixture for the numerical-order regression test.
ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us);
std::vector<double> window_reference(std::span<const float> data,
                                     std::size_t width, std::size_t stride);
std::vector<double> reduce_many(std::span<const float> data,
                                std::span<const ViewTask> views);
// Scalar reference that reads only valid elements, in view order. It never
// touches invalid lanes, so non-finite garbage at invalid positions has no
// effect on the result or on floating-point exception flags.
double masked_reference(const MaskedView& view);
// Vectorised masked reduction. Fully-valid groups use continuous loads; every
// group containing an invalid lane falls back to per-lane loads of valid
// lanes only, so guard-page-adjacent invalid positions are never read.
// The accumulation order matches masked_reference exactly.
double masked_reduce(const MaskedView& view);
// Returns the original-view index of the first valid element that is not
// finite, or -1 when every valid element is finite. Invalid positions are
// never read and therefore cannot be reported.
long masked_first_nonfinite(const MaskedView& view);
// Batch of masked views over one shared array. The extra working storage per
// call is only the returned result vector; no per-element staging buffer is
// allocated (zero scratch relative to the validity-bit view).
std::vector<double> reduce_many_masked(std::span<const float> data,
                                       std::span<const MaskedTask> views);
// Guard-page test for the masked paths.
void masked_guard_check();
}
