#include "reduce.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fenv.h>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    for (std::size_t count = 0; count <= 257; ++count) {
        auto values = adc014::workload(count + 3);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, count);
            const double expected = adc014::reference(input);
            const double tolerance = 1e-4 + 1e-5 * std::abs(expected);
            for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
                assert(std::abs(reducer(input) - expected) <= tolerance);
        }
    }
    adc014::guard_check();
    std::vector<float> overflow(12, 0);
    overflow[0] = 2e38f; overflow[4] = 2e38f; overflow[8] = -2e38f;
    std::vector<float> cancellation(12, 0);
    cancellation[0] = 1e8f; cancellation[4] = 1; cancellation[8] = -1e8f;
    for (const auto& values : {overflow, cancellation}) {
        const double expected = adc014::reference(values);
        for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
            assert(std::abs(reducer(values) - expected) <= 1e-4 + 1e-5 * std::abs(expected));
    }
    const std::vector<float> unstable{2e38f, -2e38f, 1.0f};
    const std::vector<std::size_t> ends{1, 2, 3};
    const std::vector<int> ordered_delays{0, 50000, 100000};
    const std::vector<int> reordered_delays{0, 100000, 50000};
    const auto ordered = adc014::parallel_test_schedule(unstable, ends, ordered_delays);
    const auto reordered = adc014::parallel_test_schedule(unstable, ends, reordered_delays);
    assert((ordered.completion_order == std::vector<std::size_t>{0, 1, 2}));
    assert((reordered.completion_order == std::vector<std::size_t>{0, 2, 1}));
    assert(ordered.sum == 1.0 && reordered.sum == 0.0);
    const auto windows = adc014::window_reference(unstable, 2, 1);
    assert(windows.size() == 3);
    assert(windows[0] == adc014::reference(std::span<const float>(unstable).subspan(0, 2)));
    assert(windows[1] == adc014::reference(std::span<const float>(unstable).subspan(1, 2)));
    assert(windows[2] == 1.0);
    const std::vector<adc014::ViewTask> views{{0, 2}, {1, 2}, {3, 0}};
    const auto batch_values = adc014::reduce_many(unstable, views);
    assert(batch_values.size() == 3);
    assert(batch_values[0] == windows[0] && batch_values[1] == windows[1]);
    assert(batch_values[2] == 0.0);
    bool rejected = false;
    try { adc014::parallel_test_schedule(unstable, std::vector<std::size_t>{2, 2},
                                     std::vector<int>{0, 0}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    // ---- validity-masked reduction -------------------------------------
    auto make_mask = [](std::size_t length, auto&& predicate) {
        std::vector<std::uint8_t> mask((length + 7) / 8, 0);
        for (std::size_t i = 0; i < length; ++i)
            if (predicate(i))
                mask[i >> 3] |= static_cast<std::uint8_t>(1u << (i & 7u));
        return mask;
    };
    auto scalar_valid_sum = [](std::span<const float> values,
                               std::span<const std::uint8_t> mask) {
        double sum = 0;
        for (std::size_t i = 0; i < values.size(); ++i)
            if ((mask[i >> 3] >> (i & 7u)) & 1u) sum += values[i];
        return sum;
    };
    // Length/alignment matrix against the independent scalar reference.
    for (std::size_t count = 0; count <= 257; ++count) {
        auto values = adc014::workload(count + 3);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, count);
            // Empty mask, all-valid mask, and several interleaved patterns.
            const std::vector<std::uint8_t> empty((count + 7) / 8, 0);
            const auto all = make_mask(count, [](std::size_t) { return true; });
            const auto odd = make_mask(count, [](std::size_t i) { return i & 1u; });
            const auto mod3 = make_mask(count, [](std::size_t i) { return i % 3 != 0; });
            const auto head = make_mask(count, [&](std::size_t i) { return i < count / 2; });
            const auto tail = make_mask(count, [&](std::size_t i) { return i >= count / 2; });
            for (const auto* mask : {&empty, &all, &odd, &mod3, &head, &tail}) {
                const adc014::MaskedView view{input, *mask};
                const double expected = adc014::masked_reference(view);
                assert(expected == scalar_valid_sum(input, *mask));
                const double got = adc014::masked_reduce(view);
                const double tolerance = 1e-4 + 1e-5 * std::abs(expected);
                assert(std::abs(got - expected) <= tolerance);
                assert(adc014::masked_first_nonfinite(view) == -1);
            }
        }
    }
    // Non-finite values on invalid lanes must not affect anything, including
    // floating-point exception flags; valid non-finite lanes must be reported
    // by their original-view index, not by their rank among valid elements.
    // On AArch64 the default FPCR makes quiet-NaN arithmetic non-trapping, so
    // a signaling NaN is used to exercise an actually raised FE_INVALID.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        std::uint32_t snan_bits = 0x7f800001u;  // signaling NaN bit pattern
        float snan;
        __builtin_memcpy(&snan, &snan_bits, sizeof(snan));
        std::vector<float> poisoned(20, 1.0f);
        poisoned[0] = qnan;   // invalid
        poisoned[3] = inf;    // invalid
        poisoned[7] = snan;   // invalid, inside the first vector group
        poisoned[12] = qnan;  // invalid, near the tail
        poisoned[19] = inf;   // invalid, last lane of the view
        const auto clean_mask =
            make_mask(poisoned.size(), [](std::size_t i) {
                return i != 0 && i != 3 && i != 7 && i != 12 && i != 19;
            });
        const adc014::MaskedView clean{poisoned, clean_mask};
        std::feclearexcept(FE_ALL_EXCEPT);
        const double clean_sum = adc014::masked_reduce(clean);
        assert(std::fetestexcept(FE_INVALID) == 0);
        assert(clean_sum == adc014::masked_reference(clean));
        assert(adc014::masked_first_nonfinite(clean) == -1);

        // Make lane 11 the first *valid* non-finite position. Three invalid
        // lanes precede it, so the naive compacted rank would be 8, not 11.
        poisoned[11] = snan;
        const adc014::MaskedView dirty{poisoned, clean_mask};
        assert(adc014::masked_first_nonfinite(dirty) == 11);
        assert(std::isnan(adc014::masked_reduce(dirty)));
        // The vector path and the per-valid-element scalar reference must raise
        // the same exception status for the same valid element.
        std::feclearexcept(FE_ALL_EXCEPT);
        volatile double sink = adc014::masked_reduce(dirty);
        const int vector_flag = std::fetestexcept(FE_INVALID);
        std::feclearexcept(FE_ALL_EXCEPT);
        sink = adc014::masked_reference(dirty);
        const int scalar_flag = std::fetestexcept(FE_INVALID);
        assert(vector_flag == scalar_flag);
        (void)sink;

        // A second valid infinity behind the NaN is reported only when the
        // earlier offending lane is invalidated.
        poisoned[15] = inf;
        assert(adc014::masked_first_nonfinite(dirty) == 11);
        auto mask2 = clean_mask;
        mask2[11 >> 3] &= static_cast<std::uint8_t>(~(1u << (11 & 7u)));
        const adc014::MaskedView view2{poisoned, mask2};
        assert(adc014::masked_first_nonfinite(view2) == 15);
        // With lane 11 invalidated, the SNaN there cannot raise either; the
        // remaining +inf at valid lane 15 only propagates without trapping.
        std::feclearexcept(FE_ALL_EXCEPT);
        const double ref2 = adc014::masked_reference(view2);
        assert(std::isinf(ref2));
        assert(std::fetestexcept(FE_INVALID) == 0);
        std::feclearexcept(FE_ALL_EXCEPT);
        assert(adc014::masked_reduce(view2) == ref2);
        assert(std::fetestexcept(FE_INVALID) == 0);
    }
    // Adjacent and overlapping masked views over one shared array, including a
    // zero-length view and batch masks stored in separate byte buffers.
    {
        const std::size_t n = 97;
        auto values = adc014::workload(n);
        struct PlainTask { std::size_t begin; std::size_t length; };
        const std::vector<PlainTask> tasks{{0, 32}, {32, 32}, {64, 33}, {10, 0}};
        std::vector<std::vector<std::uint8_t>> masks;
        for (const auto& task : tasks)
            masks.push_back(make_mask(task.length,
                                      [](std::size_t i) { return (i % 2) == 0; }));
        std::vector<adc014::MaskedTask> spanned;
        for (std::size_t i = 0; i < tasks.size(); ++i)
            spanned.push_back({tasks[i].begin, tasks[i].length, masks[i]});
        const auto batch = adc014::reduce_many_masked(values, spanned);
        assert(batch.size() == tasks.size());
        for (std::size_t v = 0; v < tasks.size(); ++v) {
            const auto local = std::span<const float>(values).subspan(
                tasks[v].begin, tasks[v].length);
            const adc014::MaskedView view{local, masks[v]};
            const double expected = adc014::masked_reference(view);
            assert(std::abs(batch[v] - expected) <=
                   1e-4 + 1e-5 * std::abs(expected));
        }
        assert(batch[3] == 0.0);
        // Overlapping views: the second window starts inside the first.
        const auto overlap_mask_a = make_mask(40, [](std::size_t) { return true; });
        const auto overlap_mask = make_mask(40, [](std::size_t i) { return i % 4 < 2; });
        const adc014::MaskedTask overlap_a{0, 40, overlap_mask_a};
        const adc014::MaskedTask overlap_b{17, 40, overlap_mask};
        const auto overlap = adc014::reduce_many_masked(
            values, std::vector<adc014::MaskedTask>{overlap_a, overlap_b});
        const adc014::MaskedView ref_b{
            std::span<const float>(values).subspan(17, 40), overlap_mask};
        assert(std::abs(overlap[1] - adc014::masked_reference(ref_b)) < 1e-9);
        // Malformed inputs are rejected instead of reading out of bounds.
        bool bad = false;
        try {
            adc014::MaskedTask bad_task{n, 1, masks[0]};
            adc014::reduce_many_masked(values,
                                       std::vector<adc014::MaskedTask>{bad_task});
        } catch (const std::out_of_range&) { bad = true; }
        assert(bad);
        bad = false;
        try {
            const std::vector<std::uint8_t> short_mask(1, 0);
            adc014::MaskedView bad_view{std::span<const float>(values).subspan(0, 16),
                                        short_mask};
            adc014::masked_reduce(bad_view);
        } catch (const std::invalid_argument&) { bad = true; }
        assert(bad);
    }
    adc014::masked_guard_check();
    std::cout << "length/alignment matrix and guard-page checks passed\n";
}
