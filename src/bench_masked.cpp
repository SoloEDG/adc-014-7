#include "reduce.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
std::vector<std::uint8_t> make_mask(std::size_t length, int regime) {
    std::vector<std::uint8_t> mask((length + 7) / 8, 0);
    for (std::size_t i = 0; i < length; ++i) {
        bool valid = false;
        switch (regime) {
            case 0: valid = true; break;                          // all valid
            case 1: valid = (i & 1u) == 0; break;                 // alternating
            case 2: valid = (i % 8) == 0; break;                  // sparse
            default: valid = false; break;                        // all invalid
        }
        if (valid) mask[i >> 3] |= static_cast<std::uint8_t>(1u << (i & 7u));
    }
    return mask;
}

const char* regime_name(int regime) {
    static const char* names[] = {"all_valid", "alternating", "sparse_1_of_8",
                                  "all_invalid"};
    return names[regime];
}

template <typename Fn>
double best_ns_per_call(Fn&& fn, int outer, int repetitions,
                        const std::vector<double>& expected) {
    double best = 1e12;
    for (int run = 0; run < outer; ++run) {
        const auto start = std::chrono::steady_clock::now();
        for (int repeat = 0; repeat < repetitions; ++repeat) {
            const auto output = fn();
            if (output != expected)
                throw std::runtime_error("masked result mismatch");
        }
        const auto elapsed = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - start).count();
        if (run > 0) best = std::min(best, elapsed / repetitions);
    }
    return best;
}
}  // namespace

int main() {
    // Single-view throughput: vectorised masked path vs per-valid scalar ref.
    for (std::size_t count : {33u, 4097u, 1u << 20}) {
        const auto data = adc014::workload(count);
        const int repetitions = count < 128 ? 10000 : (count < 10000 ? 1000 : 8);
        const int outer = 9;
        for (int regime = 0; regime < 4; ++regime) {
            const auto mask = make_mask(count, regime);
            const adc014::MaskedView view{data, mask};
            const std::vector<double> expected(1, adc014::masked_reference(view));
            const auto vector_ns = best_ns_per_call(
                [&] { return std::vector<double>{adc014::masked_reduce(view)}; },
                outer, repetitions, expected);
            const auto scalar_ns = best_ns_per_call(
                [&] { return std::vector<double>{adc014::masked_reference(view)}; },
                outer, repetitions, expected);
            std::cout << "single n=" << count << " mask=" << regime_name(regime)
                      << " vector_best_ns=" << vector_ns
                      << " scalar_best_ns=" << scalar_ns
                      << " speedup=" << scalar_ns / vector_ns << "\n";
        }
    }
    // Batch throughput on 128 overlapping views with interleaved masks.
    {
        const std::size_t count = 1u << 20;
        const auto data = adc014::workload(count);
        std::vector<adc014::MaskedTask> tasks;
        std::vector<std::vector<std::uint8_t>> masks;
        for (std::size_t i = 0; i < 128; ++i) {
            const std::size_t begin = i * 4093;
            const std::size_t length = 8192;
            masks.push_back(make_mask(length, static_cast<int>(i % 3)));
            tasks.push_back({begin, length, masks.back()});
        }
        std::vector<double> expected;
        expected.reserve(tasks.size());
        for (const auto& task : tasks) {
            const adc014::MaskedView view{
                std::span<const float>(data).subspan(task.begin, task.length),
                task.mask_bytes};
            expected.push_back(adc014::masked_reference(view));
        }
        double best = 1e100;
        for (int run = 0; run < 7; ++run) {
            const auto start = std::chrono::steady_clock::now();
            const auto output = adc014::reduce_many_masked(data, tasks);
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            if (output != expected) throw std::runtime_error("batch mismatch");
            if (run > 0) best = std::min(best, elapsed);
        }
        std::cout << "batch views=" << tasks.size() << " view_length=8192"
                  << " best_ms=" << best << "\n";
    }
}
