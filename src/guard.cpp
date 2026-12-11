#include "reduce.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace adc014 {
void guard_check() {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("page size unavailable");
    void* memory = mmap(nullptr, static_cast<std::size_t>(page) * 2,
                        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED) throw std::runtime_error("mmap failed");
    auto* boundary = static_cast<char*>(memory) + page;
    if (mprotect(boundary, static_cast<std::size_t>(page), PROT_NONE) != 0) {
        munmap(memory, static_cast<std::size_t>(page) * 2);
        throw std::runtime_error("mprotect failed");
    }
    for (std::size_t count = 0; count <= 64; ++count) {
        auto* start = reinterpret_cast<float*>(boundary) - count;
        for (std::size_t i = 0; i < count; ++i) start[i] = static_cast<float>(i % 7);
        const std::span<const float> input(start, count);
        const double expected = reference(input);
        assert(std::abs(scalar_tail(input) - expected) < 1e-4);
        assert(std::abs(masked_tail(input) - expected) < 1e-4);
        assert(std::abs(segmented_tail(input) - expected) < 1e-4);
    }
    munmap(memory, static_cast<std::size_t>(page) * 2);
}

namespace {
std::vector<std::uint8_t> tail_mask(std::size_t length, std::size_t valid_prefix) {
    std::vector<std::uint8_t> mask;
    if (length == 0) return mask;
    mask.assign((length + 7) / 8, 0);
    for (std::size_t i = 0; i < valid_prefix && i < length; ++i)
        mask[i >> 3] |= static_cast<std::uint8_t>(1u << (i & 7u));
    return mask;
}
}  // namespace

void masked_guard_check() {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("page size unavailable");
    void* memory = mmap(nullptr, static_cast<std::size_t>(page) * 2,
                        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED) throw std::runtime_error("mmap failed");
    auto* boundary = static_cast<char*>(memory) + page;
    if (mprotect(boundary, static_cast<std::size_t>(page), PROT_NONE) != 0) {
        munmap(memory, static_cast<std::size_t>(page) * 2);
        throw std::runtime_error("mprotect failed");
    }
    // A 16-float strip ending exactly at the unreadable page. Every mask
    // pattern is exercised: any load of an invalid lane would cross into the
    // PROT_NONE page and kill the process.
    constexpr std::size_t strip = 16;
    auto* start = reinterpret_cast<float*>(boundary) - strip;
    for (std::size_t i = 0; i < strip; ++i) start[i] = static_cast<float>(i % 5);
    const std::span<const float> input(start, strip);
    for (std::uint32_t pattern = 0; pattern <= 0xFFFFu; ++pattern) {
        std::vector<std::uint8_t> mask(2, 0);
        mask[0] = static_cast<std::uint8_t>(pattern & 0xFFu);
        mask[1] = static_cast<std::uint8_t>((pattern >> 8) & 0xFFu);
        const MaskedView view{input, mask};
        const double expected = masked_reference(view);
        const double got = masked_reduce(view);
        if (std::abs(got - expected) > 1e-4 + 1e-5 * std::abs(expected))
            throw std::runtime_error("masked guard reduction mismatch");
        if (masked_first_nonfinite(view) != -1)
            throw std::runtime_error("finite values reported non-finite");
    }
    // All-invalid mask abutting the guard page: nothing may be read at all.
    {
        const auto mask = tail_mask(strip, 0);
        const MaskedView view{input, mask};
        assert(masked_reduce(view) == 0.0);
        assert(masked_reference(view) == 0.0);
        assert(masked_first_nonfinite(view) == -1);
    }
    // Fully-valid tail ending at the page boundary.
    for (std::size_t count = 0; count <= strip; ++count) {
        auto* begin = reinterpret_cast<float*>(boundary) - count;
        for (std::size_t i = 0; i < count; ++i) begin[i] = static_cast<float>(i % 7);
        const std::span<const float> local(begin, count);
        const auto mask = tail_mask(count, count);
        const MaskedView view{local, mask};
        const double expected = reference(local);
        assert(std::abs(masked_reduce(view) - expected) < 1e-4);
        assert(std::abs(masked_reference(view) - expected) < 1e-4);
    }
    munmap(memory, static_cast<std::size_t>(page) * 2);
}
}
