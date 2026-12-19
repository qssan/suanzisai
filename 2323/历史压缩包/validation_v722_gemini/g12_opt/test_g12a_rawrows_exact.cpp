
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

static inline uint32_t Align32(uint32_t n) { return (n + 31U) & ~31U; }

struct SimRawRows {
    std::vector<uint8_t> ub;
    uint64_t tested = 0, compacted = 0;
    uint32_t max_ub = 0;

    void check_case(uint32_t count, uint32_t rows, uint32_t run, uint32_t word) {
        assert(run % word == 0 && (word == 2 || word == 4));
        const uint32_t row = rows * run;
        const uint32_t pitch = Align32(row);
        const uint32_t total = count * row;
        const uint32_t outBytes = count * pitch;
        const uint32_t valid = row / word;
        const uint32_t padded = pitch / word;
        const uint32_t idxBytes = Align32(count * padded * 4U);
        const uint32_t ubEnd = 256U + Align32(total) + outBytes + idxBytes;
        if (ubEnd > 188416U) return; // Host FlatPlan budget guard
        if (ubEnd > max_ub) max_ub = ubEnd;
        ub.assign(ubEnd + 64U, 0xCC);

        // Fill `out` with unique deterministic pattern per (r, b) and poison padding with 0xEE
        uint8_t* in = ub.data() + 256U;
        uint8_t* out = ub.data() + 256U + Align32(total);
        int32_t* index = reinterpret_cast<int32_t*>(ub.data() + 256U + Align32(total) + outBytes);
        std::vector<uint8_t> expected(total);
        for (uint32_t r = 0; r < count; ++r) {
            for (uint32_t b = 0; b < pitch; ++b) {
                if (b < row) {
                    uint8_t v = static_cast<uint8_t>((r * 131U + b * 17U + 7U) & 0xFFU);
                    out[r * pitch + b] = v;
                    expected[r * row + b] = v;
                } else {
                    out[r * pitch + b] = 0xEE;
                }
            }
        }

        ++tested;
        if (row != pitch) {
            const uint32_t low = valid & (0U - valid);
            const uint32_t group = (valid & 7U) ? (8U / low) : 1U;
            const uint32_t unit = group * valid;
            if (count >= 16U && count >= group && unit <= 640U && unit <= count * 8U) {
                ++compacted;
                assert((unit * 4U) % 32U == 0U); // strict 32B UB alignment for RawRepeat & tail AddsImpl
                assert(unit <= count * padded);
                uint32_t at = 0;
                for (uint32_t g = 0; g < group; ++g) {
                    const uint32_t base = g * pitch;
                    for (uint32_t w = 0; w < valid; ++w) {
                        assert(at < count * padded);
                        index[at++] = static_cast<int32_t>(base + w * word);
                    }
                }
                assert(at == unit);
                const uint32_t copies = count / group;
                const uint32_t delta = group * pitch;
                const uint32_t totalWords = total / word;
                assert(copies >= 1U);
                // Simulate exact RawRepeat(index, unit, copies, delta)
                if (copies > 1U) {
                    uint32_t done = 1U;
                    while (done < copies) {
                        uint32_t more = (done < copies - done) ? done : (copies - done);
                        uint32_t dstOff = done * unit;
                        assert((dstOff * 4U) % 32U == 0U);
                        assert(dstOff + more * unit <= count * padded);
                        for (uint32_t k = 0; k < more * unit; ++k) {
                            index[dstOff + k] = index[k] + static_cast<int32_t>(done * delta);
                        }
                        done += more;
                    }
                }
                const uint32_t tail = totalWords - copies * unit;
                if (tail) {
                    assert(tail < unit);
                    assert(((copies * unit) * 4U) % 32U == 0U);
                    assert(copies * unit + tail <= count * padded);
                    for (uint32_t k = 0; k < tail; ++k) {
                        index[copies * unit + k] = index[k] + static_cast<int32_t>(copies * delta);
                    }
                }
                // Simulate exact RawReorderWord(in, out, index, word, total, outBytes)
                assert(total % word == 0);
                for (uint32_t k = 0; k < totalWords; ++k) {
                    int32_t off = index[k];
                    assert(off >= 0 && static_cast<uint32_t>(off) + word <= outBytes);
                    assert(static_cast<uint32_t>(off) % word == 0);
                    std::memcpy(in + k * word, out + off, word);
                }
                // Verify bit-exact output and zero poison overwrite past Align32(total)
                assert(std::memcmp(in, expected.data(), total) == 0);
            }
        }
    }
};

int main() {
    SimRawRows sim;
    // Key 8 real hotspots + exhaustive boundary sweeps
    const uint32_t counts[] = {1, 2, 7, 8, 15, 16, 17, 23, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 144, 160, 192, 200, 255, 257};
    const uint32_t rowsList[] = {1, 2, 3, 4, 5, 7, 9, 13, 15, 17, 25, 31, 33, 35, 63, 65, 77, 100, 127};
    const uint32_t runs[] = {2, 4, 6, 8, 12, 16, 24};
    for (uint32_t w : {2U, 4U}) {
        for (uint32_t run : runs) {
            if (run % w != 0) continue;
            for (uint32_t r : rowsList) {
                for (uint32_t c : counts) {
                    sim.check_case(c, r, run, w);
                }
            }
        }
    }
    std::cout << "G12A_EXACT_PASS tested=" << sim.tested
              << " compacted=" << sim.compacted
              << " max_ub=" << sim.max_ub << "\n";
    return 0;
}
