
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

static inline uint32_t Align32(uint32_t n) { return (n + 31U) & ~31U; }

int main() {
    uint64_t tested = 0, group1 = 0;
    uint32_t max_ub = 0;
    const uint32_t ext0List[] = {32, 33, 47, 48, 63, 64, 65, 96, 120, 127, 128, 255, 500, 820};
    const uint32_t ext1List[] = {3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 17, 24, 31, 33, 40, 65, 77};
    const uint32_t runs[] = {2, 4, 6, 8, 12, 16, 20, 24};
    for (uint32_t word : {2U, 4U}) {
        for (uint32_t run : runs) {
            if (run % word != 0) continue;
            for (uint32_t e0 : ext0List) {
                for (uint32_t e1 : ext1List) {
                    const uint32_t row = e1 * run;
                    if (row % 32U == 0U) continue;
                    const uint32_t total = e0 * row;
                    if (total > 131072U) continue;
                    const uint32_t rowWords = row / word;
                    const uint32_t low = rowWords & (0U - rowWords);
                    const uint32_t group = (rowWords & 7U) ? (8U / low) : 1U;
                    const uint32_t unit = group * rowWords;
                    if (e0 < group || unit > 576U || (unit > 288U && e0 < 120U)) continue;
                    const uint32_t denseIn = Align32(total);
                    const uint32_t denseIdx = Align32((total / word) * 4U);
                    const uint32_t ubEnd = 256U + 2U * denseIn + denseIdx;
                    if (ubEnd > 188416U) continue;
                    if (ubEnd > max_ub) max_ub = ubEnd;
                    if (group == 1U) ++group1;

                    // Simulate exact RawMergedRows (transposing [e1, e0, run] -> [e0, e1, run])
                    const uint32_t srcStride0 = run;
                    const uint32_t srcStride1 = e0 * run;
                    std::vector<uint8_t> in(denseIn, 0xCC), out(denseIn, 0xDD);
                    std::vector<int32_t> index(denseIdx / 4U, -1);
                    for (uint32_t i = 0; i < total; ++i) in[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);

                    const uint32_t lanes = run / word;
                    const uint32_t copies = e0 / group;
                    const uint32_t delta = group * srcStride0;
                    assert((unit * 4U) % 32U == 0U);
                    uint32_t at = 0;
                    for (uint32_t j = 0; j < group; ++j) {
                        uint32_t off = j * srcStride0;
                        for (uint32_t i = 0; i < e1; ++i) {
                            for (uint32_t l = 0; l < lanes; ++l) index[at++] = static_cast<int32_t>(off + l * word);
                            off += srcStride1;
                        }
                    }
                    assert(at == unit);
                    // RawRepeat(index, unit, copies, delta)
                    uint32_t done = 1U;
                    while (done < copies) {
                        uint32_t more = (done < copies - done) ? done : (copies - done);
                        assert(((done * unit) * 4U) % 32U == 0U);
                        assert(done * unit + more * unit <= index.size());
                        for (uint32_t k = 0; k < more * unit; ++k) index[done * unit + k] = index[k] + static_cast<int32_t>(done * delta);
                        done += more;
                    }
                    const uint32_t tail = total / word - unit * copies;
                    if (tail) {
                        assert(tail < unit);
                        assert(((copies * unit) * 4U) % 32U == 0U);
                        assert(copies * unit + tail <= index.size());
                        for (uint32_t k = 0; k < tail; ++k) index[copies * unit + k] = index[k] + static_cast<int32_t>(copies * delta);
                    }
                    // RawReorderWord(out, in, index, word, total, total)
                    for (uint32_t k = 0; k < total / word; ++k) {
                        int32_t off = index[k];
                        assert(off >= 0 && static_cast<uint32_t>(off) + word <= total && static_cast<uint32_t>(off) % word == 0);
                        std::memcpy(out.data() + k * word, in.data() + off, word);
                    }
                    // Reference check
                    for (uint32_t r0 = 0; r0 < e0; ++r0) {
                        for (uint32_t r1 = 0; r1 < e1; ++r1) {
                            assert(std::memcmp(out.data() + (r0 * e1 + r1) * run, in.data() + (r1 * e0 + r0) * run, run) == 0);
                        }
                    }
                    ++tested;
                }
            }
        }
    }
    std::cout << "RAWMERGEDROWS_HALFG_EXACT_PASS tested=" << tested << " group1=" << group1 << " max_ub=" << max_ub << "\n";
    return 0;
}
