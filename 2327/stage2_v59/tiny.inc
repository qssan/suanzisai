union HalfWord { uint16_t u; half h; };
__aicore__ inline bool TinyFinite(float x) {
    FloatWord f; f.f = x;
    return (f.u & 0x7f800000U) != 0x7f800000U;
}
__aicore__ inline float TinyHalfToFloat(uint16_t bits) {
    HalfWord cvt;
    cvt.u = bits;
    return static_cast<float>(cvt.h);
}
__aicore__ inline float TinyBf16ToFloat(uint16_t bits) {
    FloatWord f;
    f.u = static_cast<uint32_t>(bits) << 16;
    return f.f;
}
template<class T>
__aicore__ inline void TinyStore(__ubuf__ uint8_t* out, uint32_t idx, float val, bool bf) {
    if constexpr (sizeof(T) == 4) {
        ((__ubuf__ float*)out)[idx] = val;
    } else if (bf) {
        FloatWord f; f.f = val;
        ((__ubuf__ uint16_t*)out)[idx] = static_cast<uint16_t>((f.u + 0x7fffU + ((f.u >> 16) & 1U)) >> 16);
    } else {
        ((__ubuf__ half*)out)[idx] = static_cast<half>(val);
    }
}
template<class T>
__aicore__ inline void TinyStoreBits(__ubuf__ uint8_t* out, uint32_t idx, uint32_t bits) {
    if constexpr (sizeof(T) == 4) {
        FloatWord f; f.u = bits;
        ((__ubuf__ float*)out)[idx] = f.f;
    } else {
        ((__ubuf__ uint16_t*)out)[idx] = static_cast<uint16_t>(bits);
    }
}
__aicore__ inline bool TinyEvalOne(float v, uint32_t used, float s0, float w0, float s1, float w1,
                                   const __ubuf__ float* score, const __ubuf__ float* weight, float& rowSum) {
    if (!TinyFinite(v)) return false;
    if (used == 1U) {
        const float d0 = v - s0;
        if (d0 > 0.0f) rowSum += d0 * w0;
    } else if (used == 2U) {
        const float d0 = v - s0;
        if (d0 > 0.0f) rowSum += d0 * w0;
        const float d1 = v - s1;
        if (d1 > 0.0f) rowSum += d1 * w1;
    } else {
        float acc = 0.0f;
        for (uint32_t ti = 0U; ti < used; ++ti) {
            const float d = v - score[ti];
            if (d > 0.0f) acc += d * weight[ti];
        }
        rowSum += acc;
    }
    return true;
}
template<class T>
__aicore__ __attribute__((noinline)) uint32_t StageTinyExactCold(
    const __ubuf__ T* vals, const __ubuf__ int32_t* cnt,
    uint32_t rBegin, uint32_t rEnd, uint32_t c, uint64_t divisor, bool bf) {
    MarginSum sum{};
    for (uint32_t r = rBegin; r < rEnd; ++r) {
        const uint32_t base = r * c;
        for (uint32_t ci = 0U; ci < c; ++ci) {
            const int32_t w = cnt[base + ci];
            if (w <= 0) continue;
            const float score = InputValue<T>::Read(vals[base + ci]);
            for (uint32_t j = 0U; j < c; ++j) {
                if (cnt[base + j] != 0) continue;
                const float d = (InputValue<T>::Read(vals[base + j]) + 1.0f) - score;
                if (d > 0.0f) {
                    for (int32_t rep = 0; rep < w; ++rep) sum.AddTerm(d);
                } else if (d != d) {
                    sum.nan = true;
                }
            }
        }
    }
    if constexpr (sizeof(T) == 4) return sum.Rounded(divisor, 23, 127);
    return bf ? sum.Rounded(divisor, 7, 127) : sum.Rounded(divisor, 10, 15);
}
template<class T>
__aicore__ inline void StageTiny(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                                 const MultilabelMarginLossTilingData& p) {
    if (GetBlockIdx() != 0U) return;
    const uint32_t rows = static_cast<uint32_t>(p.rows);
    const uint32_t c = static_cast<uint32_t>(p.classes);
    const uint32_t k = static_cast<uint32_t>(p.labels);
    const bool bf = p.bf16 != 0ULL;
    auto x = (__ubuf__ uint8_t*)uint64_t(256U);
    auto labels = (__ubuf__ uint8_t*)uint64_t(2304U);
    auto counts = (__ubuf__ uint8_t*)uint64_t(4352U);
    auto out = (__ubuf__ uint8_t*)uint64_t(6400U);
    auto order = (__ubuf__ uint8_t*)uint64_t(6656U);
    auto score = (__ubuf__ float*)uint64_t(6912U);
    auto weight = (__ubuf__ float*)uint64_t(7424U);
    auto vals = (__ubuf__ T*)x;
    auto ids = (__ubuf__ int32_t*)labels;
    auto cnt = (__ubuf__ int32_t*)counts;
    auto ids64 = (__ubuf__ uint64_t*)labels;
    auto cnt64 = (__ubuf__ uint64_t*)counts;
    auto x64 = (__ubuf__ uint64_t*)x;
    const uint32_t totalElems = rows * c;
    const uint32_t nx = totalElems * static_cast<uint32_t>(sizeof(T));
    const uint32_t ny = (p.reduction ? 1U : rows) * static_cast<uint32_t>(sizeof(T));
    copy_gm_to_ubuf_align_b8(x, (__gm__ uint8_t*)xp, 0, 1, nx, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(labels, (__gm__ uint8_t*)tp, 0, 1, rows * k * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    // Overlap counts zeroing & reciprocal calculation with GM->UB MTE2 DMA.
    const uint32_t cntPairs = (totalElems + 1U) >> 1;
    for (uint32_t i = 0U; i < cntPairs; ++i) cnt64[i] = 0ULL;
    const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(c));
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float totalSum = 0.0f;
    bool needExactAll = false;
    for (uint32_t r = 0U; r < rows; ++r) {
        const uint32_t base = r * c;
        const uint32_t lbase = r * k;
        uint32_t used = 0U;
        uint32_t j = 0U;
        if ((lbase & 1U) != 0U && j < k) {
            const int32_t lb = ids[lbase];
            if (lb < 0) j = k;
            else {
                const uint32_t u = static_cast<uint32_t>(lb);
                if (u < c) {
                    const int32_t w = cnt[base + u];
                    if (w == 0) order[used++] = static_cast<uint8_t>(u);
                    cnt[base + u] = w + 1;
                }
                j = 1U;
            }
        }
        for (; j + 2U <= k; j += 2U) {
            const uint64_t p01 = ids64[(lbase + j) >> 1];
            const int32_t k0 = static_cast<int32_t>(p01);
            if (k0 < 0) { j = k; break; }
            const uint32_t u0 = static_cast<uint32_t>(k0);
            if (u0 < c) {
                const int32_t w = cnt[base + u0];
                if (w == 0) order[used++] = static_cast<uint8_t>(u0);
                cnt[base + u0] = w + 1;
            }
            const int32_t k1 = static_cast<int32_t>(p01 >> 32);
            if (k1 < 0) { j = k; break; }
            const uint32_t u1 = static_cast<uint32_t>(k1);
            if (u1 < c) {
                const int32_t w = cnt[base + u1];
                if (w == 0) order[used++] = static_cast<uint8_t>(u1);
                cnt[base + u1] = w + 1;
            }
        }
        if (j < k) {
            const int32_t lb = ids[lbase + j];
            if (lb >= 0) {
                const uint32_t u = static_cast<uint32_t>(lb);
                if (u < c) {
                    const int32_t w = cnt[base + u];
                    if (w == 0) order[used++] = static_cast<uint8_t>(u);
                    cnt[base + u] = w + 1;
                }
            }
        }
        float rowSum = 0.0f;
        bool rowOk = true;
        if (used > 0U && used < c) {
            float s0 = 0.0f, w0 = 0.0f, s1 = 0.0f, w1 = 0.0f;
            for (uint32_t ti = 0U; ti < used; ++ti) {
                const uint32_t u = order[ti];
                const float sc = InputValue<T>::Read(vals[base + u]);
                if (!TinyFinite(sc)) { rowOk = false; break; }
                const float wf = static_cast<float>(cnt[base + u]);
                if (ti == 0U) { s0 = sc; w0 = wf; }
                else if (ti == 1U) { s1 = sc; w1 = wf; }
                score[ti] = sc;
                weight[ti] = wf;
            }
            if (rowOk) {
                uint32_t ci = 0U;
                if constexpr (sizeof(T) == 4) {
                    if ((base & 1U) != 0U) {
                        if (cnt[base] == 0) {
                            rowOk = TinyEvalOne(InputValue<T>::Read(vals[base]) + 1.0f, used, s0, w0, s1, w1, score, weight, rowSum);
                        }
                        ci = 1U;
                    }
                    for (; ci + 2U <= c && rowOk; ci += 2U) {
                        const uint64_t cp64 = cnt64[(base + ci) >> 1];
                        const bool z0 = static_cast<uint32_t>(cp64) == 0U;
                        const bool z1 = static_cast<uint32_t>(cp64 >> 32) == 0U;
                        if (z0 || z1) {
                            const uint64_t xp64 = x64[(base + ci) >> 1];
                            if (z0) {
                                FloatWord fw0; fw0.u = static_cast<uint32_t>(xp64);
                                rowOk = TinyEvalOne(fw0.f + 1.0f, used, s0, w0, s1, w1, score, weight, rowSum);
                            }
                            if (rowOk && z1) {
                                FloatWord fw1; fw1.u = static_cast<uint32_t>(xp64 >> 32);
                                rowOk = TinyEvalOne(fw1.f + 1.0f, used, s0, w0, s1, w1, score, weight, rowSum);
                            }
                        }
                    }
                    if (rowOk && ci < c && cnt[base + ci] == 0) {
                        rowOk = TinyEvalOne(InputValue<T>::Read(vals[base + ci]) + 1.0f, used, s0, w0, s1, w1, score, weight, rowSum);
                    }
                } else {
                    while (ci < c && ((base + ci) & 3U) != 0U && rowOk) {
                        if (cnt[base + ci] == 0) {
                            rowOk = TinyEvalOne(InputValue<T>::Read(vals[base + ci]) + 1.0f, used, s0, w0, s1, w1, score, weight, rowSum);
                        }
                        ++ci;
                    }
                    for (; ci + 4U <= c && rowOk; ci += 4U) {
                        const uint32_t idx = base + ci;
                        const uint64_t cp0 = cnt64[idx >> 1];
                        const uint64_t cp1 = cnt64[(idx + 2U) >> 1];
                        const bool z0 = static_cast<uint32_t>(cp0) == 0U;
                        const bool z1 = static_cast<uint32_t>(cp0 >> 32) == 0U;
                        const bool z2 = static_cast<uint32_t>(cp1) == 0U;
                        const bool z3 = static_cast<uint32_t>(cp1 >> 32) == 0U;
                        if (z0 || z1 || z2 || z3) {
                            const uint64_t xp64 = x64[idx >> 2];
                            if (z0) {
                                const uint16_t raw = static_cast<uint16_t>(xp64);
                                rowOk = TinyEvalOne((bf ? TinyBf16ToFloat(raw) : TinyHalfToFloat(raw)) + 1.0f,
                                                    used, s0, w0, s1, w1, score, weight, rowSum);
                            }
                            if (rowOk && z1) {
                                const uint16_t raw = static_cast<uint16_t>(xp64 >> 16);
                                rowOk = TinyEvalOne((bf ? TinyBf16ToFloat(raw) : TinyHalfToFloat(raw)) + 1.0f,
                                                    used, s0, w0, s1, w1, score, weight, rowSum);
                            }
                            if (rowOk && z2) {
                                const uint16_t raw = static_cast<uint16_t>(xp64 >> 32);
                                rowOk = TinyEvalOne((bf ? TinyBf16ToFloat(raw) : TinyHalfToFloat(raw)) + 1.0f,
                                                    used, s0, w0, s1, w1, score, weight, rowSum);
                            }
                            if (rowOk && z3) {
                                const uint16_t raw = static_cast<uint16_t>(xp64 >> 48);
                                rowOk = TinyEvalOne((bf ? TinyBf16ToFloat(raw) : TinyHalfToFloat(raw)) + 1.0f,
                                                    used, s0, w0, s1, w1, score, weight, rowSum);
                            }
                        }
                    }
                    while (ci < c && rowOk) {
                        if (cnt[base + ci] == 0) {
                            rowOk = TinyEvalOne(InputValue<T>::Read(vals[base + ci]) + 1.0f, used, s0, w0, s1, w1, score, weight, rowSum);
                        }
                        ++ci;
                    }
                }
                if (!TinyFinite(rowSum)) rowOk = false;
            }
        }
        if (!rowOk) needExactAll = true;
        if (!p.reduction) {
            const float val = rowSum * invC;
            if (!rowOk || !TinyFinite(val)) {
                TinyStoreBits<T>(out, r, StageTinyExactCold<T>(vals, cnt, r, r + 1U, c, c, bf));
            } else {
                TinyStore<T>(out, r, val, bf);
            }
        } else {
            totalSum += rowSum;
        }
    }
    if (p.reduction) {
        const uint64_t div = p.reduction == 1ULL ? uint64_t(rows) * c : uint64_t(c);
        const float val = totalSum / static_cast<float>(static_cast<int64_t>(div));
        if (needExactAll || !TinyFinite(val)) {
            TinyStoreBits<T>(out, 0U, StageTinyExactCold<T>(vals, cnt, 0U, rows, c, div, bf));
        } else {
            TinyStore<T>(out, 0U, val, bf);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)cp, counts, 0, 1, totalElems * 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)yp, out, 0, 1, ny, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
}
