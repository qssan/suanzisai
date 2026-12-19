#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
__aicore__ inline bool RawFinite(float x) {
    FloatWord f; f.f = x;
    return (f.u & 0x7f800000U) != 0x7f800000U;
}
template<class T>
__aicore__ inline void RawStore(__ubuf__ uint8_t* out, uint32_t index, float val, bool bf) {
    if constexpr (sizeof(T) == 4) {
        ((__ubuf__ float*)out)[index] = val;
    } else if (bf) {
        FloatWord f; f.f = val;
        ((__ubuf__ uint16_t*)out)[index] = static_cast<uint16_t>((f.u + 0x7fffU + ((f.u >> 16) & 1U)) >> 16);
    } else {
        ((__ubuf__ half*)out)[index] = static_cast<half>(val);
    }
}
// No GM stores until the entire result is known to be usable.
template<class T>
__aicore__ inline bool RawSmallTiny(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,
                                   const MultilabelMarginLossTilingData& p) {
    if (GetBlockIdx() != 0U) return true;
    if (p.cores != 1ULL || !p.rows || p.rows > 16ULL || !p.classes || p.classes > @MAXC@ULL ||
        !p.labels || p.labels > 512ULL || p.rows * p.labels > 512ULL || p.rows * p.classes > @MAXN@ULL)
        return false;
    const uint32_t rows = static_cast<uint32_t>(p.rows);
    const uint32_t c = static_cast<uint32_t>(p.classes);
    const uint32_t k = static_cast<uint32_t>(p.labels);
    auto x = (__ubuf__ uint8_t*)uint64_t(256U);
    auto labels = (__ubuf__ uint8_t*)uint64_t(2304U);
    auto counts = (__ubuf__ uint8_t*)uint64_t(4352U);
    auto out = (__ubuf__ uint8_t*)uint64_t(6400U);
    auto ids = (__ubuf__ int32_t*)labels;
    auto cnt = (__ubuf__ int32_t*)counts;
    auto vals = (__ubuf__ T*)x;
    const uint32_t nx = rows * c * static_cast<uint32_t>(sizeof(T));
    const uint32_t ny = (p.reduction ? 1U : rows) * static_cast<uint32_t>(sizeof(T));
    copy_gm_to_ubuf_align_b8(x, (__gm__ uint8_t*)xp, 0, 1, nx, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(labels, (__gm__ uint8_t*)tp, 0, 1, rows * k * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float sum = 0.0f;
    const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(c));
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t base = r * c;
        uint32_t order[16];
        uint32_t used = 0;
        uint32_t clear = 0;
        if (base & 1U) { cnt[base] = 0; ++clear; }
        for (; clear + 1U < c; clear += 2U) ((__ubuf__ uint64_t*)counts)[(base + clear) >> 1] = 0ULL;
        if (clear < c) cnt[base + clear] = 0;
        uint64_t pair = 0ULL;
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t off = r * k + i;
            int32_t label;
            if (!(off & 1U) && i + 1U < k) {
                pair = ((__ubuf__ uint64_t*)labels)[off >> 1];
                label = static_cast<int32_t>(pair);
            } else if ((off & 1U) && i) label = static_cast<int32_t>(pair >> 32);
            else label = ids[off];
            if (label < 0) break;
            const uint32_t t = static_cast<uint32_t>(label);
            if (t >= c) continue;
            const int32_t w = cnt[base + t];
            if (!w) {
                if (used == 16U) return false;
                order[used++] = t;
            }
            cnt[base + t] = w + 1;
        }
        float loss = 0.0f;
        if (used && used < c) {
            float score[16], weight[16];
            for (uint32_t i = 0; i < used; ++i) {
                score[i] = InputValue<T>::Read(vals[base + order[i]]);
                weight[i] = static_cast<float>(cnt[base + order[i]]);
                if (!RawFinite(score[i])) return false;
            }
            if (c < 16U) {
                float other[16];
                uint32_t n = 0;
                for (uint32_t j = 0; j < c; ++j) {
                    if (cnt[base + j]) continue;
                    const float v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                    if (!RawFinite(v)) return false;
                    other[n++] = v;
                }
                for (uint32_t i = 0; i < used; ++i)
                    for (uint32_t j = 0; j < n; ++j) {
                        const float d = other[j] - score[i];
                        if (d > 0.0f) loss += d * weight[i];
                    }
            } else {
                for (uint32_t start = 0; start < c; start += 64U) {
                    float partial = 0.0f;
                    uint64_t packedX = 0ULL;
                    for (uint32_t j = start; j < c && j < start + 64U; ++j) {
                        float v;
                        if constexpr (sizeof(T) == 4) {
                            if (!(c & 1U)) {
                                if (!(j & 1U)) packedX = ((__ubuf__ uint64_t*)x)[(base + j) >> 1];
                                FloatWord word;
                                word.u = static_cast<uint32_t>(packedX >> ((j & 1U) * 32U));
                                v = word.f + 1.0f;
                            } else v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                        } else if (p.bf16 && !(c & 3U)) {
                            if (!(j & 3U)) packedX = ((__ubuf__ uint64_t*)x)[(base + j) >> 2];
                            v = InputValue<uint16_t>::Read(static_cast<uint16_t>(packedX >> ((j & 3U) * 16U))) + 1.0f;
                        } else v = InputValue<T>::Read(vals[base+j]) + 1.0f;
                        if (cnt[base+j]) continue;
                        if (!RawFinite(v)) return false;
                        float acc = 0.0f;
                        for (uint32_t i = 0; i < used; ++i) {
                            const float d = v - score[i];
                            if (d > 0.0f) acc += d * weight[i];
                        }
                        partial += acc;
                    }
                    loss += partial;
                }
            }
        }
        if (!RawFinite(loss)) return false;
        if (!p.reduction) RawStore<T>(out, r, loss * invC, p.bf16 != 0U);
        else sum += loss;
    }
    if (p.reduction) {
        if (!RawFinite(sum)) return false;
        const int32_t div = static_cast<int32_t>(p.reduction == 1ULL ? rows * c : c);
        RawStore<T>(out, 0U, sum / static_cast<float>(div), p.bf16 != 0U);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)cp, counts, 0, 1, rows * c * 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)yp, out, 0, 1, ny, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}
#endif
