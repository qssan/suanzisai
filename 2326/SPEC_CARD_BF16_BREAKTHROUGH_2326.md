# 2326 (`LayerNormV3`) BF16 破局与全路径微架构工程规格卡

## 1. 核心破局点与量化估算

**核心瓶颈**：① `T3/T5` 存在精度归因未闭环（`P_BF16_FP32_DIAGNOSTIC` 虽改 FP32 `WholeReduceSum`，但仍保留了 `mean/diff/sq/var` 4 处中间 BF16 截断，当输入存在大均值/小方差时，BF16 7-bit 尾数与 FP32 累加漂移叠加截断导致 `55/96 = 57.29%` 超限）；② 严格 0 ULP 顺序 BF16 路径受困于 `TPipe`、`2×Gather` 与 `2×W×3` 次串行 `PipeBarrier<PIPE_V>()`（910B 上 FP32 位运算模拟 RNE 需 5+ 指令/屏障，劣于 `Cast(RINT)+Cast(NONE)` 的 2 指令）；③ `transformer_bf16_4096` 未做跨 64 行块 3 路流水；④ `wide_bf16_8192` 8 核各 1 行退化为 99.2% 标量；⑤ `T1/T2/T4` 仍有 20% `I$miss` + `TPipe` 标量开销。

| 路径/用例 | 改造前关键计数与耗时 | 改造后关键计数与预期耗时 | 破局机制 |
| :--- | :--- | :--- | :--- |
| `T1/T2/T4` (FP32/FP16 小包) | `TPipe` + `I$miss 20%`, `4.24–4.36 µs` | 零 `TPipe` 裸 UB + 裸 DMA, **`3.5–3.7 µs`** | 砍 `TPipe`/冷路径，`I$miss < 5%` |
| `T3/T5` (若纯 FP32 探针 PASS) | `384` Barrier + `2×Gather`, `9.38–9.78 µs` | `WholeReduceSum` + 零 `TPipe`, **`3.5–3.8 µs`** | 彻底去除中间 BF16 截断与转置 |
| `T3/T5` (若严格 0 ULP BF16) | `TPipe` + `2×Gather` + `Brcb`, `9.38–9.78 µs` | 零 `TPipe` + `TransDataTo5HD` + `byRow`, **`5.8–6.8 µs`** | 去 `TPipe`/`Gather`/`Brcb` |
| `transformer_bf16_4096` | `32` 核单块 `OrderedStep`, `430 µs` | `32` 核 3×64 行块交错流水（Barrier **÷3**）, **`180–210 µs`** | 3 个独立 64 行块掩盖 `PIPE_V` 延迟 |
| `wide_bf16_8192` (`8×8192`) | `8` 核×1 行标量 (`scl=99.2%`), `448 µs` | 聚核 `1–2` 核×`4–8` 行向量 `OrderedStep`, **`170–210 µs`** | 盈亏点：`rowsPerCore >= 2` 向量即胜标量 |

## 2. 精确准入条件与路由表

| TilingKey | 适用路径 | 精确准入条件（C++ 布尔表达） | 对齐/核数策略 |
| :--- | :--- | :--- | :--- |
| `SCH_MODE_5/6/8` | 零 `TPipe` 极速小包 (`T1/T2/T4`) | `simpleParams && !p.bf16 && p.cores==1 && p.width<=64 && (p.width & 15)==0 && p.rows*p.width<=512` | `cores=1`，裸 UB 固定偏移 + `copy_*_align_b8` |
| `SCH_MODE_7/9` | `TinyBf16` (`T3/T5`) | `simpleParams && p.bf16 && p.useWorkspace==0 && p.rows<=64 && p.width<=64 && p.rows*stride<=2048` | `cores=1`，`rowsPad=align16(rows)`，`stride=align16(width)` |
| `SCH_MODE_3` (Batch) | `transformer_bf16_4096` 3 路流水 | `p.bf16 && simpleParams && rowsPerCore>=192 && p.width<=4096` | 每 tile `192` 行拆 3 组 `64` 行块交错 |
| `SCH_MODE_3` (Coalesce) | `wide_bf16_8192/32768` 聚核向量 | `p.bf16 && simpleParams && p.rows>=2 && p.rows<=16 && p.width>=4096` | `cores = (p.rows>=8) ? 2 : 1`（保证每核 `>=2` 行走向量） |

## 3. UB 内存布局表（均 <= 192 KiB，32B 对齐）

### A. 零 `TPipe` `TinyBf16` (`R<=64, W<=64`, `panel=rowsPad*stride<=4096`)
| 缓冲区 | 类型 | 字节大小 (Max) | 偏移 (Hex/Dec) | 对齐 | 用途 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `inOut` | `uint16_t` | `panel*2` (8 KiB) | `0` | 512B | DMA 读 `x` / 写 `y`（复用） |
| `trans16` | `uint16_t` | `panel*2` (8 KiB) | `8192` | 512B | `TransDataTo5HD` 转置输出 |
| `transF32` | `float` | `panel*4` (16 KiB) | `16384` | 512B | 列主序 `x` 及原地残差 `x-mean` |
| `sqF32` | `float` | `panel*4` (16 KiB) | `32768` | 512B | 列主序 `(x-mean)^2` |
| `mean32/rstd32/ones/sw` | `float[4][64]` | `1 KiB` | `49152` | 32B | 统计量与临时向量 |
| `m16/r16` + `g/b` | `uint16_t`/`float` | `1.5 KiB` | `50176` | 32B | `mean/rstd` 写回与 `gamma/beta` |
| **总峰值** | — | **`51.5 KiB`** | — | **<= 192 KiB** | 零 `TPipe` 固定 `__ubuf__` 偏移 |

### B. `transformer_bf16_4096` 3 路流水（`192` 行 × `chunkW=64` 列分片）
| 缓冲区 | 类型 | 大小 | 对齐 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `inTile` (`192×64` bf16) | `uint16_t` | `24 KiB` | 512B | 当前 64 列块原始输入 |
| `colF32` (`64×192` fp32) | `float` | `48 KiB` | 512B | 3 组 64 行块 (`A/B/C`) 列主序 |
| `sum32` / `q16` / `stats` | `float`/`bf16` | `4 KiB` | 32B | 3 组独立累加器与 3 个 32B 对齐 `q` 槽 |
| **总峰值** | — | **`76 KiB`** | **<= 192 KiB** | 双缓冲仍有 >40 KiB 余量 |

## 4. 核心内核伪代码（≤ 60 行）

```cpp
// 1) 910B 实机安全 16x16 转置 (单位: 32B DataBlock)
// stride=align16(W), pitch=align16(R)
// repeatTimes = stride / 16
// srcRepStride = (repeatTimes > 1) ? 1 : 0          // +1 DB = +16 u16 (同行下一列块)
// dstRepStride = (repeatTimes > 1) ? pitch : 0      // +pitch DB = +16*pitch u16 (下16列)
static __aicore__ inline void Pack16x16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
                                        uint32_t R, uint32_t stride, uint32_t pitch) {
    uint64_t from[16], to[16];
    TransDataTo5HDParams p{false, false, (uint8_t)(stride >> 4),
                           (uint16_t)(stride > 16 ? 1 : 0),
                           (uint16_t)(stride > 16 ? pitch : 0)};
    for (uint32_t r = 0; r < R; r += 16) {
        for (uint32_t j = 0; j < 16; ++j) {
            uint32_t rr = (r + j < R) ? (r + j) : (R - 1); // 读有效尾行防越界
            from[j] = (uint64_t)(src + rr * stride);
            to[j]   = (uint64_t)(dst + j * pitch + r);
        }
        TransDataTo5HD<uint16_t>(to, from, p);
        pipe_barrier(PIPE_V); // 严格隔离 r 块与 VA 寄存器复用
    }
}

// 2) 零 TPipe 小包骨架 (T1/T2/T4 或 T3/T5)
__aicore__ inline void RunZeroTPipe(...) {
    // MTE2: copy_gm_to_ubuf_align_b8(ubIn, xGm, 0, 1, elems*sizeof(T), 0, 0, 0, 0);
    // SetFlag<MTE2_V>(EVENT_ID0); WaitFlag<MTE2_V>(EVENT_ID0);
    // [T3/T5 0-ULP]: Pack16x16(ubTrans16, ubIn, R, stride, rowsPad);
    //   Cast(transF32, trans16, CAST_NONE, panel); pipe_barrier(PIPE_V);
    //   Pass1: Fold3Chunk(mean32, transF32, q16, R, rowsPad, 1, W); // 或单组 OrderedStep
    //   Muls(mean32, invW) -> Cast(RINT->bf16) -> Cast(NONE->f32);
    //   Sub(transF32, transF32, mean32, rowsPad, W, BinaryRepeatParams{1,1,1,rowsPad/8,rowsPad/8,0});
    //   Cast(RINT->bf16) -> Cast(NONE->f32) -> Mul(sq, d, d) -> Cast(RINT) -> Cast(NONE);
    //   Pass2: Fold3Chunk(var32, sq, q16, R, rowsPad, 1, W) -> Muls(invW) -> Cast -> Adds(eps);
    //   Sqrt(sw, var32, rowsPad); pipe_barrier(PIPE_V); Div(rstd32, ones, sw, rowsPad);
    //   Mul(transF32, transF32, rstd32, rowsPad, W, byRow) -> affine -> Cast(RINT) -> Pack16x16逆转置;
    // SetFlag<V_MTE3>(EVENT_ID0); WaitFlag<V_MTE3>(EVENT_ID0);
    // MTE3: copy_ubuf_to_gm_align_b8(yGm, ubOut, 0, 1, elems*sizeof(T), 0, 0, 0, 0);
}

// 3) 3×64 行块真流水 (transformer_bf16_4096, 每 3 个 64 行块 A/B/C 共享 1 次 barrier)
static __aicore__ __attribute__((noinline)) void Fold3x64(
    LocalTensor<float> s, LocalTensor<float> col, LocalTensor<bfloat16_t> q,
    uint32_t pitch, uint32_t first, uint32_t end) {
    // A=[0..63], B=[64..127], C=[128..191]; q槽 A=q[0], B=q[64], C=q[128] (均32B对齐)
    Add(s[0], s[0], col[first*pitch], 64); pipe_barrier(PIPE_V);
    Cast(q[0], s[0], CAST_RINT, 64); Add(s[64], s[64], col[first*pitch+64], 64); pipe_barrier(PIPE_V);
    for (uint32_t c = first; c < end; ++c) {
        Cast(s[0], q[0], CAST_NONE, 64); Cast(q[64], s[64], CAST_RINT, 64);
        Add(s[128], s[128], col[c*pitch+128], 64); pipe_barrier(PIPE_V);
        if (c+1 < end) Add(s[0], s[0], col[(c+1)*pitch], 64);
        Cast(s[64], q[64], CAST_NONE, 64); Cast(q[128], s[128], CAST_RINT, 64); pipe_barrier(PIPE_V);
        if (c+1 < end) { Cast(q[0], s[0], CAST_RINT, 64); Add(s[64], s[64], col[(c+1)*pitch+64], 64); }
        Cast(s[128], q[128], CAST_NONE, 64); pipe_barrier(PIPE_V);
    }
}
```

## 5. 边界与安全证明清单

1. **`Pack16x16` 循环间屏障缺失**：`rows > 16` 时若省略 `r += 16` 末尾 `pipe_barrier(PIPE_V)`，真机可能因 VA 寄存器覆写导致 `100% WA`。
2. **`Sub`/`Mul` `byRow` mask 上限**：FP32 `mask` 严格 `<= 64`，准入必须锁定 `rowsPad <= 64`（即 `rows <= 64`）。
3. **裸 DMA 非 32B 对齐尾字节**：`copy_ubuf_to_gm_align_b8` 仅允许用于 `cores == 1` 或已 512B 对齐的多核分区，严禁多核在非 32B 边界写相邻行触发 cacheline 踩踏。
4. **`gamma/beta` 标量与向量混用**：`direct = gScalar && bScalar` 才可原地转置写回；非标量 `gamma/beta` 必须回行主序或按列广播，防错位。
5. **全 0 / 极小方差与 `mean/rstd` 空指针**：`wantM`/`wantR` 为 `nullptr` 时跳过 `Write1D`；保留 `Sqrt + Div(1.0f, sw)` 禁止 `Rsqrt`/`Reciprocal`。
6. **CPU 对抗测试不变量断言**：
   - 断言所有核写区间 `[rowStart*W*sizeof(T), rowEnd*W*sizeof(T))` 严格互斥且覆盖 `[0, R*W*sizeof(T))`；
   - 覆盖 `offset ∈ [0, 510B]`、非对齐 `W ∈ {1,3,7,15,16,17,31,32,48,63,64}`、`R ∈ {1,2,7,15,16,17,32,64,192}`；
   - 0 ULP 路径与顺序 BF16 黄金参考逐字节 `memcmp == 0`。

## 6. 单变量 A/B 拆包建议

- **包 A（稳健提分，直接冲 `54+`）**：基于 `S3A` 稳定版，**仅合入两项低风险高收益改动**：① `T1/T2/T4` 零 `TPipe` + `TinyRead/TinyWrite` 裸 DMA（锁定 `3.6–4.0 µs`）；② `wide_bf16_8192` 聚核（`1–2` 核向量化）+ `transformer_bf16_4096` 3×64 行真流水（先过 910B3 `40/42 PASS` + `mssanitizer 16/16` 再上榜）。
- **包 B（1 次提交定乾坤的激进探针）**：基于 `S3A`，**仅将 `TinyBf16` (`T3/T5`) 改为“纯 FP32 无任何中间 BF16 截断”**（读入 `Cast(bf16->f32)` 后全程 FP32 `WholeReduceSum` + `Sub` + `Mul` + `Sqrt/Div`，仅最终输出 `y/mean/rstd` 做 1 次 `Cast(RINT->bf16)`）。
  - 若 **PASS**：立刻证实榜首 `3.46 µs` 秘密，直接解锁 `T3/T5` `9.4 -> 3.6 µs`（预计总分暴涨 **+8~12 分**）；
  - 若 **WA**：永久坐实严格顺序 BF16，立刻切回在 910B3 上用单变量对照修通 `Pack16x16` + 零 `TPipe` 压至 `5.8 µs`。
