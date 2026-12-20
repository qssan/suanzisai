# 2323 ConfusionTransposeD Stage-5 工程规格卡（Tiny vgather + off32 Shifted-Row）

## 1. 核心破局点与量化估算

**核心瓶颈**：`T1–T5` 受限于入口 I$ Miss（9.2%–16.1%）+ `TPipe`/多笔碎 DMA 延迟，`off32`（`y % 512 != 0`）受限于非整 512B Cacheline 写引发的 HBM 读-改-写（RMW）与多核伪共享。

| 路径 | 状态 | PipeBarrier 次数 | 向量指令数（单核） | 启用核数 | 预期耗时 (µs) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T1–T5` (`CTD_TINY_GATHER`) | 改造前 (`S3A`) | 2–15 次（含多笔碎写） | 标量/向量除法循环 | 1 | `3.87–4.90` |
| `T1–T5` (`CTD_TINY_GATHER`) | 改造后（零 `TPipe` + `vgather`） | `0`（`b16/b32`）/`2`（`b8`） | `1–2`（`b16/b32`）/`3`（`b8`） | 1 | `3.15–3.45` |
| `off32` (`grid_1024x512`) | 改造前 (`S3A`) | 每 tile `2` 次 | `vnchwconv` 等价 | 48 | `19.98` |
| `off32` (`CTD_OFF32_SHIFTED`) | 改造后（移位行 512B 对齐写） | 每 tile `2` 次 | `vnchwconv` 等价（无 RMW） | `<= 48` | `8.9–9.5` |

## 2. 精确准入条件与路由表

> 注：`ConfusionTransposeD` 无 `reduction` 维；对应张量参数为总元素数 `N = totalElems`、输出行数 `R = totalRows`、输出行字节数 `K = outRowBytes`、最内层连续块字节数 `runBytes`。

| TilingKey | 适用范围（C++ 布尔准入条件） | 说明 |
| :--- | :--- | :--- |
| `CTD_TINY_GATHER` (`101`) | `(elemBytes == 1 \|\| elemBytes == 2 \|\| elemBytes == 4) && N >= 1 && N <= 128 && totalBytes <= 512 && isContiguousIO` | 任意 2D/3D/4D/5D perm，无对齐限制（`0..511B` 全覆盖），强制 `blockDim = 1` |
| `CTD_OFF32_SHIFTED` (`102`) | `(yAddr & 511ULL) != 0 && (yAddr & 31ULL) == 0 && K >= 512 && (K & 511ULL) == 0 && R >= 2 && pack == 1 && runBytes >= 2 && totalBytes <= 0x7FFFFFFFULL && isContiguousOut` | 非 512B 对齐大网格 2D/3D/4D（`fp16/bf16/fp32` 及 `runBytes>=2` 的 `u8`），`Shifted-Row` 零拷贝 512B 突发写 |
| `CTD_OFF_GEN_FALLBACK` | 其余情况（含 `yAddr % 32 != 0` 或 `K % 512 != 0`） | 回退至 `S3A` 原有已验证 50/50 PASS 路径（`static noinline` 隔离） |

## 3. UB 内存布局表

所有缓冲区静态寻址（零 `TPipe`/`TQue`），均满足 32B/512B 硬件对齐且峰值远低于 `192 KiB`。

| 路由路径 | 缓冲区名 | 数据类型 | 字节偏移 | 大小 | 对齐 | 路径总峰值 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `CTD_TINY_GATHER` | `UB_IN` | `uint8_t` | `0x0000` | `512 B` | 512B | `2.25 KiB` |
| `CTD_TINY_GATHER` | `UB_IDX` | `uint32_t` | `0x0200` | `512 B` | 512B | （`<= 192 KiB`） |
| `CTD_TINY_GATHER` | `UB_CAST` | `half` | `0x0400` | `512 B` | 512B | 仅 `b8` 用 |
| `CTD_TINY_GATHER` | `UB_OUT` | `uint16/32` | `0x0600` | `512 B` | 512B | `vgather` 目标 |
| `CTD_TINY_GATHER` | `UB_PACK` | `uint8_t` | `0x0800` | `256 B` | 32B | 仅 `b8` 用 |
| `CTD_OFF32_SHIFTED` | `UB_SRC_0/1` | `uint8_t` | `0x0000` / `0xC000` | `2 × 48 KiB` | 512B | `192 KiB` 内 |
| `CTD_OFF32_SHIFTED` | `UB_DST_0/1` | `uint8_t` | `0x18000` / `0x24000` | `2 × 48 KiB` | 512B | `192 KiB`（实配 `T_r` 使 `<= 184 KiB`） |

## 4. 核心内核伪代码（52 行）

```cpp
static __aicore__ __attribute__((noinline)) void RunHeavyPaths(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);

static __aicore__ __attribute__((noinline)) void RunOff32Shifted(GM_ADDR x, GM_ADDR y, const Off32Tiling& t) {
  uint32_t cid = GetBlockIdx(), Kcores = t.usedCores;
  if (cid >= Kcores) return;
  uint64_t head = (512ULL - (reinterpret_cast<uint64_t>(y) & 511ULL)) & 511ULL; // 32B倍数
  uint64_t rBeg = (cid * (t.totalRows - 1)) / Kcores;
  uint64_t rEnd = ((cid + 1) * (t.totalRows - 1)) / Kcores;
  for (uint64_t r = rBeg; r < rEnd; r += t.tileRows) {
    uint64_t cur = (r + t.tileRows <= rEnd) ? t.tileRows : (rEnd - r);
    // MTE2: 读入覆盖输出行 [r, r + cur] 的源块 (单位: byte / 32B block) -> V: 转置至 UB_DST (步长: outRowBytes)
    TransposeRowsToUb(x, UB_DST, r, cur + 1, t); // 内部含 MTE2->V 与 V->MTE3 同步
    if (cid == 0 && r == 0) { // 首残片 [0, head) 唯一归属核 0，UB_DST 32B对齐
      copy_ubuf_to_gm_align_b8(y, UB_DST, 0, 1, head, 0, 0, 0, 0); // 单位: byte
    }
    // 主体移位行: gm+r*K+head 严格 512B 对齐，ub+head 严格 32B 对齐，长度 cur*K 为 512B 倍数
    copy_ubuf_to_gm(y + r * t.outRowBytes + head, UB_DST + head, 0, 1, (cur * t.outRowBytes) >> 5, 0, 0); // 单位: 32B
    if (cid == Kcores - 1 && r + cur == rEnd) { // 尾段 [(R-1)*K+head, R*K) 唯一归属尾核
      uint64_t tailOff = (t.totalRows - 1) * t.outRowBytes + head;
      uint64_t fullLen = t.outRowBytes - 512ULL, padLen = 512ULL - head;
      if (fullLen > 0) copy_ubuf_to_gm(y + tailOff, UB_DST + cur * t.outRowBytes + head, 0, 1, fullLen >> 5, 0, 0);
      copy_ubuf_to_gm_align_b8(y + tailOff + fullLen, UB_DST + cur * t.outRowBytes + head + fullLen, 0, 1, padLen, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  }
}

extern "C" __global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling) {
  auto* h = reinterpret_cast<__gm__ const TinyHdr*>(tiling);
  if (__builtin_expect(h->mode == CTD_TINY_GATHER, 1)) {
    if (GetBlockIdx() != 0) return;
    __ubuf__ uint8_t* ubIn = (uint8_t*)0x0000; __ubuf__ uint32_t* ubIdx = (uint32_t*)0x0200;
    __ubuf__ uint8_t* ubOut = (uint8_t*)0x0600; __ubuf__ uint8_t* outPtr = ubOut;
    copy_gm_to_ubuf_align_b8(ubIn, x, 0, 1, h->totalBytes, 0, 0, 0, 0);                 // 单位: byte
    copy_gm_to_ubuf_align_b8((uint8_t*)ubIdx, tiling + h->idxOff, 0, 1, h->idxBytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (h->elemBytes == 4) {
      vgather((uint32_t*)ubOut, (uint32_t*)ubIn, ubIdx, 0, h->rep, 8, 0, 0);           // 64 elem/rep
    } else if (h->elemBytes == 2) {
      vgather((uint16_t*)ubOut, (uint16_t*)ubIn, ubIdx, 0, h->rep, 8, 0, 0);           // 128 elem/rep
    } else {
      vconv_u82f16((half*)0x0400, ubIn, h->rep, 1, 1, 8, 4); pipe_barrier(PIPE_V);     // 0..255 无损
      vgather((uint16_t*)ubOut, (uint16_t*)0x0400, ubIdx, 0, h->rep, 8, 0, 0); pipe_barrier(PIPE_V);
      vconv_f162u8((uint8_t*)0x0800, (half*)ubOut, h->rep, 1, 1, 4, 8); outPtr = (uint8_t*)0x0800;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8(y, outPtr, 0, 1, h->totalBytes, 0, 0, 0, 0);              // 单位: byte
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return;
  }
  RunHeavyPaths(x, y, tiling);
}
```

## 5. 边界与安全证明清单

**6 条高危隐藏 WA/RE 边界**：
1. **`vgather` 满 repeat 尾槽越界**：`N` 非 64/128 倍数时，Host 必须将 `gatherByteOff[N..ceil-1]` 清零，否则 `mssanitizer` 报 `initcheck/memcheck` ERR。
2. **`UB + head` 非 32B 对齐**：若 `yAddr % 32 != 0` 误入 `Shifted-Row`，`copy_ubuf_to_gm` 静默截断低 5 bit 导致 WA/RE；准入必须锁死 `(yAddr & 31ULL) == 0`。
3. **单行 `totalRows == 1` 或 `K < 512`**：`rEnd = totalRows - 1 = 0` 会漏写整行；准入锁死 `R >= 2 && K >= 512`。
4. **首尾核合一（`Kcores == 1`）**：核 0 同时执行首残片与尾段逻辑，必须保证两段区间 `[0, head)` 与 `[(R-1)*K+head, R*K)` 严格不交（因 `R >= 2 && K >= 512`，前者 `< 512 <= (R-1)*K + head`，恒成立）。
5. **32 位乘法溢出**：`r * outRowBytes` 与 `totalBytes` 全程 `uint64_t`。
6. **`b8` 精度保真**：必须用 `u8 <-> f16`（覆盖 `0..255` 全 256 种 bit 模式），禁止 `s8` 符号溢出或浮点舍入偏差，保证 0 ULP 位精确。

**CPU 对抗测试硬断言（遍历偏移 `0..511B` × 核数 `{1,2,4,40,48}` × 奇异 shape）**：
- `assert(L[0] == 0 && R[Kcores-1] == totalBytes)` 且 `R[c] == L[c+1]`（互斥且完备）。
- `assert((yAddr + R[c]) % 512 == 0)`（核间切点零 512B 伪共享）。
- 每次 DMA 钩子校验 `srcUbOff % 32 == 0 && dstOff + len <= totalBytes`；非 Pad 写额外校验 `(yAddr + dstOff) % 512 == 0 && len % 512 == 0`。
- 逐字节写计数 `writeCount[i] == 1`、前后 4KB 金丝雀无破坏、`memcmp(out, ref, totalBytes) == 0`（0 ULP 位精确）。

## 6. 单变量 A/B 拆包建议

- **包 A（稳健主力提分包：`S5A_TINY_VGATHER`）**：基于 `S3A` **仅合入 `CTD_TINY_GATHER` + 入口热冷 `static noinline` 隔离**，不碰中大 shape 与 `off32`。目标将 `T1–T5` 压至 `3.15–3.45 µs`，910B3 `verify` + 4-mode `mssanitizer` 全绿后直接提交 CANNJudge 拿确定性涨分。
- **包 B（激进破局探索包：`S5B_OFF32_SHIFTED_ROW`）**：基于 `S3A` **仅合入 `CTD_OFF32_SHIFTED`**（与包 A 解耦，先独立验证）。在 CPU 跑完 0..511B 对抗断言 + 910B3 `off32` 4-mode `mssanitizer` 0 ERR 并实测 `grid_1024x512 off32` 提速后，再单提交 CANNJudge 验证线上非对齐隐藏点安全与分值增量，双双通过后再合入终版。
