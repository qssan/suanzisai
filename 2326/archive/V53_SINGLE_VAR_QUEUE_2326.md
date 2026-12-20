# 2326 LayerNormV3 单变量消融队列（V53A–V53J）、路由体检与 910B 实机套件

> 更新日期：2026-12-17  
> 线上最优基线：**`V50_TURBO_SAFE172KB_SR2K_TINY256`**（50/50 PASS，**56.81 分**，Rank 128；T1–T5：`4.24 / 4.14 / 9.53 / 4.24 / 10.75 µs`，TBest：`3.57 / 3.58 / 4.28 / 3.56 / 4.11 µs`）  
> 策略原则：严格执行 16 次/天漏斗法则——每次只测 1 个纯净单变量补丁，正收益保留、负收益立扔，首轮验真后一键正交合包锁新基线（`V55`）。

---

## 一、10 个纯净单变量包全量核验总表（均直接基于 V50 构建）

所有包均已通过 5 项离线门禁：**BiSheng CCE 静态检查 + O2 84/84 + ASan+UBSan 84/84 + ASan+UBSan 88/88 + Fuzz 120/120 + 38 文件纯 LF `testzip() is None`**。

| 推荐首轮顺序 | 单变量包 | 核心单一改动 | 相对 V50 修改文件 | 峰值 UB | ZIP 大小 | SHA-256（前 12 位） |
| --- | --- | --- | --- | ---: | ---: | --- |
| 1 | `V53C_SINGLE_SCALAR_MTE2` | `TinyBf16` & `Batches` 标量 `gamma/beta` 改走 `MTE2 Load1D(..., 1U)`，消除 HBM 标量往返停顿（直攻 T5 `10.75 µs`） | `op_kernel/layer_norm_v3.h` | 165.1 KB | 61,812 B | `ed1f244e6ecd` |
| 2 | `V53H_SINGLE_TINY_PRE_MTE2` | Host 预计算 `baseGroups/extraGroups`（Tiny 复用 Cacheline-0 闲置 `statSlotBytes` 保持 64B 头），消除 `RunTiny`/`RunTinyBf16`/`WorkerRange` 首次 `MTE2` 前 3 次 U64 `DIV/REM` + 提前发射 `MTE2` | `op_host/layer_norm_v3_tiling.cpp`, `op_kernel/layer_norm_v3_tiling_data.h`, `op_kernel/layer_norm_v3.h` | 165.1 KB | 62,031 B | `fbc9cb17ee51` |
| 3 | `V53D_SINGLE_H18_1MB` | Host `dirGroupsFb >= 16` 多核直出门槛 `256 KB → 1 MB`（`Hidden13 -20.5 µs`） | `op_host/layer_norm_v3_tiling.cpp` | 165.1 KB | 61,854 B | `ad6db51fc104` |
| 4 | `V53E_SINGLE_WIDETILED` | `WideTiled` `MTE2_S` 前移 + `PIPE_V` 尾声 `VS 4→1` + 未缓存 FP32 `wtTile 8K→10K` + BF16 `maxCacheW 24K→32K`（`Hidden13 -16.8 µs`） | `op_kernel/layer_norm_v3.h` | 165.1 KB | 61,920 B | `930251b34342` |
| 5 | `V53I_SINGLE_ALIGNED_DATACOPY` | 消除 `Tiny/TinyBf16`（`mean/rstd`）、`Batches`（`mean/rstd/ws`）、`WideTiled`（`cacheB/rawIn`）、`RowVaryingVec`（`y/mean/rstd`）4 处 32B 对齐下多余 `DataCopyPad`，改走原生 `DataCopy` | `op_kernel/layer_norm_v3.h` | 165.1 KB | 62,095 B | `11570794af4a` |
| 6 | `V53F_SINGLE_SR_P2_OVERLAP` | `SplitReductionD` `SyncAll` 后 Phase-2 `rawG/rawB/rawIn` 预取与归约/`Sqrt` 重叠 + `tileMax 10240/7680`（`Bar 50→39`） | `op_kernel/layer_norm_v3.h` | 169.8 KB | 61,910 B | `d9ee184f7730` |
| 7（备选） | `V53A_SINGLE_TINY512` | `Tiny<T>` 覆盖宽度放宽至 `width <= 512`（保持 64B 快速 tiling 头） | `op_host/layer_norm_v3_tiling.cpp` | 165.1 KB | 61,874 B | `750b5a591adb` |
| 8（备选） | `V53B_SINGLE_CAP20K` | `Batches` 元素上限抬至 FP32 `20224` / 纯 FP16 `15360` | `op_kernel/layer_norm_v3.h` | 172.8 KB | 61,862 B | `5ee3f2e3bf19` |
| 9（备选） | `V53G_SINGLE_RV_CAP` | `RowVaryingVec` 上限 `10240/7680` + `LoadRvBatch` 重叠 | `op_kernel/layer_norm_v3.h` | 165.1 KB | 61,852 B | `835b0c740df8` |
| 10（备选） | `V53J_SINGLE_TINY_EARLY_STATS` | `RunTiny` / `RunTinyBf16` 中将 `mean`、`rstd` 的 `MTE3` 写出前移至各自计算完成瞬间，与后半段 `PIPE_V` 并行重叠 | `op_kernel/layer_norm_v3.h` | 165.1 KB | 61,874 B | `6b41652a7851` |

---

## 二、从 2323 910B 实机验证记录提炼的可迁移经验

1. **小/中形状 Scalar 占 `51–57%`，U64 `DIV/REM` 全堵在首次 `MTE2` 之前**（`2323/diagnostics_v78/DIAGNOSIS.md`）：  
   - 2323 `512×512 FP32` 抓出 99 次 `DIV` + 35 次 `REM`（1,980 cycles）全在首次 `MTE2` 前执行。  
   - 已落地为 **`V53H_SINGLE_TINY_PRE_MTE2`**。
2. **短段/非对齐 `DataCopyPad` 导致 MTE2/MTE3 占 `50–77%`**（`2323/diagnostics_v78/DIAGNOSIS.md`）：  
   - 已落地为 **`V53I_SINGLE_ALIGNED_DATACOPY`**（消灭 4 处 32B 对齐场景下误走 `DataCopyPad` 的热点）。
3. **910B 实板已验证的 4 个反直觉坑**：
   - 单靠 `noinline` 反而变慢（`0.974×`），真正降 I-cache 需要独立 TilingKey 物理隔离；
   - 单/双 tile 核加大 `TQue` depth / 双缓冲无收益（与 2326 `V44 PINGPONG -1.38 分` 一致）；
   - 盲目调低 Host 阈值会拖慢对齐形状，需配合 Device 端真实对齐判断；
   - 标量复写共享 UB 前必须显式 `PIPE_V → PIPE_S` 同步，且每核仅允许 1 个 `TPipe`。

---

## 三、V50 756 形状 Host 路由体检发现（留待 910B 实机 A/B 验证）

- `op_host/layer_norm_v3_tiling.cpp:199` 的 `(!p.bf16 && totalBytes <= 131072ULL)` 导致以下 `128 KB` 级中等形状因 `dirGroupsFb = 2` 或 `4` 仅开启 **2–4 核**（单核负载 `32–64 KB`），而非走 `16–32` 核 + `SyncAll`：
  - `FP32 16×2048`（2 核）、`FP32 32×1024`（4 核）、`FP16 32×2048`（2 核）、`FP16 64×1024`（4 核）。
- 已将这 4 个形状内置为 `2326/hidevlab_910b_kit/` 中的 `A1–A4`，待 2 天后 910B 实机直接 A/B 测出真实胜负线。

---

## 四、待 910B 实机恢复后的头号攻坚点：T3/T5（BF16 310 次 `PipeBarrier`）

- 当前 T3（`9.53 µs` vs TBest `4.28 µs`）与 T5（`10.75 µs` vs TBest `4.11 µs`）慢于最优解 2 倍以上，根因是 `RunTinyBf16` 为严格逐列串行 BF16 舍入（避免此前非串行求和的 `61.46%` WA），在 `width = 48` 上产生 **310 次 `PipeBarrier<PIPE_V>()`**。
- 实机压测与 `msprof` 采数脚本已同步至 `2326/hidevlab_910b_kit/`，2 天后拿到 HiDevLab 910B 直接 `git pull && bash 2326/hidevlab_910b_kit/run_910b_bench.sh <code_dir>` 即可开跑。
