# 2326 LayerNormV3 避坑指南（CE / RE / WA 实战经验总结）

> 汇总 Atlas A2（Ascend 910B，CANN 9.1.0，BiSheng CCE）下 `LayerNormV3` 实机踩坑与防线，交付任何新版本前须逐条核对。

---

## 一、CE（编译错误）避坑清单

1. **禁止增量覆盖时残留旧版本文件（真实踩坑：V49 首提 CE）**
   - **现象**：仅覆盖相对 V47 的 2 个改动文件到 V48 目录，残留了 V48 的 `op_kernel/layer_norm_v3.cpp`（仍引用已删除的 `NsLayerNormV3::LayerNormV3Fast`），触发 `CompileStage.INFERCHANNEL` 报错 `no member named 'LayerNormV3Fast'`。
   - **防线**：每次提交前用 `diff -ru` 严格比对**上一轮已提交目录**与新版本，替换全部差异文件，或直接整包覆盖 `code/`（38 文件纯 LF）。

2. **BiSheng CCE 编译器红线（提交前必跑 `check_bisheng_cce.py`）**
   - 整个工程仅允许**唯一一个** `REGISTER_TILING_DEFAULT(...)`（多注册直接报 `EB0500`）。
   - Kernel 侧**严禁使用 C++ Lambda 表达式**。
   - Kernel 所有设备端成员函数与辅助函数必须显式标注 `__aicore__`。
   - 禁止 `unsigned <-> float` 直接强转（统一经 `int32_t` 或 `static_cast<float>(static_cast<int32_t>(...))` 规避 CCE 代码生成异常）。
   - Kernel 侧禁止调用 `sqrtf`、`fabsf` 等标准库标量数学函数。
   - 压缩包必须以 `code/` 为根目录、保持 38 个文件且**全纯 LF 换行符**（禁止 `\r\n`）。

---

## 二、RE / 静默内存踩踏（910B 物理 UB 与同步铁律）

1. **物理 UB 192 KB 硬上限必须做全宽度数学扫描（真实踩坑：V49 隐藏点 WA）**
   - **现象**：V49 将 `bf16CapDyn` 提到 `12288` 且未限制 `maxBatchRows`，在 `w=48..256` 时 `rowsPerBatch` 飙到 `255`，导致 `bf16TransElems = rowsPad * bf16MaxCols` 爆炸，总 UB 达 **`254.00 KB > 192 KB`**；T1–T5（4 行）未触发，但隐藏点直接踩踏 WA。
   - **防线**：
     - 任何改动 `batchCap*`、`wtTile`、`maxCacheW`、`tinyElemCap`、`rowsPerBatch` 后，必须用 Python 脚本穷举扫描 `w = 1..65536` 全组合，硬性要求 **`maxUB <= 180 KB`**（留足 12 KB 硬件/系统裕量）。
     - BF16 `Batches` 必须保留 `maxBatchRows = 64U` 保护。

2. **跨核同步与缓存行对齐铁律**
   - 跨核同步**仅允许使用 `SyncAll<true>()`**；绝对不能在非全核分支内调用 `SyncAll`，所有启动核（`0..p.cores-1`）必须无条件到达。
   - 多核直写 `mean`/`rstd` 时，`rowUnit` 必须保证每核起始地址 **32B 对齐**（FP32 至少 8 行、FP16/BF16 至少 16 行），杜绝跨核伪共享覆盖。
   - UB 内所有 `LocalTensor` 偏移必须 **32B 对齐**；`SetFlag` / `WaitFlag` 必须严格 1-to-1 配对，禁止提前 `return` 跳过配对。

3. **向量规约与缓冲复用防重叠（真实踩坑预防：V54 `VecRowSum` 10K 瓦片）**
   - `WholeReduceSum` 折叠阶段若 `full > 128`（如 `wtTile = 10240`, `full = 160`），`Add(work, work, work[64], full - 64)` 会发生 `dst[64..95]` 与 `src[64..95]` 重叠踩踏！必须先 `Add(work, work, work[128], full - 128)`，再 `PipeBarrier<PIPE_V>()`，再 `Add(work, work, work[64], 64)`，且 `tail` 暂存位放在 `work[256]`。

---

## 三、WA（精度/冒险错误）避坑清单

1. **`PIPE_V` WAR/RAW 冒险必须插 `PipeBarrier<PIPE_V>()`（真实踩坑：V49 `SplitReductionD`）**
   - **现象**：V49 在 `SplitReductionD` Phase-1 中，`VecRowSum(wsBuf, y32, ...)` 后紧接 `Mul(y32, y32, y32, n)`，缺少 `PipeBarrier<PIPE_V>()`，当 `n <= 64` 时 `VecRowSum` 内部无屏障，导致 `Mul` 覆写仍在读取的 `y32`（WAR 冒险）。
   - **防线**：凡 `PIPE_V` 上前一条指令读取某张量、后一条指令立即就地覆写该张量，且前一条指令不保证内部屏障时，必须显式补 `PipeBarrier<PIPE_V>()`。

2. **BF16 黄金标准严格等价约束（真实踩坑：V13_A 61.46% WA & V51 隐藏点 WA）**
   - CANNJudge 2326 的 BF16 黄金标准是官方基线 `repo/2326` 的**逐元素顺序 BF16 舍入**（`Round(total + x[i])`、`Round(sum / width)`、`Round(x - mean)`、`Round(d * d)`、`1.0f / sqrt(var + eps)`）。
   - 任何 FP32 `WholeReduceSum`、树形 `TREE_BF16` 规约、或 `Reciprocal`/`Rsqrt` 近似都会在 T3 或隐藏点触发大面积 WA。
   - `TinyBf16` 宽度上限保持 `width <= 64`（V51 扩到 `128` 已实机证实触发隐藏点 WA）。

3. **避免在 `PIPE_S` 直接调 `__gm__` `GetValue(0)`（性能陷阱：T5 慢 1.22 us）**
   - 标量 `gamma`/`beta` 直接调 `gamma.GetValue(0)` 会触发同步 HBM 读停顿（单次 ~500–600 ns，两次 ~1.2 us）；应统一通过 `Load1D(scales/biases, ..., 1U)` 走 `MTE2` 与 `input` 并行加载进 UB，再 `Sync<HardEvent::MTE2_S>()` 从 UB 读取。

---

## 四、交付前 "Assume-RE" 必检清单

每次打包提交 `.zip` 前，默认假设当前版本存在隐藏 RE/WA，必须全部通过以下 6 项方可交付：
1. `python3 check_bisheng_cce.py <code_dir>` -> **PASS**
2. Python 数学 UB 扫描（覆盖全部路径与 `w = 1..65536`）-> **`maxUB <= 180 KB`**
3. `test_harness.cpp` O2（84 用例）-> **84/84 PASS**
4. `test_harness.cpp` ASan + UBSan（84 用例）-> **84/84 PASS，零越界/零未定义行为**
5. `test_v45_newpaths.cpp` ASan + UBSan（88 新路径用例）-> **88/88 PASS**
6. `stress_fuzz_v41.cpp`（120 边界/奇异形状随机压测）-> **120/120 PASS**
