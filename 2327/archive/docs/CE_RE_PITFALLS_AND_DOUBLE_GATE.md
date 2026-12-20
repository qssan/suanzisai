# Ascend C++ (910B / CANN 9.1.0) CE / RE 避坑指南与强制双门禁规范

适用于 `2327 MultilabelMarginLoss` 及同系列昇腾算子赛开发。所有提交包在上传 CANNJudge 前**必须**完整通过下述 Pass 1（Anti-CE）与 Pass 2（Anti-RE + ASan）双门禁。

---

## 1. CE（编译失败）高频避坑清单

1. **禁止 Device 侧 Lambda 表达式**
   - 昇腾毕昇编译器（`bisheng`）对 `__aicore__` 内的 C++ lambda 支持受限，极易触发前端或后端 ICE/CE。
   - **规范**：Kernel 中 Lambda 数量必须为 `0`，一律改用 `__aicore__ inline` 成员函数或静态辅助函数。
2. **禁止 Device 侧使用 `std::`**
   - Kernel 头文件/源文件中不得出现 `std::min` / `std::max` / `std::swap` 等标准库符号。
   - **规范**：`std::` 出现次数必须为 `0`，统一使用手写内联模板（如 `MinU32`、`MaxF32`）。
3. **禁止裸 `DataCopy`，统一使用 `DataCopyPad`**
   - 裸 `DataCopy` 要求严格 32B 对齐，面对奇数 `C`、非 32B 对齐行步长或 `fp16`/`bf16` 边界时极易出错或触发编译/运行时异常。
   - **规范**：所有 GM ↔ UB 搬运统一走 `DataCopyPad`（裸 `DataCopy` 计数必须为 `0`）。
4. **禁止 `f` 后缀 C 数学函数（如 `fabsf` / `sqrtf` / `fmaxf`）**
   - Device 端不一定提供标准 `<cmath>` 的 `f` 后缀符号。
   - **规范**：`f`-suffixed C-math 计数必须为 `0`，优先使用 AscendC 向量指令或基于位运算/IEEE-754 的内联实现。
5. **禁止无符号整型直接强转浮点（`unsigned -> float/double`）**
   - 910B 标量单元无原生 `uint32/uint64 -> float` 指令或易触发编译器/精度坑。
   - **规范**：先显式转有符号（如 `static_cast<float>(static_cast<int32_t>(v))`），无符号直接转浮点计数必须为 `0`。
6. **禁止使用 `AscendC::CumSum`**
   - 不同 CANN 版本接口/约束差异大，易 CE 或精度异常；统一使用手写确定性前缀和（如零拷贝 `PrefixSum64Dual`）。
7. **控制 Kernel 内联代码体积，防止编译超时或指令缓存爆炸**
   - 单个 TilingKey 对应的内联 `Run()` 估算行数严格控制在 **`<= 15,000` 行**以内（当前 `v38.0` 为 `12,647` 行）。
   - **有效手段**：按执行路径拆出独立 `SCH_MODE` 与模板参数 `kPath`（如 `kPath=1U` 专攻 `FastBatch`、`kPath=2U` 专攻 `SingleTileRowFast`、`kPath=3U` 专攻 `MultiTileWide`、`kPath=0U` 兜底），利用 `if constexpr` 裁剪死分支。
8. **严格保持工程结构与行尾格式**
   - 与原始模板保持**精确 38 个文件结构**，不增删无关构建脚本。
   - `op_kernel/` 与 `op_host/` 下所有文件必须为**纯 LF（`\n`）且带末尾换行**，严禁混入 CRLF（`\r\n`）。
9. **全路径 `-Wall -Wextra -Werror` 零警告**
   - 不仅要编译 `op_kernel` 所有 `kPath` 模板实例化与 `SmallTinyLoss<float/half/uint16_t>`，还**必须**在 mock host 环境下对 `op_host/multilabel_margin_loss_tiling.cpp` 做 `-std=c++17 -Wall -Wextra -Werror` 检查，确保 0 警告。

---

## 2. RE（运行失败 / 精度错误 / 性能崩塌）高频避坑清单

1. **栈数组容量必须覆盖路径最大 `C`（v38.0 实锤拦截案例）**
   - **事故根因**：`SmallTinyLoss` 支持 `C <= 256`，但其精确回退分支 `ExactRange` 曾声明 `float otherReg[64];`。当 `64 < C <= 256` 且遇到 NaN/Inf/半精度平局回退到 `ExactRange` 时，发生栈缓冲区溢出（`SIGSEGV`）。
   - **教训**：所有定长栈数组必须按该路径可达的最大 `C` 分配（已修复为 `float otherReg[256];`），并专门编写 `C=128/256` + NaN 用例跑 ASan 回归。
2. **多核 Workspace 槽位必须保持 512B 对齐防 L2 伪共享（v34.0 现网实锤）**
   - **事故根因**：`v34.0` 尝试缩小 `wsSlots`，引发 910B 多核 16-way L2 cacheline 伪共享，现网得分从 `32.06` 跌至 `31.91`；`v35.0` 恢复 `512B wsSlots`（`kFastSlotWords = 128U`）后分数立刻回升至 `32.43`（后至 `32.61`）。
   - **规范**：多核归约/同步槽位**严格保持 512B（`128 * 4B`）步长**，不得轻易压缩。
3. **UB 峰值严格留足余量（`Peak UB <= 140 KB`）**
   - Ascend 910B 单核 UB 为 192 KB，需为系统/栈/对齐留出充足安全垫，当前 `v38.0` 稳定在 **`127.56 KB`**。
4. **同步与流水线停顿（`V_S` / `S_V` / `PipeBarrier`）**
   - 标量读取向量结果（`V_S`）代价极高；可通过把有限性检查等结果写入 `swork` 延迟到尾部统一检查来消除热循环中的 `V_S` 停顿（`v36.0` 核心收益来源）。
   - 移除无数据依赖的冗余 `S_V`，但任何跨流水线读写仍必须成对严格同步，避免偶发竞态 WA。
5. **多 Tile / 奇数 `C` / 异构核数边界（4x8191 等）**
   - `C` 非 32B/64B 倍数、跨 2/3/4 tile 切分、多核协作同一行（`intraRow`）以及 `reduction = none/mean/sum` 组合极易隐藏越界或死锁。
   - **规范**：每次改完多 tile 或同步逻辑，必须跑 `3/4-tile` 压测（如 `4x16384`）与**异构 2-tile 奇数 `C` 压测（`4x8191`，40 核，mode 0/1/2）**。
6. **避免盲目减少并行核数或以大向量拷贝换 Barrier**
   - 实测表明：在 `16x64`/`16x128` 上，16 核 `RowFast` 远快于 1 核 `SmallTinyLoss`（快 2~3 倍）和 8 核 `FastBatch`；在 `C=4096` 上，用额外 `Duplicate(4096)+Add(4096)` 换取减少 `PipeBarrier` 反而更慢。所有优化以实测/仿真数据为准。

---

## 3. 提交前强制双门禁检查清单（Mandatory Double Gate）

### Pass 1：Anti-CE 静态与编译检查
- [ ] 精确 38 文件目录结构与基线一致
- [ ] `op_kernel/` 与 `op_host/` 纯 LF + 末尾换行
- [ ] 0 device lambdas / 0 `std::` / 0 裸 `DataCopy` / 0 `f`-math / 0 `CumSum` / 0 unsigned→float 强转
- [ ] 估算内联 `Run()` 行数 `<= 15,000`
- [ ] Kernel 全 `kPath` 实例化 + `SmallTinyLoss`（`fp32/fp16/bf16`）`g++ -std=c++17 -Wall -Wextra -Werror` **0 警告**
- [ ] `op_host/multilabel_margin_loss_tiling.cpp` `-Wall -Wextra -Werror` **0 警告**

### Pass 2：Anti-RE 正确性、压测与 ASan 检查
- [ ] Peak UB `<= 140 KB`
- [ ] 标准正确性套件 `300 / 300 PASS`
- [ ] 极端对抗压测 `5,670 / 5,670 PASS`（覆盖 `SmallTinyLoss` 与 `kPath=0..3`、NaN/Inf/平局/全 -1/重复标签/越界标签）
- [ ] **5x AddressSanitizer (`-O1 -g -fsanitize=address`) 全部 `RC=0`**：
  1. 主提交包全量基准与正确性
  2. 保底回退包全量基准与正确性
  3. 3/4-tile 极端大 shape 压测（`4x16384`）
  4. 异构 2-tile 奇数 `C` 对齐压测（`4x8191`，40 核，mode 0/1/2）
  5. `SmallTinyLoss::ExactRange` `C=128 / 256` NaN 回退栈边界回归测试
