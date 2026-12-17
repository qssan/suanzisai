# ConfusionTransposeD (2323) 工作交接增量文档（2026-12-18）

> **衔接基线**：`HANDOFF_2026_12_17.md`（当前线上最高 **`V730_V727_G10A` — 50/50 PASS，`59.02` 分，Rank 265**）
> **本轮目标**：在不碰 `SelectGridHost` / `GridTranspose` 的前提下，补齐明日 CANNJudge 5 枪漏斗合包工具链（`V731`–`V735`）、910B3 非 Grid 预研候选（Key 10 `K10A`/`K10B`、Key 4 `RawSmallGather` 紧缩）以及 2 天后 910B3 到位解封 `CTD_GRID` 的极速定位套件。

---

## 一、核心源码审计结论（修正与避坑）

1. **`V730` 的 `TQue<..., 1>` + `InitBuffer(in, g.depth=2)` 安全性终审（安全）**：
   - AscendC 中 `TQue<..., 1>` 约束的是逻辑在途深度（`EnQue` 未 `DeQue` 数 `<= 1`），`InitBuffer(..., 2, size)` 是物理 Double Buffer 槽数；`V730` 的 `GridTranspose` 为严格单在途循环，**不存在队列越界风险**。
   - **唯一红线**：未来解封 `CTD_GRID` 若改回 `V716_H2` 的“双在途预取循环”，必须同步将 `TQue<..., 1>` 改为 `TQue<..., 2>`。
   - **UB 紧边界**：`V730` 在 `slots == 4` 时 `budget = p.tileBytes * p.slots` 可达 `192,512 B`（188 KB），在拿到 910B3 ACL 日志前严禁盲动 `SelectGridHost`。
2. **Key 13 `wSeg=14162` 属于软仿统计假象**：
   - `CTD_SOFT_MOCK` 模式下 Key 13 回退 `FlatRowGather`（按行写 `count` 段）；910B 真机走 `RawMergedRows`，已是单次连续 `RawWrite(y, out, 1, total)`（`wSeg = 1`）。
   - 真正存在真机碎写的是 **Key 8 (`RawRows`)**（由 `V734`/`G12A` 解决，写段 `3,897 -> 41`）和 **Key 4 (`RawSmallGather`, `height != rows`)**（已设计复用 `in` 缓冲零额外 UB 紧缩方案 `K4A`）。
3. **`V728_A1_160KB_NO_5HD`（仅 6 行 `SelectGridHost` 改动即 RE）疑点重排**：
   - **P0 — `I-3`**：`width: 128 -> 256` 令非 2 次幂 `run ∈ {6, 12, 20, 28}` 跨过 `maxTableRows`，第 2 轮 `q > 0` 传入非 32B 对齐 `srcBaseAddr = q * run`。
   - **P0 — `I-2 / I-5`**：`budget` 强锁 `160 KB`，在 `slots == 2`（`extentLast > 1024`，`A1` 上限 128 KB）或 `16–48 KB` 小矩阵区间把新形状拉入 `CTD_GRID` 或升至 `depth = 2`。
   - **P1 — `I-4`**：`ByteGrid` `width ∈ (128, 256]` 尾部残行跨度放大。
   - **P2 — `I-1`**：`multiTile`（`waves == 1 && pack >= 2`）触发 `depth = 2`。

---

## 二、明日 CANNJudge 16 次/天漏斗执行序列（前 5 枪）

| 枪次 | 版本包 | 相对 `V730` 改动文件 | 准入条件与预期 |
| :---: | :--- | :--- | :--- |
| **第 1 枪** | `V731_V730_G7A_RECT_FIT.zip` | 仅 `.h`（Key 2 `G7A`） | 已归档；测得 `S1 > 59.02` 保留 |
| **第 2 枪** | `V732_V730_G5B_NLAST_FUSE.zip` | 仅 `.h`（Key 7 纯净 `G5B`，零 `dualCopy_`） | 待同步归档；测得 `S2 > 59.02` 保留 |
| **第 3 枪** | `V733_V730_G7A_G5B.zip` | 仅 `.h`（`V731 + V732` 零冲突合包） | `S1 > 59.02` 且 `S2 > 59.02` 时提交，冲刺 `60+` |
| **第 4 枪** | `V734_V730_G12A_KEY8_COMPACT.zip` | 仅 `.cpp`（Key 8 `G12A` 行紧缩） | 单变量验真；测得 `S4 > 59.02` 保留 |
| **第 5 枪** | `V735_V730_G7A_G5B_G12A.zip` | `.h` (`V733`) + `.cpp` (`V734`) | 第 3、4 枪均正收益时一键合包锁非 Grid 最高基线 |

---

## 三、本轮新增脚本与工具资产索引（目标目录 `2323/validation_v722_gemini/`）

| 文件名 | 用途 | 适用阶段 | CANNJudge 许可 |
| :--- | :--- | :--- | :---: |
| `build_pack_v733.py` | `V731 + V732` 三路无重叠合包 + 零 `dualCopy_` 审计 + 双门禁 + 38 文件纯 LF 打包 | 明日第 3 枪 | **可提交**（门禁通过后） |
| `build_pack_v734.py` | `V730 + G12A` 重贴补丁 + Grid 函数 0-diff 校验 + 双门禁 + 38 文件打包 | 明日第 4 枪 | **可提交**（门禁通过后） |
| `build_pack_v735.py` | `V733 (.h) + V734 (.cpp)` 正交终极合包 + 全红线审计 + 双门禁打包 | 明日第 5 枪 | **可提交**（门禁通过后） |
| `build_pack_k10a.py` | Key 10 `K10A`（`TPipe` 内 `scratchWords 1024 -> 2048`，UB 封顶 172 KB） | 离线预构建 / 910B3 A/B | **先过 910B3 实测** |
| `build_pack_k10b.py` | Key 10 `K10B`（零 `TPipe` `RawByteGather`，支持 `--with-k10a` 与 `--align32-cast`） | 离线预构建 / 910B3 A/B | **严禁盲交，须 910B3 0-ACL** |
| `build_pack_k4_compact.py` | Key 4 `RawSmallGather` 复用 `in` 缓冲紧缩（支持 `--enable-vec-compact` 路径 B） | 离线预构建 / 910B3 A/B | **严禁盲交，须 910B3 0-ACL** |
| `build_v728_split_910b3.py` | 将 `V728` 相对 `BISECT_A1` 的 6 行拆成 `ONLY_160KB` / `ONLY_W256` / `ONLY_MULTITILE` | 910B3 P0 解封诊断 | **严禁提交 CANNJudge** |
| `run_ctd_910b3.cpp` | 910B3 轻量 `aclnn` 执行器（全 11 dtype、`yBias` 注入、前后 512B 金丝雀越界检测） | 910B3 实机压测 | 仅实机测试工具 |
| `bench_k10_910b3.py` | Key 10 18 例逐位精度（含 `4097` 等非 256B 尾）+ 4 模式 `mssanitizer` + 正反双轮 `msprof` | 910B3 P1 筛选 | 仅实机测试工具 |
| `repro_grid_v728_910b3.py` | 含 `I-1`/`I-2`/`I-3`/`I-5` 精准构造形状的 `BISECT_A1` vs `V728` 自动抓 `plog` / `mssanitizer` 脚本 | 910B3 P0 解封诊断 | 仅实机测试工具 |
