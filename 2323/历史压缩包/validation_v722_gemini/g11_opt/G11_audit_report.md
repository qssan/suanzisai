# G11 离线优化审计报告（2323 ConfusionTransposeD）

**基线主干**：`ConfusionTransposeD_2323_V718_CODEX_G4.zip`（GitHub commit `85eebba6dc40ed6c4ee3c49366ca5b3236d76135`）  
**工作目录**：`2323/validation_v722_gemini/g11_opt/`  
**补丁**：`G11A_KEY10_BYTE_MERGED_SEED.patch`（72 行，修改 `BytePlan` L363–371 + `FlatByteGather` L585/L628，与 G5A–G10A 全部 7 份补丁 `--fuzz=0` 100% 零冲突）

## 1. 优化动机与实测定位

在 Key 10（`CTD_BYTE` / `FlatByteGather`）中，`descriptor_5x819_dt4`（`3.91–3.94 us`）、`descriptor_5x820_dt4`（`3.60–3.75 us`）、`descriptor_17x241_dt4`、`descriptor_33x127_dt4`、`mat_33x63_dt4` 等 2D 奇数行宽字节转置因 `seed % 8 != 0` 或 `seed > 64` 未命中 `p.kind == 2`（整数倍增 seed），被迫跌入 `p.kind == 0` 通用浮点除法路径：
- 额外分配 3 块 4 KB 浮点/整型暂存缓冲（`position / quotient / integer`，合计 **`+12,288 B` UB**）；
- 每 1024 字节分块执行 10+ 条串行浮点 `Muls / Cast(CAST_FLOOR) / Add` 与 `PipeBarrier<PIPE_V>()`。

## 2. G11A 改动摘要

为 Key 10 增加 `p.kind == 3`（2D 合并组整数 seed + 尾部 `Adds`）快路径：
- **Host（`BytePlan`）**：当 `p.axisCount == 2 && (row % 8) != 0` 时，取 `mg = 8 / (row & -row) ∈ {2, 4, 8}`，使 `ms = mg * row` 严格为 8 的倍数（对应 `int32_t` 索引严格 32B UB 对齐）；当 `extent[0] >= mg && ms <= 288` 时设置 `f.kind = 3`，并将浮点暂存 `scratch` 清零。
- **Kernel（`FlatByteGather`）**：`p.kind == 3` 时跳过 `position/quotient/integer` 三个 `InitBuffer`，仅用标准 AscendC 高层接口 `SetValue` + `RepeatOffsets` + 尾部单次 `Adds` 构建完整索引表，零裸内建指令、零浮点运算。

## 3. 500 例回放对比（12 例精准降本，0 回归）

| 用例组 | 例数 | Key | 索引构建变化 | 峰值 UB 变化 |
| :--- | :--- | :--- | :--- | :--- |
| `descriptor_5x819_dt4_off{0,32}` | 2 | `10` | 浮点除法 4 块 -> 40 标量 + 8 次整数 `Adds` | `53,248 -> 40,960 B (-23.1%)` |
| `descriptor_5x820_dt4_off{0,32}` | 2 | `10` | 浮点除法 5 块 -> 40 标量 + 8 次整数 `Adds` | `53,408 -> 41,120 B (-23.0%)` |
| `descriptor_17x241_dt4_off{0,32}` | 2 | `10` | 浮点除法 5 块 -> 136 标量 + 6 次整数 `Adds` | `53,408 -> 41,120 B (-23.0%)` |
| `descriptor_33x127_dt4_off{0,32}` | 2 | `10` | 浮点除法 5 块 -> 264 标量 + 5 次整数 `Adds` | `54,208 -> 41,920 B (-22.7%)` |
| `mat_33x63_dt4_off{0,32}` | 2 | `10` | 浮点除法 3 块 -> 264 标量 + 4 次整数 `Adds` | `33,088 -> 20,800 B (-37.1%)` |
| `mat_13x65_dt4_off{0,32}` | 2 | `10` | 浮点除法 1 块 -> 104 标量 + 4 次整数 `Adds` | `18,688 -> 8,512 B (-54.5%)` |

同时在全量 18,632 例 `regression` 中，省下的 12 KB 暂存空间额外让 **57 例** UB 边界字节转置成功晋升 Key 10（`Key 10: 3256 -> 3313`）。

## 4. RE 风险双遍复查

1. **零裸内建指令**：仅使用标准 AscendC `SetValue`、`SetFlag/WaitFlag(S_V)`、`RepeatOffsets`、`Adds`、`PipeBarrier<PIPE_V>()`，零 lambda、零 `std::`、零新 `TPipe`、零新 Key。
2. **32B UB 对齐与越界守卫**：`unit = mg * row` 必为 8 的倍数（`unit * 4` 严格 32B 对齐）；显式守卫 `extent[0] >= mg` 确保 `copies >= 1` 且 `tail = total - unit * copies < unit`，尾部 `Adds` 读 `[0, tail)`、写 `[copies * unit, total)` 绝不越界；`total <= 16384` 确保 `copies * delta <= 32768 << INT32_MAX`。
3. **正交性**：对 `G_COMBO_7`（G5A–G10A 合集）执行 `patch --dry-run -p1 --fuzz=0` 零冲突通过。

## 5. 全量离线门禁结果

- `check_bisheng_cce.py`: **PASS**
- `regression`: **18,632 / 18,632 PASS**（`Key 10: 3256 -> 3313`, `MAX_UB=192512`, `MAX_DMA_BLOCKS=4095`）
- `replay500`: **500 / 500 PASS**（12 例省去 10–12 KB 浮点暂存与浮点除法，0 回归）
- `extended`: **10,080 / 10,080 PASS**（`MAX_UB=192512`）
- `stratified`: **528 / 528 PASS**（`MAX_UB=192512`）
- `dtype_specialized`: **11 / 11 PASS**（DT=0,1,2,3,4,6,7,8,9,10,27，`MAX_UB=192512`）
