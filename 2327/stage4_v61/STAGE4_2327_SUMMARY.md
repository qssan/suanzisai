# 2327 Stage 4 交付与实机复测

两个包均从 S3B 成品直接构建。母包 SHA-256 为 `a8716e16072fa174d978d3a607f8105b6667994be7df2a0fcb15a7eb282abeb3`。以下 S4 数字是 CPU 模拟计数，未在 910B3 计时、编译或跑 sanitizer。

|候选|字节|SHA-256|相对 S3B 的 Git 行差异|
|---|---:|---|---|
|2327_S4A_ZERO_TPIPE_ALLDTYPE_CLEAN38.zip|80,670|a03bf74656d7bab9e8def43e5d7a48cfadf7c186fbf9381454a7207c7ab7b2a2|+157 / −50|
|2327_S4B_NO_SYNCALL_AND_DENSE_VEC_CLEAN38.zip|80,947|67c25ec9309059a999d6f5e88778f04ceb92f946aa047bd5652bc41caa41a071|+188 / −58|

仅改 `code/op_host/multilabel_margin_loss_tiling.cpp`、`code/op_kernel/multilabel_margin_loss.cpp`、同名 .h。按此顺序 A 为 +4/−1、+1/−1、+152/−48，B 为 +7/−3、+1/−1、+180/−54。计数采用 `git diff --no-index --numstat`，Python difflib 对重复行的配对略有不同。

## 诊断

- `xray_910b3/stage3_910b3_results/STAGE2_GATE_REPORT.md` 的 2327 表显示 S3B 代理 T1–T5 分别快 4.0%、8.1%、5.1%、10.0%、10.6%。线上方向相反，尚无线上 shape、标签、二进制或逐核计数。不能用本地代理认定线上回退必由同一个函数造成。
- `bench_2327_xray.cpp:11–12,40–44` 的 dup_oob 是 4×16 FP32 none，标签 [1,1,17,-1,…]，只有一个合法目标，权重 2。v47.0 头文件 4913–4989 对 C=16 多行走向量广播，S3B 4587–4641 落入标量分支，逐行建表且逐目标扫描，XRAY_REPORT 的 scalar 从 0.522 到 0.686，vec 从 0.040 到 0.001。I$ miss 反而从 10.0% 到 1.1%。这比单纯归因于 I$ 更符合观测。
- B256_t150_fp16 是 32×256 mean。S3B host 152–175 和头文件 4170–4181 要求 capB≥2 才走多核 FastBatch。32 核每核仅一行，实际 key 10 RowFast，根本不执行 2564 行 denseFirst。150 个不同目标，min(150,106)>48，1532–1538 行进入排序。PB 与 S3B 都是 32 核、一次收尾同步，I$ 10.2%→10.5%。S3A 已慢 2.26 µs，S3B 再慢 0.40 µs，现有聚合指标不能将 2.66 µs 分配到单条指令。流水线比例允许重叠，余量不能等同 SyncAll。
- `2327_S3B/elf_audit.json` 第一份设备 .o 的 key 3/4/5 入口为 1604/5948/6324 B，6–8 为 51668–53756 B，9–11 为 59808–62248 B，0–2 为 73364–76448 B。M16384_t200 的 I$ 仅 0.8%，scalar 却达 62.3%。S3B 788–824、884–894 逐 tile 复扫同一标签，优先减少重复访问。

## 实现与收益假设

**S4A** 的 host 152–179 保留单核、1≤N≤16、1≤C≤128、1≤K≤512、NC/NK≤512。三种 dtype 统一在 C≤16 或 C≤64 且 K≤4、NC≤256 时走 key 3。K 是标签宽度，不能用有效标签数替代。该 key 单独复用 tile 字段传元素字节数，其他 key 不变。A 头文件 4615 起共享一份 FP32 计算体，16 位输入成对读取并展开，奇尾单读。UB 起址 256/2304/4352/6400/6656，最多 256 个展开元素，末址不超过 7680 B。沿用 S3B 的裸 DMA、MTE2→S→MTE3→S、HalfWord 和 BF16 位转换。无 TPipe、无 InitBuffer，最大局部数组 16 项。单一目标只遍历一次负类，重复按计数加权，异常走冷精确函数。

标准 K=C 的 T3–T5 仍用一次 InitBuffer 的向量核，避免标量 C×t。A 4906–4946 将 32B 对齐的 padding 清零交给 Duplicate，前两个目标和重复标记打包缓存。1417 起 RowFast 用 512 位位图避免首次命中回读 cnt，负截断仍由实际扫描决定。拆分 SortPairs32、RowFast、EvalBatchRowExact、ProcessBatchChunk、RunParHistIntraRow 五个函数。入口大小和调用开销须用 S4 ELF 复核。

**S4B** 增加不等长行合并，行数 2–16、最多 16 个不同目标，缺项写零并跳过 id 读取（头文件 4999）。779–835、906 起在首轮完整扫描记录标签所在 4096 列 tile，最多八块，空块跳过标签扫描，保留负类运算和 counts 输出。标签双读有奇尾保护。host 60–66 与核内工作量规则同步，mean/sum 在 NC≤65536 时 C=256..511 每 512 元素一核，C=512 每 2048 元素一核。none 在 128≤C≤512、输出分组≥12 且至少占目标核数四分之一时扩展直写。对齐直写从 4525 行返回，多核 mean/sum 仍保留一次必要 SyncAll 和 512 B 槽位。

|40 核模拟，版本顺序 S3B / S4A / S4B|计数|
|---|---|
|T3 / T4 / T5 标量 GetValue+SetValue|39→27→27 / 344→64→64 / 85→61→61|
|T4 向量调用 / 屏障|19→27→27 / 8→9→9|
|4×64 FP32 不等长行屏障|21→21→11|
|B256_t150_fp16 标量访问 / 核数|15361→10497→8881 / 32→32→16|
|B512_t2_fp32 DMA / 屏障|66→66→34 / 128→128→64|
|B512_t16_bf16 核数 / 屏障|16→16→8 / 496→496→248|
|M16384_t200_fp32 集中 / 打散标签标量访问|107841→107841→57041 / 107841→107841→91841|
|96×256 FP32 none 核数 / workspace / SyncAll|40→40→12 / 143360→143360→0 B / 1→1→0|

预期 A 降低小核标量开销，B 主攻 M 和中等批量同步。计数为所有核合计，SyncAll 为单核最大值，裸指针读写不计入 GetValue/SetValue。B 减核可能增加单核工作量，T4 额外向量调用、key 3 体积、稀疏 B512 和散布 M 均需单测。建议同机交替测 S3B、A、B，先核对精度和 memcheck/racecheck，再看多次中位数。B256 门槛为低于 24.66 µs，dup_oob 低于 6.38 µs，同时要求 R/M 不回吐。上述门槛尚未实测。

## 复验

在本目录执行以下命令。已有同名 ZIP 时仅比对内容，拒绝覆盖。

```powershell
python -B -X utf8 run.py --parent
python -B -X utf8 run.py --publish
python -B -X utf8 run.py --bold --publish
```

每包从 ZIP 读回，38 文件、code/ 根、0 CR、无补丁残留、CRC、唯一注册、12 keys、check_bisheng_cce.py 均通过。MSYS2 g++ C++20 对照真实 v47.0，另对新增 kind 13–16 做独立直接公式校验。三版各 10,424 例、11,537,803 个计数值零差异、25,628 个 y 通过。覆盖三 dtype、三 reduction、C 1–64、空标签、重复、非法值、负截断、非有限数、奇宽、跨 tile 和非对齐。A/B 的 FP32 分别有 15/16 个输出与 PB 相差 1–2 ULP，max |Δ|/max(1,|PB|) 为 1.51116e−7 / 1.95344e−7，FP16/BF16 无位差。模拟 UB 峰值 130624 B。原始数据见 S3B、A、B 目录的 metrics.csv 和 diff.log。CPU 模拟不覆盖真实流水线、栈溢出或设备编译。
