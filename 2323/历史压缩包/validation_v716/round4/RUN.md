# 第四轮 · 执行说明

解压到空目录，阅读 BRIEF.md 和 QUEUE.csv。Python 3.10+、g++ -O3 -std=c++17，保留断言。以下命令在解压后的根目录执行，禁止运行历史附件自带的外部脚本。校验输入文件后再加载，检查候选源码差异后再编译。仅本地 2323 隔离区可写。

```text
python sweep.py check
python rebuild.py matrix
python day.py diff M1111
python rebuild.py T02a H05D H06D
python day.py diff T02a
```

sources.zip 包含 V7.17 九个单项、V7.19 九十个非空补丁还原后的差异文件和 15 份组合。python rebuild.py 编号 可单独恢复。其余 V7.18 单项用 python sweep.py import G10D 等命令。M 后从左到右依次为 G05A、G08D、G09B、H08B，零号用 base。M1111 与 C_TOP 同树，M1110 对应旧 T03。不要以原四因素表替代这一组。先与 T02a 单独比，再对 T02a 与 H08B 做二乘二，并验证能否和 G05A 安全叠加。原有 H05D/H06D 共享代码段，不能直接拼接。不得重复计算同树结果。

```text
python sweep.py run M1111 --mode soft --complete --n 8
python sweep.py run M1111 --mode raw --complete --n 8
python audit.py M1111 --n 8 --strict
python challenge.py M1111 --n 256 --mode soft
python challenge.py M1111 --n 256 --mode raw
```

- 上述为冒烟检查示例。矩阵的 16 树先各跑两种模式的 --train 和 --large，再跑新邻域 --n 256 两模式。改 tag 为 base、M0001 等。challenge.py 按 8 个族生成相同输入上的六种条件 A 默认、O 仅改输出偏移、I 仅改输入偏移、R 等价 reshape、C 仅改核数上限、U 仅改 UB。一个种子 n=256 每树 12,288 次，n=1024 每树 49,152 次。各族内去重，全局另去重。相同种子的短前缀不可重复计算。第二批用 --seed 90261215 并先筛出与训练集重合的几何。生成模式只生成输入，必须明确 --mode soft 和 --mode raw 才执行。真实分支命中需要自己插桩。
- 所有入围项从新基线还原，执行 python day.py run 编号 all，按上述 --complete 两种模式将 n 替换为 128，审计也用 128。每模式 290 个分片共 37,460 次路由。另跑新邻域 n=1024，报告独立去重计数。soft 高层代理与 raw 直接模拟分开，raw 仅覆盖 Key 3/4/5/8/9/10/11/12/13，其中 Key 10 使用高层实现。对于 Key 2/6 另做真实分支插桩。Key 11 进入回退时按实际写页核数计算。不同工具或源码变化需重跑，禁止跨版本套用摘要。
- 用 python day.py new ID 创建新变体，只改既有 38 文件，day.py diff ID 生成补丁。禁止形状硬编码、GM 额外 workspace、WordTile 和 16/32 位 TransDataTo5HD。纯 LF 含末尾，CTDCompact 保持 16 个 uint32_t，ABI 64/32/296/104/432 B，单 TPipe、队列模板深度 1。32 B UB 对齐，裸核含保留区 ≤184 KiB，高层 ≤188 KiB，同时服从实际 UB。DMA 每条 1..4095 段，Gather 每次 ≤8192 元素，绝对地址 512 B 输出页单核独占。验证双语义、11 dtype、空闲核、读写上下界、逐字节结果。保护 Key 3 和对齐 Key 7。不能从 Host 猜 y 实际偏移。
- 相同输入上逐例配对，写段下降和调用增加同时报告。最忙核比值用 max_segments_per_core × write_cores / (read_segments + write_segments)，只在实际工作核与写核一致时采用。核数为 1、无写和零分母分开处理。切勿将模拟值、历史基线、预测和真实测量混列。
- 必交 validation_v720_gemini.zip、REPORT_V720.md、progress.csv。包含独立复现脚本、每个有效变体的补丁、逐例证据和运行清单。按卷提供入围项 runs/ 和 neighbors/ 的 .csv.gz 及 .json 原件，连同索引、哈希和离线复核命令。不要只交 current.txt、摘要或空表。可引用本原包节省空间，明确相对输入位置。超过大小限制时先交完整证据的一份并列明缺项。禁止上传可执行文件、SSH 或任何凭据。
