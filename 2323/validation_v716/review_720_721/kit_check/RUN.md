# 执行方式
在空目录解压。使用 Python 3.10+ 与 g++ -O3 -std=c++17，保留断言。先检查源码差异再编译。下面命令均在包根目录运行。

    python sweep.py check
    python rebuild.py base M1110 M1111 M1110_T02a V21_CHAMP16K V21_CHAMP32K V21_A1_RECT_COST32K
    python day.py diff V21_CHAMP32K
    python day.py new R02B

day.py new 为新标签恢复 V7.16。把选定父树的 code/ 文件复制到新树的 code/，只改原有文件。先做 n=8 冒烟，完整验证时将 ID 换成实际标签。

    python day.py run ID all
    python sweep.py run ID --mode soft --complete --n 128
    python sweep.py run ID --mode raw --complete --n 128
    python audit.py ID --n 128 --strict
    python challenge.py ID --mode soft --n 1024 --seed 20261215
    python challenge.py ID --mode raw --n 1024 --seed 20261215
    python challenge.py ID --mode soft --n 256 --seed 60261216
    python challenge.py ID --mode raw --n 256 --seed 60261216

固定 500 与 96 仅用于开发。按相同几何分组切分新数据，标出重复，第二种子冻结规则后才打开。邻域种子每树 8 族 × 6 变化，双模不得相加当成新样本。raw 跳过 Key 2/6 等路径，另附分支插桩数据。prior/device_500.csv 为上轮真实 910B3 的 base、top=M1111、band=M1111+T02a 对照，无本轮实测。prior/proxy.csv 是前两包独立复算。soft 的五列差值依次为写段、读调用、写调用、读段、读取字节，raw 为 DMA 写块、Gather 词数、向量屏障、DMA 读次数、读取字节。只用 paired_delta 比共同执行集，单侧另报。最忙核比值以读写段总和为分母，仅在活跃核等于写核且大于 1 时适用。

约束同 V7.16。保持 38 文件、纯 LF 与末尾 LF，ABI 64/32/296/104/432，CTDCompact 为 16 个 uint32_t。单 TPipe、队列模板深度 1，不加 GM 工作区。禁用 WordTile 及 16/32 位 TransDataTo5HD。UB 32 B 对齐，裸核不超 184 KiB，高层不超 188 KiB，并受实际可用量限制。DMA 每条 1 到 4095 段，Gather 每次最多 8192 个元素。以绝对地址做 512 B 输出页单核独占检查，不能从 Host 猜 GM 地址。双语义、空闲核、11 dtype、偏移 0/32/511、低 UB、哨兵、逐字节对照。禁止依赖未验证 API。不要改动工具链校验文件，插桩与生产代码分开，按 day.py diff 生成规范补丁并核对源树与补丁哈希。
