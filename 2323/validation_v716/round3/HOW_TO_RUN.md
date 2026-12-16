# 离线验证命令

解压到单独的可写空目录，在该目录执行。Python 3.10+、g++ 支持 C++17。默认 -O3，保持断言，不使用 -DNDEBUG。可通过 CXX 指向本机编译器。只用本地 CPU。先检查源代码。请把自己的工具写在独立目录，保留原始输入和已签名的文件清单。KIT_SHA256.txt 用于检查随包文件是否改变，不能代替代码审阅。

## 初次运行

```text
python sweep.py check
python day.py new base
python day.py run base train
python sweep.py run base --mode soft --complete --n 4
python sweep.py run base --mode raw --complete --n 4
python audit.py base --n 4 --strict
```

new 和 import 每个编号仅做一次。直接读取随包 strata.json 和 roofline500.csv 即可，复算时在独立副本执行 python roofline.py。参考数值为 <128 KiB 466 条、中位 2.665 µs，≥128 KiB 34 条、中位 6.395 µs，≤32 KiB 416 条。500 组历史计时由 training500.json 提供，baseline_500.csv 为软件回放计数。F/R/T 作为几何分类，不能用它代替实际分发。

## 恢复一个旧候选并读补丁

```text
python sweep.py import G05A
```

检查 cases/G05A/changes.patch 和 manifest.json。确认无关文件、无关行为及编译输入都符合约束后再测试。import 只从 v718_source_only.zip 恢复 G01A–G18D 的指定 C++ 差异，核对全树 SHA。T 组合自行从干净基线合成。

```text
python day.py run G05A train
python sweep.py run G05A --mode soft --train
python sweep.py run G05A --mode soft --large
python sweep.py run G05A --mode soft --families 8 9 10 --profiles 0 1 2 3 4 5 6 7 8 9 10 11 --n 128
```

## 新候选

用 python day.py new H05A 建立候选，改 cases/H05A/code 内既有文件，加入目标分支实执统计的测试工具另存，勿污染提交源码。再运行下列命令。base 也做一次相同强度的全量对照。

```text
python day.py diff H05A
python day.py run H05A all
python sweep.py run H05A --mode soft --complete --n 128
python sweep.py run H05A --mode raw --complete --n 128
python audit.py H05A --n 128 --strict
```

- all 按顺序编译并运行 train、raw、high、types。day.py 的回放结果在 cases/编号/results。不同编号可并行，每个编号和模式同时只跑一个进程。部分平台串行编译更稳。
- sweep.py 的 --train 和 --large 单独选择历史 500 和 96 个配对输入。--complete 包含两个固定集以及 24 族 × 12 配置，--n 指每一分片条数，不是总条数。profiles 见 PROFILES.csv，−1 代表按样例取偏移。n=4 只用于工具自检。n=512 包含 n=128 的前缀，不能把两批简单相加。第二种子集用独立生成脚本，保持原件不变。
- soft 使用真实 Host 选择和高层 C++ mock，部分裸核由代理路径执行。raw 直接提取基线约定段落，用软件模型执行 Key 3/4/5/8/9/11/12/13 及高层 Key 10。其余 Key 的 executed=0 只表示路由。Key 10 或高层回退的 raw 向量计数留空，high_write_blocks 单列高层 DMA 写段。仅凭 executed=1 不能证明候选分支命中。新原语、新入口、提取界限变化要独立适配测试器并核实抽取内容，禁止把未建模的操作改成空函数。模拟器不保证 CCE 编译、真实流水依赖或硬件安全。
- runs/编号/源码指纹前缀/模式 下每个分片有 .csv.gz 和 .json。失败另存输入和 stderr。相同证据可断点复跑，--force 重新执行。只有在编译器和运行环境不变时才复用缓存，工具链换版请 --force。audit.py 检查当前源码、套件、输入和结果的一致性，--strict 要求两种模式每种 290 个有效记录。结果总数含两套固定集，不能把两模式相加声称新样本数。未实际进入目标分支的仍需补测。
- 给每个候选另建 hit.csv，至少记录样例、Key、触发条件、实际函数、处理核、是否回退及原因。比较改动前后同一输入和相同计数来源。若目标路径原本无相应计数器，补计数并做正负对照，不将空值当零。
