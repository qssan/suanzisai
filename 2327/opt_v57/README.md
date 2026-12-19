# 2327 v57 复跑说明

从本目录执行下列命令，使用 MSYS2 UCRT64 g++。build.py 对已存在目标只校验相等，首次创建使用 xb。解压目录 A、B 都在本目录。

```powershell
python -X utf8 originals.py
python -X utf8 build.py
python -X utf8 gen.py
g++ -std=c++20 -O1 -w -fno-strict-aliasing -ffp-contract=off test.cpp -o check.exe
.\check.exe
g++ -std=c++20 -O2 -w scan.cpp -o scan.exe
.\scan.exe
python ub.py
```

## 参考来源

本地原始 v47.0 缺失。search.py 检查含嵌套的存档名。49、492 来自九包套件，510、51 来自 2323 下的 v51.0、v51.1，56 来自 2327 历史目录。见原文 2327/wave5_v54_v55_pending/README.md 第 4–6 行与 2327/910B3_REAL_BENCH_AND_NEXT_STEPS_2327.md。ref.h 以 510.h 为起点，恢复 49.h 两处 Batch WholeReduceSum，保留 510.h:552 使用已分配 x32 的修正。无法证明与 v47 原包逐字节相同。49-510.diff 同时包含剪枝、RunParHist 和重复权重处理差异。510-51.diff 只有三处排序门限。51-56.diff 包含 Host 门限、Batch B12、SmallTiny 单缓冲、对齐形状有限性预检和输出等待变化，以及 3 个 UT 头文件行尾变化。ref-A.diff 和 A-B.diff 单列新版本变更。

## 测试口径

gen.py 直接读取成品 ZIP，比较 Host 和非 SmallTiny 设备源码相等后共享同一通用模板，三个 SmallTiny 分别编译。CPU mock 按同步 DMA 和顺序浮点加法模拟，事件检查相邻 SetFlag/WaitFlag。未实现的硬件排序与前缀扫描调用会 abort。通用分支使用稀疏输入，稠密、全标签、随机非有限值主要压测 Tiny。模拟不能证明真机无竞争、编译成功或硬件归约位序。测试包含强制单核模板覆盖及按原 Host 启动的多线程样本，精度按 abs(y-ref)/max(1,abs(ref)) 计算。随机压力单独按位比对。results.txt 依次为本地 T1–T5，各组 K=C、每行两个不同标签，其后 -1。vec 是向量 API 调用次数，含 Cast，不等于机器指令。get/set 是 UB 标量访问调用。线上输入及评分权重未知。

scan.cpp 在 K=C 下枚举 40/48 核、2/4 字节、三种归约、N=1..64、C=1..4096。matrix.csv 是代表点，workspace 不含固定运行库开销。path 0/1/2/3 代表通用、Batch、RowFast、Tiny。ub.py 按 32B 分配粒度取上界，Tiny 和 direct 使用各 N 的最大合法 K，通用分支各项单独取最大值。计数仅包含源码可见张量，实际编译器临时空间需设备核验。
