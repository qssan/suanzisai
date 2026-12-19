# 910B3 阶段 1 硬件体检

在本地 xray_910b3 目录上传，替换 user@host。

```bash
scp xray_910b3_upload.tar.gz user@host:~/
ssh user@host
tar -xzf xray_910b3_upload.tar.gz && cd xray_910b3
sha256sum -c SHA256SUMS
bash run_xray_all.sh --quick
```

实机需 CANN 9.1.0、Python 3.8+、g++、可用的设备 0。可设置 ASCEND_HOME_PATH、JOBS、HBM_GBPS。首次运行编译六个基线和一个探针。后续同一目录可复用缓存。

```bash
bash run_xray_all.sh --skip-build
bash run_xray_all.sh --op 2323 --skip-build --san --no-msprof
bash run_xray_all.sh --op 2326 --quick --skip-build --no-msprof
bash run_xray_all.sh --op 2327 --skip-build --quick --san
```

全量跑所有用例，quick 只跑核心例。每版自定义与官方各批跑一次，官方对照限 2326、2327 支持的同参数语义。msprof 仅对核心例逐例采 PipeUtilization 和可用的 MemoryUB。san 逐例跑 memcheck 和 racecheck。编译、采样与检查耗时依赖机器。单例可执行 `out/cache/2326_V61A/bench --case T5 --verify --roofline --warmup 3 --iters 15`，用 --list 查看标签。

回传最新 `out/XRAY_REPORT_910B3.md` 和 `out/XRAY_SUMMARY_910B3.json`。异常时附对应 out/时间戳-进程号/ 下的 build.log、compile.log、bench_batch.log、用例日志及 elf_audit.json。重解析可用 `python3 parse_xray.py out/运行目录 --out out`。

- T 标签为本地公开样例映射。2326 必传 gamma、beta，no_stats 仅省略统计输出。BF16 采用逐元素顺序舍入，比较阈值按 dtype 为 1e-4、1e-3、1e-2 乘以 (1 + |参考值|)。跨轴、广播、非法标签等官方不可比项会记录跳过原因。
- 2327_probe 仅搬运输入前缀和标签并清零第一个标签，验证的是 DMA 契约，不可交榜。各密度桶分开统计。栈分配、瓶颈标签与带宽下限均为诊断线索。
- 本地 `python -X utf8 test_local_parsers.py` 的 XRAY_LOCAL 仅检查编译、参数、参考值回读流程和模拟数据，不执行 NPU。重新打包用 `python -X utf8 pack_bundle.py`。
