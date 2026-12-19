# 给 Gemini 的 2323 V7.14 并行任务

请实际实现候选代码和可复现脚本，不要只给泛泛建议。可以积极重构，但结论必须来自实测。

## 固定基线与隔离目录

- 基于 `C:/Users/LENOVO/Desktop/算子赛/2323/ConfusionTransposeD_2323_v7.13.zip`，不要从正在变化的目录复制。
- 所有工作放在 `2323/validation_v714_gemini/`，不要修改 `2323/code/`、Codex 的 `validation_v714/`、共享 `ICT/OPTIMIZATION_LOG.md` 或其他题目。
- 不运行 git commit/push/reset/checkout，不提交CANNJudge，不覆盖正式ZIP。
- Codex负责Key3/4/5/8/9/11的raw CCE小核；这部分不要重复。

## 任务A：Key1/2冷路径隔离

1. 对CTD_STRIDED（Key1）分析Grid搜索、搬运主干与通用兜底；实现内部链接的 `__aicore__ noinline` 冷路径候选。
2. 对CTD_COMPACT（Key2）分析RectTail、Pack与规则Rect主干，做独立候选。保留全部回退，尤其不能重现未对齐512×512 FP32从约15us退化到116us的问题。
3. 分开提交“只改Key1”“只改Key2”patch，便于单变量A/B。可以提出更积极的分块/访存算法，另做独立候选。
4. ELF报告入口、helper、到下一入口的代码区间及整段.text；不能靠把函数体移出符号范围伪造体积达标。

## 任务B：P0路由消融与退化归因

先用真实Host tiling对比V7.9/V7.13的key、核数及完整metadata；形状从基准脚本读取，不按名称猜测：

- public8_u4_0
- perm_2x3x4x5x7_dt9_off0
- run_7x11x8_dt4_off0

分别实现独立候选：

1. Flat仅收紧runBytes>=64的准入，或只允许<=32KiB的宽特征。
2. Row单独测试行宽、words门槛及紧凑输出，不与Flat改动混合。
3. Batch保留71680B INT64的收益。Host不知道实际GM偏移；如需要Device地址门控与回退，计入其代码体积和成本，不伪造Host对齐判断。

## 验证和协作

- 保持38文件、LF、现有ABI、队列容量1、单TPipe、Gather<=8192、DMA blockCount<=4095及512B写出所有权；不用WordTile或uint16/uint32 TransDataTo5HD。
- 本地逐字节回归覆盖11dtype、511B偏移、低UB和描述符边界；区分软件mock、真实CANN、官方模型和实板。
- NPU当前由Codex占用。未经协调不要启动NPU测试、安装OPP或清理远端文件；可准备Codex顺序执行的测试脚本，避免双任务抢卡污染计时。
- 输出500-case、holdout400、<=32KiB子集及前40/末50窗口的分析方案；前缀窗口不等同严格冷缓存实验。
- 不把固定“每KB取指耗时”、未知Judge形状或隐藏点失分原因当事实。

交付每项独立patch、源码指纹、复现命令、REPORT.md，列出验证结果、失败尝试与待上板项。最后给一段可转发Codex的摘要：候选目录、patch路径、改动内容、已完成验证、推荐真机测试顺序。不要自行合入或打正式包。
