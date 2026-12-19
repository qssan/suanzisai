# Gemini 下一轮：2323 Key 5 精确偏移表算法

请基于 **V7.14 正式包**开展独立并行候选，直接交付代码、patch和精度结果。

## 基线与分工

- 算子仅限2323 ConfusionTransposeD。V7.14 CANNJudge Pass，53.70分，Rank270，2026/12/12 00:30:49；公开点1–5为4.88/3.80/6.10/4.43/4.39 µs。较V7.13的53.06提高0.64，历史最高V7.9为53.78。
- `2323/ConfusionTransposeD_2323_v7.14.zip`，59,689 B，SHA256 `4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4`。
- 先读`2323/validation_v714/README.md`、`hardware-summary.json`及`regression-suite.zip`。V7.14已完成Key3/4/5/8/9/11的raw CCE重写，不要再从V7.13重复这一轮。
- 只在新目录`2323/validation_v715_gemini/`写候选、测试和报告。正式`2323/code/`、现有validation目录、ICT日志、其他题目、自动化、版本包均只读。不要用NPU/SSH、修改OPP、提交Git或生成正式发布包。Codex负责真实CANN/真机A/B、Batch及C100退化修复与合并。

## 唯一主任务：减少Key5 RawFlat的偏移表生成成本

先查真实Host metadata和新RawFlat，不要把某个本地fixture假定成Judge Test3输入。当前通用路径仍逐轴执行浮点倒数求商、floor/cast、乘加和多次Vector barrier；目标是用**精确整数或分组种子扩展**减少这些操作。

请实现1–2个单变量候选，至少一个改变实际建表算法。可比较：可整除/幂次轴的精确shift-mask特化；非幂次多维的紧凑种子、分组扩展或其他精确建表。已有Seed/Row优先级、paired iota与1024项scratch已经存在，先核实它们为什么不能覆盖目标几何。逐元素标量odometer曾导致退化，不要原样重做。若使用整数magic division，需证明范围并与整数商余逐项核对；不要假设CANN有未确认的向量指令。

只按维度/stride/规模性质准入，不硬编码测试名称或某个具体shape。保持连续输出与整块输入复用；不要为降低源码行数增加逐元素标量除法或大量短DMA。允许有效的小范围快路，保留原RawFlat兜底；控制分支与代码体积，不能以入口变小断言速度提升。

重点覆盖：

1. FP32 `[2,3,4,5,6]`，perm `[0,2,1,4,3]`。
2. INT64 `[2,3,4,5,7]`，perm `[4,2,0,3,1]`；1680个4 B字，必须经过1024项scratch复用。
3. `[2]^12`逆序、高维奇数轴、2D–16D置换及更高rank的原路由保护；1/2/4/8 B载荷、全部11 dtype，随机NaN等比特模式也须逐字节不变。
4. 0/32/511 B偏移、输入输出独立偏移、32 KiB低UB；词数在8/64/1024/8192附近、尾块和空闲核。至少再生成500个固定随机种子的独立几何，按rank、大小、字节宽、轴奇偶分层。

## 安全与验证

- 候选`code/`严格38个V7.14基线路径，纯LF、末尾LF。优先只改Host tiling和Kernel cpp，其他文件逐字节保持基线；测试放在候选目录外。
- 保持CTDCompact64/Small32/Flat296/Grid104/full432 ABI、队列模板容量1、每核最多一个TPipe、512 B输出所有权。新raw总UB地址≤188,416 B；不能把既有188 KiB路径当作新raw可用预算。
- Gather每段≤8192、repeat不能截断到uint8的256；DMA blockCount≤4095。不得引入WordTile或16/32位TransDataTo5HD，不改RectTail/Batch大回退。
- 保留RawFlat下轮标量重写前的V→S等待：V7.14早期原型曾在上述INT64形状实际触发507035。每个新事件都检查配平，不能只依赖Vector barrier保护标量写入。
- 用g++ -O3 -std=c++17跑已有主/extended/stratified及11 dtype-specialized回归；同时更新/提取**实际新raw函数体**到direct raw模型验证。只通过CTD_SOFT_MOCK高层等价路径不足以验证新raw代码。
- 若没有CANN/NPU，明确写“未验证”；不报告虚构的ELF体积、I-cache停顿或硬件耗时。CPU模型耗时不能换算成NPU收益。

## 交付

每个候选交付38文件源码、相对V7.14的单变量patch、SHA256 manifest、实际命中key及metadata、精度计数与失败日志。报告比较输入/输出/索引/scratch峰值、标量建表项数、Vector操作/同步/DMA次数，指出预计收益区间与可能退化区间。附生成测试几何和Raw模型的可运行脚本。

原V7.13 noinline/P0阈值候选已交接，不要重复将其当成新提速方案。下一轮先交算法候选，由Codex完成真实CANN与分层真机A/B，确认后再决定合入。
