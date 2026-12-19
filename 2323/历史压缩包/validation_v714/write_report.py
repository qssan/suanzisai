from pathlib import Path
import json,math,statistics
R=Path(__file__).resolve().parent
read=lambda n:json.loads((R/n).read_text(encoding='utf-8'))
write=lambda p,s:p.write_text(s,encoding='utf-8',newline='\n')
p=read('package.json');h=read('hardware-summary.json');e=read('evidence-info.json')
g=h['comparison500_vs_v713'];ho=h['holdout400_vs_v713'];ba=h['batch675_vs_v713']
q=[v for v in h['startup_and_steady'].values() if v['bytes']<=16384]
startup=math.exp(statistics.mean(math.log(v['baseline_first40_mean_us']/v['candidate_first40_mean_us']) for v in q))
steady=math.exp(statistics.mean(math.log(v['baseline_last50_median_us']/v['candidate_last50_median_us']) for v in q))
rows=[]
for key in ['3','4','5','8','9','11','12']:
 rows.append('| '+key+' | '+' | '.join(str(h['elf'][dt]['entries'][key]['symbol_bytes']) for dt in ['float32','float16','int8'])+' |')
checks='\n'.join(f'| {k} | {v["configurations"]} | 0 |' for k,v in h['checks'].items())
text=f'''# 2323 ConfusionTransposeD V7.14 验证与优化记录

日期：2026-12-12，Asia/Shanghai。正式代码已应用到 `2323/code/`，CANNJudge 状态 **Pending**。

## 提交包

- `2323/ConfusionTransposeD_2323_v7.14.zip`：**{p['bytes']:,} 字节**，38 个基线常规文件、无目录项、纯 LF、全部末尾 LF、`testzip() is None`。
- SHA-256：`{p['sha256']}`。
- 本地 / 真实 CANN 编译目录 / ZIP 源码指纹一致：`{p['source_manifest_sha256']}`。
- V7.9、V7.10、V7.12、V7.13 历史包校验值保持不变。V7.13 用户报告 50/50 Pass、53.06；历史最高 V7.9 为 53.78。本轮不预测 Judge 分数。

## Gemini 交接核查与单变量结论

实际收到的是 `Downloads/report.md`，已保存为 `gemini-report.md`。本机未出现报告所述的 `2323/validation_v714_gemini/`，原始五个 patch 尚未收到。因此 `r01..r05` 是依据报告**独立重建**的候选，测试结果只对应这些重建补丁；不能当作原 Gemini patch 或其 30,545 例声明已被复核。来源与指纹见 `gemini-provenance.json`、`experiment-manifests.json`。

五个重建版均真实 CANN 编译通过，每版本地 18,632 例通过；以下是实际 910B2 单变量结果。500 对照为候选一轮中位数10样本 / 基线三轮中位数30样本，属于探索性比较。

| 候选 | 关键实测 | 合入决定 |
| --- | --- | --- |
| r01 Key1 noinline | 入口 17,852→1,980 B，但入口到下一核的跨度仍 17,912 B；50 个目标配置几何加速 0.97395×，500 为1.00835× | 不合入；缩小入口不等于减少完整执行路径 |
| r02 Key2 noinline | 500 为0.99826×；未对齐512×512 FP32 14.95→14.98 µs，保留了 RectTail 正确性 | 不合入；未确认收益 |
| r03 Flat 阈值 | 528 例专项0.97512×；部分 run72 配置约4.72→8.78 µs | 不合入 |
| r04 Row 阈值 | 500 为0.98523×，holdout400 为0.99586× | 不合入 |
| r05 Batch 80 KiB 上限 | 675 例专项1.13110×，但对齐 FP16 batch48/20/64 4.71→7.96 µs | 借鉴问题定位；改为真实 Device 对齐判断和独立大批量 Key，不照搬 Host 上限 |

另做了更激进的 Key1 raw DMA 游标实验：消除重复 Locate/取模、显式多槽 DMA，入口缩到3.3–3.7 KiB，通过65例硬件专项及2,812例模型；目标集合平均1.0391×，但部分高维形状显著回退，未合入。完整 patch 保留，避免下一轮重复试验。

## 最终实现

1. Key3/4/5/8/9/11 改成静态 UB 地址、裸 DMA/Gather、显式同步事件；CPU debug/mock 保留等价高层路径。数据按比特搬运，未对浮点载荷做算术转换。
2. 1/2 B dtype 统一使用2 B搬运字，4/8 B dtype 使用4 B字，编译期消除重复分支；SmallGather 的高度与 Host 预算同步调整。Flat 固定1024项 scratch，整数与浮点 iota 并行扩展。
3. RawFlat 多于1024字时，在下轮标量重写共享种子前增加 V→S 等待。最早 raw 原型在 INT64 五维置换上真实触发507035 vector exception；负向模型也能复现，修复后本地/真机/官方B3模型均通过。保留失败日志，不混入最终通过计数。
4. 移除冗余 Tiny/Raw 分发，窄准入 Raw 合并到 Seed key9；UI_LIST 连续0..12。**新增 key12 为 CTD_BATCH_LARGE，metadata 为 CTDSmall32**，不复用旧 Flat296 解释。
5. Host 对超过81,920 B的已准入 Batch 选择key12，其他仍key11。只有key12且真实 `y % 512 != 0` 才调用既有多核512 B所有权 Compact 回退；对齐大批量保留raw逐batch并行，小批量不携带大回退代码。保留71,680 B INT64收益区间，不假设Host知道GM指针。
6. Key1/2/6 的原有 Rect/tail/未对齐兜底保留，未合入无收益的 noinline 或 Flat/Row 门槛变化。

实际7个文件有diff：Host tiling、Kernel cpp、tiling key、Host/Kernel UT cpp五个功能文件，以及tiling_data.h和UT tiling fixture两个仅末尾LF规范化文件。精确diff见 `final-v713.patch`。未改build/CMake或主算子类头文件。

硬约束：38文件、CTDCompact64 / CTDSmall32 / CTDFlat296 / CTDGrid104 / full432 ABI不变；队列模板容量1；一个核最多一个TPipe；Gather每段≤8192；DMA块数≤4095；512 B写出所有权；新raw UB地址峰值188,416 B（184 KiB），既有路径峰值192,512 B（188 KiB）。无WordTile或16/32位TransDataTo5HD。

## 验证

- 本地 `g++ -O3 -std=c++17`：18,632主回归 +10,080低UB/偏移 +528专项 +1,287 dtype-specialized = **30,527**；另有**2,614**例直接raw功能模型，总精度执行**33,141**次。全部逐字节PASS，另有5个闲核保护、1,310,720次商校验。
- raw功能模型排队执行Vector、检查同步事件配平/UB/GM边界和512 B所有权；DMA在模型中即时完成，因此不是流水时序仿真。官方GTest未运行；CPU延迟不当作AIV耗时。
- 真机为 **Ascend910B2 / CANN9.1.0**，不是物理B3。`bash build.sh -j4`通过全部11 dtype。
- 最终版本 **{h['total_configuration_executions']:,} 次配置执行全部通过**（包括重复A/B轮次）。all11、features、strictk1 共797配置，每配置5次改变输入并毒化输出、逐次校验。其余套件同样检查输入不变和GM哨兵。
- 官方 **Ascend910B3 binary simulator** 另通过5例新鲜输出：Raw FP32、INT8 bias511、未对齐512矩阵、INT64多轮Flat及20×64 FP32。不是物理B3实测。

| 真机套件 | 配置执行数 | 失败 |
| --- | ---: | ---: |
{checks}

## A/B 结果

500与675批量集合均交错两轮，每轮15次、去前5，取20样本中位数。holdout独立400形状，双方各中位数10样本。不是Judge隐藏点复刻。

| 集合 | 几何平均加速 vs V7.13 | 更快 / 更慢 / 相同 | 延迟回退>10% |
| --- | ---: | --- | ---: |
| 500全体 | **{g['all']['geomean_speedup']:.6f}×** | 400 / 87 / 13 | 1 |
| 其中≤32 KiB，416形状 | **{g['le32K']['geomean_speedup']:.6f}×** | 326 / 77 / 13 | 1 |
| holdout400 | **{ho['all']['geomean_speedup']:.6f}×** | 339 / 53 / 8 | 14 |
| Batch675 | **{ba['all']['geomean_speedup']:.6f}×** | 283 / 382 / 10 | 34 |

保留退化：C100 UINT8 bias32 4.22→4.85 µs；holdout一例2.24→2.82 µs；Batch48/16/32 FP32 bias32 7.07→9.04 µs。整体几何收益不代表所有形状都快。

独立128调用窗口中，22个≤16 KiB配置的前40次均值几何加速 **{startup:.6f}×**、后50次中位数 **{steady:.6f}×**。这是按调用顺序划窗，没有强制清I-cache，不能称为严格冷缓存测试，也不能由KB数推导固定取指成本。

| 本地fixture | 前40次均值 V7.13→V7.14 (µs) | 后50次中位数 (µs) |
| --- | --- | --- |
| public1，480 B | 2.8820→2.4985 | 2.27→2.22 |
| 32×32 FP32 | 2.3920→2.0020 | 2.03→1.94 |
| Batch48/20/64 FP16 对齐 | 5.4610→5.4085 | 5.22→5.16 |
| 同形状 bias32 | 15.6690→10.4760 | 15.56→10.36 |
| Batch24/20/64 FP32 bias32 | 12.5710→6.1615 | 12.18→6.00 |
| Raw32 对齐，已有极短路径 | 3.7350→3.8000 | 1.88→1.89 |

512×512 FP32 两轮500集合为8.85→7.88 µs（对齐）、15.29→14.43 µs（bias32）；另一128次窗口bias32尾50为15.15→15.45 µs。保留不同测量窗口，不宣称该形状在所有缓存状态都提速。`public1`不是已知Judge Test1输入。

## ELF 实测

| Key | FP32入口B | FP16入口B | INT8入口B |
| --- | ---: | ---: | ---: |
{chr(10).join(rows)}

FP32整段`.text`为76,736 B（V7.13为77,996 B）。Key1仍17,852 /21,800 /25,980 B，未谎称达到5KiB目标。Key12 FP32虽入口1,000 B，包含后续代码的跨度为13,948 B；不能将入口大小当作全部可达代码。各dtype完整区间与helpers见 `hardware-summary.json`。未获得有效PMU/I-cache停顿数据。

## 证据与下一步

- `hardware-evidence.tar.xz`：{e['bytes']:,} B，{e['files']}文件，SHA256 `{e['sha256']}`；逐文件manifest已核验。
- `regression-suite.zip` 为可复用本地回归。解压后把正式包的`code/`放入`work/final/code/`，从`work/`运行g++并使用`-I. -Imock_inc -Ifinal/code -DCTD_SOFT_MOCK`；主/extended/stratified分别编译。dtype-specialized加`CTD_TEST_DTYPE`和实际存储类型`DTYPE_X`；raw模型编译`final_model.cpp`。断言必须开启。
- 原始日志、各候选patch、manifest、统计JSON已保留；远端原始工程仍在`/workspace/ctd_v714_hw/`。候选代码只在隔离目录试验，最终通过后才覆盖正式目录。
- 下一轮优先处理Batch行16/列32、INT64行31以及C100 UINT8回退，按真实地址与DMA段数做收益门控；Flat/Row阈值不再次盲目回退。Key1需减少跨维碎片DMA次数，而不是只移动函数边界。
- 仅修改2323及ICT共享日志。未修改其他题目、自动化、rotate_turn.py；未执行git commit/push/reset/checkout。
'''
write(R/'README.md',text)
log=R.parents[1]/'ICT/OPTIMIZATION_LOG.md';s=log.read_text(encoding='utf-8')
row='| **2323 `ConfusionTransposeD`** | `v7.14` | Not submitted | **Pending** | - | - | - | Raw small kernels + isolated large-batch alignment fallback; B2 5604 configs and B3 model5 PASS; 500 geo1.061515x vs v7.13; ZIP59689B |'
if '| `v7.14` |' not in s:
 lines=s.splitlines();i=next(i for i,x in enumerate(lines) if '| `v7.13` |' in x);lines.insert(i+1,row);s='\n'.join(lines)+'\n'
marker='### [GPT Turn] 2323 v7.14 - 2026-12-12 Asia/Shanghai'
assert marker not in s,'refuse duplicate log entry'
s+=f'''
{marker} (raw microkernels, Gemini report ablations, native freeze)

- Preserved user-reported V7.13 50/50 Pass53.06 and best V7.9 53.78; V7.14 is Pending, no score prediction. Only2323 and this shared log changed; no other operators/schedules/rotate_turn.py or git commit/push/reset/checkout.
- Gemini handoff received as report.md only; its original candidate directory/patches were not present. Independently rebuilt r01..r05; all five CANN-build and18632-case main regressions PASS. Results apply to these reconstructions, not an asserted verification of Gemini original30545 runs. Key1 noinline entry17852->1980B but totalspan17912B and targeted50 geo0.97395x; Key2 global0.99826x and unaligned512 FP32 14.95->14.98us; Flat target528 geo0.97512x; Row global0.98523x/holdout0.99586x: none merged. Host80KiB Batch cap target675 geo1.13110x but aligned48x20x64FP16 4.71->7.96us; borrowed alignment/parallelism diagnosis, not the blanket cap.
- Native keys3/4/5/8/9/11 use static-UB raw DMA/Gather and explicit events, with compile-time2B words for1/2B dtype and4B for4/8B dtype. Flat paired iota/fixed1024 scratch, seed fast path, duplicate Tiny/Raw dispatch collapsed into Seed. Initial raw INT64 5D/1680-word kernel reproduced507035 vector exception; missing V->S before scalar reseeding fixed and negative model retained. New key12 CTD_BATCH_LARGE usesCTDSmall32; only admitted batches>81920B carry actual-y-unaligned512-owner fallback, while aligned batches and71680B INT64 remain raw. UI_LIST0..12 contiguous. More aggressive Key1 rawcursor passed correctness but hurt some high-dimensional shapes and was not merged.
- Seven modified baseline paths: op_host/confusion_transpose_d_tiling.cpp; op_kernel/confusion_transpose_d.cpp,confusion_transpose_d_tiling_key.h; Host/Kernel UT cpp; tiling_data.h and UT tiling fixture only trailing-LF normalization. Full patch/fingerprints saved. Class header/RectTail/Key1/2/6 safeguards retained. CTDCompact64/Small32/Flat296/Grid104/full432, queue template1, singleTPipe,Gather<=8192,DMA<=4095,512B ownership maintained; raw peak188416B,existing max192512B. No WordTile or16/32bitTransDataTo5HD.
- g++ -O3 -std=c++17:30527 high-level byte-exact +2614 direct raw functional-model executions =33141 PASS, plus5 idle guards and1310720 quotient checks. DMA in functional model is immediate, not cycle accurate. Actual CANN9.1.0 build all11dtype PASS; physical Ascend910B2 final5604 configuration executions PASS (repeated rounds included), input unchanged/GM guards intact. Strict297all11+435feature+65key1 each changes input5times and poisons output. Official Ascend910B3 binary model additionally passes5 fresh-output cases; no physicalB3 claim or officialGTest/PMU success claim.
- Final interleaved2round500,15calls/drop5/median20:geo**1.0615151095x vs V7.13**,<=32KiB416subset**1.0641973174x**,400faster/87slower/13equal,1>10% regression. Independent400 holdout median10 geo**1.0927676700x**,14>10% regressions. Batch675 two-round geo**1.0581188696x**,34>10% regressions. Keep C100UINT8bias32 4.22->4.85us,holdout2.24->2.82us,batch48x16x32FP32bias32 7.07->9.04us as explicit next targets.
- Ordered128-call windows:22 small<=16KiB configs first40mean geo1.0812924874x,last50median1.0579847809x; no forced I-cache flush. public1 startup2.882->2.4985us/tail2.27->2.22;32x32FP32 startup2.392->2.002/tail2.03->1.94. Large FP16bias32 tail15.56->10.36;FP32bias32 12.18->6.00. Raw32 remains1.88->1.89us; some windows regress. 512FP32 two-round8.85->7.88 aligned,15.29->14.43 bias32; separate128-call tail15.15->15.45 bias32, no universal-speedup claim.
- Native FP32 keys3/4/5/8/9/11 symbols740/1396/1736/1640/1520/1196B; FP16/INT8 740/1540/1836/1740/1608/1316B. FP32 whole.text76736B vs77996B. Key12 entry1000B butspan13948B; Key1 remains17852/21800/25980B, no entry-vs-reachable conflation or fabricated I-cache/register causality.
- **Package2323/ConfusionTransposeD_2323_v7.14.zip {p['bytes']}B**,38baseline regular paths,no directory entries,pureLF/trailingLF,CRCtestNone. SHA256 **{p['sha256']}**. Local/package/device sourcefingerprint **{p['source_manifest_sha256']}**. V7.9/V7.10/V7.12/V7.13 archive SHA unchanged. Evidence TAR.XZ {e['bytes']}B,SHA256 {e['sha256']},{e['files']}files verified against manifest. README,local/native/ELF/model summaries,reusable regression ZIP,candidatepatches and failures preserved under2323/validation_v714/.
- Next: submit this exact ZIP to Judge; optimize known Batch/UINT8 holdout regressions with actual-address and DMA-count gating before expanding routes. Main code now equals frozen tested candidate.
'''
write(log,s)
print('REPORT_WRITTEN SCOREBOARD_PENDING LOG_APPENDED')
