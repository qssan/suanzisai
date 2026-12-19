from pathlib import Path
import json,hashlib,statistics as st,zipfile
R=Path(__file__).resolve().parent
P=R.parent
read=lambda n:json.loads((R/n).read_text(encoding='utf-8'))
p=read('package.json')
sha=lambda data:hashlib.sha256(data).hexdigest()
m=read('source-manifests.json')['dense_safe']
assert sha((P/p['file']).read_bytes())==p['sha256']
assert len(m)==38
assert {f.relative_to(P/'code').as_posix():sha(f.read_bytes()) for f in (P/'code').rglob('*') if f.is_file()}==m
with zipfile.ZipFile(P/p['file']) as z:
 assert z.testzip() is None and len(z.namelist())==38
 for n,h in m.items():
  d=z.read('code/'+n);assert sha(d)==h and b'\r' not in d and d.endswith(b'\n')
re=read('rehold-ab.json')
for data in [re['baseline'],re['candidate']]:
 assert len(data)==2 and all(v['bad_bytes']==0 and v['input_unchanged'] and v['gm_guards']=='pass' and len(v['samples_us'])==128 for v in data.values())
v=read('hardware-summary.json')['dense_safe']
assert v['executions']==3605 and v['340']['all']['faster']==334
def write(path,s):path.write_text(s,encoding='utf-8',newline='\n')
def dump(n,v):write(R/n,json.dumps(v,indent=2,ensure_ascii=False)+'\n')
p['supplemental_holdout_rechecks']=2
dump('package.json',p)
dump('status.json',dict(state='packaged_pending_judge',main_code='v7.15',official_v715_zip_created=True,selected='dense_safe',hardware='Ascend910B2',simulator='Ascend910B3',raw_hardware_evidence_downloaded=True,package=p,local=read('local-release.json'),ab='hardware-summary.json',supplement='rehold-ab.json'))
old=R/'README.md'
if not (R/'initial-progress.md').exists(): (R/'initial-progress.md').write_bytes(old.read_bytes())
summary="""# 2323 ConfusionTransposeD V7.15 验证记录

2026-12-12 · 选用 `dense_safe` · CANNJudge 待评测。V7.14 的已确认成绩为 53.70，历史最高 V7.9 为 53.78。

**结论**　专门走 Key 5 的 340 例相对 V7.14 几何平均加速 1.5623×。500 例基准仅 23 例走该分支，这 23 例加速 1.2629×，其他 477 例为 0.99994×，全集为 1.0107×。400 例留出集没有命中 Key 5，1.0054× 的小幅波动不能归因于新算法。线上隐藏题形状未知。

## 两处源码改动

- `op_host/confusion_transpose_d_tiling.cpp` 先按 32 B 对齐可用容量再截取真实词数。945 词能一次放下时不再拆成 944 + 1。仅在 Key 5 超过 1024 词时启用分核。复用原本闲置的 seedWords 传递每核跨度，不改变 ABI。
- `op_kernel/confusion_transpose_d.cpp` 在首个有效除数为 1 时将首轴贡献并入索引步长，输入 DMA 与建表重叠，首次 Gather 前完成等待。用无符号乘法初始化全部 8 个种子，避免尾段未使用槽位触发有符号溢出。见 seed-range-audit.log。仅在按词对齐时允许跨核写出，每个活跃核读取完整输入，独立构建自己负责的输出偏移表。
- 设跨度为 P 字节，输出地址的低 9 位为 b。第 i 个内部切点为 iP−b，故实际 GM 地址对齐 512 B。Host 按总字节加 511 预留尾核，最多 32 个核，超出输出的核在 DMA 前退出。地址非整词对齐时仅核 0 工作。原有队列、TPipe、Gather 分段、RectTail 和其余分支不变。
- 总差异 +42 / −12 行。FP32 Key 5 入口 1736 → 1928 B，FP16 和 INT8 为 1836 → 2032 B。11 种 dtype 的其他入口哈希均与基线相同。分核版与最终版整段 .text 在 11 种 dtype 上完全一致，最后一步调整仅发生在 Host。

## 实验选择

| 候选 | Key 5 专项 340 | 全集 500 | 留出 400 |
|---|---:|---:|---:|
| Gemini 补齐后压紧 | 1.0591× | 1.0016× | 0.9980× |
| Gemini 分组种子 | 1.0600× | 0.9942× | 1.0001× |
| 独立 Key 13 | 1.0338× | 0.9929× | 0.9984× |
| 首轴折叠修正版 | 1.1002× | 1.0016× | 1.0078× |
| 仅 64 位额外补齐的修正版 | 1.1169× | 未重测 | 未重测 |
| 加输出分核 | 1.5259× | 1.0059× | 1.0030× |
| **再合并奇数尾块** | **1.5623×** | **1.0107×** | **1.0054×** |

各组相对同轮 V7.14。500 和 340 两轮，每轮 15 次去前 5 次，合并 20 个样本取中位数，再对逐例比值取几何平均。留出每例 10 个有效样本。首 40 次均值和末 50 次中位数来自 128 次连续调用，不保证前窗是冷缓存。28 例通用窗口分别 1.0223× 和 1.0253×，12 例 Key 5 窗口分别 1.2457× 和 1.2699×。416 例不超过 32 KiB 的子集为 1.0134×。

- 340 例中 334 快、5 慢、1 平，最大回退 2.67 → 2.77 µs。207 个多核计划为 1.8867×，其中可能因实际地址回退单核。例 k5_0331 的 INT16 31,104 B、输入偏移 511 B、16 核，22.44 → 4.84 µs。500 例中 5×820 FP32 输出偏移 32 B 从 4.20 → 2.42 µs。
- 全集初测两例回退超过 10%，Key 9 的 nhwc_c48_p2_dt4_off32 为 2.24 → 2.52 µs，Key 8 的 public1_u2_27 为 2.36 → 2.61 µs。各 128 次复测末 50 次中位数分别 2.19 → 2.16 与 2.12 → 2.10 µs。留出集另外两例 hold_220 和 hold_210 复测分别 1.84 → 1.80 和 1.98 → 1.96 µs。均未复现初测回退，保留初测原值。

## 验证和复核

- 本地 g++ -O3 -std=c++17 共 37,069 次逐字节执行，含 30,527 次高层、2,614 次原始裸核模型、899 次新版裸核直测、899 次按 1/2/4/8 字节重新编译复测及 2,130 次逆序分核边界测试。另有 522 次路由检查。数量含重复执行。覆盖全部 512 种输出偏移、1 至 48 核的 9 种配置、低 UB、奇数尾块和随机位模式。裸核 UB 上界 188,416 B，传统路径 192,512 B，DMA blockCount 峰值 4095。
- Ascend 910B2 实板，CANN 9.1.0，11 种 dtype 编译通过。最终源码 3,605 次配置执行零失败，另有 2 次留出复测通过。含两轮 500、两轮 340、严格 340、留出 400、全类型 297、压力 480、地址偏移 40、旧边界 34、分核边界 286、窗口 28 + 12 和复测 8。B3 官方仿真重新生成 6 个输出逐字节一致，未使用 B3 实板。
- 校验链见 package.json、source-manifests.json、hardware-summary.json、elf-entries.json、b3-model-check.json、recheck.json、rehold-ab.json 和三份 tar.xz。可运行 report715.py 复算。源码差异见 dense_safe-v714.patch。初期中断记录已单独归档到 initial-progress.md。
- 提交包 `ConfusionTransposeD_2323_v7.15.zip`，60,323 B，38 个基线文件，纯 LF，CRC 通过。SHA-256 `41e11d934dd8856d93e4c3d35d90837233071ce74715ba9c978de4db8f51de31`。主目录、实板构建源码和 ZIP 三者一致。
- 下一轮见 Gemini_2323_next.zip。Key 8 和 9 合计覆盖基准 185 例和留出 215 例。提供 210 个基准配置，独立保留 400 例作盲测。优先对照 Key 8 短行合并，再测 Key 9 标量种子。Key 10 如已开工则先完成。
"""
write(old,summary)
log=P.parent/'ICT/OPTIMIZATION_LOG.md'
s=log.read_text(encoding='utf-8')
anchor=next(l for l in s.splitlines() if l.startswith('| **2323') and '`v7.14`' in l)
assert '53.70' in anchor
row='| **2323 `ConfusionTransposeD`** | `v7.15` | 2026/12/12 | **Pending** | — | — | — | Key 5 output stripes, folded first axis and exact tails. B2 vs v7.14 1.5623× on 340 targeted, 1.0107× on 500. |'
entry="""### [GPT Turn] 2323 v7.15 - 2026-12-12 Asia/Shanghai (Key 5 release)

- Selected dense_safe after two Gemini candidates and isolated tests. Changed only op_host/confusion_transpose_d_tiling.cpp and op_kernel/confusion_transpose_d.cpp in the template. Folded the first unit-divisor term, overlapped input DMA with table construction, protected unused seed products, split output at physical 512 B boundaries and kept partial tiles whole when capacity permits. Misaligned words fall back to core 0.
- g++ -O3 C++17 passed 37,069 byte-exact executions including typed reruns, plus 522 routing checks. CANN 9.1.0 built 11 dtypes on Ascend 910B2. Final 3,605 configuration executions plus 2 supplemental holdout rechecks passed. B3 simulator passed 6 fresh outputs. Other entry hashes unchanged across all dtypes.
- Against V7.14, 340 targeted 1.5623× (334 faster, 5 slower, 1 tied), 500 overall 1.0107× (23 hit Key 5 at 1.2629×), holdout 400 1.0054× (zero hits). 5×820 FP32 off32 4.20 → 2.42 µs. Four >10% slowdowns on other keys across the two general suites did not recur in the 128-call rechecks. No score inferred.
- ConfusionTransposeD_2323_v7.15.zip 60,323 B, 38 LF files, CRC verified, SHA-256 41e11d934dd8856d93e4c3d35d90837233071ce74715ba9c978de4db8f51de31. V7.14 Pass 53.70 unchanged. Evidence and Gemini_2323_next.zip in 2323/validation_v715/. Next test Key 8 short-row coalescing and Key 9 seed construction independently.
"""
if row not in s:
 assert '| `v7.15` |' not in ''.join(l for l in s.splitlines() if l.startswith('| **2323'))
 before=log.read_bytes()
 s=s.replace(anchor,anchor+'\n'+row,1).rstrip()+'\n\n'+entry
 assert before==log.read_bytes()
 write(log,s)
assert log.read_text(encoding='utf-8').count(row)==1
print('Verified V7.15 and recorded Pending, V7.14 53.70 retained')
