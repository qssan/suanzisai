from pathlib import Path as P
import json
D=P('verify_local_tmp')
r=json.loads((D/'result.json').read_bytes())
desc={
'32323':('当前 code，短 run 改 grain','SKIP','非原 G2A Host'),
'3G2A':('ClipBand，静态 noinline','SKIP','已有线上 55.14 对照'),
'3G2B':('放宽 5HD 尾面与 x 对齐','FIX','恢复 x 对齐及整面守卫后再测'),
'3G5A':('原 Host + Compact HalfTile','GO','先验尾行与 initcheck'),
'3W51':('5HD 屏障移至循环外','FIX','先做同步和竞态检查'),
'3W52':('非幂次 span','GO','复核非幂次步长'),
'3W53':('四轴以上 Flat 上限 32 KiB','SKIP','更多 fallback，收益待测'),
'3W54':('5HD 宽度上限 256','FIX','补宽度 256 真机覆盖'),
'62326':('当前 code，与 G5B 内容相同','SKIP','同包去重'),
'6G2A':('FastFold 与 Tiny 预取','SKIP','已有 51.78 PASS'),
'6G5B':('提前预取与混精分流','GO','先验跨批 MTE2 同步'),
'7G3A':('排序门槛与 Tiny','SKIP','已交 30.40，对照首选'),
'7G4A':('扩展稀疏裸核和 Brcb','SKIP','已交 29.99，隐藏回退'),
'7G5A':('提前加载 x 与 dt0 Brcb','SKIP','已交 30.06，全负也读 x')}
for a,b in zip('G1234',['3G5A','3W51','3W52','3W53','3W54']):
 desc['3R'+a]=(desc[b][0]+'，另改 grain','SKIP','同名异版，不混用')
def path(v):
 if v in ['32323','62326']:return '232'+v[0]+'/code/（目录快照）'
 if v.startswith('3'):
  if v.startswith('3G2'):return str(next((D/'g2').glob('2323_'+v[1:]+'*.zip')).as_posix())
  t='G5A' if v[-1] in 'AG' else 'W5_'+v[-1]
  return ('verify_local_tmp/wave/' if v[1]=='R' else '2323/2323_910B3_WAVE5_G5_KIT.zip!/')+next((D/'wave').glob('2323_'+t+'*.zip')).name
 if v[0]=='7':return '2327/xray_910b3_2327_stage4_upload.tar.gz!/xray_910b3_2327_stage4/stage4/'+{'7G3A':'2327_G3A_SAFE_SORT_LOW_AND_TINY_CLEAN38.zip','7G4A':'2327_G4A_ZERO_TPIPE_SPARSE64_AND_BRCB_FAST_CLEAN38.zip','7G5A':'2327_G5A_OVERLAPPED_BATCH_DMA_AND_BRCB_DT0_CLEAN38.zip'}[v]
 return '2326/2326_G2A_WIDE_FASTFOLD_PIPEV_TINY_CLEAN38.zip' if v=='6G2A' else '2326/历史压缩包/2326_G5B_BATCHES_EARLY_PREFETCH_MIXEDBF16_CLEAN38.zip'
lines=['''# 三题本地候选包门禁 · 2026-12-20

19 个审计条目，19 个静态通过，19 个 CPU 套件通过。GO 表示进入实机验证或交榜队列，FIX 表示先解除列明的风险或覆盖缺口，SKIP 表示已交、重复或暂缓。优先 2323 套件原版 G5A、2326 G5B，随后 2323 W5_2。2327 保留 G3A。

范围按 15:20 后清单、交接记录和嵌套包确定。排除 archive、历史库批量扫描和已有验证记录的旧 Stage/G1。额外只读核对交接点名的 G5B。2326_HIDEVLAB_BENCH 是五文件压测工具，compare_bench.py 比较日志，不是算子生成器。2326/Gemini code/code 为空。2327/code 与上传 G5A 逐文件相同。2323/gemini_g2/build_g2.py 和 wave5_g5/build_wave5_zips.py 已隔离生成。后者读取当前 code 得到的五份 Host 均与 KIT 异版，不能凭文件名替换。目录快照的 CRC 仅指临时封装。

## 分包结论

每行 PASS 均含 38 文件、code/ 根、0 CR、无 orig/rej、CRC、唯一注册、禁用数学函数及 lambda 扫描、无非 static 自由 noinline 命中、BiSheng CCE pre-flight 返回 0。增删行相对 2323 S3A、2326 S3A、2327 S4A V2。CPU 列为通过数/失败数和峰值 UB 字节。

|日志 ID|路径|改动|增删|门禁|CPU / UB|风险与建议|
|---|---|---|---|---|---|---|''']
for v,x in r.items():
 a,b,c=desc[v]
 cpu={'3':'24848+192 / 0 · 192512','6':'8762 / 0 · 181056','7':'10640 / 0 · 130624'}[v[0]]
 lines.append(f"|{v}|`{path(v)}`|{a}|+{x['plus']} −{x['minus']}|PASS|{cpu}|{b} · {c}|")
lines.append('''
## 实测证据和硬件边界

**2323**　three.log 每版 12,512 + 12,336 例。g++ Host + Kernel 模型校验参考转置、输入不变、每字节只写一次及 512 B 跨核所有权。全排列小矩阵、双方向、四 dtype，all 专项偏移 0..510 步长 2，其他矩阵并非全偏移笛卡尔积。192,512 B 即 188 KiB，距物理上限 4 KiB。focus.log 失败源于临时插桩换行转义，focus_fix.log 每版另过 192 例，36 例进入 shifted。W5_2 命中 48/96/160/192/320/384，W5_4 最大宽 176，不能宣称已覆盖 256。

G5A confusion_transpose_d.cpp:175–205、1171 起，先判 at≥hi、first≥n 再裁剪，32 B 偏移、整除步长、总量≤2³¹−1 才走 band。按物理 512 B 分区裁剪，lo-head 与块长均为 32 的倍数。G2B:212–221 去掉 x 对齐检查并允许 shifted 和非整面，CPU 无错不能证明硬件安全。G5A .h:332–379，HalfTile 行高为 16 倍数，块宽 32/64/128 B，最后不足 16 列仍读整组，需检查未用列初始化。W5_1 取消组间屏障，CPU 同步执行无法证明指令间无冲突。无新增 StreamRuns 或 CTD_EXTGRID。当前 Host:102 起 run<32 改为 kGrain/4，原 KIT 保留行宽相关 grain。

**2326**　缺少 gemini_g1/verify_g1.py，采用 stage4_v65 + stage2_v63 适配器。每份 12,684,184 个值，V57A 参考补入 S3A 混精助手，输出与 S3A、G2A、G5B、当前源码完全相同，byte_diff=0。相对未编码参考的最大绝对误差 FP32/FP16/BF16 为 9.53674e−7 / 0.0222168 / 0.227783，含输出量化，BF16 按顺序舍入后逐位通过。4×48 普通与混精 BF16 均 310 屏障、2 Gather，512×768 为 148512/384，512×4096 为 795552/1024。G5B 分流补测 8767 例、13061656 值、峰值 177984 B，含重复例。layer_norm_v3.h:2673–2688、2883–2890 预取复用 input，V_MTE2 后发起、下一批 MTE2_V，同步模型不能排除异步风险。3666、3771 起宽行分流。未见新增硬编码 EVENT_ID0 或 TransDataTo5HD。按数值路径调用，未模拟完整 ACL 调度。

**2327**　各 10640 例含 216 个代理组合，8 形状 × 3 密度 × 3 dtype × 3 reduction，40 核上限。每份 counts 52899211 项零差异，y 70988 项，18 项位不同，最大归一化误差 FP32 1.95344e−7、FP16/BF16 0，符合原容差，非逐位全等。工作区哨兵、事件清空断言通过。G5A multilabel_margin_loss.h:2518–2538 先读 labels 和 x 再判断全负，2964、3027 特化 dt=0。G4A 放宽 K≤8，仍需注意稀疏标量开销。裸 DMA 分支与向量路径分开，未据 CPU 结果推断无 TPipe 调 PIPE_V 的设备合法性。历史分数来自本地交接记录。

## 可追溯性

原始证据在 verify_local_tmp 下，含 inv、result.json、audit/<ID>/pb.diff 与 cce.log、three.log、focus_fix.log、six.log、ref6.log、7G*.log 和 metrics.csv。此次只补失败的 focus 插桩，未重跑通过套件。无本轮 910B3 编译、mssanitizer 或线上结果。保护路径 git status 原有 7 项修改及 19 项未跟踪，26 项 SHA-256 与初始 state.json 一致。

### SHA-256（目录为临时快照）
''')
lines += [f"- {v} `{x['sha']}`" for v,x in r.items()]
P('LOCAL_TEST_REPORT_20261220.md').write_bytes(('\n'.join(lines)+'\n').encode())
