from pathlib import Path
import json,hashlib,difflib,re,zipfile
R=Path(__file__).resolve().parent;P=R.parent;M=json.loads((R/'source-manifests.json').read_text())
write=lambda p,s:p.write_text(s,encoding='utf-8',newline='\n')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((P/'ConfusionTransposeD_2323_v7.14.zip').read_bytes())=='4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4'
assert {n:sha((P/'code'/n).read_bytes()) for n in M['baseline']}==M['baseline']
with zipfile.ZipFile(P/'ConfusionTransposeD_2323_v7.14.zip') as z:
 for tag,m in M.items():
  if tag=='baseline':continue
  patch=[]
  for n,h in m.items():
   data=(R/'work'/tag/'code'/n).read_bytes();assert sha(data)==h and b'\r' not in data and data.endswith(b'\n')
   patch.extend(difflib.unified_diff(z.read('code/'+n).decode().splitlines(True),data.decode().splitlines(True),fromfile='v7.14/'+n,tofile=tag+'/'+n))
  write(R/(tag+'-v714.patch'),''.join(patch))
local=json.loads((R/'local-summary.json').read_text())
for tag in ['mix']:
 assert 'raw2614' in str(R/(tag+'-raw2614.log')) and 'RAW_MODEL_CASES=2614' in (R/(tag+'-raw2614.log')).read_text()
 local[tag]=dict(local['fold']);local[tag]['compiled_payload8_checks']=216;local[tag]['compiled_payload8_byte_exact']=195
for tag in ['fold_safe','mix_safe']:
 assert 'totalChecked=1160 totalRawExecuted=899' in (R/(tag+'-direct.log')).read_text()
 local[tag]={'direct_checks':1160,'direct_byte_exact_executions':899,'direct_tiling_only_checks':261,'includes_new_seed_padding_counterexample':True,'cpu_path_equivalence_to':tag.replace('_safe',''),'high_level_suite_reused_by_preprocessor_equivalence':30527,'native_compile':'Pending fresh SSH','native_timing':'Not measured for safety patch','failures':0}
local['mix_safe']['compiled_payload8_checks']=216;local['mix_safe']['compiled_payload8_byte_exact']=195
write(R/'local-summary.json',json.dumps(local,indent=2)+'\n')
observed={
 'evidence_level':'Console summaries observed before SSH disconnect; complete raw hardware reports remain on remote host and have NOT yet been fetched',
 'board':'Ascend910B2','cann':'9.1.0','remote_root':'/workspace/ctd_v715_hw',
 'native_build_pass_tags':['c01','c02','fold','split','mix'],
 'original_comparison':{
  'c01':{'configuration_executions':2757,'geo500':1.0015807774311398,'geo_key5_340':1.0590502408411535,'geo_holdout400':0.9980335605837942,'key5_entry_fp32_bytes':3356,'key5_entry_fp16_bytes':3580},
  'c02':{'configuration_executions':2757,'geo500':0.9942243143550064,'geo_key5_340':1.0600034864771899,'geo_holdout400':1.0000861928868798,'key5_entry_fp32_bytes':3040,'key5_entry_fp16_bytes':3200},
  'fold':{'configuration_executions':2757,'geo500':0.9973453102756894,'geo_key5_340':1.1019481792264655,'geo_holdout400':1.0013423813369775,'key5_entry_fp32_bytes':1808,'key5_entry_fp16_bytes':1920},
  'split':{'configuration_executions':2757,'geo500':0.9929367451047327,'geo_key5_340':1.0337887005436588,'geo_holdout400':0.9983602105569956,'key5_entry_fp32_bytes':1736,'key13_entry_fp32_bytes':2012}},
 'fresh_comparison500_observed':{'baseline_tags':['final715a','final715b'],'mix_geo500':0.9994227536531478,'fold_geo500':1.0027182313565928},
 'fresh_key5_holdout_cold_results':'Pending retrieval; nohup run-mix.sh was running at disconnect',
 'root_access':'Existing persistent SSH forcibly closed by jump host; reconnect explicitly returned platform authorization denied',
 'safe_sources':'fold_safe/mix_safe are NOT native-built or timed yet; do not relabel old results as safe-version measurements'}
write(R/'native-observed.json',json.dumps(observed,indent=2)+'\n')
write(R/'status.json',json.dumps({'state':'needs_fresh_ssh','main_code':'V7.14 unchanged, Pass53.70','official_v715_zip_created':False,'preferred_next_candidate':'fold_safe, subject to completed fresh A/B and safety-patch CANN verification','raw_hardware_evidence_downloaded':False,'local':'All completed checks saved','request':'Latest SSH command needed; old jump authorization denied'},indent=2)+'\n')
report='''# 2323 V7.15 候选验证进度（2026-12-12）

## 当前结论

正式`2323/code/`仍是V7.14（Pass53.70），原提交ZIP SHA256保持`4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4`。**尚未生成正式V7.15提交包**。

SSH旧长连接被跳板机强制断开；再次连接明确返回`platform authorization denied`。新SSH命令已异步请求。后台任务用nohup运行，原始工程、编译产物与结果位于`/workspace/ctd_v715_hw/`；末轮完成状态、部分新A/B和B3模型仍待连接恢复后处理。这里记录的是已看到的控制台汇总，完整原始真机证据尚未取回，不能伪称已冻结。

## 原始包与独立复核

Gemini原始包167243 B，SHA256 `2f7c6d00ee1dd1b96406d6b41e3fdde074c039180a7fb0cb921e29265112e442`，90项，CRC通过。两候选均38基线路径、LF、只有Kernel cpp不同，逐文件hash与声明一致。

实际交付脚本使用-O2，dtype-specialized命令也未显式传DTYPE_X；由于其ref harness未在本ZIP提供，不能由脚本直接确认其环境的编译期dtype覆盖。独立复核使用本地V7.14标准套件、**-O3及全部11组DTYPE_X**，并修正直测模型UB断言的三元运算符优先级、SmallGather高度的word2标记解析。

每个原件及fold/split消融：30527高层逐字节 +2614原raw模型逐字节 +898新增直接raw逐字节 =**34039次逐字节执行**；另有261项只检查tiling/保护路由，合计34300项检查。不能把后者全部叫做逐字节执行。新增直接套件含原600随机几何及4个16维补充保护检查。全部通过，raw最大UB188416 B。原件1新增零Cast的Key5为202/536，原件2为89/536，与报告一致。

mix另增加真实编译期64位分支直测216项（195实际raw执行）；详见日志。CPU模型是Vector语义队列和同步/边界检查，DMA即时完成，不能换算NPU周期。

## 已观察到的真实CANN / 910B2数据

五个版本c01/c02/fold/split/mix均通过CANN9.1.0全11 dtype编译，各版本297项all11基础套件通过，原件及消融还通过340项Key5严格变更输入测试。以下四个版本各2757次配置执行全部通过（重复轮次计入），包括两轮500、两轮340 Key5、400holdout、28常规窗口与12 Key5窗口等。

| 版本 | 500几何加速 | Key5专项340 | holdout400 | FP32 Key5入口B |
| --- | ---: | ---: | ---: | ---: |
| 原件1 padded LUT | 1.001581× | 1.059050× | 0.998034× | 3356 |
| 原件2 grouped seed | 0.994224× | 1.060003× | 1.000086× | 3040 |
| fold：移除grouped，仅折叠首轴+DMA重叠 | 0.997345× | 1.101948× | 1.001342× | 1808 |
| split：Host预选padded，独立Key13 | 0.992937× | 1.033789× | 0.998360× | 1736（Key13另2012） |

模型的指令调用数下降没有直接转成全集收益。真实例子：原件2 FP32五维2.59→4.85 µs、INT64 3.26→3.72 µs；原件1对应INT64 3.26→2.69 µs。没有PMU/I-cache停顿证据，不将原因断言为某一种流水或固定每KB取指成本。

mix将padded只编译给8 B载荷，其他dtype使用较小fold路径。为减少时间漂移，再次交错两轮新基线对照；已读到的500结果为**fold 1.002718×、mix 0.999423×**，整体接近持平。Key5/holdout/128调用窗口的末轮数据尚未取回。倾向优先fold路线，但没有提前宣布最终赢家。

## 新发现的首轴折叠边界

有效Host输入：FP16 `[3,2,3,3,1051]`逆序置换，UB预算188192 B。Host合法选Key5，words56754、tileWords9712、step37836。最后有效块只有2词，但仍标量初始化8个种子；索引56758/56759的有符号乘积分别为2147495688/2147533524，超过INT32_MAX。

这是新折叠代码的C++有符号溢出边界，涉及**未被最终Gather读取的补齐项**；没有声称它已导致既有真机RE。已在fold_safe/mix_safe隔离候选将乘法改为uint32乘法后转回int32，消除该未定义行为。专用Host算术审计及新增真实raw反例通过。

修补后各1160项直接检查（899次raw执行、261项tiling检查）通过；mix_safe的编译期64位分支另216项/195次raw执行通过。归一化断言__FILE__目录名后，两safe版的CPU预处理路径与各自已通过全套的原版本逐字节相同，证明该修补只影响被高层mock排除的raw代码。**safe版真实CANN编译、ELF和NPU/B3验证尚待恢复SSH，旧测量不能直接署名为safe版已测。**

## 恢复连接后的步骤

1. 读取initial-run.exit、key5-run.exit、tuned-run.exit、mix-run.exit及全部JSON，取回远端analysis.json，核对所有输入、哨兵、失败数和源码manifest。核对实际板卡，避免混用其他实例时序。
2. 编译fold_safe（以及需要时mix_safe）；比较原fold与安全版全部11 dtype ELF机器码。即使机器码一致也记录源码身份，并补跑B3新鲜输出模型和所需边界门禁。
3. 用完成的新Key5/holdout/调用窗口选版，明确500全体近持平、专项收益及退化；达到合入条件后再将精确38文件应用主目录、生成V7.15 ZIP和完整证据，追加正式记录。
4. 保留V7.14已通过包作为对照；不把候选状态写成已发布或Judge通过。原始补丁、所有消融补丁、模型、日志和指纹都在本目录，暂保留work供续跑。

仅操作2323及ICT共享日志；未触碰其他题、自动化、rotate_turn.py或Git历史。
'''
write(R/'README.md',report)
log=P.parent/'ICT/OPTIMIZATION_LOG.md';s=log.read_text(encoding='utf-8');marker='### [GPT Turn] 2323 v7.15 candidates - 2026-12-12 Asia/Shanghai'
if marker not in s:
 s+='\n'+marker+''' (original Gemini candidates, native ablations; fresh SSH required)

- Received original715ZIP167243B,SHA2562f7c6d00ee1dd1b96406d6b41e3fdde074c039180a7fb0cb921e29265112e442,90entries,CRCpass. Both candidate trees38baselinepaths,LF,onlyKernelCPPchanged anddeclaredfilehashesverified. UsedO3andexplicit11DTYPE_Xbuilds forindependentverification; deliveredscriptwasO2anditsrefharnesswasnotprovided. Fixeddirect-modelUBassertprecedenceandword2SmallGatherheightdecoding.
- c01,c02,fold,split each34039byte-exactexecutions+261tiling-onlychecks=34300PASS; do notlabelallchecksbyte-exact. mixsamefullsuitePASSplusactualcompile-time64-bitraw195executions/216checks. New600randomgeometrysuiteandadditional16Dprotectionincluded. Rawpeak188416B; CPUmodelnotMTEtiming.
- ActualAscend910B2/CANN9.1.0buildall11dtypePASSforc01,c02,fold,split,mix. Originalc01/c02/fold/spliteach2757configurationexecutionsPASS,including297all11,340strictKey5,two500,two340,400holdoutand128-callwindows. Consoleobservations: c01geo5001.0015807774/key5_3401.0590502408/hold0.9980335606; c02 0.9942243144/1.0600034865/1.0000861929; fold0.9973453103/1.1019481792/1.0013423813; split0.9929367451/1.0337887005/0.9983602106. Key5FP32symbols3356/3040/1808/1736B,respectively; splitKey13also2012B. NoPMUorI-cachecausalityclaim.
- MoreaggressivemixkeepspaddedLUTonlyfor64-bitpayloadsandfoldelsewhere. Newinterleaved500baselineobservedfold1.0027182314x,mix0.9994227537x; stillnearneutraloverall, notuniversalwins. FreshKey5/holdout/coldresultspendingretrieval. ExistingpersistentSSHwasforciblyclosedandrenewedattemptreturnedplatformauthorizationdenied; requestedfreshSSH asynchronously. nohupjobsandrawfilesremain/workspace/ctd_v715_hw/. Fullrawhardwareevidencehasnotbeendownloaded; thesearestagedconsoleobservations,notclaimedfrozenevidence.
- FoundnewfoldedsignedseedoverflowonvalidHostFP16[3,2,3,3,1051]reversed,UB188192,words56754,tile9712,step37836: twounusedpaddedseeds2147495688/2147533524exceedINT32_MAX. NoobservednativeREclaim. Isolatedfold_safe/mix_safeuseuint32multiplicationthenint32conversion; each1160directchecks/899rawexecutionPASS, plusmix_safe216typed64checks/195rawPASS. CPUpreprocessedpathequalityverifiedafteronly__FILE__directorynormalization; safeversionsarenotnative-built/timedyet.
- Main2323/codeandV7.14ZIPremainunchanged(Pass53.70,sha4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4). NoofficialV7.15ZIP/ScoreboardPendingrowcreatedbeforegatecompletion. Sourcepatches/manifests,localresults,native-observed,statusandresumeinstructionsunder2323/validation_v715/. NeedfreshSSHtocollectremainingA/B,compilefixedsource,verifyELF/B3,selectandpackage. Nootheroperators/schedules/Githistorychanges.
'''
 write(log,s)
print('PROGRESS_FROZEN; V714_MAIN_AND_ZIP_UNCHANGED; FRESH_SSH_REQUIRED')
