# 2323 ConfusionTransposeD：微核瘦身与访存优化应用方案

日期：2026-12-11，Asia/Shanghai。用途：交给代码生成代理分阶段实现、验证和交付。

## 1. 执行结论与当前基线

推荐顺序：**校准冷热计时 → dtype编译期裁剪 → 对照已有尾块隔离候选 → 小张量整块Gather → 单个微核试验裸CCE → 依赖驱动的同步与流水优化**。Host门槛回退作为独立消融，不预先认定能拿回分数。

本题是字节重排，主要机会是减少指令、地址计算、碎DMA及不必要的同步。CtcLossV2的数值空间变换、PadV3Grad的折叠求和不能直接迁入；转置仍必须读写所有有效元素。

| 基线 | Judge结果 | 说明 |
| --- | --- | --- |
| V7.9 | 50/50 Pass，53.78分 | 已报告最高分，必须保留对照 |
| V7.10 | 50/50 Pass，52.64分 | 引入ByteGather和密集Rect尾块 |
| V7.12 | 50/50 Pass，51.50分，Rank274 | 当前 `2323/code/`，已修复循环TPipe问题 |

V7.12提交包为 `ConfusionTransposeD_2323_v7.12.zip`，55878 B，SHA-256：

`e8aeba48360416cd1c4b13d337b6ad74f7d89cfef1960c9f2861d8f9b7a359da`

它已通过28712个本地精度用例、4117次实际910B4执行和3例910B3官方模拟模型。**已有实板数据来自910B4，不是910B3实板。** 当前没有有效SSH，本文件不新增实测成绩。

现有V7.13三组候选见 [验证记录](validation_v713/README.md)：路由回退、V7.9精简算子类、独立尾块key12/13。共87784次本地精度执行通过，但尚未真实CANN编译和真机计时，不能直接当最终提交版。

## 2. 两份方法论中应保留与修正的部分

| 原建议 | 本题采用方式 |
| --- | --- |
| 热路径越薄越好 | 保留；同时看实际执行指令和可达被调函数，不能只看入口符号大小 |
| 40核轮询、前40次必为冷态 | 作为待复现假设；记录实际芯片、可用核数及逐次延迟，不能跨实例照搬 |
| 每KB固定增加0.35–0.48 μs | 仅作为材料中其他算子的经验，不用于本题时间或得分预测 |
| noinline是零风险瘦身 | 改为单变量实验；本项目曾因全局noinline辅助函数出现FATBIN重复符号 |
| 高层API必然有额外开销 | 先查生成代码；部分包装可被内联消除，不能凭类名决定全面重写 |
| 裸DMA任选b16/b32即可安全处理尾块 | 必须核对本机CANN9.1.0原型、单位、padding和边界；不能按总字节数是否整除4来猜指令 |
| vgather后接vadd做数据移动 | 仅允许对索引做整数运算；浮点payload必须位保持，禁止以加0等运算搬运 |
| FlatGather多tile重叠MTE2/V/MTE3 | 当前实现只整块读入一次；优先评估后续V计算与MTE3写出的重叠 |
| 立即回退三个Host门槛 | 保留为独立消融；当前证据没有证明它们是掉分的必然原因 |

本题源码未发现逐元素GM `GetValue()` 或 `PIPE_ALL` 热路径。应继续禁止引入此类回退，而不是把“清除现有GM标量读取/全流水barrier”当成已经定位的工作。

### 2.1 不重复错误的Host归因

实际编译Host并逐字节比较tiling后，用户所列5个宽特征例子，在V7.10与V7.12的key、核数及tiling完全相同。64/96 B还会被 `runBytes % 32 == 0` 直接排除，不会进入FlatPlan。证据见 [route-facts.json](validation_v713/route-facts.json)。

`[7,20,64]` INT64为71680 B：V7.10走key5、1核，V7.12走key11、7核；已测对齐5.20→2.85 μs、偏移32 B时14.77→8.13 μs。Flat可以分块，不能以“整张量放不下UB”推断它原来走多核。因此Batch上限64 KiB只能试验，不能不测就采用。

前五个Judge点、不同形状集的几何平均及静态机器码一致性，均不足以唯一解释总分变化。具体隐藏点耗时和完整评分参考仍未知。

## 3. 阶段0：先建立可信的冷热与指令基线

### 3.1 已核实的V7.12 FP32入口体积

数据来源：[实际ELF比较](validation_v712/elf-compare.json)，单位为字节。

| key | 路径 | 入口text |
| --- | --- | ---: |
| 1 | Strided/通用高维 | 25936 |
| 2 | Compact | 18740 |
| 3 | Small DMA | 3004 |
| 4 | SmallGather | 3744 |
| 5 | FlatGather | 4628 |
| 6 | Grid及运行时回退 | 24536 |
| 8 | RowGather | 3616 |
| 9 | SeedGather | 3256 |
| 10 | ByteGather | 5012 |
| 11 | BatchGather | 3532 |

缩短入口不等于等量减少取指：被调函数若仍会执行，其指令和调用成本必须计入。裁空FP32对象中不会被Host选择的key10，主要减少编译和二进制负担，不能直接算成FP32热路径省时。

### 3.2 计时协议

1. 保留历史“每轮15次、丢前5次、两轮合并20样本中位数”的口径，用于复核旧数据。
2. 另选代表性形状，每个版本连续执行128次，保存全部调用顺序、设备耗时和环境信息，不自动删掉前40次。
3. 分别报告首调用、前40次均值、前N次均值（N为实机报告的可用AIV核数）、后50次中位数、P95及波动。前段/后段仅是观测窗口；只有延迟走势或物理核追踪支持时才称冷态/稳态。
4. 换版本采用ABBA或交错顺序，固定形状、dtype、地址偏移、输入、核数和编译选项；每版本至少三个独立批次。新进程本身不保证I-Cache已清空。
5. PMU采集和主计时分开；记录工具开销及芯片支持字段，不把模拟器周期当实板微秒。

Profiler参数先读实例上的 `msprof --help` / `msprof op --help`；不假定存在通用的 `--warmup 0`。调用次数由基准驱动显式控制。获取物理核信息时，不能把 `GetBlockIdx()==0` 当作固定物理core0；额外诊断代码必须与正式计时版本分开。

不要为填满40个核而把几百字节数据强拆多核，也不要把40视为所有实例的固定可用核数。是否单核取决于实际搬运/计算与调度成本；已有Batch的每批一核收益独立保留。

采集可用的scalar、vector、MTE2、MTE3和I-Cache指标，缺失字段记N/A。流水可重叠，各比例不能直接相加；高scalar或高I-Cache miss是排查线索，不是因果证明。[官方Profiler字段说明](https://github.com/Ascend/msprof/blob/master/docs/en/user_guide/profile_data_file_references.md)说明指标随采样模式和产品而异。

**阶段交付：** `environment.json`、11 dtype入口/被调函数体积表、逐次原始CSV、冷热窗口汇总、实际key/核数/tiling指纹，以及可复跑命令。没有可读反汇编时，可用ELF符号、机器码哈希和已执行PC trace，不能把 `<notavailable>` 当成真实指令解读。

## 4. 阶段1：不动Host路由，先做DTYPE_X裁剪

### 4.1 实现范围

改动优先局限于已有 `op_kernel/confusion_transpose_d.cpp` 与 `.h`；不改变tiling结构和key编号。

- 利用实际CANN生成的 `DTYPE_X`。当元素大小>=4时，合法runBytes是4的倍数，可裁掉对应的16bit Gather分支；前提是逐一核对该helper所有调用者。
- 当元素大小>=2时，真实字节payload专用路径不可达；key10仅对1 B输入保留主体。int8与uint8都必须覆盖。
- 2 B dtype仍可能使用4 B打包Gather，不能机械固定成16bit路径。
- 不能全局假定 `runBytes == sizeof(DTYPE_X)`；连续尾部可能包含多个元素。
- 检查SmallGather、Reorder、Flat/Row/Seed、Grid和Band的分支。仅裁掉已证明不可达的分支，保留位保持复制，不改索引公式或同步。

测试必须适配：现有g++ mock在一个进程中切换dtype，不能固定 `DTYPE_X=float` 后继续把11种输入都当合法测试。应保留显式通用mock模式，另按真实dtype编译/过滤测试；原生CANN则完整构建11种对象，并执行对应dtype用例。非字节key10即使主体被裁空，也要检查自动生成入口和链接是否正常。

**验收：** 所有合法输入输出逐字节一致；Host路由与tiling不变；记录各dtype各key体积变化，再比较首段和后段耗时。此阶段不要顺带noinline、减barrier或改门槛。

## 5. 阶段2：复用现有尾块隔离候选，单独验证noinline

已有候选可直接复用，不要重新从草稿拼接：

- [p1_lean.patch](validation_v713/p1_lean.patch)：恢复V7.9算子类头文件，保留V7.12 Host、Byte和Batch。
- [p2_split.patch](validation_v713/p2_split.patch)：将密集Rect尾块隔离到key12/13，普通key2/6排除新增尾块实现。
- [p0_routes.patch](validation_v713/p0_routes.patch)：仅作门槛回退消融，不默认合入。

先与V7.9/V7.12分别比较，再决定是否与阶段1组合。p2的形状预测不知道实际GM偏移，因此必须单独检查非512 B对齐输出，不能只测对齐矩阵。

`RunCompactFallback`、RectTail或Strided回退可另做noinline实验，但不与上述隔离同时改。使用CANN9.1.0接受的内部链接/模板实例方式，检查FATBIN重复符号、是否实际外提、调用开销和栈访存。**不要把频繁执行的Locate/CopyRange一律外提。** 本项目已有全局noinline导致重复符号的历史，不能称为零风险。

**验收：** 比较入口与实际热调用链总量、11 dtype ELF、真实首段/后段计时；输出未对齐回退清单。32 KiB栈预留记录不等于发生了寄存器spill。

## 6. 阶段3：针对key3试验整块UB重排

### 6.1 先消除碎DMA，再降低API层级

当前SmallTranspose的MTE2指令调用数约为 `groups*lines`，每条可包含多个block；SmallBatches约为 `lines*blocks`，每条可含多个batch。两者MTE3通常都只调用一次，但可能包含多个短段。必须区分“指令调用次数”“burst/block数量”和有效字节，不能把一个多块descriptor计成上百次指令。

新增独立的 `TinyGatherPlan` 实验，先复用现有高层Seed/Gather及事件机制：

1. 只考虑SmallPlan已命中、总量<=16 KiB、整块输入/输出/LUT能够合法驻留UB的形状。
2. 优先试验原key3的32/64/96 B等对齐feature run，以及MTE2发射次数较多的形状；这些正是现有FlatPlan主动排除的区域。
3. 复用Resolve/MakePlan的维度归一化、CTDFlat的extent/stride和小种子递推。不要直接放宽全局FlatPlan，让其他大张量一起改路由。
4. 第一版限制种子<=64个索引，并明确限制索引对齐和有效范围；全表满足UB预算。不满足条件就保持原DMA/Byte路径。
5. 执行一次整块读入、UB内整数索引重排、一次连续写出。<=128 B的极小张量保留原路径作对照；少量UB标量重排也可另测，但不能退成逐元素读GM。

1 B奇数run不强塞16/32bit Gather：保留已通过的ByteGather或DMA。8 B数据按两个32bit字保序复制。浮点、BF16/FP16、NaN payload、负零及所有整数模式均按原始位模式验证，禁止用浮点加法或转换代替复制。

若采用现有p2拓扑，key0–13已占用14种值；实验TinyGather可使用key14和已有CTDFlat ABI，key15保留。不要为dtype再分配key。最终是否保留新key由实测决定。

**验收：** 分别统计DMA调用、burst数、LUT初始化条目和text；覆盖1 B/2 B/4 B/8 B与2D–5D真实布局。按形状/尺寸/对齐标定门槛，不以“能放入UB”替代收益判定。

## 7. 阶段4：只选一个微核试验裸CCE

第一目标为数据全驻留UB、单核、单次读写的Seed/TinyGather；暂不重写全部key，更不把多核Batch当作普通单核模板。

### 7.1 先核对本机SDK

从实例上的CANN9.1.0头文件和已生成代码查清实际支持的DMA/Gather原型、参数单位、mask、repeat、padding及事件用法。接口名含b8/b16/b32不能靠总字节数整除关系猜选；也不能把新架构文档中的 `asc_*` 示例直接粘到dav_c220。

把裸搬运封成“精确读取有效字节/精确写出有效字节”的小适配层，并逐项对照旧实现。现有DataCopyPad的GM/UB stride单位不同，迁移时尤其要核查；[官方接口说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0265.html)可作语义参考，实际签名以本机SDK为准。

### 7.2 UB规划

为输入、输出、LUT和scratch逐区间计算基址、对齐、读写范围与生命周期。总占用包括padding、基址保留和双缓冲，不仅是有效数据。

```text
input   = 受支持的UB区域内首个合法对齐位置
output  = Align(input + paddedInputBytes, outputAlignment)
lut     = Align(output + paddedOutputBytes, indexAlignment)
scratch = Align(lut + paddedLutBytes, scratchAlignment)
end     = scratch + scratchBytes

要求：区域互不越界，end符合本机可用UB及预留；新微核最多184 KiB。
```

不要假定绝对地址0x0000或0x0100天然空闲。不能在同一入口中把高层TPipe分配与手工绝对UB地址无证明地混用。DMA对GM的有效读写不能越界；UB侧对齐补齐和Gather无效lane的索引也必须落在合法区域。

### 7.3 最小同步图

| 生产者 → 消费者 | 必须保证的依赖 |
| --- | --- |
| MTE2输入搬入 → Vector读取输入 | 输入DMA完成 |
| Scalar写LUT → Vector读/扩展LUT | 标量写完成 |
| Vector扩展LUT → Gather读LUT | 相关V指令的RAW/WAR/WAW满足要求 |
| Gather写输出 → MTE3读输出 | 向量输出完成 |
| Scalar直接写输出 → MTE3读输出 | 对应S→MTE3依赖完成，不能只假设S→V会覆盖 |
| MTE3读旧输出 → Vector覆盖该缓冲 | 写回已释放该缓冲 |
| Vector读输入 → MTE2覆盖同一区域 | 输入消费者已完成 |

按真实依赖选择SDK支持的set/wait/barrier，分配不冲突的事件ID。Gather读取LUT不等于已完成对LUT的读取；后续复用不能只靠源码先后顺序。

单次Gather保留<=8192元素限制；不为减少指令而放宽到原V7.8出错的16384。裸CCE正确性必须经实际CANN、官方模型和实板验证；g++的顺序mock不能证明跨流水同步正确。

1.5–2.2 KiB的小核体积仅是探索目标，不是保证，也不是验收的唯一标准。若体积下降但首段或后段变慢，应记录并回退。

## 8. 阶段5：有依赖证明地减少同步、重叠写回

先做简单、可独立归因的变化：

1. Reorder已按8192分段并在每段结束同步；FlatGather外层又分段、又紧接同类barrier。核对所有调用后，先试验消除重复分段或相邻冗余同步，保留有效数据依赖。
2. 再评估小于等于1024 words的单chunk路径，要求实际生成代码更短；不能仅因源码少了一个for就认定汇编更优。
3. 向量商计算存在乘法→Cast→乘法→累加依赖，不批量删除每维barrier。先确认实际流水、访问范围和编译器自动同步。
4. FlatGather输入已一次性读入，优先尝试输出ping-pong，使后续LUT/向量工作与上个tile的MTE3写回重叠。UB重新核算：完整输入＋两份输出＋LUT＋scratch；为每个输出缓冲配置完成依赖。
5. 不提高TQue/TQueBind模板容量到2/4；沿用已经兼容的高层配置，或在独立裸核中证明手工双缓冲合法。

历史上MTE2/LUT重叠尝试约0.9961×、逐项里程表曾使部分小例慢0.5–0.9 μs。当前已有维度合并、整数种子倍增和Host预选Grid，不把这些旧方案重复标作新收益。高维Strided和大张量Slab在微核稳定后再优化。

Host与device耗时分开记录。不要为了“零堆分配”顺手重写Resolve的通用布局逻辑；单纯减少Host计算不等于设备kernel时间自动下降。

## 9. 文件、回归与合入门槛

### 9.1 范围和硬约束

- 仅2323与 `ICT/OPTIMIZATION_LOG.md`；不改2326/2327/2322/2329、rotate_turn.py或日程。不执行git commit/push/reset/checkout。
- `2323/code/`严格保留v6A的38个常规文件；纯LF、末尾LF，不改build.sh/CMake。
- 保持CTDCompact64、CTDSmall32及既有结构的Host/device布局一致；新key复用已有ABI。
- TPipe每核调用最多构造一次，现有队列模板容量1；禁止WordTile、uint16/uint32 TransDataTo5HD。
- 保持512 B输出块跨核独占、Gather<=8192、DMA blockCount<=4095；不混淆逻辑block与物理核。
- 新微核预算<=184 KiB；旧验证路径的峰值188 KiB不要因本轮顺便调整。所有缓冲和padding计入预算。
- CANN9.1.0下编译全部dtype，设备helper标记正确，宏与auto_gen入口兼容；禁止通过mock绕过真实CCE错误。

### 9.2 精度和边界

必须测试11种dtype，而不只是编译11个对象。扩展原生驱动时核对float32/float16/BF16、int8/uint8、int16/uint16、int32/uint32、int64/uint64各自字节数，不能沿用原五dtype驱动的默认4 B分支。

覆盖两种transpose_first、负轴、reshape语义、size1/退化维、高维排列；0D/空张量仅按参考已支持的行为处理。覆盖阈值上下邻点、奇数尺寸、2–16 KiB、32/64/128 KiB、8192 Gather与4095 DMA邻点及32 KiB UB。

输入输出偏移要分别变化。实板优先覆盖0、元素偏移、32、512-elementBytes；uint8明确覆盖511 B。其他dtype的任意字节偏移若受ACL限制，应如实说明，不能把mock覆盖写成实板覆盖。

多核边界至少连续五次更换输入和输出哨兵，检查字节精确输出、输入未改、前后及跨核边界未越界。采用原始payload，包括NaN、负零和整数字节模式。

### 9.3 性能与交付

沿用500形状和 [528分层补充集](validation_v713/hardware_stratified713.py)，并保留批量、偏移、DMA/Gather专项。按尺寸、对齐、dtype和家族报告，列出最坏回退；不把这些权重称作Judge权重。

每阶段交付改动文件/patch、原生CANN编译日志、dtype/key/核数/tiling信息、入口与调用链体积、逐次计时和首段/后段汇总、精度与哨兵计数。主计时与PMU分开，复测任何超出波动的回退。

只有完整原生编译、精度、安全和收益验证通过后，才合入 `2323/code/` 并正式打包。ZIP须38条目、无目录项、`testzip() is None`、逐文件与实测源相同，记录精确字节数和SHA-256。Judge提交前标Pending，不预测会拿回1.14分或承诺隐藏RE永不再现。

## 10. 可直接交给代码生成代理的任务说明

```text
只处理 C:/Users/LENOVO/Desktop/算子赛/2323 和 ICT/OPTIMIZATION_LOG.md。
读取本方案、最新优化日志、validation_v712的package/ELF报告、
validation_v713的route-facts与三份候选patch。

以已通过50/50的V7.12为源基线，同时保留V7.9对照。
先完成阶段0的128次逐次计时能力，再单独实现阶段1的DTYPE_X裁剪；
阶段1不改Host路由、同步、ABI或key编号。
真实CANN验证后，再单独比较现有精简类/尾块隔离候选。
阶段3先用高层API验证整块UB Gather是否有收益，阶段4才下沉一个微核。
不要一次重写所有小核，不直接照搬陌生裸指令签名。

保留38文件、LF、单TPipe、队列模板容量1、512B所有权、8192 Gather、4095 DMA约束。
不使用WordTile、uint16/uint32 TransDataTo5HD；不执行git提交或重置。
每步保存独立patch、完整精度/边界结果、真实入口/调用链体积和冷热计时。
若SSH不可用，完成独立源码和本地验证，明确标注原生验证待完成；
不把CPU模拟耗时或未执行分支当成硬件验证，不生成已验证正式包。
```
