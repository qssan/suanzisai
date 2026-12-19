from restore import *
import subprocess,tempfile
p=r.parent
z=zipfile.ZipFile(p/'Gemini_2323_Round4.zip')
files={n:z.read(n) for n in z.namelist() if n not in ('KIT_SHA256.txt','RUN.md','QUEUE.csv','BRIEF.md')}
pool=sources()
buf=io.BytesIO()
with zipfile.ZipFile(io.BytesIO(files['sources.zip'])) as old,zipfile.ZipFile(buf,'w',8) as new:
 records=json.loads(old.read('manifest.json'))
 for n in old.namelist():
  if n!='manifest.json':new.writestr(n,old.read(n))
 for t,f in pool.items():
  if t=='base':continue
  if t in records:
   assert records[t]['tree']==tree(f);continue
  changed=[n for n in f if f[n]!=orig[n]]
  for n in changed:new.writestr(t+'/'+n,f[n])
  records[t]={'changed':changed,'tree':tree(f)}
 new.writestr('manifest.json',json.dumps(records,sort_keys=True,indent=1))
files['sources.zip']=buf.getvalue()
for src,dst in [(p/'review_717_719/device_500.csv','prior/device_500.csv'),(r/'proxy.csv','prior/proxy.csv'),(r/'patches.csv','prior/patches.csv')]:
 files[dst]=src.read_bytes()
groups="""R|矩形选择|离线穷举合法块并对照实际每核 whole|等遍数只试最大可行 h|按有效行求最小 h 后反推 w|以交叉乘法代替等价候选的商比较|先用预算位界过滤 h|只在行遍数改变处跳转|短行一步返回的充分条件|主块与末核分开计价|把索引大小纳入平局判断|把每核首个尾片的代价纳入判断
D|总搬运代价|查出写段下降而总段上升的全部反例|约束读段不升的 Pareto 选择|最小化最忙核的读写段之和|先保读调用不变再优化写段|给短读额外代价|给短写额外代价|按 32 B 跨界次数计代价|按 LUT 初始化次数打破平局|按页内可合并长度估算 CopyRange|按整除尾块加分且限制损失
B|字节尾块|尾段 1 至 31 B 直接复制对照|同核相邻页尾合并|完整 32 行省掉补零|源行距与源行有效长度分开|不足 16 行打包|仅剩一个尾段时分开评估|跨矩阵时重置索引|复用同一列组地址表|窄尾分离到冷 helper|按 dtype 裁剪不可达逻辑
G|网格大块|计算真实每核迭代次数上界|缩 tile 换两次聚合|缩 tile 换四次聚合|完整块复用一次索引|末波收缩有效列数|多矩阵连续编号改递推|头尾单块中间聚合|改按列切分核组|主块按行相邻调度|双区复用事件状态机检查并交原型
S|小张量|单独撤销 S05B 只改下界|拆分 S05B 的 group 守卫|小 group 合并后比较 DMA 读次数|按实际 bytes/reads 选 DMA|4–8 KiB 减少一次种子复制|优先最小 seedWords 的合法组|短行尾步长递推|用 8 词整数种子生成相邻两行|合并最后两段连续输出|在 G09B 的 60 行边界前后消融
N|宽特征|针对 80/96/100 三类做地址基准映射|按 run 与页的公因子切片|多行周期对齐|按短段总量选 grain|按读段与写段差异选 Pack 顺序|跨核末尾对齐损耗剪枝|将尾核相邻残行回收|预合并连续输入串|用有限周期近似页组 LPT|消除一个重复 Locate
K|小核建表|只插桩 Key5 首次读前标量步数|Key5 最内轴 8 词增量种子|Key5 复用末块坐标|Key8 尾分组一次向量加|Key9 增量进位表按活跃轴缩减|Key10 先读后建表事件正确性|Key10 kind2 复用多轴增量|Key11 首批预读和末次排空|Key13 种子长度与实际行距分离|Key13 多次扩展改按倍增
Q|独立正确性|围绕 h=256/512/1024 的行界|宽度 32/64/128 与步幅突变|验证 5HD 两个半块的高低位|跨 4095/4096 DMA 计数|Gather 8191/8192/8193 索引|新增 32 位截断检测不分配巨量内存|独立双语义与负轴变形对照|随机事件延迟下的 UB 重用|同核分配未初始化 UB 污染检查|完整输出每字节恰写一次"""
s=io.StringIO();w=csv.writer(s,lineterminator='\n');w.writerow(['id','track','goal','phase','deliverable'])
for row in groups.splitlines():
 track,name,*targets=row.split('|')
 assert len(targets)==10
 for i,target in enumerate(targets,1):
  for phase,desc,proof in [('A','定位','写独立参照或反例生成器，记录实际触发分支、代价与最小反例'),('B','实现','编写单变量 C++ 补丁或可执行验证器，保存差异及命中证据'),('C','反证','跨第二批几何与边界扰动，逐例对照两个父版本，给出淘汰条件与最小反例')]:
   w.writerow([f'{track}{i:02d}{phase}',name,target,desc,proof])
files['QUEUE.csv']=s.getvalue().encode()
files['BRIEF.md']="""# 第五轮 2323 独立开发与证伪
只在独立 validation_v722_gemini 目录工作。不要连接 SSH、占用 NPU、改正式源码、其他题、版本库、日志或自动化。无需等下一条提示。240 个可验收阶段覆盖 80 个问题，按实际完成程度交付。先做 R01、D01、S01、S02、Q01、Q03、N01，再按优先证据推进余项。已有同树或无分支命中时直接登记，换新机制继续。避免用重复运行凑数量。

## 本轮要回答的三个问题
1. V21_CHAMP32K 在 sweep128 省了 3,050,627 写段，却增加 115,635 读段，693 例读段上升。重点查 229 例读调用上升和 67 例邻域读调用上升。优先交省去按核标量搜索、总段不升的实现。比较 M1110、M1110_T02a、V21_CHAMP16K、V21_CHAMP32K、M1111 及 base。保留不含 S05B 的对照，不要只优化累计写段。按核执行次数报告除模、LUT、分支、同步和最忙核指标。
2. S05B 与 G09B 的实际增量是多少。检查 Key 3/4/8/13，含原有被 guard 挡住的输入、模拟跳过和新增执行分别列出。对 32² UINT8 off32、C96、C100 等退化邻域做独立归因。不要把同一形状或重叠随机前缀算多次。
3. 只在真多步、UB 可行时试流水。先证明确实可达。对 Key 2/6 单独插桩，分别记录 Host 路由、实际进入 Grid/Rect/Copy、命中、变化、跳过、失败。保护 Key 3 主干与对齐 Key 7。所有尝试按机制分开，禁止硬编码具体形状。

## 交付
每完成一组就保存 progress_v722.csv 和 evidence/编号，再继续下一组。定位、实现、反证共享输入但要独立证据。补丁仅一项机制，组合附必要的撤项测试。PASS、NO_HIT、NEGATIVE、DUPLICATE、BLOCKED 分开。用例计数不混入核内调用，执行、跳过、双侧共同执行分别列报。无新收益也交反例。优先交 4 个相互独立且能重放的改动以及两个小组合，交不出时说明实际原因。入围项全部跑完整门禁。提交 validation_v722_gemini.zip、REPORT_V722.md、progress_v722.csv，保留完整门禁原始分片、源码、可重放补丁、所有脚本与真实哈希。超限分卷。外部报告须与包内一致。禁止将预测、历史 A/B 或代理段数写成实测提速。
""".encode()
files['RUN.md']="""# 执行方式
在空目录解压。使用 Python 3.10+ 与 g++ -O3 -std=c++17，保留断言。先检查源码差异再编译。下面命令均在包根目录运行。

    python sweep.py check
    python rebuild.py base M1110 M1111 M1110_T02a V21_CHAMP16K V21_CHAMP32K V21_A1_RECT_COST32K
    python day.py diff V21_CHAMP32K
    python day.py new R02B

day.py new 为新标签恢复 V7.16。把选定父树的 code/ 文件复制到新树的 code/，只改原有文件。先做 n=8 冒烟，完整验证时将 ID 换成实际标签。

    python day.py run ID all
    python sweep.py run ID --mode soft --complete --n 128
    python sweep.py run ID --mode raw --complete --n 128
    python audit.py ID --n 128 --strict
    python challenge.py ID --mode soft --n 1024 --seed 20261215
    python challenge.py ID --mode raw --n 1024 --seed 20261215
    python challenge.py ID --mode soft --n 256 --seed 60261216
    python challenge.py ID --mode raw --n 256 --seed 60261216

固定 500 与 96 仅用于开发。按相同几何分组切分新数据，标出重复，第二种子冻结规则后才打开。邻域种子每树 8 族 × 6 变化，双模不得相加当成新样本。raw 跳过 Key 2/6 等路径，另附分支插桩数据。prior/device_500.csv 为上轮真实 910B3 的 base、top=M1111、band=M1111+T02a 对照，无本轮实测。prior/proxy.csv 是前两包独立复算。soft 的五列差值依次为写段、读调用、写调用、读段、读取字节，raw 为 DMA 写块、Gather 词数、向量屏障、DMA 读次数、读取字节。只用 paired_delta 比共同执行集，单侧另报。最忙核比值以读写段总和为分母，仅在活跃核等于写核且大于 1 时适用。

约束同 V7.16。保持 38 文件、纯 LF 与末尾 LF，ABI 64/32/296/104/432，CTDCompact 为 16 个 uint32_t。单 TPipe、队列模板深度 1，不加 GM 工作区。禁用 WordTile 及 16/32 位 TransDataTo5HD。UB 32 B 对齐，裸核不超 184 KiB，高层不超 188 KiB，并受实际可用量限制。DMA 每条 1 到 4095 段，Gather 每次最多 8192 个元素。以绝对地址做 512 B 输出页单核独占检查，不能从 Host 猜 GM 地址。双语义、空闲核、11 dtype、偏移 0/32/511、低 UB、哨兵、逐字节对照。禁止依赖未验证 API。不要改动工具链校验文件，插桩与生产代码分开，按 day.py diff 生成规范补丁并核对源树与补丁哈希。
""".encode()
files['KIT_SHA256.txt']=''.join(f'{h(b)}  {n}\n' for n,b in sorted(files.items())).encode()
out=p/'Gemini_2323_Round5.zip'
with zipfile.ZipFile(out,'w',8) as f:
 for n,b in sorted(files.items()):f.writestr(n,b)
with zipfile.ZipFile(out) as f:
 assert f.testzip() is None
 directory=r/'kit_check'
 for n in files:
  assert not Path(n).is_absolute() and '..' not in Path(n).parts
  dest=directory/n;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(f.read(n))
subprocess.run([sys.executable,'rebuild.py','base','M1110','M1111','M1110_T02a','V21_CHAMP16K','V21_CHAMP32K','V21_A1_RECT_COST32K'],cwd=directory,check=True)
print('verified',len(files),out.stat().st_size,h(out.read_bytes()))
