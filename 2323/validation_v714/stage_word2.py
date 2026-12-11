from pathlib import Path
import shutil,json,hashlib
R=Path(__file__).resolve().parent
src=R/'work/raw/code';dst=R/'work/word2/code'
if not src.exists():raise RuntimeError('raw candidate missing')
manifest=json.loads((R/'raw-source-manifest.json').read_text())
for n in manifest:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
def load(n):return (dst/n).read_text(encoding='utf-8')
def save(n,s):(dst/n).write_text(s,encoding='utf-8',newline='\n')
h='op_host/confusion_transpose_d_tiling.cpp';s=load(h)
s=s.replace('uint32_t rows, uint32_t cols)\n{','uint32_t rows, uint32_t cols, uint32_t wordHint = 0)\n{',1)
a=s.index('uint32_t SmallGatherHeight(');b=s.index('// Experimental whole-UB',a)
part=s[a:b]
part=part.replace('t.run % 4 == 0 ? 4U : 2U','wordHint ? wordHint : (t.run % 4 == 0 ? 4U : 2U)')
part=part.replace('(t.run % 4 != 0) ? 16U : 8U','word == 2 ? 16U : 8U')
part=part.replace('uint32_t cores, CTDSmall& t)','uint32_t cores, CTDSmall& t, uint32_t wordHint = 0)')
part=part.replace('p.runBytes % 4 == 0 ? 4U : 2U','wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4U : 2U)')
part=part.replace('const CTDSmall* small, CTDFlat& f)','const CTDSmall* small, CTDFlat& f, uint32_t wordHint = 0)')
part=part.replace('static_cast<uint32_t>(p.extent[p.axisCount - 2])))','static_cast<uint32_t>(p.extent[p.axisCount - 2]), wordHint))')
part=part.replace('p.runBytes % 4 == 0 ? 4 : 2','wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4 : 2)')
s=s[:a]+part+s[b:]
a=s.index('bool TinyGatherPlan(');b=s.index('// Byte payloads',a);part=s[a:b]
part=part.replace('const CTDSmall& small, CTDFlat& f)','const CTDSmall& small, CTDFlat& f, uint32_t wordHint = 0)')
part=part.replace('static_cast<uint32_t>(p.extent[p.axisCount - 2])))','static_cast<uint32_t>(p.extent[p.axisCount - 2]), wordHint))')
part=part.replace('p.runBytes % 4 == 0 ? 4 : 2','wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4 : 2)')
s=s[:a]+part+s[b:]
s=s.replace('    CTDSmall small{};','    const uint32_t wordHint = ctd::ElementBytes(context->GetInputDesc(0)->GetDataType()) >= 4 ? 4U : 2U;\n    CTDSmall small{};')
s=s.replace('BatchGatherPlan(plan, ub, cores, batch)','BatchGatherPlan(plan, ub, cores, batch, wordHint)')
s=s.replace('FlatPlan(plan, ub, useSmall ? &small : nullptr, flat)','FlatPlan(plan, ub, useSmall ? &small : nullptr, flat, wordHint)')
s=s.replace('TinyGatherPlan(plan, ub, small, flat)','TinyGatherPlan(plan, ub, small, flat, wordHint)')
s=s.replace('static_cast<uint32_t>(plan.extent[plan.axisCount - 2]))','static_cast<uint32_t>(plan.extent[plan.axisCount - 2]), wordHint)')
s=s.replace('        if (!Store(context, small)) return ge::GRAPH_FAILED;','        if (gatherHeight && wordHint == 2) small.tile |= 0x80000000U;\n        if (!Store(context, small)) return ge::GRAPH_FAILED;')
save(h,s)
k='op_kernel/confusion_transpose_d.cpp';s=load(k)
s=s.replace('uint32_t run, uint32_t rows, uint32_t stride)\n{','uint32_t run, uint32_t rows, uint32_t stride, uint32_t wordOverride = 0)\n{')
s=s.replace('const uint32_t word = WordBytes(run), lanes = run / word;\n    const uint32_t valid','const uint32_t word = wordOverride ? wordOverride : WordBytes(run), lanes = run / word;\n    const uint32_t valid')
s=s.replace('FlatRowOffsets(pipe,index,run,p.extent[last],p.srcStride[last]);','FlatRowOffsets(pipe,index,run,p.extent[last],p.srcStride[last],word);')
s=s.replace('Reorder(b,a,table.Get<uint32_t>(),run,outBytes)','Reorder(b,a,table.Get<uint32_t>(),word,outBytes)')
s=s.replace('Reorder(b, a, table.Get<uint32_t>(), p.run, bytes)','Reorder(b, a, table.Get<uint32_t>(), word, bytes)')
s=s.replace('else if (word == 4) RawReorder<uint32_t>','else if constexpr (kPayloadBytes != 0) RawReorder<uint16_t>(out,in,index,bytes,inputBytes);\n    else if (word == 4) RawReorder<uint32_t>')
s=s.replace('word=kPayloadBytes>=4?4:p.wordBytes','word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes')
s=s.replace('word=kPayloadBytes>=4?4:p.ubLine','word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.ubLine')
s=s.replace('const uint32_t word=WordBytes(t.run),outBytes','const uint32_t word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):((t.tile&0x80000000U)?2U:4U),outBytes')
s=s.replace('''        const uint32_t from=c*p.run+row*uint32_t(p.blocks)*p.run;index[at++]=static_cast<int32_t>(from);
        if(lanes==2)index[at++]=static_cast<int32_t>(from+word);''','''        const uint32_t from=c*p.run+row*uint32_t(p.blocks)*p.run;
        for(uint32_t lane=0;lane<lanes;++lane)index[at++]=static_cast<int32_t>(from+lane*word);''')
s=s.replace('''                    index.SetValue(at++, static_cast<int32_t>(from));
                    if (lanes == 2) index.SetValue(at++, static_cast<int32_t>(from + word));''','''                    for(uint32_t lane=0;lane<lanes;++lane)index.SetValue(at++,static_cast<int32_t>(from+lane*word));''')
marker='        const uint32_t cols = data.srcGap ? data.lines : data.blocks;'
s=s.replace(marker,marker+'\n        const uint32_t height = (data.tile & 0x80000000U) ? (rows % 8 ? (rows + 15U) / 16U * 16U : rows) : SmallGatherAlignedRows(data.run, rows);')
s=s.replace('SmallGather(x, y, data, rows, cols, SmallGatherAlignedRows(data.run, rows))','SmallGather(x, y, data, rows, cols, height)')
s=s.replace('RawSmallGather(x,y,data,rows,cols,SmallGatherAlignedRows(data.run,rows))','RawSmallGather(x,y,data,rows,cols,height)')
save(k,s)
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in manifest}
(R/'word2-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('WORD2_STAGED',len(m))
