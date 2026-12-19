from pathlib import Path
import json,hashlib,textwrap
R=Path(__file__).resolve().parent;m=json.loads((R/'source-manifests.json').read_text());base=R/'work/baseline/code'
if not base.exists():base=Path('/workspace/ctd_v714_hw/work/final/code')
def copy(tag):
 dst=R/'work'/tag/'code'
 for n in m['baseline']:
  p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((base/n).read_bytes())
 return dst
def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')
fold=copy('fold');s=(R/'work/c02/code/op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8')
a=s.index('    // Exact grouped-seed expansion:');b=s.index('    auto pos=',a)
write(fold/'op_kernel/confusion_transpose_d.cpp',s[:a]+s[b:])
pad=copy('split');s=(base/'op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8');original=(R/'work/c01/code/op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8')
a=original.index('            auto tmp=',original.index('__aicore__ inline void RawFlat('));b=original.index('            return;',a)
inner=textwrap.dedent(original[a:b])
head='''__aicore__ inline void RawPadded(GM_ADDR x,GM_ADDR y,const CTDFlat& p)
{
    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes,words=total/word;
    const uint32_t last=p.rank-1,lanes=p.runBytes/word,rows=p.extent[last],rowWords=p.seedWords;
    const uint32_t pitchWords=(rowWords+7U)&~7U,rowCount=words/rowWords;
    const uint32_t rowsPerLcm=p.seedGroup,lcmUnit=p.seedAxis;
    const uint32_t paddedWords=rowCount*pitchWords,tmpBytes=Align32(paddedWords*4U);
    const bool packInOut=Align32(words*4U)<=Align32(total);
    const uint32_t outAt=256+Align32(total),indexAt=outAt+Align32(p.tileWords*word),posAt=indexAt+Align32(p.tileWords*4);
    auto in=(__ubuf__ uint8_t*)uint64_t(256);auto out=(__ubuf__ uint8_t*)uint64_t(outAt);auto index=(__ubuf__ int32_t*)uint64_t(indexAt);
    RawRead(in,x,total);
'''
helper=head+textwrap.indent(inner,'    ')+'}\n'
s=s.replace('__aicore__ inline void RawFlat(',helper+'\n__aicore__ inline void RawFlat(',1)
s=s.replace('    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDSmall);','    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDSmall);\n    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDFlat);')
s=s.replace('    if constexpr (schMode == CTD_SMALL) {','''    if constexpr (schMode == CTD_PADDED) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatGather(x,y,data);
#else
        RawPadded(x,y,data);
#endif
    } else if constexpr (schMode == CTD_SMALL) {''',1)
write(pad/'op_kernel/confusion_transpose_d.cpp',s)
p=pad/'op_kernel/confusion_transpose_d_tiling_key.h';s=p.read_text();s=s.replace('#define CTD_BATCH_LARGE 12','#define CTD_BATCH_LARGE 12\n#define CTD_PADDED 13').replace('CTD_BATCH_LARGE)','CTD_BATCH_LARGE, CTD_PADDED)');write(p,s)
p=pad/'op_host/confusion_transpose_d_tiling.cpp';s=p.read_text(encoding='utf-8');at=s.index('// Experimental whole-UB path')
host='''// Only an already valid generic Flat plan is promoted; ABI and budget are unchanged.
bool PaddedPlan(CTDFlat& f)
{
    if(f.kind!=0||f.rank<2||f.rank>16||!f.wordBytes)return false;
    const uint64_t words=f.totalBytes/f.wordBytes;
    if(f.tileWords<words)return false;
    const uint64_t row=uint64_t(f.extent[f.rank-1])*f.runBytes/f.wordBytes;
    if(!row||row>32)return false;
    const uint64_t gcd=(row&1)?1:((row&2)?2:((row&4)?4:8));
    const uint64_t group=8/gcd,lcm=group*row;
    if(lcm>64)return false;
    const uint64_t pitch=(row+7)/8*8,padded=words/row*pitch;
    const uint64_t tmp=(padded*4+31)/32*32,pack=(words*4+31)/32*32;
    const uint64_t input=(uint64_t(f.totalBytes)+31)/32*32;
    if(pack<=input?tmp>12288:tmp+pack>12288)return false;
    f.seedWords=static_cast<uint32_t>(row);f.seedAxis=static_cast<uint32_t>(lcm);f.seedGroup=static_cast<uint32_t>(group);f.kind=3;return true;
}

'''
s=s[:at]+host+s[at:]
a=s.index('} else if (FlatPlan(');b=s.index('if (!Store(context, flat))',a);s=s[:b]+'PaddedPlan(flat);\n        '+s[b:]
s=s.replace('context->SetTilingKey(flat.kind == 2 ?', 'context->SetTilingKey(flat.kind == 3 ? GET_TPL_TILING_KEY(CTD_PADDED) : flat.kind == 2 ?',1);write(p,s)
p=pad/'tests/ut/op_kernel/test_confusion_transpose_d.cpp';s=p.read_text();s=s.replace('key == CTD_FLAT || key == CTD_ROW','key == CTD_FLAT || key == CTD_PADDED || key == CTD_ROW');write(p,s)
for tag in ['fold','split']:
 m[tag]={n:hashlib.sha256((R/'work'/tag/'code'/n).read_bytes()).hexdigest() for n in m['baseline']}
write(R/'source-manifests.json',json.dumps(m,indent=2)+'\n');print('TUNED_STAGED fold split')
