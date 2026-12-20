from pathlib import Path
d=Path(__file__).resolve().parent
old=d.parent/'stage4_v65'
s=(old/'build.py').read_text(encoding='utf8')
s=s[:s.index('def bf(')]+s[s.index('def small('):s.index(' pre=h[:')]
s=s[:s.index('names=')]+"""names=['2326_S5A_PURE_FP32_BF16_CLEAN38.zip','2326_S5B_PURE_FP32_BF16_SLIM_DMA_CLEAN38.zip']
"""+s[s.index('with zipfile'):]
s+=(d/'body.inc').read_text(encoding='utf8')+'\n'
p=(old/'build.py').read_text(encoding='utf8')
(d/'build.py').write_bytes((s+p[p.index('def package('):]).encode())
