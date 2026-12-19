from pathlib import Path
import sys
s=Path('collect716.py').read_text()
s=s.replace("tag=sys.argv[1];c=R/'work'/tag","tag='lean';B=R/'b3/base';c=R/'b3/lean'")
s=s.replace("if ref and not p.stem.startswith('v716'+tag): continue","").replace("label=p.stem[len('v716'+tag):] if ref else p.stem","label=p.stem")
a=s.index('for label in [tag+');b=s.index("for f in ['measure.sh'",a)
s=s[:a]+"""assert (R/'board3.exit').read_text().strip()=='0'
for f in ['board3.sh','board3.log','board3.exit','collect3.py']:add(f,R/f)
""" +s[b:]
s=s.replace("p=R/(tag+'.tar.xz')","p=R/'board3.tar.xz'")
exec(s)
