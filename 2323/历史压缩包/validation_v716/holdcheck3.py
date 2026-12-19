from pathlib import Path
import sys,subprocess
if len(sys.argv)==1:
 for label,tag in [('span','c'),('base','c'),('base','d'),('span','d')]:
  p=Path('holdcheck')/label
  p.mkdir(parents=True,exist_ok=True)
  if not (p/'code').exists():(p/'code').symlink_to((Path('b3span')/label/'code').resolve())
  subprocess.run([sys.executable,__file__,'cold',str(p.absolute()),tag],check=True)
 sys.exit()
exec(Path('focus.py').read_text().split('def cases():')[0])
h=Path('/workspace/ctd_v713_hw/hardware_holdout713.py').read_text()
exec(h[:h.index('hw.cases=cases')])
pool=list(cases())
def cases():
 for t in pool:
  if t[0].split('_')[1] not in ('75','50','33','133','202'):continue
  hw.input_biases[t[0]]=0 if t[-1] else 32
  yield t
hw.cases=cases
hw.main()
