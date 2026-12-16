from pathlib import Path
import json,sys
if len(sys.argv)==1:
 import subprocess
 for label,tag in [('lean','c'),('base','c'),('base','d'),('lean','d')]:
  p=Path('b3retry')/label
  p.mkdir(parents=True,exist_ok=True)
  if not (p/'code').exists():(p/'code').symlink_to((Path('b3')/label/'code').resolve())
  subprocess.run([sys.executable,__file__,'cold',str(p.absolute()),tag],check=True)
 sys.exit()
exec(Path('focus.py').read_text().split('def cases():')[0])
h=Path('/workspace/ctd_v713_hw/hardware_holdout713.py').read_text()
exec(h[:h.index('hw.cases=cases')])
pool=standard+list(cases())
def cases():
 for t in pool:
  n=t[0]
  if not (n.startswith(('perm_8x16x64x64_', 'mat_512x512_', 'hold_50_', 'hold_299_', 'hold_33_', 'descriptor_5x819_dt9_', 'descriptor_17x241_dt1_', 'mat_33x63_dt1_')) or n in {'mat_128x128_dt9_off0','mat_256x256_dt0_off0','mat_256x256_dt9_off0'}):continue
  hw.input_biases[n]=0 if t[-1] else 32
  yield t
hw.cases=cases
hw.main()
