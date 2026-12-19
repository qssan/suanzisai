import sys,inspect,re,json
from pathlib import Path
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
source=inspect.getsource(hw.main)
sys.path.insert(0,'/workspace/ctd_v713_hw')
import hardware_all11_713 as strict
mode=sys.argv.pop(1)
# Keep strict per-launch input mutation/output poison/guards for all windows.
hw.DRIVER=hw.DRIVER.replace('testBias=outputBias?0:32;','std::ifstream inputBias(root+"/input_bias.txt");if(!(inputBias>>testBias))throw std::runtime_error("missing input bias");')
source=source.replace("raw.tofile(folder/'input/x.bin')", "raw.tofile(folder/'input/x.bin');(folder/'golden.bin').write_bytes(gold.tobytes());(folder/'input_bias.txt').write_text(str(input_biases[name]))")
if mode in ['strict','cold']:
 calls='5' if mode=='strict' else '128'
 source=re.sub(r'\b15\b',calls,source)
 source=source.replace('records[i*'+calls+'+5:(i+1)*'+calls+']','records[i*'+calls+':(i+1)*'+calls+']')
exec(source,hw.__dict__)
rows=json.loads(Path('/workspace/ctd_v715_hw/native-key5-cases.json').read_text())
hw.input_biases={}
def cases():
 for i,(dt,y,x,d,p) in enumerate(rows):
  if mode=='cold' and i>=12:break
  eb=1 if dt in [2,4] else 2 if dt in [1,27,6,7] else 8 if dt in [9,10] else 4
  name=f'k5_{i:04d}_dt{dt}_x{x}_y{y}';hw.input_biases[name]=x
  yield name,d,p,[d[a] for a in p],True,dt,'u'+str(eb),y
hw.cases=cases
hw.main()
