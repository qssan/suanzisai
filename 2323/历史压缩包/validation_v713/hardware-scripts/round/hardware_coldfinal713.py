import sys,inspect,re
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
source=inspect.getsource(hw.main)
source=re.sub(r'\b15\b','128',source)
source=source.replace('records[i*128+5:(i+1)*128]','records[i*128:(i+1)*128]')
source=source.replace("'blocks':sorted", "'first_us':times[0],'prefix40mean_us':statistics.mean(times[:40]),'tail50median_us':statistics.median(times[-50:]),'calls':128,'blocks':sorted")
exec(source,hw.__dict__)
def cases():
 specs=[('raw32',[4,16,4,8],[0,2,1,3],0,'u4'),('raw64',[4,16,4,16],[0,2,1,3],0,'u4'),('public1',[2,3,4,5],[0,2,1,3],0,'u4'),('small32',[2,7,11,8],[0,2,1,3],0,'u4'),('wide80',[2,7,11,80],[0,2,1,3],4,'u1'),('small20',[20,64],[1,0],0,'u4'),('seed32',[32,32],[1,0],0,'u4'),('batch7',[7,20,64],[0,2,1],9,'u8'),('byte13',[13,65],[1,0],4,'u1'),('grid512',[512,512],[1,0],0,'u4'),('rect200',[200,100],[1,0],0,'u4'),('perm5',[2,3,4,5,7],[4,2,0,3,1],9,'u8'),('tiny',[2,3],[1,0],0,'u4'),('half20',[20,64],[1,0],1,'u2')]
 for name,d,p,dt,storage in specs:
  for bias in [0,32]:yield f'{name}_b{bias}',d,p,[d[a] for a in p],True,dt,storage,bias
hw.cases=cases
hw.main()
