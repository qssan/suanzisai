import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
def cases():
 for dt,st,c,eb in [(0,'u4',8,4),(9,'u8',8,8),(27,'u2',48,2)]:
  for bias in [0,32,512-eb]:yield f'raw_dt{dt}_b{bias}',[2,7,11,c],[0,2,1,3],[2,11,7,c],True,dt,st,bias
hw.cases=cases
hw.main()
