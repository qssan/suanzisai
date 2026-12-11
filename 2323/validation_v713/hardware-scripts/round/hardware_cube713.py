import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
def cases():
 for dt,st,eb in [(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]:
  for run in [32,64,96,128,160,192,224,256]:
   for b,h,w in [(2,3,4),(2,7,11),(4,4,4),(8,8,8),(4,8,8),(2,16,8),(4,16,4),(16,4,4),(1,16,16),(1,32,4)]:
    if b*h*w*run>16384:continue
    for bias in [0,32,512-eb]:yield f'cube_r{run}_b{b}_h{h}_w{w}_dt{dt}_o{bias}',[b,h,w,run//eb],[0,2,1,3],[b,w,h,run//eb],True,dt,st,bias
hw.cases=cases
hw.main()
