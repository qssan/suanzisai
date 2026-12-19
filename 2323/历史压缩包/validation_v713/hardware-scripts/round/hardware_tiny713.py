import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
def cases():
 for dt,storage,eb in [(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]:
  for c in [2,3,4,5,6,8,12,16,20,24,32,40,48,56,64,80,96,100,112,120]:
   for b,h,w in [(2,3,4),(2,7,11)]:
    for p in [[0,2,1,3],[0,3,1,2]]:
     d=[b,h,w,c]
     for bias in [0,32,512-eb]:yield f'tiny_c{c}_h{h}_p{p[1]}_dt{dt}_b{bias}',d,p,[d[a] for a in p],True,dt,storage,bias
hw.cases=cases
hw.main()
