import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
def cases():
 for dt,storage,eb in [(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]:
  for c in [9,10,14,18,20,22,26,28,30,40,48,56,80,100,112,126,127,129]:
   for p in [[0,2,1,3],[0,3,1,2]]:
    d=[2,7,11,c];sh=[d[a] for a in p]
    for bias in [0,32]:yield f'wide_c{c}_p{p[1]}_dt{dt}_b{bias}',d,p,sh,True,dt,storage,bias
  for n in [15,16,17,31,32,33,63,64,65,127,128,129]:
   for tf in [True,False]:
    for bias in [0,512-eb]:yield f'tiny_4x{n}_tf{int(tf)}_dt{dt}_b{bias}',[4,n],[1,0],[n,4],tf,dt,storage,bias
hw.cases=cases
hw.main()
