import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
def cases():
 for dt,storage,eb in [(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]:
  for batch in [2,7,16,48,49]:
   for rows in [16,20,31]:
    for cols in [32,64,128]:
     for bias in [0,32,512-eb]:
      yield f'batch_{batch}_{rows}_{cols}_dt{dt}_b{bias}',[batch,rows,cols],[0,2,1],[batch,cols,rows],True,dt,storage,bias
hw.cases=cases
hw.main()
