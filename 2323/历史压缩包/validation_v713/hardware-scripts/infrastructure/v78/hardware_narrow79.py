import hardware77 as hw

def cases():
 for dt,storage,eb in [(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]:
  for width in [512,2048,4096]:
   for bias in [0,32,eb,512-eb]:
    yield f'narrow_20_{width}_{dt}_{bias}',[20,width],[1,0],[width,20],True,dt,storage,bias
hw.cases=cases
hw.main()
