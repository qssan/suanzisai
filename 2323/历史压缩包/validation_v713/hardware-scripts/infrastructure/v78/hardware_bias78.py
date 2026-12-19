import hardware77 as hw

def cases():
 for dt,storage,width in [(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]:
  for dims,p in [([2,7,11,3],[0,3,1,2]),([2,3,4,5,7],[4,2,0,3,1]),([2,13,3,17],[0,2,1,3]),([20,64],[1,0])]:
   for bias in [width,512-width]:
    yield 'bias_'+str(dt)+'_'+str(bias)+'_'+'x'.join(map(str,dims)),dims,p,[dims[a] for a in p],True,dt,storage,bias
hw.cases=cases
hw.main()
