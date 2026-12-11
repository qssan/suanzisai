import hardware77 as hw

def cases():
 for dt,storage in [(0,'u4'),(1,'u2'),(9,'u8')]:
  for a,b in [(2,1024),(2,2048),(3,1024),(4,1024),(2,4096)]:
   for bias in [0,32]:
    yield f're_{a}x{b}_dt{dt}_off{bias}',[a,b],[1,0],[b,a],True,dt,storage,bias
 for n in [6,8,10,12]:
  dims=[2]*n;p=list(reversed(range(n)))
  yield f're_rank{n}',dims,p,dims,True,0,'u4',0
hw.cases=cases
hw.main()
