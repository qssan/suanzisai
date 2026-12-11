import hardware77 as hw

def cases():
 for dt,storage,eb in [(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]:
  for rank in range(6,14):
   dims=[2]*rank
   for pi,p in enumerate([list(reversed(range(rank))),list(range(0,rank,2))+list(range(1,rank,2))]):
    for bias in [0,eb,512-eb]:yield f'high_{rank}_{pi}_{dt}_{bias}',dims,p,[dims[a] for a in p],True,dt,storage,bias
  for a,b in [(2,2048),(3,1365),(5,819),(2,4096),(5,820)]:
   for bias in [0,512-eb]:yield f'bound_{a}_{b}_{dt}_{bias}',[a,b],[1,0],[b,a],True,dt,storage,bias
  for f in [17,34,68,257,1025,2050]:
   for bias in [0,512-eb]:yield f'feature_{f}_{dt}_{bias}',[2,2,f],[1,0,2],[2,2,f],True,dt,storage,bias
  for rank in range(5,9):
   dims=[3]*rank
   for pi,p in enumerate([list(reversed(range(rank))),list(range(0,rank,2))+list(range(1,rank,2))]):
    for bias in [0,eb,512-eb]:yield f'oddhigh_{rank}_{pi}_{dt}_{bias}',dims,p,[dims[a] for a in p],True,dt,storage,bias
  dims=[1]*25
  for i in [0,3,6,9,12,15,18,24]:dims[i]=2
  p=list(reversed(range(25)))
  for bias in [0,512-eb]:yield f'rank25_{dt}_{bias}',dims,p,[dims[a] for a in p],True,dt,storage,bias
hw.cases=cases
hw.main()
