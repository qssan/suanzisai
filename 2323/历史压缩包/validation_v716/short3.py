from pathlib import Path
exec(Path('focus.py').read_text().split('def cases():')[0])
def cases():
 for dt,eb in [(27,2),(1,2),(6,2),(7,2),(0,4),(3,4),(8,4),(2,1),(4,1)]:
  for h in [5,6,7,8,9,11,13,15]:
   for w in sorted(set([255,256,257,4095//h-1,4095//h,4095//h+1])):
    for run in ([2,4,6] if eb==1 else [2,4] if eb==2 else [4]):
     if (run*h>=32 and w!=256) or (run*h*w>16500):continue
     d,p=([h,w],[1,0]) if run==eb else ([h,w,run//eb],[1,0,2])
     for x,y in [(32,0),(511,32),(0,511)]:
      n=f'short_{h}_{w}_{run}_{dt}_{y}'
      hw.input_biases[n]=x
      yield n,d,p,[d[a] for a in p],True,dt,'u'+str(eb),y
hw.cases=cases
hw.main()
