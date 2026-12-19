import sys,random
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
def cases():
 rng=random.Random(7132026);seen=set();old={(2,3,4),(2,7,11),(4,4,4),(8,8,8),(4,8,8),(2,16,8),(4,16,4),(16,4,4),(1,16,16),(1,32,4)}
 types=[(4,'u1',1),(1,'u2',2),(27,'u2',2),(0,'u4',4),(9,'u8',8)]
 while len(seen)<400:
  dt,st,eb=rng.choice(types);b=rng.randint(2,7);h=rng.randint(4,31);w=rng.randint(2,13);run=rng.choice([16,32,64,96,128])
  if (b,h,w) in old or b*h*w*run>16384 or b*h*w*run<1024:continue
  p=[0,2,1,3] if rng.random()<.8 else [0,3,1,2];bias=rng.choice([0,32,512-eb]);key=(dt,b,h,w,run,p[1],bias)
  if key in seen:continue
  seen.add(key);d=[b,h,w,run//eb];name=f'hold_{len(seen)}_r{run}_b{b}_h{h}_w{w}_p{p[1]}_dt{dt}_o{bias}'
  yield name,d,p,[d[a] for a in p],True,dt,st,bias
hw.cases=cases
hw.main()
