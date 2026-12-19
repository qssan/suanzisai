import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw

mode=sys.argv.pop(1)
def cases():
    types=[(0,'u4',4),(1,'u2',2),(27,'u2',2),(4,'u1',1),(9,'u8',8)]
    if mode=='key1':
        shapes=[([2,4,8,32,64],[1,3,0,4,2]),([4,8,16,32,16],[2,0,4,1,3]),
                ([2,3,4,8,16,16],[4,2,0,5,3,1]),([3,5,7,11,32],[4,2,0,3,1]),
                ([2]*17,list(range(16,-1,-1)))]
    else:
        shapes=[([512,512],[1,0]),([257,131],[1,0]),([200,100],[1,0])]
    for dt,storage,eb in types:
        for i,(dims,p) in enumerate(shapes):
            for bias in ([0,32] if mode=='key1' else [0,32,511]):
                yield f'{mode}_s{i}_dt{dt}_b{bias}',dims,p,[dims[a] for a in p],True,dt,storage,bias
hw.cases=cases
hw.main()
