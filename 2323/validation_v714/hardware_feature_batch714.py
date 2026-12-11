import sys
sys.path.insert(0,'/workspace/ctd_v78_hw')
import hardware77 as hw
def cases():
    for dt,storage,eb in [(0,'u4',4),(1,'u2',2),(27,'u2',2),(4,'u1',1),(9,'u8',8)]:
        for b in [2,7,16,48]:
            for row in [16,25,31]:
                for col in [32,64]:
                    for f in [1,2,4]:
                        n=b*row*col*f*eb
                        if n<16384 or n>131072 or f*eb>8:continue
                        for bias in [0,32,511]:
                            d=[b,row,col,f];p=[0,2,1,3]
                            yield f'feat_b{b}_r{row}_c{col}_f{f}_dt{dt}_o{bias}',d,p,[d[a] for a in p],True,dt,storage,bias
hw.cases=cases
hw.main()
