import hardware77 as hw
import sys

def cases():
    for dt,storage in [(4,'u1'),(1,'u2'),(27,'u2'),(0,'u4'),(9,'u8')]:
        for h,w in [(257,131),(129,131),(511,129),(65,257)]:
            for bias in [0,32]:
                yield f'odd_{h}x{w}_dt{dt}_off{bias}',[h,w],[1,0],[w,h],True,dt,storage,bias
hw.cases = cases
hw.main()
