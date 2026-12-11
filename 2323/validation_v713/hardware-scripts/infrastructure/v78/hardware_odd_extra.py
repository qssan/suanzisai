import hardware77 as hw
import sys

def cases():
    for dt,storage in [(4,'u1'),(1,'u2'),(27,'u2'),(0,'u4'),(9,'u8')]:
        for h,w in [(127,255),(255,127),(259,133),(513,129),(129,513),(257,513)]:
            for bias in [0,32]:
                yield f'odd_{h}x{w}_dt{dt}_off{bias}',[h,w],[1,0],[w,h],True,dt,storage,bias
hw.cases = cases
hw.main()
