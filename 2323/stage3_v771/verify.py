from build import *
s=inc('verify_off32_ownership.py').replace("in 'ABC'","in 'A'")
s=s.replace('    return C',"""    for m,n in [(128,256),(256,512),(384,192),(512,1024),(1024,2048),(80,176),(144,80),(128,32768),(32768,64)]:
        add(f'batch{m}x{n}',1,[2,m,n],[0,2,1],[2,n,m])
    add('batch5HD_3d',1,[8,256,512],[0,2,1],[8,512,256])
    return C""")
exec(s)
rows=[x.split(',') for x in (D/'A.csv').read_text().splitlines() if x.startswith('batch5HD_3d,0,')]
print(rows)
assert len(rows)==1 and int(rows[0][7])>0
