from pathlib import Path
s=Path(__file__).with_name("hardware_key5715.py").read_text()
extra="""rows=[]
for dt in (0,1,27,6,7,3,8,9,10):
 for y in (0,1,2,4,31,32,64,127,256,504,508,510,511):
  for d,p in [([3,5,7,9,3],[4,2,0,3,1]),([3,3,3,5,7],[4,2,0,3,1])]:
   rows.append((dt,y,(37*y+29)%512,d,p))
for dt in (1,27,6,7):
 for y in (0,1,2,4,31,32,64,127,256,504,508,510,511):
  rows.append((dt,y,511-y,[3,2,3,3,1051],[4,3,2,1,0]))
"""
start=s.index("rows=json.loads")
s=s[:start]+extra+s[s.index('hw.input_biases={}',start):]
exec(s)
