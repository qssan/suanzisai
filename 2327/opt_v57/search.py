from originals import *
import re
def find(data,depth,name):
 try:
  with zipfile.ZipFile(data) as z:
   for n in z.namelist():
    if re.search(r'v47(?![0-9])',n,re.I):print(name,n)
    if depth and n.lower().endswith('.zip') and z.getinfo(n).file_size<50000000:find(io.BytesIO(z.read(n)),depth-1,n)
 except zipfile.BadZipFile:pass
for f in R.rglob('*.zip'):find(f,3,f.name)
