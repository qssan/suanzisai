from originals import *
pb=next(P.glob('*v47.0_C1_submit.zip'))
a=read(pb)
k736=read(next((R/'2323/历史压缩包').glob('*2323_V736_V731_NLAST_GRAIN2048.zip')))['code/op_kernel/confusion_transpose_d.cpp'].decode()
if __name__=='__main__':
 print(len(a),hashlib.sha256(pb.read_bytes()).hexdigest())
 for n,e in [(H,'.h'),(T,'.host'),(K,'.cpp')]: (D/('47'+e)).write_bytes(a[n])
 (D/'736.cpp').write_bytes(k736.encode())
 for v,d in [('51',src('51')),('56',src('56')),('ref',{**a,H:(D.parent/'opt_v57/ref.h').read_bytes()})]:
  (D/('47-'+v+'.diff')).write_bytes(diff(a,d).encode())
  print(v,[n for n in a if a[n]!=d[n]])
