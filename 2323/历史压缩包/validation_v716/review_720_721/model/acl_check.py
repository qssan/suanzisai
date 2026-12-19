import ctypes as C
a=C.CDLL("libascendcl.so")
n=C.c_uint()
print("init",a.aclInit(None),"count",a.aclrtGetDeviceCount(C.byref(n)),n.value,flush=True)
rc=a.aclrtSetDevice(0)
print("set",rc,flush=True)
if rc==0:
 print("reset",a.aclrtResetDevice(0))
a.aclFinalize()
print([l.split()[-1] for l in open("/proc/self/maps") if "libascend_hal" in l and "r-x" in l])
syscode=rc!=0
raise SystemExit(syscode)
