from pathlib import Path
import sys, zipfile

HERE = Path(__file__).resolve().parent
S4 = HERE.parent / 'stage4_v65'
sys.path.insert(0, str(S4))
import verify as v

name = sys.argv[1] if len(sys.argv) > 1 else '2326_S5C_CLEAN_SAFE_PB_V2_CLEAN38.zip'
with zipfile.ZipFile(HERE / name) as z:
    files = {n: z.read(n) for n in z.namelist()}
v.D = HERE
result = v.test('V2', files)
baseline = (S4 / 'PB' / 'outputs.bin').read_bytes()
diff = sum(a != b for a, b in zip(result, baseline)) + abs(len(result) - len(baseline))
print('byte_diff', diff, 'bytes', len(result), flush=True)
assert diff == 0
