from pathlib import Path
import difflib, hashlib, shutil, subprocess, sys, tempfile, zipfile

D = Path(__file__).resolve().parent
P = D.parent / '历史压缩包'
K = 'code/op_kernel/confusion_transpose_d.cpp'
T = 'code/op_host/confusion_transpose_d_tiling.cpp'

def get(name):
    with zipfile.ZipFile(P / ('ConfusionTransposeD_2323_' + name + '.zip')) as z:
        assert z.testzip() is None
        return {n: z.read(n) for n in z.namelist() if not n.endswith('/')}

base = get('V736_V731_NLAST_GRAIN2048')
fast = get('V767_RE_GUARDED_COMBO_CODEX_CLEAN38')

def change(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

def build_s2d():
    files = base.copy()
    k = fast[K].decode().replace('\r', '')
    old_guard = '''    const bool useHalf5HD = kPayloadBytes == 2U && run == 2U && p.axisCount == 2U &&
        g.span >= 16U && g.span <= 512U && !(g.span % 16U) && g.inner == g.span &&
        g.width >= 16U && g.width <= 128U && !(g.width % 16U) && !(g.rows % g.width) &&
        g.depth >= 1U && g.depth <= 2U && 2ULL * g.depth * size <= 172ULL * 1024ULL &&
        p.srcStride[0] == 2U && p.srcStride[1] == 2ULL * g.rows && p.srcStride[1] <= 65535U &&
        g.step >= block && g.step <= 65535U && !(reinterpret_cast<uint64_t>(y) & 511ULL) &&
        !(reinterpret_cast<uint64_t>(x) & 31ULL);'''
    new_guard = '''    const bool useHalf5HD = run == 2U && p.axisCount >= 2U &&
        g.span >= 16U && g.span <= 512U && !(g.span & 15U) &&
        g.width >= 16U && g.width <= 128U && !(g.width & 15U) && !(g.rows & 15U) &&
        g.depth >= 1U && g.depth <= 2U && 2ULL * g.depth * size <= 172ULL * 1024ULL &&
        g.step >= block && (p.blockCount == 1U || !(reinterpret_cast<uint64_t>(y) & 511ULL));'''
    k = change(k, old_guard, new_guard)
    files[K] = k.encode()
    return files

def verify_cpu(zip_path):
    mock = P / 'validation_v716/round4/work'
    for half in (0, 1):
        with tempfile.TemporaryDirectory(dir=D) as td:
            w = Path(td)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(w)
            shutil.copytree(mock / 'mock_inc', w / 'inc')
            shutil.copyfile(mock / 'mock_ascend.hpp', w / 'mock_ascend.hpp')
            r = (mock / 'regression.cpp').read_text(encoding='utf8').split('#ifdef NEXT_ARM')[0]
            r += r'''
int main(){
  int hdHits = 0;
  auto trial = [&](const char* tag, int dt, std::vector<int64_t> x, std::vector<int64_t> perm, std::vector<int64_t> out, int tf, int cores){
#ifdef DTYPE_X
    if (dt != 1 && dt != 27) return 0;
#endif
    for(int bias : {0, 32}){
      uint64_t key=0; uint32_t blocks=0; AscendC::SimStats stats{};
      bool ok = RunCTDCase(x, perm, out, tf, static_cast<ge::DataType>(dt), bias, nullptr, nullptr, &stats, &blocks, &key, 1, 196608, cores, -1, 0);
      if(!ok){ std::cerr << "FAIL " << tag << " bias=" << bias << std::endl; return 1; }
      if(stats.trans5hdOps > 0) ++hdHits;
    }
    return 0;
  };
  int rc = 0;
  // 2D fp16/bf16
  rc |= trial("m2d_1", 1, {1024, 2048}, {1, 0}, {2048, 1024}, 1, 48);
  rc |= trial("m2d_2", 1, {256, 1024}, {1, 0}, {1024, 256}, 1, 48);
  rc |= trial("m2d_3", 27, {512, 192}, {1, 0}, {192, 512}, 1, 48);
  rc |= trial("m2d_odd", 1, {256, 260}, {1, 0}, {260, 256}, 1, 48);
  // 3D batched fp16/bf16 (previously MISSED by axisCount==2!)
  rc |= trial("b3d_1", 1, {8, 256, 512}, {0, 2, 1}, {8, 512, 256}, 1, 48);
  rc |= trial("b3d_2", 27, {16, 128, 256}, {0, 2, 1}, {16, 256, 128}, 1, 48);
  rc |= trial("b3d_3", 1, {4, 192, 384}, {0, 2, 1}, {4, 384, 192}, 1, 48);
  rc |= trial("b3d_4", 1, {32, 64, 128}, {1, 2, 0}, {64, 128, 32}, 1, 48);
  rc |= trial("b3d_5", 1, {32, 64, 128}, {2, 0, 1}, {128, 32, 64}, 1, 48);
  // 4D attention-like fp16/bf16 with n1 > 1 (g.inner < g.span!)
  rc |= trial("b4d_1", 1, {4, 64, 128, 1}, {0, 2, 1, 3}, {4, 128, 64, 1}, 1, 48);
  rc |= trial("b4d_2", 1, {4, 16, 16, 32}, {0, 3, 1, 2}, {4, 32, 16, 16}, 1, 48);
  rc |= trial("b4d_3", 1, {2, 32, 8, 64}, {0, 3, 1, 2}, {2, 64, 32, 8}, 1, 48);
  rc |= trial("b4d_4", 27, {4, 8, 64, 32}, {0, 2, 1, 3}, {4, 64, 8, 32}, 1, 48);
  // 5D fp16
  rc |= trial("b5d_1", 1, {2, 3, 4, 128, 256}, {0, 2, 1, 4, 3}, {2, 4, 3, 256, 128}, 1, 48);
  // uint8 with run==2
  rc |= trial("u8_r2", 4, {128, 256, 2}, {1, 0, 2}, {256, 128, 2}, 1, 48);
  // Public T1..T5 + RE + NLAST
  rc |= trial("T1", 0, {2,3,4,5}, {0,2,1,3}, {2,4,3,5}, 1, 48);
  rc |= trial("T2", 1, {2,3,4,5}, {0,2,1,3}, {2,4,3,5}, 0, 48);
  rc |= trial("T3", 27, {3,4,5}, {0,2,1}, {3,5,4}, 1, 48);
  rc |= trial("T4", 4, {3,4,5}, {0,2,1}, {3,5,4}, 0, 48);
  rc |= trial("T5", 0, {2,3}, {1,0}, {3,2}, 1, 48);
  rc |= trial("NLAST", 0, {4,64,128,32}, {0,2,1,3}, {4,128,64,32}, 1, 48);
  std::cout << "S2D_CPU_PASS rc=" << rc << " hdHits=" << hdHits << std::endl;
  return rc || hdHits < 10;
}
'''
            (w / 'test.cpp').write_bytes(r.encode())
            cmd = ['g++', '-std=c++17', '-O2', '-DCTD_SOFT_MOCK', '-I.', '-Iinc', '-Icode', 'test.cpp', '-o', 'test.exe']
            if half:
                cmd.insert(1, '-DDTYPE_X=uint16_t')
            subprocess.run(cmd, cwd=w, check=True)
            res = subprocess.run([str(w / 'test.exe')], cwd=w, capture_output=True, text=True)
            print(f'half={half} rc={res.returncode}: {res.stdout.strip()} | {res.stderr.strip()}')
            if res.returncode:
                raise RuntimeError(res.stderr)

def main():
    files = build_s2d()
    name = '2323_S2D_BATCH5HD_CLEAN38.zip'
    dest = D / name
    with tempfile.TemporaryDirectory(dir=D) as td:
        tmp = Path(td) / name
        with zipfile.ZipFile(tmp, 'w') as z:
            for n in sorted(files):
                z.writestr(zipfile.ZipInfo(n), files[n], zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(tmp) as z:
            assert not z.testzip() and len(z.infolist()) == 38
            assert all(n.startswith('code/') and b'\r' not in z.read(n) for n in z.namelist())
            assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in files.values()) == 1
            assert base[T] == z.read(T)
            z.extractall(td)
        subprocess.run([sys.executable, '-X', 'utf8', P / 'validation_v722_gemini/check_bisheng_cce.py', Path(td) / 'code'], check=True)
        verify_cpu(tmp)
        if '--publish' in sys.argv:
            dest.write_bytes(tmp.read_bytes())
        print(name, tmp.stat().st_size, hashlib.sha256(tmp.read_bytes()).hexdigest())

if __name__ == '__main__':
    main()
