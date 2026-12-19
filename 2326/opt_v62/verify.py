from build import *
def run(a,v):
    h=a[H].decode()
    body=h[h.index('namespace NsLayerNormV3'):h.index('template<class T>\nclass LayerNormV3 {')]+'\n}\n'
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        (d/'layer_norm_v3_tiling_data.h').write_bytes(a['code/op_kernel/layer_norm_v3_tiling_data.h'])
        src=(D/'mock.cpp').read_text(encoding='utf-8-sig').replace('// KERNEL',body)+(D/'test.cpp').read_text(encoding='utf-8-sig')
        (d/'test.cpp').write_bytes(src.encode())
        subprocess.run(['g++','-O2','-std=c++17','-fno-strict-aliasing','-ffp-contract=off','-DALL_TYPES' if v=='B' else '-DBF_ONLY',d/'test.cpp','-o',d/'test.exe'],check=True)
        subprocess.run([d/'test.exe'],check=True)
if __name__=='__main__':run(generate('B'),'B')
