from build import *
s=(S/'verify_bf16_exact.py').read_text(encoding='utf8')
exec(s[s.index('def make(h)'):s.index('def work(v)')])
def inc(n):
 x=(S/n).read_text(encoding='utf8')
 x=x[:x.index('int main()')].replace('int cases=0;', 'int cases=0,bad=0,alt=0;')
 x=x[:x.index('            if((bf&&got')]+'''            bad+=got!=enc<T>(ref);
            tested++;
        }
        float am=0,av=0;
        for(int j=0;j<w;j++)am+=val(a[k+j]);
        am=q(am*(1.f/w));
        for(int j=0;j<w;j++){float d=q(val(a[k+j])-am);av+=q(d*d);}
        float ai=1.f/sqrt(q(av*(1.f/w))+p.epsilon);
        for(int j=0;j<w;j++){
            int l=kind?0:j;
            alt+=out[k+j]!=enc<T>(q(val(a[k+j])-am)*ai*val(g[l])+val(b[l]));
        }
    }
}
int main(){for(int kind:{0,1}){bad=alt=tested=0;trial<uint16_t,uint16_t>(4,48,kind,1);
 printf("kind=%d sequential_diffs=%d/%lld FP32_y_diffs=%d/192\\n",kind,bad,tested,alt);
 assert(bad>0 && !alt);}}
'''
 return x
with zipfile.ZipFile(D/names[1]) as z:
 code=make(z.read(H).decode())
 (D/'layer_norm_v3_tiling_data.h').write_bytes(z.read(F))
(D/'probe_test.cpp').write_bytes(code.encode())
subprocess.run('g++ -O2 -std=c++17 -fno-strict-aliasing -ffp-contract=off probe_test.cpp -o probe_test.exe'.split(),cwd=D,check=True)
subprocess.run([str(D/'probe_test.exe')],cwd=D,check=True)
