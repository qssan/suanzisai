#include "mock.hpp"
using namespace std;
int main(){
 ofstream f("matrix.csv");
 f<<"cores,N,C,K,bytes,red,ref_A_B_workers,v56_workers,ref_A_B_workspace,v56_workspace,ref_A_B_path,v56_path\n";
 for(int cores:{40,48}){
 long long all=0,drops=0,intra=0,remaining=0;double ratio=0;
 for(int s:{2,4})for(int red=0;red<3;red++)for(int n=1;n<=64;n++)for(int c=1;c<=4096;c++){
  auto a=hostref::run(n,c,c,red,s,cores),b=host56::run(n,c,c,red,s,cores);
  assert(a.w>=b.w&&a.w<=unsigned(cores)&&b.w>0&&a.ws%32==0&&b.ws%32==0);
  all++;drops+=a.w>b.w;intra+=a.w>unsigned(n);remaining+=b.w>unsigned(n);ratio=max(ratio,double(a.w)/b.w);
  if((n==1||n==2||n==4||n==8||n==16||n==24||n==32||n==40||n==48||n==64)&&(c%512==0||c==511||c==513||c==2049||c==96||c==128))
   f<<cores<<","<<n<<","<<c<<","<<c<<","<<s<<","<<red<<","<<a.w<<","<<b.w<<","<<a.ws<<","<<b.ws<<","<<a.path<<","<<b.path<<"\n";
 }
 cout<<"cores "<<cores<<" plans "<<all<<" drops "<<drops<<" intra "<<intra<<" -> "<<remaining<<" max ratio "<<ratio<<endl;
 }
}
