import sys
import inspect
import re
sys.path.insert(0, '/workspace/ctd_v78_hw')
import hardware77 as hw

old = 'size*=dt==ACL_UINT8?1:dt==ACL_FLOAT16||dt==ACL_BF16?2:dt==ACL_INT64?8:4;'
assert old in hw.DRIVER
hw.DRIVER = hw.DRIVER.replace(old, '''const int dtypeId=static_cast<int>(dt);
        size*=dtypeId==2||dtypeId==4?1:dtypeId==1||dtypeId==27||dtypeId==6||dtypeId==7?2:dtypeId==9||dtypeId==10?8:4;''')
hw.DRIVER = hw.DRIVER.replace('int main(int argc,char**argv)', '''static std::vector<unsigned char> ReadRaw(const std::string& path,size_t size){
    std::ifstream f(path,std::ios::binary);std::vector<unsigned char> b(size);
    if(!f.read(reinterpret_cast<char*>(b.data()),size))throw std::runtime_error(path);
    return b;
}
int main(int argc,char**argv)''')
hw.DRIVER = hw.DRIVER.replace('Tensor x(xShape,dt,size,"x.bin",true,false,root);',
    'const size_t outputBias=testBias;testBias=outputBias?0:32;\n'
    '        Tensor x(xShape,dt,size,"x.bin",true,false,root);testBias=outputBias;')
old = 'for(int repeat=0;repeat<std::stoi(argv[2]);++repeat) {'
assert old in hw.DRIVER
hw.DRIVER = hw.DRIVER.replace(old, '''const auto original=ReadRaw(root+"/input/x.bin",size);
        const auto golden=ReadRaw(root+"/golden.bin",size);
        for(int repeat=0;repeat<std::stoi(argv[2]);++repeat) {
            const unsigned char salt=repeat+1==std::stoi(argv[2])?0:static_cast<unsigned char>(17+53*repeat);
            auto current=original;for(auto&v:current)v^=salt;
            check(aclrtMemcpy(x.device,size,current.data(),size,ACL_MEMCPY_HOST_TO_DEVICE));
            std::vector<unsigned char> reset(y.allocSize,0xa5);
            check(aclrtMemcpy(y.allocation,y.allocSize,reset.data(),reset.size(),ACL_MEMCPY_HOST_TO_DEVICE));''')
old = 'check(aclrtSynchronizeStream(stream));'
assert hw.DRIVER.count(old) == 1
hw.DRIVER = hw.DRIVER.replace(old, '''check(aclrtSynchronizeStream(stream));
            x.checkGuards();y.checkGuards();
            std::vector<unsigned char> output(size),inputAfter(size);
            check(aclrtMemcpy(output.data(),size,y.device,size,ACL_MEMCPY_DEVICE_TO_HOST));
            check(aclrtMemcpy(inputAfter.data(),size,x.device,size,ACL_MEMCPY_DEVICE_TO_HOST));
            if(inputAfter!=current)throw std::runtime_error("input modified");
            for(size_t j=0;j<size;++j)if(output[j]!=(golden[j]^salt))throw std::runtime_error("repeat output mismatch");''')
source = inspect.getsource(hw.main)
source = source.replace("raw.tofile(folder/'input/x.bin')", "raw.tofile(folder/'input/x.bin');(folder/'golden.bin').write_bytes(gold.tobytes())")
source = re.sub(r'\b15\b', '5', source).replace('records[i*5+5:(i+1)*5]', 'records[i*5:(i+1)*5]')
exec(source, hw.__dict__)


def cases():
    types = [(0,'u4',4),(1,'u2',2),(27,'u2',2),(2,'u1',1),(4,'u1',1),
             (6,'u2',2),(7,'u2',2),(3,'u4',4),(8,'u4',4),(9,'u8',8),(10,'u8',8)]
    for dt,storage,eb in types:
        specs = [([13,65],[1,0]),([20,64],[1,0]),([257,131],[1,0]),
                 ([512,512],[1,0]),([7,20,64],[0,2,1]),
                 ([2,3,4,5,7],[4,2,0,3,1]),([8,8,8,32//eb],[0,2,1,3]),
                 ([2,7,11,64//eb],[0,2,1,3])]
        specs.append(([4,16,4,32//eb],[0,2,1,3]))
        for i,(dims,p) in enumerate(specs):
            for bias in [0,32,512-eb]:
                yield f'all11_d{dt}_s{i}_b{bias}',dims,p,[dims[a] for a in p],True,dt,storage,bias


hw.cases = cases
if __name__ == '__main__':
    hw.main()
