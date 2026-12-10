"""Profile complete custom operators using a fixed-seed, multi-case ACL driver."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import numpy as np


def load_ref(code):
    spec = importlib.util.spec_from_file_location("task_reference", code / "samples/reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.impl


def fixtures(family, ref):
    rng = np.random.default_rng(1207)
    if family == 'ln':
        for width in [32, 120, 128, 248, 256, 2048, 2056, 4096, 8184, 8192, 8200, 8296, 16384, 32768, 33024, 65536, 65537]:
            for kind in ['random', 'cancel', 'near']:
                x = rng.normal(size=(3,width)).astype('float32')
                if kind == 'cancel':
                    x[:, ::4] = 1e6
                    x[:, 2::4] = -1e6
                if kind == 'near':
                    x = (4096 + x * np.float32(.001)).astype('float32')
                g = rng.normal(size=width).astype('float32')
                b = rng.normal(size=width).astype('float32')
                yield f'{width}_{kind}', [x,g,b], dict(zip(('y','mean','rstd'),ref(x,g,b))), 'mean', 32
        return
    def encode_bf(x):
        u = x.astype('float32').view('uint32')
        return ((u + 32767 + ((u>>16)&1))>>16).astype('uint16')
    for c,u in [(6,3),(127,63),(128,64),(129,64),(512,256)]:
        for dtype in ['float32','float16','bf16']:
            for kind in ['tie','one_pair','mixed','empty']:
                x = np.ones((3,c),'float32')
                x[:,u:] = 0
                t = np.full((3,c+3),-1,'int32')
                t[:,:u] = np.arange(u)
                t[:,u:u+2] = [u-1,c+1]
                t[:,u+3] = c-1
                if kind == 'one_pair':
                    x[:,:u-1]=4
                    x[:,-1] = .125
                if kind == 'mixed': x = rng.normal(size=x.shape).astype('float32')
                if kind == 'empty': t[:,0]=-1
                enc = encode_bf(x) if dtype=='bf16' else x.astype(dtype)
                scores = (enc.astype('uint32')<<16).view('float32') if dtype=='bf16' else enc
                mode = ['none','sum','mean'][(c+['tie','one_pair','mixed','empty'].index(kind))%3]
                loss,counts = ref(scores,t,mode)
                if dtype=='bf16': loss=encode_bf(loss)
                yield f'c{c}_{dtype}_{kind}',[enc,t],dict(y=loss,is_target=counts),mode,0


def materialize(directory, family, ref):
    directory.mkdir(exist_ok=True)
    files = []
    for name, args, outs, mode, bias in fixtures(family, ref):
        case = directory / name
        (case / "input").mkdir(parents=True, exist_ok=True)
        (case / "output").mkdir(exist_ok=True)
        keys = ["x", "gamma", "beta"] if family == "ln" else ["x", "target"]
        spec = [mode + " " + str(bias)]
        for k, v in list(zip(keys, args)) + list(outs.items()):
            spec.append(" ".join([k, v.dtype.name, str(v.ndim)] + list(map(str, v.shape))))
        for key, array in zip(keys, args):
            array.tofile(case / "input" / (key + ".bin"))
        (case / "case.txt").write_text("\n".join(spec))
        files.append((case, outs))
    (directory / "suite.txt").write_text("\n".join(str(d) for d, _ in files))
    return files


DRIVER = r'''
#include "sample_support.h"
#include "OP_HEADER"
#include <memory>
#include <sstream>
static void run(const std::string& root, aclrtStream stream, int reps) {
    std::ifstream in(root + "/case.txt");
    std::string mode, key, dtype; int rank;
    in >> mode >> testOutputBias;
    std::vector<std::unique_ptr<Tensor>> t;
    while(in >> key >> dtype >> rank) {
        std::vector<int64_t> shape(rank);
        auto type = dtype == "uint16" ? ACL_BF16 : dtype == "float16" ? ACL_FLOAT16 : dtype == "int32" ? ACL_INT32 : ACL_FLOAT;
        size_t size = (type == ACL_FLOAT16 || type == ACL_BF16) ? 2 : 4;
        for(auto &d:shape){ in >> d; size *= d; }
        bool input = key=="x" || key=="gamma" || key=="beta" || key=="target";
        t.emplace_back(new Tensor(shape,type,size,(key+".bin").c_str(),input,false,root));
        if(!input) std::cout << "align " << key << " " << (reinterpret_cast<uintptr_t>(t.back()->device)&511) << "\n";
    }
    for(int j=0;j<reps;++j) {
        uint64_t size=0; aclOpExecutor* executor=nullptr;
        check(WORKSPACE_CALL);
        void* buffer=nullptr;
        if(size) check(aclrtMalloc(&buffer,size,ACL_MEM_MALLOC_HUGE_FIRST));
        check(OP_CALL(buffer,size,executor,stream));
        check(aclrtSynchronizeStream(stream));
        if(buffer) check(aclrtFree(buffer));
    }
    for(size_t i=FIRST_OUTPUT;i<t.size();++i) t[i]->save(root);
}
int main(int argc,char** argv) {
    try {
        check(aclInit(nullptr)); check(aclrtSetDevice(0)); aclrtStream s; check(aclrtCreateStream(&s));
        std::ifstream cases(argv[1]); std::string root;
        while(std::getline(cases,root)){ std::cout << "case " << root << std::endl; run(root,s,std::stoi(argv[2])); }
        check(aclrtDestroyStream(s)); check(aclrtResetDevice(0)); check(aclFinalize()); return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}
}
'''


def execute(command, env, cwd, log):
    with log.open("w") as f:
        subprocess.run(command, env=env, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("family", choices=["ln", "ml"])
    p.add_argument("--run", default="a")
    args = p.parse_args()
    variant = Path(args.variant).resolve()
    code = variant / "code"
    case_root = variant / ("checks_" + args.run)
    case_root.mkdir(exist_ok=False)
    refcode = Path("ln7" if args.family == "ln" else "ml").resolve() / "code"
    files = materialize(case_root, args.family, load_ref(refcode))
    op, aclop, inputs, warg = (
        ("layer_norm_v3", "aclnnLayerNormV3", 3, "t[0]->tensor,t[1]->tensor,t[2]->tensor,1,1,1e-5,t[3]->tensor,t[4]->tensor,t[5]->tensor")
        if args.family == "ln" else
        ("multilabel_margin_loss", "aclnnMultilabelMarginLoss", 2, "t[0]->tensor,t[1]->tensor,&mode[0],t[2]->tensor,t[3]->tensor"))
    opp = code / "build/packages/vendors" / (op + "_custom")
    env = os.environ.copy()
    for key, extra in [("ASCEND_CUSTOM_OPP_PATH", opp), ("LD_LIBRARY_PATH", opp / "op_api/lib")]:
        env[key] = str(extra) + ":" + env.get(key, "")
    support = (code / "examples/sample_support.h").read_text()
    support = support.replace("struct Tensor {", "inline size_t testOutputBias=0;\nstruct Tensor {\n    void* allocation=nullptr;")
    old = "check(aclrtMalloc(&device, std::max(size_t(1), size), ACL_MEM_MALLOC_HUGE_FIRST));"
    assert old in support
    support = support.replace(old, """check(aclrtMalloc(&allocation, size+1024, ACL_MEM_MALLOC_HUGE_FIRST));
        device = reinterpret_cast<void*>(((reinterpret_cast<uintptr_t>(allocation)+511)&~uintptr_t(511)) + (input?0:testOutputBias));""")
    support = support.replace("aclrtFree(device);", "aclrtFree(allocation);")
    (case_root / "sample_support.h").write_text(support)
    source = DRIVER.replace("OP_HEADER", "aclnn_" + op + ".h").replace("WORKSPACE_CALL", aclop + "GetWorkspaceSize(" + warg + ",&size,&executor)").replace("OP_CALL", aclop).replace("FIRST_OUTPUT", str(inputs))
    (case_root / ("test_aclnn_" + op + ".cpp")).write_text(source)
    shutil.copy(code / "examples/CMakeLists.txt", case_root)
    execute(["cmake","-S",".","-B","build","-DOPP_ROOT="+str(opp)],env,case_root,case_root/"config.log")
    execute(["cmake","--build","build","-j4"],env,case_root,case_root/"compile.log")
    cmd = [str(case_root/"build/sample"),str(case_root/"suite.txt"),"11"]
    execute(["msprof","--application="+" ".join(cmd),"--output="+str(case_root/"profile")],env,case_root,case_root/"profile.log")
    samples = []
    for f in (case_root/"profile").rglob("op_summary*.csv"):
        with f.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                if row["Op Name"].lower().replace("_","") == op.replace("_",""):
                    samples.append(row)
    assert len(samples) == 11*len(files), (len(samples),len(files))
    results = {}
    for i, (case, expected) in enumerate(files):
        rs = samples[11*i+3:11*(i+1)]
        errors = {}
        for key, gold in expected.items():
            actual = np.fromfile(case/"output"/(key+".bin"), dtype=gold.dtype).reshape(gold.shape)
            double_a, double_b = actual.astype("float64"), gold.astype("float64")
            tol = .001 if gold.dtype == np.float16 else .0001 if gold.dtype.kind=="f" else 0
            errors[key] = {"bad":int((~np.isclose(double_a,double_b,rtol=tol,atol=tol,equal_nan=True)).sum()),
                           "max_abs": float(np.max(np.abs(double_a-double_b)))}
        ts = [float(r["Task Duration(us)"]) for r in rs]
        results[case.name] = {"median_us": statistics.median(ts), "samples_us":ts,"outputs":errors,
                              "blocks":sorted(set(r["Block Num"] for r in rs)),"tasks":sorted(set(r["Task Type"] for r in rs))}
    out = variant/(args.run+".json")
    out.write_text(json.dumps(results,indent=1))
    failures = [k for k,v in results.items() if any(o["bad"] for o in v["outputs"].values())]
    print(variant.name, "shapes", len(results), "failed", failures)
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
