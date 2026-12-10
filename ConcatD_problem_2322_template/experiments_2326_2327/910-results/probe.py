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
    rng = np.random.default_rng(271123)
    if family == "ln":
        for rows, width, kind in [(4, 48, "normal"), (512, 64, "normal"), (128, 256, "normal"),
                                  (16, 2048, "normal"), (4, 8192, "normal"), (1, 32768, "normal"),
                                  (4, 255, "normal"), (4, 256, "scalar"), (4, 256, "near"),
                                  (4, 256, "const"), (4, 2048, "near"), (4, 256, "fp16"),
                                  (4, 256, "mixed"), (4, 48, "ulp"), (4, 256, "ulp"),
                                  (4, 2048, "ulp"), (4, 2056, "normal"), (4, 4096, "normal"),
                                  (4, 8184, "normal"), (2, 8200, "cancel")]:
            dtype = np.float16 if kind in ("mixed", "fp16") else np.float32
            x = rng.normal(size=(rows, width)).astype(dtype)
            if kind == "near":
                x = np.float32(4096) + (x * np.float32(.001))
            if kind == "const":
                x.fill(-8)
            if kind == "ulp":
                local_rng = np.random.default_rng(20261128 + width)
                x = (8192 + local_rng.integers(-6, 7, size=x.shape) * 2.0**-10).astype(np.float32)
            if kind == "cancel":
                x[:, ::4] = 1e6
                x[:, 2::4] = -1e6
            k = 1 if kind == "scalar" else width
            ptype = np.float32 if kind == "mixed" else dtype
            g = rng.uniform(.5, 1.5, k).astype(ptype)
            b = rng.uniform(-1, 1, k).astype(ptype)
            outputs = dict(zip(("y", "mean", "rstd"), ref(x, g, b, 1, 1, 1e-5)))
            yield f"{rows}x{width}_{kind}", [x, g, b], outputs, "mean", 0
    else:
        for rows, classes, u, dist, mode, bias in [
            (4,6,3,"mixed","mean",0), (8,256,0,"mixed","mean",0), (8,256,1,"mixed","mean",0),
            (8,256,128,"mixed","mean",0), (8,256,128,"gap","mean",0),
            (8,256,255,"mixed","mean",0), (8,256,256,"mixed","mean",0),
            (2,4096,2048,"mixed","mean",0), (2,4096,2048,"gap","mean",0),
            (2,4096,2048,"offset","mean",0), (512,128,8,"mixed","none",0),
            (512,128,8,"mixed","none",32), (512,128,8,"mixed","sum",0),
            (512,128,8,"mixed","mean",0), (512,128,8,"mixed","mean",32)]:
            # A shape and density always use the same labels, even across mode, alignment or distribution.
            prng = np.random.default_rng(1127 + rows + classes + u)
            x = prng.normal(size=(rows, classes)).astype(np.float32)
            t = np.full((rows, classes), -1, np.int32)
            for r in range(rows):
                target = prng.permutation(classes)[:u]
                t[r, :u] = target
                if u and u+1 < classes:
                    t[r, u] = target[0]
                if dist == "gap":
                    x[r] *= np.float32(.125)
                    x[r, target] += np.float32(4)
                if dist == "offset":
                    x[r] = np.float32(16384) + x[r] * np.float32(.01)
            outputs = dict(zip(("y", "is_target"), ref(x, t, mode)))
            yield f"{rows}x{classes}_u{u}_{dist}_{mode}_off{bias}", [x, t], outputs, mode, bias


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
        auto type = dtype == "float16" ? ACL_FLOAT16 : dtype == "int32" ? ACL_INT32 : ACL_FLOAT;
        size_t size = type == ACL_FLOAT16 ? 2 : 4;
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
