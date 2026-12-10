"""Incremental Ascend remote runner (Python >= 3.8). No third-party dependencies."""
import argparse
import base64
import codecs
import datetime
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import uuid

from connection import connection, parse_login

TOOLS = Path(__file__).resolve().parent
BOOT = """python3 -u -c 'import sys; r=sys.stdin.buffer; exec(compile(r.read(int(r.readline())), "ascend-worker", "exec"))'"""
SKIP = set("ascend-tools node_modules build build_out out output dist cmakefiles venv __pycache__ "
           "site-packages dataset datasets checkpoints logs profiler profiling".split())
EXTS = set("c cc cpp cxx h hh hpp hxx inc inl ipp cce cu proto py sh bash cmake mk in "
           "json yaml yml toml cfg ini xml txt md rst csv tsv def map lds s".split())
SPECIAL = {"makefile", "gnumakefile", "dockerfile", "license", "readme", "cmakelists.txt"}


def put_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def template(root):
    for prefix in ("", "code/"):
        base = root / prefix
        required = ("build.sh", "examples/run.sh", "examples/test_aclnn_concat_d.cpp",
                    "op_kernel/concat_d.cpp", "samples/sample.py", "samples/reference.py")
        if all((base / f).is_file() for f in required):
            runner = (base / "examples/run.sh").read_text(encoding="utf-8-sig", errors="replace")
            build = (base / "build.sh").read_text(encoding="utf-8-sig", errors="replace")
            if "sample.py" in runner and " verify " in runner and "ascend910b" in build:
                cd = "cd code && " if prefix else ""
                return cd + "bash build.sh -j4", cd + "bash examples/run.sh"
    return "", ""


def config(root, local):
    path = local / "config.json"
    if not path.exists():
        slug = re.sub(r"[^A-Za-z0-9_-]", "-", root.name)[:40].strip("-") or "op"
        build, test = template(root)
        put_json(path, dict(id=slug+"-"+uuid.uuid4().hex, build=build, test=test,
                            setup="auto", timeoutSec=1200, maxFileMiB=32, exclude=[], extraInclude=[]))
        if build:
            print("已识别 ConcatD 模板，已设置编译和首个 NPU 样例测试。")
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,45}-[0-9a-f]{32}", cfg["id"]):
        raise ValueError("配置中的项目 id 无效，请恢复原值。")
    if type(cfg["timeoutSec"]) is not int or not 1 <= cfg["timeoutSec"] <= 86400:
        raise ValueError("timeoutSec must be 1..86400")
    if type(cfg["maxFileMiB"]) is not int or not 1 <= cfg["maxFileMiB"] <= 512:
        raise ValueError("maxFileMiB must be 1..512")
    for key in ("build", "test", "setup"):
        if not isinstance(cfg[key], str):
            raise ValueError(key + " must be a string")
    for key in ("exclude", "extraInclude"):
        if not isinstance(cfg[key], list) or any(not isinstance(v, str) for v in cfg[key]):
            raise ValueError(key + " must be a list of patterns")
    return cfg


def link(p):
    return p.is_symlink() or bool(getattr(p.lstat(), "st_file_attributes", 0) & 0x400)


def files(root, cfg):
    def match(s, globs):
        return any(fnmatch.fnmatchcase(s, g) for g in globs)
    def denied_dir(p):
        s = p.name.lower()
        return (s.startswith(".") or s in SKIP or s.startswith(("cmake-build-", "build-"))
                or link(p) or p == TOOLS or match(p.relative_to(root).as_posix(), cfg["exclude"]))
    def walk_error(e):
        raise e
    result = {}
    for base, dirs, names in os.walk(str(root), followlinks=False, onerror=walk_error):
        d = Path(base)
        dirs[:] = sorted(n for n in dirs if not denied_dir(d / n))
        for n in sorted(names):
            p, low = d / n, n.lower()
            rel = p.relative_to(root).as_posix()
            if (low.startswith((".", "id_rsa", "id_ed25519", "credentials.", "secrets."))
                    or low.endswith((".pem", ".key", ".pfx", ".p12", ".env"))
                    or low in ("auth.json", "credentials", "secrets")
                    or link(p) or not p.is_file() or match(rel, cfg["exclude"])):
                continue
            if low not in SPECIAL and p.suffix.lower()[1:] not in EXTS and not match(rel, cfg["extraInclude"]):
                continue
            if p.stat().st_size > cfg["maxFileMiB"] * 1024 * 1024:
                raise ValueError("文件超过 maxFileMiB；检查后加入 exclude 或调整上限: " + rel)
            result[rel] = p
    return result


def payload(p):
    data = p.read_bytes()
    if p.suffix.lower() in (".sh", ".bash", ".py") or data.startswith(b"#!"):
        if data.startswith(codecs.BOM_UTF8):
            data = data[len(codecs.BOM_UTF8):]
        data = data.replace(b"\r\n", b"\n")
    return data


def hints(paths):
    entries = sorted(r for r, p in paths.items() if p.suffix.lower() in (".sh", ".bash")
                     or p.name.lower() in ("cmakelists.txt", "makefile") or
                     (p.suffix.lower() == ".py" and any(w in p.stem.lower() for w in ("test", "sample", "verify"))))
    lines = ["[Local project] {} selected files".format(len(paths)), "Possible entry points:"]
    lines.extend("  " + v for v in entries[:35])
    for r, p in sorted(paths.items()):
        if p.name.lower() in ("readme", "readme.md", "readme.rst", "readme.txt"):
            for i, row in enumerate(p.read_bytes()[:65536].decode("utf-8-sig", "replace").splitlines(), 1):
                if re.search(r"(?:bash\s|cmake\s|ctest\b|python3?\s|source\s|\./(?:build|run))", row):
                    lines.append("  {}:{}: {}".format(r, i, row.strip()[:300]))
                    if len(lines) >= 70:
                        return lines
    return lines


class Log:
    def __init__(self, path):
        self.f = path.open("w", encoding="utf-8", newline="\n")

    def raw(self, s):
        if s:
            self.f.write(s)
            self.f.flush()
            sys.stdout.write(s)
            sys.stdout.flush()

    def line(self, s):
        self.raw(str(s) + "\n")


def remote(ssh_args, req, paths, log, batch):
    exe = shutil.which("ssh")
    if not exe:
        raise ValueError("本机没有 ssh 命令。请启用 Windows OpenSSH 客户端。")
    args = [exe, "-T", "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3"]
    if batch:
        args += ["-o", "BatchMode=yes"]
    args += ssh_args + [BOOT]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    result = None
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        worker = (TOOLS / "remote_worker.py").read_bytes()
        proc.stdin.write(str(len(worker)).encode("ascii") + b"\n" + worker)
        proc.stdin.write(json.dumps(req, ensure_ascii=True).encode("ascii") + b"\n")
        proc.stdin.flush()
        if req["mode"] == "probe":
            proc.stdin.close()
        for b in proc.stdout:
            if not b.startswith(b"@ASCEND1 "):
                # Login banners are not protocol and may include account information.
                continue
            ev = json.loads(b[len(b"@ASCEND1 "):].decode("ascii"))
            kind = ev["type"]
            if kind == "probe":
                log.line("SSH: OK | host={} | arch={} | remote Python={} | bash={}".format(
                    ev["host"], ev["arch"], ev["python"], ev["bash"]))
                log.line("Remote workspace (created at first sync): " + ev["workspace"])
                log.line("CANN environment candidates: " + (", ".join(ev["env"]) or "(none found)"))
                log.line("atc on initial PATH: " + str(ev["atc"]))
                log.line("npu-smi info (exit={}):\n{}".format(ev["npu_rc"], ev["npu"]))
            elif kind == "where":
                log.line("Remote: {}:{}".format(ev["host"], ev["workspace"]))
            elif kind == "need":
                needed = ev["paths"]
                if len(set(needed)) != len(needed) or any(r not in paths for r in needed):
                    raise ValueError("Unexpected file request from remote")
                for r in needed:
                    data = payload(paths[r])
                    if hashlib.sha256(data).hexdigest() != req["files"][r][0]:
                        raise ValueError("同步过程中本地文件已改动，请重试: " + r)
                    proc.stdin.write(data)
                proc.stdin.write(b"!")
                proc.stdin.close()
            elif kind == "synced":
                log.line("SYNC: uploaded {files}/{total} file(s), {bytes} source bytes; removed {removed} previously synced file(s).".format(**ev))
            elif kind == "stage":
                log.line("\n[{}] {}".format(ev["stage"].upper(), ev["cmd"]))
            elif kind == "output":
                log.raw(dec.decode(base64.b64decode(ev["data"])))
            elif kind == "stage_end":
                log.raw(dec.decode(b"", final=True))
                dec.reset()
                log.line("\n{}: {} (exit={})".format(ev["stage"].upper(), "OK" if ev["rc"] == 0 else "FAIL", ev["rc"]))
            elif kind in ("note", "error"):
                log.line(("ERROR: " if kind == "error" else "") + ev["message"])
            elif kind == "done":
                result = ev["rc"]
        rc = proc.wait()
        if result is None:
            log.line("没有收到远端完成标记。请检查 SSH/跳板凭据和远端 python3；不要把连接串发到聊天。")
            return rc if 0 < rc <= 255 else 1
        if rc != result:
            log.line("SSH exit={}，与远端退出码 {} 不一致。".format(rc, result))
            return rc if 0 < rc <= 255 else 1
        return result
    finally:
        if not proc.stdin.closed:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        if proc.poll() is None:
            proc.terminate()
        proc.stdout.close()
        proc.wait()


def main():
    parser = argparse.ArgumentParser(description="Ascend SSH build/test runner; no remote Codex required.")
    parser.add_argument("action", choices=("connect", "probe", "plan", "sync", "build", "run"))
    parser.add_argument("--project", type=Path, default=TOOLS.parent)
    parser.add_argument("--host", help="Existing OpenSSH config alias (no password or jump token)")
    parser.add_argument("--batch", action="store_true", help="Do not request interactive SSH authentication")
    a = parser.parse_args()
    root = a.project.resolve()
    if root == root.parent or root == Path.home().resolve() or not root.is_dir():
        raise ValueError("请把 ascend-tools 放在算子项目目录，不要放在用户主目录或磁盘根目录。")
    local = root / ".ascend-local"
    local.mkdir(exist_ok=True)
    (local / ".gitignore").write_text("*\n", encoding="ascii")
    cfg = config(root, local)
    if a.action == "connect":
        connection(cfg["id"], force=True)
        print("连接信息已存到本机用户目录。下一步：.\\ascend-tools\\ascend.cmd probe")
        return 0
    paths = files(root, cfg)
    if a.action == "plan":
        for r in sorted(paths):
            print(r)
        print("Selected:", len(paths))
        return 0
    logs = local / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / (datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + a.action + ".log")
    log = Log(path)
    rc = 1
    try:
        log.line("Project: {} | mode: {}".format(root, a.action))
        if a.action == "probe":
            for line in hints(paths):
                log.line(line)
            log.line("Configured build: " + (cfg["build"] or "(not set)"))
            log.line("Configured test:  " + (cfg["test"] or "(not set)"))
        if a.action in ("build", "run") and not cfg["build"].strip():
            raise ValueError("尚无编译命令。运行 probe 后按 README 填 .ascend-local/config.json 的 build。")
        if a.action == "run" and not cfg["test"].strip():
            raise ValueError("尚无测试命令。请填写 test，或用 build 明确仅编译。")
        req = {k: cfg[k] for k in ("id", "build", "test", "setup", "timeoutSec")}
        req["mode"] = a.action
        if a.action != "probe":
            if not paths:
                raise ValueError("没有选中源文件；请检查项目位置，不会覆盖远端副本。")
            req["files"] = {}
            for r, p in paths.items():
                data = payload(p)
                executable = (p.suffix.lower() in (".sh", ".bash") or data.startswith(b"#!")
                              or (os.name != "nt" and bool(p.stat().st_mode & stat.S_IXUSR)))
                req["files"][r] = [hashlib.sha256(data).hexdigest(), len(data), executable]
        if a.host and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", a.host):
            raise ValueError("--host 只接受 SSH 别名或 用户@主机。请用 connect 配置跳板。")
        args = parse_login(a.host) if a.host else connection(cfg["id"])
        rc = remote(args, req, paths, log, a.batch)
    except KeyboardInterrupt:
        log.line("已中断；本次不算通过。")
        rc = 130
    except (ValueError, OSError, KeyError) as err:
        log.line("ERROR: " + str(err))
        rc = 2
    finally:
        log.line("RUNNER EXIT: " + str(rc))
        log.f.close()
        shutil.copyfile(str(path), str(local / ("probe.txt" if a.action == "probe" else "latest.log")))
        print("Log:", path)
    return rc


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        print("ERROR:", error, file=sys.stderr)
        sys.exit(2)
