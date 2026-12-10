"""Sent over the existing SSH connection. Linux / Python >= 3.6; stdlib only."""
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time


def send(kind, **fields):
    fields["type"] = kind
    sys.stdout.buffer.write(b"@ASCEND1 " + json.dumps(fields, ensure_ascii=True).encode("ascii") + b"\n")
    sys.stdout.buffer.flush()


def private_dir(path):
    if path.is_symlink():
        raise ValueError("Directory is a symlink: " + str(path))
    path.mkdir(mode=0o700, exist_ok=True)
    if not path.is_dir():
        raise ValueError("Not a directory: " + str(path))


def checked(root, rel):
    parts = rel.split("/")
    if (len(rel) > 4096 or any(x in ("", ".", "..") for x in parts)
            or any(ord(c) < 32 for c in rel) or "\\" in rel):
        raise ValueError("Unsafe relative file name")
    p = root
    for part in parts:
        p = p / part
        if p.is_symlink():
            raise ValueError("Refusing symlink: " + rel)
        if p != root / rel and p.exists() and not p.is_dir():
            raise ValueError("Path component is not a directory: " + rel)
    if p.exists() and not p.is_file():
        raise ValueError("Expected a regular file: " + rel)
    return p


def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(262144), b""):
            h.update(block)
    return h.hexdigest()


def env_candidates():
    bases = ["/usr/local/Ascend", str(Path.home() / "Ascend")]
    ans = []
    for base in bases:
        for name in ("ascend-toolkit/set_env.sh", "cann/set_env.sh", "set_env.sh",
                     "ascend-toolkit/latest/set_env.sh", "cann/latest/set_env.sh",
                     "ascend-toolkit/latest/bin/setenv.bash"):
            p = Path(base) / name
            if p.is_file():
                ans.append(str(p))
    return ans


def probe(src):
    npu = shutil.which("npu-smi")
    info = "npu-smi not on PATH"
    npu_rc = None
    if npu:
        try:
            p = subprocess.run([npu, "info"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
            npu_rc = p.returncode
            info = p.stdout.decode("utf-8", "replace")[:20000]
        except (OSError, subprocess.TimeoutExpired) as e:
            info = "npu-smi: " + str(e)
    send("probe", host=socket.gethostname(), arch=os.uname().machine, workspace=str(src),
         bash=shutil.which("bash"), python=sys.version.split()[0], env=env_candidates(),
         npu_rc=npu_rc, npu=info, atc=shutil.which("atc"))


def sync(req, area, src):
    manifest = req["files"]
    if not isinstance(manifest, dict) or not manifest or len(manifest) > 100000:
        raise ValueError("Empty or invalid source selection")
    state = area / "source-sha256.json"
    if state.is_symlink():
        raise ValueError("Invalid state path")
    old = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
    if not state.exists() and any(src.iterdir()):
        raise ValueError("Unowned non-empty workspace: choose a new project ID")
    need, modes, deleted, conflicts = [], [], [], []
    for rel, item in manifest.items():
        h, size, exe = item
        if (not re.fullmatch("[0-9a-f]{64}", h) or type(size) is not int or size < 0
                or size > 512 * 1024 * 1024 or type(exe) is not bool):
            raise ValueError("Invalid source manifest: " + rel)
        p = checked(src, rel)
        actual = filehash(p) if p.exists() else None
        if actual == h:
            if bool(p.stat().st_mode & stat.S_IXUSR) != exe:
                modes.append(rel)
        elif actual is None or actual == old.get(rel):
            need.append(rel)
        else:
            conflicts.append(rel)
    for rel in sorted(set(old) - set(manifest)):
        p = checked(src, rel)
        if p.exists():
            if filehash(p) == old[rel]:
                deleted.append(rel)
            else:
                conflicts.append(rel)
    if conflicts:
        raise ValueError("Remote edits would be overwritten; nothing transferred. Compare: "
                         + ", ".join(sorted(conflicts)[:20]))
    need.sort()
    send("need", paths=need, removed=deleted)
    # Stage and authenticate the entire transfer before replacing source files.
    with tempfile.TemporaryDirectory(dir=str(area), prefix="incoming-") as tmp:
        stage = Path(tmp)
        for index, rel in enumerate(need):
            digest, left, exe = manifest[rel]
            p = stage / str(index)
            h = hashlib.sha256()
            with p.open("wb") as out:
                while left:
                    chunk = sys.stdin.buffer.read(min(262144, left))
                    if not chunk:
                        raise EOFError("Incomplete upload")
                    out.write(chunk)
                    h.update(chunk)
                    left -= len(chunk)
            if h.hexdigest() != digest:
                raise ValueError("Hash mismatch: " + rel)
            p.chmod(0o755 if exe else 0o644)
        if sys.stdin.buffer.read(1) != b"!":
            raise EOFError("Upload was not committed")
        # Atomic per-file replacement; external files and build artifacts are never pruned.
        for index, rel in enumerate(need):
            dest = checked(src, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(str(stage / str(index)), str(dest))
        for rel in modes:
            checked(src, rel).chmod(0o755 if manifest[rel][2] else 0o644)
        for rel in deleted:
            checked(src, rel).unlink()
        st = stage / "state.json"
        st.write_text(json.dumps({r: x[0] for r, x in manifest.items()}), encoding="utf-8")
        os.replace(str(st), str(state))
    send("synced", files=len(need), bytes=sum(manifest[r][1] for r in need),
         removed=len(deleted), total=len(manifest))


def run_stage(src, stage, cmd, setup, timeout):
    send("stage", stage=stage, cmd=cmd)
    script = (setup + "\n" if setup else "") + cmd + "\n"
    proc = subprocess.Popen(["bash", "-e", "-o", "pipefail", "-c", script],
                            cwd=str(src), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    start = time.monotonic()
    stopped = False
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            eof = False
            while not eof or proc.poll() is None:
                if time.monotonic() - start >= timeout:
                    stopped = True
                    break
                if eof:
                    time.sleep(0.08)
                elif sel.select(0.25):
                    b = os.read(proc.stdout.fileno(), 16384)
                    if b:
                        send("output", data=base64.b64encode(b).decode("ascii"))
                    else:
                        eof = True
        if stopped:
            send("note", message=stage + " exceeded configured time limit")
        else:
            rc = proc.wait()
            return rc if rc >= 0 else 128 - rc
    finally:
        if stopped or proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        proc.stdout.close()
    return 124


def main():
    q = json.loads(sys.stdin.buffer.readline().decode("utf-8"))
    if not re.fullmatch("[a-zA-Z0-9_-]{1,45}-[0-9a-f]{32}", q["id"]):
        raise ValueError("Bad project ID")
    mode = q["mode"]
    if mode not in ("probe", "sync", "build", "run"):
        raise ValueError("Bad run mode")
    root = Path.home() / ".ascend-runner"
    area = root / q["id"]
    src = area / "src"
    if mode == "probe":
        probe(src)
        return 0
    for d in (root, area):
        private_dir(d)
    lockpath = area / "run.lock"
    if lockpath.is_symlink():
        raise ValueError("Invalid lock path")
    with lockpath.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This project already has a remote run in progress")
        private_dir(src)
        send("where", host=socket.gethostname(), workspace=str(src))
        sync(q, area, src)
        if mode == "sync":
            return 0
        setup = q["setup"]
        if setup == "auto":
            opts = env_candidates()
            if shutil.which("atc") or not opts:
                setup = ""
            else:
                setup = "source " + shlex.quote(opts[0])
        send("note", message="CANN setup: " + (setup or "(use current remote environment)"))
        for stage in (("build", "test") if mode == "run" else ("build",)):
            rc = run_stage(src, stage, q[stage], setup, q["timeoutSec"])
            send("stage_end", stage=stage, rc=rc)
            if rc:
                if stage == "build" and mode == "run":
                    send("note", message="TEST: SKIPPED (build failed)")
                return rc
        return 0


def interrupted(sig, frame):
    raise SystemExit(128 + sig)


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        code = main()
    except Exception as exc:
        send("error", message=str(exc))
        code = 2
    send("done", rc=code)
    sys.exit(code)
