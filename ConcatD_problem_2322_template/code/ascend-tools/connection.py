"""OpenSSH arguments stay on the Windows host; use user-scoped DPAPI for a saved command."""
import ctypes
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import sys


def parse_login(line):
    lex = shlex.shlex(line.strip(), posix=True)
    lex.whitespace_split = True
    lex.commenters = lex.escape = ""
    words = list(lex)
    if words and words[0].lower() in ("ssh", "ssh.exe"):
        words.pop(0)
    if not words:
        raise ValueError("请输入 HiDevLab 的 SSH 连接命令，或者 SSH 别名。")
    args, target = [], None
    while words:
        w = words.pop(0)
        if not w.startswith("-"):
            if target is not None or not re.fullmatch(r"[A-Za-z0-9_.:@%+\[\]-]+", w):
                raise ValueError("需要一个 SSH 目标（别名或 用户@主机）；不要附加 shell 命令。")
            target = w
            continue
        if w in ("-4", "-6", "-C"):
            args.append(w)
            continue
        k = w[:2]
        if k not in ("-J", "-p", "-i", "-l", "-o"):
            raise ValueError("请使用平台原始 SSH 命令，不要带 -L、远端命令或调试选项。")
        val = w[2:] or (words.pop(0) if words else "")
        if not val or any(ord(c) < 32 for c in val) or val.startswith("-"):
            raise ValueError("SSH 选项缺少有效值。")
        if k == "-o" and val.split("=", 1)[0].lower() not in (
                "proxyjump", "identitiesonly", "identityfile", "port", "user"):
            raise ValueError("此 -o 选项请通过本机 SSH 别名配置。")
        if k == "-p" and (not val.isdecimal() or not 1 <= int(val) <= 65535):
            raise ValueError("SSH 端口无效。")
        args.extend([k, val])
    if target is None:
        raise ValueError("需要一个 SSH 目标（别名或 用户@主机）；不要附加 shell 命令。")
    return args + [target]


def dpapi(data, decrypt=False):
    from ctypes import wintypes as W
    class Blob(ctypes.Structure):
        _fields_ = [("size", W.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]
    pblob = ctypes.POINTER(Blob)
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    plain, result = Blob(len(data), buf), Blob()
    lib = ctypes.WinDLL("crypt32", use_last_error=True)
    fn = lib.CryptUnprotectData if decrypt else lib.CryptProtectData
    fn.argtypes = [pblob, ctypes.c_void_p, pblob, ctypes.c_void_p, ctypes.c_void_p, W.DWORD, pblob]
    fn.restype = W.BOOL
    if not fn(ctypes.byref(plain), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError("无法使用当前 Windows 用户的凭据保护；请用同一账号重新运行 connect。")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel.LocalFree(ctypes.cast(result.data, ctypes.c_void_p))


def saved_at(project_id):
    base = Path(os.environ["LOCALAPPDATA"]) if os.name == "nt" else Path.home() / ".config"
    return base / "AscendRunner" / (project_id + ".connection")


def connection(project_id, force=False):
    path = saved_at(project_id)
    if path.exists() and not force:
        data = path.read_bytes()
        args = json.loads((dpapi(data, True) if os.name == "nt" else data).decode("utf-8"))
        return args
    if not sys.stdin.isatty():
        raise ValueError("请先在本地交互式 PowerShell 运行 ascend.cmd connect；不要在聊天里粘贴连接串。")
    print("只在这个本地终端粘贴平台的原始 ssh 命令（不带 -L），或输入已配置的 SSH 别名。输入时不回显。")
    args = parse_login(getpass.getpass("SSH > "))
    if os.name != "nt" and (len(args) != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]+", args[0])):
        raise ValueError("非 Windows 主机请使用 ~/.ssh/config 中的别名；不保存带凭据的连接串。")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = json.dumps(args).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(dpapi(data) if os.name == "nt" else data)
    tmp.chmod(0o600)
    os.replace(str(tmp), str(path))
    return args
