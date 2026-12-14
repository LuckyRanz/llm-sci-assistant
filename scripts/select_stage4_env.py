"""Select the validated environment on the 132 instance after the cross-region transfer."""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import mkdtemp
import time


def interrupted_installers(exe, project):
    """Identify only the earlier pip command for this project's training environment."""
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
            if args[:4] != [str(exe), "-m", "pip", "install"]:
                continue
            cwd = Path(os.readlink(str(proc / "cwd"))).resolve()
            if (cwd != project or
                    args[4:] != ["--no-input", "--no-cache-dir", "-r", "requirements-stage4.txt", "scikit-learn==1.7.2"]):
                raise RuntimeError("另一个安装命令正在使用此环境，请等它完成后再试。")
            found.append(int(proc.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError, UnicodeDecodeError):
            continue
    return found


def stop_duplicate_installer(exe, project):
    for pid in interrupted_installers(exe, project):
        try:
            os.kill(pid, signal.SIGSTOP)
        except ProcessLookupError:
            continue
        try:
            path = Path(f"/proc/{pid}")
            state = None
            for _ in range(50):
                if not path.exists() or pid not in interrupted_installers(exe, project):
                    break
                state = (path / "stat").read_text().rsplit(")", 1)[1].split()[0]
                if state in ("T", "t"):
                    break
                time.sleep(.02)
            if pid not in interrupted_installers(exe, project):
                continue
            if state not in ("T", "t"):
                raise RuntimeError("安装进程仍忙，请稍后重试。")
            if any(p.read_text().strip() for p in (path / "task").glob("*/children")):
                raise RuntimeError("pip 正在运行安装子进程，请在一分钟后重试。")
            os.kill(pid, signal.SIGTERM)
        finally:
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        for _ in range(100):
            if pid not in interrupted_installers(exe, project):
                break
            time.sleep(.1)
        else:
            raise RuntimeError("后台安装仍在运行，已保留两个目录。")
        print("已结束同一项目的重复下载进程", pid, flush=True)


def verify(directory, project):
    python = directory / "bin/python"
    if not python.is_file():
        return False
    check = subprocess.run([str(python), "-m", "pip", "check"], cwd=project)
    if check.returncode:
        return False
    return subprocess.run([str(python), str(Path(__file__).resolve()), "--probe", str(project)],
                          cwd=project).returncode == 0


def receiver_active(parent):
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = proc.read_bytes().decode().rstrip("\0").split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError, UnicodeDecodeError):
            continue
        if len(args) == 5 and Path(args[0]).name == "tar" and args[1:4] == ["-xf", "-", "-C"]:
            stage = Path(args[4])
            if stage.parent == parent and stage.name.startswith("scigraph-incoming."):
                return True
    return False


def probe(project):
    from importlib.metadata import version
    import torch
    import bitsandbytes

    required = json.loads((project / "runs/stage4/experiment.json").read_text())["versions"]
    for package, expected in {**required, "scikit-learn": "1.7.2"}.items():
        if version(package) != expected:
            raise RuntimeError(f"{package}: expected {expected}, found {version(package)}")
    device = "cuda:0"
    with torch.no_grad():
        layer = bitsandbytes.nn.Linear4bit(64, 32, bias=False, compute_dtype=torch.bfloat16,
                                           quant_type="nf4").to(device)
        output = layer(torch.ones(1, 64, dtype=torch.bfloat16, device=device))
        if output.shape != (1, 32) or not output.isfinite().all().item():
            raise RuntimeError("4-bit CUDA tensor test failed")
    print("训练依赖与旧实验一致，4-bit CUDA 检查通过。", torch.__version__, torch.cuda.get_device_name(0), flush=True)


def select(project, current):
    exe = current / "bin/python"
    marker = project / "runs/migrated-venv.path"
    checked_current = False
    waiting = False
    while True:
        installing = bool(interrupted_installers(exe, project))
        if not installing and not checked_current:
            if verify(current, project):
                print("训练环境已就绪。", flush=True)
                return
            checked_current = True
        if marker.is_file() and marker.stat().st_size:
            break
        if not installing and not receiver_active(current.parent):
            raise RuntimeError("当前环境尚未就绪，也未检测到安装或接收进程。请查看重庆终端。")
        if not waiting:
            print("等待重庆环境传完或西北现有安装完成，任一就绪后自动继续。", flush=True)
            waiting = True
        time.sleep(10)
    staged = Path(marker.read_text().strip()).resolve()
    if (staged.parent.parent != current.parent or not staged.parent.name.startswith("scigraph-incoming.")
            or staged.name != current.name or not staged.is_dir()):
        raise RuntimeError("接收目录与本次传输记录不符。")
    if not verify(staged, project):
        raise RuntimeError("迁入环境未通过验证，原环境已保留。")
    stop_duplicate_installer(exe, project)
    backup = Path(mkdtemp(prefix="scigraph-before-migration-", dir=current.parent)) / current.name
    if current.exists():
        current.rename(backup)
    try:
        staged.rename(current)
        if not verify(current, project):
            raise RuntimeError("切换后验证失败。")
    except BaseException:
        if current.exists() and not staged.exists():
            current.rename(staged)
        if backup.exists() and not current.exists():
            backup.rename(current)
        raise
    print(f"训练环境已就绪，旧机环境已恢复到 {current}。", flush=True)
    if backup.exists():
        print(f"先前的安装目录保存在 {backup}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]))
    else:
        if socket.gethostname().split(".")[0] != "autodl-container-382140b255-f310ae46":
            sys.exit("请在西北 B 区 132 机执行。")
        project = Path("/root/autodl-tmp/scigraph-stage4").resolve()
        with (project / "runs/stage4/pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            select(project, Path("/root/scigraph-venv"))
