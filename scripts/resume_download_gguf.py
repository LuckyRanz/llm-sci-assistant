"""Resumable binary SSH downloader for large GGUF / model archives on Windows.

Continues downloading `E:\\scigraph-qwen2.5-7b-grpo-q4_k_m.gguf` from the exact
byte where `scp` disconnected (e.g. 37% / 1.65 GiB), even across multiple network
drops or after switching AutoDL to 0.1 RMB/hr CPU-only (无卡模式) with a new SSH port!

Usage in Windows PowerShell:
    python scripts/resume_download_gguf.py --port 29384 --host root@connect.westb.seetacloud.com
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int, help="AutoDL SSH port (check latest port after 无卡模式开机)")
    parser.add_argument("--host", required=True, help="AutoDL SSH user@host, e.g. root@connect.westb.seetacloud.com")
    parser.add_argument(
        "--remote",
        default="/root/autodl-tmp/scigraph-gguf/scigraph-qwen2.5-7b-grpo-q4_k_m.gguf",
        help="Remote file path on AutoDL",
    )
    parser.add_argument(
        "--out",
        default=r"E:\scigraph-qwen2.5-7b-grpo-q4_k_m.gguf",
        help="Local destination file path (resumes automatically if partial file exists)",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    offset = out_path.stat().st_size if out_path.is_file() else 0

    print(f"本地已下载字节: {offset:,} ({offset / (1024**2):.1f} MiB)")
    print("请在下方出现 password: 提示时右键粘贴一次 AutoDL 密码并回车...")

    # First line prints total remote byte size; remaining stdout is raw binary tail from offset+1
    remote_cmd = f"stat -c %s '{args.remote}' && tail -c +{offset + 1} '{args.remote}'"
    cmd = [
        "ssh",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=6",
        "-p",
        str(args.port),
        args.host,
        remote_cmd,
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None

    header_line = proc.stdout.readline()
    if not header_line:
        rc = proc.wait()
        sys.exit(f"连接未返回数据 (退出码 {rc})。请检查 AutoDL 是否已开机、端口号与密码是否为最新。")

    try:
        total_bytes = int(header_line.decode("ascii").strip())
    except ValueError:
        sys.exit(f"远端文件读取异常: {header_line!r}")

    if offset >= total_bytes and total_bytes > 0:
        proc.terminate()
        print(f"文件早已 100% 下载完成！总大小: {total_bytes:,} 字节 ({total_bytes / (1024**3):.2f} GiB)")
        return

    print(
        f"远端总大小: {total_bytes:,} 字节 ({total_bytes / (1024**3):.2f} GiB) | "
        f"从 {offset * 100.0 / total_bytes:.1f}% 处断点续传..."
    )

    t0 = time.monotonic()
    downloaded_now = 0
    mode = "ab" if offset > 0 else "wb"
    with out_path.open(mode) as f:
        while True:
            chunk = proc.stdout.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded_now += len(chunk)
            cur = offset + downloaded_now
            elapsed = max(time.monotonic() - t0, 0.001)
            speed_mb = (downloaded_now / (1024**2)) / elapsed
            pct = cur * 100.0 / total_bytes
            rem_s = int((total_bytes - cur) / max(downloaded_now / elapsed, 1.0))
            print(
                f"\r进度: {pct:6.2f}% | {cur / (1024**2):7.1f} / {total_bytes / (1024**2):7.1f} MiB | "
                f"{speed_mb:5.2f} MiB/s | 预计剩余 {rem_s // 60:02d}:{rem_s % 60:02d}   ",
                end="",
                flush=True,
            )

    rc = proc.wait()
    print()
    final_size = out_path.stat().st_size if out_path.is_file() else 0
    if final_size == total_bytes:
        with out_path.open("rb") as chk:
            magic = chk.read(4)
        print(f"下载 100% 完成！文件大小核对一致 ({final_size:,} bytes)，GGUF 文件头校验: {magic!r}")
        print("现在可以放心关闭并释放 AutoDL 实例了！")
    else:
        print(
            f"本次续传到了 {final_size * 100.0 / total_bytes:.2f}% ({final_size:,} / {total_bytes:,} bytes, ssh exit={rc})。\n"
            "直接按方向键 ↑ 重新运行本命令即可从最新位置继续断点续传！"
        )


if __name__ == "__main__":
    main()
