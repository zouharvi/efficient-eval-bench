import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path


def _cmd(args: list[str]) -> str | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return None


def env_snapshot(method_dir: Path) -> dict:
    commits = {p.name.removesuffix(".commit"): p.read_text().strip() for p in method_dir.glob("*.commit")}
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "orig_commits": commits,
        "pip_freeze": (_cmd([sys.executable, "-m", "pip", "freeze"]) or "").splitlines(),
        "gpu": _cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
    }


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
