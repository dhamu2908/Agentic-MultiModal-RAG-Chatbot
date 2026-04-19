"""
Single-command Python launcher for LA-MMARAG.
Starts the API server and opens the browser automatically.
"""

import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import httpx

HOST = "127.0.0.1"
PORT = 8001
URL = f"http://{HOST}:{PORT}"
OLLAMA_URL = "http://127.0.0.1:11434/api/tags"


def project_root() -> Path:
    return Path(__file__).parent


def python_exe() -> str:
    root = project_root()
    venv_python = root / ".venv" / "Scripts" / "python.exe"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def ensure_src_in_path() -> None:
    src = project_root() / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def is_ollama_running() -> bool:
    try:
        response = httpx.get(OLLAMA_URL, timeout=2)
        return response.status_code == 200
    except Exception:
        return False


def start_ollama_if_needed() -> bool:
    if is_ollama_running():
        return True

    print("[*] Ollama is not running. Starting Ollama service...")
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to start Ollama: {exc}")
        return False

    for _ in range(20):
        time.sleep(0.5)
        if is_ollama_running():
            return True

    print("[ERROR] Ollama did not become ready on port 11434.")
    return False


def ensure_package_installed() -> bool:
    ensure_src_in_path()
    try:
        import la_mmarag  # noqa: F401
        return True
    except Exception:
        print("[*] Installing project in editable mode...")
        cmd = [python_exe(), "-m", "pip", "install", "-e", "."]
        result = subprocess.run(cmd, cwd=project_root())
        return result.returncode == 0


def open_browser_delayed() -> None:
    time.sleep(2)
    webbrowser.open(URL)


def main() -> None:
    print("=" * 60)
    print("  LA-MMARAG Single-Run Launcher")
    print("=" * 60)

    if not ensure_package_installed():
        print("[ERROR] Could not install package dependencies.")
        sys.exit(1)

    if not start_ollama_if_needed():
        sys.exit(1)

    print(f"[*] Opening browser at {URL}")
    threading.Thread(target=open_browser_delayed, daemon=True).start()

    print(f"[*] Starting server on {HOST}:{PORT}")
    os.environ["PYTHONPATH"] = str(project_root() / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

    subprocess.run(
        [
            python_exe(),
            "-m",
            "uvicorn",
            "la_mmarag.api.main:app",
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--reload",
            "--log-level",
            "debug",
        ],
        cwd=project_root(),
    )


if __name__ == "__main__":
    main()
