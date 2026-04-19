"""
LA-MMARAG Server Launcher
Run this script to start the server and open the web UI.
"""

import subprocess
import sys
import time
import webbrowser
import traceback
from pathlib import Path

# Configuration
HOST = "127.0.0.1"
PORT = 8001
URL = f"http://{HOST}:{PORT}"

def setup_paths():
    """Add src to Python path."""
    project_root = Path(__file__).parent
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    return project_root, src_path

def check_ollama():
    """Check if OLLAMA is running."""
    try:
        import httpx
        response = httpx.get("http://localhost:11434/api/tags", timeout=2)
        return response.status_code == 200
    except Exception as e:
        print(f"    [DEBUG] OLLAMA check error: {e}")
        return False

def install_dependencies():
    """Install the package in development mode if needed."""
    project_root, src_path = setup_paths()
    
    # Try to import the package
    try:
        import la_mmarag
        print("[OK] la_mmarag package found")
        return True
    except ImportError as e:
        print(f"[*] Package not found: {e}")
        print("[*] Installing la_mmarag package...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", "."], 
            cwd=project_root,
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print(f"[ERROR] Installation failed:\n{result.stderr}")
            return False
        return True

def main():
    print("=" * 60)
    print("  LA-MMARAG - Layout-Aware Multimodal Agentic RAG")
    print("=" * 60)
    print()
    
    project_root, src_path = setup_paths()
    
    # Check OLLAMA
    print("[*] Checking OLLAMA...")
    if check_ollama():
        print("[OK] OLLAMA is running")
    else:
        print("[!] OLLAMA is not running!")
        print("    Please start OLLAMA with: ollama serve")
        print()
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    # Install dependencies
    print("[*] Checking dependencies...")
    if not install_dependencies():
        print("[ERROR] Failed to install dependencies")
        sys.exit(1)
    
    # Setup logging
    print("[*] Setting up logging...")
    try:
        from la_mmarag.logging_config import setup_logging
        setup_logging(log_level="DEBUG", log_file=True, log_dir=str(project_root / "logs"))
        print(f"[OK] Logs will be saved to: {project_root / 'logs'}")
    except Exception as e:
        print(f"[!] Logging setup failed: {e}")
    
    print()
    print(f"[*] Starting server at {URL}")
    print("[*] Opening browser in 3 seconds...")
    print()
    print("=" * 60)
    print("  LOGS (Press Ctrl+C to stop)")
    print("=" * 60)
    
    # Start browser after delay
    def open_browser():
        time.sleep(3)
        webbrowser.open(URL)
    
    import threading
    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()
    
    # Start uvicorn with logging
    import os
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_path) + os.pathsep + env.get("PYTHONPATH", "")
    
    try:
        # Run uvicorn directly for better error output
        subprocess.run(
            [
                sys.executable, "-m", "uvicorn",
                "la_mmarag.api.main:app",
                "--host", HOST,
                "--port", str(PORT),
                "--reload",
                "--log-level", "debug"
            ],
            env=env,
            cwd=project_root
        )
    except KeyboardInterrupt:
        print("\n[*] Server stopped")
    except Exception as e:
        print(f"\n[ERROR] Server failed: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
