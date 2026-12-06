"""Windowless Desktop App Launcher for GPU Stress Center.

Guarantees:
1. If a visible GPU Stress Center window is already open, restores & focuses it.
2. Otherwise starts the local NVML/OpenCL server silently (if needed).
3. Opens a fresh, isolated Edge/Chrome standalone App window (immune to Edge
   Startup Boost / SingletonLock background hijacking).
4. When the user closes the app window, automatically stops any active stress
   test, shuts down the backend server, and cleans up the temp profile.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = APP_DIR / "server.py"
PROFILES_ROOT = APP_DIR / ".app_profiles"
LOG_FILE = APP_DIR / "app_launcher.log"
HOST = "127.0.0.1"
PORT = 8765
BASE_URL = f"http://{HOST}:{PORT}"
WINDOW_TITLE_MATCH = "GPU Stress Center"

CREATE_NO_WINDOW = 0x08000000
SW_RESTORE = 9

user32 = ctypes.windll.user32


def log(msg: str) -> None:
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [pid={os.getpid()}] {msg}\n")
    except Exception:
        pass


def show_error(title: str, text: str) -> None:
    log(f"ERROR: {title} - {text}")
    try:
        user32.MessageBoxW(0, text, title, 0x10)
    except Exception:
        pass


def find_visible_app_window() -> int | None:
    """Return HWND of a visible top-level window matching GPU Stress Center."""
    found: list[int] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if WINDOW_TITLE_MATCH.lower() in buf.value.lower():
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)
    return found[0] if found else None


def focus_window(hwnd: int) -> None:
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
    except Exception:
        pass


def is_server_ready(timeout: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/api/info", timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return "gpu" in data and "catalog" in data
    except Exception:
        return False
    return False


def find_app_browser() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / r"Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def find_python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        sibling = exe.with_name("python.exe")
        if sibling.is_file():
            return str(sibling)
    return str(exe)


def stop_active_stress() -> None:
    try:
        req = urllib.request.Request(
            f"{BASE_URL}/api/stress/stop",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0):
            pass
    except Exception:
        pass


def prepare_temp_profile() -> Path:
    """Create a fresh per-launch Edge profile with background mode & startup boost disabled."""
    PROFILES_ROOT.mkdir(parents=True, exist_ok=True)
    # Clean up old stale temp profiles opportunistically
    for old in PROFILES_ROOT.glob("run_*"):
        try:
            shutil.rmtree(old, ignore_errors=True)
        except Exception:
            pass

    profile_dir = PROFILES_ROOT / f"run_{os.getpid()}_{int(time.time())}"
    profile_dir.mkdir(parents=True, exist_ok=True)

    # Pre-seed Local State so Edge never lingers in background mode or prompts first-run
    local_state = {
        "background_mode": {"enabled": False},
        "startup_boost": {"enabled": False},
        "browser": {"enabled_labs_experiments": []},
    }
    (profile_dir / "Local State").write_text(json.dumps(local_state), encoding="utf-8")
    return profile_dir


def main() -> None:
    # 1. If app window is already open, just restore & focus it!
    existing_hwnd = find_visible_app_window()
    if existing_hwnd:
        log(f"Existing visible window found (hwnd={existing_hwnd}); focusing.")
        focus_window(existing_hwnd)
        return

    server_proc: subprocess.Popen[bytes] | None = None
    app_proc: subprocess.Popen[bytes] | None = None
    profile_dir: Path | None = None

    try:
        # 2. Ensure backend telemetry & stress server is running
        if not is_server_ready(timeout=0.5):
            py_exe = find_python_exe()
            log(f"Starting backend server: {py_exe} {SERVER_SCRIPT} --port {PORT}")
            server_proc = subprocess.Popen(
                [py_exe, str(SERVER_SCRIPT), "--host", HOST, "--port", str(PORT)],
                cwd=str(APP_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
            )

            deadline = time.perf_counter() + 14.0
            while time.perf_counter() < deadline:
                if server_proc.poll() is not None:
                    show_error(
                        "GPU Stress Center",
                        f"Telemetry server exited unexpectedly (code {server_proc.returncode}).\nEnsure your NVIDIA GPU driver is active.",
                    )
                    return
                if is_server_ready(timeout=0.5):
                    break
                time.sleep(0.2)
            else:
                show_error(
                    "GPU Stress Center",
                    "Timed out waiting for the local GPU telemetry server to start.",
                )
                return

        # 3. Launch dedicated chromeless Edge/Chrome App window
        browser = find_app_browser()
        if browser:
            profile_dir = prepare_temp_profile()
            cmd = [
                str(browser),
                f"--app={BASE_URL}",
                f"--user-data-dir={profile_dir}",
                "--new-window",
                "--window-size=1480,940",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-mode",
                "--disable-features=msEdgeSidebarV2,msEdgeFRE",
            ]
            log(f"Launching standalone app window: {browser.name} --app={BASE_URL}")
            app_proc = subprocess.Popen(cmd, cwd=str(APP_DIR))

            # Wait up to 12s for the visible window to appear and focus it
            hwnd = None
            wait_deadline = time.perf_counter() + 12.0
            while time.perf_counter() < wait_deadline:
                hwnd = find_visible_app_window()
                if hwnd:
                    focus_window(hwnd)
                    log(f"App window visible and focused (hwnd={hwnd}).")
                    break
                time.sleep(0.2)

            # Monitor until the user closes the visible app window
            if hwnd:
                while user32.IsWindow(hwnd) and user32.IsWindowVisible(hwnd):
                    time.sleep(0.5)
                log("App window closed by user.")
            else:
                log("Window handle not detected; waiting on browser process.")
                app_proc.wait()
        else:
            log("No Edge/Chrome found; opening default browser.")
            webbrowser.open(BASE_URL)
            if server_proc:
                server_proc.wait()

    except Exception as exc:
        show_error("GPU Stress Center Error", str(exc))
    finally:
        # Cleanly stop any lingering browser subprocesses for this isolated profile
        if app_proc and app_proc.poll() is None:
            try:
                app_proc.terminate()
                app_proc.wait(timeout=3.0)
            except Exception:
                try:
                    app_proc.kill()
                except Exception:
                    pass

        # Cleanly stop backend server if this launcher started it
        if server_proc and server_proc.poll() is None:
            log("Stopping background telemetry server...")
            stop_active_stress()
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            log("Backend server stopped cleanly.")

        if profile_dir and profile_dir.exists():
            shutil.rmtree(profile_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
