"""Ultra-lightweight host CPU/RAM probe for Docker-hosted llm-gateway.

Uses Python standard library + Win32 APIs (ctypes) with zero third-party
dependencies (~12-16 MB resident RAM, ~0% idle CPU).

Run on the Windows host:
    python scripts/host_metrics.py
Gateway container queries it via:
    HOST_METRICS_URL=http://host.docker.internal:8791/metrics
"""

from __future__ import annotations

import argparse
import ctypes
import hmac
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

if sys.platform == "win32":
    from ctypes import wintypes

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    class _FILETIME(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        ]

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    _psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.OpenProcess.restype = wintypes.HANDLE


def _filetime_int(ft) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def _win_memory_mb() -> tuple[int, int, int]:
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise OSError("GlobalMemoryStatusEx failed")
    total_mb = st.ullTotalPhys // (1024 * 1024)
    used_mb = (st.ullTotalPhys - st.ullAvailPhys) // (1024 * 1024)
    pagefile_used_mb = max(0, (st.ullTotalPageFile - st.ullAvailPageFile) // (1024 * 1024))
    return int(used_mb), int(total_mb), int(pagefile_used_mb)


def _win_engine_ram_mb(names: tuple[str, ...] = ("strata.exe", "llama-server.exe")) -> int | None:
    """Sum physical WorkingSet (MB) of running local inference engine processes."""
    if sys.platform != "win32":
        return None
    snap = _kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return None
    total_bytes = 0
    found = False
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _kernel32.Process32FirstW(wintypes.HANDLE(snap), ctypes.byref(entry))
        targets = {n.lower() for n in names}
        while ok:
            if entry.szExeFile.lower() in targets:
                h = _kernel32.OpenProcess(0x0400 | 0x0010, False, entry.th32ProcessID)  # QUERY_INFO | VM_READ
                if h:
                    try:
                        pmc = _PROCESS_MEMORY_COUNTERS()
                        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
                        if _psapi.GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(pmc), pmc.cb):
                            total_bytes += pmc.WorkingSetSize
                            found = True
                    finally:
                        _kernel32.CloseHandle(wintypes.HANDLE(h))
            ok = _kernel32.Process32NextW(wintypes.HANDLE(snap), ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(wintypes.HANDLE(snap))
    return int(total_bytes // (1024 * 1024)) if found else None


def _win_cpu_times() -> tuple[int, int]:
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    if not _kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise OSError("GetSystemTimes failed")
    idle_t = _filetime_int(idle)
    total_t = _filetime_int(kernel) + _filetime_int(user)
    return idle_t, total_t


def _linux_memory_mb() -> tuple[int, int, int]:
    info: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                info[key] = int(parts[0])
    total_kb = info.get("MemTotal", 0)
    avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
    swap_used_kb = max(0, info.get("SwapTotal", 0) - info.get("SwapFree", 0))
    return (total_kb - avail_kb) // 1024, total_kb // 1024, swap_used_kb // 1024


def _linux_cpu_times() -> tuple[int, int]:
    with open("/proc/stat", encoding="utf-8") as f:
        parts = [int(x) for x in f.readline().split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    return idle, sum(parts)


class HostMetricsSampler:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prev: tuple[int, int] | None = None
        self._last_pct: float = 0.0

    def _read_cpu_times(self) -> tuple[int, int]:
        return _win_cpu_times() if sys.platform == "win32" else _linux_cpu_times()

    def _read_memory_mb(self) -> tuple[int, int, int]:
        return _win_memory_mb() if sys.platform == "win32" else _linux_memory_mb()

    def sample(self) -> dict:
        with self._lock:
            now = self._read_cpu_times()
            if self._prev is None:
                self._prev = now
                time.sleep(0.1)
                now = self._read_cpu_times()
            d_idle = now[0] - self._prev[0]
            d_total = now[1] - self._prev[1]
            self._prev = now
            if d_total > 0:
                busy = max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total)))
                self._last_pct = round(busy, 1)
            used_mb, total_mb, pagefile_mb = self._read_memory_mb()
            eng_ram_mb = _win_engine_ram_mb()
            out = {
                "cpu_percent": self._last_pct,
                "cpu_count": os.cpu_count() or 1,
                "memory_used_mb": used_mb,
                "memory_total_mb": total_mb,
                "pagefile_used_mb": pagefile_mb,
                "source": "host",
            }
            if eng_ram_mb is not None:
                out["engine_ram_mb"] = eng_ram_mb
            return out


def _read_env_token(repo_root: Path) -> str:
    tok = os.environ.get("HOST_AGENT_TOKEN", "").strip()
    if tok:
        return tok
    env_file = repo_root / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "HOST_AGENT_TOKEN":
                return v.strip().strip("'\"")
    return ""


class EngineController:
    """Safely starts/stops external engines listed in config.json via scripts/engines.ps1."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self._lock = threading.Lock()
        self._state: dict = {"state": "idle", "profile": None, "started_at": None, "error": None, "tail": []}

    def _allowed_profiles(self) -> set[str]:
        cfg_path = self.repo_root / "config.json"
        if not cfg_path.is_file():
            return set()
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        return {str(p["id"]) for p in raw.get("profiles", []) if p.get("backend") == "external" and p.get("id")}

    def status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def start(self, profile_id: str) -> tuple[int, dict]:
        allowed = self._allowed_profiles()
        if profile_id not in allowed:
            return 400, {"error": f"unknown external profile {profile_id!r}"}
        with self._lock:
            if self._state["state"] == "starting":
                if self._state["profile"] == profile_id:
                    return 202, dict(self._state)
                return 409, {"error": f"already starting {self._state['profile']}"}
            self._state = {"state": "starting", "profile": profile_id, "started_at": time.time(), "error": None, "tail": []}
        threading.Thread(target=self._run_start, args=(profile_id,), daemon=True).start()
        return 202, self.status()

    def _run_start(self, profile_id: str) -> None:
        script = self.repo_root / "scripts" / "engines.ps1"
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "start", profile_id]
        try:
            proc = subprocess.run(cmd, cwd=str(self.repo_root), capture_output=True, text=True, timeout=1500)
            lines = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()[-20:]
            with self._lock:
                if proc.returncode == 0:
                    self._state = {"state": "ready", "profile": profile_id, "started_at": self._state["started_at"],
                                   "error": None, "tail": lines}
                else:
                    err = lines[-1] if lines else f"engines.ps1 exited with code {proc.returncode}"
                    self._state = {"state": "failed", "profile": profile_id, "started_at": self._state["started_at"],
                                   "error": err, "tail": lines}
        except (OSError, subprocess.SubprocessError) as e:
            with self._lock:
                self._state = {"state": "failed", "profile": profile_id, "started_at": self._state["started_at"],
                               "error": str(e), "tail": [str(e)]}

    def stop(self, non_native_only: bool = False) -> tuple[int, dict]:
        script = self.repo_root / "scripts" / "engines.ps1"
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "stop"]
        if non_native_only:
            cmd.append("-NonNativeOnly")
        try:
            proc = subprocess.run(cmd, cwd=str(self.repo_root), capture_output=True, text=True, timeout=120)
            lines = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()[-20:]
            with self._lock:
                if self._state["state"] != "starting":
                    self._state = {"state": "idle", "profile": None, "started_at": None, "error": None, "tail": []}
            if proc.returncode != 0:
                return 500, {"ok": False, "error": lines[-1] if lines else f"exit {proc.returncode}", "tail": lines}
            return 200, {"ok": True, "non_native_only": non_native_only, "tail": lines}
        except (OSError, subprocess.SubprocessError) as e:
            return 500, {"ok": False, "error": str(e)}


def make_handler(sampler: HostMetricsSampler, controller: EngineController | None = None,
                 token: str = "", verbose: bool = False):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not token:
                self._send_json(403, {"error": "HOST_AGENT_TOKEN is not configured"})
                return False
            auth = self.headers.get("Authorization", "")
            expected = f"Bearer {token}"
            if not hmac.compare_digest(auth, expected):
                self._send_json(403, {"error": "forbidden"})
                return False
            return True

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in ("/metrics", "/"):
                self._send_json(200, sampler.sample())
            elif path == "/health":
                self._send_json(200, {"ok": True})
            elif path == "/engines/status" and controller is not None:
                if not self._check_auth():
                    return
                self._send_json(200, controller.status())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if controller is None:
                self.send_response(404)
                self.end_headers()
                return
            if not self._check_auth():
                return
            parts = urlsplit(self.path)
            path = parts.path
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except ValueError:
                self._send_json(400, {"error": "invalid json"})
                return
            if path == "/engines/stop":
                qs = parse_qs(parts.query)
                non_native = qs.get("non_native_only", ["0"])[0] in ("1", "true", "yes") or bool(body.get("non_native_only"))
                code, res = controller.stop(non_native_only=non_native)
                self._send_json(code, res)
            elif path == "/engines/start":
                profile_id = str(body.get("profile") or "").strip()
                if not profile_id:
                    self._send_json(400, {"error": "missing 'profile'"})
                    return
                code, res = controller.start(profile_id)
                self._send_json(code, res)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args) -> None:
            if verbose:
                super().log_message(format, *args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight host CPU/RAM metrics + engine control probe.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8791, help="Bind port (default: 8791)")
    parser.add_argument("--verbose", action="store_true", help="Enable per-request HTTP logs")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    token = _read_env_token(repo_root)
    sampler = HostMetricsSampler()
    sampler.sample()  # prime CPU baseline
    controller = EngineController(repo_root)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(sampler, controller, token, verbose=args.verbose))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
