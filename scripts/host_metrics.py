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
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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

    _kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]


def _filetime_int(ft) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def _win_memory_mb() -> tuple[int, int]:
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise OSError("GlobalMemoryStatusEx failed")
    total_mb = st.ullTotalPhys // (1024 * 1024)
    used_mb = (st.ullTotalPhys - st.ullAvailPhys) // (1024 * 1024)
    return int(used_mb), int(total_mb)


def _win_cpu_times() -> tuple[int, int]:
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    if not _kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise OSError("GetSystemTimes failed")
    idle_t = _filetime_int(idle)
    total_t = _filetime_int(kernel) + _filetime_int(user)
    return idle_t, total_t


def _linux_memory_mb() -> tuple[int, int]:
    info: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                info[key] = int(parts[0])
    total_kb = info.get("MemTotal", 0)
    avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
    return (total_kb - avail_kb) // 1024, total_kb // 1024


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

    def _read_memory_mb(self) -> tuple[int, int]:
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
            used_mb, total_mb = self._read_memory_mb()
            return {
                "cpu_percent": self._last_pct,
                "cpu_count": os.cpu_count() or 1,
                "memory_used_mb": used_mb,
                "memory_total_mb": total_mb,
                "source": "host",
            }


def make_handler(sampler: HostMetricsSampler, verbose: bool = False):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/metrics", "/"):
                body = json.dumps(sampler.sample()).encode("utf-8")
            elif self.path == "/health":
                body = b'{"ok":true}'
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            if verbose:
                super().log_message(format, *args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight host CPU/RAM metrics HTTP probe.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8791, help="Bind port (default: 8791)")
    parser.add_argument("--verbose", action="store_true", help="Enable per-request HTTP logs")
    args = parser.parse_args()

    sampler = HostMetricsSampler()
    sampler.sample()  # prime CPU baseline
    server = ThreadingHTTPServer((args.host, args.port), make_handler(sampler, verbose=args.verbose))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
