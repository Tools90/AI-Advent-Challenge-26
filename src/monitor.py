from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import psutil


def _run(command: list[str], timeout: float = 5.0) -> str:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return (completed.stdout or completed.stderr).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def ollama_ram_mb() -> float:
    total = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" not in name and "llama-server" not in name and "llama-cli" not in name:
                continue
            info = proc.info.get("memory_info")
            if info:
                total += info.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total / 1024 / 1024, 1)


def gpu_snapshot() -> dict[str, float | None]:
    if not shutil.which("nvidia-smi"):
        return {"used_mb": None, "util": None, "temp_c": None, "power_w": None}
    raw = _run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
    )
    if not raw:
        return {"used_mb": None, "util": None, "temp_c": None, "power_w": None}
    values = [item.strip() for item in raw.splitlines()[0].split(",")]
    parsed: list[float | None] = []
    for value in values:
        try:
            parsed.append(float(value))
        except ValueError:
            parsed.append(None)
    parsed += [None] * (4 - len(parsed))
    return {"used_mb": parsed[0], "util": parsed[1], "temp_c": parsed[2], "power_w": parsed[3]}


def gpu_name() -> str:
    if not shutil.which("nvidia-smi"):
        return "GPU не найден"
    raw = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    return raw.splitlines()[0].strip() if raw else "GPU не найден"


@dataclass
class Sampler:
    interval: float = 0.25
    samples: list[dict[str, Any]] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> "Sampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            gpu = gpu_snapshot()
            self.samples.append(
                {
                    "ram_mb": ollama_ram_mb(),
                    "gpu_mb": gpu["used_mb"],
                    "gpu_util": gpu["util"],
                    "at": time.time(),
                }
            )
            self._stop.wait(self.interval)

    def stop(self) -> dict[str, float | None]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if not self.samples:
            return {"ram_peak_mb": None, "gpu_peak_mb": None, "gpu_util_peak": None}
        return {
            "ram_peak_mb": round(max((s["ram_mb"] or 0) for s in self.samples), 1),
            "gpu_peak_mb": max((s["gpu_mb"] or 0) for s in self.samples) or None,
            "gpu_util_peak": max((s["gpu_util"] or 0) for s in self.samples) or None,
        }


def system_snapshot() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_total_gb": round(memory.total / 1024**3, 1),
        "ram_used_gb": round(memory.used / 1024**3, 1),
        "ram_free_gb": round(memory.available / 1024**3, 1),
        "gpu": gpu_name(),
        "gpu_live": gpu_snapshot(),
        "ollama_ram_mb": ollama_ram_mb(),
    }
