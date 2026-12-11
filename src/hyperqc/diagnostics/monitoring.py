"""Background resource monitor (CPU, RAM, GPU utilisation, VRAM, power).

Sampling is done by a daemon thread: process CPU/RSS through ``psutil`` and
the GPU through one long-lived ``nvidia-smi --loop-ms`` child (launching
nvidia-smi per sample would itself perturb the measurement, particularly under
WSL2 where each launch costs seconds).  Energy is the trapezoidal integral of
the *board* power reported by the driver -- it excludes the CPU and the rest
of the system and is only as good as the driver's sensor; it is reported as
"GPU board energy", never as total energy to solution.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import psutil

__all__ = ["ResourceMonitor", "ResourceSummary"]


@dataclass
class ResourceSummary:
    duration_s: float = 0.0
    samples: int = 0
    cpu_percent_mean: Optional[float] = None      # 100 = one logical core busy
    cpu_percent_max: Optional[float] = None
    rss_peak_bytes: int = 0
    gpu_util_mean: Optional[float] = None         # percent
    gpu_util_max: Optional[float] = None
    vram_peak_bytes: Optional[int] = None         # device-wide (all processes)
    vram_baseline_bytes: Optional[int] = None     # device-wide before the run
    gpu_power_mean_w: Optional[float] = None
    gpu_energy_j: Optional[float] = None
    gpu_samples: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class ResourceMonitor:
    def __init__(self, interval_s: float = 0.2, gpu_index: int = 0, gpu: bool = True) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self._want_gpu = gpu
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._gpu_thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._cpu: list[float] = []
        self._rss_peak = 0
        self._gpu: list[tuple[float, float, float, Optional[float]]] = []  # t, util, mem, power
        self._t0 = 0.0
        self._t1 = 0.0
        self._notes: list[str] = []

    # ------------------------------------------------------------------ control
    def start(self) -> "ResourceMonitor":
        self._t0 = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_process, daemon=True,
                                        name="hyperqc-monitor")
        self._thread.start()
        smi = shutil.which("nvidia-smi") if self._want_gpu else None
        if smi:
            try:
                self._proc = subprocess.Popen(
                    [smi, f"--id={self.gpu_index}",
                     "--query-gpu=utilization.gpu,memory.used,power.draw",
                     "--format=csv,noheader,nounits",
                     f"--loop-ms={max(100, int(self.interval_s * 1000))}"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                    stdin=subprocess.DEVNULL)
                self._gpu_thread = threading.Thread(target=self._sample_gpu, daemon=True,
                                                    name="hyperqc-monitor-gpu")
                self._gpu_thread.start()
            except OSError as exc:
                self._notes.append(f"nvidia-smi could not be started: {exc}")
        elif self._want_gpu:
            self._notes.append("nvidia-smi not found: no GPU utilisation / power samples")
        return self

    def stop(self) -> ResourceSummary:
        self._t1 = time.perf_counter()
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    self._proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._gpu_thread is not None:
            self._gpu_thread.join(timeout=5)
        return self.summary()

    def __enter__(self) -> "ResourceMonitor":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ----------------------------------------------------------------- samplers
    def _sample_process(self) -> None:
        proc = psutil.Process()
        proc.cpu_percent(None)
        while not self._stop.wait(self.interval_s):
            try:
                self._cpu.append(proc.cpu_percent(None))
                rss = proc.memory_info().rss
                if rss > self._rss_peak:
                    self._rss_peak = rss
            except psutil.Error:
                break

    def _sample_gpu(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                util = float(parts[0])
                mem = float(parts[1]) * 2**20
            except ValueError:
                continue
            try:
                power: Optional[float] = float(parts[2])
            except ValueError:
                power = None
            self._gpu.append((time.perf_counter(), util, mem, power))

    # ------------------------------------------------------------------ results
    def summary(self) -> ResourceSummary:
        end = self._t1 or time.perf_counter()
        s = ResourceSummary(duration_s=end - self._t0, samples=len(self._cpu),
                            rss_peak_bytes=self._rss_peak, notes=list(self._notes))
        try:
            s.rss_peak_bytes = max(s.rss_peak_bytes, psutil.Process().memory_info().rss)
        except psutil.Error:
            pass
        if self._cpu:
            s.cpu_percent_mean = sum(self._cpu) / len(self._cpu)
            s.cpu_percent_max = max(self._cpu)
        gpu = list(self._gpu)
        s.gpu_samples = len(gpu)
        if gpu:
            utils = [g[1] for g in gpu]
            s.gpu_util_mean = sum(utils) / len(utils)
            s.gpu_util_max = max(utils)
            s.vram_peak_bytes = int(max(g[2] for g in gpu))
            s.vram_baseline_bytes = int(gpu[0][2])
            pw = [(g[0], g[3]) for g in gpu if g[3] is not None]
            if len(pw) >= 2:
                s.gpu_power_mean_w = sum(p for _, p in pw) / len(pw)
                s.gpu_energy_j = sum(0.5 * (pw[i][1] + pw[i + 1][1]) * (pw[i + 1][0] - pw[i][0])
                                     for i in range(len(pw) - 1))
            elif s.duration_s < 3 * self.interval_s:
                s.notes.append("run too short for a power/energy estimate")
        return s
