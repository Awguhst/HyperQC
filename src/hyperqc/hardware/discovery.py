"""Hardware and software environment discovery.

Everything here is *observation only*: nothing is installed, configured or
benchmarked (see :mod:`hyperqc.hardware.calibration` for measurements).  Each
probe is individually guarded -- a failing probe records a note in
``HardwareProfile.probe_notes`` instead of raising, because discovery must work
on stripped-down containers, WSL2 and native Windows alike.
"""
from __future__ import annotations

import ctypes
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

import psutil

T = TypeVar("T")

__all__ = [
    "CPUInfo", "MemoryInfo", "GPUInfo", "StorageInfo", "SoftwareInfo",
    "HardwareProfile", "detect", "cupy_or_none", "machine_fingerprint",
]


# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------
@dataclass
class CPUInfo:
    model: str = "unknown"
    vendor: str = "unknown"
    architecture: str = ""
    physical_cores: int = 1
    logical_cores: int = 1
    max_frequency_mhz: Optional[float] = None
    cache_l1d_kb: Optional[int] = None
    cache_l2_kb: Optional[int] = None  # per core where the OS reports it that way
    cache_l3_kb: Optional[int] = None
    simd: dict[str, bool] = field(default_factory=dict)
    numa_nodes: int = 1

    @property
    def has_avx2(self) -> bool:
        return bool(self.simd.get("AVX2"))

    @property
    def has_avx512(self) -> bool:
        return bool(self.simd.get("AVX512F"))

    @property
    def has_fma(self) -> bool:
        return bool(self.simd.get("FMA3"))


@dataclass
class MemoryInfo:
    total_bytes: int = 0
    available_bytes: int = 0
    swap_total_bytes: int = 0
    #: True when running inside WSL2 / a container whose RAM is a VM allotment
    #: rather than the physical machine's.
    virtualized_limit: bool = False
    modules: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GPUInfo:
    index: int = 0
    name: str = "unknown"
    uuid: Optional[str] = None
    driver_version: Optional[str] = None
    compute_capability: Optional[str] = None
    memory_total_bytes: int = 0
    memory_free_bytes: int = 0
    #: Total memory as nvidia-smi reports it (0 when the tool is absent).  This,
    #: not the figure CUDA returns, enters the fingerprint: it is available
    #: without creating a CUDA context.
    memory_total_reported_bytes: int = 0
    pcie_gen_current: Optional[int] = None
    pcie_gen_max: Optional[int] = None
    pcie_width_current: Optional[int] = None
    pcie_width_max: Optional[int] = None
    power_limit_w: Optional[float] = None
    multiprocessor_count: Optional[int] = None
    #: Derived from compute capability + product name (not queryable via CUDA).
    tensor_cores: Optional[bool] = None
    tf32_capable: Optional[bool] = None
    #: Present when CuPy can actually create a context on the device.
    cuda_usable: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def compute_capability_tuple(self) -> tuple[int, int]:
        try:
            major, minor = (self.compute_capability or "0.0").split(".")[:2]
            return int(major), int(minor)
        except ValueError:
            return (0, 0)


@dataclass
class StorageInfo:
    path: str = ""
    total_bytes: int = 0
    free_bytes: int = 0
    filesystem: Optional[str] = None
    device: Optional[str] = None
    #: "NVMe" / "SSD" / "HDD" / "9p (WSL host mount)" / None when unknown.
    kind: Optional[str] = None


@dataclass
class SoftwareInfo:
    python_version: str = ""
    python_executable: str = ""
    python_implementation: str = ""
    other_pythons: list[str] = field(default_factory=list)
    packages: dict[str, Optional[str]] = field(default_factory=dict)
    blas_libraries: list[dict[str, Any]] = field(default_factory=list)
    numpy_blas: Optional[str] = None
    scipy_blas: Optional[str] = None
    cuda_runtime_version: Optional[str] = None
    cuda_driver_api_version: Optional[str] = None
    nvidia_smi_cuda_version: Optional[str] = None
    cutensor_available: bool = False
    cutensor_version: Optional[str] = None
    gpu4pyscf_available: bool = False
    compilers: dict[str, Optional[str]] = field(default_factory=dict)


@dataclass
class HardwareProfile:
    generated: str = ""
    hostname_hash: str = ""
    os_name: str = ""
    os_version: str = ""
    kernel: str = ""
    is_wsl: bool = False
    cpu: CPUInfo = field(default_factory=CPUInfo)
    memory: MemoryInfo = field(default_factory=MemoryInfo)
    gpus: list[GPUInfo] = field(default_factory=list)
    storage: list[StorageInfo] = field(default_factory=list)
    software: SoftwareInfo = field(default_factory=SoftwareInfo)
    probe_notes: list[str] = field(default_factory=list)

    # -- convenience ------------------------------------------------------
    @property
    def usable_gpus(self) -> list[GPUInfo]:
        return [g for g in self.gpus if g.cuda_usable]

    @property
    def has_cuda(self) -> bool:
        return bool(self.usable_gpus)

    def fingerprint(self) -> str:
        """Stable id of the performance-relevant hardware (calibration cache key)."""
        import hashlib
        # Only facts that are identical in every process on this machine may
        # enter the key.  The list of *loaded* BLAS libraries is not one of
        # them (it depends on what has been imported so far, and in which
        # order) -- hashing it made every other process re-run the calibration.
        import numpy as _np

        parts = [self.cpu.model, str(self.cpu.physical_cores), str(self.cpu.logical_cores),
                 str(round(self.memory.total_bytes / 2**30)), platform.system(),
                 "wsl" if self.is_wsl else "native", f"numpy:{_np.__version__}"]
        parts += sorted(
            f"{g.name}:{round((g.memory_total_reported_bytes or g.memory_total_bytes) / 2**30)}"
            for g in self.gpus)
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False, **kw)

    def to_markdown(self) -> str:
        return _render_markdown(self)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _run(cmd: list[str], timeout: float = 20.0) -> Optional[str]:
    """Run a command, return stdout or ``None`` (never raises)."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _guard(notes: list[str], label: str, fn: Callable[[], T], default: T) -> T:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - discovery must never crash
        notes.append(f"{label}: {type(exc).__name__}: {exc}")
        return default


def _read_text(path: str) -> str:
    """The stripped content of a small text file (``OSError`` when unreadable)."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().strip()


def _to_int(text: Any) -> Optional[int]:
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def _to_float(text: Any) -> Optional[float]:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def _is_wsl() -> bool:
    if platform.system() != "Linux":
        return False
    rel = platform.release().lower()
    return "microsoft" in rel or "wsl" in rel


_cupy_cache: list[Any] = []


def cupy_or_none() -> Any:
    """Import CuPy if it is installed *and* a CUDA device can be initialised.

    The result is cached.  Returns the ``cupy`` module or ``None``.
    """
    if _cupy_cache:
        return _cupy_cache[0]
    mod = None
    if os.environ.get("HYPERQC_DISABLE_CUDA", "0") not in ("", "0"):
        _cupy_cache.append(None)
        return None
    try:
        from .._cuda_env import ensure_cuda_libraries

        ensure_cuda_libraries()
        import cupy  # type: ignore

        if cupy.cuda.runtime.getDeviceCount() > 0:
            # force context creation + a trivial kernel: catches missing
            # runtime libraries that only fail on first use
            a = cupy.arange(4, dtype=cupy.float64)
            float((a * a).sum())
            mod = cupy
    except Exception:  # noqa: BLE001
        mod = None
    _cupy_cache.append(mod)
    return mod


# --------------------------------------------------------------------------
# CPU
# --------------------------------------------------------------------------
def _numpy_cpu_features() -> dict[str, bool]:
    feats: dict[str, bool] = {}
    try:
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as f  # numpy>=2
        except ImportError:  # numpy 1.x
            from numpy.core._multiarray_umath import __cpu_features__ as f  # type: ignore
        keep = ("SSE2", "SSE3", "SSSE3", "SSE41", "SSE42", "POPCNT", "F16C", "AVX", "FMA3",
                "AVX2", "AVX512F", "AVX512CD", "AVX512BW", "AVX512DQ", "AVX512VL",
                "AVX512_VNNI", "NEON", "ASIMD", "SVE")
        feats = {k: bool(f[k]) for k in keep if k in f}
    except Exception:  # noqa: BLE001
        pass
    return feats


def _cpu_linux(cpu: CPUInfo, notes: list[str]) -> None:
    with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    for line in text.splitlines():
        if line.startswith("model name") and cpu.model == "unknown":
            cpu.model = line.split(":", 1)[1].strip()
        elif line.startswith("vendor_id") and cpu.vendor == "unknown":
            cpu.vendor = line.split(":", 1)[1].strip()
    base = "/sys/devices/system/cpu/cpu0/cache"
    if os.path.isdir(base):
        for idx in sorted(os.listdir(base)):
            d = os.path.join(base, idx)
            try:
                level = int(_read_text(os.path.join(d, "level")))
                ctype = _read_text(os.path.join(d, "type"))
                size = _read_text(os.path.join(d, "size"))
            except (OSError, ValueError):
                continue
            kb = int(size[:-1]) * (1024 if size.endswith("M") else 1) if size[-1] in "KM" \
                else int(size) // 1024
            if level == 1 and ctype == "Data":
                cpu.cache_l1d_kb = kb
            elif level == 2:
                cpu.cache_l2_kb = kb
            elif level == 3:
                cpu.cache_l3_kb = kb
    else:
        out = _run(["lscpu", "-B"]) or ""
        for line in out.splitlines():
            key, _, val = line.partition(":")
            val = val.strip().split(" ")[0]
            if key.startswith("L1d"):
                cpu.cache_l1d_kb = (_to_int(val) or 0) // 1024 or None
            elif key.startswith("L2"):
                cpu.cache_l2_kb = (_to_int(val) or 0) // 1024 or None
            elif key.startswith("L3"):
                cpu.cache_l3_kb = (_to_int(val) or 0) // 1024 or None
    node_dir = "/sys/devices/system/node"
    if os.path.isdir(node_dir):
        nodes = [n for n in os.listdir(node_dir) if n.startswith("node") and n[4:].isdigit()]
        cpu.numa_nodes = max(1, len(nodes))


def _powershell_json(script: str, timeout: float = 30.0) -> Any:
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        return None
    out = _run([exe, "-NoProfile", "-NonInteractive", "-Command",
                script + " | ConvertTo-Json -Compress -Depth 3"], timeout=timeout)
    if not out or not out.strip():
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def _cpu_windows(cpu: CPUInfo, notes: list[str]) -> None:
    import winreg  # type: ignore

    key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                         r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
    cpu.model = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    cpu.vendor = str(winreg.QueryValueEx(key, "VendorIdentifier")[0]).strip()
    info = _powershell_json(
        "Get-CimInstance Win32_Processor | Select-Object L2CacheSize,L3CacheSize,MaxClockSpeed")
    if isinstance(info, list):
        info = info[0] if info else None
    if isinstance(info, dict):
        # Win32_Processor reports the *total* L2 across cores, in KB.
        l2_total = _to_int(info.get("L2CacheSize"))
        if l2_total and cpu.physical_cores:
            cpu.cache_l2_kb = l2_total // cpu.physical_cores
        cpu.cache_l3_kb = _to_int(info.get("L3CacheSize"))
        if cpu.max_frequency_mhz is None:
            cpu.max_frequency_mhz = _to_float(info.get("MaxClockSpeed"))
    try:
        highest = ctypes.c_ulong(0)
        if ctypes.windll.kernel32.GetNumaHighestNodeNumber(ctypes.byref(highest)):  # type: ignore[attr-defined]
            cpu.numa_nodes = int(highest.value) + 1
    except Exception as exc:  # noqa: BLE001
        notes.append(f"numa(windows): {exc}")


def _detect_cpu(notes: list[str]) -> CPUInfo:
    cpu = CPUInfo()
    cpu.architecture = platform.machine()
    cpu.physical_cores = psutil.cpu_count(logical=False) or 1
    cpu.logical_cores = psutil.cpu_count(logical=True) or cpu.physical_cores
    freq = _guard(notes, "cpu_freq", psutil.cpu_freq, None)
    if freq is not None and freq.max:
        cpu.max_frequency_mhz = float(freq.max)
    elif freq is not None and freq.current:
        cpu.max_frequency_mhz = float(freq.current)
    system = platform.system()
    if system == "Linux":
        _guard(notes, "cpu(linux)", lambda: _cpu_linux(cpu, notes), None)
    elif system == "Windows":
        _guard(notes, "cpu(windows)", lambda: _cpu_windows(cpu, notes), None)
    else:
        cpu.model = platform.processor() or "unknown"
    cpu.simd = _numpy_cpu_features()
    return cpu


# --------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------
def _detect_memory(notes: list[str], is_wsl: bool, full: bool = False) -> MemoryInfo:
    vm = psutil.virtual_memory()
    sw = _guard(notes, "swap", psutil.swap_memory, None)
    mem = MemoryInfo(total_bytes=int(vm.total), available_bytes=int(vm.available),
                     swap_total_bytes=int(sw.total) if sw else 0,
                     virtualized_limit=is_wsl or os.path.exists("/.dockerenv"))
    if full and platform.system() == "Windows":
        mods = _powershell_json(
            "Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,"
            "ConfiguredClockSpeed,Manufacturer,PartNumber")
        if isinstance(mods, dict):
            mods = [mods]
        if isinstance(mods, list):
            for m in mods:
                mem.modules.append({
                    "capacity_bytes": _to_int(m.get("Capacity")),
                    "rated_speed_mhz": _to_int(m.get("Speed")),
                    "configured_speed_mhz": _to_int(m.get("ConfiguredClockSpeed")),
                    "manufacturer": (m.get("Manufacturer") or "").strip() or None,
                    "part_number": (m.get("PartNumber") or "").strip() or None,
                })
    return mem


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------
_SMI_FIELDS = ("index,name,uuid,driver_version,memory.total,memory.free,compute_cap,"
               "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,"
               "pcie.link.width.max,power.limit")


def _tensor_core_guess(name: str, cc: tuple[int, int]) -> tuple[Optional[bool], Optional[bool]]:
    """(has_tensor_cores, tf32_capable) from name + compute capability.

    CUDA exposes no attribute for Tensor Cores.  Volta (7.0), Turing RTX/T4
    (7.5) and everything from Ampere (8.x) on have them; the Turing GTX 16xx
    family reports 7.5 but has none.
    """
    if cc == (0, 0):
        return None, None
    upper = name.upper()
    if cc >= (8, 0):
        return True, True
    if cc >= (7, 0):
        if "GTX 16" in upper or "MX" in upper:
            return False, False
        return True, False
    return False, False


def _detect_gpus(notes: list[str], full: bool = False,
                 probe_cuda: bool = True) -> tuple[list[GPUInfo], Optional[str]]:
    """GPUs from nvidia-smi and, with ``probe_cuda``, from a CUDA context.

    ``probe_cuda=False`` lists what nvidia-smi sees and nothing more: importing
    CuPy and creating a context takes more than a second and adds several
    hundred megabytes of resident memory, which a job that stays on the CPU
    should not pay for (see :func:`machine_fingerprint`)."""
    gpus: list[GPUInfo] = []
    smi_cuda: Optional[str] = None
    smi = shutil.which("nvidia-smi")
    if smi:
        out = _run([smi, f"--query-gpu={_SMI_FIELDS}", "--format=csv,noheader,nounits"])
        if out:
            for line in out.strip().splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) < 12:
                    continue
                g = GPUInfo(
                    index=_to_int(cols[0]) or 0, name=cols[1],
                    # device serial numbers do not belong in a shareable profile
                    uuid="sha256:" + hashlib.sha256(cols[2].encode()).hexdigest()[:12],
                    driver_version=cols[3],
                    memory_total_bytes=int((_to_float(cols[4]) or 0) * 2**20),
                    memory_total_reported_bytes=int((_to_float(cols[4]) or 0) * 2**20),
                    memory_free_bytes=int((_to_float(cols[5]) or 0) * 2**20),
                    compute_capability=cols[6] if cols[6][:1].isdigit() else None,
                    pcie_gen_current=_to_int(cols[7]), pcie_gen_max=_to_int(cols[8]),
                    pcie_width_current=_to_int(cols[9]), pcie_width_max=_to_int(cols[10]),
                    power_limit_w=_to_float(cols[11]),
                )
                gpus.append(g)
        else:
            notes.append("nvidia-smi present but the GPU query failed")
        if full:  # the banner costs a second nvidia-smi launch (slow under WSL2)
            banner = _run([smi]) or ""
            for line in banner.splitlines():
                if "CUDA Version" in line:
                    smi_cuda = line.split("CUDA Version:")[1].split("|")[0].strip()
                    break
    else:
        notes.append("nvidia-smi not found on PATH")

    cp = cupy_or_none() if probe_cuda else None
    if cp is not None:
        try:
            ndev = cp.cuda.runtime.getDeviceCount()
        except Exception as exc:  # noqa: BLE001
            ndev = 0
            notes.append(f"cupy device count failed: {exc}")
        for i in range(ndev):
            g = next((x for x in gpus if x.index == i), None)
            if g is None:
                g = GPUInfo(index=i)
                gpus.append(g)
            try:
                dev = cp.cuda.Device(i)
                with dev:
                    free, total = dev.mem_info
                    g.memory_total_bytes = int(total)
                    g.memory_free_bytes = int(free)
                    g.compute_capability = g.compute_capability or \
                        ".".join(str(dev.compute_capability))
                    attrs = dev.attributes
                    g.multiprocessor_count = attrs.get("MultiProcessorCount")
                    if g.compute_capability and "." not in g.compute_capability:
                        cc = g.compute_capability
                        g.compute_capability = f"{cc[:-1]}.{cc[-1]}"
                g.cuda_usable = True
            except Exception as exc:  # noqa: BLE001
                g.notes.append(f"cupy could not initialise this device: {exc}")
    elif gpus and probe_cuda:
        notes.append("an NVIDIA GPU is visible but CuPy/CUDA runtime is not usable; "
                     "GPU backends are disabled")
    for g in gpus:
        g.tensor_cores, g.tf32_capable = _tensor_core_guess(g.name, g.compute_capability_tuple)
        if g.pcie_gen_current and g.pcie_gen_max and g.pcie_gen_current < g.pcie_gen_max:
            g.notes.append(
                "PCIe link reported below its maximum generation; laptops down-train the "
                "link when idle, so measured transfer bandwidth (calibration) is authoritative")
    return gpus, smi_cuda


# --------------------------------------------------------------------------
# storage
# --------------------------------------------------------------------------
def _storage_kind_linux(device: str, fstype: str) -> Optional[str]:
    if fstype in ("9p", "drvfs"):
        return "9p (WSL host mount)"
    if _is_wsl():
        # WSL2 block devices are sparse VHDX files on the Windows host; the
        # "rotational" flag and the reported capacity describe the virtual
        # disk, not the physical medium.
        return "virtual disk (WSL2 VHDX on host storage)"
    base = os.path.basename(device)
    if base.startswith("nvme"):
        return "NVMe"
    # strip partition digits: sda1 -> sda
    disk = base.rstrip("0123456789")
    rot = f"/sys/block/{disk}/queue/rotational"
    if os.path.exists(rot):
        try:
            return "HDD" if _read_text(rot) == "1" else "SSD"
        except OSError:
            return None
    return None


_USER_DIR = re.compile(r"(?i)((?:^|[\\/])(?:users|home)[\\/])[^\\/]+")


def _redact_path(path: str) -> str:
    """Replace the account name in a path: profiles are meant to be shareable."""
    return _USER_DIR.sub(lambda m: m.group(1) + "<user>", path)


def _detect_storage(notes: list[str], paths: list[str]) -> list[StorageInfo]:
    result: list[StorageInfo] = []
    parts = _guard(notes, "disk_partitions", lambda: psutil.disk_partitions(all=True), [])
    win_disks = None
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
        except OSError as exc:
            notes.append(f"storage({path}): {exc}")
            continue
        info = StorageInfo(path=path, total_bytes=int(usage.total), free_bytes=int(usage.free))
        real = os.path.realpath(path)
        best = None
        for p in parts:
            mp = p.mountpoint
            if real == mp or real.startswith(mp.rstrip("/\\") + os.sep) or mp in ("/",):
                if best is None or len(mp) > len(best.mountpoint):
                    best = p
        if best is not None:
            info.filesystem = best.fstype
            info.device = best.device
            if platform.system() == "Linux":
                info.kind = _storage_kind_linux(best.device, best.fstype)
        if platform.system() == "Windows":
            if win_disks is None:
                win_disks = _powershell_json(
                    "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType") or []
                if isinstance(win_disks, dict):
                    win_disks = [win_disks]
            if len(win_disks) == 1:  # unambiguous only with a single physical disk
                d = win_disks[0]
                bus = str(d.get("BusType"))
                info.kind = "NVMe" if bus in ("NVMe", "17") else str(d.get("MediaType"))
                info.device = info.device or str(d.get("FriendlyName"))
        info.path = _redact_path(info.path)
        result.append(info)
    return result


# --------------------------------------------------------------------------
# software
# --------------------------------------------------------------------------
def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def _detect_software(notes: list[str], full: bool = False) -> SoftwareInfo:
    sw = SoftwareInfo(
        python_version=platform.python_version(),
        python_executable=sys.executable,
        python_implementation=platform.python_implementation(),
    )
    for dist in ("numpy", "scipy", "h5py", "psutil", "threadpoolctl", "pyscf", "cupy-cuda12x",
                 "cupy-cuda13x", "cupy-cuda11x", "cupy", "cutensor-cu12", "cutensor-cu13",
                 "gpu4pyscf-cuda12x", "gpu4pyscf-cuda11x", "gpu4pyscf-libxc-cuda12x",
                 "opt_einsum", "hyperqc"):
        ver = _pkg_version(dist)
        if ver is not None:
            sw.packages[dist] = ver

    def _blas() -> None:
        import numpy  # noqa: F401  (make sure its BLAS is loaded)
        import scipy.linalg  # noqa: F401
        from threadpoolctl import threadpool_info

        try:
            import pyscf.lib  # noqa: F401  (loads PySCF's bundled OpenBLAS/OpenMP)
        except Exception:  # noqa: BLE001
            pass
        for lib in threadpool_info():
            sw.blas_libraries.append({
                k: lib.get(k) for k in ("user_api", "internal_api", "prefix", "version",
                                        "threading_layer", "architecture", "num_threads",
                                        "filepath")})
    _guard(notes, "threadpoolctl", _blas, None)

    def _np_cfg(mod: Any) -> Optional[str]:
        cfg = mod.show_config(mode="dicts")
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        if blas:
            return f"{blas.get('name')} {blas.get('version')}".strip()
        return None

    def _numpy_cfg() -> None:
        import numpy
        import scipy

        sw.numpy_blas = _np_cfg(numpy)
        sw.scipy_blas = _np_cfg(scipy)
    _guard(notes, "numpy/scipy build config", _numpy_cfg, None)

    cp = cupy_or_none()
    if cp is not None:
        def _cuda_versions() -> None:
            rt = cp.cuda.runtime.runtimeGetVersion()
            sw.cuda_runtime_version = f"{rt // 1000}.{(rt % 1000) // 10}"
            drv = cp.cuda.driver.get_build_version() if hasattr(cp.cuda, "driver") else None
            if drv:
                sw.cuda_driver_api_version = f"{drv // 1000}.{(drv % 1000) // 10}"
        _guard(notes, "cuda versions", _cuda_versions, None)

        def _cutensor() -> None:
            from cupy_backends.cuda.libs import cutensor as _ct  # type: ignore

            ver = _ct.get_version()
            sw.cutensor_available = True
            sw.cutensor_version = f"{ver // 10000}.{(ver // 100) % 100}.{ver % 100}"
        try:
            _cutensor()
        except Exception as exc:  # noqa: BLE001
            notes.append(f"cuTENSOR not usable: {type(exc).__name__}")
    try:
        import importlib.util

        sw.gpu4pyscf_available = importlib.util.find_spec("gpu4pyscf") is not None
    except Exception:  # noqa: BLE001
        sw.gpu4pyscf_available = False

    if full:
        # report-only, and slow where the search path is long or remote: under
        # WSL2 it contains the Windows directories and nine look-ups took 0.6 s
        for tool in ("gcc", "g++", "gfortran", "clang", "cl", "nvcc", "cmake", "ninja", "make"):
            sw.compilers[tool] = shutil.which(tool)

    def _other_pythons() -> None:
        found: list[str] = []
        if platform.system() == "Windows" and shutil.which("py"):
            out = _run(["py", "-0p"]) or ""
            for line in out.splitlines():
                line = line.strip()
                if line:
                    found.append(" ".join(line.split()))
        else:
            for cand in ("python3.10", "python3.11", "python3.12", "python3.13", "python3.14"):
                p = shutil.which(cand)
                if p:
                    found.append(f"{cand} -> {p}")
        sw.other_pythons = found
    if full:
        _guard(notes, "other pythons", _other_pythons, None)
    return sw


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
_cached: Optional[HardwareProfile] = None
_cached_full = False


def detect(refresh: bool = False, storage_paths: Optional[list[str]] = None,
           full: bool = False) -> HardwareProfile:
    """Probe the machine and return a :class:`HardwareProfile` (cached).

    ``full=True`` adds the slow, report-only probes (DIMM inventory, other
    Python interpreters, nvidia-smi banner); the default probe collects only
    what the runtime needs to make decisions.
    """
    global _cached, _cached_full
    if _cached is not None and not refresh and storage_paths is None and (
            _cached_full or not full):
        return _cached
    import tempfile

    notes: list[str] = []
    is_wsl = _is_wsl()
    prof = HardwareProfile(
        generated=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        # the raw hostname is personal data; only a hash is kept (cache key)
        hostname_hash=hashlib.sha256(platform.node().encode()).hexdigest()[:12],
        os_name=platform.system(),
        os_version=platform.version(),
        kernel=platform.release(),
        is_wsl=is_wsl,
    )
    if platform.system() == "Linux":
        try:
            rel = platform.freedesktop_os_release()
            prof.os_name = f"Linux ({rel.get('PRETTY_NAME', 'unknown distro')})"
        except OSError:
            pass
    elif platform.system() == "Windows":
        prof.os_name = f"Windows {platform.release()}"
    prof.cpu = _guard(notes, "cpu", lambda: _detect_cpu(notes), CPUInfo())
    prof.memory = _guard(notes, "memory", lambda: _detect_memory(notes, is_wsl, full),
                         MemoryInfo())
    gp = _guard(notes, "gpu", lambda: _detect_gpus(notes, full), ([], None))
    prof.gpus = gp[0]
    if storage_paths is None:
        from ..config import scratch_dir

        storage_paths = sorted({os.getcwd(), tempfile.gettempdir(), scratch_dir()})
    prof.storage = _guard(notes, "storage", lambda: _detect_storage(notes, storage_paths), [])
    prof.software = _guard(notes, "software", lambda: _detect_software(notes, full),
                           SoftwareInfo())
    prof.software.nvidia_smi_cuda_version = gp[1]
    _cached_full = full
    if is_wsl:
        notes.append("running under WSL2: RAM figures are the VM allotment, not the physical "
                     "machine; CUDA goes through the GPU-PV (dxgkrnl) path")
    prof.probe_notes = notes
    _cached = prof
    return prof


_fingerprint: Optional[str] = None


def machine_fingerprint() -> str:
    """``detect().fingerprint()`` without creating a CUDA context when possible.

    The fingerprint is the key of the calibration cache, and the calibrated CPU
    rate is what decides whether a job is too small for the GPU path.  That
    decision must not itself initialise CUDA (measured: 1.5 s and 0.4 GB of
    resident memory on the reference machine), so the key is computed from the
    CPU, the memory size and what nvidia-smi lists.  Where nvidia-smi is
    missing the full probe is the only way to learn about the GPUs and is used.
    """
    global _fingerprint
    if _fingerprint is not None:
        return _fingerprint
    if _cached is not None:
        _fingerprint = _cached.fingerprint()
        return _fingerprint
    if shutil.which("nvidia-smi") is None:
        _fingerprint = detect().fingerprint()
        return _fingerprint
    notes: list[str] = []
    is_wsl = _is_wsl()
    prof = HardwareProfile(is_wsl=is_wsl)
    prof.cpu = _guard(notes, "cpu", lambda: _detect_cpu(notes), CPUInfo())
    prof.memory = _guard(notes, "memory", lambda: _detect_memory(notes, is_wsl, False),
                         MemoryInfo())
    prof.gpus = _guard(notes, "gpu", lambda: _detect_gpus(notes, False, probe_cuda=False),
                       ([], None))[0]
    _fingerprint = prof.fingerprint()
    return _fingerprint


# --------------------------------------------------------------------------
# markdown rendering
# --------------------------------------------------------------------------
def _gib(n: Optional[int]) -> str:
    return "n/a" if not n else f"{n / 2**30:.2f} GiB"


def _render_markdown(p: HardwareProfile) -> str:
    c, m, s = p.cpu, p.memory, p.software
    simd_on = ", ".join(k for k, v in c.simd.items() if v) or "unknown"
    lines = [
        "# Hardware profile",
        "",
        f"Generated: {p.generated} (UTC)  ",
        f"Operating system: {p.os_name} — kernel/release `{p.kernel}`"
        + ("  (WSL2 guest)" if p.is_wsl else ""),
        "",
        "## CPU",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Model | {c.model} |",
        f"| Architecture | {c.architecture} |",
        f"| Cores (physical / logical) | {c.physical_cores} / {c.logical_cores} |",
        f"| Max frequency | {c.max_frequency_mhz or 'n/a'} MHz |",
        f"| L1d / L2 / L3 cache | {c.cache_l1d_kb or 'n/a'} KiB / {c.cache_l2_kb or 'n/a'} KiB"
        f" / {c.cache_l3_kb or 'n/a'} KiB |",
        f"| SIMD | {simd_on} |",
        f"| AVX2 / AVX-512 / FMA3 | {c.has_avx2} / {c.has_avx512} / {c.has_fma} |",
        f"| NUMA nodes | {c.numa_nodes} |",
        "",
        "## Memory",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Total RAM visible | {_gib(m.total_bytes)}"
        + (" (VM/container allotment)" if m.virtualized_limit else "") + " |",
        f"| Available at probe time | {_gib(m.available_bytes)} |",
        f"| Swap / pagefile | {_gib(m.swap_total_bytes)} |",
    ]
    for i, mod in enumerate(m.modules):
        lines.append(
            f"| DIMM {i} | {_gib(mod.get('capacity_bytes'))}, rated "
            f"{mod.get('rated_speed_mhz')} MT/s, configured {mod.get('configured_speed_mhz')} "
            f"MT/s ({mod.get('manufacturer')} {mod.get('part_number')}) |")
    lines += ["", "## GPUs", ""]
    if not p.gpus:
        lines.append("No NVIDIA GPU detected.")
    for g in p.gpus:
        lines += [
            f"### GPU {g.index}: {g.name}",
            "",
            "| Property | Value |",
            "|---|---|",
            f"| CUDA usable from this environment | {g.cuda_usable} |",
            f"| Driver | {g.driver_version} |",
            f"| Compute capability | {g.compute_capability} |",
            f"| VRAM total / free at probe | {_gib(g.memory_total_bytes)} / "
            f"{_gib(g.memory_free_bytes)} |",
            f"| Streaming multiprocessors | {g.multiprocessor_count or 'n/a'} |",
            f"| Tensor Cores / TF32 | {g.tensor_cores} / {g.tf32_capable} "
            "(inferred from compute capability + name) |",
            f"| PCIe link (current / max) | gen {g.pcie_gen_current} x{g.pcie_width_current} / "
            f"gen {g.pcie_gen_max} x{g.pcie_width_max} |",
            f"| Power limit | {g.power_limit_w or 'n/a'} W |",
        ]
        for note in g.notes:
            lines.append(f"\n> {note}")
        lines.append("")
    lines += ["## Storage", "", "| Path | Kind | Filesystem | Total | Free |", "|---|---|---|---|---|"]
    for st in p.storage:
        lines.append(f"| `{st.path}` | {st.kind or 'unknown'} | {st.filesystem or 'n/a'} | "
                     f"{_gib(st.total_bytes)} | {_gib(st.free_bytes)} |")
    lines += [
        "", "## Software", "",
        "| Component | Version |", "|---|---|",
        f"| Python | {s.python_implementation} {s.python_version} |",
    ]
    for name, ver in s.packages.items():
        lines.append(f"| {name} | {ver} |")
    lines += [
        f"| NumPy BLAS (build) | {s.numpy_blas} |",
        f"| SciPy BLAS (build) | {s.scipy_blas} |",
        f"| CUDA runtime (CuPy) | {s.cuda_runtime_version} |",
        f"| Driver max CUDA (nvidia-smi) | {s.nvidia_smi_cuda_version} |",
        f"| cuTENSOR | {s.cutensor_version if s.cutensor_available else 'not available'} |",
        f"| GPU4PySCF importable | {s.gpu4pyscf_available} |",
        "",
        "### Loaded BLAS / OpenMP runtimes (threadpoolctl)",
        "",
        "| API | Library | Version | Threading | Kernel arch | Threads |",
        "|---|---|---|---|---|---|",
    ]
    for lib in s.blas_libraries:
        lines.append(
            f"| {lib.get('user_api')} | {lib.get('internal_api')} | {lib.get('version')} | "
            f"{lib.get('threading_layer')} | {lib.get('architecture')} | "
            f"{lib.get('num_threads')} |")
    if s.compilers:                 # collected by the full probe only
        lines += ["", "### Toolchain", "", "| Tool | Path |", "|---|---|"]
        for tool, path in s.compilers.items():
            lines.append(f"| {tool} | {path or 'not found'} |")
    if s.other_pythons:
        lines += ["", "### Python interpreters found", ""]
        lines += [f"- `{x}`" for x in s.other_pythons]
    if p.probe_notes:
        lines += ["", "## Probe notes", ""]
        lines += [f"- {n}" for n in p.probe_notes]
    lines.append("")
    return "\n".join(lines)
