"""Hardware discovery, capability summary, thread topology and calibration."""
from .capabilities import Capabilities, capabilities
from .discovery import HardwareProfile, cupy_or_none, detect
from .topology import ThreadBudget, limit_threads, thread_budget

__all__ = [
    "Capabilities", "capabilities", "HardwareProfile", "cupy_or_none", "detect",
    "ThreadBudget", "limit_threads", "thread_budget",
]
