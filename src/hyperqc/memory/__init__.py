"""Hierarchical memory management (VRAM / RAM / pinned RAM / disk)."""
from .allocator import MemoryManager, Reservation, get_memory_manager
from .cache import DeviceCache, should_store
from .out_of_core import DiskArray, ReadAhead, create_array
from .pinned import PinnedPool, get_pinned_pool
from .pool import HostBufferPool, device_pool_stats, get_host_pool
from .tensor import TiledTensor
from .transfers import BlockStreamer, StreamStats, to_device, to_host

__all__ = [
    "MemoryManager", "Reservation", "get_memory_manager", "DeviceCache", "should_store",
    "DiskArray", "ReadAhead", "create_array", "PinnedPool", "get_pinned_pool",
    "HostBufferPool", "device_pool_stats", "get_host_pool", "TiledTensor",
    "BlockStreamer", "StreamStats", "to_device", "to_host",
]
