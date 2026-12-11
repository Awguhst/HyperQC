"""Host <-> device transfers and the double-buffered block streamer.

Two kinds of transfer exist and they deserve different treatment:

*One-off copies* (:func:`to_device`, :func:`to_host`) go straight from/to the
caller's pageable array.  Staging through pinned memory would add a host
memcpy (measured ~15 GiB/s) in front of a 12.5 GiB/s pinned copy -- no faster
than the 6-7 GiB/s direct pageable copy, just more code.

*Streams of blocks* (:class:`BlockStreamer`) are where pinned memory and CUDA
streams pay off: a producer thread writes block ``k+1`` **directly into a
pinned buffer** (integrals from libcint, a slab read from disk, a slice of a
host tensor) and launches a non-blocking copy on a dedicated transfer stream
while the consumer is still computing on block ``k``.  Two pinned and two
device buffers alternate (double buffering), so the device never waits for
PCIe unless the producer itself is the bottleneck -- which the streamer
measures and reports instead of assuming.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from ..config import get_config
from ..core.profiler import get_profiler
from ..hardware.discovery import cupy_or_none
from .pinned import PinnedBuffer, get_pinned_pool

__all__ = ["to_device", "to_host", "BlockStreamer", "StreamStats"]


def to_device(a: np.ndarray, dtype: Any = None, stream: Any = None) -> Any:
    """Copy a host array to the current CUDA device (blocking, accounted)."""
    cp = cupy_or_none()
    if cp is None:
        raise RuntimeError("no usable CUDA device")
    prof = get_profiler()
    if dtype is not None and a.dtype != np.dtype(dtype):
        # convert on the host first: halves the PCIe volume for float64->float32
        a = a.astype(dtype)
    a = np.ascontiguousarray(a)
    t0 = time.perf_counter()
    out = cp.empty(a.shape, dtype=a.dtype)
    out.set(a, stream=stream)
    if prof.enabled:
        # a pageable-source copy is synchronous, so the clock is meaningful
        prof.record_transfer("h2d", a.nbytes, time.perf_counter() - t0)
    return out


def to_host(a: Any, out: Optional[np.ndarray] = None, stream: Any = None) -> np.ndarray:
    """Copy a device array to the host (blocking, accounted)."""
    prof = get_profiler()
    t0 = time.perf_counter()
    res = a.get(out=out, stream=stream) if out is not None else a.get(stream=stream)
    if prof.enabled:
        prof.record_transfer("d2h", a.nbytes, time.perf_counter() - t0)
    return res


@dataclass
class StreamStats:
    blocks: int = 0
    nbytes: int = 0
    produce_s: float = 0.0        # time the producer spent filling host buffers
    upload_s: float = 0.0         # H2D time measured with CUDA events
    consumer_wait_s: float = 0.0  # time the consumer blocked waiting for a block
    producer_wait_s: float = 0.0  # time the producer blocked on a full queue
    pinned: bool = False
    wall_s: float = 0.0

    @property
    def bottleneck(self) -> str:
        """Which side limited throughput, judged from the measured waits."""
        if self.consumer_wait_s > 2.0 * self.producer_wait_s and self.consumer_wait_s > 0.05 * self.wall_s:
            return "producer/transfer"
        if self.producer_wait_s > 2.0 * self.consumer_wait_s and self.producer_wait_s > 0.05 * self.wall_s:
            return "consumer"
        return "balanced"


class BlockStreamer:
    """Iterate device-resident blocks produced on the host, with look-ahead.

    Parameters
    ----------
    n_blocks:
        number of blocks.
    shape_of:
        ``shape_of(k)`` -> shape of block ``k``.
    fill:
        ``fill(k, host_buffer)`` writes block ``k`` into the provided host
        array (pinned when available).  Runs on the producer thread; it may
        use BLAS / libcint threads (the caller budgets them).
    dtype:
        element type of the blocks.
    lookahead:
        how many blocks may be in flight ahead of the consumer (1 = classic
        double buffering).

    Iterating yields ``(k, device_array)``.  The array for block ``k`` is valid
    until the next block is requested; consumers that need it longer must copy
    it.  Kernels the consumer has *queued* on block ``k`` are safe: when the
    buffer is recycled the transfer stream is made to wait (``wait_event``)
    for an event recorded on the consumer's stream, so an in-flight kernel can
    never observe the next block's data.
    """

    def __init__(self, n_blocks: int, shape_of: Callable[[int], Sequence[int]],
                 fill: Callable[[int, np.ndarray], None], dtype: Any = np.float64,
                 lookahead: int = 1, use_pinned: Optional[bool] = None,
                 name: str = "stream") -> None:
        cp = cupy_or_none()
        if cp is None:
            raise RuntimeError("BlockStreamer requires a CUDA device")
        self.cp = cp
        self.n_blocks = int(n_blocks)
        self.shape_of = shape_of
        self.fill = fill
        self.dtype = np.dtype(dtype)
        self.lookahead = max(1, int(lookahead))
        self.name = name
        self.stats = StreamStats()
        if use_pinned is None:
            use_pinned = get_config().async_transfers
        self._use_pinned = use_pinned
        self._slots = self.lookahead + 1
        self._max_bytes = max((int(np.prod(tuple(shape_of(k)), dtype=np.int64)) * self.dtype.itemsize
                               for k in range(self.n_blocks)), default=0)
        self._pinned: list[Optional[PinnedBuffer]] = []
        self._host_plain: list[Optional[np.ndarray]] = []
        self._dev: list[Any] = []
        # ready blocks (bounded by the number of slots, so no maxsize needed)
        self._queue: "queue.Queue[Any]" = queue.Queue()
        # slots the producer may (re)fill, and the consumer-stream event after
        # which the device buffer of each slot is no longer read
        self._free_slots: "queue.Queue[int]" = queue.Queue()
        self._slot_events: list[Any] = [None] * self._slots
        for s in range(self._slots):
            self._free_slots.put(s)
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._stop = threading.Event()

    # -- resources ---------------------------------------------------------
    def _allocate(self) -> None:
        pool = get_pinned_pool()
        elems = self._max_bytes // self.dtype.itemsize
        for _ in range(self._slots):
            buf = pool.acquire(self._max_bytes) if self._use_pinned and self._max_bytes else None
            self._pinned.append(buf)
            self._host_plain.append(None if buf is not None
                                    else np.empty(elems, dtype=self.dtype))
            self._dev.append(self.cp.empty(elems, dtype=self.dtype))
        self.stats.pinned = all(b is not None for b in self._pinned) and bool(self._pinned)

    def _release(self) -> None:
        for buf in self._pinned:
            if buf is not None:
                buf.release()
        self._pinned.clear()
        self._host_plain.clear()
        self._dev.clear()

    # -- producer ----------------------------------------------------------
    def _produce(self) -> None:
        cp = self.cp
        try:
            xfer = cp.cuda.Stream(non_blocking=True)
            for k in range(self.n_blocks):
                # wait for a recyclable slot (back-pressure from the consumer)
                t2 = time.perf_counter()
                slot = None
                while slot is None and not self._stop.is_set():
                    try:
                        slot = self._free_slots.get(timeout=0.05)
                    except queue.Empty:
                        continue
                self.stats.producer_wait_s += time.perf_counter() - t2
                if slot is None:
                    break
                shape = tuple(self.shape_of(k))
                count = int(np.prod(shape, dtype=np.int64))
                pinned = self._pinned[slot]
                host = pinned.array((count,), self.dtype) if pinned is not None \
                    else self._host_plain[slot][:count]
                t0 = time.perf_counter()
                self.fill(k, host.reshape(shape))
                self.stats.produce_s += time.perf_counter() - t0
                dev = self._dev[slot][:count]
                prev = self._slot_events[slot]
                if prev is not None:
                    # kernels still reading the old contents must finish first
                    xfer.wait_event(prev)
                start_ev = cp.cuda.Event()
                stop_ev = cp.cuda.Event()
                start_ev.record(xfer)
                dev.set(host, stream=xfer)          # asynchronous when the source is pinned
                stop_ev.record(xfer)
                if pinned is None:
                    # pageable source: the copy above was synchronous already
                    pass
                self._queue.put((k, slot, dev.reshape(shape), start_ev, stop_ev, host.nbytes))
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            self._error = exc
        finally:
            self._queue.put(None)

    # -- consumer ----------------------------------------------------------
    def __iter__(self) -> Iterator[tuple[int, Any]]:
        cp = self.cp
        prof = get_profiler()
        t_start = time.perf_counter()
        self._allocate()
        self._thread = threading.Thread(target=self._produce, name=f"hyperqc-{self.name}",
                                        daemon=True)
        self._thread.start()
        try:
            while True:
                t0 = time.perf_counter()
                item = self._queue.get()
                if item is None:
                    break
                k, slot, dev, start_ev, stop_ev, nbytes = item
                # make the consumer's stream wait for the copy (no host blocking)...
                cp.cuda.get_current_stream().wait_event(stop_ev)
                # ...and account for the host-side wait until the block is usable
                while not stop_ev.done:
                    time.sleep(2e-5)
                self.stats.consumer_wait_s += time.perf_counter() - t0
                try:
                    up = cp.cuda.get_elapsed_time(start_ev, stop_ev) * 1e-3
                except Exception:  # noqa: BLE001
                    up = 0.0
                self.stats.upload_s += up
                self.stats.blocks += 1
                self.stats.nbytes += nbytes
                if prof.enabled:
                    prof.record_transfer("h2d", nbytes, up)
                yield k, dev
                # the consumer is done *submitting* work on this block: mark the
                # point on its stream after which the buffer may be overwritten
                done_ev = cp.cuda.Event()
                done_ev.record(cp.cuda.get_current_stream())
                self._slot_events[slot] = done_ev
                self._free_slots.put(slot)
            if self._error is not None:
                raise self._error
        finally:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=30)
            # outstanding async copies must finish before buffers are recycled
            cp.cuda.get_current_stream().synchronize()
            self._release()
            self.stats.wall_s = time.perf_counter() - t_start
            if prof.enabled:
                prof.add_time(f"stream:{self.name}:produce", self.stats.produce_s)
                prof.count(f"stream:{self.name}:consumer_wait_s", self.stats.consumer_wait_s)
                prof.count(f"stream:{self.name}:producer_wait_s", self.stats.producer_wait_s)
