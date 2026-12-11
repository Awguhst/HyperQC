# CuPy, opt_einsum, TBLIS, cuda-samples, CUTLASS: source analysis (C15-C17)

Scope: what the supporting libraries already provide for an adaptive CPU+GPU runtime
(memory pools, pinned memory, streams/events, graphs, GEMM dispatch, contraction-path
search, transpose-free CPU contraction) and where their behaviour is a hazard on a
6 GB / FP64-slow consumer GPU.

Conventions

- All citations are `<repo>/<path>:<line>` relative to `vendor/repositories/`. Every line
  number was read from the vendored clone (commits in `vendor/MANIFEST.json`); nothing was
  run or imported.
- "Uncertain" marks statements that cannot be verified from the vendored sources (for
  example behaviour of the CuPy 13.x release that GPU4PySCF pins, CUDA driver semantics,
  or repositories that are not vendored).

Version caveat (read this first)

- The CuPy clone identifies itself as `14.3.0.dev0` (`cupy/cupy/_version.py:3`).
  GPU4PySCF pins `cupy-cuda12x==13.4.1` and `cutensor-cu12==2.2.0`
  (`gpu4pyscf/requirements.txt:1,3`). Everything below describes the 14.3-dev sources.
- Things that look new relative to a 13.x install, and should be re-checked against the
  installed wheel before relying on them (all uncertain for 13.x):
  - the memory pool internals (`_Arena` with a C++ `std::set` index, atomics and a mutex,
    `cupy/cupy/cuda/memory.pyx:1054-1210, 1228-1267`). The public pool API is what matters
    and is unlikely to differ, but the internals should not be relied on;
  - the rewritten N-D `matmul` (layout analysis, `gemmStridedBatchedEx`, cuBLAS version
    workarounds, `cupy/cupy/_core/_routines_linalg.pyx:877-1422`);
  - the default `CUPY_ACCELERATORS="cub,nvmath"` (`cupy/cupy/_core/_accelerator.pyx:54-57`;
    `cupy/docs/source/upgrade.rst:88` says `nvmath` is new in v14.3);
  - `Stream.from_external` and the deprecation of `ExternalStream`
    (`cupy/cupy/cuda/stream.pyx:529-598, 605-608`);
  - int8 / bfloat16 GEMM paths (`cupy/cupy/_core/_routines_linalg.pyx:676-699`).
- Documented as present since v13: the `blocking` argument of `ndarray.get`/`asnumpy`
  and of `cupy.array`/`asarray` (`cupy/docs/source/upgrade.rst:225-237`).

---

## C15. CuPy

### 15.1 Device memory: classes and allocators

`cupy/cupy/cuda/memory.pyx` defines one RAII class per kind of device allocation and a
`MemoryPointer` that all arrays hold.

| Class | Backing call | Notes | Lines |
|---|---|---|---|
| `Memory` | `cudaMalloc` / `cudaFree` | plain device memory | `memory.pyx:105-124` |
| `MemoryAsync` | `cudaMallocAsync(size, stream)` / `cudaFreeAsync` | stream-ordered allocator; holds a weakref to the stream; raises on HIP or if the device lacks `cudaDevAttrMemoryPoolsSupported` | `memory.pyx:127-142, 146-178` |
| `ManagedMemory` | `cudaMallocManaged` | unified memory; has `prefetch(stream, *, device_id=...)` (`cudaMemPrefetchAsync`) and `advise(advise, dev)` (`cudaMemAdvise`), both marked experimental | `memory.pyx:223-270` |
| `SystemMemory` | libc `malloc` | only meaningful on HMM/ATS systems with `CUPY_ENABLE_UMP=1` | `memory.pyx:47, 274-354` |
| `UnownedMemory` | none | wraps a foreign pointer and keeps `owner` alive | `memory.pyx:181-219` |
| `PooledMemory` | a `_Chunk` of one of the above | returned by the pool; `free()` gives the chunk back to the pool | `memory.pyx:945-1038` |

Allocator plumbing:

- An "allocator" is any callable `f(size) -> MemoryPointer`. The process-wide one is set
  with `cupy.cuda.set_allocator(allocator=None)` (`None` means raw `cudaMalloc`, i.e. the
  pool is disabled) and read with `get_allocator()`; a thread-local override exists via
  the context manager `cupy.cuda.using_allocator(allocator=None)`
  (`memory.pyx:907-940`, `cupy/cupy/cuda/__init__.py:167-186`).
- Ready-made allocators: `malloc_async` (`memory.pyx:774-800`), `malloc_managed`
  (`memory.pyx:803-825`), `malloc_system` (`memory.pyx:828-858`), plus
  `CFunctionAllocator` / `PythonFunctionAllocator` for delegating to an external memory
  manager (`memory.pyx:2090-2128, 2147-2183`).
- On import CuPy creates one `MemoryPool` and one `PinnedMemoryPool` and installs both
  (`cupy/cupy/__init__.py:904-908`); they are reachable through
  `cupy.get_default_memory_pool()` and `cupy.get_default_pinned_memory_pool()`
  (`cupy/cupy/__init__.py:911-938`).
- Device-level free/total memory: `cupy.cuda.Device(i).mem_info -> (free, total)`, a
  direct `cudaMemGetInfo` (`cupy/cupy/cuda/device.pyx:312-325`). This sees memory used by
  other processes and by non-pool allocations; the pool counters below do not.

### 15.2 `MemoryPool` / `SingleDeviceMemoryPool`

`MemoryPool` is a thin per-device dispatcher (`memory.pyx:1577-1748`); the logic lives in
`SingleDeviceMemoryPool` (`memory.pyx:1228-1574`).

Data structure

- Requests are rounded up to a multiple of 512 bytes
  (`ALLOCATION_UNIT_SIZE`, `memory.pyx:40, 1041-1046`).
- There is one `_Arena` per *stream identifier* (`memory.pyx:1054-1056, 1279-1303`). The
  identifier is the current stream pointer, or a per-thread id when the per-thread
  default stream is in use (`memory.pyx:877-889`).
- An arena is a single ordered set of `(size, chunk)` pairs holding its free chunks
  (`memory.pyx:1067-1073`). In this clone there are no size-class "bins"; one entry per
  free chunk.
- Allocation is best fit: `lower_bound((size, 0))` returns the smallest free chunk that is
  large enough, the chunk is split, and the remainder is put back
  (`memory.pyx:1173-1193`; `_Chunk.split`, `memory.pyx:422-438`). There is no minimum
  remainder size.
- If the arena has nothing suitable the pool asks the base allocator for exactly the
  rounded size, with no growth factor (`memory.pyx:1385-1389`).
- On free, the chunk goes back to the arena it came from (`chunk.arena`), and is merged
  with free neighbours that were split from the same original block
  (`memory.pyx:1399-1409, 1107-1123`). If the arena mutex is contended the chunk is
  parked on a lock-free pending list and committed later (`memory.pyx:1086-1105`).

Consequences worth designing around

- Free memory is not shared between streams. A block freed while stream A was current
  can only satisfy a later allocation made while stream A is current
  (`memory.pyx:1372-1381`). Cross-stream reuse happens only by returning the block to the
  driver and calling `cudaMalloc` again, which is what the OOM path does. A runtime that
  uses several streams on a 6 GB card will fragment the pool by stream unless it
  allocates all large buffers under one stream.
- `free_all_blocks(stream=None)` releases free chunks of one or all arenas back to the
  driver, but only chunks that are not part of a split block (`memory.pyx:1125-1151,
  1411-1439`; the class docstring states the same, `memory.pyx:1656-1659`). One small
  live array carved out of a large block keeps the whole block allocated.

Accounting and limit

- `used_bytes()` is bytes handed out, `total_bytes()` is bytes obtained from the driver,
  `free_bytes()` is the difference (cached, reusable) (`memory.pyx:1465-1473`);
  `n_free_blocks()` counts free chunks (`memory.pyx:1447-1463`).
- `set_limit(size=None, fraction=None)` sets a hard cap on `total_bytes`. `fraction` is
  a fraction of the *total* device memory from `cudaMemGetInfo`, not of the currently
  free memory; `0`/nothing disables the cap (`memory.pyx:1503-1524`). The default comes
  from the environment variable `CUPY_GPU_MEMORY_LIMIT` (bytes or `"NN%"`), parsed when
  each per-device pool is constructed (`memory.pyx:1215-1225, 1277`;
  `cupy/docs/source/reference/environment.rst:72-78`). `get_limit()` reads it back
  (`memory.pyx:1526-1527`). The docstring warns that changing the limit is not
  thread-safe (`memory.pyx:1730-1732`).
- The cap covers only pool allocations. The CUDA context, library handles and so on live
  outside it; the user guide estimates "one to few hundred MiB"
  (`cupy/docs/source/user_guide/memory.rst:119-120`).

Out-of-memory behaviour (`_try_malloc`, `memory.pyx:1529-1574`)

1. Limit check (`_try_block_total_bytes`, `memory.pyx:1475-1501`). If
   `total + size > limit`: call `free_all_blocks()` and re-check; then `gc.collect()` +
   `free_all_blocks()` and re-check; then raise `OutOfMemoryError(size, total, limit)`
   (`memory.pyx:1533-1539`). A single request larger than the limit raises immediately
   (`memory.pyx:1488-1490`).
2. Real allocation. If `cudaMalloc` fails with `errorMemoryAllocation`: `free_all_blocks()`
   and retry; then `gc.collect()` twice + `free_all_blocks()` and retry; then raise
   `OutOfMemoryError` (`memory.pyx:1546-1572`).

`cupy.cuda.memory.OutOfMemoryError` subclasses `MemoryError` (`memory.pyx:55-81`). There
is no waiting, spilling or host fallback: a runtime that wants to degrade gracefully must
catch this exception itself or avoid it by budgeting against `mem_info` and the pool
counters.

Memory hooks (`cupy.cuda.memory_hook.MemoryHook`, with `DebugPrintHook` and
`LineProfileHook`) can observe every pool `malloc`/`free` and every base allocation
(`memory.pyx:1314-1361, 1013-1032`; `cupy/cupy/cuda/memory_hook.pyx:35`;
`cupy/cupy/cuda/memory_hooks/debug_print.py:8`,
`cupy/cupy/cuda/memory_hooks/line_profile.py:10`). This is a supported way to build a
VRAM tracer without patching CuPy.

### 15.3 Unified (managed) memory

- Supported recipe: `cupy.cuda.set_allocator(cupy.cuda.MemoryPool(cupy.cuda.malloc_managed).malloc)`
  (`memory.pyx:1633-1636`; `cupy/docs/source/user_guide/memory.rst:129-139`).
- The stated benefit is device-memory oversubscription "for GPUs that have a non-zero
  value for the device attribute cudaDevAttrConcurrentManagedAccess"
  (`memory.pyx:811-814`). Whether that attribute is non-zero on the target machine cannot
  be determined from the sources. Uncertain, and important: the development machine is
  Windows, where to my knowledge managed memory does not support oversubscription or
  concurrent access; check the attribute at run time before designing around it.
- A pooled managed allocation exposes `prefetch` and `advise` on the `PooledMemory` object
  (`memory.pyx:982-985`), so `arr.data.mem.prefetch(stream)` is available. Note that the
  prefetch applies to the whole underlying chunk's base memory object, not to the array's
  sub-range (`memory.pyx:246-255`).
- Separate from managed memory, `CUPY_ENABLE_UMP=1` enables zero-copy NumPy<->CuPy
  sharing on HMM/ATS systems only (`cupy/cupy/_core/core.pyx:109-119, 2997-3040`;
  `cupy/docs/source/user_guide/memory.rst:203-211`). Not applicable to a consumer
  Windows/Linux x86 box with a discrete GPU (uncertain but very likely).

### 15.4 Stream-ordered allocation

- `cupy.cuda.malloc_async(size)` allocates with `cudaMallocAsync` on the current CuPy
  stream (`memory.pyx:774-800`); requires CUDA >= 11.2 (`memory.pyx:783`).
- `cupy.cuda.MemoryAsyncPool(pool_handles='current')` wraps the driver's own memory pool
  (`memory.pyx:1751-1854`). Its `set_limit` is explicitly a *soft* limit implemented with
  `cudaMemPoolAttrReleaseThreshold` (`memory.pyx:1990-1995, 2031-2035`), although `malloc`
  refuses to grow past a non-zero limit when driver statistics are available
  (`memory.pyx:1879-1886`). On allocation failure it synchronizes the current stream and
  retries twice (`memory.pyx:1888-1912`). `free_all_blocks` is a stream sync followed by
  `cudaMemPoolTrimTo(pool, 0)` (`memory.pyx:1914-1937`). `n_free_blocks` is not
  implemented (`memory.pyx:1939-1941`), it "currently cannot work with memory hooks"
  (`memory.pyx:1777-1778`), and creating a private pool is not supported
  (`memory.pyx:1842-1844`).
- Why it matters: the default pool's per-stream arenas (15.2) are CuPy's own emulation of
  stream-ordered reuse. `MemoryAsyncPool` gets the driver to do it and is the allocator
  the CuPy authors recommend for stream capture (`cupy/cupy/cuda/stream.pyx:397-403`).

### 15.5 Pinned host memory

`cupy/cupy/cuda/pinned_memory.pyx`:

- `PinnedMemory(size, flags=0)` is `cudaHostAlloc` / `cudaFreeHost`
  (`pinned_memory.pyx:15-36`). The default raw allocator uses the flag
  `hostAllocPortable` (`pinned_memory.pyx:159-161`, flag at line 160).
- `cupy.cuda.alloc_pinned_memory(size) -> PinnedMemoryPointer` calls the current pinned
  allocator (`pinned_memory.pyx:180-194`); `cupy.cuda.set_pinned_memory_allocator(allocator=None)`
  replaces it (`pinned_memory.pyx:197-211`). `PinnedMemoryPointer` implements the buffer
  protocol (`pinned_memory.pyx:97-117`), which is how NumPy arrays are placed on it.
- `PinnedMemoryPool(allocator=_malloc)` (`pinned_memory.pyx:245-275`):
  - sizes are rounded up to a multiple of 512 bytes and then to the next power of two
    (`pinned_memory.pyx:284-286`; `clp2` in `cupy/cupy/_core/internal.pyx:291-299`);
  - free blocks are kept in a dict keyed by that exact size and are never split or merged
    (`pinned_memory.pyx:287-290, 304-314`);
  - on an allocation failure it drops all cached free blocks once and retries
    (`pinned_memory.pyx:292-298`);
  - `free_all_blocks()` clears the cache (`pinned_memory.pyx:316-319`); `n_free_blocks()`
    is for debugging (`pinned_memory.pyx:321-336`);
  - there is no limit API and no byte counters.
- Convenience constructors that return ordinary `numpy.ndarray` objects backed by pinned
  memory: `cupyx.empty_pinned(shape, dtype=float, order='C')`, `empty_like_pinned`,
  `zeros_pinned`, `zeros_like_pinned` (`cupy/cupyx/_pinned_array.py:19-42, 45-86, 89-110,
  113-142`; exported in `cupy/cupyx/__init__.py:21-24`). They call
  `cuda.alloc_pinned_memory(nbytes)` and so go through the pool and its rounding.
- `cupy.cuda.pinned_memory.is_memory_pinned(ptr)` asks the driver
  (`cudaPointerGetAttributes`) whether a host pointer is page-locked
  (`pinned_memory.pyx:339-340`).

Hazard for a consumer machine: the power-of-two rounding means a 2.1 GB pinned request
takes 4 GB of page-locked RAM, and the block stays cached in the pool after release until
`free_all_blocks()` is called. A streaming design should allocate a small number of
fixed, power-of-two-sized pinned staging buffers once and reuse them.

### 15.6 Host <-> device copies

Low-level primitives on `MemoryPointer` (`memory.pyx:526-765`): the `copy_from_host`,
`copy_to_host`, `copy_from_device`, `memset` family uses synchronous `cudaMemcpy` /
`cudaMemset` and, per their docstrings, "always uses the legacy default stream"
(`memory.pyx:573-598, 671-696`); the `*_async(..., stream=None)` family calls
`cudaMemcpyAsync` / `cudaMemsetAsync` on the given or current stream
(`memory.pyx:553-571, 600-625, 698-723, 750-765`; the binding itself is
`cupy/cupy_backends/cuda/api/runtime.pyx:611-617`). The async docstrings say the host
pointer "must point to pinned memory" (`memory.pyx:604-605, 702-703`), but the code does
not check it.

High-level API, exactly as implemented in this clone:

`cupy.asarray(a, dtype=None, order=None, *, copy=None, blocking=False)` and
`cupy.array(obj, ..., *, blocking=False)` (`cupy/cupy/_creation/from_data.py:9-10, 59, 94`)
end in `_array_default` (`cupy/cupy/_core/core.pyx:3043-3126`):

1. If the source NumPy array is already contiguous in the requested order **and** the
   driver reports its memory as pinned, the data is sent directly with
   `copy_from_host_async` on the current stream, and the source array is kept alive on a
   watch list keyed by an event recorded on that stream (`core.pyx:3099-3104`;
   watch list in `pinned_memory.pyx:120-156, 168-177`).
2. Otherwise a pinned staging buffer of the full array size is allocated from the pinned
   pool, the data is copied into it on the host (`src_cpu[...] = a_cpu`), and the staging
   buffer is sent with `copy_from_host_async`; the staging buffer is released when the
   recorded event completes (`core.pyx:3105-3116`).
3. If the pinned allocation fails, a `PerformanceWarning` is issued and the pageable
   pointer is passed to `copy_from_host_async` directly (`core.pyx:3117-3121,
   3184-3195`).
4. Only if `blocking=True` is the stream synchronized before returning
   (`core.pyx:3123-3124`).

So with default arguments `cupy.asarray(numpy_array)` returns before the DMA has finished
in cases 1 and 2. In case 1 the caller must not overwrite the source until the stream has
progressed past the copy (`cupy/docs/source/upgrade.rst:236-237`). In case 2 the source
may be reused immediately, at the price of one extra full host-side copy and of
page-locking a power-of-two-rounded buffer (15.5). Lists of same-shaped NumPy arrays
always take the staging route, even when they are pinned (`core.pyx:2934-2952`).
Believed to behave the same in 13.x, but unverified.

`ndarray.set(arr, stream=None)` (`core.pyx:2205-2239`): requires equal dtype and shape,
makes `arr` contiguous if needed (which may allocate a pageable copy), then calls
`copy_from_host_async(ptr, nbytes, stream)` straight from `arr`'s buffer. There is no
staging buffer, no synchronization and no keep-alive. It is a true asynchronous copy only
if `arr` is pinned, and the caller owns the lifetime problem. (For a pageable source the
CUDA runtime itself stages the data before returning; that is driver behaviour, not
visible in the clone. Uncertain.)

`ndarray.get(stream=None, order='C', out=None, blocking=True)` (`core.pyx:2093-2203`)
and `cupy.asnumpy(a, stream=None, order='C', out=None, *, blocking=True)`
(`cupy/cupy/__init__.py:825-853`): a non-contiguous or wrong-order array is first copied
on the device (`core.pyx:2131-2146, 2174-2188`); the destination is `out` if given, else
a fresh pageable `numpy.empty` (`core.pyx:2191`); the transfer is always
`copy_to_host_async` on the given/current stream followed by `stream.synchronize()` when
`blocking` is true (`core.pyx:2198-2200`).

Recipe for a genuinely overlapped transfer, from the above:

- H2D: source in `cupyx.empty_pinned(...)`; destination preallocated with `cupy.empty`;
  inside `with stream:` call `dst.set(src)` or `dst.data.copy_from_host_async(src.ctypes.data, nbytes, stream)`;
  order later work with `stream.record()` / `wait_event` / `synchronize()`.
- D2H: `arr.get(stream=s, out=pinned_out, blocking=False)`, then wait on an event.
- Asynchrony with respect to the host does not require a non-default stream. Overlap with
  kernels running concurrently does, because work on one stream is serialized and the
  legacy null stream synchronizes with all blocking streams (`Stream` docstring,
  `cupy/cupy/cuda/stream.pyx:471-480`); create the transfer stream with
  `non_blocking=True` to decouple it from the null stream.
- Remember 15.2: arrays allocated while a non-default stream is current come from that
  stream's arena.

An experimental `cupy_array[:] = numpy_array` fast path exists behind
`CUPY_EXPERIMENTAL_SLICE_COPY=1` (`core.pyx:1898-1913`;
`cupy/docs/source/reference/environment.rst:84-90`).

### 15.7 Streams and events

`cupy/cupy/cuda/stream.pyx`:

- `Stream(null=False, non_blocking=False, ptds=False, priority=None)`
  (`stream.pyx:495-516`); singletons `Stream.null` (legacy default) and `Stream.ptds`
  (per-thread default) (`stream.pyx:648-649`). The default "current" stream is `null`
  unless `CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1`
  (`stream.pyx:73-74`; `cupy/cupy_backends/cuda/stream.pyx:10-11, 34-43`).
- The current stream is thread-local and per device (`stream.pyx:14-70`);
  `cupy.cuda.get_current_stream(device_id=-1)` (`stream.pyx:87-97`). `with stream:` pushes
  and pops it; `stream.use()` sets it without a stack (`stream.pyx:219-230, 255-264`). A
  stream may only be made current on the device it was created on
  (`stream.pyx:183-192`).
- Methods: `done` (`cudaStreamQuery`), `synchronize()`, `record(event=None) -> Event`,
  `wait_event(event)`, `add_callback(callback, arg)` (callback gets
  `(stream, status, arg)`), `launch_host_func(callback, arg)` (preferred over
  `add_callback`, works under graph capture), `is_non_blocking`, `priority`
  (`stream.pyx:266-349, 444-457`).
- `Event(block=False, disable_timing=False, interprocess=False)` with `done`,
  `record(stream=None)`, `synchronize()` (`stream.pyx:100-166`). `record` without a
  stream uses the current stream; its docstring says the null stream
  (`stream.pyx:146-153`). `block=True` makes `synchronize` a blocking wait instead of a
  busy-wait (`stream.pyx:108-110, 161-163`), which matters when CPU cores are doing useful
  work in parallel.
- `cupy.cuda.get_elapsed_time(start_event, end_event)` returns milliseconds
  (`stream.pyx:169-180`); this is the cheap way to time GPU work for a cost model.
- Interop: `Stream.__cuda_stream__()` and `Stream.from_external(obj)`
  (`stream.pyx:239-253, 529-598`).

### 15.8 CUDA Graphs

Supported, through stream capture only.

- `stream.begin_capture(mode=None)`, `stream.end_capture() -> cupy.cuda.Graph`,
  `stream.is_capturing()` (`stream.pyx:351-442`); `Graph.launch(stream=None)`,
  `Graph.upload(stream=None)`, `Graph.debug_dot_str(flags=0)`
  (`cupy/cupy/cuda/graph.pyx:44-106`); exported as `cupy.cuda.Graph`
  (`cupy/cupy/cuda/__init__.py:163`).
- `Graph` cannot be constructed directly (`graph.pyx:8-14, 31-34`). There is no API in
  this file to add nodes explicitly or to update an instantiated graph
  (`cudaGraphExecUpdate` etc.); only capture, instantiate, launch
  (`graph.pyx:36-42`).
- Restrictions enforced by CuPy: no capture on the default stream
  (`stream.pyx:394-395`); synchronous copies raise while capturing
  (`memory.pyx:540-547, 587-594, 685-692, 739-746`); host-to-device and device-to-host
  async copies also raise while capturing (`memory.pyx:615-621, 713-719`); not available
  on HIP (`stream.pyx:386, 415`).
- The default capture mode is "relaxed" precisely because the `cudaMalloc`-backed pool
  may need to grow during capture (`stream.pyx:396-404`).

Practical reading: a captured graph can hold a fixed sequence of device-side work
(kernels, cuBLAS calls, device memcpy/memset, host callbacks) on preallocated arrays.
It cannot hold the host transfers of a streaming pipeline, and any Python-side branch,
shape-dependent kernel compile or pool allocation during capture is baked in or illegal.
Whether cuBLAS/cuTENSOR calls made through CuPy capture cleanly is not demonstrated in
the sources read here (uncertain; `cupy/tests/cupy_tests/cuda_tests/test_graph.py` exists
and would be the place to check).

### 15.9 How products reach cuBLAS

All in `cupy/cupy/_core/_routines_linalg.pyx`.

2-D case: `dot`, `tensordot`, `matmul` with `ndim <= 2`

- `matmul` delegates to `dot` when both operands have at most two dimensions
  (`_routines_linalg.pyx:1278-1288`); `dot` normalizes shapes and calls `tensordot_core`
  (`_routines_linalg.pyx:528-599`); `cupy.tensordot` moves the contracted axes to the
  front with a transpose *view* and calls `tensordot_core`
  (`cupy/cupy/linalg/_product.py:409-420, 504-513`).
- `tensordot_core` (`_routines_linalg.pyx:602-785`):
  - scalar result (`m == n == 1`): a multiply-and-sum reduction, not BLAS
    (`_routines_linalg.pyx:627-639`);
  - operands are cast to the common dtype and reshaped to `(k, n)` and `(k, m)`; the
    source comment says "It copies the operands if needed", which is what a reshape of a
    transposed view does (`_routines_linalg.pyx:641-653`;
    `cupy/cupy/_core/_routines_manipulation.pyx:369-381`);
  - each operand must be C- or F-contiguous for cuBLAS; anything else is copied
    (`_mat_to_cublas_contiguous`, `_routines_linalg.pyx:513-525`); C-order is handled by
    flipping the transpose flag, so no copy is needed for either contiguous layout;
  - an output overlapping an input goes through a temporary
    (`_routines_linalg.pyx:662-670`);
  - integer dtypes use a CuPy-compiled kernel, not cuBLAS
    (`_routines_linalg.pyx:701-710`);
  - floating dtypes on any CUDA device with compute capability >= 5.0 go to
    `tensordot_core_v11`, i.e. a single `cublasGemmEx`
    (`_routines_linalg.pyx:712-719, 788-874`). The older `sgemmEx/dgemm/cgemm/zgemm`
    branch below it is only reached on HIP or very old devices
    (`_routines_linalg.pyx:721-782`).
- There is no size threshold: any non-scalar floating product is a GEMM call.
- No SYRK is ever selected automatically. `cupy.cublas.syrk(trans, a, out=None, alpha=1.0, beta=0.0, lower=False)`
  exists as an explicit wrapper (`cupy/cupy/cublas.py:932-999`), as does
  `cupy.cublas.gemm(transa, transb, a, b, out=None, alpha=1.0, beta=0.0)`, which
  supports accumulation into `out` and picks transpose flags to avoid copies for C/F
  inputs (`cupy/cupy/cublas.py:691-781`). A search of `cupy/` and `cupyx/` finds no other
  caller of `syrk`.

N-D case: batched `matmul`

- For `ndim > 2`, `matmul` analyses the strides of both operands and the output
  (`_matmul_op_layout`, `_batched_matmul_layout`, `_routines_linalg.pyx:877-970`), copies
  an operand only if its inner 2-D layout is not expressible with a leading dimension
  (`_matmul_copy_if_needed`, `_routines_linalg.pyx:973-988`), and then issues one call:
  - regular batch stride: `cublasGemmStridedBatchedEx` for float16/bfloat16, float32,
    float64 and complex128, and `cgemmStridedBatched` for complex64
    (`_routines_linalg.pyx:1336-1361`);
  - irregular batch layout (partial broadcasting and so on) or a known-buggy cuBLAS
    version: pointer arrays plus `s/d/c/zgemmBatched` or `gemmBatchedEx`
    (`_routines_linalg.pyx:1164-1169, 1362-1418`; workarounds at
    `_routines_linalg.pyx:1029-1059`).
- Again no size threshold. Batched GEMM is therefore available from plain
  `a @ b` on 3-D arrays, including a broadcast single matrix against a batch
  (`outer_stride = 0`, `_routines_linalg.pyx:940-941`).

### 15.10 `CUPY_TF32` and compute types

- Each dtype class has a cached "compute type" (`_routines_linalg.pyx:42-47`). On the
  first GEMM for that class, `get_compute_type` reads the environment: for float32 and
  complex64 only, `CUPY_TF32 > 0` selects `COMPUTE_TYPE_TF32`
  (`_routines_linalg.pyx:501-510`). The variable is read with `os.getenv` at that first
  call, not at import, and the result is then cached, so it must be set before the first
  single-precision product.
- TF32 needs compute capability >= 8.0; otherwise a warning is issued and the default is
  used (`_routines_linalg.pyx:93-100`).
- Effect: in `tensordot_core_v11` the `cublasGemmEx` compute type becomes
  `CUBLAS_COMPUTE_32F_FAST_TF32` when the output is float32 or complex64
  (`_routines_linalg.pyx:809-818`). float64 always uses `CUBLAS_COMPUTE_64F` (or the
  pedantic variant) (`_routines_linalg.pyx:819-823`). The algorithm flag is
  `CUBLAS_GEMM_DEFAULT_TENSOR_OP` on compute capability >= 8.0
  (`_routines_linalg.pyx:829-833`).
- The switch is consulted only in `tensordot_core_v11`. The batched `matmul` path passes
  the storage dtype as compute type and `CUBLAS_GEMM_DEFAULT`
  (`_routines_linalg.pyx:1296-1297, 1350-1359`), so `CUPY_TF32` does not affect N-D
  `matmul` in this clone. It also does not affect cuTENSOR contractions, whose compute
  descriptor is chosen separately (15.11).
- Programmatic control without the environment variable:
  `cupy._core.set_compute_type(dtype, compute_type)` and `get_compute_type(dtype)`
  (`_routines_linalg.pyx:81-102`; exported at `cupy/cupy/_core/__init__.py:38, 40`;
  constants `COMPUTE_TYPE_DEFAULT/PEDANTIC/FP16/FP32/FP64/BF16/TF32` in
  `cupy/cupy/_core/_routines_linalg.pxd:19-27`). This is a private module path.
- The same setting drives cuSOLVER's mixed-precision iterative-refinement solvers:
  `cupyx.cusolver.gesv(a, b)` chooses `cusolverDn<t1><t2>gesv` with the lower-precision
  factorization type taken from the compute type of `a.dtype`
  (`cupy/cupyx/_cusolver.pyx:946-1000`). With float64 data and compute type FP32 this is
  a ready-made "factor in FP32, refine in FP64" linear solve.
- Documentation: `cupy/docs/source/reference/environment.rst:101-105`.

### 15.11 cuTENSOR integration

How it is switched on

- `CUPY_ACCELERATORS` is a comma-separated priority list read once at import; known names
  are `cub`, `cutensor`, `cutensornet`, `cuda_compute`, `nvmath`
  (`cupy/cupy/_core/_accelerator.pyx:11-24, 54-64`).
- The default is `"cub,nvmath"` (empty on HIP) (`_accelerator.pyx:55-57`;
  `cupy/docs/source/reference/environment.rst:92-99`). cuTENSOR is therefore **off by
  default** inside `cupy.einsum`, reductions and elementwise kernels. It must be requested
  with the environment variable, or at run time with
  `cupy._core._accelerator.set_routine_accelerators([...])` and its siblings
  (`_accelerator.pyx:27-39`, private API).
- GPU4PySCF does not rely on this switch; it calls `cupyx.cutensor` directly
  (`gpu4pyscf/gpu4pyscf/lib/cutensor.py:22-28, 116-130`) and falls back to `cupy.einsum`
  only when cuTENSOR cannot be imported (`gpu4pyscf/gpu4pyscf/lib/cutensor.py:136-162`).

Where the accelerator list is consulted

- `cupy.einsum`, per pairwise contraction (`cupy/cupy/linalg/_einsum.py:382-411`): used
  only if both operands have the same dtype in {float32, float64, complex64,
  complex128}; both operands are first made C-contiguous
  (`cupy.ascontiguousarray`, a copy for transposed views); then
  `cutensor.contraction(1.0, arr0, sub0, arr1, sub1, 0.0, arr_out, sub_out)`.
- Reductions such as `sum`/`prod` (`cupy/cupy/_core/_routines_math.pyx:106-112`, similar
  blocks in `_routines_statistics.pyx`) and two-operand elementwise kernels
  (`cupy/cupy/_core/_kernel.pyx:1763-1775`).
- The scalar branch of `tensordot_core` (`_routines_linalg.pyx:631-636`).
- `cupy.tensordot` and `matmul` never call cuTENSOR.
- With `cutensornet` in the list, the whole `einsum` call is handed to cuQuantum's
  cuTensorNet first (`cupy/cupy/linalg/_einsum.py:489-491`;
  `cupy/cupy/linalg/_einsum_cutn.py:79-96`).

Direct API (`cupy/cupyx/_cutensor.pyx`, re-exported by `cupy/cupyx/cutensor.py:8-54`)

- `cupyx.cutensor.contraction(alpha, A, mode_A, B, mode_B, beta, C, mode_C, op_A=OP_IDENTITY, op_B=OP_IDENTITY, op_C=OP_IDENTITY, algo=ALGO_DEFAULT, jit_mode=JIT_MODE_NONE, compute_desc=0, ws_pref=WORKSPACE_RECOMMENDED)`
  computes `C = alpha*A*B + beta*C` in place and returns `C`
  (`_cutensor.pyx:745-813`). Modes are index labels, so no transposed operands are
  materialized by CuPy.
- The workspace is an ordinary CuPy int8 array of the plan's required size, taken from
  the CuPy pool for the duration of the call (`_cutensor.pyx:794-805`). With
  `WORKSPACE_RECOMMENDED` this can be a significant fraction of the operand size on a
  small card; GPU4PySCF's own wrapper asks for `WORKSPACE_MIN` instead
  (`gpu4pyscf/gpu4pyscf/lib/cutensor.py:28-29`). Preference constants:
  `cupy/cupy_backends/cuda/libs/cutensor.pxd:46-48`.
- Descriptors, operation descriptors, plan preferences and plans are cached per handle
  keyed by pointer/shape data (`_cutensor.pyx:248-310, 722-735`).
- Algorithm selector constants include `ALGO_TTGT` ("requires additional memory"),
  `ALGO_GETT`, `ALGO_TGETT`, `ALGO_DEFAULT_PATIENT`
  (`cupy/cupy_backends/cuda/libs/cutensor.pxd:39-43`).
- The default compute descriptor follows the dtype (`COMPUTE_DESC_32F` for float32,
  `COMPUTE_DESC_64F` for float64; `_cutensor.pyx:663-682, 720-721`). The argument
  `compute_desc` can be overridden, and the backend defines `COMPUTE_DESC_TF32` and
  `COMPUTE_DESC_3xTF32` (`cupy/cupy_backends/cuda/libs/cutensor.pxd:130-135`). So a
  TF32 or 3xTF32 contraction of float32 tensors is reachable through
  `cupyx.cutensor.contraction(..., compute_desc=...)`. Whether the installed cuTENSOR
  honours it for every algorithm and what accuracy results is not determinable from the
  sources (uncertain; measure).
- Related entry points: `elementwise_binary`, `elementwise_trinary`, `reduction`
  (`_cutensor.pyx:461, 594, 871`), and a multi-GPU family `contractionMg` /
  `copyMg` (`_cutensor.pyx:1518, 1725`).

### 15.12 `cupy.einsum` without cuTENSOR

`cupy/cupy/linalg/_einsum.py`:

- Path search is CuPy's own copy of NumPy's routines: `_greedy_path` and `_optimal_path`
  are "Copied from ... numpy/core/einsumfunc.py"
  (`cupy/cupy/linalg/_einsum_opt.py:137-138, 313-314`), imported at
  `_einsum.py:12-13`. opt_einsum is not imported or used.
- `optimize` defaults to `False`; `True` means `'greedy'`; `'optimal'`, an explicit
  `['einsum_path', ...]` list, and `(algorithm, memory_limit)` are accepted
  (`_einsum.py:503-505, 636-657`). The default intermediate limit is `2**31` elements
  (`_einsum.py:651`). With `optimize=False` the operands are simply contracted pairwise
  in a fixed order derived from the operand list (`_einsum.py:640-641, 259-277,
  663-676`).
- Each pairwise step, when cuTENSOR is not used (`reduced_binary_einsum`,
  `_einsum.py:348-418`):
  - no contracted index: a broadcast elementwise multiply (`_einsum.py:373-380`);
  - otherwise each operand goes through `_flatten_transpose`: a transpose to
    (batch, kept, contracted) order followed by a reshape to three axes
    (`_einsum.py:280-301, 413-414`). The reshape of a non-trivially transposed view
    cannot be done in place and returns a copy
    (`cupy/cupy/_core/_routines_manipulation.pyx:369-381`);
  - then `cupy.matmul(tmp0, tmp1)` (`_einsum.py:417`), i.e. GEMM or strided-batched GEMM
    (15.9).
- The final result is returned as a transposed view of the last intermediate, so it may
  be non-contiguous (`_einsum.py:682-690`; noted in the docstring, `_einsum.py:453-454`).

So yes: without cuTENSOR, `cupy.einsum` is transpose-transpose-GEMM, and in general
allocates one full-size permuted copy per operand per pairwise step, in addition to the
output. On a 6 GB card a contraction whose operands already use a third of VRAM can fail
purely because of these temporaries. GPU4PySCF's fallback wrapper catches exactly this
`OutOfMemoryError` and prints a hint to install cuTENSOR
(`gpu4pyscf/gpu4pyscf/lib/cutensor.py:157-162`). Copies are avoided only when the index
order already puts batch indices first, contracted indices last on the left operand and
first on the right operand.

### 15.13 Kernel compile cache (short)

`RawKernel`/`ElementwiseKernel` binaries are cached on disk in
`CUPY_CACHE_DIR`, default `~/.cupy/kernel_cache`
(`cupy/cupy/cuda/_compiler_cache.py:37, 99-103`); `CUPY_CACHE_IN_MEMORY` disables the
disk cache except when `nvcc`/`hipcc` is the backend (`cupy/cupy/cuda/compiler.py:637-640`).
First-call latency of any new kernel signature should be excluded from run-time cost
measurements.

---

## C16. opt_einsum and TBLIS

### 16.1 opt_einsum: path search

The package has no required dependencies (`opt_einsum/pyproject.toml:29-30`); NumPy is
optional and only pre-registered as a backend when importable
(`opt_einsum/opt_einsum/backends/dispatch.py:61-71`). The path algorithms operate on
index sets and a size dictionary only, so they can be used as a planner without ever
letting opt_einsum execute anything.

Common signature of every path function and of the `PathOptimizer` base class:
`fn(inputs: list[set[str]], output: set[str], size_dict: dict[str, int], memory_limit: int | None) -> list[tuple[int, ...]]`
(`opt_einsum/opt_einsum/paths.py:33-50`). Paths use NumPy's "linear" convention; internal
work uses static-single-assignment ids with converters `ssa_to_linear` / `linear_to_ssa`
(`paths.py:83-148`).

Cost model inputs

- Sizes: `compute_size_by_dict(indices, size_dict)` is the product of extents
  (`opt_einsum/opt_einsum/helpers.py:23-48`).
- Flops: `flop_count(idx_contraction, inner, num_terms, size_dict)` is
  `prod(sizes of all indices involved) * (max(1, num_terms-1) + (1 if inner else 0))`
  (`helpers.py:107-145`). For a pairwise contraction that sums over something, this is
  `2 * prod(all indices)`.
- `memory_limit` is a maximum number of *elements* in any intermediate, not bytes
  (`paths.py:215`). In `contract`/`contract_path` it may be `None`, an int, `-1`
  (unlimited) or `'max_input'` (the largest input or output size)
  (`opt_einsum/opt_einsum/contract.py:30, 103-119, 332-334`).
- Nothing in the model knows about memory layout, transposes, BLAS call type, precision,
  device, or transfer cost. That is the part a heterogeneous planner must add.

Algorithms (registered names in `paths.py:1372-1384`, plus `random-greedy` and
`random-greedy-128` registered in `opt_einsum/opt_einsum/__init__.py:28-29`)

| Name | What it does | Lines |
|---|---|---|
| `optimal` | depth-first search over all pairwise orders; prunes on best flops so far and on `memory_limit`; when a pair would exceed the limit the remaining terms are closed with one n-ary einsum | `paths.py:202-284` |
| `branch-all`, `branch-2`, `branch-1` | `BranchBound`: same search but only the `nbranch` best candidates per level, ordered by a heuristic cost (default `memory-removed` = `size12 - size1 - size2`); abandons a branch doing worse than `cutoff_flops_factor` (4) times the best progress at that depth; skips outer products unless nothing else is left; `minimize` is `'flops'` or `'size'` | `paths.py:311-328, 331-372, 408-499, 502-520` |
| `greedy` (aliases `eager`, `opportunistic`) | three stages: Hadamard products of identical index sets first, then repeatedly the contraction that removes the most memory, then outer products smallest first; if a memory limit is given it silently becomes `branch` with `nbranch=1` | `paths.py:603-735, 738-779` |
| `dp` / `dynamic-programming` | `DynamicProgramming`: optimal order without outer products by subset DP (cites Phys. Rev. E 90, 033315); `minimize` in `flops`, `size`, `write`, `combo[-factor]`, `limit[-factor]` or a callable; iteratively raised cost cap; disconnected subgraphs handled separately; optional `search_outer` | `paths.py:1113-1151, 904-1037, 1040-1071, 1316-1324` |
| `random-greedy`, `random-greedy-128` | `RandomGreedy`: repeated greedy runs with a Boltzmann-weighted choice among the `nbranch` (8) cheapest candidates and a jittered cost function; 32 repeats by default, 128 for the `-128` variant; optional parallel execution and `max_time` | `opt_einsum/opt_einsum/path_random.py:66-82, 211-277, 326-384, 386-398` |
| `auto` | by number of operands: 1-4 `optimal`, 5-6 `branch-all`, 7-8 `branch-2`, 9-14 `branch-1`, otherwise `greedy` | `paths.py:1327-1347` |
| `auto-hq` | 1-5 `optimal`, 6-16 `dp`, otherwise `random-greedy-128` | `paths.py:1350-1369` |

`DynamicProgramming(minimize='combo-64')` scores `flops + 64 * size_of_intermediate`
(`paths.py:1004, 1007-1037, 1128-1136`); `'write'` minimizes the total size of all
intermediates (`paths.py:973-1001`). These are the closest existing hooks to a
"flops plus memory-traffic" objective, and `minimize` may be a custom callable
(`paths.py:1054-1057`). Custom optimizers can be supplied either as a `PathOptimizer`
instance or registered by name with `register_path_fn`
(`contract.py:353-355`, `paths.py:1387-1393`).

Coupled-cluster relevance: CCSD-type terms are almost all two- or three-operand
contractions, for which every algorithm above returns the same (trivially optimal)
order; `contract_path` does not search at all for two operands
(`contract.py:350-352`). The path search itself is therefore not where the value is for
this project. The reusable pieces are the size/flop bookkeeping and the BLAS
classification below.

### 16.2 opt_einsum: execution and BLAS

- `contract_path(subscripts, *operands, use_blas=True, optimize=True, memory_limit=None, shapes=False, **kwargs) -> (path, PathInfo)`
  (`contract.py:171-179`). With `shapes=True` the operands are shapes, not arrays
  (`contract.py:300-303`), so it can be called for planning only. `PathInfo` carries the
  per-step contraction list, scaling, naive and optimized flop counts and intermediate
  sizes (`contract.py:33-63, 417-428`).
- For each step `contract_path` records `(inds, idx_removed, einsum_str, remaining, do_blas)`
  (`contract.py:365-410`), where `do_blas = blas.can_blas(...)`.
- `can_blas(inputs, result, idx_removed, shapes=None)` (`opt_einsum/opt_einsum/blas.py:10-122`)
  returns `False` or a label:
  - `False` for anything but two operands, repeated indices, implicit sums over one
    operand, or broadcast dimensions (`blas.py:56-79`);
  - `'OUTER/EINSUM'` when nothing is summed (`blas.py:83-84`);
  - `'DOT'` for identical index strings, `'DOT/EINSUM'` for the same index set in a
    different order (`blas.py:93-98`);
  - `'GEMM'` when the summed indices are already adjacent and identically ordered at the
    matching end of both operands, in any of the four transpose combinations
    (`blas.py:100-114`);
  - `'GEMV/EINSUM'` when one operand is fully contracted but would need a transpose
    (`blas.py:116-118`);
  - `'TDOT'` otherwise: a general tensordot that needs a transpose (`blas.py:120-122`).
  This classifier is a compact, dependency-free answer to "does this pairwise contraction
  need a permuted copy before GEMM?".
- `_core_contract` (`contract.py:634-714`) executes the list. A step labelled without
  `EINSUM` (or any BLAS-able step when the backend has no einsum) is done as
  `backend.tensordot(x, y, axes)` followed by a `transpose` to the requested output order;
  everything else calls `backend.einsum` (`contract.py:668-705`). opt_einsum itself never
  calls BLAS: "using BLAS" means delegating to the backend's `tensordot`. For NumPy that
  is transpose + reshape + `dot`; for CuPy it is `cupy.tensordot`, i.e. the GEMM path of
  15.9 with its copies.
- Intermediates are dropped as soon as they are consumed (`contract.py:707-709`). The
  intermediate index order is chosen "to minimize transpositions" for the following
  tensordot (`contract.py:390-393`).
- `contract(..., optimize=True, memory_limit=None, backend='auto')`
  (`contract.py:503-512`); `optimize=False` is a single backend `einsum`
  (`contract.py:582-587`).
- Backend dispatch: `backend='auto'` infers the backend from the class of the first
  operand (`contract.py:610-631`) and imports `{backend}.tensordot/transpose/einsum` by
  name (`opt_einsum/opt_einsum/backends/dispatch.py:37-52, 74-80`). CuPy arrays therefore
  work directly. The dedicated CuPy module only converts NumPy inputs with
  `cupy.asarray`, runs the contraction and calls `.get()` on the result; its functions
  are excluded from test coverage because CI has no GPU
  (`opt_einsum/opt_einsum/backends/cupy.py:9-36`).
- `contract_expression(subscripts, *shapes, constants=None, use_blas=True, optimize=True, memory_limit=None)`
  builds a reusable `ContractExpression` with the path fixed for given shapes, optional
  constant operands pre-contracted once per backend and, for GPU backends, kept on the
  device (`contract.py:958-1045, 743-807`).
- `shared_intermediates(cache=None)` is a context manager that memoizes `tensordot`,
  `einsum`, `transpose` and backend conversions by operand identity, so several
  `contract` calls sharing sub-expressions compute them once; cached intermediates stay
  alive until the context exits (`opt_einsum/opt_einsum/sharing.py:56-84, 101-219`). On a
  6 GB card that retention is a liability unless the cache is managed explicitly.
- GPU4PySCF can already be switched to opt_einsum as its contraction engine through the
  environment variable `CONTRACT_ENGINE=opt_einsum`
  (`gpu4pyscf/gpu4pyscf/lib/cutensor.py:140-147`).

### 16.3 TBLIS

What is vendored: TBLIS 2.0 (`tblis/tblis-version`), default branch, single visible
commit dated 2025-11-21 (shallow clone; `vendor/MANIFEST.json` gives commit `eb719e7`).
The README is three lines and points to a wiki under the `MatthewsResearchGroup`
organization (`tblis/README.md:1-5`).

Core idea, as implemented

- A binary contraction `C[idx_C] = alpha * A[idx_A] * B[idx_B] + beta * C` is analysed
  into index groups: AB (summed), AC and BC (kept), ABC (present in all three, a
  batch/Hadamard group) (`tblis/tblis/frame/3t/mult.cxx:79-103, 120-123`). Repeated
  labels within one tensor are reduced to diagonals first (`mult.cxx:37-53`).
- In the default implementation (`impl = BLIS_BASED`,
  `tblis/tblis/frame/3t/dense/mult.cxx:38`), the tensors are never permuted or reshaped.
  For each value of the ABC group, `gemm_bsmtc_blis` wraps the three raw buffers in BLIS
  matrix objects of logical size m x k, k x n, m x n with m, n, k the products of the AC,
  BC, AB extents (`dense/mult.cxx:254-264`), and then replaces three pieces of the BLIS
  GEMM control tree: both packing routines and the macro-kernel
  (`dense/mult.cxx:327-333`), handing each the tensor's per-group lengths and strides
  (`bsmtc_params`, `dense/mult.cxx:304-325`;
  `tblis/tblis/frame/base/block_scatter.hpp:9-17`).
- The packing routine computes "scatter vectors" (the memory offset of every logical
  matrix row and column, derived from the tensor strides) and, where the strides are
  regular over a block, a block stride (`fill_block_scatter`,
  `block_scatter.hpp:19-30`; used in
  `tblis/tblis/frame/1m/packm/packm_blk_bsmtc.cxx:61-66, 81-104`). It gathers tensor
  elements straight into BLIS's contiguous, cache-sized packed panels. GEMM has to pack
  its operands anyway, so the index permutation is absorbed into work that already
  exists; the layout-aware variant keeps cache-line-sized blocks contiguous
  (`tblis/tblis/frame/base/block_scatter.cxx:11-31`).
- The macro-kernel runs the normal architecture-specific BLIS micro-kernel on the packed
  panels and scatters each small result tile into C through C's scatter vectors
  (`tblis/tblis/frame/3m/gemm/gemm_ker_bsmtc.cxx:72, 186-210, 249-259`).
- Index groups are sorted by stride before use to improve locality
  (`dense/mult.cxx:578-581`).
- For contrast, the same file contains the conventional approach as a selectable
  alternative, `mult_blas`: allocate three temporaries, permute A and B into them, call
  GEMM, permute the result back (`dense/mult.cxx:671-766`, temporaries at
  `dense/mult.cxx:713-721`); and a reference loop implementation (`mult_ref`,
  `dense/mult.cxx:769`). Dispatch is on a global `impl` variable
  (`dense/mult.cxx:941-951`).

Net effect: no transposed copies of A, B or C, so working memory beyond the operands is
only BLIS's packing buffers. That is exactly the property that matters when the host
tensor is already a large fraction of RAM (for example CCSD `ovvv`/`vvvv`-type
intermediates).

Constraints visible in this version

- All three tensors must have the same element type (`mult.cxx:34-35`).
- An index may not appear in only one tensor: `idx_A_only`, `idx_B_only`, `idx_C_only`
  are asserted empty (`mult.cxx:105-111`). Sums over a single operand and broadcasts must
  be done separately (for example with `tblis_tensor_reduce`/`tblis_tensor_add`).
- Supported types: float, double, complex float, complex double
  (`tblis/tblis/frame/base/basic_types.h:146-150`).

C API a Python wrapper would call

- `void tblis_tensor_mult(const tblis_comm* comm, const tblis_config* cntx, const tblis_tensor* A, const label_type* idx_A, const tblis_tensor* B, const label_type* idx_B, tblis_tensor* C, const label_type* idx_C)`
  (`tblis/tblis/frame/3t/mult.h:12-16`). `alpha` is carried as `A->scalar * B->scalar` and
  `beta` as `C->scalar` (`mult.cxx:128-129`).
- `tblis_tensor` is `{type, conj, scalar, data, ndim, len, stride}`
  (`basic_types.h:924-963`), initialized with
  `tblis_init_tensor_d(tblis_tensor* t, int ndim, len_type* len, double* data, stride_type* stride)`
  or the scaled form
  `tblis_init_tensor_scaled_d(tblis_tensor* t, double scalar, int ndim, len_type* len, double* data, stride_type* stride)`
  and the `_s/_c/_z` variants (`basic_types.h:965-995`); scalars with
  `tblis_init_scalar_d` and friends (`basic_types.h:916-922`).
- Strides are in elements and arbitrary, so any NumPy view (transposed, sliced,
  C or F order) can be passed without copying. `len_type` and `stride_type` default to
  `ptrdiff_t` and `label_type` to `char`; all three are build-time options
  (`tblis/CMakeLists.txt:76-80`; `tblis/tblis/tblis_config.h.in:33-37`), so a binding must
  match the build.
- Companion operations: `tblis_tensor_add`, `tblis_tensor_dot`, `tblis_tensor_scale`,
  `tblis_tensor_reduce`, `tblis_tensor_set` (`tblis/tblis/frame/1t/add.h:13`, `dot.h:13`,
  `scale.h:14`, `reduce.h:14`, `set.h:13`). The umbrella header also covers DPD
  (symmetry-blocked) and indexed tensors, which live in parallel directories
  (`tblis/tblis/tblis.h:4-13`; `tblis/tblis/frame/3t/dpd`, `indexed`, `indexed_dpd`).
- A C++ convenience layer `tblis::mult(comm, alpha, A, idx_A, B, idx_B, beta, C, idx_C)`
  wraps the same call (`mult.h:20-42`).

Threading

- Passing `comm = NULL` runs the operation on an internal thread team of
  `tblis_get_num_threads()` threads; passing `tblis_single` runs it on the calling thread
  (`tblis/tblis/frame/base/thread.h:7-8, 517-536`).
- `tblis_set_num_threads(unsigned)` / `tblis_get_num_threads()`; the initial value comes
  from `TBLIS_NUM_THREADS`, then `BLIS_NUM_THREADS`, then `OMP_NUM_THREADS`, else 1
  (`tblis/tblis/frame/base/thread.cxx:24-33, 159-169`).
- The thread budget is split between the batch (ABC) loop and the GEMM itself with
  `partition_2x2` (`dense/mult.cxx:623-627, 642-666`). Threads come from the bundled TCI
  library (`thread.h:4, 29-31`); the underlying BLIS is built with the `pthread`
  threading model by default (`tblis/CMakeLists.txt:74`). This thread pool is independent
  of the OpenMP/MKL/OpenBLAS pool that PySCF's `lib.num_threads` controls, so a runtime
  using both must set both to avoid oversubscribing a 4-core CPU.

Build and bindings

- No Python bindings are present in the clone: a search for `*.py`/`*.pyx` outside
  `tblis/tblis/external` finds none.
- The CMake build downloads BLIS at a pinned commit (`tblis/blis-git-tag`), runs BLIS's
  shell `configure` and a `make` program (`tblis/CMakeLists.txt:279, 353-366`), and
  compiles TBLIS as a BLIS plugin (`tblis/tblis/plugin/bli_plugin_tblis.cxx`). A native
  MSVC build on Windows is therefore unlikely to work out of the box; an MSYS2/MinGW or
  WSL environment would be needed (inference from the build scripts, uncertain).
- A compatibility switch for the 1.x interface exists and is off by default
  (`ENABLE_COMPAT`, `tblis/CMakeLists.txt:65-66`).

Is `pyscf-tblis` still maintained? What the vendored sources do and do not show

- Determinable:
  - PySCF's einsum now looks for a package called `pytblis` first and only then for
    `pyscf.tblis_einsum` (the module that `pyscf-tblis` installs); with neither, it uses
    its own NumPy/BLAS path (`pyscf/pyscf/lib/numpy_helper.py:34-51`). The backend can be
    forced with the config key `lib_einsum_backend` (`numpy_helper.py:35`).
  - With `pytblis`, both pairwise `contract` and whole `einsum` calls are forwarded
    (`numpy_helper.py:157-164, 349-352`). With `pyscf-tblis`, only real double
    contractions are forwarded, with the comment "tblis is slow for complex type"
    (`numpy_helper.py:166-168`). Operands smaller than `EINSUM_MAX_SIZE` (500 elements by
    default) always use NumPy (`numpy_helper.py:32, 152-154`).
  - The changelog entry "Configurable einsum backend, supporting pytblis, tlibs-einsum
    and tensordot" is under PySCF 2.12.0, dated 2026-01-20 (`pyscf/CHANGELOG:224, 239`).
    TBLIS support was moved out of the core package in PySCF 2.0.0
    (`pyscf/CHANGELOG:699, 714-719`).
  - `pyscf-tblis` is still an installable extra, listed among extras not installed by
    `all`; two neighbours in that list carry a `# broken` comment and it does not
    (`pyscf/pyproject.toml:68-72`).
  - The new high-order coupled-cluster code prefers `pytblis` explicitly
    (`pyscf/pyscf/cc/rccsdt.py:47-73`).
- Not determinable from the vendored sources (do not guess):
  - the date of the last commit or release of `pyscf-tblis`, and whether it builds
    against TBLIS 2.0 as vendored here (the 2.0 C entry point takes an extra
    `tblis_config*` argument and 1.x compatibility is opt-in);
  - who maintains `pytblis`, which TBLIS version it bundles, and whether Windows wheels
    exist. Neither package is in the vendored tree.
- Reading: upstream PySCF has introduced a second, preferred binding. That suggests
  `pytblis` is the forward path and `pyscf-tblis` is kept for compatibility, but this is
  an inference (uncertain). For this project the safe design is to call
  `pyscf.lib.einsum` / `lib.numpy_helper.contract` and let PySCF pick the backend, and to
  detect which one is active via `pyscf.lib.numpy_helper.EINSUM_BACKEND`
  (`numpy_helper.py:35-51`) rather than binding to either package directly.

---

## C17. cuda-samples (and a note on CUTLASS)

Layout of this clone: the former top-level `Samples/` directory is now `cpp/`, and there
is a new `python/` tree of CUDA Python (`cuda.core`) samples
(`cuda-samples/CHANGELOG.md:45-47`). Documentation that points at `Samples/...` paths is
stale. All directories below were checked to exist.

### 17.1 Streams, events, overlap of copy and compute

| Sample | One line | Evidence |
|---|---|---|
| `cuda-samples/cpp/0_Introduction/simpleStreams` | 64 MB array processed once on one stream and once split over 4 non-blocking streams, to show H2D + kernel + D2H overlap; states that pinned host memory is required for `cudaMemcpyAsync` to be truly asynchronous | `README.md:5-14`; `simpleStreams.cu:114, 132, 147, 202-203` |
| `cuda-samples/cpp/0_Introduction/simpleMultiCopy` | round-robin over streams so that upload of frame n+1, kernel on frame n and download of frame n-1 overlap; events mark cycle completion | `README.md:5`; `simpleMultiCopy.cu:173-183, 320-330` |
| `cuda-samples/cpp/0_Introduction/asyncAPI` | CPU keeps working and polls `cudaEventQuery` while an async copy + kernel + copy runs; events used for GPU timing | `README.md:5`; `asyncAPI.cu:85, 112-123` |
| `cuda-samples/cpp/0_Introduction/simpleCallback` | CPU pre-process -> GPU -> CPU post-process pipeline ordered by one stream, using `cudaLaunchHostFunc` (replacement for the deprecated `cudaStreamAddCallback`) and `std::thread` | `README.md:5-10`; `simpleCallback.cu:43-52`; `CHANGELOG.md:17` |
| `cuda-samples/cpp/3_CUDA_Features/StreamPriorities` | basic use of stream priorities | `README.md:5` |
| `cuda-samples/python/2_CoreConcepts/streamingCopyComputeOverlap` | the same copy/compute overlap idea in Python with `cuda.core` streams, `PinnedMemoryResource` and `Buffer.copy_to()` | `README.md:5-9`; `streamingCopyComputeOverlap.py:34-36, 123-125` |

### 17.2 Pinned versus pageable, zero-copy, unified memory

| Sample | One line | Evidence |
|---|---|---|
| `cuda-samples/cpp/6_Performance/UnifiedMemoryPerf` | the direct comparison: one matrix-multiply workload timed with pageable, page-locked (sync and async), zero-copy and unified memory with and without prefetch/advise hints | `README.md:5`; `matrixMultiplyPerf.cu:305-347, 397-411` |
| `cuda-samples/cpp/0_Introduction/UnifiedMemoryStreams` | OpenMP host threads, CUDA streams and `cudaMallocManaged` together on one GPU, calling `cublasDgemv` on managed buffers | `README.md:5-9`; `UnifiedMemoryStreams.cu:82-84, 183` |
| `cuda-samples/cpp/0_Introduction/vectorAdd` | minimal unified-memory example (`cudaMallocManaged`, no explicit copies) | `README.md:5`; `CHANGELOG.md:21` |
| `cuda-samples/cpp/0_Introduction/simpleZeroCopy` | kernels read and write mapped pinned host memory directly (`cudaHostAllocMapped`, `cudaHostGetDevicePointer`) | `README.md:5`; `simpleZeroCopy.cu:179, 197-198` |
| `cuda-samples/python/2_CoreConcepts/simpleZeroCopy` | the same in Python via `cuda.bindings.runtime` | `README.md:5` |
| `cuda-samples/python/1_GettingStarted/blurImageUnifiedMemory` | managed memory from Python with `cuda.core.ManagedMemoryResource`; its README recommends pinned + device resources for performance-critical work | `README.md:5, 11, 38` |
| `cuda-samples/python/2_CoreConcepts/memoryResources` | the `cuda.core` memory-resource/buffer model side by side (device, pinned, etc.), with DLPack views as NumPy/CuPy arrays | `README.md:5-9` |
| `cuda-samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocation` | `cudaMallocAsync` / `cudaFreeAsync` and the `cudaMemPool*` API | `README.md:5`; `streamOrderedAllocation.cu:30-33, 75-77` |

### 17.3 CUDA Graphs

| Sample | One line | Evidence |
|---|---|---|
| `cuda-samples/cpp/3_CUDA_Features/simpleCudaGraphs` | the same two-kernel reduction built two ways, explicitly with `cudaGraphAddNode` and by stream capture, then launched repeatedly on fresh input | `README.md:5-7`; `simpleCudaGraphs_capture.cu:65, 89, 103`; `simpleCudaGraphs_explicit.cu:29` |
| `cuda-samples/cpp/3_CUDA_Features/jacobiCudaGraphs` | updating an instantiated graph between iterations with `cudaGraphExecKernelNodeSetParams` and `cudaGraphExecUpdate` | `README.md:5`; `jacobi.cu:245, 309-311` |
| `cuda-samples/cpp/3_CUDA_Features/graphMemoryNodes` | allocation and free nodes inside graphs, via both the graph API and capture | `README.md:5` |
| `cuda-samples/cpp/3_CUDA_Features/graphMemoryFootprint` | how graph memory nodes reuse virtual addresses and physical memory | `README.md:5` |
| `cuda-samples/cpp/3_CUDA_Features/graphConditionalNodes` | conditional (if/while) graph nodes | `README.md:5` |
| `cuda-samples/cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs` | cuBLAS and cuSPARSE library calls captured into a graph and replayed; the closest sample to "an SCF/CC iteration body as a graph" | `README.md:5` |
| `cuda-samples/cpp/6_Performance/cudaGraphsPerfScaling` | measures graph API overhead against graph size | `README.md:5` |
| `cuda-samples/python/2_CoreConcepts/cudaGraphs` | a three-stage kernel pipeline captured and replayed from Python with `cuda.core` | `README.md:5-9` |

Note for the CuPy route: CuPy exposes capture/launch only, not node update (15.8), so
the `jacobiCudaGraphs` technique is not reachable through CuPy's `Graph` class.

### 17.4 Multi-GPU, host threading

- `cuda-samples/cpp/0_Introduction/simpleMultiGPU`: one stream per GPU, per-device
  H2D -> kernel -> D2H pipelines in parallel (`README.md:5-8`).
- `cuda-samples/cpp/0_Introduction/simpleP2P`: peer-to-peer copies and unified virtual
  addressing between GPUs (`README.md:5`).
- `cuda-samples/cpp/0_Introduction/cudaOpenMP`: OpenMP host threads driving multiple
  GPUs (`README.md:5`).
- `cuda-samples/python/4_DistributedComputing/multiGPUGradientAverage`: MPI + `cuda.core`
  with host staging (`README.md:5`).

Not relevant to a single-GPU consumer target beyond the threading pattern.

### 17.5 GEMM, tensor cores, eigenvalues

- The cuBLAS and cuSOLVER samples are no longer in this repository. The changelog for
  CUDA 13.4 records the removal of 26 math-library samples, naming `simpleCUBLAS`,
  `simpleCUBLAS_LU`, `simpleCUBLASXT`, `matrixMulCUBLAS`, `batchCUBLAS`,
  `cuSolverDn_LinearSolver`, `cuSolverRf` and the `cuSolverSp_*` samples, and says they
  are maintained in the separate CUDALibrarySamples repository
  (`cuda-samples/CHANGELOG.md:27`). That repository is not vendored, so there is no
  in-tree sample for cuBLAS GEMM batching or cuSOLVER dense eigensolvers to point at.
- What remains:
  - `cuda-samples/cpp/3_CUDA_Features/tf32TensorCoreGemm`: hand-written TF32 GEMM with
    the WMMA API on Ampere (`README.md:5`; `tf32TensorCoreGemm.cu:28, 40`).
  - `cuda-samples/cpp/3_CUDA_Features/dmmaTensorCoreGemm`: double-precision tensor-core
    GEMM with the double-precision WMMA API on Ampere (`README.md:5`). Whether an
    RTX 3050 executes this path with any benefit is not determinable from the sample
    (uncertain; treat FP64 on the target GPU as slow until measured).
  - `cuda-samples/cpp/3_CUDA_Features/cudaTensorCoreGemm` (FP16 WMMA, `README.md:5-7`),
    and siblings `bf16TensorCoreGemm`, `immaTensorCoreGemm`.
  - `cuda-samples/cpp/3_CUDA_Features/globalToShmemAsyncCopy`: matrix multiply using
    async global-to-shared-memory copies (`README.md:5`).
  - `cuda-samples/cpp/0_Introduction/matrixMul`: didactic hand-written SGEMM. Its README
    mentions cuBLAS (`README.md:5`) but the source file contains no `cublas` call
    (searched).
  - `cuda-samples/cpp/2_Concepts_and_Techniques/eigenvalues`: bisection for all
    eigenvalues of a symmetric *tridiagonal* matrix (`README.md:5`). Not a dense
    eigensolver and not cuSOLVER.
  - `cuda-samples/cpp/6_Performance/transpose`: tuned matrix transpose kernels
    (`README.md:5`), relevant background for why TTGT-style permutation is expensive.
  - `cuda-samples/python/1_GettingStarted/numpyVsCupy`: NumPy versus CuPy matrix-product
    timing (`README.md:5`).

### 17.6 CUTLASS

- This clone is CUTLASS 4.9.0, dated December 2026: a header-only collection of CUDA C++
  templates for GEMM and related kernels, with mixed-precision and tensor-core support
  for FP64, FP32, TF32, FP16, BF16 and narrower types (`cutlass/README.md:4-8, 17-26`).
- From version 4 it also ships Python DSLs ("CuTe DSL") for writing such kernels in
  Python (`cutlass/README.md:28`; `cutlass/python/CuTeDSL`), plus the older
  `cutlass_cppgen` Python interface that generates, compiles and runs C++ kernels and
  `cutlass_library` for enumerating kernels (`cutlass/python/README.md:7-8`).
- Examples directly relevant to mixed-precision design:
  - `cutlass/examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm`: emulates FP32 GEMM
    accuracy on TF32 tensor cores by splitting each operand into a "big" and a "small"
    TF32 part and summing three products, discarding small x small
    (`27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu:32-61`). This is the same technique
    cuTENSOR exposes as `COMPUTE_DESC_3xTF32` (15.11).
  - `cutlass/examples/18_ampere_fp64_tensorop_affine2_gemm`: FP64 tensor-core GEMM on
    Ampere (`ampere_fp64_tensorop_affine2_gemm.cu:47, 73-77`).
  - `cutlass/examples/31_basic_syrk`, `05_batched_gemm`, `06_splitK_gemm`,
    `47_ampere_gemm_universal_streamk` (directory names only; not read in depth).
- Reusability from a Python/CuPy library, honestly: essentially none as a dependency.
  The C++ templates need an ahead-of-time or NVRTC C++17 build per kernel configuration,
  and nothing here beats cuBLAS/cuTENSOR for the plain dense FP32/FP64 GEMMs this project
  needs. The realistic use is as a design reference (the 3xTF32 split, split-K and
  stream-K scheduling, epilogue fusion). The Python DSLs target Ampere/Hopper/Blackwell
  tensor-core kernels and are described as a public beta (`cutlass/README.md:28, 40`);
  their fitness for an RTX 3050 on Windows was not examined (uncertain).

---

## Summary of points that could not be determined

- Whether CuPy 13.4.1 (the version GPU4PySCF pins) matches the 14.3-dev behaviour
  described here in three areas: pool internals, N-D `matmul` dispatch, and the scope of
  `CUPY_TF32`.
- Whether managed-memory oversubscription is available on the target OS/driver
  (`cudaDevAttrConcurrentManagedAccess`).
- How `cudaMemcpyAsync` behaves for pageable host memory (driver-side staging) and hence
  how "asynchronous" `ndarray.set` is for non-pinned sources.
- Whether cuBLAS/cuTENSOR calls issued through CuPy can be captured in a `cupy.cuda.Graph`.
- Whether cuTENSOR's `COMPUTE_DESC_TF32` / `COMPUTE_DESC_3xTF32` is honoured for all
  contraction algorithms, and its accuracy.
- Maintenance status, TBLIS-2.0 compatibility and Windows availability of `pyscf-tblis`
  and `pytblis` (neither repository is vendored).
- Whether double-precision tensor-core GEMM (`dmmaTensorCoreGemm`, CUTLASS example 18) is
  usable on an RTX 3050.
