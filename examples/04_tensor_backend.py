"""The tensor backend on its own: one call, placement decided per operation.

    python examples/04_tensor_backend.py

Every operation is run twice: the first GPU call of a kind also loads the CUDA library behind
it (cuBLAS, cuTENSOR, cuSOLVER), which takes seconds and happens once per process.
"""
import time

import numpy as np

import hyperqc

rng = np.random.default_rng(0)
be = hyperqc.get_backend()            # device="auto": the scheduling dispatcher

# A DF-style contraction: (ia|jb) = sum_P B[i,a,P] B[j,b,P]
nocc, nvir, naux = 24, 160, 600
b = rng.standard_normal((nocc, nvir, naux))
print(f"einsum 'iaP,jbP->iajb' with B of shape {b.shape}")
for device in ("cpu", "cuda", "auto"):
    times = []
    try:
        for _ in range(2):
            t0 = time.perf_counter()
            g = be.einsum("iaP,jbP->iajb", b, b, device=device, partition="auto",
                          memory="auto", precision="float64")
            times.append(time.perf_counter() - t0)
    except RuntimeError as exc:       # device="cuda" without a usable GPU
        print(f"  {device:5s}: {exc}")
        continue
    part = be.last_partition
    split = f"split: {part.cpu_jobs} CPU + {part.gpu_jobs} GPU blocks" if part else "one device"
    print(f"  {device:5s}: first {times[0]:6.3f} s, second {times[1]:6.3f} s   "
          f"checksum {float(np.abs(g).sum()):.6e}   {split}")

# Dense linear algebra goes to the device the calibration says is faster for this size.
a = rng.standard_normal((1500, 1500))
h = a + a.T
for attempt in ("first", "second"):
    t0 = time.perf_counter()
    w, v = be.eigh(h)
    print(f"eigh(1500), {attempt}: {time.perf_counter() - t0:.3f} s   lowest eigenvalue {w[0]:.6f}")

print()
print(hyperqc.performance_report())
