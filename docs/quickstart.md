# Quick start

`hyperqc.accelerate()` takes a PySCF method object and returns an object of the same kind that
runs faster where HyperQC has something to offer. Attributes, return values and follow-up
calculations are PySCF's.

## DF-MP2

```python
from pyscf import gto, scf
from pyscf.mp import dfmp2
import hyperqc

mol = gto.M(atom="benzene.xyz", basis="cc-pvtz")
mf = scf.RHF(mol).density_fit().run()

pt = hyperqc.accelerate(dfmp2.DFMP2(mf, frozen=6))   # device="auto", precision="strict"
pt.kernel(with_t2=False)
print(pt.e_corr, pt.e_corr_ss, pt.e_corr_os)
print(pt.hyperqc_info)             # what ran where
print(hyperqc.performance_report())
```

## CCSD

```python
from pyscf import cc

mycc = hyperqc.accelerate(cc.CCSD(mf, frozen=6))     # DF-CCSD here, because mf is density-fitted
mycc.kernel()
et = mycc.ccsd_t()                                   # PySCF's (T), unchanged
print(mycc.hyperqc_info["ladder"])                   # the particle-particle ladder on the GPU
print(mycc.hyperqc_info["terms"])                    # the other GPU terms, or why PySCF ran them
```

## SCF

```python
mf = hyperqc.accelerate(scf.RHF(mol).density_fit())
mf.kernel()
print(mf.hyperqc_info)             # {"engine": "gpu4pyscf" or "pyscf", "reason": ...}
```

Above a measured size the calculation runs on GPU4PySCF (if installed) and the results are
copied back into the PySCF object; below it, PySCF runs with a corrected thread configuration.

## Choosing device and precision

```python
hyperqc.accelerate(obj, device="auto")     # measured cost model decides (default)
hyperqc.accelerate(obj, device="cpu")      # never touch the GPU
hyperqc.accelerate(obj, device="cuda")     # GPU kernels; raises if there is no usable GPU
hyperqc.accelerate(obj, device="hybrid")   # CPU and GPU share the work

hyperqc.accelerate(obj, precision="strict")             # float64 everywhere (default)
hyperqc.accelerate(obj, precision="balanced")           # float32 bulk GEMMs, verified, auto-revert
hyperqc.accelerate(obj, precision="experimental_fast")  # float32, error measured but not controlled
```

Global defaults and resource limits:

```python
hyperqc.configure(
    cpu_threads="auto", gpu_devices="auto",
    ram_limit_gb="auto", vram_limit_gb="auto",
    adaptive_scheduling=True, async_transfers=True,
    mixed_precision=False,        # True is shorthand for precision="balanced"
    out_of_core=True, profiling=True,
)
```

`hyperqc.config_context(...)` applies settings to a `with` block.

## When a method is not accelerated

```python
>>> hyperqc.accelerate(cc.UCCSD(umf))
HyperQCFallbackWarning: HyperQC: pyscf.cc.uccsd.UCCSD runs on stock PySCF (compatibility status: cpu_fallback ...)
```

The object is returned unchanged and works as before. `hyperqc.compatibility_matrix()` (or
`hyperqc compatibility`, or `COMPATIBILITY.md`) lists the status of every method.
`hyperqc.configure(warn_on_fallback=False)` silences the warning.

## The tensor backend

```python
be = hyperqc.get_backend()                       # scheduling dispatcher
c = be.einsum("iaP,jbP->iajb", b1, b2, device="auto", partition="auto",
              memory="auto", precision="float64")
w, v = be.eigh(h)
```

`partition="auto"` splits a large contraction across CPU and GPU when the calibration predicts
a gain; `memory="auto"` tiles GPU work to the VRAM budget and falls back to the CPU when even a
tile does not fit.

## Command line

```
hyperqc doctor          environment check
hyperqc hardware        hardware profile (--json, --write DIR)
hyperqc calibrate       measure device rates (--full, --write DIR)
hyperqc validate        compare with PySCF on small molecules
hyperqc benchmark       quick DF-MP2 comparison in this process
hyperqc report DIR      build Markdown/CSV/JSON/PNG reports from benchmark records
                        (source checkout only: benchmarks/report.py is not installed)
hyperqc compatibility   method status table (--json, --write)
```
