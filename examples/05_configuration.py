"""Resource limits, fallbacks and the compatibility matrix.

    python examples/05_configuration.py
"""
import warnings

from pyscf import cc, gto, scf

import hyperqc
from _molecules import WATER

# Limits are budgets, not hints: tiles and block sizes are derived from them.
hyperqc.configure(cpu_threads="auto", gpu_devices="auto", ram_limit_gb=4, vram_limit_gb=2,
                  adaptive_scheduling=True, async_transfers=True, mixed_precision=False,
                  out_of_core=True, profiling=True)
print(hyperqc.get_config())

# What HyperQC knows about this machine (probed on first use, never at import).
hw = hyperqc.hardware_profile()
print(f"\nCPU: {hw.cpu.model}  ({hw.cpu.physical_cores} cores)")
for gpu in hw.gpus:
    print(f"GPU: {gpu.name}  {gpu.memory_total_bytes / 2**30:.1f} GiB  "
          f"(usable through CUDA: {gpu.cuda_usable})")

# A method HyperQC does not accelerate is returned unchanged, with a warning.
mol = gto.M(atom=WATER, basis="cc-pvdz", spin=2, verbose=0)
umf = scf.UHF(mol).run()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ucc = hyperqc.accelerate(cc.UCCSD(umf))
print(f"\naccelerate(UCCSD) returned {type(ucc).__module__}.{type(ucc).__name__}")
for w in caught:
    print(f"  {w.category.__name__}: {w.message}")
ucc.kernel()
print(f"  E_corr(UCCSD, PySCF) = {ucc.e_corr:.10f}")

# The status of every method, as data.
print()
for entry in hyperqc.compatibility_matrix()["methods"]:
    print(f"  {entry['id']:22s} {entry['status']}")
