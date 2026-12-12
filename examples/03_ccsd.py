"""Closed-shell DF-CCSD(T): the particle-particle ladder, the (ov|vv) terms and one of the two
(vo|ov) chains of an iteration run on the GPU while the CPU evaluates the rest of it.

    python examples/03_ccsd.py

On a machine without a usable GPU, or for a molecule too small to gain, the calculation runs
on PySCF and says so.
"""
import time

from pyscf import cc, gto, scf

import hyperqc
from _molecules import BENZENE

mol = gto.M(atom=BENZENE, basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis="cc-pvdz-jkfit").run()
print(f"benzene / cc-pVDZ: {mol.nao} basis functions, E(HF) = {mf.e_tot:.10f}")

t0 = time.perf_counter()
ref = cc.CCSD(mf, frozen=6)
ref.kernel()
t_ref = time.perf_counter() - t0
print(f"PySCF            E_corr = {ref.e_corr:.10f}   {t_ref:6.1f} s")

for precision in ("strict", "balanced"):
    t0 = time.perf_counter()
    mycc = hyperqc.accelerate(cc.CCSD(mf, frozen=6), precision=precision)
    mycc.kernel()
    dt = time.perf_counter() - t0
    print(f"HyperQC {precision:8s} E_corr = {mycc.e_corr:.10f}   {dt:6.1f} s   "
          f"difference {mycc.e_corr - ref.e_corr:+.1e} Eh")
    info = mycc.hyperqc_info
    print(f"   route: {info.get('route')}  {info.get('reason', '')}")
    ladder = info.get("ladder")
    if ladder:
        print(f"   ladder: {ladder['calls']} calls, {ladder['fp64_device']} float64 on the GPU, "
              f"{ladder['fp32']} float32, {ladder['references']} float64 references, "
              f"{ladder['seconds']:.1f} s on the GPU worker")
    terms = info.get("terms")
    if terms and terms["device"] == "cuda":
        print(f"   other GPU terms: {terms['calls']} calls, {terms['seconds']:.1f} s on the GPU worker")
    elif terms:
        print(f"   other terms: PySCF's update_amps ({terms['reason']})")

# (T) is PySCF's implementation, on the HyperQC amplitudes.
t0 = time.perf_counter()
et = mycc.ccsd_t()
print(f"(T) = {et:.10f}   {time.perf_counter() - t0:.1f} s   (PySCF, CPU)")
