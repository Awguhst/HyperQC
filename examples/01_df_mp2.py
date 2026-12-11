"""DF-MP2 with HyperQC, compared with PySCF in the same script.

    python examples/01_df_mp2.py

Prints both correlation energies, their difference, the wall times and what HyperQC ran where.
"""
import time

from pyscf import df, gto, scf
from pyscf.mp import dfmp2

import hyperqc
from _molecules import BENZENE

mol = gto.M(atom=BENZENE, basis="cc-pvtz", verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis="cc-pvtz-jkfit").run()
print(f"benzene / cc-pVTZ: {mol.nao} basis functions, E(HF) = {mf.e_tot:.10f}")


def make():
    """A fresh PySCF DF-MP2 object with its own RI fitting basis."""
    pt = dfmp2.DFMP2(mf, frozen=6)
    pt.with_df = df.DF(mol, auxbasis="cc-pvtz-ri")
    return pt


t0 = time.perf_counter()
ref = make()
ref.kernel(with_t2=False)
t_ref = time.perf_counter() - t0
print(f"PySCF             E_corr = {ref.e_corr:.12f}   {t_ref:6.2f} s")

# The first HyperQC call in a process detects the hardware and starts CUDA (a few seconds);
# it is shown separately so that the later timings are those of the calculation.
for label, precision in (("strict (first call)", "strict"), ("strict", "strict"),
                         ("balanced", "balanced")):
    hyperqc.reset_profile()
    t0 = time.perf_counter()
    pt = hyperqc.accelerate(make(), device="auto", precision=precision)
    pt.kernel(with_t2=False)
    t_hq = time.perf_counter() - t0
    pairs = pt.hyperqc_info.get("pairs", {})
    print(f"\nHyperQC, {label}")
    print(f"  E_corr = {pt.e_corr:.12f}   {t_hq:6.2f} s   "
          f"difference to PySCF {pt.e_corr - ref.e_corr:+.2e} Eh")
    print(f"  route: {pt.hyperqc_info.get('route')}; pair energies on {pairs.get('device')}; "
          f"GPU matrix products in {pairs.get('gpu_gemm_dtype')}")
    for note in pairs.get("notes") or []:
        print(f"  note: {note}")
    check = pairs.get("verification")
    if check:
        print(f"  float32 check: error bound {check.get('error_bound_total'):.2e} Eh, "
              f"tolerance {check.get('tolerance'):.2e} Eh, passed: {check.get('passed')}")

print()
print(hyperqc.performance_report())
