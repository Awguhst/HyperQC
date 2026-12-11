"""SCF through HyperQC: delegated to GPU4PySCF when the molecule is large enough to gain,
otherwise PySCF with a corrected thread configuration.

    python examples/02_scf.py
"""
import time

from pyscf import dft, gto, scf

import hyperqc
from _molecules import BENZENE, WATER

for name, atom, basis in (("water", WATER, "def2-svp"), ("benzene", BENZENE, "def2-tzvpp")):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    for label, make in (("DF-RHF", lambda: scf.RHF(mol).density_fit()),
                        ("DF-RKS/B3LYP", lambda: dft.RKS(mol, xc="b3lyp").density_fit())):
        t0 = time.perf_counter()
        mf = hyperqc.accelerate(make())
        mf.kernel()
        dt = time.perf_counter() - t0
        info = mf.hyperqc_info
        print(f"{name:8s} {basis:11s} {label:13s} nao={mol.nao:4d}  E = {mf.e_tot:.10f}  "
              f"{dt:6.2f} s  engine={info.get('engine')}")
        print(f"          reason: {info.get('reason')}")

# The result is an ordinary PySCF object: post-SCF methods and properties work as usual.
print("\ndipole moment of the last calculation (Debye):", mf.dip_moment(verbose=0))
