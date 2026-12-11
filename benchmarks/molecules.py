"""Benchmark molecules with explicit provenance.

Two kinds of geometries are used:

* **Generated** here from textbook bond lengths/angles (idealised, *not*
  optimised).  They are facts, not copyrightable data, and they are exactly
  reproducible.  Timings do not depend on the last 0.01 A of a bond length;
  for chemistry (reaction energies etc.) optimised structures must be used.
* **GPU4PySCF benchmark set** (``geometries/gpu4pyscf/*.xyz``), copied from
  https://github.com/pyscf/gpu4pyscf ``benchmarks/molecules`` (Apache-2.0),
  which makes timings directly comparable with the published GPU4PySCF
  benchmark tables.  See ``geometries/gpu4pyscf/NOTICE``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable

HERE = os.path.dirname(os.path.abspath(__file__))
GEOM = os.path.join(HERE, "geometries")

CC_AROMATIC = 1.397   # Angstrom, benzene r(C-C)
CH_AROMATIC = 1.084   # Angstrom, benzene r(C-H)
CC_SP3 = 1.53
CH_SP3 = 1.09


@dataclass(frozen=True)
class System:
    name: str
    atoms: str            # PySCF atom string (Angstrom)
    charge: int = 0
    spin: int = 0         # 2S
    source: str = "generated (idealised geometry)"
    description: str = ""


def _fmt(atoms: list[tuple[str, float, float, float]]) -> str:
    return "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, x, y, z in atoms)


def _from_xyz(relpath: str) -> str:
    with open(os.path.join(GEOM, relpath), encoding="utf-8") as fh:
        lines = fh.read().strip().splitlines()
    return "\n".join(line.strip() for line in lines[2:] if line.strip())


def water() -> str:
    # r(OH) = 0.9572 A, HOH = 104.52 deg (experimental equilibrium structure)
    r, th = 0.9572, math.radians(104.52 / 2)
    return _fmt([("O", 0, 0, 0), ("H", 0, r * math.sin(th), r * math.cos(th)),
                 ("H", 0, -r * math.sin(th), r * math.cos(th))])


def _polycyclic(centres: list[tuple[float, float]]) -> str:
    """Planar fused-benzenoid hydrocarbon from hexagon centres (flat-top
    hexagons of edge CC_AROMATIC); hydrogens on every 2-coordinate carbon."""
    a = CC_AROMATIC
    carbons: list[tuple[float, float]] = []
    for cx, cy in centres:
        for k in range(6):
            ang = math.radians(60 * k + 30)
            p = (cx + a * math.cos(ang), cy + a * math.sin(ang))
            if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.1 for q in carbons):
                carbons.append(p)
    atoms: list[tuple[str, float, float, float]] = [("C", x, y, 0.0) for x, y in carbons]
    for x, y in carbons:
        nbrs = [(qx, qy) for qx, qy in carbons
                if 0.1 < math.hypot(x - qx, y - qy) < 1.2 * a]
        if len(nbrs) == 2:
            dx = 2 * x - nbrs[0][0] - nbrs[1][0]
            dy = 2 * y - nbrs[0][1] - nbrs[1][1]
            n = math.hypot(dx, dy)
            atoms.append(("H", x + CH_AROMATIC * dx / n, y + CH_AROMATIC * dy / n, 0.0))
    return _fmt(atoms)


def acene(n_rings: int) -> str:
    """Linear acene: benzene (1), naphthalene (2), anthracene (3), tetracene (4)..."""
    w = math.sqrt(3.0) * CC_AROMATIC            # distance between fused ring centres
    return _polycyclic([(i * w, 0.0) for i in range(n_rings)])


def coronene() -> str:
    w = math.sqrt(3.0) * CC_AROMATIC
    centres = [(0.0, 0.0)] + [(w * math.cos(math.radians(60 * k)), w * math.sin(math.radians(60 * k)))
                              for k in range(6)]
    return _polycyclic(centres)


def alkane(n_carbons: int) -> str:
    """All-trans n-alkane C_n H_{2n+2} with tetrahedral angles."""
    half = math.radians(109.47 / 2)
    dx, dz = CC_SP3 * math.sin(half), CC_SP3 * math.cos(half)
    cs = [(i * dx, 0.0, dz if i % 2 else 0.0) for i in range(n_carbons)]
    atoms: list[tuple[str, float, float, float]] = [("C", *c) for c in cs]
    hy, hz = CH_SP3 * math.sin(half), CH_SP3 * math.cos(half)
    for i, (x, y, z) in enumerate(cs):
        sgn = 1.0 if i % 2 else -1.0            # CH2 hydrogens point away from the chain
        atoms.append(("H", x, hy, z + sgn * hz))
        atoms.append(("H", x, -hy, z + sgn * hz))
    # terminal hydrogens: continue the zig-zag at both ends
    x0, _, z0 = cs[0]
    atoms.append(("H", x0 - CH_SP3 * math.sin(half), 0.0, z0 + CH_SP3 * math.cos(half)))
    xn, _, zn = cs[-1]
    sgn = -1.0 if (n_carbons - 1) % 2 else 1.0
    atoms.append(("H", xn + CH_SP3 * math.sin(half), 0.0, zn + sgn * CH_SP3 * math.cos(half)))
    return _fmt(atoms)


_G4 = "GPU4PySCF benchmark set (github.com/pyscf/gpu4pyscf, benchmarks/molecules; Apache-2.0)"

_REGISTRY: dict[str, Callable[[], System]] = {
    "water": lambda: System("water", water(), description="H2O, experimental r_e structure"),
    "benzene": lambda: System("benzene", acene(1), description="C6H6, D6h idealised"),
    "naphthalene": lambda: System("naphthalene", acene(2), description="C10H8 idealised"),
    "anthracene": lambda: System("anthracene", acene(3), description="C14H10 idealised"),
    "tetracene": lambda: System("tetracene", acene(4), description="C18H12 idealised"),
    "coronene": lambda: System("coronene", coronene(), description="C24H12 idealised"),
    "oh_radical": lambda: System("oh_radical", "O 0 0 0\nH 0 0 0.9697", spin=1,
                                 description="OH radical (doublet), r_e = 0.9697 A"),
    "o2_triplet": lambda: System("o2_triplet", "O 0 0 0\nO 0 0 1.2075", spin=2,
                                 description="O2 triplet ground state, r_e = 1.2075 A"),
    "ch2_triplet": lambda: System("ch2_triplet", "C 0 0 0\nH 0 0.9886 0.4275\nH 0 -0.9886 0.4275",
                                  spin=2, description="CH2 triplet, r = 1.077 A, 133.9 deg"),
    "vitamin_c": lambda: System("vitamin_c", _from_xyz("gpu4pyscf/020_Vitamin_C.xyz"),
                                source=_G4, description="C6H8O6"),
    "bisphenol_a": lambda: System("bisphenol_a", _from_xyz("gpu4pyscf/033_Bisphenol_A.xyz"),
                                  source=_G4, description="C15H16O2"),
    "mg_porphin": lambda: System("mg_porphin", _from_xyz("gpu4pyscf/037_Mg_Porphin.xyz"),
                                 source=_G4, description="MgC20H12N4 (metal complex)"),
}
# The GPU4PySCF file index is a cut-off radius label, not a molecule count
# (water_003.xyz holds 5 molecules, water_010.xyz 139); systems are registered
# under the number of molecules they actually contain.
_WATER_FILES = {5: 3, 10: 4, 32: 6, 76: 8, 139: 10}
for _n, _idx in _WATER_FILES.items():
    _REGISTRY[f"water{_n}"] = (lambda n=_n, idx=_idx: System(
        f"water{n}", _from_xyz(f"gpu4pyscf/water_{idx:03d}.xyz"), source=_G4,
        description=f"(H2O){n} cluster"))
for _n in (4, 8, 12, 16, 20):
    _REGISTRY[f"alkane{_n}"] = (lambda n=_n: System(
        f"alkane{n}", alkane(n), description=f"all-trans C{n}H{2 * n + 2}"))


def names() -> list[str]:
    return sorted(_REGISTRY)


def get(name: str) -> System:
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise KeyError(f"unknown benchmark system {name!r}; available: {', '.join(names())}") from None


def build(name: str, basis: str, verbose: int = 0, **kw):
    """Return a built ``pyscf.gto.Mole`` for a registered system."""
    from pyscf import gto

    s = get(name)
    return gto.M(atom=s.atoms, basis=basis, charge=s.charge, spin=s.spin, verbose=verbose, **kw)


if __name__ == "__main__":
    from pyscf import gto

    for nm in names():
        s = get(nm)
        mol = gto.M(atom=s.atoms, basis="sto-3g", charge=s.charge, spin=s.spin, verbose=0)
        print(f"{nm:14s} natm={mol.natm:3d} nelec={mol.nelectron:4d}  {s.description}")
