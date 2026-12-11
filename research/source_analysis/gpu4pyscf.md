# GPU4PySCF source analysis (A1–A9)

Scope: `vendor/repositories/gpu4pyscf` at commit `d8f6701` (2026-12-09), `__version__ = '1.9.1'` (`gpu4pyscf/__init__.py:15`). All paths are relative to `vendor/repositories/gpu4pyscf` unless prefixed with another repo name (`pyscf/...` means `vendor/repositories/pyscf/...`). Nothing was run or imported; every line number was read from the clone.

Version caveats that matter when reading line numbers:

- The wheel installed on the development machine is gpu4pyscf 1.9.3 with pyscf 2.15.1 and cupy 14.2 (reported by the lead, not checked here). Line numbers below are for the vendored 1.9.1 tree and may be shifted in 1.9.3.
- Upstream pins `cupy-cuda12x==13.4.1`, `cutensor-cu12==2.2.0`, `pyscf==2.14.0` for its own benchmarks (`requirements.txt:1-4`); `setup.py:225,250` only require `pyscf>=2.8.0` and `cupy>=13.0,!=13.4.0`. An environment with pyscf 2.15 / cupy 14 is outside the combination upstream tests nightly (`README.md` "recommended combinations").

Citation quality: citations with an explicit path were machine-checked for A5 and A7–A9 (each cited line was printed and compared with the claim; the handful that had drifted were corrected). Bare continuation citations of the form `:123` in A5 and A7 were spot-checked, not exhaustively checked, and may be off by a few lines. A1–A4 and A6 citations were read directly.

Corrections to the brief's "what I already know":

1. DF-MP2 bullet: confirmed, with refinements (see A7.3).
2. `df/df.py` bullet: **the `0.4*avail_mem` rule is not in this tree.** The actual policy is in `_cholesky_eri` (`gpu4pyscf/df/df.py:602-663`) and is described in A4.2: the CDERI stays on the GPU unless `cderi_npairs * naux > word_avail * 0.95 * num_devices`, where `word_avail` is driver-reported free memory in 8-byte words minus one integral batch (20 % of free memory). `0.4` appears only as the fraction used for the per-iteration K block size (`gpu4pyscf/df/df_jk.py:555`). The host-side prefetch double buffer in `DF.loop` is confirmed (`gpu4pyscf/df/df.py:256-293`).

---

## A1. `to_gpu()` / `to_cpu()` conversion and `_patch_pyscf.py`

### A1.1 CPU → GPU (the function lives in PySCF)

`pyscf.lib.to_gpu(method, out=None)` (`pyscf/pyscf/lib/misc.py:1616`). A PySCF class opts in with `to_gpu = lib.to_gpu` (e.g. `pyscf/pyscf/scf/hf.py:2631`, `pyscf/pyscf/dft/rks.py:644`, `pyscf/pyscf/df/df.py:335`); base classes raise `NotImplementedError` (`pyscf/pyscf/scf/hf.py:2515-2518`). Mechanics, in order:

1. A GPU object is returned unchanged: `if method.__module__.startswith('gpu4pyscf'): return method` (`pyscf/pyscf/lib/misc.py:1625-1626`).
2. `import gpu4pyscf` (prints install instructions and re-raises on `ImportError`, `:1628-1635`). **This import is what triggers all GPU4PySCF import-time side effects** (A1.4, A6.3).
3. Scanners are unwrapped (`:1638-1639`).
4. The target is found by name: `mod = import_module(method.__module__.replace('pyscf', 'gpu4pyscf'))` (`:1642`). If the module defines `from_cpu`, that is called (`:1643-1646`); otherwise `cls = getattr(mod, method.__class__.__name__)` (`:1650`), `cls.from_cpu(method)` if present (`:1652-1653`), else `out = method.view(cls)` (`:1655`).
5. Attribute transfer (`:1661-1675`):

```python
cls_keys = set.union(*[getattr(cls, '_keys', ()) for cls in out.__class__.__mro__[:-1]])
cpu_keys = set.union(*[getattr(cls, '_keys', ()) for cls in method.__class__.__mro__[:-1]])
discards = cpu_keys.difference(cls_keys)      # keys known only to the CPU class are dropped
...
for key, val in method.__dict__.items():
    if key in cls_keys and key not in _ATTRIBUTES_IN_NPARRAY:
        if isinstance(val, numpy.ndarray): val = cupy.asarray(val)
        elif hasattr(val, 'to_gpu'):       val = val.to_gpu()
    setattr(out, key, val)
```

   So: attributes named in the GPU class's `_keys` are converted (NumPy → CuPy, nested objects recursively); everything else in `__dict__` is copied by reference; `_ATTRIBUTES_IN_NPARRAY = {'kpt','kpts','_kpts','kpts_band','mesh','frozen'}` stay NumPy (`:1611`). `_scf` and `_numint` are converted additionally (`_ADDITIONAL_ATTRIBUTES`, `:1614`, `:1677-1680`).
6. `out.reset()` is called if it exists (`:1681-1685`). For SCF objects this clears the integral caches (`gpu4pyscf/scf/hf.py:1507-1514`); for `DF` it sets `_cderi = None` (`gpu4pyscf/df/df.py:351-363`).

Consequences worth knowing:

- **A CPU CDERI is never reused by the GPU object.** The formats differ (A4.2) and `reset()` drops it. `mf.density_fit().to_gpu()` rebuilds the three-centre integrals on the GPU at the first `get_jk`.
- DF objects convert in two stages: `obj = self.undo_df().to_gpu().density_fit(); return lib.to_gpu(self, obj)` (`pyscf/pyscf/df/df_jk.py:275-277`).
- **Unsupported methods:** there is no fallback. A missing module raises `ModuleNotFoundError` at step 4; a missing class raises `AttributeError` at `getattr` (inference from the code; not executed). Example: `pyscf.cc.CCSD(mf).to_gpu()` maps to the non-existent `gpu4pyscf.cc.ccsd` (A7.1).
- **Third-party subclasses:** the name rule keys on the substring `'pyscf'` in `__module__`. A class in `hyperqc.*` that inherits `to_gpu = lib.to_gpu` will not resolve to a GPU4PySCF class; it must override `to_gpu` itself (see `research/source_analysis/pyscf.md` §B14.4).
- On GPU objects `to_gpu` is the identity: `def to_gpu(method, device=None): return method` (`gpu4pyscf/lib/utils.py:113-114`), bound as e.g. `RHF.to_gpu = utils.to_gpu` (`gpu4pyscf/scf/hf.py:1604`). `device` is a property returning `'gpu'`/`'cpu'` from the module name (`gpu4pyscf/lib/utils.py:116-121`).

### A1.2 GPU → CPU

`gpu4pyscf.lib.utils.to_cpu(method, out=None)` (`gpu4pyscf/lib/utils.py:68-111`) mirrors the above: PySCF objects are returned unchanged (`:69-70`); the target class is `import_module(method.__module__.replace('gpu4pyscf', 'pyscf'))` + same class name, `out = method.view(cls)` (`:78-81`); keys known only to the GPU class are discarded (`:83-88`); attributes in the CPU class's `_keys` are converted with `val.to_cpu()` or `val.get()` (`:90-99`); `_scf`/`_numint` are converted (`:101-104`); `reset()` is called (`:106-110`). Concrete classes usually wrap it, e.g.

```python
def to_cpu(self):                      # gpu4pyscf/scf/hf.py:1658-1661
    mf = hf_cpu.RHF(self.mol)
    utils.to_cpu(self, out=mf)
    return mf
```

`DF.to_cpu` builds a fresh `pyscf.df.df.DF(self.mol, auxbasis=self.auxbasis)` (`gpu4pyscf/df/df.py:92-94`); the GPU CDERI is not copied back (`_cderi` is not in either `_keys`, and `reset()` runs). Some GPU classes cannot convert: `TDBase.to_cpu = NotImplemented` (A7.8), `rks_lowmem.RKS.to_cpu` raises (A5.11).

### A1.3 `omniobj`

Both sides define an `_OmniObject` whose every missing attribute returns a default (`pyscf/pyscf/lib/misc.py:1585-1608`, `gpu4pyscf/lib/utils.py:49-66`) so that a class can be instantiated without a real `mol`. In this clone `to_gpu` uses `method.view(cls)` rather than instantiating with `omniobj`.

### A1.4 `_patch_pyscf.py` — is it global monkey-patching?

**Yes, but it is version-gated and almost entirely dormant on PySCF ≥ 2.15.** It is imported unconditionally at `import gpu4pyscf` (`gpu4pyscf/__init__.py:62`) and modifies PySCF classes/modules in place, keyed on `pyscf_version = int(pyscf.__version__.split('.')[1])` (`gpu4pyscf/_patch_pyscf.py:20`):

| Gate | What is patched | Lines |
|---|---|---|
| `pyscf_version <= 10` | `FFTDF.to_gpu`, `AFTDF.to_gpu`, `GDF.to_gpu`; `Cell.get_lattice_Ls`; `pyscf.gto.basis.load_ecp` | `:22-158` |
| `pyscf_version <= 11` | `Cell.set_geom_`; `_keys` of `pyscf.df.hessian.{rhf,rks,uhf,uks}.Hessian`; **`lib.to_gpu = misc.to_gpu = to_gpu`** (a back-port of the function in A1.1, `:239-299`); `HessianBase.to_gpu`; PCM/SMD gradient and Hessian `to_gpu`; `Mole.to_gpu`, `Cell.to_gpu` | `:160-339` |
| `pyscf_version <= 12` | `PCM.to_gpu`, `SMD.to_gpu` (adds `surface_discretization_method`) | `:341-358` |
| `pyscf_version <= 14` | `pp_int.fake_cell_vnl` if `get_pp_soc` is missing | `:360-368` |
| `not hasattr(elements, 'NEUTRAL_ATOM_SPIN')` | adds `pyscf.data.elements.NEUTRAL_ATOM_SPIN` | `:370-483` |
| `not hasattr(KPoints, 'is_gamma_only')` | adds `KPoints.is_gamma_only` | `:485-491` |

With the vendored PySCF 2.15.0 (`pyscf/pyscf/__init__.py:38`) all four version gates are false. The two `hasattr` gates **do** fire: a grep finds neither `NEUTRAL_ATOM_SPIN` in `pyscf/pyscf/data/elements.py` nor `def is_gamma_only` in `pyscf/pyscf/pbc/lib/kpts.py`. So importing GPU4PySCF next to PySCF 2.15.0 adds exactly two attributes to PySCF and replaces no existing function. Whether PySCF 2.15.1 (installed) already has them was not checked (uncertain).

Other import-time global effects, which are not in `_patch_pyscf.py` but matter more to a third-party runtime (details in A6.3): the default CuPy pool limit is set to 90 % of VRAM (`gpu4pyscf/__config__.py:33-34`), the CuPy device allocator is replaced (`gpu4pyscf/__init__.py:68`), the CuPy pinned-memory allocator is replaced (`gpu4pyscf/lib/cupy_helper.py:52-53`), and `scf.hf.RHF.MP2` is attached when `gpu4pyscf.mp.mp2` is imported (`gpu4pyscf/mp/mp2.py:404`).

---

## A2. Class layout of the SCF classes

### A2.1 Inheritance

- `gpu4pyscf.scf.hf.SCF(pyscf_lib.StreamObject)` (`gpu4pyscf/scf/hf.py:1092`). **It is not a subclass of `pyscf.scf.hf.SCF`.** It borrows individual attributes and methods from the CPU class by assignment (`conv_tol = hf_cpu.SCF.conv_tol` …, `:1095-1115`; `energy_nuc`, `as_scanner`, `_finalize`, `:1246-1254`). `isinstance(gpu_mf, pyscf.scf.hf.SCF)` is therefore false.
- `RHF(SCF)` (`gpu4pyscf/scf/hf.py:1602`), `UHF(hf.SCF)` (`gpu4pyscf/scf/uhf.py:229`), `ROHF(hf.RHF)` (`gpu4pyscf/scf/rohf.py:94`), `GHF(hf.SCF)` (`gpu4pyscf/scf/ghf.py:129`).
- `RKS(KohnShamDFT, hf.RHF)` (`gpu4pyscf/dft/rks.py:331`), `UKS(rks.KohnShamDFT, uhf.UHF)` (`gpu4pyscf/dft/uks.py:99`); the GPU `KohnShamDFT` mixin subclasses PySCF's (`gpu4pyscf/dft/rks.py:177`) and creates `grids`, `nlcgrids`, `cphf_grids`, `_numint = numint.NumInt()` (`:267-282`).
- Density fitting is a mixin applied at run time: `density_fit(mf, auxbasis=None, with_df=None, only_dfj=False)` returns `lib.set_class(_DFHF(mf, with_df, only_dfj), (_DFHF, mf.__class__))` (`gpu4pyscf/df/df_jk.py:38-80`).
- Low-memory variants `scf.LRHF` and `dft.LRKS` (`gpu4pyscf/scf/__init__.py:16`, `gpu4pyscf/dft/__init__.py:3`) — see A3.6.

### A2.2 Driver

`SCF.kernel = SCF.scf = scf` (`gpu4pyscf/scf/hf.py:1252`). `scf(mf, dm0=None, **kwargs)` (`:394-420`) calls `mf.dump_flags()`, `mf.build()`, then `_kernel(mf, conv_tol=1e-10, conv_tol_grad=None, dump_chk=True, dm0=None, callback=None, conv_check=True, **kwargs)` (`:209-363`) and `mf._finalize()`. One iteration (`:280-329`):

```python
fock = mf.get_fock(h1e, s1e, vhf, dm, cycle, mf_diis, fock_last=fock_last)   # :286  DIIS
mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)                            # :288
mo_occ = mf.get_occ(mo_energy, mo_coeff)                                     # :295
dm = mf.make_rdm1(mo_coeff, mo_occ)                                          # :296  tagged with mo_coeff/mo_occ
vhf = mf.get_veff(mol, dm, dm_last, vhf)                                     # :297
fock = mf.get_fock(h1e, s1e, vhf, dm)                                        # :301
e_tot = mf.energy_tot(dm, h1e, vhf)                                          # :302
norm_gorb = cupy.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))            # :303
```

Hooks available to a subclass or caller: `mf.check_convergence(locals())` if callable (`:311-312`), `callback(locals())` every cycle (`:325-326`), `mf.dump_chk` (`:316-323`; note `self.chkfile = None` by default, `:1137`), and every `mf.get_*` method above. Convergence is `abs(ΔE) < conv_tol and |g| < conv_tol_grad` (`:313`). There is no `conv_check` extra cycle; a level-shift clean-up cycle exists (`:334-361`).

Everything in the loop is CuPy: `dm0` is forced to `cupy.asarray(..., order='C')` and asserted (`:225-232`); `h1e`, `s1e` are uploaded once (`:240-241`).

### A2.3 Where each piece lives and where it runs

| Step | Code | Device |
|---|---|---|
| `get_hcore` | `get_hcore(mol)` (`gpu4pyscf/scf/hf.py:140`; GPU 1e integrals + ECP via `gpu4pyscf.gto.ecp.get_ecp`, `:27`) | GPU (kernel internals not analysed here) |
| `get_ovlp` | `SCF.get_ovlp` (`:1460`) | not analysed |
| `get_jk` (direct) | `SCF.get_jk(self, mol, dm=None, hermi=1, with_j=True, with_k=True, omega=None, lr_factor=None, sr_factor=None)` (`:1525-1537`) → `jk._VHFOpt` | GPU Rys kernels; shells with l > 4 on CPU (A3) |
| `get_j` (direct) | `SCF.get_j(self, mol, dm, hermi=1, omega=None)` (`:1540-1551`) → `j_engine._VHFOpt` | GPU McMurchie–Davidson J engine (A3) |
| `get_k` (direct) | `SCF.get_k(self, mol, dm, hermi=1, omega=None, lr_factor=None, sr_factor=None)` (`:1554-1565`) → `jk.get_k` | GPU Rys K-only kernel |
| `get_veff` (RHF) | `get_veff(mf, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1)` (`:92-111`): `vj = mf.get_j(...)`, `vhf = mf.get_k(...)`, `vhf *= -.5; vhf += vj`; incremental `ddm = dm - dm_last` when `mf.direct_scf` (`:96-99`) | GPU |
| `get_veff` (RKS) | `gpu4pyscf/dft/rks.py:62-141` (A5.7) | GPU |
| `get_veff` (DF, HF and KS) | `_DFHF.get_veff` (`gpu4pyscf/df/df_jk.py:300-477`), no incremental build (`assert not self.direct_scf`, `:306`; `self.direct_scf = False`, `:104`) | GPU |
| `get_fock` | `get_fock(mf, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None, diis_start_cycle=None, level_shift_factor=None, damp_factor=None, fock_last=None)` (`gpu4pyscf/scf/hf.py:160-188`) | GPU |
| DIIS | `SCF.DIIS = diis.SCF_DIIS` (`:1103`) = `CDIIS(lib.diis.DIIS)` (`gpu4pyscf/scf/diis.py:41`, `:140`) | GPU, with host spill (A2.5) |
| `eig` | `SCF.eig(self, h, s, overwrite=False, x=None)` (`gpu4pyscf/scf/hf.py:1173-1197`), `_eigh = eig` (`:1198`) | GPU cuSOLVER; SciPy on host above a size limit (A2.4) |
| `get_occ`, `make_rdm1`, `get_grad` | `:69`, `:60-66`, `:127-130` | GPU |
| `energy_elec` | `:190-…`; Coulomb energy is carried on the Veff tag (`_trace_ecoul`, `:113-125`) with `float(cupy.einsum(...).get())` host syncs | GPU + scalar sync |
| chkfile | `dump_chk` converts with `cupy.asnumpy` (`:1516-1522`) | host |

The integral handlers are cached per `omega` on the object: `self._opt_gpu = {None: None}`, `self._opt_jengine = {None: None}` (`:1149-1150`), and are excluded from pickling (`:1153-1155`).

Note for interception: RHF/UHF `get_veff` call `get_j` and `get_k` **separately** (`gpu4pyscf/scf/hf.py:102-104`, `gpu4pyscf/scf/uhf.py:439`), not `get_jk`. A subclass that wants to own J/K on the GPU class must override `get_j` and `get_k` (and `get_jk` for other callers). For `_DFHF`, `get_j`/`get_k` funnel into `_DFHF.get_jk` (`gpu4pyscf/df/df_jk.py:118-148`), which calls `self.with_df.get_jk(...)` (`:244-245`).

### A2.4 Eigensolver

`SCF.eig` has two branches (`gpu4pyscf/scf/hf.py:1187-1197`):

```python
if x is None:
    mo_energy, mo_coeff = eigh(h, s, overwrite=overwrite)     # generalized problem
else:
    x = cupy.asarray(x)
    mo_energy, C = eigh(x.conj().T.dot(h).dot(x))             # standard problem in the orthogonal basis
    mo_coeff = x @ C
```

The SCF loop always passes `x=x_orth` (`:288`), where `x_orth = mf.check_linear_dependency(s1e, log)` (`:245`) is canonical orthogonalisation: `e, v = eigh(s)`; columns with `e <= 1e-6` are dropped (`:1034-1050`; thresholds `scf_hf_remove_overlap_zero_eigenvalue = True`, `scf_hf_overlap_zero_eigenvalue_threshold = 1e-6`, `:41-42`). So **each SCF iteration solves a standard symmetric eigenproblem of size nmo plus two nao×nmo GEMMs**; the generalized solver is used only by DIIS to build `Corth` once (`gpu4pyscf/scf/diis.py:122-123`) and by callers that omit `x`.

`eigh(a, b=None, overwrite=False)` (`gpu4pyscf/lib/cupy_helper.py:1545-1574`):

- Standard problem: `cusolver.eigh_std(a)` → `cupy.linalg.eigh(a)` on CUDA (`gpu4pyscf/lib/cusolver.py:317-331`; the docstring states CuPy uses `syevd`), custom `syevd` via hipSOLVER on ROCm (`:270-315`). For `a.shape[0] > 32600` the matrix is downloaded and solved with `scipy.linalg.eigh` on the host (`gpu4pyscf/lib/cupy_helper.py:1553-1560`).
- Generalized problem: `cusolver.eigh(h, s, overwrite=False)` (`gpu4pyscf/lib/cusolver.py:181-268`) calls `cusolverDnDsygvd` / `Zhegvd` through ctypes with `CUSOLVER_EIG_TYPE_1`, eigenvectors, lower fill (`:235-255`); float64/complex128 only (`:185`); the workspace size is cached per `(dtype, n)` (`:208-230`) but the workspace itself is re-allocated every call (`# TODO: reuse workspace`, `:207`, `:239`); `devInfo` is read back with a blocking `.get()` (`:260`). Above `MAX_EIGH_DIM = 23150` (32-bit `lwork` overflow, `:35-37`) it falls back to host `scipy.linalg.eigh(a, b)` (`gpu4pyscf/lib/cupy_helper.py:1563-1572`).
- `cholesky(A)` is `cusolverDn dpotrf/zpotrf` (`gpu4pyscf/lib/cusolver.py:333-355`).

There is no single-precision or mixed-precision eigensolver path and no size- or throughput-based CPU/GPU choice: the host is used only when the GPU routine cannot take the matrix.

### A2.5 DIIS

`CDIIS.update(self, s, d, f, *args, **kwargs)` (`gpu4pyscf/scf/diis.py:51-80`): error vector `SDF − FDS` transformed to the orthogonal basis (`sdf = s.dot(d).dot(f); sdf = sandwich_dot(sdf, self.Corth); errvec = sdf - sdf.conj().T`, `:124-126`), packed to the lower triangle together with the Fock matrix (`pack_tril`, `:66`, `:76`), default `space = 8` (`:48`). Storage is decided once from free VRAM: `self.incore = errvec.nbytes*2 * (20+self.space) < mem_avail` (`:55-57`); if false, every stored vector is downloaded with `.get()` (`gpu4pyscf/lib/diis.py:125-128`). Disk storage is not supported (`assert filename is None`, `gpu4pyscf/lib/diis.py:116`). The extrapolation itself is `gpu4pyscf/lib/diis.py:181-245` (not analysed further).

---

## A3. Direct (non-DF) J/K engine

### A3.1 Two engines

| Engine | Python | Library | Used for |
|---|---|---|---|
| Rys quadrature, J+K or K only | `gpu4pyscf/scf/jk.py` (`_VHFOpt`, `:398`) | `libgvhf_rys` (`:43`): `RYS_build_jk`, `RYS_build_k`; sources in `gpu4pyscf/lib/gvhf-rys/` (`rys_contract_jk.cu`, `rys_contract_k.cu`, `rys_contract_j.cu`, `rys_jk_driver.cu`, `create_tasks.cu`, `rys_roots.cu`, …) | `SCF.get_jk`, `SCF.get_k`, range-separated K |
| McMurchie–Davidson J engine | `gpu4pyscf/scf/j_engine.py` (`_VHFOpt(jk._VHFOpt)`, `:95`) | `libgvhf_md` (`:45`): `MD_build_j`, `dm_to_Rt`, `Rt_to_dm` (`:46-48`); sources in `gpu4pyscf/lib/gvhf-md/` (`md_contract_j.cu`, `unrolled_md_j.cu`, `boys.cu`, …) | `SCF.get_j` |

`gpu4pyscf/lib/gvhf/` and `gpu4pyscf/lib/gint/` are the older Rys/3c2e libraries; `gint` still backs the legacy `gpu4pyscf/df/int3c2e.py` used by TDDFT gradients and NAC (e.g. `gpu4pyscf/grad/tdrhf.py:24`) and `scf/int4c2e.py`'s `BasisProdCache` (`gpu4pyscf/df/int3c2e.py:22`). They were not analysed.

Exact entry points:

```python
jk.get_jk(mol, dm, hermi=0, vhfopt=None, with_j=True, with_k=True,
          omega=None, lr_factor=None, sr_factor=None, verbose=None)      # gpu4pyscf/scf/jk.py:60
jk.get_k(mol, dm, hermi=0, vhfopt=None, omega=None, lr_factor=None, sr_factor=None)   # :154
jk.get_j(mol, dm, hermi=0, vhfopt=None, verbose=None)                    # :207 (Rys J)
j_engine.get_j(mol, dm, hermi=1, vhfopt=None, verbose=None)              # gpu4pyscf/scf/j_engine.py:50
jk._VHFOpt(mol, direct_scf_tol=1e-13, tile=TILE).build(group_size=None, verbose=None)   # jk.py:399, :414
```

### A3.2 Algorithm (Rys J/K, `_VHFOpt.get_jk`, `gpu4pyscf/scf/jk.py:483-640`)

1. `build()` creates a **decontracted, sorted, Cartesian** copy of the basis: `SortedGTO.from_mol(self.mol, decontract=True, diffuse_cutoff=0.3)` (`:417-418`), grouped by (l, contraction pattern); and caches Schwarz-type data per group pair: `self.bas_pair_cache = _cache_q_cond_and_non0pairs(mol, self.rys_envs, self.direct_scf_tol, self.tile)` (`:430-431`, function at `:997`).
2. Density matrices are transformed into that basis (`dms = vhfopt.apply_coeff_C_mat_CT(dms)`, `:122`) and results are transformed back (`apply_coeff_CT_mat_C`, `:140`, `:147`).
3. A per-shell-pair density bound is formed in **float32 log scale**: `dm_cond = cp.log(condense('absmax', dms, ao_loc) + 1e-300).astype(np.float32)` (`:501-505`); `log_cutoff = math.log(self.direct_scf_tol)` (`:507`).
4. Tasks are all unique quartets of angular-momentum/contraction groups `(i ≥ j, k ≤ i, l ≤ k)` (`:512-516`). For each, one C call `RYS_build_jk(vj, vk, dms, n_dm, nao, omega, lr_factor, sr_factor, rys_envs, shls_slice, SHM_SIZE, npairs_ij, npairs_kl, pair_ij_mapping, pair_kl_mapping, q_cond_ij, q_cond_kl, s_cond_ij, s_cond_kl, diffuse_exps, dm_cond, log_cutoff, dm_penalty, pool, bas, env, stream)` (`:558-582`). Quartet lists are generated and screened on the device (`create_tasks.cu`); integrals are contracted with the density straight into `vj`/`vk` (integral-direct, no ERI storage).
5. Symmetrisation on the GPU (`transpose_sum`, `:593-604`, `:615`).
6. Multi-GPU: the task iterator is shared by one thread per device (`multi_gpu.run(proc, ..., non_blocking=True)`, `:607`) and results are tree-reduced (`:613-614`).

Tuning constants (`gpu4pyscf/scf/jk.py:49-58`): `LMAX = 4`, `TILE = 12`, `QUEUE_DEPTH = 262144`, `SHM_SIZE = shm_size - 1024`, `GOUT_WIDTH = 42`, `THREADS = 256`, `GROUP_SIZE = 256`, `Q_COND_MARGIN = 4.`.

The J engine has the same outer structure (`gpu4pyscf/scf/j_engine.py:118-266`): the density is first transformed to a Hermite-Gaussian ("Rt") representation (`_dm_to_Rt`, `:376`), `MD_build_j` is called per group quartet (`:193`), and the result is transformed back (`_Rt_to_dm`, `:422`). Screening uses a float32 hierarchy of tile maxima (`_make_tile_max_hierarchy`, `:299-306`).

### A3.3 Screening

- Schwarz estimators `q_cond` and short-range estimators `s_cond` per shell pair, stored as float32 (`q_out = cp.empty(len(bas_ij_idx), dtype=np.float32)`, `gpu4pyscf/scf/jk.py:1089`; `s_out`, `:1110`).
- Density screening through `dm_cond` and a scalar `dm_penalty = float(dm_cond.max())` (`:505-506`).
- Incremental (difference-density) Fock builds in the driver: `ddm = dm - dm_last` when `mf.direct_scf` (`gpu4pyscf/scf/hf.py:96-99`), added back to the previous Veff (`:107-108`). No periodic full rebuild was found in `get_veff` (the PySCF-style reset counter is absent from the lines read).
- Diffuse functions are tracked separately (`diffuse_cutoff=0.3`, `extract_pgto_params(mol, 'diffuse')`, `:509`).

### A3.4 Precision

**Integrals and Fock accumulation are FP64. Float32 is used only for screening metadata** (`q_cond`, `s_cond`, `dm_cond`, `diffuse_exps`, cutoffs; kernel signature `float *q_cond_ij, float *q_cond_kl, float dm_penalty, float *s_cond_ij, ...`, `gpu4pyscf/lib/gvhf-rys/rys_contract_jk.cu:34-35`). There is no FP32 or mixed-precision integral path (full inventory in A8).

### A3.5 VRAM policy and angular-momentum limits

- Per device the driver allocates `vj = cp.zeros(dms.shape)`, `vk = cp.zeros(dms.shape)` in the decontracted Cartesian basis (`gpu4pyscf/scf/jk.py:530-531`), a task pool `cp.empty(workers*QUEUE_DEPTH+3, dtype=np.int32)` with `workers = multiProcessorCount` (`:538-540`), and the pair caches. Memory is O(n_dm · nao_cart²); there is no block-size logic and no free-memory query in the direct engine. `RHF.check_sanity` only warns when `nao**2*20*8 > get_avail_mem()` and recommends `scf.LRHF`/`dft.LRKS` (`gpu4pyscf/scf/hf.py:1617-1621`).
- **Angular momentum:** the GPU kernels cover l ≤ `LMAX = 4` (g). In the direct J/K engine higher shells are not an error: `build()` records them (`# very high angular momentum basis are processed on CPU`, `gpu4pyscf/scf/jk.py:421-428`) and `get_jk` adds their contribution on the CPU with PySCF's `_vhf.direct_mapdm('int2e_cart', 's8', scripts, dms, 1, mol._atm, mol._bas, mol._env, shls_excludes=shls_excludes)` (`:621-639`), after a `dms.get()` (`:609`). The J engine does the same (`gpu4pyscf/scf/j_engine.py:249-258`). This is the only CPU/GPU work split in the SCF, and it is static.
- The limit is architectural: kernels are generated per angular-momentum class and sized by the per-block shared memory (`SHM_SIZE` from `sharedMemPerBlockOptin`, `gpu4pyscf/__config__.py:39-49`) and `GOUT_WIDTH`. The README states the user-facing limits: "Atomic basis up to g orbitals; Auxiliary basis up to i orbitals" (`README.md:194-195`).
- In the DF path there is no CPU fallback: `assert mol.uniq_l_ctr[:,0].max() <= LMAX` and `assert auxmol.uniq_l_ctr[:,0].max() <= L_AUX_MAX` with `LMAX = 4`, `L_AUX_MAX = 6` (`gpu4pyscf/df/int3c2e_bdiv.py:47-48`, `:128-129`).

### A3.6 `scf/hf_lowmem.py`

Module docstring: "The RHF implementation in this module prioritizes a reduced GPU memory footprint at the cost of efficiency." (`gpu4pyscf/scf/hf_lowmem.py:15-18`). `class RHF(hf.RHF)` (`:213`), exported as `scf.LRHF`:

- Its own `kernel` (`:34-…`) keeps O(nao²) objects on the **host** between steps: `x_orth = mf.check_linear_dependency(s1e, log).get()` (`:71`), `fock_last = fock.get()` (`:123`), `get_hcore` returns `pack_tril(hcore).get()` (`:235-240`), `get_veff` returns the packed lower triangle as NumPy (`vhf = pack_tril(vhf[0]) ... vhf = vhf.get()`, `:275-279`), and DIIS keeps `Corth` on the host (`:205-210`).
- The density matrix is never materialised by the driver: a `WaveFunction`/`RHFWfn(mo_coeff, mo_occ)` object is passed (`:187-203`) and J/K receive a callable that builds the (difference) density inside the engine (`dm = lambda: self._delta_rdm1(dm_or_wfn, dm_last, jopt)`, `:261`, `:268`).
- Direct SCF only: `density_fit`, `as_scanner`, `newton`, `x2c`, `stability` are `NotImplemented` (`:222-226`); closed shell only (`:228-233`).

It is a VRAM-footprint variant of the same FP64 direct engines, not an out-of-core or mixed CPU/GPU algorithm. `dft/rks_lowmem.py` is the KS counterpart (A5.11).

---

## A4. Density-fitted J/K

### A4.1 Objects and signatures

```python
from gpu4pyscf.df import DF                                   # gpu4pyscf/df/__init__.py:16
DF(mol, auxbasis=None)                                        # gpu4pyscf/df/df.py:62
DF.build(self, *, direct_scf_tol=None, omega=None, lr_factor=None, sr_factor=None, build_cderi=True)   # :96
DF.get_jk(self, dm, hermi=1, with_j=True, with_k=True, direct_scf_tol=None,
          omega=None, lr_factor=None, sr_factor=None)         # :120
DF.get_blksize(self, extra=0, nao=None, mem_fraction=0.3)     # :188
DF.loop(self, blksize=None, unpack=True)                      # :221
DF.ao2mo(self, mo_coeffs, compact=True)                       # :295
df_jk.get_jk(dfobj, dms, hermi=0, with_j=True, with_k=True, omega=None, lr_factor=None, sr_factor=None)   # gpu4pyscf/df/df_jk.py:495
df_jk.get_j(dfobj, dm, hermi=1)                               # :629
df_jk.density_fit(mf, auxbasis=None, with_df=None, only_dfj=False)   # :38
```

`DF.use_gpu_memory = None` is a class attribute that forces (`True`) or forbids (`False`) GPU residency of the CDERI (`gpu4pyscf/df/df.py:47-50`).

### A4.2 Build (`_cholesky_eri`, `gpu4pyscf/df/df.py:585-739`)

1. `DF.build` creates `int3c2e_bdiv.Int3c2eOpt(mol, auxmol)` on a decontracted sorted basis (`:108-110`). `Int3c2eOpt.build(cutoff=1e-14, tril=True)` screens AO shell pairs (`gpu4pyscf/df/int3c2e_bdiv.py:125-158`) and limits group sizes by `group_size = int((get_avail_mem() * .2 / (8 * auxmol.nao))**.5)` (`:133`).
2. Metric: `_decompose_j2c` (`gpu4pyscf/df/df.py:741-764`) computes `j2c = int2c2e(auxmol)` on the GPU, Cholesky-factorises it with cuSOLVER and folds `L⁻¹` into the auxiliary contraction coefficients by a triangular solve (`:747-750`); on failure it falls back to an eigendecomposition with `LINEAR_DEP_THR` (`:752-759`).
3. Three-centre integrals are generated in batches of AO pairs by the Rys kernels (`eval_j3c = intopt.int3c2e_evaluator(ao_pair_batch_size=batch_size, reorder_aux=True, ...)`, `:607-610`) and immediately multiplied by the fitted coefficients: `j3c.dot(c, out=out[p0:p1])` (`:735`), i.e. one FP64 GEMM `(npairs_batch × naux_sorted) · (naux_sorted × naux)` per batch.
4. **Memory policy** (`:602-663`):

```python
mem_avail = get_avail_mem(exclude_memory_pool=True)        # driver free memory only
word_avail = mem_avail // 8
batch_size = int(word_avail * .2) // naux_sorted           # 20 % of free VRAM for one integral batch
...
cp.get_default_memory_pool().free_all_blocks()
word_avail -= batch_size * naux_sorted
if needs_recontraction: word_avail -= batch_size * naux_per_device
on_gpu = True
if use_gpu_memory is False: on_gpu = False
elif cderi_npairs * naux > word_avail * 0.95 * num_devices:
    if use_gpu_memory: raise MemoryError(...)
    on_gpu = False
```

   `cderi_npairs` is the number of **screened** AO pairs (≤ nao(nao+1)/2), not the full triangle.
5. **Storage format.** `self._cderi` is a list with one entry per device; entry shape `(naux_slice, cderi_npairs)`, float64, auxiliary index first (`return out.T`, `:736`; host slices at `:706-707`). `self._cderi_idx = (pair_addresses, diag_addrs)` where `rows, cols = divmod(pair_addresses, nao)` gives the AO pair of each column in the **original** contracted spherical AO order (`:629-637`; used that way in `gpu4pyscf/df/df_jk.py:534-535`). This is incompatible with PySCF's `(naux, nao(nao+1)/2)` packed triangle.
6. **GPU-resident case:** `out = cp.empty((cderi_npairs, aux1-aux0))` per device (`:722`); with several GPUs the auxiliary index is split across devices (`:712-713`).
7. **Host-resident case:** `cderi_cpu = empty_mapped((naux, cderi_npairs))` (`:666`), i.e. page-locked host memory allocated with `cudaHostAllocMapped` (A6.4). Each batch is written by a **GPU kernel that writes straight through the mapping** — `libvhf_rys.transpose_write(cderi_cpu.ctypes, cderi_gpu.data.ptr, naux, cderi_npairs, p0, p1, stream)` (`:692-697`; kernel `transpose_write_kernel`, `gpu4pyscf/lib/gvhf-rys/decompress.cu:43`, `:119-128`) — with the upstream note `# TODO: async-write to host memory in another stream` (`:691`). `multi_gpu.synchronize()` follows (`:705`). The only host-capacity check is inside `empty_mapped` and only when `PYSCF_MAX_MEMORY` or a non-default `pyscf.__config__.MAX_MEMORY` is set (`gpu4pyscf/lib/cupy_helper.py:904-909`, `:930-936`). README: "Density fitting scheme up to ~168 atoms with def2-tzvpd basis, bounded by CPU memory" (`README.md:196`).

### A4.3 Per-iteration data flow (`df_jk.get_jk`, `gpu4pyscf/df/df_jk.py:495-627`)

1. **Density factorisation** (`factorize_dm(dm, hermi=0)`, `:675-718`). If the density matrix carries `mo_coeff`/`mo_occ` tags (it does inside the SCF loop), the factor is `C_occ * sqrt(occ)` at no cost (`:689-705`); `factor_l`/`factor_r` tags are honoured (`:706-707`); otherwise an eigendecomposition or SVD of the density is done (`decompose_rdm1_svd`, `:720-751`, threshold `1e-8`). **Callers should pass a tagged density.**
2. **J** uses the sparse pair layout directly, without unpacking (`:533-541`, `:575-577`):

```python
auxvec = contract('np,Lp->nL', _dm_sparse, cderi_tril)
contract('nL,Lp->np', auxvec, cderi_tril, beta=1, out=vj)
```

   Two matrix–vector-like products per block; the result is scattered back to a square matrix (`:615-616`).
3. **K** per block of `nL ≤ blksize` auxiliary rows (`:579-607`): the block is unpacked to a dense `(nL, nao, nao)` array by `fill_symmetric` (`gpu4pyscf/df/df.py:252-254`, CUDA kernel in `lib/cupy_helper/`), then for the common symmetric case

```python
rhok = ndarray((i1-i0,nao,nocc,nL), buffer=buf)
contract('Lij,njk->nikL', cderi, factor_l[s,i0:i1], out=rhok)       # half transform: nL·nao²·nocc
contract('nikL,njkL->nij', rhok, rhok, beta=1, out=vk[s,i0:i1])     # nao²·nocc·nL
```

   Both are FP64 cuTENSOR contractions (or `cupy.einsum` without cuTENSOR, A6.1). The second is mathematically a SYRK (`K += A Aᵀ` with `A` of shape `nao × nocc·nL`) but is issued as a general contraction; whether cuTENSOR exploits the symmetry internally cannot be determined from this source. Non-symmetric cases use separate left/right factors (`dm_factor_mode` 1–3, `:516-523`, `:587-606`).
4. **Block sizes.** `blksize = dfobj.get_blksize(mem_fraction=0.4)` (`:555`), where (`gpu4pyscf/df/df.py:202-215`)

```python
if not on_gpu: mem_fraction *= .5          # host-resident CDERI: halve
blksize = int(get_avail_mem() * mem_fraction / 8) // (nao*nao + extra)
if blksize > ALIGNED: blksize = blksize // ALIGNED * ALIGNED      # ALIGNED = 32
blksize = min(blksize, MIN_BLK_SIZE, naux_slice)                  # MIN_BLK_SIZE = 256 acts as a cap
```

   and the K work buffer is sized from what is left: `dm_batch_size = int(mem_avail * 0.6 / (blksize*nao*nocc * 8))` with `mem_avail = get_avail_mem(exclude_memory_pool=True)` (`gpu4pyscf/df/df_jk.py:558-571`). `DF.loop` additionally allocates `work = cp.zeros((nao, nao, blksize))` (`gpu4pyscf/df/df.py:242`).
5. **Host-resident streaming** (`DF.loop`, `gpu4pyscf/df/df.py:256-293`): two device buffers `buf`, `buf_prefetch` of shape `(blksize, npairs)`, a dedicated `io_stream = cp.cuda.stream.Stream(non_blocking=True)`, and two events. The next block is uploaded with `buf_prefetch[:p2-p1].set(cderi_sparse[p1:p2], stream=io_stream)` (`:285`) while the compute stream contracts the current block; ordering is enforced with `io_stream.wait_event(compute_event)` / `comput_stream.wait_event(io_event)` (`:270-286`; the comments reference upstream issue #1031 about pool memory reuse across streams). Because the source is the mapped pinned array, the upload is a true asynchronous `cudaMemcpyAsync`. The data moved is FP64 and each block still needs the `fill_symmetric` unpack on arrival.
6. Multi-GPU: `multi_gpu.run(proc, non_blocking=True)` then `array_reduce` (`gpu4pyscf/df/df_jk.py:610-621`).
7. Outputs are CuPy if the input density was CuPy, otherwise `.get()` (`:507`, `:618`, `:625`).

### A4.4 J without CDERI: `j_engine_3c2e.py`

Yes, there is a separate J engine. `DF.get_jk` short-circuits when only J is requested and no CDERI exists: `if not with_k and self._cderi is None: return df_jk.get_j(self, dm, hermi), None` (`gpu4pyscf/df/df.py:171-173`). `df_jk.get_j` (`gpu4pyscf/df/df_jk.py:629-673`) builds the fitted density integral-direct:

```python
rhoj = intopt.contract_dm(dm, hermi)                 # (P|μν) D_μν on the fly
rhoj = solve_triangular(j2c, rhoj, lower=True); rhoj = solve_triangular(j2c.T, rhoj, lower=False)
vj = intopt.contract_auxvec(rhoj)                    # Σ_P (μν|P) d_P on the fly
```

with `intopt = j_engine_3c2e.Int3c2eOpt(dfobj.mol, dfobj.auxmol).build()` for a single density (`:647-650`), implemented with the McMurchie–Davidson library (`libvhf_md.contract_int3c2e_dm`, `contract_int3c2e_auxvec`, `gpu4pyscf/df/j_engine_3c2e.py:132`, `:211`) and the Cholesky factor of the metric cached in `dfobj._cd_j2c` (`:635-643`). Consequence: **a pure (non-hybrid) DF-KS calculation never builds or stores a CDERI** — `_DFHF.get_veff` calls only `self.get_j` for non-hybrids (`gpu4pyscf/df/df_jk.py:377-379`). `only_dfj=True` combines this DF-J with the direct Rys K (`:235-241`).

### A4.5 Range-separated hybrids

`DF.range_coulomb(omega, lr_factor, sr_factor)` keeps one extra DF object per operator in `self._rsh_df` (`gpu4pyscf/df/df.py:365-404`). In the default `range_separated_mode = 'mix_outside_kernel'` (`gpu4pyscf/df/df_jk.py:99`) a range-separated hybrid needs the full-range CDERI **and** a long-range CDERI (`vj, vk = self.get_jk(...)`; `vklr = self.get_k(mol, dm, hermi, omega=abs(omega))`, `:386-390`) — two tensors, and two K builds per iteration. `'mix_inside_kernel'` builds a single mixed-operator CDERI and takes J from the integral-direct engine (`:391-393`; J cannot be computed from a range-separated CDERI, `gpu4pyscf/df/df.py:181-184`).

### A4.6 `df/int3c2e.py` vs `df/int3c2e_bdiv.py`

`int3c2e_bdiv.py` (Rys kernels in `libgvhf_rys`, `LMAX = 4`, `L_AUX_MAX = 6`, `gpu4pyscf/df/int3c2e_bdiv.py:47-48`) is what `DF.build`, `df_jk.get_j` and the DF-MP2 `bdiv` backend use. `int3c2e.py` is the older `libgint`-based generator (`LMAX_ON_GPU = 8`, `gpu4pyscf/df/int3c2e.py:30`), still imported by `cholesky_eri_gpu` (`gpu4pyscf/df/df.py:408`, `:488`), TDDFT gradient and NAC modules. `DF.ao2mo` (`gpu4pyscf/df/df.py:295-347`) transforms on the GPU by looping `self.loop(unpack=True)` and accumulating `contract('Li,Lj->ij', lij, lkl, beta=1, out=eri)`; real orbitals only (`:309-310`).

---

## A5. XC numerical integration

Conventions for A5 and A7–A9: statements marked *(inference)* are deductions from code structure, not observations; nothing was executed.

### A5.1 Entry points and exact signatures (`gpu4pyscf/dft/numint.py`, 2669 lines)

| Function | Signature | Lines |
|---|---|---|
| `eval_ao` | `eval_ao(mol, coords, deriv=0, shls_slice=None, nao_slice=None, ao_loc_slice=None, non0tab=None, out=None, verbose=None, ctr_offsets_slice=None, gdftopt=None, transpose=True, screening_info=None)` | `gpu4pyscf/dft/numint.py:57-137` |
| `eval_rho` | `eval_rho(mol, ao, dm, non0tab=None, xctype='LDA', hermi=0, with_lapl=False, verbose=None, buf=None)` | `:139-184` |
| `_eval_rho2` | `_eval_rho2(ao, cpos, xctype, with_lapl=False, buf=None, rho=None)` | `:190-231` |
| `eval_rho2` / `eval_rho4` | occupied-MO density / response density | `:233-238`, `:285-340` |
| `_vv10nlc` | `_vv10nlc(rho_drho, coords, weights, nlc_pars)` | `:342-415` |
| `gen_grid_range` | `gen_grid_range(ngrids, device_id, blksize=MIN_BLK_SIZE)` | `:417-428` |
| `_nr_rks_task` | `_nr_rks_task(ni, mol, grids, xc_code, dm, mo_coeff, mo_occ, verbose=None, with_lapl=False, device_id=0, hermi=1)` | `:430-546` |
| `nr_rks` | `nr_rks(ni, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None)` | `:549-600` |
| `nr_rks_group` | grouped-GEMM variant, not used by SCF | `:693-842` |
| `_nr_uks_task` | `_nr_uks_task(ni, mol, grids, xc_code, dms, mo_coeff, mo_occ, verbose=None, with_lapl=False, device_id=0, hermi=1)` | `:844-988` |
| `nr_uks` | `nr_uks(ni, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None)` | `:989-1062` |
| `get_rho` | `get_rho(ni, mol, dm, grids, max_memory=2000, verbose=None)` | `:1063-1105` |
| `nr_rks_fxc` / `nr_uks_fxc` | response kernels, same thread-pool pattern | `:1353`, `:1548` |
| `nr_nlc_vxc` | `nr_nlc_vxc(ni, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None)` | `:1632-1730` |
| `eval_xc_eff` (module) | `eval_xc_eff(ni, xc_code, rho, deriv=1, omega=None, xctype=None, verbose=None, spin=None, work=None)` | `:1798-1919` |
| `_block_loop` | `_block_loop(ni, mol, grids, nao=None, deriv=0, max_memory=2000, non0tab=None, blksize=None, buf=None, extra=0, grid_range=None, strict_grid_order=True)` | `:2013-2093` |
| `_grouped_block_loop` | `_grouped_block_loop(ni, mol, grids, nao=None, deriv=0, max_memory=2000, non0tab=None, blksize=None, buf=None, extra=0)` | `:2095-…` |
| `NumInt` | `class NumInt(lib.StreamObject, LibXCMixin)`; `build(self, mol, coords)` sets `gdftopt = _GDFTOpt.from_mol(mol)` | `:2198`, `:2210-2214` |
| `NumInt.eval_xc_eff` (method) | `eval_xc_eff(self, xc_code, rho, deriv=1, *, omega=None, xctype=None, spin=None, work=None, inplace=False)` | `:2251-2313` |
| `_GDFTOpt` | sorted/decontracted mol + per-device env cache | `:2509-2657` |

Module constants (`gpu4pyscf/dft/numint.py:37-49`):

```python
LMAX_ON_GPU = 8
BAS_ALIGNED = 1
MIN_BLK_SIZE = getattr(__config__, 'min_grid_blksize', 4096)
ALIGNED = getattr(__config__, 'grid_aligned', 16*16)
AO_ALIGNMENT = getattr(__config__, 'ao_aligned', 16)
AO_THRESHOLD = 1e-10
NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD = 1e-10   # :44
FREE_CUPY_CACHE = False                       # :47
libgdft = load_library('libgdft')             # :49
```

The values actually used come from `gpu4pyscf/__config__.py`: `min_ao_blksize = 256` (`:22`), `min_grid_blksize = 64*64` (`:23`), `ao_aligned = 32` (`:24`), `grid_aligned = 256` (`:25`). For GPUs with `totalGlobalMem < 16 GB` the only change is `min_ao_blksize = 64` (grid block stays 4096) (`gpu4pyscf/__config__.py:28-30`). The CuPy pool is capped at `mem_fraction = 0.9` (`gpu4pyscf/__config__.py:33-34`).

### A5.2 What one Fock build does (`_nr_rks_task`, `gpu4pyscf/dft/numint.py:430-546`)

`nr_rks` is the only XC routine called from the SCF (`gpu4pyscf/dft/rks.py:98`, `gpu4pyscf/dft/rks_lowmem.py:95`). Per device it makes **two full passes over the grid** with AO values recomputed in each pass and never cached:

1. **rho pass** — `ni.block_loop(...)` (`:479`). Per 4096-point block: either `take_last2d` of the density matrix onto the block's non-zero AOs followed by `eval_rho` (`:486-490`), or — when the density matrix carries `mo_coeff`/`mo_occ` tags (`:558-559`) — the occupied-MO path: occupied coefficients are pre-scaled by `sqrt(occ)` (`:472-473`) and `_eval_rho2` forms `cupy.dot(cpos.T, ao)` on the masked AO block (`:493-495`, `:190-231`). Results are written into one `rho_tot` array holding the density (and derivatives) for the whole device grid (`:461-466`). A comment records an unimplemented alternative: `#TODO: If AO is sparse enough, use density matrix to calculate rho` (`:484`).
2. **XC evaluation** — once per device for the whole local grid: `nelec = float(den.sum())` (`:502`), the comment `libxc calls are still running on default stream` (`:503`), `ni.eval_xc_eff(...)` (`:505`), `excsum = float(cupy.dot(den, exc).get())` (`:508`).
3. **Vxc pass** — `ni.block_loop(...)` again (`:521`): `_scale_ao` (weights times vxc) then `ao_mask.dot(aow.T, out=vtmp)` and `add_sparse(vmat, vtmp, idx)` (`:527-539`); meta-GGA adds `_tau_dot` (`:536`), which is three `contract('ig,jg->ij', …)` calls (`:2500-2507`).

Work buffers: `buf = cupy.empty(MIN_BLK_SIZE * max(2*nocc, nao))` (`:476`), `vtmp_buf = cupy.empty(nao*nao)` (`:518`), `vmat = cupy.zeros((nao,nao))` (`:519`). `nr_rks` then un-sorts the AO order (`unsort_orbitals`, `:589`) and symmetrises with `transpose_sum(vmat)` for non-LDA (`:593-594`).

`_nr_uks_task` has the same two-pass structure (block loops at `:899` and `:953`, `eval_xc_eff(..., spin=1)` at `:937`), with one MO buffer shared by alpha and beta.

`eval_rho` itself is `c0 = dm.dot(ao)` followed by the CUDA contraction `_contract_rho` → `libgdft.GDFTcontract_rho` (`:139-184`, `:2315-2331`); GGA/mGGA use `_contract_rho_gga` (`:2356`) and `_contract_rho_mgga` (`:2373`).

### A5.3 Block size logic and memory

- The block size is **fixed**: `_block_loop` asserts `blksize == MIN_BLK_SIZE` if a value is passed (`:2033-2034`) and allocates `buf = cupy.empty((comp, nao_max, MIN_BLK_SIZE), order='C')` (`:2068`) where `nao_max` is the largest non-zero-AO count over blocks (`:2067`) and `comp = (deriv+1)(deriv+2)(deriv+3)//6` (`:102`). The docstring line "blksize: if not given, it will be estimated with avail GPU memory" (`:2022`) is **stale**; `max_memory` is not used to choose anything.
- Peak XC VRAM per device is therefore roughly `comp * nao_max * 4096 * 8` bytes for AO values, plus `nao*nao*8` twice (`vtmp_buf`, `vmat`), plus `rho_tot` and vxc for the whole device grid (`:461-466`), plus libxc scratch. *(inference from the allocations above)*
- `NumInt.eval_xc_eff` chunks the grid for libxc: `blksize = int(MEMPOOL_THRESHOLD // 8 // nvar)` rounded to a multiple of 64 (`:2287-2288`), with `MEMPOOL_THRESHOLD = 100*1024*1024` (`gpu4pyscf/lib/cupy_helper.py:1363`).
- The only memory-fraction heuristic in the XC code is in the unused grouped path: `mem_limit = get_avail_mem()` and a group is flushed when `total_used_bytes > 0.2 * mem_limit` (`:2121`, `:2151`).
- `nr_rks_group` (`:693-842`) batches several blocks into `grouped_gemm`/`grouped_dot` calls. A grep shows it is not called by `rks.get_veff`; it is dead with respect to the default SCF path.

### A5.4 Sparsity handling

- `_GDFTOpt.build` decontracts and sorts the basis: `basis_seg_contraction(mol, allow_replica=True, sparse_coeff=True)` (`:2523`), shells sorted by `(l, nprim)` (`:2528-2530`, `:2566-2569`), `l` limited by `LMAX_ON_GPU` (`:2537-2538`). Per-device environment caches live in `envs_cache` (`:2597-2620`); `sort_orbitals`/`unsort_orbitals` map matrices in and out (`:2622-2657`).
- Screening is **per grid block × shell**: `Grids._build_non0ao_idx_cache` uses `cutoff = numint.AO_THRESHOLD` (`gpu4pyscf/dft/gen_grid.py:675`), `block_size = numint.MIN_BLK_SIZE` (`:676`), an int8 mask of shape `(nblocks, nbas)` (`:678`), filled by `libgdft.GDFTscreen_index(..., np.log(cutoff), ...)` (`:684-694`). The kernel tests `log(fabs(gto_sup)) + ang*log(rr)/2 > log_cutoff` (`gpu4pyscf/lib/gdft/nr_eval_gto.cu:48-112`).
- The cache is built once per grid object and reused (`get_non0ao_idx`, `gpu4pyscf/dft/gen_grid.py:736-748`, stored in `self._non0ao_idx`).
- `_block_loop` evaluates only the surviving shells: `eval_ao(..., screening_info=(nao_sub, non0shl_idx, ao_loc_slice, ctr_offsets_slice), transpose=False, out=…)` (`gpu4pyscf/dft/numint.py:2081-2086`) and yields `ao_mask, idx, weight, coords` (`:2093`). Dense GEMMs are then done on the `nao_sub × 4096` sub-block and scattered back with `add_sparse`.
- A second family of sparse kernels (`_dot_ao_dm`, `_dot_aow_ao`, `_dot_ao_ao` in `gpu4pyscf/lib/gdft/nr_numint_sparse.cu`) exists, but the Python callers are marked `# pragma: no cover` (`gpu4pyscf/dft/numint.py:2397`, `:2421`, `:2459`) and `_sparse_index` (`:1942-2011`) is legacy.

### A5.5 Grid generation (`gpu4pyscf/dft/gen_grid.py`, 762 lines)

- `gen_atomic_grids(mol, atom_grid={}, radi_method=radi.gauss_chebyshev, level=3, prune=nwchem_prune, **kwargs)` (`:203-264`): radial/angular grids are generated on the **CPU** (numpy + `libdft.MakeAngularGrid`, `:254`) and then moved to the GPU (`:262`).
- `get_partition` (`:266-323`): Becke weights on the GPU via `libgdft.GDFTbecke_partition_weights` (`:306`).
- `class Grids` (`:443`) defaults: `radii_adjust = treutler_atomic_radii_adjust` (`:449-450`), `radi_method = radi.treutler` (`:451-452`), `becke_scheme = original_becke` (`:453-454`), `prune = nwchem_prune` (`:455`), `level = 3` (`:456`), `alignment = ALIGNMENT_UNIT` (`:457`), `cutoff = CUTOFF` (`:458`). `ALIGNMENT_UNIT = getattr(__gpu4pyscf_config__, 'grid_aligned', 128)` (`:53`) → 256 from the config; `GROUP_BOX_SIZE = 3.0` (`:52`).
- `build(self, mol=None, with_non0tab=False, sort_grids=True, sort_grids_of_each_atom=False, **kwargs)` (`:476-587`): pads the grid to a multiple of the alignment with zero-weight points (`:557-566`) and sorts points for locality through `atomic_group_grids` (`:568-574`).
- `atomic_group_grids(mol, coords)` (`:363-400`): greedy nearest-neighbour path through the atoms, box grouping in `libgdft.GDFTgroup_grids` (`:389`), then `group_ids.argsort()` (`:399`). This ordering is what makes the fixed 4096-point blocks spatially compact and the per-block shell screening effective.
- `prune_by_density_(self, rho, threshold=0)` (`:622-657`) removes low-density points (see A5.7 for when it is called).

### A5.6 libxc on the GPU

- `gpu4pyscf/dft/libxc.py:36-40`: loads a bundled CUDA build of libxc from `gpu4pyscf/lib/deps/lib` when `BACKEND != 'hip'`. On HIP a warning is issued and XC runs on the CPU (warning at `:50`), consistent with `README.md:140-142` ("cuTENSOR and the CUDA build of libXC are not available on ROCm. Tensor contractions fall back to `cupy.einsum`, and exchange-correlation functionals are evaluated with PySCF's libXC on the CPU."). SYCL reads `xc_device_max_deriv_order` (`:129-131`).
- `class XCfun` (`:215`): `on_gpu = xc in XC_CODES` (`:221-239`). `compute(self, inp, output=None, do_exc=True, do_vxc=True, do_fxc=False, do_kxc=False, do_lxc=False)` (`:267-377`) begins with `assert stream == 0, 'libxc CUDA evaluation requires the default stream'` (`:273`) and dispatches to `libgdft.GDFT_xc_lda/gga/mgga`. Outputs are float64 (`_check_arrays`, `:170-187`).
- Per-call CPU fallback in the module-level `eval_xc_eff`: if the functional is not available on the device or the derivative order exceeds `libxc.MAX_DERIV_ORDER`, `ni_cpu = ni.to_cpu(); ret = ni_cpu.eval_xc_eff(xc_code, rho.get(), …)` (`gpu4pyscf/dft/numint.py:1828-1835`). The GPU path asserts `rho.dtype == np.float64` (`:1840`, `:1850`), calls `xcfun.compute(inp, do_exc=True, …)` (`:1889`/`:1894`) and transforms with `xc_deriv.transform_vxc` (`:1918`).
- `_init_xcfuns` is `@lru_cache(10)` (`:1921-1940`); Laplacian-dependent functionals raise `NotImplementedError` (`:1938-1939`), matching the README limitation "meta-GGA with density laplacian" (`README.md:197`).
- `gpu4pyscf/dft/libxc_structs.py` (319 lines) contains ctypes mirrors of the libxc structs; not analysed line by line.

### A5.7 `dft/rks.py::get_veff` — incremental build, pruning, grid switching

`get_veff(ks, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1)` (`gpu4pyscf/dft/rks.py:62-141`):

- XC is evaluated on the **full density every iteration**: `n, exc, vxc = ni.nr_rks(mol, ks.grids, ks.xc, dm)` (`:98`). There is no incremental (difference-density) XC.
- J and K **are** incremental: `dm = dm - dm_last` (`:112-116`), `vk = ks.get_k(mol, dm, hermi, omega, alpha, hyb)` (`:125`).
- NLC: `ni.nr_nlc_vxc(mol, ks.nlcgrids, xc, dm)` (`:105`).
- Result: `tag_array(vxc, ecoul=ecoul, exc=exc, vj=vhf)` (`:140`).
- Density pruning: `initialize_grids` (`:35-58`) prunes once, at the first call, only when `small_rho_cutoff > 1e-20`; the default is `small_rho_cutoff = getattr(__config__, 'dft_rks_RKS_small_rho_cutoff', 0)` (`:260`), i.e. **off**.
- Grid switching: a grep for `coarse|grid_switch|init_grid|initial grid` in `gpu4pyscf/dft/*.py` and `gpu4pyscf/scf/hf.py` found nothing. There is **no coarse-to-fine grid schedule**. The only second grid is the fixed CPHF grid `cphf_grids` (SG1-like `(50,194)`) used for response (`:276-278`).

### A5.8 Multi-GPU dispatch

`nr_rks` calls `release_gpu_stack()` (`gpu4pyscf/dft/numint.py:568`), then `ThreadPoolExecutor(max_workers=num_devices)` (`:571`) submits one `_nr_rks_task` per device; `gen_grid_range` gives each device an even, block-aligned slice of the grid (`:417-428`); results are summed with `reduce_to_device` (`:587`). `nr_uks` (`:1016`), `nr_rks_fxc` (`:1379`) and `nr_uks_fxc` (`:1580`) use the same pattern. `nr_nlc_vxc` is single-device. On a single-GPU machine the pool has one worker and adds nothing.

### A5.9 VV10 (`nr_nlc_vxc`, `gpu4pyscf/dft/numint.py:1632-1730`)

Two block loops (`:1689`, `:1719`); the density on the whole NLC grid is concatenated (`rho = cupy.hstack(vvrho)`, `:1699`) and passed to `_vv10nlc` (`:1705`), which masks points with rho below 1e-10 and calls `libgdft.VXC_vv10nlc_fock_eval_omega_derivative` (`:373`) and `VXC_vv10nlc_fock_eval_UWE` (`:393`). The kernel (`gpu4pyscf/lib/gdft/vv10.cu:30`) is a double-precision pairwise grid sum, i.e. quadratic in the number of NLC grid points *(inference from the kernel structure)*.

### A5.10 CUDA kernels in `gpu4pyscf/lib/gdft/`

| File | Contents | Precision |
|---|---|---|
| `nr_eval_gto.cu` (2038 lines) | `_screen_index` (`:48-112`); templated `_cart_kernel_deriv0..4<ANG>` / `_sph_kernel_deriv0..4<ANG>` (`:371-1790`); `GDFTeval_gto` (`:1802`, one launch per (l, nprim) group, l ≤ 8); `GDFTscreen_index` (`:1987`); `GDFTscreen_index_legacy` (`:2005`) | double |
| `contract_rho.cu` (400) | `GDFTcontract_rho_kernel` (`:36`, with `// TODO: improve this?` at `:34`), rho4/GGA/mGGA variants, `GDFT_make_dR_dao_w`, `GDFTscale_ao` (`:380`) | double |
| `gen_grids.cu` (1064) | Becke weights (`:41`), first/second weight derivatives, `GDFTgroup_grids_kernel` (`:798`) | double |
| `libxc.cu` (549) | `_add_out` (`:82`); `_xc_lda/_xc_gga/_xc_mgga` calling `func->info->lda->unpol[order](func, np, rho, out)` (`:260-289`); `GDFT_xc_lda` (`:374`), `GDFT_xc_gga` (`:425`), `GDFT_xc_mgga` (`:482`); comment "XC evaluation and its helper kernels use the default stream" (`:259`) | double |
| `nr_numint_sparse.cu` (574) | sparse `_dot_ao_dm`, `_dot_aow_ao`, `_dot_ao_ao` (Python callers uncovered) | double |
| `vv10.cu` (853) | `vv10_fock_eval_UWE_kernel` (`:30`), omega-derivative kernel (`:102`), gradient kernels | double |
| `exchcxx.cpp/.h` | SYCL ExchCXX shim | n/a |

A grep for `float` over `gpu4pyscf/lib/gdft` returned no file: **the XC pipeline has no single-precision arithmetic anywhere**.

### A5.11 `gpu4pyscf/dft/rks_lowmem.py`

Module docstring: "The RKS implemented in this module prioritizes a reduced GPU memory footprint." (`:17`). `class RKS(rks.RKS)` is a "low-memory RKS class for large systems. Not fully compatible with the default RKS class" (`:33-36`). It reuses the `hf_lowmem` kernel/CDIIS/`get_jk`/`_eigh` (`:40-58`), sets `density_fit`, `newton`, `x2c`, `stability`, `to_hf` to `NotImplemented` (`:43-48`), passes `hf_lowmem.RHFWfn(mo_coeff, mo_occ)` instead of a density matrix (`:84-86`), frees the pool before J/K (`free_all_blocks()`, `:121`), and returns a lower-triangular packed Fock matrix on the **host** (`pack_tril`, `vxc.get()`, `:79-170`). `to_cpu` raises `NotImplementedError` (`:190-191`). It is direct-SCF only and is a GPU-only class (not a `to_gpu()` target). The XC step is the same `ni.nr_rks` (`:95`).

### A5.12 Where the time goes

**Timing shares cannot be measured from source.** What the structure implies *(inference only)*:

- AO values are evaluated twice per Fock build (`gpu4pyscf/dft/numint.py:479` and `:521`).
- rho pass cost per block ∝ `nocc × nao_sub × 4096` per AO component (GEMM) with the MO path; Vxc pass cost per block ∝ `nao_sub² × 4096` (GEMM), plus three extra contractions for meta-GGA. Both are FP64 GEMMs, which is the worst case for a consumer GPU.
- libxc is called once per device per Fock build; its cost is linear in grid size and independent of the basis.
- Python overhead is two loops of `ngrids/4096` iterations, each with a handful of CuPy calls; relevant only for small molecules.
- Two host syncs per Fock build per device (`float(den.sum())` at `:502`, `.get()` at `:508`).
- The debug timers (`log.timer_debug1` around "eval rho" / "eval vxc") are the upstream way to obtain the real split at run time.

### A5.13 Precision tricks

None. Everything is float64 (asserted at `gpu4pyscf/dft/numint.py:1840`, `:1850`; kernels in `lib/gdft` are all `double`). The only precision-related machinery near XC is in the optional cuEST wrapper (see A8), which replaces `NumInt` with `CuESTExtractedNumint(NumInt)` (`gpu4pyscf/lib/cuest_wrapper.py:4999`) when `apply_cuest_wrapper(method)` (`:6432`) is used on a DF SCF object.


---

## A6. Helper layer: `cupy_helper`, `cutensor`, `memcpy`, `multi_gpu`, memory configuration

### A6.1 `contract` (`gpu4pyscf/lib/cutensor.py`)

Signature used everywhere in the package: `contract(pattern, a, b, alpha=1.0, beta=0.0, out=None)` — a **binary** contraction in einsum notation with BLAS-like `out = alpha * a·b + beta * out` semantics (`gpu4pyscf/lib/cutensor.py:165-170`, re-exported by `cupy_helper`, `gpu4pyscf/lib/cupy_helper.py:26`).

With cuTENSOR present (`from cupyx import cutensor`, `:21-30`) it calls `contraction(pattern, a, b, alpha, beta, out=None, op_a, op_b, op_c, algo=ALGO_DEFAULT, jit_mode=JIT_MODE_NONE, compute_desc=0, ws_pref=WORKSPACE_RECOMMENDED)` (`:71-134`), which bypasses `cupyx.cutensor.contraction` and drives the low-level API itself:

- operands are cast to the common dtype (`:99-101`), so mixed FP32/FP64 inputs silently promote to FP64;
- descriptors and modes are created per call (`:109-115`), then `create_contraction`, `create_plan_preference`, `estimateWorkspaceSize`, `create_plan` (`:116-122`) — **the plan is rebuilt on every call; there is no plan cache**;
- the workspace preference is the **minimum**: `WORKSPACE_RECOMMENDED = cutensor_backend.WORKSPACE_MIN` with the real "recommended" value commented out (`:28-29`), and the workspace is a fresh `cupy.empty(ws_size, dtype=np.int8)` per call (`:123`);
- `compute_desc=0` (`:79`) leaves the compute type at cuTENSOR's default for the operand dtype; nothing in this file selects a reduced-precision compute descriptor;
- zero-sized operands fall back to einsum (`:82-84`).

**Fallback when cuTENSOR is missing** (`:136-163`): `contract_engine = 'cupy'`, overridable by the environment variable `CONTRACT_ENGINE` ∈ {`cupy`, `opt_einsum`, `cuquantum`} (`:140-153`). A `UserWarning` "using cupy as the tensor contraction engine." is emitted at import (`:156`; the README calls this out as a sign of a broken install). The fallback is `_contract_einsum` (`:57-69`): `cupy.einsum(pattern, a, b)` into a new array, then `out *= alpha` / `out *= beta; out += tmp`. That costs an extra full-size temporary whenever `out` is given, plus whatever transposed copies `cupy.einsum` makes internally (see `research/source_analysis/cupy_and_tensor_libs.md`, C15). An `OutOfMemoryError` from this path is caught only to print "It is recommended to install cutensor" (`:158-163`). On ROCm there is a further workaround that slices complex GEMMs (`:172-207`).

Other contraction helpers: `grouped_dot(As, Bs, Cs=None)` and `grouped_gemm(As, Bs, Cs=None)` (`gpu4pyscf/lib/cupy_helper.py:1079`, `:1155`) run many small FP64 GEMMs in one launch using CUTLASS grouped-GEMM kernels compiled into `libcupy_helper` (`gpu4pyscf/lib/cupy_helper/grouped_gemm.cu:21-26`; both instantiations are `double`, `:49-64`, `:68-84`), with a plain loop of `A @ B.T` when the symbols are absent (`:1093-1099`). Their only callers are the grouped XC routines in `gpu4pyscf/dft/numint.py` (`:626-659`, `:788-815`), which the default SCF path does not use (A5.3). `sandwich_dot(a, c, out=None)` is two `cupy.dot` calls (`:1344-1361`).

### A6.2 `get_avail_mem` (`gpu4pyscf/lib/cupy_helper.py:84-93`)

```python
def get_avail_mem(exclude_memory_pool=False):
    if exclude_memory_pool:
        return cupy.cuda.runtime.memGetInfo()[0]
    mempool = cupy.get_default_memory_pool()
    used_mem = mempool.used_bytes(); total_mem = mempool.total_bytes()
    mem_avail = cupy.cuda.runtime.memGetInfo()[0]        # "get memGetInfo() is slow"
    return mem_avail + total_mem - used_mem
```

i.e. driver-reported free bytes plus the cached-but-free part of the CuPy pool. It is a point-in-time query on the current device; every memory heuristic in the package (A4.2, A4.3, A2.5, A7) multiplies it by a hand-picked fraction. There is no reservation mechanism: two heuristics evaluated one after the other can each claim a share of the same free memory. It does not account for other processes or, on Windows, for the display's own VRAM use beyond what `memGetInfo` reports at that instant.

### A6.3 Memory-pool configuration (import-time, global)

| Setting | Code | Effect |
|---|---|---|
| Pool limit | `mem_fraction = 0.9; cupy.get_default_memory_pool().set_limit(fraction=mem_fraction)` (`gpu4pyscf/__config__.py:33-34`) | default CuPy pool capped at 90 % of total VRAM |
| Conditional allocator | `lib.cupy_helper.set_conditional_mempool_malloc()` at the end of `import gpu4pyscf` (`gpu4pyscf/__init__.py:66-68`) | see below |
| Pinned pool | `pinned_memory_pool = cupy.cuda.PinnedMemoryPool(); cupy.cuda.set_pinned_memory_allocator(pinned_memory_pool.malloc)` (`gpu4pyscf/lib/cupy_helper.py:52-53`) | a new process-wide pinned pool replaces CuPy's default |
| Block-size constants | `min_ao_blksize = 256`, `min_grid_blksize = 64*64`, `ao_aligned = 32`, `grid_aligned = 256`; for `totalGlobalMem < 16 GB`: `min_ao_blksize = 64` (`gpu4pyscf/__config__.py:22-30`) | the only adaptation to small GPUs in the configuration |
| Shared memory per block | `shm_size` from `sharedMemPerBlockOptin` minus 2048 (`:39-49`) | sizes integral kernels |
| Overrides | `from pyscf.__config__ import *` (`:61`) | any of the above can be overridden from `~/.pyscf_conf.py` |

`set_conditional_mempool_malloc(n_bytes_threshold=MEMPOOL_THRESHOLD)` with `MEMPOOL_THRESHOLD = 100*1024*1024` (`gpu4pyscf/lib/cupy_helper.py:1363-1383`):

```python
cuda_malloc = cupy.cuda.memory._malloc
default_mempool_malloc = cupy.get_default_memory_pool().malloc
def malloc(size):
    if size > n_bytes_threshold:
        return cuda_malloc(size)          # straight to the driver, freed when the array dies
    return default_mempool_malloc(size)
cupy.cuda.set_allocator(malloc)
```

Consequences for a co-resident runtime:

- **Allocations above 100 MB bypass the pool**, so the 90 % pool limit does not constrain them; they succeed or fail at the driver. Large arrays are returned to the driver immediately on release (good against fragmentation, but each large allocation pays a driver `cudaMalloc`).
- The allocator is process-global. Any other CuPy code in the process (including HyperQC's) is routed through this function after `import gpu4pyscf`, and through CuPy's default pool before it. The docstring gives the way back: `cupy.cuda.set_allocator(cupy.get_default_memory_pool().malloc)` (`:1374-1375`).
- **No unified/managed memory is used**: a grep for `malloc_managed`/`ManagedMemory` over the package finds nothing. `CUPY_ACCELERATORS` and `CUPY_GPU_MEMORY_LIMIT` are not referenced either; cuTENSOR is reached only through the explicit `contract` wrapper, not through CuPy's accelerator switch.
- `free_all_blocks()` is called explicitly at a few high-water marks (e.g. before the CDERI residency decision, `gpu4pyscf/df/df.py:648`).
- `release_gpu_stack()` shrinks the per-thread device stack with `cupy.cuda.runtime.deviceSetLimit(0x00, 128)` on CUDA (`gpu4pyscf/lib/cupy_helper.py:61-67`); called before XC (A5.8).

### A6.4 Pinned / mapped host memory and transfers

- `empty_mapped(shape, dtype=float, order='C')` (`gpu4pyscf/lib/cupy_helper.py:918-941`) — marked "(experimental)". Allocates `cupy.cuda.PinnedMemory(nbytes, cupy.cuda.runtime.hostAllocMapped)` and wraps it as a NumPy array (`:938-940`). It is **not** drawn from the pinned pool (a direct `PinnedMemory`), so it is released when the array dies. Optional host budget check against `PYSCF_MAX_MEMORY` / configured `MAX_MEMORY` using `lib.current_memory()` (`:930-936`).
- `mapped_view(a)` (`:943-1003`) returns a CuPy array aliasing such a buffer through `pointerGetAttributes(...).devicePointer` and `cupy.cuda.UnownedMemory` (`:997-1003`). The docstring is explicit that kernels then read/write host memory over the bus, that nothing is migrated, and that the caller must synchronise.
- `pin_memory(array)` (`:55-59`) copies an array into pool-allocated pinned memory.
- `asarray(a, **kwargs)` (`:159-192`) is the package's host→device upload. For a contiguous NumPy array with unchanged dtype/order it does `out = cupy.empty_like(a); out.set(a)` (`:183-184`) specifically to avoid the pinned staging buffer that `cupy.asarray` allocates (comment `:170-175`); it synchronises only if `blocking=True` is passed (`:185-186`). It also strips tags from `CPArrayWithTag`. For pageable sources this means the copy is an ordinary (effectively synchronous) memcpy; the function does not pin.
- `device2host_2d(a_cpu, a_gpu, stream=None)` (`:124-134`) → `libcupy_helper.async_d2h_2d` (strided 2-D device→host copy on a stream; C source `lib/cupy_helper/async_d2h_2d.cu`, not read).
- `copy_array(src_view, out=None)` (`gpu4pyscf/lib/memcpy.py:55-116`) copies between any NumPy/CuPy pair by finding the largest contiguous trailing chunk (`find_contiguous_chunks`, `:40-53`) and issuing one **synchronous** `cupy.cuda.runtime.memcpy` per chunk (`:105-115`) — a Python loop over the leading dimensions.
- `p2p_transfer(a, b)` (`gpu4pyscf/lib/memcpy.py:22-38`): `a[:] = b` on the same device or when all device pairs report peer access (`_p2p_access`, probed at import with `deviceCanAccessPeer`, `gpu4pyscf/__config__.py:51-58`); otherwise `copy_array(b, a)`.
- Tagged arrays: `tag_array(a, **kwargs)` returns a `CPArrayWithTag(cupy.ndarray)` view carrying attributes such as `mo_coeff`, `mo_occ`, `ecoul`, `exc` (`gpu4pyscf/lib/cupy_helper.py:137-157`). This is how the SCF passes orbitals to J/K and XC without recomputing them.
- Triangular packing: `pack_tril(a, stream=None)` (`:215`), `unpack_tril(cderi_tril, out=None, stream=None, hermi=1)` (`:242`), `fill_symmetric(a, pair_addresses, nao, p0=0, p1=None, out=None, stream=None)` (`:287`), `transpose_sum(a, stream=None, inplace=True, hermi=1)` (`:561`), `hermi_triu` (`:594`), `take_last2d` (`:479`), `add_sparse` (`:336`), `cart2sph` (`:676`) — thin ctypes wrappers over the CUDA sources in `gpu4pyscf/lib/cupy_helper/` (`unpack.cu`, `sparse_cderi.cu`, `transpose.cu`, `take_last2d.cu`, `add_sparse.cu`, `cart2sph.cu`, `block_diag.cu`, `dist_matrix.cu`, `grouped_dot.cu`, `grouped_gemm.cu`, `async_d2h_2d.cu`, `zero_fill.c`). `pack_tril` requires float64 C-contiguous input or converts (`:222`).
- `ndarray(shape, dtype=np.float64, buffer=None)` (`:1005`) builds a CuPy array on top of an existing buffer; this is the package's idiom for reusing one large work buffer across loop iterations (used in A4.3).

### A6.5 Multi-GPU dispatch model (`gpu4pyscf/lib/multi_gpu.py`)

One Python thread per device, no processes, no scheduler:

- `run(func, args=(), kwargs={}, non_blocking=False)` (`:30-50`): with one device it simply calls `func` once (`:36-37`); otherwise it synchronises all devices and runs `func` inside `with cp.cuda.Device(i)` on a `ThreadPoolExecutor(max_workers=num_devices)`.
- `map(func, tasks, args=(), kwargs={}, schedule='dynamic')` (`:52-88`): workers pull from a shared iterator under a lock (dynamic) or take every `num_devices`-th task (static); each worker calls `stream.synchronize()` after every task (`:81`).
- `reduce(func, tasks, ...)` (`:90-113`), `array_broadcast(a)` (tree broadcast with `p2p_transfer`, `:115-135`), `array_reduce(array_list, inplace=False)` (tree reduction in 100 MB slices, `:137-184`), `synchronize(devices=None)` (`:232-240`).
- `@multi_gpu.property(cache=None)` caches a per-device copy of an attribute (`:186-217`); `lru_cache(size)` (`:219`).

The unit of work is whatever the caller iterates over (angular-momentum quartet classes in J/K, auxiliary slices in DF, grid ranges in XC). **There is no CPU worker in this model**, no cost model, and no notion of heterogeneous devices: every device is assumed equivalent and tasks are balanced only by pull order. On a single-GPU machine the whole module degenerates to direct calls.

### A6.6 What the helper layer does not provide

Listed because these are the pieces a CPU+GPU runtime would have to bring itself: a device-memory budget/reservation object; a planner that chooses block sizes jointly across J, K, XC and DIIS; any CPU/GPU placement decision based on measured throughput; float32 variants of `pack_tril`/`contract` call sites (the wrappers accept other dtypes, but callers pass FP64); a plan or workspace cache for cuTENSOR; asynchronous host writes for the CDERI build (`gpu4pyscf/df/df.py:691`).

---

## A7. Coupled cluster and other post-HF code

FEATURES files all of this under "Post-HF methods (experimental)" (`FEATURES:42`).

### A7.1 `gpu4pyscf/cc/ccsd_incore.py` (518 lines; the only CC module — `gpu4pyscf/cc/__init__.py` contains `from . import ccsd_incore` only)

**What it is.** Module docstring (`:16-20`): "Rewrite the pyscf/cc/ccsd.py using cupy, and GPU for ERIs. This implementation requires that the GPU memory is large enough to hold at least two t2 tensors." Restricted closed-shell CCSD, FP64 only. Constants `BLKMIN = 4` (`:39`), `MEMORYMIN = 2000` (`:40`).

**Classes.**
- `class CCSDBase(lib.StreamObject)` (`:438-505`): borrows attributes and functions from `pyscf.cc.ccsd.CCSDBase` (`:440-479`), including `kernel`, `energy`, `init_amps`, `run_diis`, `_add_vvvv`; sets `update_amps = update_amps` (`:475`) and `ao2mo = _make_eris_incore` (`:494`). `diis_file = None` (`:448`), `dump_chk = None` (`:498`). `to_cpu` returns `ccsd.CCSD(mf)` (`:502-505`).
- `class CCSD(CCSDBase)` (`:509-517`): `__init__` converts the mean-field with `mf.to_cpu()` (`:513-514`), warns "DF-CCSD not available. Run the standard CCSD." for a DF reference (`:515-516`), then calls `ccsd.CCSD.__init__` (`:517`).

**Not implemented** (all set to `NotImplemented`, `:481-500`): `solve_lambda`, `ccsd_t`, `ipccsd`, `eaccsd`, `eeccsd`, `eomee_ccsd_singlet`/`triplet`, `eomsf_ccsd`, `eomip_method`/`eomea_method`/`eomee_method`, `make_rdm1`, `make_rdm2` (`:481-493`), `density_fit`, `nuc_grad_method` (`:499-500`). So: **no (T), no lambda, no RDMs, no EOM, no gradients, no DF-CCSD, no UCCSD/GCCSD.**

**ERI storage (`_make_eris_incore`, `:406-436`).** `eris = ccsd._ChemistsERIs()` (`:409`). MO blocks are produced on the GPU by `int4c2e._ao2mo_general` and immediately downloaded to **host numpy**:

```python
eri = int4c2e._ao2mo_general(vhfopt, [orbo,orbo,mo,mo])        # :428
eris.oooo = eri[:,:,:nocc,:nocc].get()                         # :429
eris.ovoo = eri[:,:,:nocc,nocc:].transpose(2,3,0,1).get()      # :430
eris.oovv = eri[:,:,nocc:,nocc:].get()                         # :431
eris.ovov = int4c2e._ao2mo_general(vhfopt, [orbo,orbv,orbo,orbv]).get()   # :433
eris.ovvo = eris.ovov.transpose(0,1,3,2)                       # :434
```

No `ovvv` or `vvvv` is stored; those contributions are AO-direct each iteration. `blksize` is computed (`:421`) but only logged (`:422`).

**Amplitude update (`update_amps(mycc, t1, t2, eris)`, `:42-149`).** Calls `_direct_ovvv_vvvv` first (`:52`). `t1`/`t2` are host numpy arrays uploaded with `cupy.asarray` (`:72-73`). The remaining terms are a **mix of host and GPU**: host `lib.einsum`/`np.einsum` (`:61-70`, `:84-97`, `:111-116`, `:128-142`) interleaved with GPU `cupy.einsum(...).get()` (`:74-81`, `:100-108`, `:118-125`, with `_einsum = cupy.einsum` at `:55`). Symmetrisation and division by the denominators happen on the host (`:145-146`).

**AO-direct ladder (`_direct_ovvv_vvvv(mycc, t1, t2)`, `:152-390`; comment "Corresponds to the _add_vvvv_tril function in pyscf.cc.ccsd", `:151`).**
- Rebuilds `SortedMole` and `_VHFOpt` on **every call** (`:153-154`).
- `tau = make_tau_tril(t1, t2)` (`:168`; full `(nocc,nocc,nvir,nvir)` tau on the GPU, then lower-triangle packed, `:392-397`), transformed to the AO basis `x2` of shape `(nocc2, nao, nao)`, `nocc2 = nocc*(nocc+1)//2` (`:157`, `:169-170`); `Ht2ao = cupy.zeros_like(x2)` (`:178`).
- The ladder contraction is a **raw cuBLAS `dgemm`** with manual pointer offsets (`:179-202`):

```python
_dgemm(handle, N, N, jc*nao, nocc2, ic*nao,
       one_ptr, eri.data.ptr, jc*nao, x2_ptr+i0*nao*8, nao2,
       one_ptr, Ht2ao_ptr+j0*nao*8, nao2)                      # :194-196
```
- AO ERI blocks are computed on the GPU by the Rys kernel `int4c2e.libvhf_rys.RYS_fill_int4c2e` when `uniq_l.max() <= int4c2e.LMAX` (`:204-296`): per shell-group pair `eri = cupy.zeros([di,nao,dj,nao])` (`:244`) and `eri_tmp = cp.zeros((nao_pairs, nao_kl_pairs))` (`:253`), screening cutoff passed as `ctypes.c_float(log_cutoff)` (`:277`), then two `fill_symmetric` expansions (`:284`, `:290`). Otherwise a CPU libcint fallback is used: `gto.moleintor.getints4c` + `_ccsd.libcc.CCload_eri`, uploaded with `cupy.asarray(aoblk)` (`:297-326`).
- Loop over all (l, contraction) shell-group pairs (`:331-351`): `contract_vvvv_` (`:337`), then `pppo = contract('prqs,si->prqi', aoblk, orbo)` (`:341`) and per-block downloads into **host** accumulators `wVVoo = np.zeros((nao,nao,nocc,nocc))`, `wVvoO = np.zeros((nao,nao,nocc,nocc))` (`:328-329`, `:342-343`, `:349`).
- Back-transformation and re-upload of the host accumulators (`:356-388`), e.g. `contract('pqji,qb->pbji', cupy.asarray(wVvoO), orbv)` (`:382`); two host `lib.einsum` calls over `(nao,nao,nocc,nocc)` (`:379-380`).

**Contraction engines used:** `contract` (cuTENSOR wrapper, or `cupy.einsum` fallback), `cupy.einsum`, raw cuBLAS `dgemm`, and host `lib.einsum`/`np.einsum`.

**DIIS:** PySCF's host `run_diis` (borrowed at `:440-479`); amplitudes live on the host between iterations.

**Memory requirement, derived from allocations** (FP64, 8 bytes per element; arithmetic is mine):

| Where | Allocation | Size |
|---|---|---|
| GPU, per iteration | `cupy.asarray(t2)` and tau (`:72-73`, `:395-396`) | ≥ 2 × nocc²·nvir² (the "two t2" of the docstring) |
| GPU, per iteration | `x2`, `Ht2ao` (`:177-178`) | 2 × nocc(nocc+1)/2 · nao² |
| GPU, per iteration | `Ht2full` via `_unpack_t2_tril(Ht2ao, nocc, nao)` (`:356`, `:399-404`) | nocc² · nao² |
| GPU, per shell-group pair | `eri` (`:244`) | di · dj · nao², where di, dj are the AO counts of whole (l, contraction) groups — not capped by any memory check |
| GPU, per shell-group pair | `eri_tmp` (`:253`) and its symmetric expansion (`:284`) | nao_pairs · nao_kl_pairs, expanded to nao² · nao_kl_pairs |
| GPU, re-upload | `cupy.asarray(wVvoO)`, `cupy.asarray(wVVoo)` (`:382`, `:386`) | nao² · nocc² each |
| GPU, integral transform | `eri_mo = cp.empty((nao_pairs, nmo2, nmo3))` (`gpu4pyscf/scf/int4c2e.py:115`), expanded to `(nao, nao, nmo2, nmo3)` (`:157-158`), then two contractions (`:159-160`) | ≈ nao² · nocc · nvir for the `ovov` call plus the contraction output; per-kl `eri = cp.zeros((nao_pairs, kl1-kl0))` (`:123`) expanded by `fill_symmetric` (`:154`) |
| Host | `wVVoo`, `wVvoO` (`:328-329`) | 2 × nao² · nocc² |
| Host | t2, t2new, `eris.oooo/ovoo/oovv/ovov` | O(nocc²·nvir²) each |

There is **no VRAM check, no blocking by available memory, and no host fallback** in either routine. On a 6 GB card the binding terms are the shell-group ERI blocks (`di·dj·nao²` and `nao²·nao_kl_pairs`) and the `nao²·nocc·nvir` transform, which put the practical limit at roughly a couple of hundred basis functions *(inference; depends on how the basis groups into (l, contraction) classes)*.

**Is it wired into `to_gpu()`?** No. PySCF declares `to_gpu = lib.to_gpu` on its CCSD class (`pyscf/pyscf/cc/ccsd.py:1499`), and `lib.to_gpu` resolves the target with `import_module(method.__module__.replace('pyscf', 'gpu4pyscf'))` (`pyscf/pyscf/lib/misc.py:1642`). That gives `gpu4pyscf.cc.ccsd`, which does not exist (the directory holds only `ccsd_incore.py`). `pyscf.cc.CCSD(mf).to_gpu()` would therefore fail at import *(inference; not executed)*. The GPU class must be constructed explicitly: `ccsd_incore.CCSD(mf)` (as in `examples/post_HF/18-ccsd.py:21,30`). The upstream test named `test_to_gpu_high_cost` calls `.to_gpu()` on the GPU object itself, which is the identity (`gpu4pyscf/cc/tests/test_ccsd.py:53-60`). `pyscf/pyscf/cc/gccsd.py:293` and `pyscf/pyscf/ci/cisd.py:1138` also declare `to_gpu` with no GPU4PySCF counterpart (there is no `gpu4pyscf/ci`).

**Tests:** `gpu4pyscf/cc/tests/test_ccsd.py` — `test_eris`, `test_ccsd_incore_update_amps`, `test_ccsd_incore_kernel` (energy vs PySCF to 8 decimals, `:45-51`), `test_to_gpu_high_cost`.

### A7.2 Conventional MP2 (`gpu4pyscf/mp/mp2.py`, 404 lines)

- `gpu4pyscf/mp/__init__.py`: `MP2(mf, …)` raises `NotImplementedError` for UHF/GHF (`:8-14`); `RMP2` (`:16-36`) raises for ROHF and returns `dfmp2.DFMP2(..., auxbasis=mf.with_df.auxbasis)` when the reference is density-fitted, else `mp2.RMP2`.
- `WITH_T2 = True` by default (`gpu4pyscf/mp/mp2.py:25`). `kernel` (`:28-73`) loops over occupied `i` with `cupy.einsum` (`:51-67`).
- `_make_eris` (`:148-185`): `eris.ovov = int4c2e.get_int4c2e_ovov(mp.mol, co, cv)` (`:168`, `:182`) — the full `(ov|ov)` is built and held **in VRAM** (same `_ao2mo_general` as CCSD); the comment `# TODO: use cpu memory?` sits at `:181`. A DF reference warns and uses `mp._scf.with_df.ao2mo((co,cv,co,cv))` (`:173-177`).
- `class MP2Base(lib.StreamObject)` (`:228`): `emp2_scs = e_corr_ss/3 + 1.2*e_corr_os` (`:314-317`), `e_tot_scs` (`:323-326`), `to_cpu/to_gpu/device` (`:390-392`). `class RMP2` (`:394-400`), `MP2 = RMP2` (`:402`), `scf.hf.RHF.MP2 = lib.class_as_method(MP2)` (`:404`).
- Reachable via `to_gpu()`: yes by the name rule (`pyscf/pyscf/mp/mp2.py:825` → `gpu4pyscf.mp.mp2.RMP2`).
- No unrestricted conventional MP2, no MP2 gradients, no MP3.

### A7.3 DF-MP2 (`gpu4pyscf/mp/dfmp2.py`, `dfump2.py`, `dfmp2_drivers.py`, `dfmp2_addons.py`, `dfmp2_old.py`)

**Public API.**
- `kernel(mp, mo_energy=None, mo_coeff=None, mo_occ=None, frozen_mask=None, with_t2=None, j2c_decomp_alg=None, j3c_backend=None, fp_type=None, verbose=None)` (`gpu4pyscf/mp/dfmp2.py:29-98`).
- `class DFMP2(MP2Base)` (`:99`), class attributes `j3c_backend`, `with_t2`, `fp_type`, `j2c_decomp_alg`, `force_outcore = False` (placeholder) (`:139-143`); `__init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None, auxbasis=None)` (`:158-168`); `DFRMP2 = DFMP2`. `kernel` raises `RuntimeError('SCF not converged. Current implementation does not support iterative MP2.')` (`:197-200`).
- `class DFUMP2(GPUDFMP2)` (`gpu4pyscf/mp/dfump2.py:99`), calling `dfump2_kernel_one_gpu` (`:74`).
- Defaults in `dfmp2_addons.py`: `CONFIG_J3C_BACKEND = 'bdiv'` (`:42`), `CONFIG_WITH_T2 = False` (`:58`), `CONFIG_FP_TYPE = 'FP64'` (`:65`), `CONFIG_J2C_DECOMP_ALG = 'cd'` (`:82`), `MIN_BATCH_AUX_GPU = 32` (`:93`), `BLKSIZE_AO = 128` (`:94`).
- The auxiliary basis defaults to an MP2-fit set: `make_auxbasis(self.mol, mp2fit=True)` (`gpu4pyscf/mp/dfmp2.py:170-178`). The SCF's Cholesky vectors are **not reused**: `self.with_df = DF(mf.mol, auxbasis=self.auxmol.basis)  # dummy placeholder` (`:168`) and `CONFIG_USE_SCF_WITH_DF … (not implemented)` (`gpu4pyscf/mp/dfmp2_addons.py:49-56`). Three-centre integrals are recomputed.

**Driver actually used: `dfmp2_kernel_one_gpu`** (`gpu4pyscf/mp/dfmp2_drivers.py:45-106`), signature `dfmp2_kernel_one_gpu(mol, aux, occ_coeff, vir_coeff, occ_energy, vir_energy, j3c_backend='bdiv', dtype_cderi=np.float32, t2=None, j2c_decomp_alg='cd', log=None)`:

```python
naux_alloc = naux_cart if j3c_backend == 'bdiv' else naux                 # :58
cderi_ovl_gpu = cp.empty([nocc, nvir, naux_alloc], dtype=dtype_cderi)     # :81
```

The whole `(nocc, nvir, naux)` tensor is in VRAM, sized with the **Cartesian** auxiliary count for the default `bdiv` backend, with no memory check and no fallback. Energies: `e_corr_os = bi1`, `e_corr_ss = bi1 - bi2` (`:94-95`).

**3c2e generation and half-transform** (`gpu4pyscf/mp/dfmp2_addons.py`):
- `get_int3c2e_opt(mol, aux, device_list=None, fac=0.2, log=None)` with the comment "int3c2e is always FP64 in this program" (`gpu4pyscf/mp/dfmp2_drivers.py:26-42`, `:33`).
- `get_j3c_ovl_cart_bdiv_gpu` (`:707-808`): three FP64 caches of `nao_cart*nao_cart*aux_batch_size` (`:748-751`); `intopt.int3c2e_evaluator(cart=True, reorder_aux=True, aux_batch_size=…)` (`:755`); expansion to a dense `[nao_cart, nao_cart, naux_batch]` block (`:781-784`); `contract('uvP, ui -> ivP')` (`:795`) and `contract('ivP, va -> iaP')` (`:798`); result cast into the output dtype (`:802`) or sent to host with `.get(blocking=False)` (`:804`); `stream.synchronize()` per batch (`:778`, `:786`, `:806`). `estimate_j3c_batch(..., prefactor=0.8)` chooses the aux batch (`:644-704`).
- `get_j3c_ovl_gpu_vhfopt` (`:1023-1101`) is the alternative backend with a per-`i` Python loop (`:1092-1096`).
- `get_j2c_decomp_gpu` (`:398-447`): Cholesky with eigendecomposition fallback.
- `decompose_j3c_gpu(streamobj, j2c_decomp, j3c, log=None)` (`:508-591`): `j2c_l = cp.asarray(j2c_decomp['j2c_l'], dtype=dtype, order='F')` (`:541`) then `solve_triangular(j2c_l, j3c.reshape((-1,naux)).T, lower=True, overwrite_b=True).T.reshape(shape)` (`:545`). The triangular solve is done **in the storage dtype**, i.e. in FP32 when `fp_type='FP32'`. An upstream comment notes "probably memory copy occurs due to c-contiguous array?" (`:542`).

**Pair energies: `get_dfmp2_energy_pair_intra(streamobj, cderi_ovl, occ_energy, vir_energy, ss_only=False, t2=None, log=None)`** (`gpu4pyscf/mp/dfmp2_addons.py:1109-1208`):

```python
for i in range(0, nocc):                                        # :1170
    for j in range(0, i + 1):                                   # :1171
        g_ab = cderi_ovl[i] @ cderi_ovl[j].T                    # :1172
        d_ab = occ_energy[i] + occ_energy[j] + d_vv_gpu         # :1173
        t_ab = g_ab / d_ab                                      # :1174
        e_bi1 = (t_ab * g_ab).sum()                             # :1175
        e_bi2 = (t_ab.T * g_ab).sum()                           # :1176
        eng_pair_bi1[i, j] = eng_pair_bi1[j, i] = float(e_bi1)  # :1177
        eng_pair_bi2[i, j] = eng_pair_bi2[j, i] = float(e_bi2)  # :1178
```

That is nocc(nocc+1)/2 iterations, each with one `nvir × naux × nvir` GEMM, four elementwise kernels and **two blocking `float()` syncs**. The same-spin-only branch runs `j < i` with one `float()` (`:1190-1199`); the unrestricted opposite-spin routine `get_dfump2_energy_pair_intra` runs the full `i × j` rectangle with one `float()` per pair (`:1211-1277`, loop at `:1264-1270`). Pair energies are accumulated in float64 numpy arrays (`:1168-1169`) regardless of `fp_type`.

**`fp_type`.** `kernel` maps `np.float32` → `'FP32'`, asserts `fp_type in ['FP64','FP32']` and derives `dtype_cderi` (`gpu4pyscf/mp/dfmp2.py:51-56`). The config docstring says "This option only affects the tensor contraction step… does not affect integral accuracy, j3c storage and cholesky decomposition." (`gpu4pyscf/mp/dfmp2_addons.py:68-69`) and "FP32 is sufficiently accurate for energy evaluation (< 0.1 kcal/mol)… To use TF32, set … `CUPY_TF32=1`" (`:73-76`; also `gpu4pyscf/mp/dfmp2.py:119-125`). **Docstring vs code discrepancy:** the code stores `(ia|P)` in `dtype_cderi` (`gpu4pyscf/mp/dfmp2_drivers.py:81`) and performs the triangular solve in that dtype (`gpu4pyscf/mp/dfmp2_addons.py:541-545`); only the raw three-centre integrals and the Cholesky factorisation are guaranteed FP64. The FP32 path is tested (`gpu4pyscf/mp/tests/test_dfmp2.py:68`).

**`with_t2`.** Allocates `cp.empty((nocc,nocc,nvir,nvir), dtype=dtype_cderi)` using `nocc = mol.nelectron // 2` and `nmo = mo_energy.size` (`gpu4pyscf/mp/dfmp2.py:63-68`); this ignores frozen orbitals — possible shape mismatch for frozen-core + `with_t2` *(uncertain, not executed)*.

**A host-resident driver exists but is unwired.** `dfmp2_kernel_multi_gpu_cderi_cpu(…, ndevice=None, j3c_backend='bdiv', dtype_cderi=np.float32, log=None)` (`gpu4pyscf/mp/dfmp2_drivers.py:182-398`) splits the occupied space into batches of `nocc_batch_max = floor(gpu_mem_avail * 0.4 / (nvir*naux*nbytes))` (`:223`), requires at least 8 occupied orbitals per batch (`:224-227`), keeps batches in `cupyx.empty_pinned` host buffers (`:296`, `:302`), downloads with `cderi_gpu.get(out=cderi_cpu, blocking=False)` (`:314`), and evaluates intra- and inter-batch pair energies through `gpu4pyscf.lib.multi_gpu.map` (`:323`, `:365-366`). The inter-batch routine `get_dfmp2_energy_pair_inter` (`gpu4pyscf/mp/dfmp2_addons.py:1280-1370`) double-buffers host batches on a non-blocking stream (`cderi_ovl_next.set(…, stream=stream_task)`, `:1345-1359`) with two `float()` syncs per pair (`:1367-1368`). A grep shows this driver is referenced only by `gpu4pyscf/mp/tests/test_dfmp2_utilities_large.py:87`; **no class calls it**. Whether it behaves correctly on a single device was not determined.

**`dfmp2_old.py`** (157 lines): the earlier multi-GPU DF-MP2 that does use the SCF `with_df._cderi[device_id]` / `with_df.loop`, with `Lov = cupy.empty((naux_slice, nocc*nvir))` per device and `WITH_T2 = True`; `class DFMP2(mp2.MP2Base)` (`:112`); still tested (`gpu4pyscf/mp/tests/test_mp2.py:84,139,157,165`).

**`to_gpu()`.** `pyscf.mp.dfmp2.DFMP2(mf).to_gpu()` and `pyscf.mp.dfump2.DFUMP2(mf).to_gpu()` are tested upstream (`gpu4pyscf/mp/tests/test_dfmp2.py:86-87`, `gpu4pyscf/mp/tests/test_dfump2.py:92-93`). `pyscf/pyscf/mp/dfmp2_native.py:248` and `dfump2_native.py:236` declare `to_gpu` but there is no `gpu4pyscf/mp/dfmp2_native.py` *(would fail at import — inference)*.

**Verdict on the lead's bullet 1** ("DF-MP2 builds (ia|P) entirely on GPU, needs the whole `(nocc,nvir,naux)` tensor in VRAM for the single-GPU driver, supports `fp_type='FP32'`, pair energies via a Python double loop over i≥j, one small GEMM + a few elementwise kernels + two `float()` syncs per pair"): **confirmed**, with these refinements:
1. The tensor is allocated with the Cartesian auxiliary dimension for the default backend (`dfmp2_drivers.py:58`, `:81`).
2. FP32 covers storage, the triangular solve, the GEMM and the pair sums; raw `int3c2e` and Cholesky stay FP64 (`dfmp2_drivers.py:33`, `dfmp2_addons.py:541-545`, `:749-751`). The upstream docstring understates this.
3. Two `float()` per pair holds for the restricted routine; the same-spin-only and unrestricted opposite-spin routines use one.
4. There is no memory check or out-of-core fallback in the wired path; the pinned-host driver is test-only.
5. The SCF CDERI is not reused; integrals are recomputed with an MP2-fit auxiliary basis.

Bullet 2 (`gpu4pyscf/df/df.py`) is corrected at the top of this file and in A4.2.

### A7.4 `gpu4pyscf/lno/` — GPU LNO-CCSD (present in the tree, **not listed in FEATURES**)

`gpu4pyscf/lno/bridge.py` (344 lines) defines `class LNOCCSD(forge_lnoccsd.LNOCCSD)` (`:119`), which "subclasses PySCF-forge's LNOCCSD and overrides the four GPU computational stages. It does not patch the original PySCF or PySCF-forge objects" (`:3-6`); it therefore requires pyscf-forge's `pyscf.lno` (the test uses `pytest.importorskip('pyscf.lno')`). Constructor: `__init__(self, mf, lo_coeff, frag_lolist, *, lno_type=None, lno_thresh=None, frozen=None, eri_mode='full', mp2_rdm_workspace_mib=512, global_ovl_workspace_mib=256, global_ovl_host_scratch_mib=256, ao2mo_workspace_mib=256, ao2mo_ao_block_mib=96, ao2mo_host_scratch_mib=1024, ao2mo_max_full_gib=16, df_algorithm='blocked-eri', df_tmp_mib=384, df_virtual_block=16, device_memory_fraction=0.65, strict_convergence=False)` (`:134-143`). Scope: "Only real, molecular, closed-shell RHF and CCSD (not CCSD(T)) are supported" (`:132`); `kernel` raises `NotImplementedError('CCSD(T) is not implemented')` (`:183-184`) and rejects `prune_lno_basis` and non-`'1h'` LNO types (`:185-188`). It overrides `ao2mo` (`:204`), `make_lo_rdm1_occ/vir` (`:214-234`) and `impurity_solve` (`:236-323`), estimates VRAM with `estimate_gpu_working_bytes` (`:94-114`) and raises `MemoryError` when the estimate exceeds free memory × fraction (`:293-297`). `gpu4pyscf/lno/solver.py` (428 lines) holds `@dataclass FixedLAS` (`:20-31`) and `class RestrictedCCSD` (`:43`): all tensors `cp.float64` (`:55-58`), contractions through `cp.einsum(pattern, *args, optimize=True)` (`:103-104`), intermediates Foo/Fvv/Fov/Loo/Lvv/Woooo/Wvvvv/Wvoov/Wvovo (`:107-286`), a DF-blocked `vvvv` ladder `_df_blocked_eri` (`:180-224`; slabs `left[a0*nv:a1*nv,:] @ right`, default virtual block 16 and 384 MiB temporary), `contract_Wvvvv_tau` exploiting i≥j symmetry (`:226-260`), `update_amps` following "PySCF 2.13 rccsd.update_amps, non-CC2 branch" (`:297-357`), and `solve(fixed, t1_init, t2_init, *, conv_tol=1e-9, conv_tol_normt=1e-7, max_cycle=100, diis_space=6, diis_start_cycle=1, level_shift=0.0, verbose=0, log=None)` (`:359-428`) with `gpu4pyscf.lib.diis.DIIS(incore=True)` (`:384`) — amplitudes and all ERI blocks including `ovvv` are in VRAM. Supporting modules: `lno/ao2mo.py` (291 lines; streams the host `with_df.loop()` CDERI, GPU GEMM transform, host/HDF5 scratch, pageable `cp.asarray`/`cp.asnumpy` transfers; `fragment_ao2mo(mcc, mo_coeff=None, *, eri_mode='full', workspace_mib=256, ao_block_mib=96, host_scratch_mib=1024, max_full_gib=16)`, `:191-275`), `lno/global_ovl.py` (208 lines; `transform_ovl`, `build_global_eris` → host or HDF5 `ovL`, `:132-195`), and `lno/mp2_rdm.py` (144 lines; `make_one_hole_density_pair(eris, moeocc, moevir, uocc, *, workspace_mib=512, occupied_block=None)`, `:48-144`, which raises `MemoryError` rather than fall back to the CPU). This is the only CC code in the tree with explicit VRAM budgeting, and the only DF-based CC. Not reachable through `to_gpu()`; it must be constructed explicitly.

### A7.5 `gpu4pyscf/fci/`

`gpu4pyscf/fci/direct_spin1.py` (564 lines) is a GPU determinant FCI solver. `fci.solver(mol=None, singlet=False, symm=None)` raises `NotImplementedError` for spin-adapted or symmetry-adapted requests (`gpu4pyscf/fci/__init__.py:18-23`). The sigma build is an inline CUDA `RawKernel` (`TILE = 32`, `gpu4pyscf/fci/direct_spin1.py:27-…`); public functions `contract_2e(eri, ci0, norb, nelec, link_index=None)` (`:225`) and `make_rdm12` (`:267`). `davidson1` (`:322-446`) is an "In-core GPU Davidson solver. Host-memory and disk spill are unsupported." (`:325`) and raises `MemoryError` when the subspace exceeds `get_avail_mem()` (`:346-353`). `class FCISolver(direct_spin1.FCISolver)` (`:449`) keeps `hdiag`/`absorb_h1e` on the CPU (`:477-482`), CI vectors in `cp.float64` (`:509-512`) and computes `make_rdm1` through the CPU parent (`:553-557`). Reachable by the name rule (`pyscf/pyscf/fci/direct_spin1.py:1098` → `gpu4pyscf.fci.direct_spin1.FCISolver`).

### A7.6 `gpu4pyscf/mcscf/`

`gpu4pyscf/mcscf/__init__.py` exports only `DFCASCI` and `DFCASSCF`. `mcscf/casci.py` (133 lines) defines `class _CASCI(cpu_casci.CASCI)` (`:65-133`): restricted HF/KS references only (UHF/ROHF/GHF raise, `:80-98`), GPU `FCISolver` (`:101-103`), `get_h2eff` raises 'CASCI integral backend is not configured' unless mixed with DF (`:121-122`), canonicalisation/natural orbitals not implemented (`:126-129`). `mcscf/casscf.py` (295 lines) defines `_ERIS` (`:34-44`), `gen_g_hdiag` (`:47`), `build_rotation_matrix` (`:91`), `kernel` (`:131`) and `class _CASSCF(cpu_mc1step.CASSCF)` (`:216`) — a diagonal-Hessian orbital optimiser (matching `FEATURES:49-50`), no frozen orbitals (`:230`), `ao2mo` raising 'CASSCF integral backend is not configured' (`:253-254`). `mcscf/df.py` (121 lines) supplies the integral backend: `class _DFCAS` (`:45-82`; `get_h2eff` through `self.with_df.ao2mo(mo_coeff)` then `.get()`, `:65`), `class DFCASCI(_DFCAS, _CASCI)` (`:83-89`), `class DFCASSCF(_DFCAS, _CASSCF)` (`:90-106`) and a module-level `from_cpu(mc)` (`:109-121`). PySCF DF-CASCI/DF-CASSCF objects are therefore reachable through `to_gpu()` (tested in `gpu4pyscf/mcscf/tests/test_df_casci.py:80-98`, skipped for PySCF < 2.12); **non-DF** CASCI/CASSCF are not (`pyscf/pyscf/mcscf/mc1step.py:1330` maps to the non-existent `gpu4pyscf.mcscf.mc1step`; inference). No state-averaging helpers, NEVPT2, or CASSCF gradients were found.

### A7.7 `gpu4pyscf/gw/` (present, **not listed in FEATURES**)

`gpu4pyscf/gw/gw_ac.py` (1396 lines): "Spin-restricted G0W0 method based on the analytic continuation scheme, on one GPU. This implementation has N^4 scaling." (`:19-22`); `@cp.fuse()` elementwise helpers (`:51-80`); `get_sigma` (`:336`) and `get_sigma_outcore` (`:568`); `class GWAC(lib_cpu.StreamObject)` (`:946`) with `to_cpu`/`to_gpu = utils.*` (`:1394-1395`); built on `gpu4pyscf.df.DF` and `contract` from `lib.cutensor`. `gpu4pyscf/gw/rpa.py` (660 lines): `get_rpa_ecorr` (`:137`), `get_rpa_ecorr_outcore` (`:177`), `class RPA` (`:413`). Periodic versions: `gpu4pyscf/pbc/gw/krgw_ac.py`, `krpa.py`. No float32/complex64 in these files (grep). PySCF's `gw/*.py` declare no `to_gpu`, so these are GPU-native classes only.

### A7.8 `gpu4pyscf/tdscf/`

`tdscf/rhf.py` (861 lines): `class TDBase(lib.StreamObject)` (`:377`, `to_gpu = utils.to_gpu`, `to_cpu = NotImplemented`, `:378-380`), `gen_tda_operation(td, mf, fock_ao=None, singlet=True, wfnsym=None)` (`:290`), `class TDA` (`:550`; kernel calls `lr_eigh`, `:659`), `gen_tdhf_operation` (`:708`), `class TDHF` (`:759`; kernel calls `real_eig`, `:827`). `tdscf/rks.py`: `TDA` (`:30`), `TDDFT` (`:55`), `CasidaTDDFT` (`:62`). `tdscf/uhf.py`: `TDA` (`:780`), `SpinFlipTDA` (`:928`), `TDHF` (`:1520`), `SpinFlipTDHF` (`:1615`). `tdscf/uks.py`: `TDA` (`:33`), `TDDFT` (`:42`), `CasidaTDDFT` (`:49`). Eigen-solvers live in `tdscf/_lr_eig.py` and `tdscf/_krylov_tools.py` (both carry an optional `single` flag, see A8). `tdscf/ris.py` (1636 lines) is TDDFT-ris: `class RisBase` (`:728`), `TDA` (`:1144`), `TDDFT` (`:1349`), `StaticPolarizability` (`:1552`), **single precision by default** (`single: bool = True`, `:735`). Gradients and NACs are in `grad/td*.py`, `df/grad/td*.py`, `nac/`. Reachable by the name rule for the standard classes (`pyscf/pyscf/tdscf/rhf.py:932,1080,1289`, `pyscf/pyscf/tdscf/uhf.py:804,1004`).

### A7.9 pyscf-forge (`vendor/repositories/pyscf-forge`, commit 808ec98)

Top-level packages under `pyscf/`: afqmc, csf_fci, dh, dsrg_mrpt2, gbci, grad, lib, lno, lrdf, mcdcft, mcscf, msdft, nac, nonorthogonal, occri, pbc, prop, pv, scf, sfnoci, sftda, siso, soscf, tdscf, xppcm.

- **Coupled cluster:** only local CC on the **CPU** — `pyscf-forge/pyscf/lno/lnoccsd.py` (`MODIFIED_CCSD(ccsd.CCSD)` `:118`, `MODIFIED_DFCCSD(dfccsd.RCCSD)` `:390`, `impurity_solve(…, ccsd_t=False, …)` `:484`, `class LNOCCSD(LNO)` `:614`, `_max_las_size_ccsd_t = 1000` `:618`, `self.ccsd_t = False` `:634`), plus `lnoccsd_t.py`, `ulnoccsd.py`, `ulnoccsd_t.py`, `make_lno_rdm1.py`. It is the parent class of GPU4PySCF's `lno.LNOCCSD`. There is **no CuPy-based CC** in pyscf-forge.
- **GPU-related:** `pyscf-forge/pyscf/afqmc/__init__.py:1-25` (JAX-backed AFQMC, optional `jax[cuda12/13]`); `pyscf-forge/pyscf/tdscf/ris.py:1981-1992` imports `gpu4pyscf.df.grad.tdrks_ris` / `gpu4pyscf.nac.tdrks_ris` for gradients/NAC and has a `single=True` float32 option on the CPU (`:236`, `:266`, `:1009`, `:1048`).
- **`to_gpu` declarations:** `pyscf-forge/pyscf/mcscf/fci_gas.py:1439-1442` raises `NotImplementedError`; `pyscf-forge/pyscf/msdft/noci.py:418` and `pyscf-forge/pyscf/pbc/pwscf/krks.py:419` set `to_gpu = lib.to_gpu` but no GPU4PySCF counterpart module was found *(would fail by the name rule; not verified further)*.
- **Double hybrids:** `pyscf-forge/pyscf/dh` (`dh.py`, `rdfdh.py`, `udfdh.py`) — CPU only.


## A8. Reduced / mixed precision inventory

**Method.** Case-sensitive and insensitive greps for `float32`, `FP32`, `fp_type`, `single`, `complex64`, `TF32`, `CUPY_TF32`, `'f4'`, `c_float`, and `float ` over `gpu4pyscf/**/*.py` (excluding tests and the SYCL `cupy` facade) and over all C/CUDA sources in `gpu4pyscf/lib/`. Not audited line by line: `lib/pbc/*` (21 files with `float`) and `lib/multigrid/*` (14 files) beyond the lines cited below. `lib/cusolver.py` belongs to another slice and was only grepped.

**Three distinct categories exist:** (1) float32 *screening metadata* around FP64 integrals — always on; (2) genuine single-precision arithmetic — opt-in everywhere except TDDFT-ris; (3) vendor-library precision controls exposed by the optional cuEST wrapper.

| Location | What is single / mixed | Purpose | On by default? |
|---|---|---|---|
| `gpu4pyscf/scf/jk.py:505,652,812` | `dm_cond = cp.log(... + 1e-300).astype(np.float32)` | log-scale density bound for quartet screening | yes (always) |
| `gpu4pyscf/scf/jk.py:532,701,840`; `:1089`; `:1108-1110` | `_diffuse_exps`, `q_out`, diffuse exps/coefs, `s_out` as float32 | Schwarz / distance estimators | yes |
| `gpu4pyscf/scf/j_engine.py:126,277,306` | `dm_cond`, `tile_max = cp.full(…, -700., dtype=np.float32)` | J-engine screening | yes |
| `gpu4pyscf/grad/rhf.py:114-115`; `gpu4pyscf/grad/tdrhf.py:419,421`; `gpu4pyscf/hessian/rhf.py:309-310,545,547` | float32 density conditions | screening in derivative integrals | yes |
| `gpu4pyscf/scf/int4c2e.py:147`; `gpu4pyscf/cc/ccsd_incore.py:277` | `ctypes.c_float(log_cutoff)` | cutoff argument of `RYS_fill_int4c2e` | yes |
| `gpu4pyscf/pbc/scf/j_engine.py:177,378,402-404,456,478,500,521,542`; `gpu4pyscf/pbc/scf/rsjk.py:297,337,676,708,955,984,1689-1691,1758,1779,1800`; `gpu4pyscf/pbc/df/ft_ao.py:247-248`; `gpu4pyscf/pbc/df/int3c2e.py:333-334,372-373,377`; `gpu4pyscf/pbc/gto/int1e.py:479-480`; `gpu4pyscf/pbc/dft/multigrid.py:1076-1077,1148,1150,1152`; `gpu4pyscf/pbc/dft/multigrid_v3.py:592,595-596,660-661,763,777-778,884,905` | float32 estimators / conditions / pair data | periodic screening | yes |
| `gpu4pyscf/lib/gvhf-rys/vhf.cuh:113-116` | `float *q_cond; float *s_estimator; float *dm_cond; float cutoff;` | kernel-side screening struct | yes |
| `gpu4pyscf/lib/gvhf-rys/create_tasks.cu` (e.g. `:283-305`), `nr_sr_estimator.cu`, `nr_sr_estimator.c` | float screening arithmetic incl. geometry | task generation, short-range estimator | yes |
| `gpu4pyscf/lib/gvhf-rys/rys_constant.cu:131` | `__constant__ float c_div_nf[]` | index helper (used at `fill_int3c2e.cu:233-234`, `contract_int3c2e.cu:70,101,299,519`, `fill_int4c2e.cu:301-303,327`) | yes |
| `gpu4pyscf/lib/gvhf-rys/rys_contract_jk.cu:34-35,344-345,354-355`; `rys_contract_k.cu:38-39,573-574,583-584`; `rys_contract_j.cu:35-36,507-508,838-839`; `fill_int4c2e.cu:34,45-47,59,85,377-379`; `unrolled_kernels.cuh:28-29,61-62` | float screening pointers in kernel signatures | quartet screening; integral values and accumulation are `double` | yes |
| `gpu4pyscf/lib/gvhf-md/md_j.cuh:63-66`; `md_contract_j.cu:81,148-149,414,488-489,939-971` | `qd_ij_max`, `qd_kl_max`, `q_cond`, `cutoff` as float | McMurchie–Davidson J screening | yes |
| `gpu4pyscf/mp/dfmp2.py:51-56`; `gpu4pyscf/mp/dfump2.py` (same pattern); `gpu4pyscf/mp/dfmp2_addons.py:65` (`CONFIG_FP_TYPE = 'FP64'`), `:541-545`; `gpu4pyscf/mp/dfmp2_drivers.py:81` | `fp_type='FP32'`: (ia\|P) storage, triangular solve, pair GEMM and pair sums in float32; raw `int3c2e`, Cholesky and the pair-energy accumulator are float64 (`dfmp2_drivers.py:33`, `dfmp2_addons.py:749-751`, `:1168-1169`) | halve VRAM and use fast SGEMM | **no** (opt-in; drivers' own default argument is `dtype_cderi=np.float32` but the class passes FP64) |
| `gpu4pyscf/mp/dfmp2.py:122-123`; `gpu4pyscf/mp/dfmp2_addons.py:75-76` | TF32 via environment variable `CUPY_TF32=1` (documentation only; a grep found no other TF32 reference in the package) | tensor-core SGEMM | no (external CuPy switch) |
| `gpu4pyscf/tdscf/ris.py:735` (`single: bool = True`), `:772`, `:780-783`, `:892`, `:214` (`P_dtype`), `:284` (`get_eri2c_inv_lower(..., dtype=cp.float32)`), `:852,867`, `:897`, `:984` | whole TDDFT-ris response (fitted integrals, dipoles, diagonal, Krylov vectors) in float32 | speed/memory for approximate excited states | **yes** |
| `gpu4pyscf/tdscf/_krylov_tools.py:205,568,736,1136` (`single=False`), `:301-302,604-608,876-877,1173-1177` | Krylov solvers with optional float32 work arrays | used by ris | no (flag) |
| `gpu4pyscf/tdscf/_lr_eig.py:1162,1370` (`single=False`), `:1204,1229,1231,1416,1451,1457` | optional float32 in LR eigen-solvers | same | no (flag) |
| `gpu4pyscf/pbc/dft/multigrid_v2.py:59-65`, `:905-909`, `:1087`, `:1253` | `use_float_precision` chosen from the density-matrix dtype; complex64 pairing | single-precision multigrid collocation | no (follows input dtype; float64 by default) |
| `gpu4pyscf/lib/multigrid/multigrid_v2/drivers.cu:67,76,89-90,99-100` | `evaluate_density_driver<float, …>` template instantiations | kernels backing the row above | no |
| `gpu4pyscf/lib/multigrid/multigrid_v3/eval_density_v2.cu:79-82,139-141,165-176` | float geometry / cutoff arithmetic | multigrid screening | yes |
| `gpu4pyscf/properties/eda.py:661` | `mass_i` float32 | incidental | yes (irrelevant) |
| `gpu4pyscf/lib/cuest_wrapper.py:623-632`, `:637-646`, `:790-813`, `:883-906`, `:979-997`, `:1425-1624`, `:1772-1818` | pass-through `additional_precision_control_parameters` to NVIDIA cuEST: `…FFLOAT_USAGE_MODE`, `…JIT_USAGE_MODE`, `…THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_USAGE_MODE` / `…MANTISSA_BIT_COUNT`, `…DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT` / `…INT8_MODULUS_COUNT`, `…DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_*`, `…POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_*`, `…NONLOCALXCPOTENTIAL…FFLOAT_USAGE_MODE` | vendor mixed-precision / fixed-point emulation for DF-J, DF-K, XC, NLC | **no**: the wrapper is opt-in (`apply_cuest_wrapper(method)`, `:6432`), starts with `self._additional_precision_control_parameters = {}` (`:5457`) and forces `CUEST_NATIVE_FP64_MATH_MODE` (`:5496-5499`); `"default"` math mode is selectable (`:5521-5522`) |

Notes on the cuEST row: `cuest` is an external closed library (`import cuest.bindings as ce`, `gpu4pyscf/lib/cuest_wrapper.py:30`); the wrapper is referenced only by itself and `gpu4pyscf/lib/tests/test_cuest_wrapper.py`. The semantics and accuracy of the fixed-point / INT8 / "FFLOAT" modes **cannot be determined from this repository**. The wrapper also sets `maximum_workspace_bytes = 10 * 1000**3` (`:5455`), i.e. it assumes a 10 GB workspace before clamping to free memory (`:966`, `:1401`).

**Places that are FP64-only (no reduced precision available):**

- **Direct J/K:** integral evaluation and Fock accumulation are `double`; only the screening inputs are float (rows above).
- **DF build / 3c2e integrals:** "int3c2e is always FP64 in this program" (`gpu4pyscf/mp/dfmp2_drivers.py:33`); no float32 match in any `gpu4pyscf/df/*.py`.
- **XC:** every kernel in `gpu4pyscf/lib/gdft` is double; `assert rho.dtype == np.float64` (`gpu4pyscf/dft/numint.py:1840`, `:1850`); libxc outputs float64 (`gpu4pyscf/dft/libxc.py:170-187`).
- **Conventional MP2 / 4c2e transform:** `gpu4pyscf/scf/int4c2e.py:115,123` default-dtype (float64) allocations.
- **CCSD:** no float32 in `gpu4pyscf/cc/ccsd_incore.py`; the ladder is a hard-coded `dgemm` (`:179`).
- **LNO-CCSD:** explicit `cp.float64` throughout (`gpu4pyscf/lno/solver.py:55-58`); non-float64 inputs are rejected (`gpu4pyscf/lno/bridge.py:68-71`).
- **FCI:** CI vectors `cp.float64` (`gpu4pyscf/fci/direct_spin1.py:509-512`).
- **GW / RPA:** no float32/complex64 match.
- **Eigensolver:** no float32 match in `gpu4pyscf/lib/cusolver.py` by grep (file not inspected in this slice).

**Bottom line.** Outside TDDFT-ris, GPU4PySCF has exactly one user-facing reduced-precision switch for energies (DF-MP2 `fp_type`), no mixed-precision SCF, no FP32 XC, no FP32 J/K, and no error-compensation scheme (no Kahan / FP32-bulk-plus-FP64-correction split) anywhere in the slice examined.


## A9. Method coverage table (GPU4PySCF as vendored)

**Version:** `gpu4pyscf/__init__.py:15` `__version__ = '1.9.1'`; vendored commit d8f6701925192ce86b44b1d5caf91c1044d7a0e7 (`vendor/MANIFEST.json`).

**How "reachable via `to_gpu()`" was judged.** `pyscf.lib.to_gpu` (`pyscf/pyscf/lib/misc.py:1616-1661`) does `mod = import_module(method.__module__.replace('pyscf', 'gpu4pyscf'))` (`:1642`); uses `mod.from_cpu(method)` if present (`:1643-1646`); otherwise `cls = getattr(mod, method.__class__.__name__)` (`:1650`), `cls.from_cpu` if present (`:1652-1653`), else `method.view(cls)` (`:1655`). GPU4PySCF back-ports this function for older PySCF (`gpu4pyscf/_patch_pyscf.py:239-299`). "yes" below means the PySCF class declares or inherits `to_gpu` **and** a same-named module and class exist in GPU4PySCF — a static inference, not executed — unless "tested" is stated. On GPU objects `to_gpu` is the identity (`gpu4pyscf/lib/utils.py:113-114`).

| Family | Status | Module path(s) verified | Reachable via `to_gpu()`? | Notes |
|---|---|---|---|---|
| RHF | present | `gpu4pyscf/scf/hf.py:1602` | yes (name rule) | `FEATURES:3-4` "Restricted, restricted open-shell, unrestricted and generalized HF (RHF, ROHF, UHF and GHF)"; direct and DF (`FEATURES:7`) |
| UHF | present | `gpu4pyscf/scf/uhf.py:229` | yes (name rule) | |
| ROHF | present | `gpu4pyscf/scf/rohf.py:94` | yes (name rule) | no gradients (`:113`), no X2C (`:110`), no stability (`:111`) |
| GHF | present | `gpu4pyscf/scf/ghf.py:129` | yes (name rule) | `newton = NotImplemented` (`:138`) |
| RKS | present | `gpu4pyscf/dft/rks.py:331` | yes (name rule) | `FEATURES:15` "LDA, GGA, meta-GGA, hybrid and range-separated hybrid functionals via LibXC"; VV10 (`FEATURES:16`) |
| UKS | present | `gpu4pyscf/dft/uks.py:99` | yes (name rule) | |
| ROKS | present | `gpu4pyscf/dft/roks.py:20` | yes (name rule) | no gradients (`:33`) |
| GKS | present | `gpu4pyscf/dft/gks.py:117` | unknown | GPU class sets `to_gpu = NotImplemented` with the normal line commented out (`:119-120`); no gradients (`:153`); multi-collinear (`FEATURES:18`) |
| Low-memory RHF/RKS | present | `gpu4pyscf/scf/hf_lowmem.py`, `gpu4pyscf/dft/rks_lowmem.py:33` | no (GPU-only class) | direct SCF only; no DF/SOSCF/X2C (`rks_lowmem.py:43-48`) |
| DF-HF / DF-KS (R, U, RO, G) | present | `gpu4pyscf/df/df_jk.py:38` (`density_fit(mf, auxbasis=None, with_df=None, only_dfj=False)`), `:83`; `gpu4pyscf/df/df.py:45` | yes (`pyscf/pyscf/df/df_jk.py:275-277`: `self.undo_df().to_gpu().density_fit()`) | `README.md:196` "Density fitting scheme up to ~168 atoms with def2-tzvpd basis, bounded by CPU memory;" |
| SOSCF, GDM, smearing | present | `gpu4pyscf/scf/soscf.py`, `gdm.py`, `smearing.py` (`from_cpu` `:282`) | yes for smearing; others via the SCF object | `FEATURES:8,9,14` |
| DFT+U, constrained DFT | present | `gpu4pyscf/dft/rkspu.py`, `ukspu.py`, `ucdft.py` | unknown | `FEATURES:19,20` |
| MP2 (restricted, conventional) | experimental | `gpu4pyscf/mp/mp2.py:394` | yes (name rule; `pyscf/pyscf/mp/mp2.py:825`) | `FEATURES:44` "Restricted MP2"; (ov\|ov) in VRAM |
| MP2 (unrestricted, conventional) | absent | `gpu4pyscf/mp/__init__.py:8-14` raises | no | |
| DF-MP2 (restricted) | experimental | `gpu4pyscf/mp/dfmp2.py:99` | yes — tested (`gpu4pyscf/mp/tests/test_dfmp2.py:86-87`) | `FEATURES:45` "Restricted and unrestricted density-fitted MP2" |
| DF-MP2 (unrestricted) | experimental | `gpu4pyscf/mp/dfump2.py:99` | yes — tested (`gpu4pyscf/mp/tests/test_dfump2.py:92-93`) | |
| SCS / frozen-core DF-MP2 | experimental | `gpu4pyscf/mp/mp2.py:314-317` | as above | `FEATURES:46` "Frozen-core and spin-component-scaled density-fitted MP2" |
| MP2 gradients, MP2 densities | absent | no `grad/mp2*` in `gpu4pyscf/grad` | no | |
| MP3 / MP4 | absent | — | no | |
| CCSD (restricted) | experimental | `gpu4pyscf/cc/ccsd_incore.py:509` | **no** (maps to non-existent `gpu4pyscf.cc.ccsd`; inference) | `FEATURES:47` "In-core restricted CCSD, including frozen orbitals" |
| UCCSD, GCCSD, DF-CCSD | absent | `gpu4pyscf/cc/ccsd_incore.py:515-516` (DF warning) | no | |
| CCSD(T) | absent | `gpu4pyscf/cc/ccsd_incore.py:481-493` (`ccsd_t = NotImplemented`) | no | also rejected in LNO (`gpu4pyscf/lno/bridge.py:183-184`) |
| CC lambda, RDMs, gradients | absent | `gpu4pyscf/cc/ccsd_incore.py:481-500` | no | |
| EOM-CCSD (IP/EA/EE/SF) | absent | `gpu4pyscf/cc/ccsd_incore.py:481-493` | no | |
| LNO-CCSD | present, undocumented in FEATURES | `gpu4pyscf/lno/bridge.py:119`, `gpu4pyscf/lno/solver.py:43` | no (explicit GPU class) | needs pyscf-forge `pyscf.lno`; closed-shell, DF-RHF, no (T) (`bridge.py:132`) |
| CISD | absent | no `gpu4pyscf/ci` | no (`pyscf/pyscf/ci/cisd.py:1138` declares it; no target) | |
| FCI | experimental | `gpu4pyscf/fci/direct_spin1.py:449` | yes (name rule; `pyscf/pyscf/fci/direct_spin1.py:1098`) | `FEATURES:48` "GPU direct-spin1 FCI solver"; in-core only |
| CASCI | experimental, DF only | `gpu4pyscf/mcscf/df.py:83`, `gpu4pyscf/mcscf/casci.py:65` | yes for DF objects — tested (`gpu4pyscf/mcscf/tests/test_df_casci.py:80-98`); non-DF no | `FEATURES:49-50` "Density-fitted CASCI and diagonal-Hessian CASSCF for restricted HF/KS references" |
| CASSCF | experimental, DF only | `gpu4pyscf/mcscf/df.py:90`, `gpu4pyscf/mcscf/casscf.py:216` | yes for DF objects (`from_cpu`, `mcscf/df.py:109`); non-DF no | no frozen orbitals (`casscf.py:230`); no gradients |
| NEVPT2 / CASPT2 / MRPT | absent | — | no | |
| DMRG | absent | — | no | |
| CIS / TDA / TDHF / TDDFT | present | `gpu4pyscf/tdscf/rhf.py:550,759`; `rks.py:30,55,62`; `uhf.py:780,1520`; `uks.py:33,42,49` | yes (name rule; `pyscf/pyscf/tdscf/rhf.py:932,1080,1289`, `uhf.py:804,1004`) | `FEATURES:27-29`; `README.md:199` "Hessian of TDDFT is not supported;" |
| Spin-flip TDA/TDDFT | present | `gpu4pyscf/tdscf/uhf.py:928,1615` | unknown | `FEATURES:31-32` |
| TDDFT-ris | present | `gpu4pyscf/tdscf/ris.py:1144,1349` | no (GPU-native class) | `FEATURES:33-34`; float32 by default |
| ADC | absent | — | no | |
| GW (G0W0-AC), RPA | present, undocumented in FEATURES | `gpu4pyscf/gw/gw_ac.py:946`, `gpu4pyscf/gw/rpa.py:413`, `gpu4pyscf/pbc/gw/krgw_ac.py`, `krpa.py` | no (PySCF `gw` declares no `to_gpu`) | single GPU, N^4 (`gw_ac.py:19-22`) |
| PBC HF/DFT, Γ point | present | `gpu4pyscf/pbc/scf/hf.py:400`, `gpu4pyscf/pbc/dft/rks.py:250` | yes (name rule) | `FEATURES:67` "RHF, UHF, RKS and UKS at the Gamma point and with k-point sampling" |
| PBC HF/DFT, k-points | present | `gpu4pyscf/pbc/scf/khf.py:750`, `gpu4pyscf/pbc/dft/krks.py:191` | yes (name rule) | GDF, multigrid, RSJK/AFT (`FEATURES:71-75`) |
| PBC GHF / GKS | present | `gpu4pyscf/pbc/scf/ghf.py:158`, `gpu4pyscf/pbc/dft/gks.py:108` | yes (name rule) | `FEATURES:68-69` |
| PBC ROHF / KROHF | absent | no `pbc/scf/rohf.py`, `krohf.py` | no | |
| PBC post-HF (KMP2, KCCSD) | absent | — | no (PySCF declares `to_gpu`; no target) | only `pbc/gw` |
| Nuclear gradients: RHF, UHF, RKS, UKS (direct + DF) | present | `gpu4pyscf/grad/rhf.py:580`, `uhf.py:75`, `rks.py:834`, `uks.py:418`; `gpu4pyscf/df/grad/` | yes (name rule) | `FEATURES:55-56` |
| Nuclear gradients: ROHF, ROKS, GHF, GKS | absent | `scf/rohf.py:113`, `dft/roks.py:33`, `dft/gks.py:153` | no | |
| Nuclear gradients: TDA/TDHF/TDDFT, ris, spin-flip | present | `gpu4pyscf/grad/tdrhf.py` (`from_cpu` `:709`), `tdrks.py`, `tduhf.py`, `tduks.py`, `tduks_sf.py`, `tdrks_ris.py` | yes for standard TD classes | `FEATURES:30` |
| Nuclear gradients: MP2, CCSD, CASSCF | absent | — | no | |
| PBC gradients / stress | present | `gpu4pyscf/pbc/grad/` (rhf, uhf, rks, uks, krhf, kuhf, krks, kuks, krks_stress, …) | unknown | `FEATURES:72-76` |
| Hessians: RHF, UHF, RKS, UKS (direct + DF) | present | `gpu4pyscf/hessian/rhf.py:952`, `rks.py:3962`, `uhf.py`, `uks.py`; `gpu4pyscf/df/hessian/` | yes (name rule) | `FEATURES:55`; PBC numerical Γ only (`FEATURES:86`) |
| Geometry optimisation | present | `gpu4pyscf/geomopt/ase_solver.py:114`, `gpu4pyscf/tools/ase_interface.py` | n/a | `FEATURES:118-119` geomeTRIC, `FEATURES:122` ASE; geomeTRIC driver itself not located in this clone (uncertain where it lives) |
| Properties | present, partly experimental | `gpu4pyscf/properties/` (c6, eda, ir, polarizability, raman, shielding), `gpu4pyscf/pop/esp.py`, `gpu4pyscf/qmmm/` (chelpg, hirshfeld, mbis) | n/a | `FEATURES:103-113`; polarizability, IR, Raman, NMR, EDA marked "(experimental)" |
| Solvent: PCM family | present | `gpu4pyscf/solvent/pcm.py` (`from_cpu` `:470`), `solvent/grad/`, `solvent/hessian/`, `solvent/tdscf/pcm.py` (`from_cpu` `:303`) | yes (`from_cpu`) | `FEATURES:91` "C-PCM, COSMO, IEF-PCM and SS(V)PE" |
| Solvent: SMD | present | `gpu4pyscf/solvent/smd.py` (`from_cpu` `:122`) | yes (`from_cpu`) | `FEATURES:93`; semi-analytical Hessian (`FEATURES:62`) |
| X2C (sf-X2C1e, X2C1e-GHF) | present, undocumented in FEATURES | `gpu4pyscf/x2c/sfx2c1e.py:38,48`, `gpu4pyscf/x2c/x2c.py:258,280`; `gpu4pyscf/pbc/x2c/` | unknown (PySCF files declare `to_gpu`; class mapping not checked) | not available for ROHF (`scf/rohf.py:110`) |
| Four-component (DHF/DKS) | absent | — | no (PySCF `scf/dhf.py`, `dft/dks.py` declare it; no target) | |
| ECP | present | `gpu4pyscf/gto/ecp.py`, `gpu4pyscf/lib/ecp/` | via the SCF object | `FEATURES:58` |
| Spin–orbit coupling | only through spin-orbital X2C1e GHF | `gpu4pyscf/x2c/x2c.py:151,280` | unknown | no dedicated SOC module found (not searched exhaustively — uncertain) |
| Semi-empirical | present | `gpu4pyscf/sem/` (scf, grad, dmp, integral, gto, data) | n/a | `FEATURES:129-130` PM6 only |
| QM/MM | present | `gpu4pyscf/qmmm/itrf.py:61`, `gpu4pyscf/qmmm/pbc/` | yes (name rule) | `FEATURES:96-97`; periodic "(experimental)" |
| Dispersion, gCP, 3c composites | present | `gpu4pyscf/dispersion/` (dftd3, dftd4, gcp), `gpu4pyscf/scf/dispersion.py`, `gpu4pyscf/drivers/dft_3c_driver.py` | n/a | `FEATURES:21-22`; needs optional pyscf-dispersion |
| NAC, surface hopping | present | `gpu4pyscf/nac/`, `gpu4pyscf/md/` | partly (`nac/tdrhf.py:662`) | `FEATURES:35-36,123` |
| cuEST backend | optional, external | `gpu4pyscf/lib/cuest_wrapper.py:5442,6432` | n/a | DF SCF only; not in FEATURES |

**README statements.** Features paragraph (`README.md:185-190`): "GPU4PySCF supports molecular and periodic Hartree-Fock and DFT, analytical derivatives, excited states, solvent models, properties, geometry optimization, and non-adiabatic dynamics. See [FEATURES](FEATURES) for the detailed list of supported methods and experimental capabilities."

Limitations, verbatim (`README.md:192-199`):

```
## Limitations

- Atomic basis up to g orbitals;
- Auxiliary basis up to i orbitals;
- Density fitting scheme up to ~168 atoms with def2-tzvpd basis, bounded by CPU memory;
- meta-GGA with density laplacian;
- Double hybrid functionals are not supported;
- Hessian of TDDFT is not supported;
```

**What "Double hybrid functionals are not supported" means given DF-MP2 exists.** The ingredients are present — GPU hybrid KS-SCF, and a DF-MP2 that already returns separate opposite-spin and same-spin correlation energies (`gpu4pyscf/mp/dfmp2_drivers.py:94-95`) and an SCS total (`gpu4pyscf/mp/mp2.py:314-317`) — but **nothing connects them**: a grep for `double.hybrid|doubly.hybrid|xDH|B2PLYP` over non-test Python in `gpu4pyscf` returns no hit, so there is no code that parses a double-hybrid functional into its SCF part and PT2 coefficients, runs the PT2 step on KS orbitals and adds the scaled term. There are also no MP2 relaxed densities or gradients, so double-hybrid gradients are out of reach. A double-hybrid energy can in principle be assembled by a caller from a GPU KS-SCF plus `DFMP2` component energies; whether `DFMP2` behaves correctly on a KS reference (it requires only a converged SCF, `gpu4pyscf/mp/dfmp2.py:197-200`) was not verified. The CPU reference implementation is pyscf-forge's `pyscf/dh`.

**Coverage summary.** GPU4PySCF 1.9.1 is a complete mean-field code (HF/KS in all spin variants, DF, PBC, gradients, Hessians, TDDFT, solvent, properties) with a thin, explicitly experimental post-HF layer: restricted conventional MP2, restricted/unrestricted DF-MP2 energies, one restricted in-core CCSD without (T), a restricted LNO-CCSD without (T), in-core FCI, DF-CASCI/CASSCF, G0W0/RPA. Absent: CCSD(T), UCCSD, DF-CCSD (canonical), EOM-CC, CC lambda/RDMs, CISD, ADC, MP3, conventional UMP2, NEVPT2/CASPT2, DMRG, double hybrids, all correlated gradients, four-component methods, PBC post-HF other than GW/RPA.
