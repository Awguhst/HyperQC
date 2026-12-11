# Existing implementations: what to reuse, where the gaps are

Synthesis of `research/source_analysis/gpu4pyscf.md` (A1–A9), `pyscf.md` (B10–B14) and `cupy_and_tensor_libs.md` (C15–C17). Sources: GPU4PySCF 1.9.1 (`d8f6701`), PySCF 2.15.0 (`fa7a190`), CuPy 14.3.0.dev0, all read from `vendor/repositories`; nothing was executed. Paths are relative to each repository root. The installed wheels (gpu4pyscf 1.9.3, pyscf 2.15.1, cupy 14.2) differ slightly, so line numbers may be shifted there.

Hardware premise, measured by the project lead on the target machine (not by this analysis): GEMM runs at about 105–127 GFLOP/s in FP64 on the GPU, 85–124 GFLOP/s in FP64 on the CPU, and 2,700–4,400 GFLOP/s in FP32 on the GPU. **FP64 GEMM on this GPU is worth one CPU; FP32 is worth about thirty.** That ratio is for GEMM only. How integral and grid kernels compare with the CPU on this card is not known from source and has to be benchmarked.

## 1. Do not reinvent

Upstream already does these well, and none of them is GEMM-bound in a way HyperQC could cheaply beat.

1. **GPU integral kernels and screening.** Rys J/K and K-only kernels, the McMurchie–Davidson J engine, 3c2e/2c2e generation and the 4c2e fill, with float32 Schwarz/density screening and difference-density builds (`gpu4pyscf/scf/jk.py:483-640`, `scf/j_engine.py:118-266`, `df/int3c2e_bdiv.py:125-158`, `scf/hf.py:96-99`).
2. **DF construction and DF-J.** Cholesky-fitted three-centre integrals stored over *screened* AO pairs (`df/df.py:585-739`); J contracted directly in that sparse layout (`df/df_jk.py:575-577`); an integral-direct DF-J that never builds a CDERI, so pure functionals need no three-index storage at all (`df/df.py:171-173`, `df/df_jk.py:629-673`).
3. **The XC stack.** GPU Becke weights, locality-sorted padded grids, per-block shell screening, screened AO evaluation, CUDA libxc, VV10 (`dft/gen_grid.py:363-400`, `dft/numint.py:2013-2093`, `dft/libxc.py:267-377`).
4. **The mean-field feature surface.** SCF driver, DIIS with host spill, SOSCF, smearing, gradients, Hessians, TDDFT, PCM/SMD, PBC, and the `to_gpu()`/`to_cpu()` conversions (`scf/hf.py:209-363`, `scf/diis.py:51-80`, `pyscf/lib/misc.py:1616-1686`, `gpu4pyscf/lib/utils.py:68-111`).
5. **Host–device plumbing.** The double-buffered, event-ordered CDERI stream (`df/df.py:256-293`), mapped pinned host buffers (`lib/cupy_helper.py:918-1003`), staging-free uploads (`:159-192`), tagged arrays carrying orbitals (`:137-157`), and a cuTENSOR `contract` with BLAS-style `alpha/beta/out` (`lib/cutensor.py:71-134`).
6. **CPU reference code in PySCF.** libcint-backed CDERI (`pyscf/df/incore.py:129`), the OpenMP half-transform `_ao2mo.nr_e2` (`pyscf/ao2mo/_ao2mo.py:157`), the CCSD C kernels, DIIS and the (T) driver (`pyscf/cc/ccsd.py`, `pyscf/cc/ccsd_t.py:34`).
7. **CuPy and opt_einsum primitives.** Memory pool with hard limit, pinned pool, streams and events, strided-batched GEMM behind N-D `matmul`; opt_einsum's path finders and `can_blas` classifier (details and line references in `cupy_and_tensor_libs.md`).

## 2. Gaps on a 6 GB, FP64-slow GPU with a capable CPU

Ranked by how directly the measured 30× FP32 advantage, or the idle CPU, can be turned into speed.

1. **DF-MP2 pair energies.** The default is FP64 (`gpu4pyscf/mp/dfmp2_addons.py:65`); FP32 exists but is opt-in. The energy loop issues nocc(nocc+1)/2 separate small GEMMs from Python, each followed by two blocking `float()` reads (`mp/dfmp2_addons.py:1170-1178`). The whole `(nocc, nvir, naux)` tensor must fit in VRAM, sized with the Cartesian auxiliary count, with no check and no fallback (`mp/dfmp2_drivers.py:58,81`). A pinned-host, occupied-batched driver exists but no class calls it (`mp/dfmp2_drivers.py:182`). The SCF's fitted integrals are not reused (`mp/dfmp2.py:168`). PySCF's CPU path is one FP64 `dgemm` per pair and asserts float64 (see `pyscf.md` B11).
2. **DF exchange.** K is two FP64 contractions per auxiliary block, cost ∝ naux·nao²·nocc each (`gpu4pyscf/df/df_jk.py:585-586`). At FP64 GEMM parity this is no faster than the CPU. There is no FP32 or mixed-precision path, the second contraction is not issued as SYRK, blocks are capped at 256 auxiliary rows (`df/df.py:40,215`), and DF mode disables difference-density builds (`df/df_jk.py:104,306`), which removes the natural hook for "FP32 on the small ΔD, FP64 occasionally". Range-separated hybrids keep two CDERI tensors by default (`df/df_jk.py:386-390`).
3. **Coupled cluster.** The only GPU CCSD is restricted, in-core, FP64: a hard-coded `dgemm` AO-direct ladder (`cc/ccsd_incore.py:179-202`), AO ERIs recomputed every iteration, host/GPU round trips of nao²·nocc² arrays, no VRAM budgeting, and no (T), lambda, RDMs or EOM (`cc/ccsd_incore.py:481-500`). On this card it cannot beat PySCF's CPU CCSD on GEMM throughput. PySCF's ladder and (T) are FP64-only CPU code with narrow override points (section 4).
4. **XC contractions.** Float64 end to end (`dft/numint.py:1840`), AO values evaluated twice per Fock build and never cached (`:479`, `:521`), full density every cycle, no coarse-to-fine grid schedule, density pruning off by default (`dft/rks.py:260`), block fixed at 4096 points regardless of VRAM (`dft/numint.py:2033-2034`, `:2068`). The density and Vxc steps are FP64 GEMMs.
5. **No cost-aware placement.** The CPU is used only when the GPU cannot do something: l > 4 shells (`scf/jk.py:421-428`, `:621-639`), functionals missing from the device libxc (`dft/numint.py:1828-1835`), matrices too large for cuSOLVER (`lib/cupy_helper.py:1553-1572`). The multi-GPU dispatcher has no CPU worker and assumes identical devices (`lib/multi_gpu.py:30-88`). The eigensolver is always FP64 on the GPU.
6. **Memory policy is a set of independent heuristics.** Each routine multiplies a point-in-time `get_avail_mem()` by its own constant (`lib/cupy_helper.py:84-93`; 0.2 and 0.95 in `df/df.py:604,657`; 0.4 and 0.6 in `df/df_jk.py:555,559`; DIIS in `scf/diis.py:57`). Allocations above 100 MB bypass the pool and its 90 % limit (`lib/cupy_helper.py:1377-1383`, `__config__.py:33-34`). The allocator swap is process-global at import (`__init__.py:68`). A CDERI that does not fit goes to mapped pinned host memory with no host-capacity check unless `PYSCF_MAX_MEMORY` is set (`lib/cupy_helper.py:930-936`). The cuTENSOR plan and workspace are rebuilt on every `contract` call (`lib/cutensor.py:116-123`).
7. **Host-resident CDERI traffic.** Every SCF iteration re-uploads the full FP64 tensor and re-unpacks each block (`df/df.py:275-293`); the build writes to the host synchronously (`df/df.py:691`, upstream TODO).
8. **Conversion throws work away.** `to_gpu()` resets the DF object, so a CPU CDERI is discarded and rebuilt in an incompatible layout (`pyscf/lib/misc.py:1681-1685`, `gpu4pyscf/df/df.py:351-363`).

Not a cheap target: the direct J/K integral kernels are FP64 with float32 used for screening only (`lib/gvhf-rys/rys_contract_jk.cu:34-35`); a reduced-precision integral path would mean new CUDA kernels.

## 3. GPU4PySCF coverage (vendored 1.9.1)

"via `to_gpu()`" means a PySCF object converts by the module/class name rule; entries are static inferences unless marked tested. Full table with evidence: `gpu4pyscf.md` A9.

| Family | Status | Module | via `to_gpu()` |
|---|---|---|---|
| RHF, UHF, ROHF, GHF | present | `scf/hf.py:1602`, `uhf.py:229`, `rohf.py:94`, `ghf.py:129` | yes |
| RKS, UKS, ROKS | present | `dft/rks.py:331`, `uks.py:99`, `roks.py:20` | yes |
| GKS | present | `dft/gks.py:117` | unknown |
| DF-HF/KS | present | `df/df_jk.py:38`, `df/df.py:45` | yes |
| MP2, restricted conventional | experimental | `mp/mp2.py:394` | yes |
| MP2, unrestricted conventional | absent | `mp/__init__.py:8-14` | no |
| DF-MP2, restricted and unrestricted, SCS, frozen core | experimental | `mp/dfmp2.py:99`, `mp/dfump2.py:99` | yes (tested) |
| MP3 | absent | — | no |
| CCSD, restricted in-core | experimental | `cc/ccsd_incore.py:509` | no |
| UCCSD, DF-CCSD, CCSD(T), lambda, RDMs, EOM-CCSD | absent | `cc/ccsd_incore.py:481-500` | no |
| LNO-CCSD (no (T)) | present, undocumented | `lno/bridge.py:119` | no |
| CISD, ADC, NEVPT2, DMRG | absent | — | no |
| FCI | experimental | `fci/direct_spin1.py:449` | yes |
| CASCI, CASSCF | experimental, DF only | `mcscf/df.py:83,90` | DF objects only |
| CIS/TDA/TDHF/TDDFT, spin-flip, ris | present | `tdscf/rhf.py:550,759`, `tdscf/ris.py:1144` | yes (standard classes) |
| GW (G0W0-AC), RPA | present, undocumented | `gw/gw_ac.py:946`, `gw/rpa.py:413` | no |
| PBC HF/DFT, Γ and k-points | present | `pbc/scf/hf.py:400`, `pbc/scf/khf.py:750` | yes |
| Gradients: RHF/UHF/RKS/UKS, TDDFT | present | `grad/rhf.py:580`, `grad/tdrhf.py` | yes |
| Gradients: ROHF/ROKS/GHF/GKS, MP2, CCSD, CASSCF | absent | — | no |
| Hessians: RHF/UHF/RKS/UKS | present | `hessian/rhf.py:952` | yes |
| Geometry optimisation | present | `geomopt/ase_solver.py:114` | n/a |
| Properties (dipole, charges, polarizability, IR, Raman, NMR, EDA) | present, partly experimental | `properties/`, `pop/`, `qmmm/` | n/a |
| Solvent PCM family, SMD | present | `solvent/pcm.py`, `solvent/smd.py` | yes |
| X2C (sf-X2C1e, X2C1e-GHF) | present, undocumented | `x2c/sfx2c1e.py:38`, `x2c/x2c.py:258` | unknown |
| Four-component, dedicated spin–orbit module | absent | — | no |
| ECP | present | `gto/ecp.py` | via SCF |
| Double hybrids | absent (README: "Double hybrid functionals are not supported") | — | no |

README limits: AO basis up to g, auxiliary basis up to i, DF "bounded by CPU memory" (`README.md:194-196`).

## 4. Extension points

**Clean (subclass or pass an object; no global state touched):**

- *SCF J/K on the CPU class.* Override `get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None)` (`pyscf/scf/hf.py:2164`); `get_j`/`get_k` and the RKS `get_veff` funnel into it. The density arrives tagged with `mo_coeff`/`mo_occ`. Without subclassing: `mf.density_fit(with_df=obj)`, where `obj.get_jk(dm, hermi, with_j, with_k, direct_scf_tol, omega)` is all that is called (`pyscf/df/df_jk.py:175-176`).
- *SCF J/K on the GPU class.* Same idea, but RHF/UHF call `get_j` and `get_k` separately (`gpu4pyscf/scf/hf.py:102-104`), and `_DFHF` calls `self.with_df.get_jk(...)` (`gpu4pyscf/df/df_jk.py:244-245`): supplying a custom `with_df` object is the narrowest hook. `DF.use_gpu_memory` forces CDERI placement (`gpu4pyscf/df/df.py:47-50`).
- *Eigensolver, driver.* `eig`/`_eigh`, `get_fock`, `callback`, `check_convergence` (`pyscf/scf/hf.py:1898-1928`; `gpu4pyscf/scf/hf.py:1173-1198`, `:311-326`).
- *DF-MP2.* Subclass and override `ao2mo` or `init_amps`, or hand in a prebuilt `ovL` (`pyscf/mp/dfmp2.py:247,269`).
- *RCCSD.* Subclass `ccsd.CCSD`; override `ao2mo`, `update_amps`, `energy`, `run_diis`, `ccsd_t`; narrowest ladder hook is `_ChemistsERIs._contract_vvvv_t2` (`pyscf/cc/ccsd.py:1685`), as `dfccsd` itself does. mpi4pyscf and GPU4PySCF's LNO bridge are precedents for this style (`gpu4pyscf/lno/bridge.py:3-6`).
- *Contraction engine in GPU4PySCF.* The environment variable `CONTRACT_ENGINE` (`gpu4pyscf/lib/cutensor.py:140-153`).

**Requires monkey-patching or accepting global side effects:**

- Changing what `lib.einsum`/`lib.dot` do inside existing PySCF code (module-level functions, backend fixed at import; `pyscf.md` B10).
- Making `mp.MP2(mf)`, `cc.CCSD(mf)` or `mf.CCSD()` return third-party classes; the factories are hard-wired (`pyscf.md` B12, B14).
- Making `obj.to_gpu()` resolve to anything outside `gpu4pyscf.*`: the rule is `__module__.replace('pyscf', 'gpu4pyscf')` (`pyscf/lib/misc.py:1642`). A HyperQC subclass must override `to_gpu`.
- Replacing GPU4PySCF's `contract`, its allocator choice, or its block-size constants: they are module globals bound at import (`gpu4pyscf/lib/cupy_helper.py:26`, `gpu4pyscf/__init__.py:68`, `gpu4pyscf/__config__.py`). The supported route for constants is `pyscf.__config__` overrides (`gpu4pyscf/__config__.py:61`).
- Importing GPU4PySCF is itself a global act: it caps the CuPy pool, swaps the device and pinned allocators, and with PySCF 2.15.0 adds two attributes to PySCF (`gpu4pyscf/_patch_pyscf.py:370-491`). HyperQC should import it deliberately and set its own allocator policy afterwards.
