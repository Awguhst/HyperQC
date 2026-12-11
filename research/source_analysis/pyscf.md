# PySCF internals relevant to acceleration (B10–B14)

Scope: `vendor/repositories/pyscf` at commit `fa7a190` (2026-12-10, `__version__ = '2.15.0'`, `pyscf/__init__.py:38`).
All paths below are relative to `vendor/repositories/pyscf`. Every line number was read from this clone; nothing was run or imported.
Statements marked **uncertain** could not be settled from the source alone.

Conventions used below: `o`/`nocc` = active occupied, `v`/`nvir` = active virtual, `nao` = AO count, `naux` = auxiliary functions, `nao_pair = nao*(nao+1)/2`.

Side notes on neighbouring clones:

- `vendor/repositories/libcint` (brief description only, not analysed in depth). The URL in the original brief, `github.com/pyscf/libcint`, is a fork frozen since 2019-04-13 (last commit `544042e`); the live upstream is `https://github.com/sunqm/libcint`, and the vendored clone was replaced with it during this work: HEAD `ab88a54` "Release v6.2.1" (2026-11-01), as recorded in `vendor/MANIFEST.json`.
  - *What it provides:* "an open source library for analytical Gaussian integrals" with a C/Fortran API for one- and two-electron integrals over Cartesian, real-spherical and spinor GTOs up to i functions; Coulomb, Gaunt and Breit operators; 2-, 3- and 4-centre integrals; long- and short-range parts of the range-separated Coulomb operator; thread safe; integrals below 1e-15 are neglected (`libcint/README.rst`, "What is libcint" and "Features"). Every integral has the same signature, `CINTIntegralFunction(double *out, FINT *dims, FINT *shls, ...)` plus a matching `<name>_optimizer` (`libcint/include/cint_funcs.h:12-14`), and takes the molecule as three flat arrays `atm` (6 slots per atom), `bas` (8 slots per shell) and `env` (`libcint/include/cint.h.in:55`, `:67`). All arithmetic is double precision on the CPU; there is no GPU code in the repository.
  - *License:* the `LICENSE` file in the clone is the Apache License 2.0 text (`libcint/LICENSE:1`).
  - *How PySCF calls it:* PySCF's build downloads it with `ExternalProject_Add(libcint GIT_REPOSITORY https://github.com/sunqm/libcint.git GIT_TAG v6.2.0)` (`pyscf/lib/CMakeLists.txt:176-189`; the x86-optimised drop-in `qcint` is selected by `USE_QCINT`, `:174-181`), so the vendored clone is one patch release ahead of what this PySCF pins. At run time integrals are looked up by name as symbols of `libcgto` and passed as function pointers to OpenMP driver loops: `libcgto = lib.load_library('libcgto')` (`pyscf/gto/moleintor.py:29`), `getints(intor_name, atm, bas, env, ...)` (`:41`), e.g. `fn(getattr(libcgto, intor_name), ...)` (`:514-515`), the three-centre driver `libcgto.GTOnr3c_drv` (`:572`), the four-centre driver `libcgto.GTOnr2e_fill_drv` (`:667`), and optimiser construction via `getattr(libcgto, intor+'_optimizer')` (`:821-838`). The user-facing entry is `Mole.intor(intor, comp=None, hermi=0, aosym='s1', out=None, ...)` (`pyscf/gto/mole.py:3549`). The same mechanism is what `df.incore.aux_e2`/`cholesky_eri` (B13) and the direct-SCF `_vhf` drivers use; GPU4PySCF falls back to it for shells with l > 4 (`gpu4pyscf/gpu4pyscf/scf/jk.py:621-639`).
- `vendor/repositories/mpi4pyscf` is the upstream precedent for "third-party accelerator as subclasses": it subclasses the PySCF classes and overrides only the hot methods, e.g. `class SCF(hf.SCF)` overriding `get_jk/get_j/get_k` (`mpi4pyscf/scf/hf.py:306-320`), `class CCSD(ccsd.CCSD)` overriding `ccsd`, `ao2mo`, `run_diis`, `amplitudes_to_vector`, `vector_to_amplitudes`, `ccsd_t` (`mpi4pyscf/cc/ccsd.py:816-893`), and `class MP2(mp2.MP2)` overriding `kernel`/`ao2mo` (`mpi4pyscf/mp/mp2.py:76-122`). No PySCF function is monkey-patched there.

---

## B10. `lib.einsum`, BLAS wrappers, threads, memory

### B10.1 `lib.einsum` → pairwise `contract` → GEMM (TTGT)

Entry points (`pyscf/lib/numpy_helper.py`):

```python
def einsum(scripts, *tensors, **kwargs)                              # :320
def contract(subscripts, A, B, alpha=1, beta=0, out=None, **kwargs)  # :134
def dot(a, b, alpha=1, c=None, beta=0)                               # :974
def ddot(a, b, alpha=1, c=None, beta=0)                              # :877
def zdot(a, b, alpha=1, c=None, beta=0)                              # :919
```

Dispatch inside `einsum` (`numpy_helper.py:349-377`):

1. If the backend is `pytblis`, the whole expression is handed to `pytblis.einsum` (`:349-352`).
2. One operand or an ellipsis → `numpy.einsum` (`:357-358`).
3. Two operands → `_contract(subscripts, *tensors, **kwargs)` (`:359-360`). `_contract` defaults to `contract` but can be replaced per call: `_contract = kwargs.pop('_contract', contract)` (`:354`). This is a supported per-call hook, but only callers that pass it benefit.
4. Three or more operands → path from `numpy.einsum_path(..., optimize=True, einsum_call=True)` (`:362-365`), then each pairwise step goes through `_contract` (`:366-376`). There is no memory-aware or cost-model path search in PySCF itself.

`contract` (the two-tensor kernel):

- Small problems go to NumPy: `if A.size < EINSUM_MAX_SIZE or B.size < EINSUM_MAX_SIZE` (`:153-154`), with `EINSUM_MAX_SIZE = 500` elements (`:32`).
- TBLIS backends are tried next (see B10.2).
- Index patterns that are not a plain pairwise contraction (index appearing other than twice, no `->`, no shared index, one operand a subset of the other, repeated index in one operand) fall back to `numpy.einsum` (`:170-172`, `:185-190`).
- Otherwise it is a classic transpose–transpose–GEMM–transpose. Shared indices are moved to the end of A and the front of B (`:220-227`), then:

```python
At = A.transpose(new_orderA)                      # :263
Bt = B.transpose(new_orderB)                      # :264
...
    At = numpy.asarray(At.reshape(-1,inner_shape), order='C')   # :269 (or order='F', :267)
    Bt = numpy.asarray(Bt.reshape(inner_shape,-1), order='C')   # :273 (or order='F', :271)
C = dot(At,Bt).reshape(shapeCt, order='A').transpose(new_orderCt)   # :275
```

  Consequences: (i) whenever the permutation is not already contiguous, `reshape`+`asarray` makes a full copy of each operand, so peak memory is roughly operands + copies + result, with no accounting against `max_memory`; (ii) the result is returned as a lazily transposed view (possibly non-contiguous); (iii) `alpha`/`beta`/`out` are applied in Python after the GEMM (`:276-287`).

`dot`/`ddot`:

- `dot` dispatches on dtype: real×real → `ddot` (`:978-984`), complex×complex → `zdot` (`:986-992`), mixed real/complex → two `ddot` calls on real and imaginary parts (`:994-1026`), anything else (including `float32`) → `numpy.dot` (`:1028-1036`). **There is no single-precision BLAS path in `lib.dot`.**
- `ddot` avoids copies by mapping C-/F-contiguity to the BLAS `trans` flags (`:883-902`) and only copies when the input is neither (`:889`, `:900`).
- `ddot` silently upgrades `A·Aᵀ` to SYRK when the two operands are the same buffer and `k > 3m`:

```python
if (m == n and beta == 0 and trans_a != trans_b and k > m * 3
        and a.ctypes.data == b.ctypes.data
        and a.shape == b.shape and a.strides == b.strides
        and a.flags.c_contiguous and c.flags.c_contiguous
        and not numpy.shares_memory(a, c)):
    return _dsyrk(trans_b, n, k, b, c, alpha, beta)          # :910-915
return _dgemm(trans_a, trans_b, m, n, k, a, b, c, alpha, beta)   # :917
```

- `_dgemm(trans_a, trans_b, m, n, k, a, b, c, alpha=1, beta=0, offseta=0, offsetb=0, offsetc=0)` (`:1039-1063`) calls the C wrapper `NPdgemm` with A and B swapped (row-major arrays handed to Fortran BLAS). The `offset*` arguments allow a GEMM on a sub-block of a larger buffer without slicing; CCSD's particle–particle ladder relies on this (B12.4).
- `NPdgemm` is not a plain forward to `dgemm_`. It opens its own OpenMP region and splits one dimension across threads, each thread calling `dgemm_`: split `k` when `(k/m) > 3 && (k/n) > 3` (`pyscf/lib/np_helper/npdot.c:54`, per-thread private result merged under `omp critical`, `:70-99`), else split `m` when `m > n*2` (`:101-117`), else split `n` (`:119-135`). So PySCF assumes a BLAS that behaves well when called from inside an OpenMP parallel region. Which BLAS is linked is decided at build time by `find_package(BLAS)` (`pyscf/lib/CMakeLists.txt:73`); **uncertain** which one a given wheel uses.

Triangular packing helpers (used everywhere in DF and CC):

- `pack_tril(mat, axis=-1, out=None)` (`:380`) → C routines `NPdpack_tril_2d`/`NPzpack_tril_2d` (`:402-413`). Order is NumPy's `tril_indices` (row-major lower triangle, `ij = i*(i+1)/2 + j`, `i >= j`), per the docstring (`:381-382`).
- `unpack_tril(tril, filltriu=HERMITIAN, axis=-1, out=None)` (`:426`) → `NPdunpack_tril_2d` (`:485-494`). `filltriu`: 0 = leave upper triangle unset, 1 = Hermitian fill, 2 = anti-Hermitian (`:430-436`).
- `transpose(a, axes=None, inplace=False, out=None)` (`:710`) → `NPdtranspose_021` for 2-D and `(0,2,1)` 3-D transposes (`:784-803`); other axes raise `NotImplementedError` (`:793`).
- `tag_array(a, **kwargs)` (`:1545-1557`) attaches attributes to an ndarray view (`NPArrayWithTag`). The SCF density matrix carries `mo_coeff`/`mo_occ` this way (B13.4).

### B10.2 TBLIS hook

Selected once, at import of `numpy_helper` (`numpy_helper.py:34-51`):

```python
EINSUM_BACKEND = getattr(misc.__config__, 'lib_einsum_backend', None)
if EINSUM_BACKEND is None:
    try:
        import pytblis
        EINSUM_BACKEND = 'pytblis'
    except (ImportError, OSError):
        try:
            from pyscf import tblis_einsum
            EINSUM_BACKEND = 'pyscf-tblis'
        except (ImportError, OSError):
            pass
```

- With no config key, the backend is auto-detected: `pytblis` first, then the `pyscf.tblis_einsum` namespace plugin (the `pyscf-tblis` package, optional extra `tblis = ["pyscf-tblis"]`, `pyproject.toml:71`). It can be forced with `lib_einsum_backend = 'pytblis' | 'pyscf-tblis'` in the PySCF config file; any other value raises `ValueError` (`:46-51`).
- In `contract`: `pytblis.contract(idx_str, A, B, alpha=alpha, beta=beta, out=out)` (`:164`), except when the output dtype differs or `alpha`/`beta` would promote the dtype, which is routed to NumPy (`:161-163`). `pyscf-tblis` is used only for real double: `if EINSUM_BACKEND =='pyscf-tblis' and C_dtype == numpy.double` with the comment "tblis is slow for complex type" (`:166-168`).
- The backend is a module-level global fixed at import; there is no public setter. Changing it at run time means assigning `pyscf.lib.numpy_helper.EINSUM_BACKEND`, i.e. monkey-patching.
- Whether `pyscf-tblis` is still maintained cannot be determined from this clone (it is a separate repository, not vendored). The only in-tree signal is that `pytblis` is now tried first and the newer CC examples call it "recommended" (`examples/cc/60-rccsdt.py:37-38`).

### B10.3 Thread control

```python
def num_threads(n=None)          # pyscf/lib/misc.py:195
class with_omp_threads:          # pyscf/lib/misc.py:226   (__init__(self, nthreads=None), :245)
class with_multiproc_nproc:      # pyscf/lib/misc.py:257
```

- `num_threads(n)` calls `set_omp_threads` in `libnp_helper` (`misc.py:214-224`), which is literally `omp_set_num_threads(n)` (`pyscf/lib/np_helper/omp_reduce.c:158-161`); with no argument it returns `omp_get_max_threads()` (`omp_reduce.c:155-157`). If PySCF was built without OpenMP the setter returns 0 and a warning is issued (`omp_reduce.c:164-165`, `misc.py:218-220`).
- `with_omp_threads(n)` saves the current count on enter and restores it on exit (`misc.py:248-255`). It is a process-global setting, not thread-local, so it is not safe to use from two Python threads at once.
- This only controls the OpenMP runtime that `libnp_helper` is linked against. Whether the BLAS thread pool follows depends on the BLAS build (an OpenMP-threaded BLAS sharing the same runtime will; a pthreads BLAS will not). **Uncertain**, build-dependent.
- The docstring explains why an API is needed: `OMP_NUM_THREADS` is read once at library load and cannot be changed through `os.environ` afterwards (`misc.py:199-202`).

### B10.4 `max_memory` and `lib.current_memory`

```python
def current_memory()   # pyscf/lib/misc.py:179  -> (rss_MB, vms_MB)
```

- Units are MB. The global default is `MAX_MEMORY = int(os.environ.get('PYSCF_MAX_MEMORY', 4000))` (`pyscf/__config__.py:12`), surfaced as `lib.param.MAX_MEMORY` (`pyscf/lib/parameters.py:50`) and as the `Mole.max_memory` default (`pyscf/gto/mole.py:2355`).
- It is a per-object attribute copied at construction, not a global budget: `SCF.__init__` takes `mol.max_memory` (`pyscf/scf/hf.py:1806`), `DF.__init__` takes `mol.max_memory` (`pyscf/df/df.py:107`), `density_fit()` overwrites the DF object's value with the SCF's (`pyscf/df/df_jk.py:94`), MP2 and CCSD take `mf.max_memory` (`pyscf/mp/mp2.py:638`, `pyscf/cc/ccsd.py:1169`). Changing `mol.max_memory` after objects exist does not propagate.
- It is consumed as "budget minus what the process already uses", evaluated at the moment a block size is chosen: `max_memory = self.max_memory - lib.current_memory()[0]` (e.g. `df/df.py:164`, `df/df_jk.py:359`, `cc/ccsd.py:146`, `mp/dfmp2.py:49`).
- `current_memory()` is process RSS: `/proc/<pid>/statm` on Linux (`misc.py:181-185`), `psutil` elsewhere (`misc.py:187-191`), and `(0, 0)` if `psutil` is missing (`misc.py:192-193`). `psutil` is a declared dependency on Windows (`pyproject.toml:44`). Two consequences for a hybrid runtime: any host buffers HyperQC allocates in the same process (pinned staging buffers included) shrink PySCF's block sizes; and without `psutil` on a non-Linux host PySCF believes nothing is in use.
- It is a soft target. Many formulas apply floors that ignore the budget, e.g. `max(MEMORYMIN, mycc.max_memory - lib.current_memory()[0])` with `MEMORYMIN = 2000` MB (`cc/ccsd.py:43`, `:528`), `max(BLKMIN, ...)` with `BLKMIN = 4` (`cc/ccsd.py:42`, `:147`), `max(mp.max_memory - lib.current_memory()[0], 2000)` (`mp/dfmp2.py:142`). The parameter docstring says the same: "Some calculations may exceed the max_memory limit" (`pyscf/lib/parameters.py:41-42`).
- `mol.incore_anyway` (default `False`, `gto/mole.py:2363`) forces in-core paths regardless (`scf/hf.py:2569`, `mp/mp2.py:931`, `cc/ccsd.py:1172`).

---

## B11. MP2 and DF-MP2

### B11.1 Which class you get

- `mp.MP2(mf)` is a factory function (`pyscf/mp/__init__.py:30-36`) → `RMP2(mf)` for restricted references, which returns `dfmp2.DFMP2` when `getattr(mf, 'with_df', None)` is truthy and `mp2.RMP2` otherwise (`mp/__init__.py:57-60`).
- `mf.MP2()` on a plain RHF is `mp2.RMP2` (`scf.hf.RHF.MP2 = lib.class_as_method(MP2)`, `mp/mp2.py:860`); on a DF-RHF the `_DFHF` mixin redirects to `self.DFMP2()` (`df/df_jk.py:252-256`).
- `mf.DFMP2()` is registered by `scf.hf.RHF.DFMP2 = lib.class_as_method(DFMP2)` (`mp/dfmp2.py:281`). It works on a non-DF RHF too; see the auxiliary-basis note below.
- Class: `class DFRMP2(mp2.RMP2)` (`mp/dfmp2.py:209`), aliases `MP2 = DFMP2 = DFRMP2` (`:278`).

Auxiliary basis choice in `DFRMP2.__init__` (`mp/dfmp2.py:217-221`): if the SCF object has `with_df`, **that same DF object (i.e. the JK-fit basis and its CDERI) is reused**; otherwise a fresh `df.DF(mf.mol)` is created with `df.make_auxbasis(mf.mol, mp2fit=True)` (an RI/MP2-fit basis).

### B11.2 Driver flow

`DFRMP2.kernel = mp2.RMP2.kernel` (`mp/dfmp2.py:226`), i.e. `MP2Base.kernel(self, mo_energy=None, mo_coeff=None, eris=None, with_t2=WITH_T2)` (`mp/mp2.py:729`):

1. `self.e_hf = self.get_e_hf(mo_coeff=mo_coeff)` (`:744`) — reuses `mf.e_tot` when the SCF is converged and orbitals are unchanged (`mp/mp2.py:501-509`).
2. `eris = self.ao2mo(mo_coeff)` if not supplied (`:763-764`).
3. Canonical converged reference → `self.init_amps(mo_energy, mo_coeff, eris, with_t2)` (`:768-769`); otherwise an iterative non-canonical solver `_iterative_kernel` (`:771`).

For DF-MP2: `ao2mo(self, mo_coeff=None, ovL=None, ovL_to_save=None)` → `_make_df_eris` (`mp/dfmp2.py:247-248`), and `init_amps` → the module-level `kernel` (`mp/dfmp2.py:269-270`).

**Default `with_t2=True`** (`WITH_T2 = getattr(__config__, 'mp_dfmp2_with_t2', True)`, `mp/dfmp2.py:33`; same default in `mp/mp2.py:30`). The DF kernel then allocates the full amplitudes, `t2 = np.zeros((nocc,nocc,nvir,nvir), dtype=eris.dtype)` (`mp/dfmp2.py:52`), subtracts them from the memory budget (`:54`) and raises `MemoryError` if the budget goes negative (`:59-61`). Energy-only runs must call `.kernel(with_t2=False)`.

### B11.3 Where (ia|P) is built

`_make_df_eris(mp, mo_coeff=None, ovL=None, ovL_to_save=None, verbose=None)` (`mp/dfmp2.py:304`):

- Orbitals come from `mp.split_mo_coeff()[1:3]` (`:325`), i.e. active occupied and active virtual; the four masks are frozen-occ, active-occ, active-vir, frozen-vir (`mp/mp2.py:294-303`).
- A caller-supplied `ovL` short-circuits the build: an `ndarray` means in-core, a `str` means an HDF5 file containing dataset `'ovL'` (`:331-339`, `:433-437`).
- In-core vs out-of-core: `mem_df = nocc*nvir*naux*8/1024**2`; `outcore = (ovL_to_save is not None) or (mem_now*0.8 < mem_df)` with `mem_now = mp.max_memory - lib.current_memory()[0]` (`:341-348`). `mp.force_outcore` forces the disk path (`:345-346`).
- Result classes `_DFINCOREERIS` (`:364`) and `_DFOUTCOREERIS` (`:408`). Their contract, used by the energy kernel: `.nocc`, `.nvir`, `.naux`, `.dtype`, `.dsize`, `.ovL`, `.get_occ_blk(i0, i1)` (`:381-405`).

**Layout of the half-transformed integrals**: `ovL` has shape `(nocc*nvir, naux)`, auxiliary index **last**, real `float64` only (`assert( self.dtype == np.float64 )`, `:376`). `get_occ_blk(i0,i1)` returns `(i1-i0, nvir, naux)` C-contiguous (`:401-403`). On disk it is dataset `'ovL'` with `chunks=(1, naux)` (`:461`).

Two builders:

(a) CDERI already exists (`with_df._cderi is not None`) → `_init_mp_df_eris(with_df, occ_coeff, vir_coeff, max_memory, h5obj=None, log=None)` (`:441`). In-core branch:

```python
mem_auxblk = (nao_pair+nocc*nvir) * dsize/1e6                                  # :467  (nao_pair = nao**2 here, :447)
aux_blksize = min(naux, max(1, int(np.floor(mem_avail*0.5 / mem_auxblk))))     # :468
for Lpq in with_df.loop(blksize=aux_blksize):                                  # :474
    out = _ao2mo.nr_e2(Lpq, mo, ijslice, aosym='s2', out=buf)                  # :476
    ovL[:,p0:p1] = out.T                                                       # :477
```

  with `mo = np.hstack((occ_coeff, vir_coeff))` in Fortran order and `ijslice = (0, nocc, nocc, nmo)` (`:454-455`). The out-of-core branch additionally batches over occupied orbitals and writes whole `(nocci*nvir, naux)` slabs (`:481-503`).

(b) No CDERI yet (non-DF SCF, or DF object never built) → `_init_mp_df_eris_direct(...)` (`:508`): the AO three-index integrals are never stored. Per batch of auxiliary shells it computes `(pq|L)` in packed `s2ij` form with `gto.moleintor.getints3c` (`:589-592`), transposes to `(L, pq)` (`:593`), half-transforms with `_ao2mo.nr_e2(lpq, mo, ijslice, aosym='s2', out=buf0)` (`:607`), and only after all batches applies the metric: Cholesky of `(P|Q)` (`:535-539`, eigendecomposition fallback with `THRESH_LINDEP = 1e-10`, `:540-552`, `:34`) followed by a blocked triangular solve `libmp.trisolve_parallel_grp` (`:623-638`), which is `dtrsm_` over groups of right-hand sides inside an OpenMP loop (`pyscf/lib/mp/mp2.c:491-515`). Aux batch size: `aux_blksize = max(1, min(naoaux, int(np.floor(mem_avail*0.7 / mem_blk))))` with `mem_blk = nao_pair*2*8/1e6` (`:572-573`).

The half-transform kernel:

```python
def nr_e2(eri, mo_coeff, orbs_slice, aosym='s1', mosym='s1', out=None, ao_loc=None)   # pyscf/ao2mo/_ao2mo.py:157
```

- `eri` must be C-contiguous `float64` with one packed AO pair matrix per row (`:159`, `:190-191`); `orbs_slice = (k0, k1, l0, l1)` selects bra and ket MO ranges (`:165`); output is `(nrow, (k1-k0)*(l1-l0))` (`:186`).
- It calls `AO2MOnr_e2_drv` (`:203-209`), which runs an OpenMP `schedule(dynamic)` loop over rows (`pyscf/lib/ao2mo/nr_ao2mo.c:1240-1261`); each row unpacks the triangle and does one `dsymm_` plus one `dgemm_` (`AO2MOmmm_nr_s2_iltj`, `nr_ao2mo.c:280-305`). So the transform is "one small BLAS-3 pair per auxiliary function", threaded across auxiliary functions, cost O(naux·nao²·nocc + naux·nao·nocc·nvir).

### B11.4 The DF-MP2 energy loop

`kernel(mp, mo_energy=None, mo_coeff=None, eris=None, with_t2=WITH_T2, verbose=None)` (`mp/dfmp2.py:39`):

```python
drv = libmp.MP2_contract_d                                           # :65
if isinstance(eris.ovL, np.ndarray):    # incore ovL
    occ_blksize = nocc                                               # :68-69
else:   # outcore ovL
    # 3*V^2 (for C driver) + 2*[O]XV (for iaL & jaL) = mem
    occ_blksize = int(np.floor((mem_avail*0.6*1e6/eris.dsize - 3*nvir**2)/(2*naux*nvir)))   # :72
...
for ibatch,(i0,i1) in enumerate(lib.prange(0,nocc,occ_blksize)):     # :80
    iaL = eris.get_occ_blk(i0,i1)                                    # :82
    for jbatch,(j0,j1) in enumerate(lib.prange(0,i1,occ_blksize)):   # :83
        ...
        drv(ed, ex, s2symm, iaL, jbL, i0, j0, nocci, noccj, nocc, nvir, naux, moeoo_block, moevv, t2_ptr, t2_ex)  # :96-108
        emp2_ss += ed[0] + ex[0]                                     # :109
        emp2_os += ed[0]                                             # :110
```

In-core, the whole energy is a single C call. Inside `MP2_contract_d` (`pyscf/lib/mp/mp2.c:89`): an OpenMP `schedule(dynamic, 4)` loop over (i, j) pairs with `i <= j` and weight 2 off the diagonal (`mp2.c:116-131`, job list from `_MP2_gen_jobs`), and per pair

```c
dgemm_(&TRANS_Y, &TRANS_N, &nvir, &nvir, &naux,
       &D1, jbL, &naux, iaL, &naux,
       &D0, vab, &nvir);                         /* mp2.c:140-142 */
NPdtranspose(nvir, nvir, vab, vabT);             /* :143 */
for (a = 0; a < nvv; ++a) { tab[a] = vab[a] / (eij - moevv[a]); }   /* :145-147 */
ed += ddot_(&nvv, vab, &I1, tab, &I1) * fac;     /* :149 */
ex -= ddot_(&nvv, vabT, &I1, tab, &I1) * fac;    /* :151 */
```

Per thread: three `nvir²` scratch matrices (`mp2.c:119`). Result is tagged with the spin components: `lib.tag_array(emp2_ss+emp2_os, e_corr_ss=emp2_ss, e_corr_os=emp2_os)` (`mp/dfmp2.py:119`); `MP2Base` exposes `e_corr_ss`, `e_corr_os`, `emp2_scs` (`mp/mp2.py:705-712`, `:775-776`).

Cost and memory summary: build O(naux·nao²·nocc); energy O(o²v²·naux) as o(o+1)/2 independent `v×v×naux` GEMMs; storage `8·o·v·naux` bytes for `ovL`, plus `8·o²v²` for `t2` unless `with_t2=False`. Everything is `float64`.

### B11.5 Other MP2 variants in the tree

| File | What it is |
|---|---|
| `mp/mp2.py` | Conventional RMP2. `kernel` loops over `i` in Python with `numpy.einsum` on `eris.ovov[i*nvir:(i+1)*nvir]` (`mp/mp2.py:55-70`). `_make_eris` picks in-core `ao2mo.general(mp._scf._eri, (co,cv,co,cv))` when `_scf._eri` exists and `mem_incore < max_memory` (`:931-937`), DF-assembled `(ia|jb)` when the SCF has `with_df` (`:939-946`, with a warning to use `dfmp2`), else out-of-core `_ao2mo_ovov` into an HDF5 file (`:948-954`). Memory model in `_mem_usage` (`:870-875`). |
| `mp/dfmp2_slow.py` | Pure-Python reference of the same pair loop: `vab = lib.dot(ivL, jvL.T)` per `(i, j)` (`mp/dfmp2_slow.py:57-72`). Class `DFMP2(dfmp2.DFMP2)` overriding only `init_amps` (`:88-91`) — a ready-made template for a third-party energy kernel. |
| `mp/dfmp2_native.py` | Independent implementation `class DFRMP2(lib.StreamObject)` (`:31`), `__init__(self, mf, frozen=None, auxbasis=None)` (`:36`), with relaxed/unrelaxed densities and SCS (`SCSDFRMP2`, `:254`). Integrals are always on disk: HDF5 dataset `'ints_cholesky'` indexed `[occ, aux, vir]` (`:343`), built one auxiliary function at a time in Python (`:323-336`). Energy is a Python double loop with `lib.dot` per pair (`:409-423`). Has `to_gpu = lib.to_gpu` (`:248`). |
| `mp/dfump2.py`, `mp/dfump2_native.py`, `mp/dfromp2.py`, `mp/dfgmp2.py`, `mp/ump2.py`, `mp/romp2.py`, `mp/gmp2.py` | Unrestricted / restricted-open-shell / generalized counterparts; same structure (`mp/dfump2.py:299` `class DFUMP2(ump2.UMP2)`, `:357` `_make_df_eris`, `:496`/`:573` builders). Not analysed line by line. |

Non-canonical references: `DFRMP2` also carries `energy` and `update_amps` (`mp/dfmp2.py:152-206`, `:266-267`) which assemble `(ia|jb)` blockwise from `ovL` (`_iter_ovov`, `:138-149`) and iterate with DIIS in `mp2._iterative_kernel` (`mp/mp2.py:113-121`).

---

## B12. Coupled cluster: `ccsd.py`, `rccsd.py`, `dfccsd.py`, `ccsd_t.py`

### B12.1 Which class is the default

`cc.CCSD(mf)` is a factory (`pyscf/cc/__init__.py:83-89`), also installed as `scf.hf.SCF.CCSD = CCSD` (`:92`). For a restricted reference it calls `RCCSD(mf, ...)` (`:95-120`):

| Condition | Class returned | Line |
|---|---|---|
| `isinstance(mf, _DFHF) and mf.with_df` | `dfccsd.RCCSD` | `cc/__init__.py:113-114` |
| complex `mo_coeff` | `rccsd.RCCSD` | `cc/__init__.py:116-117` |
| otherwise (real RHF, no DF) | `ccsd.CCSD` | `cc/__init__.py:119-120` |

ROHF is converted to UHF/UCCSD (`:103-107`); SOSCF wrappers are stripped and non-RHF objects converted with `mf.to_rhf()` (`:109-111`). On a DF-SCF object `mf.CCSD()` goes through the mixin to `self.DFCCSD(frozen)` (`df/df_jk.py:260-265`; registered at `cc/dfccsd.py:58`). A KS reference is rejected in `CCSDBase.__init__` (`cc/ccsd.py:1152-1156`).

Roles:

- `cc/ccsd.py` — the optimised real, closed-shell implementation (class hierarchy `CCSDBase` → `CCSD`, `:1040`, `:1501`, alias `CC = RCCSD = CCSD`, `:1627`). Uses permutational symmetry and blocked/out-of-core intermediates.
- `cc/rccsd.py` — "supports both real and complex integrals… The 4-index integrals are saved on disk entirely (without using any symmetry). This code is slower than the pyscf.cc.ccsd implementation" (`cc/rccsd.py:20-22`). `class RCCSD(ccsd.CCSD)` (`:165`) overriding `energy`, `update_amps`, `ao2mo`, `solve_lambda` (`:191-228`). Its `update_amps` builds explicit intermediates from `rintermediates` (`imd.cc_Foo`, `cc_Wvvvv`, …; `:55-57`, `:118-121`), including a full `v⁴` `Wvvvv` (`cc/rintermediates.py:93-99`). Refuses DF references (`:203-208`).
- `cc/dfccsd.py` — `class RCCSD(ccsd.CCSD)` (`:29`) that reuses `ccsd.update_amps` unchanged and overrides only `ao2mo` and the particle–particle ladder (B12.4).

### B12.2 Driver and DIIS

```python
def kernel(mycc, eris=None, t1=None, t2=None, max_cycle=50, tol=1e-8,
           tolnormt=1e-6, verbose=None, callback=None)                 # cc/ccsd.py:48-49
```

Flow (`cc/ccsd.py:51-105`): `eris = mycc.ao2mo(mycc.mo_coeff)` if needed → `mycc.get_init_guess(eris)` (MP2 amplitudes, `init_amps`, `:1290-1317`) → loop: `mycc.update_amps(t1, t2, eris)` (`:75`), `callback(locals())` (`:76-77`), residual norm via `mycc.amplitudes_to_vector` (`:78-80`), optional damping (`:82-92`), `mycc.run_diis(...)` (`:95`), `mycc.energy(t1, t2, eris)` (`:96`), convergence on `abs(dE) < tol and normt < tolnormt` (`:101`). Every step is reached through a method of `mycc`, so all are overridable.

The public entry `CCSDBase.kernel(self, t1=None, t2=None, eris=None)` → `ccsd(...)` (`:1323-1343`) gets integrals from `self._get_eris()` (`:1335-1336`), which caches the last `ao2mo` result on the object when `keep_eris` is true (default, `:1133`) and can persist them to `eris_file` (`:1226-1256`); (T), Lambda and EOM reuse that cache (`:1517`, `:1529`).

DIIS: `adiis = lib.diis.DIIS(mycc, mycc.diis_file, incore=mycc.incore_complete)`, `adiis.space = mycc.diis_space` (`cc/ccsd.py:64-70`; `diis_space = 6`, `:1123`). `mycc.diis` may also be a ready `lib.diis.DIIS` instance (`:64-65`). `run_diis(self, t1, t2, istep, normt, de, adiis)` flattens with `amplitudes_to_vector` and calls `adiis.update(vec)` (`:1446-1453`). The vector is `t1` plus the packed lower triangle of `t2` viewed as a symmetric `(ov, ov)` matrix: length `nov + nov*(nov+1)//2` (`:674-681`, `:1463-1468`). In `lib.diis.DIIS`, any vector of at least `INCORE_SIZE = 10000000` elements (80 MB) is written to an HDF5 temp file unless `incore=True` (`pyscf/lib/diis.py:31`, `:123-136`); `incore` follows `mycc.incore_complete`, default `False` (`cc/ccsd.py:1131`). So on anything but tiny systems CCSD DIIS does disk I/O every iteration by default.

### B12.3 ERI storage

Container: `class _ChemistsERIs` (`cc/ccsd.py:1630`), chemists' notation `(pq|rs)`, attributes `oooo, ovoo, oovv, ovvo, ovov, ovvv, vvvv` plus `fock`, `mo_energy`, `mo_coeff`, `nocc` (`:1632-1644`). `_common_init_` **rebuilds the Fock matrix** through `mycc._scf.make_rdm1`, `get_veff`, `get_fock` (`:1652-1655`) — one extra J/K build per `ao2mo` — and sets `mo_energy = fock.diagonal().real` (`:1665`).

`CCSDBase.ao2mo(self, mo_coeff=None)` (`:1407`) chooses:

```python
mem_incore = (max(nao_pair**2, nmo**4) + nmo_pair**2) * 8/1e6          # :1430
mem_now = lib.current_memory()[0]                                      # :1431
if (self._eris_file_writing is None and self._scf._eri is not None and
    (mem_incore+mem_now < self.max_memory or self.incore_complete)):   # :1432-1433
    return _make_eris_incore(self, mo_coeff)                           # :1434
elif getattr(self._scf, 'with_df', None):
    ...
    return _make_df_eris_outcore(self, mo_coeff)                       # :1436-1441
else:
    return _make_eris_outcore(self, mo_coeff)                          # :1443-1444
```

- In-core requires `mf._eri` (the s8 AO ERI array) to already exist. `RHF.get_jk` only creates it when `nao**4/1e6 + current_memory < 0.95*max_memory` (`scf/hf.py:2568-2572`, `:2312-2314`). If the SCF was run by something that never populates `_eri` (DF, or an external J/K engine), plain `ccsd.CCSD` goes to HDF5 even when RAM is plentiful.
- `_make_eris_incore` (`:1700`): `ao2mo.incore.full(mycc._scf._eri, eris.mo_coeff)` (`:1708`), then symmetry-packed NumPy arrays: `ovvv` as `(nocc, nvir, nvir_pair)` and `vvvv` as `(nvir_pair, nvir_pair)` (`:1722-1728`).
- `_make_eris_outcore` (`:1757`): every block is an `h5py` dataset in a temp file (`:1773-1779`); `vvvv` from `ao2mo.full(mol, orbv, eris.feri2, ...)` unless `mycc.direct` (`:1795-1805`); the rest from `ao2mo.outcore.half_e1` + `_ao2mo.nr_e2` with a prefetch thread (`:1810-1850`).
- `get_ovvv(self, *slices)` unpacks the packed `ovvv` on demand (`:1677-1683`).

DF variant, `dfccsd._make_df_eris(cc, mo_coeff=None)` (`cc/dfccsd.py:132`): **always HDF5** (`eris.feri = ccsd._eris_h5file(cc)`, `:143`; datasets at `:144-151`, `:190`), no in-core branch. It half-transforms the CDERI with `_ao2mo.nr_e2(eri1, mo, ijslice, aosym='s2', mosym='s1', out=Lpq)` over `with_df.loop()` (`:159-166`), keeps `Loo`/`Lov` in RAM, and stores the virtual–virtual three-index tensor on disk as `eris.vvL` with shape `(nvir_pair, naux)` (`:150-151`, `:165-166`). The four-index blocks other than `vvvv` are then assembled with `lib.ddot` (`:171-196`). `vvvv` is never stored.

### B12.4 `update_amps` and the dominant contractions

```python
def update_amps(mycc, t1, t2, eris)     # cc/ccsd.py:108
```

It asserts `isinstance(eris, _ChemistsERIs)` (`:111`), so custom integral containers must subclass `ccsd._ChemistsERIs`. Structure:

1. **Particle–particle ladder** first: `t2new = mycc._add_vvvv(t1, t2, eris, t2sym='jiba')` (`:121`), then `t2new *= .5` (`:122`).
2. One-body intermediates `fov`, `foo`, `fvv` (`:126-133`).
3. `_add_ovvv_(mycc, t1, t2, eris, fvv, t1new, t2new, fswap)` (`:139`, defined `:292`): loops over blocks of one virtual index reading `eris.ovvv[:,p0:p1]` with a prefetch thread (`:313-325`), unpacks the triangle (`:333-334`), and produces the `wVOov`/`wVooV` intermediates — in an HDF5 swap file unless `incore_complete` (`:135-138`, `:298-301`, `:359-364`). When not AO-direct it also runs a Python loop over `i` with `lib.einsum('jcd,cdbk->jbk', tau, vvvo)` (`:339-345`).
4. Main loop over virtual blocks `for p0, p1 in lib.prange(0, nvir, blksize)` (`:151-256`) with `blksize = min(nvir, max(BLKMIN, int((max_memory*.9e6/8-nocc**4)/unit)))`, `unit = nocc**2*nvir*7 + nocc**3 + nocc*nvir**2` (`:144-147`). The `o³v³` ring/particle–hole terms are here: `lib.einsum('bkic,jkca->bija', ...)` (`:211`), `lib.einsum('jkca,ckib->jaib', ...)` (`:225`), `lib.einsum('aikc,kcjb->aijb', ...)` (`:237`), `lib.einsum('kica,ckjb->ijab', ...)` (`:247`), each executed on a background thread via `lib.call_in_background` (`:212`, `:223`, `:238`, `:248`). Many lower-order terms use plain `numpy.einsum` (e.g. `:161-162`, `:195-196`, `:198`, `:206`, `:215`, `:242`).
5. Hole–hole ladder `lib.einsum('ijkl,klab->ijab', woooo, tau)` (`:266`), Fock dressing (`:269-272`), then symmetrisation and division by denominators in a Python loop over `i` (`:279-286`).

A FLOP model for the whole iteration is in `_flops(nocc, nvir)` (`:1905-1918`); the `vvvv` line is `nocc*(nocc+1)/2*nvir**4*2` (`:1915`).

**The ladder in detail.** `_add_vvvv(mycc, t1, t2, eris, out=None, with_ovvv=None, t2sym=None)` (`:366`) dispatches on the amplitude symmetry:

```python
if t2sym in ('jiba', '-jiba', '-jiab'):
    Ht2tril = _add_vvvv_tril(mycc, t1, t2, eris, with_ovvv=with_ovvv)
    nocc, nvir = t2.shape[1:3]
    Ht2 = _unpack_t2_tril(Ht2tril, nocc, nvir, out, t2sym)
else:
    Ht2 = _add_vvvv_full(mycc, t1, t2, eris, out, with_ovvv)          # :381-386
```

`_add_vvvv_tril` (`:389`) forms `tau = t2 + t1⊗t1` only for `i >= j` pairs, shape `(nocc*(nocc+1)/2, nvir, nvir)` (`:399-408`), and then:

- MO-integral path (`mycc.direct` false): `Ht2tril = eris._contract_vvvv_t2(mycc, tau, mycc.direct, out, log)` (`:439`).
- AO-direct path (`mycc.direct = True`): back-transform `tau` to the AO basis with `_ao2mo.nr_e2(tau.reshape(nocc2,nvir**2), aos, (0,nao,0,nao), 's1', 's1')` (`:415-417`), contract with AO integrals generated on the fly (`:420`), transform back (`:422-423`), and fold in the `ovvv` terms (`:425-436`).

`_ChemistsERIs._contract_vvvv_t2(self, mycc, t2, vvvv_or_direct=False, out=None, verbose=None)` (`:1685-1692`) forwards to the module function

```python
def _contract_vvvv_t2(mycc, mol, vvvv, t2, out=None, verbose=None)     # :477
    if vvvv is None or len(vvvv.shape) == 2:
        # AO-direct or vvvv in 4-fold symmetry
        return _contract_s4vvvv_t2(mycc, mol, vvvv, t2, out, verbose)  # :484-486
    else:
        return _contract_s1vvvv_t2(mycc, mol, vvvv, t2, out, verbose)  # :487-488
```

`_contract_s4vvvv_t2` (`:491`) is the hot kernel. Its inner step is two offset GEMMs into the result buffer:

```python
def contract_blk_(eri, i0, i1, j0, j1):
    ic = i1 - i0
    jc = j1 - j0
    #:Ht2[:,j0:j1] += numpy.einsum('xef,efab->xab', x2[:,i0:i1], eri)
    _dgemm('N', 'N', nocc2, jc*nvirb, ic*nvirb,
           x2.reshape(-1,nvir2), eri.reshape(-1,jc*nvirb),
           Ht2.reshape(-1,nvir2), 1, 1, i0*nvirb, 0, j0*nvirb)
    if i0 > j0:
        #:Ht2[:,i0:i1] += numpy.einsum('xef,abef->xab', x2[:,j0:j1], eri)
        _dgemm('N', 'T', nocc2, ic*nvirb, jc*nvirb,
               x2.reshape(-1,nvir2), eri.reshape(-1,jc*nvirb),
               Ht2.reshape(-1,nvir2), 1, 1, j0*nvirb, 0, i0*nvirb)     # :514-526
```

- Stored-`vvvv` branch (`:575-610`): block size `blksize = numpy.sqrt(max(BLKMIN**2, max_memory*.95e6/8/unit))`, capped at `(nvira+3)/4` (`:585-586`), with `unit = nvira*nvir_pair*2 + nvirb**2*nvira/4 + 1` (+`nvira*nvir_pair` when prefetching, `:577-581`). Rows of the packed `vvvv` are loaded with `lib.map_with_prefetch` (`:588-598`), expanded by the only `libcc` symbol used in RCCSD, `_ccsd.libcc.CCload_eri` (`:604-607`), then contracted.
- AO-direct branch (`:529-573`): `(μν|λσ)` computed per shell-block pair with `gto.moleintor.getints4c(..., aosym='s2kl', ...)` (`:546-548`), block size `max(BLKMIN, numpy.sqrt(max_memory*.9e6/8/nvirb**2/2.5))` capped at `(nvira+3)/4` (`:536-537`).
- `_contract_s1vvvv_t2` (`:613`) handles full-rank or complex `vvvv` with `lib.einsum('xcd,acbd->xab', x2, vvvv[p0:p1])` per block (`:640-641`).

DF ladder, `cc/dfccsd.py`. `dfccsd.RCCSD._add_vvvv` only asserts `not self.direct` and defers to the base (`:47-49`); the override is on the integral container:

```python
class _ChemistsERIs(ccsd._ChemistsERIs):
    def _contract_vvvv_t2(self, mycc, t2, direct=False, out=None, verbose=None):
        assert (not direct)
        return _contract_vvvv_t2(mycc, self.mol, self.vvL, self.vvL, t2, out, verbose)   # cc/dfccsd.py:127-130
```

and `_contract_vvvv_t2(mycc, mol, vvL, VVL, t2, out=None, verbose=None)` (`cc/dfccsd.py:61`) **re-assembles `(ab|cd)` from the three-index tensor every iteration, block by block, reading the HDF5 dataset inside the inner loop**:

```python
for i0, i1 in lib.prange(0, nvira, dmax):
    off0 = i0*(i0+1)//2
    off1 = i1*(i1+1)//2
    vvL0 = _cp(vvL[off0:off1])                                   # disk read
    for j0, j1 in lib.prange(0, i1, dmax):
        ijL = vvL0[tril2sq[i0:i1,j0:j1] - off0].reshape(-1,naux)
        eri = numpy.ndarray(((i1-i0)*(j1-j0),nvir_pair), buffer=eribuf)
        for p0, p1 in lib.prange(0, nvir_pair, vvblk):
            vvL1 = _cp(VVL[p0:p1])                               # disk read, repeated per (i,j) block
            eri[:,p0:p1] = lib.ddot(ijL, vvL1.T)
            vvL1 = None
        tmp = numpy.ndarray((i1-i0,nvirb,j1-j0,nvirb), buffer=loadbuf)
        _ccsd.libcc.CCload_eri(...)
        contract_blk_(tmp, i0, i1, j0, j1)                       # cc/dfccsd.py:105-122
```

There is an explicit `#TODO: check if vvL can be entirely loaded into memory` (`:95`). Per iteration this costs O(v⁴·naux) to rebuild the integrals plus O(o²v⁴) to contract, both through large GEMMs. Block sizes: `dmax = numpy.sqrt(max_memory*.7e6/8/nvirb**2/2)` capped at `(nvira+3)//4` (`:97-98`).

C symbols in `libcc` (`pyscf/lib/cc/CMakeLists.txt:16-17`, loaded at `pyscf/cc/_ccsd.py:19`) that the restricted closed-shell path touches:

| Symbol | Used at | What it does |
|---|---|---|
| `CCload_eri(out, eri, orbs_slice, nao)` | `cc/ccsd.py:552,566,604`; `cc/dfccsd.py:118` | OpenMP unpack of packed-triangular rows into `(i, nao, j, nao)` order (`pyscf/lib/cc/ccsd_pack.c:140-166`) |
| `CCsd_t_contract(...)` | `cc/ccsd_t.py:74` | Real (T) driver (B12.5) |
| `CCsd_t_zcontract(...)` | `cc/ccsd_t.py:72` | Complex (T) driver |

`ccsd_pack.c` also defines `CCmake_0213`, `CCsum021`, `CCmake_021`, `CCprecontract`, `CCsd_sort_inplace` (`ccsd_pack.c:29,56,80,111,180`), but none of them is referenced from `cc/ccsd.py`, `cc/rccsd.py` or `cc/dfccsd.py` in this clone (grep for `libcc.` returns only the lines in the table). In other words, the current RCCSD iteration is NumPy/`lib.einsum`/BLAS driven; the C library contributes only the triangle unpack. Other `libcc` users: `QCIsd_t_contract` (`cc/qcisd_t.py:72-74`), `CCuccsd_t_*` (`cc/uccsd_t.py:204-246`), `CCmmm_transpose_sum` (`grad/ccsd.py:334`).

### B12.5 (T)

```python
def kernel(mycc, eris, t1=None, t2=None, verbose=logger.NOTE)     # cc/ccsd_t.py:34
```

reached through `CCSD.ccsd_t(self, t1=None, t2=None, eris=None)` (`cc/ccsd.py:1525-1531`), which reuses cached integrals and checks semi-canonicality first (`:1530`).

- Preparation: `_sort_eri` writes a re-sorted integral tensor `eris_vvop` of shape `(nvir, nvir, nocc, nmo)` — to an HDF5 temp file by default, to RAM only if `mycc.incore_complete` (`cc/ccsd_t.py:45-50`, `:135-175`). `_sort_t2_vooo_` transposes `t2` **in place** to `t2T[a,b,i,j]` (`:221-222`) and restores it afterwards (`:125`, `:224-227`), and copies `vooo` (`:179`).
- Driver loop (`:106-123`): triangular blocks of virtual indices `[a0:a1] >= [b0:b1]`; each call hands four slabs of `eris_vvop` (`cache_row_a`, `cache_col_a`, `cache_row_b`, `cache_col_b`) to the C driver on a background thread (`:106`, `:113-114`, `:122-123`). Slab size:

```python
bufsize = (max_memory*.5e6/8-nocc**3*3*lib.num_threads())/(nocc*nmo)  #*.5 for async_io
bufsize *= .5  #*.5 upper triangular part is loaded
bufsize *= .8  #*.8 for [a0:a1]/[b0:b1] partition
bufsize = max(8, bufsize)                                              # cc/ccsd_t.py:101-104
```

- C driver (`pyscf/lib/cc/ccsd_t.c:378-432`):

```c
void CCsd_t_contract(double *e_tot,
                     double *mo_energy, double *t1T, double *t2T,
                     double *vooo, double *fvo,
                     int nocc, int nvir, int a0, int a1, int b0, int b1,
                     int nirrep, int *o_ir_loc, int *v_ir_loc,
                     int *oo_ir_loc, int *orbsym,
                     void *cache_row_a, void *cache_col_a,
                     void *cache_row_b, void *cache_col_b)
```

  It enumerates jobs `a >= b >= c` (`_ccsd_t_gen_jobs`, `:286-352`) and runs `#pragma omp for schedule (dynamic, 4)` over them (`:415-424`). Each job (`contract6`, `:227-284`) evaluates six index permutations through `get_wv` (`:72-103`), each of which is two small GEMMs — `dgemm_` of size `(nocc², nocc, nvir)` and `(nocc, nocc², nocc)` (`:88-93`) — followed by an `nocc³` scatter (`:96-102`), then `add_and_permute` and the denominator-weighted dot product `_ccsd_t_get_energy` (`:212-225`). Point-group symmetry uses the `sym_wv` variant (`:105-210`).
- Cost O(o³v⁴) (dominant) + O(o⁴v³), executed as ~v³ independent tiny GEMM pairs threaded over `(a,b,c)`.
- Memory: disk (or RAM) `8·v²·o·nmo` for `eris_vvop`; RAM for `t2T` (shared with `t2`), `vooo` (`8·v·o³`), four slabs sized by `bufsize`, and per thread `3·nocc³` doubles (`ccsd_t.c:402`) plus one shared `6·nocc³` int index table (`:393`).

Variants: `cc/ccsd_t_slow.py` (pure NumPy reference with all integrals in RAM, `:29-45`), `cc/uccsd_t.py`, `cc/uccsd_t_blocked.py` (memory-bounded UCCSD(T), block size from `max_memory`, `:72-99`), `cc/gccsd_t.py`, `cc/qcisd_t.py`, plus (T) Lambda/RDM modules. Full iterative triples/quadruples live in `cc/rccsdt.py`, `cc/uccsdt.py`, `cc/rccsdtq.py` with their own switchable einsum backend (`cc/rccsdt.py:47-50`); not analysed.

### B12.6 Extension points for a third-party RCCSD (no monkey-patching)

Subclass `pyscf.cc.ccsd.CCSD` (or `dfccsd.RCCSD`) and instantiate the subclass directly — the `cc.CCSD(mf)` / `mf.CCSD()` factories always return PySCF's own classes (`cc/__init__.py:83-120`). `mf.apply(MyCCSD)` works for callables (`scf/hf.py:2404-2406`).

| Hook | Signature (copied from source) | Called from | Notes |
|---|---|---|---|
| integrals | `ao2mo(self, mo_coeff=None)` (`cc/ccsd.py:1407`) | `_get_eris` (`:1245`), `kernel` (`:52`) | Must return a `ccsd._ChemistsERIs` subclass because of the assert at `:111`. Needs `fock`, `mo_energy`, `mo_coeff`, `nocc`, `mol` and the seven blocks, or whichever of them your `update_amps` uses. |
| ladder (object level) | `_add_vvvv(self, t1, t2, eris, out=None, with_ovvv=None, t2sym=None)` (`cc/ccsd.py:366`, bound `:1320`) | `update_amps` (`:121`); also Lambda/EOM/CISD code | Returns full `(nocc,nocc,nvir,nvir)` `Ht2` (not yet halved). |
| ladder (integral level) | `_contract_vvvv_t2(self, mycc, t2, vvvv_or_direct=False, out=None, verbose=None)` on the eris class (`cc/ccsd.py:1685`) | `_add_vvvv_tril`/`_add_vvvv_full` (`:420`, `:439`, `:467`, `:472`) | Receives `tau` already triangular-packed over `i>=j`; this is exactly what `dfccsd` overrides (`cc/dfccsd.py:127-130`). The narrowest hook for offloading the `o²v⁴` term. |
| amplitude update | `update_amps(self, t1, t2, eris)` (`cc/ccsd.py:108`, bound `:1321`) | `kernel` (`:75`) | Replace wholesale for a different factorisation. |
| energy | `energy(self, t1=None, t2=None, eris=None)` (`cc/ccsd.py:714`, bound `:1319`) | `kernel` (`:61`, `:96`) | Reads `eris.ovvo` and `eris.fock`. |
| initial guess | `init_amps(self, eris=None)` (`:1290`), `get_init_guess(self, eris=None)` (`:1288`) | `kernel` (`:53-56`) | Reads `eris.ovov`, `eris.fock`, `eris.mo_energy`. |
| DIIS | `run_diis(self, t1, t2, istep, normt, de, adiis)` (`:1446`); attribute `diis` may be a `lib.diis.DIIS` instance (`:64-65`); `amplitudes_to_vector(self, t1, t2, out=None)` / `vector_to_amplitudes(self, vec, nmo=None, nocc=None)` (`:1455-1461`) | `kernel` (`:78-79`, `:95`) | Setting `incore_complete = True` keeps DIIS and swap intermediates in RAM (`:67`, `:135-136`). |
| (T) | `ccsd_t(self, t1=None, t2=None, eris=None)` (`:1525`) | user | Module function `ccsd_t.kernel(mycc, eris, t1=None, t2=None, verbose=logger.NOTE)`. |
| per-iteration observer | attribute `callback` (`:1137`), called as `callback(locals())` (`:76-77`) | `kernel` | Sees `t1new`, `t2new`, `eris`, `istep`. |
| driver | `kernel(self, t1=None, t2=None, eris=None)` / `ccsd(...)` (`:1323-1343`), `_finalize` (`:1345`) | user | Pass `eris=` to skip `ao2mo` entirely. |

Things that would need patching rather than subclassing: the module-level helpers called by name inside `update_amps` (`_add_ovvv_`, `:139`), the `lib.einsum` backend (B10.2), and the factory functions' class choice.

---

## B13. Density fitting and the SCF driver

### B13.1 CDERI format

`class DF(lib.StreamObject)` (`pyscf/df/df.py:40`), alias `GDF = DF` (`:337`). `__init__(self, mol, auxbasis=None)` (`:103`).

- `DF._cderi` is either a NumPy array, an HDF5 filename / file object, or `None` (docstring `:59-73`). Shape `(naux, nao*(nao+1)/2)`, C order, auxiliary index **first**, AO pair packed as the lower triangle `i >= j` (`:64-71`). Element `[P, ij]` is `Σ_Q L⁻¹[P,Q] (Q|ij)` with `L` the Cholesky factor of the Coulomb metric, so `(ij|kl) ≈ Σ_P cderi[P,ij]·cderi[P,kl]` (see `get_eri`, `:269-275`).
- Triangle ordering is the `pack_tril` ordering; `df_jk.get_jk` relies on the diagonal sitting at `idx*(idx+1)//2+idx` (`pyscf/df/df_jk.py:330-332`).
- The docstring notes the attribute "is not compatible between the CPU and GPU implementations. It will not be transferred during the to_cpu() and to_gpu() calls" (`df/df.py:72-73`).
- `get_naoaux()` reads the row count from whatever `_cderi` is (`:248-257`); it can be smaller than `auxmol.nao_nr()` when linear dependencies were removed.

### B13.2 Building it

```python
def build(self)                      # df/df.py:147
def loop(self, blksize=None)         # df/df.py:214
def get_naoaux(self)                 # df/df.py:248
def get_jk(self, dm, hermi=1, with_j=True, with_k=True,
           direct_scf_tol=getattr(__config__, 'scf_hf_SCF_direct_scf_tol', 1e-13),
           omega=None)               # df/df.py:259-261
def ao2mo(self, mo_coeffs, compact=getattr(__config__, 'df_df_DF_ao2mo_compact', True))   # df/df.py:278-279
```

`build` (`:147-199`): if `_cderi` is preset and `auxmol is None` it is used as is (`:153-155`); otherwise `auxmol = addons.make_auxmol(self.mol, self.auxbasis)` (`:158`) and

```python
max_memory = self.max_memory - lib.current_memory()[0]                    # :164
if (nao_pair*naux*8/1e6 < .9*max_memory and not is_custom_storage):       # :167
    self._cderi = incore.cholesky_eri(mol, int3c=int3c, int2c=int2c,
                                      auxmol=auxmol,
                                      max_memory=max_memory, verbose=log) # :168-170
else:
    ... outcore.cholesky_eri_b(mol, cderi, dataname=self._dataname, ...)  # :194-196
```

Setting `_cderi_to_save` to a filename forces the disk path (`is_custom_storage`, `:163`).

In-core builder:

```python
def cholesky_eri(mol, auxbasis='weigend+etb', auxmol=None,
                 int3c='int3c2e', aosym='s2ij', int2c='int2c2e', comp=1,
                 max_memory=MAX_MEMORY, decompose_j2c='cd',
                 lindep=LINEAR_DEP_THR, verbose=0, fauxe2=aux_e2)          # pyscf/df/incore.py:129-132
    '''Returns: 2D array of (naux,nao*(nao+1)/2) in C-contiguous'''        # :133-136
```

- Metric: `j2c = auxmol.intor(int2c, hermi=1)` (`:149`), `scipy.linalg.cholesky(j2c, lower=True)` (`:154`), eigendecomposition fallback with `LINEAR_DEP_THR = 1e-7` (`:33`, `:156-158`, `:263-269`).
- Three-index integrals per AO-pair shell range via `gto.moleintor.getints3c(int3c, atm, bas, env, shls_slice, comp, aosym, ao_loc, cintopt, out=bufs1)` (`:194-195`), followed by a triangular solve through BLAS `trsm` (`:206-207`) written straight into `cderi[:,p0:p1]` (`:213`).
- Buffer length: `max_words = max_memory*.98e6/8 - low.size - cderi.size`, `buflen = min(max(int(max_words/naoaux/comp/3), 8), nao_pair)` (`:177-180`); the comment above the function warns "temporary memory usage is about twice as large as the return cderi array" (`:127-128`). The module default `MAX_MEMORY` when called directly is 2000 MB (`:30`).
- Raw (unfitted) integrals are available from `aux_e2(mol, auxmol_or_auxbasis, intor='int3c2e', aosym='s1', comp=None, out=None, cintopt=None, shls_slice=None)` (`:40-41`) and the metric from `fill_2c2e(mol, auxmol_or_auxbasis, intor='int2c2e', comp=None, hermi=1, out=None)` (`:115`).

Out-of-core builders (`pyscf/df/outcore.py`):

```python
def cholesky_eri(mol, erifile, auxbasis='weigend+etb', dataname='j3c', tmpdir=None,
                 int3c='int3c2e', aosym='s2ij', int2c='int2c2e', comp=1,
                 max_memory=MAX_MEMORY, auxmol=None, verbose=logger.NOTE)          # :39-41
def cholesky_eri_b(mol, erifile, auxbasis='weigend+etb', dataname='j3c',
                   int3c='int3c2e', aosym='s2ij', int2c='int2c2e', comp=1,
                   max_memory=MAX_MEMORY, auxmol=None, decompose_j2c='CD',
                   lindep=LINEAR_DEP_THR, verbose=logger.NOTE)                     # :109-112
def general(mol, mo_coeffs, erifile, auxbasis='weigend+etb', dataname='eri_mo', tmpdir=None,
            int3c='int3c2e', aosym='s2ij', int2c='int2c2e', comp=1,
            max_memory=MAX_MEMORY, verbose=0, compact=True)                        # :234-236
```

- `cholesky_eri_b` (what `DF.build` uses by default) writes an HDF5 **group** `j3c` with datasets `'0'`, `'1'`, … (`feri['%s/%d'%(dataname,istep)] = dat`, `:213-217`), each of shape `(naux, n_pairs_in_this_shell_batch)`; i.e. the file is blocked along the AO-pair axis. Batches are produced on a prefetch thread (`lib.map_with_prefetch(process, shranges)`, `:213`) with `buflen = min(max(int(max_memory*.24e6/8/naoaux/comp), 1), nao_pair)` (`:167`).
- `cholesky_eri` writes one contiguous 2-D dataset `(naux, nao_pair)` (`:75`) by doing `cholesky_eri_b` into a swap file and re-chunking (`:60-97`); selected by `DF._compatible_format` (`df/df.py:98`, `:187-190`).
- `general` is the upstream out-of-core "half-transform straight to disk" routine: `_ao2mo.nr_e2(dat, moij, ijshape, aosym_as_nr_e2, ijmosym)` per aux-row slab (`:282`), producing dataset `(naux, nij_pair)` (`:266`).

### B13.3 `DF.loop`

```python
def loop(self, blksize=None):
    if self._cderi is None:
        self.build()
    if blksize is None:
        blksize = self.blockdim                                           # df/df.py:215-218
    with addons.load(self._cderi, self._dataname) as feri:
        if isinstance(feri, numpy.ndarray):
            naoaux = feri.shape[0]
            for b0, b1 in self.prange(0, naoaux, blksize):
                yield numpy.asarray(feri[b0:b1], order='C')               # :220-224
        else:
            ...
            for dat in lib.map_with_prefetch(load, self.prange(0, naoaux, blksize)):
                yield dat                                                 # :240-241
```

- Default block is `blockdim = 240` auxiliary rows (`df/df.py:95`).
- In-core: yields row slices of the array (no copy when it is already C-contiguous).
- HDF5: block-format groups are reassembled across all column blocks by `_load_from_h5g(feri, b0, b1)` (`df/df.py:227-233`; `pyscf/ao2mo/outcore.py:481-492`), with one-block read-ahead on a single worker thread (`pyscf/lib/misc.py:438-449`; disabled if `ASYNC_IO` is false, `misc.py:434-436`, `:1111`).
- Each yielded block is `(nrow <= blksize, nao_pair)` `float64`, still triangle-packed.

### B13.4 `df_jk.get_jk`

```python
def get_jk(dfobj, dm, hermi=0, with_j=True, with_k=True, direct_scf_tol=1e-13)    # pyscf/df/df_jk.py:280
```

Three code paths:

1. **J only, CDERI not built** → integral-direct `get_j` (`:282-285`, `:415-506`): two passes of the libcint/`_vhf` three-centre driver with Schwarz screening and a Cholesky solve of the metric (`:473-502`). No CDERI is ever formed.
2. **DM tagged with MOs** (`getattr(dm, 'mo_coeff', None) is not None`, `:339`) — the normal SCF case, because `make_rdm1` returns `lib.tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ)` (`pyscf/scf/hf.py:892`). Occupied orbitals scaled by `sqrt(occ)` (`:353-357`), then per CDERI block:

```python
blksize = max(4, int(min(dfobj.blockdim, max_memory*.3e6/8/nao**2)))      # :360
buf = numpy.empty((blksize*nao,nao))                                      # :361
for eri1 in dfobj.loop(blksize):                                          # :362
    if with_j:
        # uses numpy.matmul
        vj += dmtril.dot(eri1.T).dot(eri1)                                # :365-367
    for k in range(nset):
        nocc = orbo[k].shape[1]
        if nocc > 0:
            buf1 = buf[:naux*nocc]
            fdrv(ftrans, fmmm, buf1, eri1, orbo[k], naux, nao,
                 (ctypes.c_int*4)(0, nocc, 0, nao), null, ctypes.c_int(0))   # :373-379
            vk[k] += lib.dot(buf1.T, buf1)                                # :380
```

   with `fmmm = _ao2mo.libao2mo.AO2MOmmm_bra_nr_s2`, `fdrv = _ao2mo.libao2mo.AO2MOnr_e2_drv`, `ftrans = _ao2mo.libao2mo.AO2MOtranse2_nr_s2` (`:289-291`). The C half-transform is an OpenMP loop over auxiliary rows, each doing one `dsymm_` of an unpacked `nao×nao` symmetric matrix against the `nao×nocc` coefficient block (`pyscf/lib/ao2mo/nr_ao2mo.c:399-415`, `:1240-1261`). The K accumulation `lib.dot(buf1.T, buf1)` has shape `(nao, naux_blk*nocc) × (naux_blk*nocc, nao)` and hits the SYRK shortcut in `ddot` when its conditions hold (B10.1). J is two matrix–vector-like products on the packed triangle: `dmtril` is `pack_tril(dm + dmᵀ)` with the diagonal halved (`:329-332`).
   Cost per SCF iteration: K is O(naux·nao²·nocc) for the half-transform plus O(naux·nocc·nao²) for the SYRK; J is O(naux·nao²).
3. **General DM without MO tag** (`:382-408`): half-transform with the full `nao×nao` density, `lib.unpack_tril(eri1, out=buf[1])`, then `lib.dot(buf1.reshape(-1,nao).T, buf2.reshape(-1,nao))` (`:399-407`), with `blksize = max(4, int(min(dfobj.blockdim, max_memory*.22e6/8/nao**2)))` (`:389`). Complex densities use `numpy.einsum`/`lib.einsum` on unpacked blocks (`:302-327`).

Because `blksize` is capped by `blockdim = 240`, the K build is always chunked into at most 240 auxiliary functions per step regardless of available memory, unless the caller raises `with_df.blockdim`.

Range-separated exchange goes through `DF.range_coulomb(omega)`, which keeps a second DF object (and a second CDERI) per `omega` in `self._rsh_df` (`df/df.py:262-267`, `:298-333`).

### B13.5 The `density_fit()` mixin

`SCF.density_fit(self, auxbasis=None, with_df=None, only_dfj=False)` (`pyscf/scf/hf.py:2316-2323`) → `df_jk.density_fit(mf, auxbasis=None, with_df=None, only_dfj=False)` (`pyscf/df/df_jk.py:31`):

- builds `with_df = df.DF(mol, auxbasis)` unless one is passed in, copying `max_memory/stdout/verbose` (`:77-96`);
- then `dfmf = _DFHF(mf, with_df, only_dfj)`; `return lib.set_class(dfmf, (_DFHF, mf.__class__))` (`:104-105`) — a dynamically created class `DFRHF` etc. with `_DFHF` first in the MRO.

`class _DFHF` (`:109`): `__name_mixin__ = 'DF'` (`:124`), `_keys = {'with_df', 'only_dfj'}` (`:126`). `__init__` copies the SCF `__dict__`, drops `_eri`, and sets `self.direct_scf = only_dfj` (`:130-138`) — so with full DF the incremental (ΔD) Fock build is off and `get_veff` always passes the full, MO-tagged density (`scf/hf.py:2203-2208`).

`_DFHF.get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None)` (`:150-179`) is a thin delegate:

```python
vj, vk = self.with_df.get_jk(dm, hermi, with_j, with_dfk,
                             self.direct_scf_tol, omega)                   # df/df_jk.py:175-176
```

falling back to `super().get_jk` when `with_df` is falsy (`:154-155`) or for exact K when `only_dfj` (`:177-178`). `undo_df()` strips the mixin with `lib.drop_class` (`:140-144`). The mixin also re-routes post-HF constructors: `MP2` → `self.DFMP2()` (`:252-256`), `CCSD` → `self.DFCCSD(frozen)` (`:260-265`), `CASCI/CASSCF` → DF versions (`:267-273`), and overrides `to_gpu` (`:275-277`, see B14.4).

**This gives a composition hook that needs no SCF subclass**: pass any object as `with_df`. What that object must provide, by reading the call sites: `get_jk(dm, hermi, with_j, with_k, direct_scf_tol, omega)` (`df_jk.py:175-176`), `reset(mol)` (`:146-148`), `auxbasis` (`:190-192`), truthiness; and for post-HF reuse `_cderi`, `get_naoaux()`, `loop(blksize=...)`, `auxmol`, `mol`, `blockdim`, `max_memory`, `stdout`, `verbose` (`mp/dfmp2.py:307-322`, `:448`, `:474`; `cc/dfccsd.py:141`, `:150`, `:159`).

### B13.6 SCF driver and its hooks

Module-level driver:

```python
def kernel(mf, conv_tol=1e-10, conv_tol_grad=None,
           dump_chk=True, dm0=None, callback=None, conv_check=True, **kwargs)    # pyscf/scf/hf.py:50-51
```

invoked by `SCF.scf(self, dm0=None, **kwargs)` (`:2097-2140`), aliased as `kernel = lib.alias(scf, alias_name='kernel')` (`:2141`). Flow, with every `mf.` call an override point:

| Step | Code | Line |
|---|---|---|
| overlap | `s1e = mf.get_ovlp(mol)` | `:125` |
| guess | `dm = mf.get_init_guess(mol, mf.init_guess, s1e=s1e, **kwargs)` | `:128` |
| core H | `h1e = mf.get_hcore(mol)` | `:132` |
| first V | `vhf = mf.get_veff(mol, dm)` | `:133` |
| orthogonaliser | `x_orth = mf.check_linear_dependency(s1e, log)` | `:136` |
| DIIS object | `mf_diis = mf.DIIS(mf, mf.diis_file)` or a user instance in `mf.diis` | `:148-158` |
| hook | `mf.pre_kernel(locals())` | `:166` |
| loop: Fock + DIIS | `fock = mf.get_fock(h1e, s1e, vhf, dm, cycle, mf_diis, fock_last=fock_last)` | `:175` |
| loop: diagonalise | `mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)` | `:176` |
| loop: occupations | `mo_occ = mf.get_occ(mo_energy, mo_coeff)` | `:177` |
| loop: density | `dm = mf.make_rdm1(mo_coeff, mo_occ)` | `:178` |
| loop: potential | `vhf = mf.get_veff(mol, dm, dm_last, vhf)` | `:179` |
| loop: energy | `e_tot = mf.energy_tot(dm, h1e, vhf)` | `:180` |
| loop: gradient norm | `mf.get_fock(h1e, s1e, vhf, dm)`; `mf.get_grad(mo_coeff, mo_occ, fock)` | `:186-187` |
| loop: convergence | `mf.check_convergence(locals())` if callable, else energy + gradient test | `:194-197` |
| loop: observers | `mf.dump_chk(locals())`; `callback(locals())` | `:199-203` |
| extra cycle | repeated `eig/get_occ/make_rdm1/get_veff/energy_tot` when `conv_check` | `:211-237` |
| hook | `mf.post_kernel(locals())` | `:241` |

Method signatures on `class SCF(lib.StreamObject)` (`:1677`):

```python
def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None)     # :2164-2165
def get_j(self, mol=None, dm=None, hermi=1, omega=None)                               # :2189
def get_k(self, mol=None, dm=None, hermi=1, omega=None)                               # :2194
def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1)           # :2200
def _eigh(self, h, s, overwrite=False, x=None)                                        # :1898
def eig(self, h, s, overwrite=False, x=None)                                          # :1910
get_fock = get_fock        # :1938 ; module fn get_fock(mf, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1,
                           #          diis=None, diis_start_cycle=None, level_shift_factor=None,
                           #          damp_factor=None, fock_last=None)  (:1122-1124)
def get_grad(self, mo_coeff, mo_occ, fock=None)                                       # :1942
def check_linear_dependency(self, s, verbose=None)                                    # :1889
def init_direct_scf(self, mol=None)                                                   # :2152
def _finalize(self)                                                                   # :2143
callback = None                                                                       # :1787
check_convergence = None                                                              # :2095
DIIS = diis.SCF_DIIS                                                                  # :1772
```

Notes that matter for an accelerator:

- **J/K funnel.** `get_j` and `get_k` call `self.get_jk(...)` (`:2192`, `:2197`), and `RKS.get_veff` calls only `ks.get_j`, `ks.get_jk`, `ks.get_k(..., omega=...)` (`pyscf/dft/rks.py:105-125`). Overriding `get_jk` alone therefore captures all Coulomb/exchange work for RHF and RKS, including range-separated hybrids. `RHF.get_jk` (`scf/hf.py:2563-2575`) adds the in-core `_eri` path on top of `SCF.get_jk`.
- **Direct (non-DF) path.** `SCF.get_jk` builds a `_vhf._VHFOpt` with Schwarz prescreening (`:2152-2161`, `:2169-2174`) and calls `_vhf.direct(dms, atm, bas, env, vhfopt=None, hermi=0, cart=False, with_j=True, with_k=True, out=None, optimize_sr=False)` (`pyscf/scf/_vhf.py:370-371`), which runs the OpenMP C driver over 8-fold-symmetric shell quartets (`nr_direct_drv(intor, 's8', jkscripts, ...)`, `_vhf.py:409-410`). `get_veff` passes the density difference when `direct_scf` is on (`scf/hf.py:2209-2217`).
- **Eigensolver.** `eig` delegates to `_eigh` (`:1928`). With the orthogonaliser `x` supplied by the driver it is a standard symmetric problem: `h = x.conj().T.dot(h).dot(x)`; `e, c = scipy.linalg.eigh(h, overwrite_a=True)`; `c = _adjust_phase_(x.dot(c))` (`:1904-1906`); without `x` it is `scipy.linalg.eigh(h, s, ...)` (`:1413`). `x` comes from one `scipy.linalg.eigh(s)` per SCF run (`:1387-1403`). The comment at `:1924-1927` documents the intent: subclasses redefine `eig`, low-level changes go in `_eigh`.
- **DIIS.** `mf.DIIS` is `scf.diis.CDIIS` (`pyscf/scf/diis.py:40`, alias at `:66`), commutator error vector, `space = 8` (`diis.py:41-46`); invoked from `get_fock` as `diis.update(s1e, dm, f, mf, h1e, vhf, f_prev=fock_last)` (`scf/hf.py:1166-1167`). Assigning a DIIS instance to `mf.diis` makes the driver reuse it (`:148-149`).
- **RKS.** `class RKS(KohnShamDFT, hf.RHF)` (`pyscf/dft/rks.py:619`) with `get_veff = get_veff` (`:630`); XC goes through `ni.nr_rks(mol, ks.grids, ks.xc, dm, max_memory=max_memory)` (`:81`) where `ni = ks._numint`. Replacing `mf._numint` with an object exposing the same methods is the composition hook for XC. The returned potential is tagged: `lib.tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=vk)` (`:140`), and `energy_elec` reads those tags, so a custom `get_veff` must set them.
- **Post-SCF Fock rebuilds.** MP2/CCSD integral setup calls `mf.make_rdm1`, `mf.get_veff`, `mf.get_fock` again (`cc/ccsd.py:1652-1655`; `mp/mp2.py:904-906` for non-canonical cases), so an overridden `get_jk` is exercised there too.

---

## B14. PySCF's own extension and dispatch conventions

### B14.1 `lib.StreamObject`

`class StreamObject` (`pyscf/lib/misc.py:642`): base of every method object.

- Chaining API: `run(*args, **kwargs)` = `set(**kwargs)` then `kernel(*args)`, returns `self` (`:691-700`); `set(**kwargs)` is plain `setattr` with no validation (`:702-721`), `__call__ = set` (`:724`); `apply(fn, *args, **kwargs)` returns `fn(self, *args, **kwargs)` (`:726-732`).
- Hooks: `pre_kernel(self, envs)` and `post_kernel(self, envs)` are no-op methods meant to be overridden; they receive the driver's `locals()` (`:677-689`; called from `scf/hf.py:166`, `:241`).
- `copy()` is a shallow copy via `view` (`:755-757`); `reset()` raises `NotImplementedError` by default (`:761-765`).
- Pickling drops `stdout` and any excluded keys (`generate_pickle_methods`, `:617-638`, `:759`).

### B14.2 `_keys` and attribute checking

- `_keys` is a class-level set of legal attribute names (`misc.py:666`); each subclass adds its own (`scf/hf.py:1789-1797`, `df/df.py:101`, `df/df_jk.py:126`, `mp/mp2.py:619-623`, `cc/ccsd.py:1139-1148`).
- `check_sanity()` unions `_keys` over the MRO and warns — once per message, to stderr — about public instance attributes not in the set, distinguishing "Overwritten attributes" (name exists on the class, e.g. a method shadowed by an instance attribute) from unknown names (`misc.py:738-751`, `:769-796`). It only runs when `SANITY_CHECK and self.verbose > 0` (`:746`), and attributes starting with `_` are ignored (`:774`).
- `_keys` is also the contract for conversions: `to_gpu` converts only attributes listed in the GPU class's `_keys` (B14.4), and `_transfer_attrs_` copies only attributes known to the destination class (`scf/hf.py:2494-2513`).

Practical rule for a third-party subclass: declare `_keys = {...}` for every new public attribute, or prefix it with `_`.

### B14.3 `view`, dynamic classes and mixins

```python
def view(obj, cls)                                  # misc.py:611   new instance of cls sharing obj.__dict__
def make_class(bases, name=None, attrs=None)        # misc.py:941
def set_class(obj, bases, name=None, attrs=None)    # misc.py:963
def drop_class(cls, base_cls, name_mixin=None)      # misc.py:970
def replace_class(cls, old_cls, new_cls)            # misc.py:1003
```

- `view` does `cls.__new__(cls)` and `new_obj.__dict__.update(obj.__dict__)` — `__init__` is **not** run (`:611-615`).
- `make_class` builds `type(name, bases, attrs)` and memoises it in `_registered_classes[(name, bases)]`; the default name concatenates each base's `__name_mixin__` or `__name__` (`:950-961`). So `(_DFHF, RHF)` → class `DFRHF`, created once per process.
- `set_class` assigns `obj.__class__ = cls` and copies `__module__` from the original class (`:963-968`). The dynamic class therefore reports the wrapped class's module — which matters because `to_gpu` derives the target module from `__module__`.
- `drop_class` removes a mixin from the MRO and rebuilds intermediate dynamic classes (`:970-1001`); `replace_class` swaps one base for another, used by the RHF↔UHF↔GHF converters (`:1003-1024`; `pyscf/scf/addons.py:673-677`).

The mixin pattern, as practised by `_DFHF` (`df/df_jk.py:104-148`): a plain class holding the overriding methods and a `_keys` set; a function that instantiates it from an existing object's `__dict__` and calls `lib.set_class(obj, (Mixin, obj.__class__))`; an `undo_*` method using `lib.drop_class`; `super().method(...)` to reach the wrapped implementation (`df_jk.py:155`, `:178`). The same pattern is used for SOSCF, solvent, QM/MM, smearing and X2C wrappers. **This is the sanctioned way to decorate an existing mean-field object without subclassing each of RHF/UHF/RKS/… separately**, and it composes (`mol.RKS().density_fit().PCM()`), subject to MRO order.

### B14.4 `to_gpu` on the PySCF side

```python
def to_gpu(method, out=None)        # pyscf/lib/misc.py:1616
```

A PySCF class opts in by binding it: `to_gpu = lib.to_gpu` (e.g. `scf/hf.py:2631` for RHF, `dft/rks.py:644`, `df/df.py:335`, `mp/mp2.py:825`, `mp/dfmp2_native.py:248`, `cc/ccsd.py:1499`). Base classes that should not convert raise instead (`SCF.to_gpu`, `scf/hf.py:2515-2518`; `KohnShamDFT.to_gpu`, `dft/rks.py:595-596`). There is **no registry**: the GPU counterpart is found by name.

Algorithm:

1. Already a GPU object → returned unchanged (`if method.__module__.startswith('gpu4pyscf'): return method`, `:1625-1626`).
2. `import gpu4pyscf`; on failure print an install hint and re-raise `ImportError` (`:1629-1635`).
3. Scanners are unwrapped (`:1638-1639`).
4. `mod = import_module(method.__module__.replace('pyscf', 'gpu4pyscf'))` (`:1642`). A module-level `from_cpu(method)` in the GPU module takes over completely if present (`:1643-1646`).
5. `cls = getattr(mod, method.__class__.__name__)` (`:1650`); a class-level `from_cpu` also takes over (`:1652-1653`).
6. Otherwise `out = method.view(cls)` (`:1655`), then attribute conversion:

```python
cls_keys = set.union(*[getattr(cls, '_keys', ()) for cls in out.__class__.__mro__[:-1]])
cpu_keys = set.union(*[getattr(cls, '_keys', ()) for cls in method.__class__.__mro__[:-1]])
# Discards keys that are only defined in CPU classes
discards = cpu_keys.difference(cls_keys)
for k in discards:
    out.__dict__.pop(k, None)

for key, val in method.__dict__.items():
    # Convert only the keys that are defined in the corresponding GPU class
    if key in cls_keys and key not in _ATTRIBUTES_IN_NPARRAY:
        if isinstance(val, numpy.ndarray):
            val = cupy.asarray(val)
        elif hasattr(val, 'to_gpu'):
            val = val.to_gpu()
    setattr(out, key, val)                                      # misc.py:1661-1675
```

   - Attributes in the GPU class's `_keys`: NumPy arrays become CuPy arrays, objects with `to_gpu` are converted recursively, except the names in `_ATTRIBUTES_IN_NPARRAY = {'kpt', 'kpts', '_kpts', 'kpts_band', 'mesh', 'frozen'}` (`:1611`).
   - As written, `setattr(out, key, val)` sits outside the `if`, so **every** instance attribute of the CPU object is (re)assigned onto the GPU object unconverted, including ones just popped by the "discards" loop. The discard therefore has no lasting effect for attributes present in `method.__dict__`. This is my reading of the indentation at `:1668-1675`; whether it is intended is **uncertain**.
7. `_scf` and `_numint` are converted even though they are not in `_keys` (`_ADDITIONAL_ATTRIBUTES`, `:1614`, `:1677-1680`).
8. `out.reset()` is called if it exists (`:1681-1685`).

When a counterpart is missing there is no fallback: step 4 raises `ModuleNotFoundError` if `gpu4pyscf.<same.module.path>` does not exist, and step 5 raises `AttributeError` if the module exists but has no class of that name. (Whether a given module exists in gpu4pyscf is covered in the gpu4pyscf analysis; e.g. `pyscf.cc.ccsd.CCSD.to_gpu()` needs a module `gpu4pyscf.cc.ccsd`.)

Mixins override the method and convert in two stages, e.g. `_DFHF.to_gpu`: `obj = self.undo_df().to_gpu().density_fit()`; `return lib.to_gpu(self, obj)` (`df/df_jk.py:275-277`) — the `out=` argument is how a pre-built GPU object gets its attributes filled. Some helpers hard-code their target: `NumInt.to_gpu` returns `gpu4pyscf.dft.numint.NumInt().set(omega=self.omega)` (`pyscf/dft/numint.py:3028-3034`); `Mole.to_gpu` returns `gpu4pyscf.gto.mole.Mole.from_cpu(self)` if that class exists, else `self` (`pyscf/gto/mole.py:4023-4028`).

`omniobj` (`misc.py:1585-1608`) is a placeholder whose every attribute returns a default, set up so that a class can be instantiated without a real `mol`/`mf` ("cls(omniobj)", comment at `:1599-1602`). `lib.to_gpu` in this clone uses `method.view(cls)` and does not reference `omniobj`.

**Trap for third-party subclasses.** A subclass of `pyscf.scf.hf.RHF` defined in, say, `hyperqc.scf` inherits `to_gpu = lib.to_gpu`. Its `__module__` contains no `'pyscf'`, so step 4 re-imports the subclass's own module, step 5 finds the subclass itself, and step 6 produces a "GPU" object of the same CPU class with its arrays turned into CuPy arrays. A third-party class must override `to_gpu` (and provide its own inverse) explicitly.

### B14.5 Conversions between references

`SCF.to_rhf/to_uhf/to_ghf/to_rks/to_uks/to_gks/to_ks` (`scf/hf.py:2423-2492`) call `scf.addons.convert_to_rhf(mf, out=None, remove_df=False)` (`pyscf/scf/addons.py:689`), `convert_to_uhf` (`:601`), `convert_to_ghf` (`:754`). They look the object's class up in a fixed `known_cls` table of PySCF classes (`addons.py:733-739`), build the new class with `lib.replace_class` (`:677`), and raise `NotImplementedError("Incompatible object types…")` if no class in the MRO is in the table (`:665-672`). A third-party subclass of `RHF` still matches because the search walks the MRO, but the result is rebuilt around PySCF's target class with the remaining bases substituted. The post-HF factories call these converters (`mp/__init__.py:54-55`, `cc/__init__.py:110-111`) — only when `mf.istype('RHF')` is false, and `istype` compares class **names** along the MRO (`scf/hf.py:2520-2532`), so a subclass of `RHF` passes through untouched.

### B14.6 Small helpers that shape the API

| Helper | Location | Meaning |
|---|---|---|
| `lib.alias(fn, alias_name=None)` | `misc.py:814-848` | Generates a method that calls `self.<fn name>(...)` by name, so an override of the original is honoured (used for `kernel = lib.alias(scf, alias_name='kernel')`, `scf/hf.py:2141`). Overriding `scf` therefore also changes `kernel`, but not vice versa. |
| `lib.module_method(fn, absences=None)` | `misc.py:850-914` | Turns a module function into a method whose missing arguments default to same-named attributes (`make_rdm1 = lib.module_method(make_rdm1, absences=['mo_coeff', 'mo_occ'])`, `scf/hf.py:2075`). |
| `lib.class_as_method(cls)` | `misc.py:916-929` | `mf.X(...)` → `X(mf, ...)`; how post-HF constructors are attached (`scf.hf.RHF.DFMP2 = lib.class_as_method(DFMP2)`, `mp/dfmp2.py:281`). |
| `lib.invalid_method(name)` | `misc.py:931-938` | Replacement method that raises `NotImplementedError`; used to de-register an inherited method. |
| `lib.omnimethod` | `misc.py:604-609` | Descriptor allowing a function to be called on the class or the instance. |
| `lib.temporary_env(obj, **kwargs)` | `misc.py:1396-1430` | Context manager that sets attributes and restores them on exit; upstream uses it to swap prescreening functions (`scf/hf.py:2183`). |
| `lib.with_doc(doc)` | `misc.py:798-812` | Docstring decorator. |

Registration of post-SCF methods on SCF classes is done by plain attribute assignment at import time of the post-SCF module (`scf.hf.SCF.CCSD = CCSD`, `cc/__init__.py:92`; `scf.hf.RHF.MP2 = lib.class_as_method(MP2)`, `mp/mp2.py:860`; `scf.hf.RHF.DFCCSD = ...`, `cc/dfccsd.py:58`), made lazy by `SCF.__getattr__`, which imports `pyscf.__all__` and retries (`scf/hf.py:1834-1838`). In other words PySCF's own "registry" is class-attribute assignment; a third party adding `scf.hf.RHF.MyMethod = ...` would be doing the same thing upstream does, but it is still a global mutation of PySCF classes.

### B14.7 Configuration and plugins

- Config convention: every tunable default is `getattr(__config__, '<module_path>_<Class>_<name>', default)`, e.g. `conv_tol = getattr(__config__, 'scf_hf_SCF_conv_tol', 1e-9)` (`scf/hf.py:1762`), `blockdim = getattr(__config__, 'df_df_DF_blockdim', 240)` (`df/df.py:95`), `EINSUM_BACKEND = getattr(misc.__config__, 'lib_einsum_backend', None)` (`lib/numpy_helper.py:35`). These are read when the defining module is imported (class bodies), so they must be set before import.
- `pyscf/__config__.py` `exec`s the first existing file among `$PYSCF_CONFIG_FILE`, `./.pyscf_conf.py`, `~/.pyscf_conf.py` (`__config__.py:23-34`); `PYSCF_MAX_MEMORY` and `PYSCF_TMPDIR` are read from the environment (`:12-13`).
- Namespace plugins: `pyscf` extends its `__path__` from `$PYSCF_EXT_PATH` (`pyscf/__init__.py:44-63`) or via `pkgutil.extend_path` (`:70`, `:78`). A separately installed distribution can thus provide `pyscf.<newmodule>` (this is how `pyscf-forge` and the `pyscf.tblis_einsum` module arrive). It adds modules; it does not replace existing ones.
- `pyscf.M(**kwargs)` returns a `pbc.gto.Cell` if a lattice `a` is given, else `gto.M(**kwargs)` (`pyscf/__init__.py:106-112`).

### B14.8 Summary: supported mechanisms vs. patching

Supported, used by upstream itself:

1. Subclass and override methods (`mpi4pyscf`; `dfccsd.RCCSD`; `dfmp2_slow.DFMP2`).
2. Mixin + `lib.set_class` to decorate an existing object (`_DFHF`).
3. Composition through attributes read by the drivers: `mf.with_df`, `mf._numint`, `mf.grids`, `mf.diis`/`mf.DIIS`, `mf.callback`, `mf.check_convergence`, `mycc.diis`, `mycc.callback`, the `eris` argument of every post-HF `kernel`.
4. Pre-seeding data attributes: `with_df._cderi` (array or file) and `_cderi_to_save` (`df/df.py:56-63`, `:153-155`), `mf._eri`, `ovL=` for DF-MP2 (`mp/dfmp2.py:247`), `eris_file` for CC (`cc/ccsd.py:1093-1099`).
5. Config keys and namespace plugins.
6. `to_gpu`/`from_cpu` naming convention for conversions.

Requires modifying PySCF objects globally (monkey-patching): changing what `lib.einsum`/`lib.dot` do for existing PySCF code (module-level functions bound at import, backend global fixed at import); changing which class the `mp.MP2`/`cc.CCSD`/`mf.CCSD()` factories return; replacing module-level helpers called by name inside kernels (`ccsd._add_ovvv_`, `df_jk.get_jk`, `dfmp2._init_mp_df_eris`); making `mf.to_gpu()` return a non-gpu4pyscf class without subclassing.
