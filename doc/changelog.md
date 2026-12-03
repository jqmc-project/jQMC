(changelog)=

# Change Log

## v0.3.0a2 (alpha)

### Input consistency

* **Breaking: inconsistent boundary conditions are refused.** A Hamiltonian
  and its Coulomb potential must both be periodic or both use open boundary
  conditions. A complex Bloch pGTO leaf requires a periodic structure and now
  raises a clear `pbc_flag` error before an overlap calculation.

### Native composite atomic orbitals

* The real and complex (twist) Rust backends now preserve every child of an
  `AOs_composite_data` in Python order, including repeated GTO, pGTO,
  plane-wave, and B-spline children. Native MCMC and GFMC therefore accept the
  same composite AO layouts as the XLA backend.

### Unit-norm Gaussian AOs

* **Every Gaussian AO has unit norm, for any stored contraction.** Primitives
  are normalized per Cartesian component and per real spherical harmonic (as
  in GAMESS), and every contraction is normalized when the AOs are evaluated,
  so a contracted AO depends only on the direction of its contraction vector.
  The TREXIO import accepts any distribution of the AO normalization over
  `basis.prim_factor`, `basis.shell_factor` and `ao.normalization` and
  rescales the MO coefficients, so every orbital is the source orbital. The
  TREXIO import stores unit-norm contractions, and the optimizer and `jqmc-tool
  vmc average-wf` keep them at unit norm and the SD / AGPn MO rows orthonormal,
  so the optimization no longer drifts along the contraction scale; `opt_lambda_basis_coeff`
  and `opt_J3_basis_coeff` optimize the contraction directions, and
  one-primitive shells have none to optimize. See the normalization
  conventions in the AO notes.
* **Breaking: files and bases of earlier versions.** The `ao_coefficient_scales`
  field no longer exists, and a Hamiltonian HDF5 file holding a field that
  this version does not define (an older layout) is refused at load with a
  message; there is no conversion. An earlier file in the same layout loads,
  but its Cartesian $d$ and higher shells, and hand-built contractions that
  were not normalized, evaluate differently: regenerate such files and bases,
  for example with `jqmc-tool trexio convert-to`.

### Three-body Jastrow basis

* **Breaking: the J3 basis is a Gaussian AO basis only.** The three-body
  Jastrow accepts Cartesian or spherical GTOs and periodic pGTOs, independent
  of the determinant basis. The MO-basis J3 and the plane-wave, B-spline and
  composite J3 bases are removed. `-j3 mo` is removed from `jqmc-tool trexio
  convert-to` and `jqmc-tool qe`, whose `-j3` choices are `none`, `ao`,
  `ao-full`, `ao-small`, `ao-medium` and `ao-large`. Building an MO J3 is
  refused, and a Hamiltonian HDF5 file with an MO J3 is refused at load with a
  message; there is no conversion: regenerate such files with an `ao*` J3.
* A single-k `jqmc-tool qe --kind pw` or `--kind bspline` conversion builds
  its `ao*` J3 from the UPF exponent seeds, with the same periodic pGTO
  builder as the tiled and twist-averaged conversions.

### Orthonormal MOs

* **Every MO set used by a geminal is orthonormal in its AO overlap.** An SD,
  AGPn or MO-basis AGP whose MOs are not orthonormal (every entry of
  $C^{*} S C^{T} - 1$ within $10^{-8}$) is now refused when it is built,
  loaded from a Hamiltonian file, a twist-averaged file or a restart
  checkpoint, or used to start a run; it used to be accepted with a warning.
  Files written before this convention, for example with MOs scaled by
  $\sqrt{\Omega}$ or with non-orthonormal projected MOs, are refused and must
  be regenerated from their TREXIO or QE source; no conversion is provided.
* **Every converter orthonormalizes.** The TREXIO import and every QE
  conversion kind (`pw` with or without a truncation cutoff, `bspline`,
  `pgto`, `pgto+pw`, `pgto+bspline`, single twist, twist average and tiled)
  orthonormalize the selected occupied rows in the full AO overlap, so each
  determinant changes by a constant factor only, also when the occupied bands
  are not the lowest ones. Linearly dependent rows are refused. The
  `--orthonormalize/--no-orthonormalize` option of `jqmc-tool qe` is removed,
  and an unknown QE conversion option is refused.
* **Fix: tiled B-spline conversion with an empty k block.** A tiled
  `-k bspline` conversion with `--orbital-selection occupation`, where the
  rule selects no band of one primitive k point, failed in the
  orthonormality check with a reshape error. An empty k block now has its
  empty overlap and the conversion succeeds.
* **Fix: SD MO rows no longer drift by rotations among the occupied orbitals.**
  A rotation among the occupied MOs of one spin channel of an SD (with time
  reversal and an open shell: among the paired MOs or among the unpaired ones)
  changes the wave function by a constant only, so it has no gradient, and the
  optimizer step used to move the MOs along it at random with the sampling
  noise. The orbitals stayed orthonormal and their span converged, but the
  individual rows wandered, and `jqmc-tool vmc average-wf` could refuse the
  steps of a converged run by its MO-row coherence check. The SD optimizer
  step now contains no such rotation; the variational space and the
  parameter count are unchanged. This does not enable AGPn MO optimization;
  its restriction is described under "AGPn geminal optimization" below.
* **Output: the MO step line is renamed.** The debug line `S-Stiefel tangent`
  of each MO block is now `Orbital tangent step`, and its
  `jqmc_output.jsonl` key `blocks[].s_stiefel_tangent` is now
  `blocks[].orbital_tangent_step`, with the same two norms.

### Normalized pairing matrix

* **Every AGP / AGPn pairing matrix is normalized to the number of pairs,**
  $\langle G|G\rangle = \mathrm{Tr}(\lambda_p^{\dagger} M_\uparrow \lambda_p M_\downarrow^{T}) = N_\downarrow$
  with $M$ the overlap of the geminal orbitals ($\sum_k\lambda_k^2 = N_\downarrow$
  for an AGPn). A pairing matrix that deviates by more than $10^{-8}$ is refused
  when the wave function is built, loaded from a Hamiltonian file, a
  twist-averaged file or a restart checkpoint, or used to start a run; files
  written before this convention must be regenerated. Geminals converted from
  an SD already satisfy it. The rank truncations, the spherical projection,
  the optimizer and `jqmc-tool vmc average-wf` normalize, so the optimization
  no longer drifts along the scale of the pairing matrix;
  `AGP_data.normalized()` / `AGPn_data.normalized()` normalize a hand-built one.
  Without time reversal, the global phase of a complex pairing matrix is kept
  from one optimizer step to the next.

### Open-shell canonical form

* **The unpaired orbitals of an open-shell SD, AGP or AGPn have one stored
  form.** They are orthonormal in the overlap of the geminal orbitals, and the
  paired block has no component along them on the up-spin index (with time
  reversal, on both indices). The optimizer and `jqmc-tool vmc average-wf`
  restore this form after every step and after the mean, so the optimization
  no longer drifts along the unpaired-orbital mixing or the paired-block shift;
  the wave function changes by a constant factor only. Geminals converted from
  UHF or ROHF determinants are already in this form and are unchanged. The pairing
  matrix is normalized after the projection, which can change it. See the
  normalization conventions in the AO notes.
* **Breaking: an open-shell geminal off this form is refused** (deviation
  above $10^{-8}$) when the wave function is built, loaded from a Hamiltonian
  file, a twist-averaged file or a restart checkpoint, or used to start a run.
  Files written before this convention must be regenerated; no conversion is
  provided.

### AGPn geminal optimization

* **Breaking: `fix_geminal_rank` and the geminal optimization of an AGPn are
  being refactored and are refused for now.** `opt_geminal = true` on an
  `AGPn_data` geminal, or on an `AGP_data` with a positive
  `fix_geminal_rank` (which would convert it to `AGPn_data`), raises an
  error before any sampling, in the Python API, the `jqmc` CLI and the twist
  driver. Both will return in a later release. Until then, use an SD
  geminal with `opt_geminal = true`, which optimizes its MO coefficients and
  can be combined with `opt_lambda_basis_exp` / `opt_lambda_basis_coeff`, or
  an AGP geminal without `fix_geminal_rank`, which is optimized in full rank
  as before. The Jastrow parameters of an AGPn wave function are still
  optimized with `opt_geminal = false`.

### Restart checkpoint size limit

* **`[control] max_restart_chk_size_gb`** (default `10.0`, 1 GB = 10^9
  bytes) bounds the restart checkpoint as a whole, summed over all MPI
  processes and, for a twist-averaged run, over the checkpoint directory.
  It is read again on every run.
* **MCMC history in blocks.** `mcmc` and `vmc` jobs store the measurement
  history as weighted means over blocks of `L` consecutive measurement
  steps per walker, with `L` chosen automatically from 1, 2, 10, 20, 100,
  ... so that the checkpoint fits. Short runs keep `L = 1` and unchanged
  results. With `L > 1` the warm-up must be a multiple of `L` and the
  number of bins cannot exceed the number of blocks; the run checks both
  before sampling and `jqmc-tool mcmc` checks them against the stored `L`.
  The parameter derivatives of `parameter_derivatives = true` are stored the
  same way.
* **LRDMC.** The history format is unchanged. A run whose checkpoint would
  exceed the limit stops before sampling and names the limit it needs.
* **Twist-averaged runs that stop early.** A twist-averaged MCMC or LRDMC
  run that stops (for example at `max_time`) before it has enough samples
  for the requested bins now keeps its checkpoint, reports each stopped twist
  as any run stopped by `max_time` does, prints that there are not enough
  samples yet and ends normally; `restart = true` then completes the
  run, sampling again the twists that are not complete. Before, such a run
  stopped with an error and lost the sampled steps, and on several MPI
  processes it could hang.
* **Checkpoint format.** MCMC checkpoints carry the block length. MCMC
  checkpoints written by earlier versions are not read; run the calculation
  again from the Hamiltonian file.

### Orbital tiling

* **pGTO+B-spline tiled blocks.** `jqmc-tool qe --kind pgto+bspline --tiling`
  (and `QE_Workflow(kind="pgto+bspline", tiling=...)`) now converts Gamma, a
  selected supertwist or every sector with `--twist-average`. Each primitive k
  block keeps its pGTO child and its B-spline residual child at that k;
  energies, forces, stress, MCMC, both LRDMC drivers, MPC and restarts work
  on the XLA and native routes.

### Smeared QE and TREXIO sources

* **`--orbital-selection integer|occupation`** on `jqmc-tool qe` and
  `jqmc-tool trexio convert-to` (Python: `orbital_selection`, also on
  `QE_Workflow` and `WF_Workflow`) chooses the determinant orbitals from the
  source occupations. The default `integer` is unchanged and still refuses
  fractional occupations. `occupation` converts smeared QE and periodic
  TREXIO states into a canonical fixed-N trial state: per spin it clips every
  occupation to [0, 1], sorts largest first (ties keep the k index, band index
  order) and takes the first `N_up` / `N_dn`, once per twist or, with
  `--tiling`, once per supercell coset, so k blocks may hold different numbers
  of orbitals. The electron numbers come from `nelec` and `tot_magnetization`
  (TREXIO: its electron numbers); non-integer spin populations are refused.
  Warnings name the twist, spin and bands when a selected orbital is not fully
  occupied, a fully occupied one is left out, or the boundary splits equal
  occupations. The converted file records the choice in `/orbital_selection`.

### Precision modes

* **Production CPU runs use the Rust kernels in fp64.** Rust does not
  implement mixed precision, so a mixed-precision run on this production
  route is refused before the run starts. Mixed precision remains available
  through the JAX/XLA APIs; production GPU runs use JAX/XLA and support it.
  The CPU examples that used mixed precision now run in full precision.

### Documentation

* The README opens with an overview graphic of the features and, with the
  manual front page, links the AiiDA plugin
  [aiida-jQMC](https://github.com/jqmc-project/aiida-jQMC) as the way to
  automate jQMC studies and the validation and benchmark results in
  [jQMC-benchmark](https://github.com/jqmc-project/jQMC-benchmark).
* `jqmc-workflow-example04` runs its QE SCF calculations with `pw.x`
  beforehand, outside the workflow: the script writes the `pw.x` inputs, and
  the pipeline starts from the QE results. `jqmc_workflow` submits only jQMC
  jobs, each judged by its run in `jqmc_output.jsonl`.

### Output

* **`jqmc_output.jsonl`.** A `job_type = "vmc"` run now also writes its
  results as data, one JSON object per line, to `jqmc_output.jsonl` in the
  working directory (MPI rank 0): a `run` record with the environment, the
  input parameters, the system and the run metadata, one `step` record per
  optimization step, and an `end` record at completion or an `error` record
  when an exception stops the run. Numbers are stored at full precision; a
  value is in the file exactly when its line is printed at the run's
  verbosity.
  `restart = false` creates the file anew and `restart = true` appends to it,
  so the file follows the checkpoint; a last line cut off by a killed run is
  ignored by the readers and removed before a restart appends. An error found
  before the run starts (a TOML file that cannot be read, a missing required
  key, an invalid `job_type`, ...) is recorded as a run with `job_type` null and its `error`
  record, appended when `restart` is not known; for a missing required key
  the record carries the printed message, and the exit status stays 1. The
  text log is unchanged. The manual page "Machine-readable output" describes
  the format.
* **`jqmc_output.jsonl` for MCMC and LRDMC.** Single-twist
  `job_type = "mcmc"`, `"lrdmc-bra"` and `"lrdmc-tau"` runs write the file
  too: the `run` record is written before sampling starts, and the `end` (or
  `error`) record holds the sampling counters and diagnostics, the timings,
  the final energy and variance, the `E_scf` history of `lrdmc-bra` and the
  atomic force, stress and pressure tables. These job types have no `step`
  records.
* **`jqmc_output.jsonl` for twist-averaged and MPC runs.** Twist-averaged runs
  of every job type and runs with `[coulomb] mpc = true` write the file as
  well. The per-twist values are fields of the same records:
  the twist dispatch, the twists stopped early, each with its reason,
  `max_time` or the stop file (`incomplete_twists`), the BZ-averaged energy with the per-twist table and
  the BZ-averaged force, stress and pressure tables, and, for VMC, the
  all-twists counts and diagnostics and the twist-local signal-to-noise of
  each step. MPC runs add the MPC table setup (`mpc_setup`) and the MPC
  correction and corrected energy, single-twist or BZ-averaged.
* **Per-rank JSON output with `mpi-*` verbosity.** With
  `verbosity = "mpi-low"`, `"mpi-high"` or `"mpi-devel"`, where each MPI rank N
  prints its own log `log_jqmc_mpirank_N.log`, each rank N also writes its own
  `jqmc_output_mpirank_N.jsonl` with the records of that log, in the format of
  `jqmc_output.jsonl`; `jqmc_output.jsonl` is not written. A reader chooses
  the file from `control.verbosity`; the results of the run are in the file of
  rank 0. With the other verbosities rank 0 writes `jqmc_output.jsonl`, as
  before.
* **SR-solve summary at every verbosity.** The `SR solve:` line of each VMC
  optimization step (regime, method, CG iterations, residual, tolerance,
  converged) is now printed at the default `verbosity = "low"` too, so a
  growing number of CG iterations, the sign of an ill-conditioned S matrix,
  can be followed without the full `verbosity = "high"` diagnostics. The
  other optimizer diagnostics stay at `verbosity = "high"`.
* **`jqmc_tool_output.jsonl`.** The `jqmc-tool` commands
  `mcmc compute-energy`, `mcmc compute-force`, `lrdmc compute-energy`,
  `lrdmc compute-force`, `lrdmc extrapolate-energy`, `trexio show-info`,
  `hamiltonian show-info`, `trexio convert-to` and `qe` now append one JSON record per invocation to
  `jqmc_tool_output.jsonl` in the working directory: the command, its
  arguments as given, the jQMC version and git commit, and the values the
  command printed, at full precision. A command that fails after
  its name was recognized appends an `error` record instead. The printed
  text is unchanged. The manual page "Machine-readable output" describes the
  records.
* **More `jqmc-tool` commands write a record.** `hamiltonian to-xyz`,
  `hamiltonian conv-wf`, `vmc average-wf` and `vmc analyze-output` append a
  `result` record to `jqmc_tool_output.jsonl` when they complete, and an
  `error` record when they fail. The record holds the command, its arguments
  and the build information, and no values: the result is the file the
  command writes, or, for `analyze-output`, values already in
  `jqmc_output.jsonl`.
* **Twist-averaged input readers are public.** `jqmc` exports
  `is_twist_average_input`, `load_twist_average_input` (with its
  `TwistInputMeta` header), `load_twist` and `normalize_twist_weights`, which
  tell a twist-averaged Hamiltonian file from a single one, read its twists,
  k-points and weights, load the Hamiltonian of one twist and normalize the
  twist weights.
* **`jqmc.output_json`.** A public module for reading both files, whose
  names are also exported from `jqmc`:
  `read_runs`, `merge_run`, `output_filename`, `OUTPUT_FILENAME` and
  `PER_RANK_VERBOSITIES` for `jqmc_output.jsonl`, and `read_tool_records` and
  `TOOL_OUTPUT_FILENAME` for `jqmc_tool_output.jsonl`. With a per-rank
  verbosity, `rank_log_filename(rank)` names the log of one rank, and
  `PER_RANK_OUTPUT_PATTERN` and `PER_RANK_LOG_PATTERN` are glob patterns
  that match the files of every rank.
* **Workflows read the JSON output.** `jqmc_workflow` reads every result of
  `jqmc` from `jqmc_output.jsonl` and every result of `jqmc-tool`
  (`compute-energy`, `compute-force`, `extrapolate-energy`) from
  `jqmc_tool_output.jsonl`, at full precision; no value is parsed from
  standard output. `jqmc_output.jsonl` is fetched with every job. A job
  terminated normally when its run in `jqmc_output.jsonl` (the last run of
  its input file) ends with an `end` record; an `error` record, a run without
  an `end` record or no run is reported as an abnormal termination naming the
  input file, and such a run is never read. After a `jqmc-tool` command the
  file must have grown by exactly one record of that command. The results
  that the workflows derive from these values (energies, S/N and slope
  checks, step estimates) can differ in the last digits from those of the
  rounded log values. `parse_vmc_output`, `parse_mcmc_output`,
  `parse_lrdmc_output` and `parse_lrdmc_ext_output` keep their names and
  result types. `VMC_Workflow`, `MCMC_Workflow`, `LRDMC_Workflow` and
  `LRDMC_Ext_Workflow` now refuse `verbosity = "mpi-low"`, `"mpi-high"` and
  `"mpi-devel"`: these print only per-rank files, which the workflows do not
  fetch, so every such run was judged abnormal.
  A NaN or infinite signal-to-noise ratio in a run that the VMC S/N check
  reads now stops the workflow with an error naming the step and the run;
  before, it was skipped.
* **`jqmc-tool vmc analyze-output` reads `jqmc_output.jsonl`.** The command
  now takes the `jqmc_output.jsonl` files written by `vmc` runs (or the
  `jqmc_output_mpirank_N.jsonl` of a per-rank verbosity) instead of their
  standard-output logs, and tabulates the `step` records of every run in file
  order; a run and its restarts are one file. The values are read at full
  precision, and the table keeps its columns and formatting. A run without an
  `end` record is shown and named on stderr. A file that is not JSON Lines,
  such as a log, is refused with status 1: replace
  `jqmc-tool vmc analyze-output out_vmc out_vmc_cont` with
  `jqmc-tool vmc analyze-output jqmc_output.jsonl`.
* **`jqmc.output_parser` is removed.** Nothing parses the text log of `jqmc`
  or `jqmc-tool` any more. Read the results from `jqmc_output.jsonl` and
  `jqmc_tool_output.jsonl` with `jqmc.output_json` (`read_runs`,
  `merge_run`, `read_tool_records`). `jqmc_workflow.forces_parser`, which
  re-exported its text-table parsers (`parse_force_table`,
  `parse_stress_table`, `parse_pressure_table`, `parse_ufloat_short`), and
  `jqmc_workflow.repair_forces_from_output`, which rewrote the forces of a
  workflow state from a log, are removed as well; the workflows read the
  force, stress and pressure tables from `jqmc_output.jsonl`.

### Debug environment switches

* **Breaking: the debug and A/B environment switches are removed.**
  `GFMC_T_OBS_FRESH_INV`, `JQMC_RS_ECPF_SLOW`, `JQMC_ECP_OK_FORCE_REBUILD`,
  `JQMC_RS_MESH_TABLES`, `JQMC_RS_CART_FAM`, `JQMC_REQUIRE_MESH_CACHE`,
  `JQMC_ECP_PARAM_FORCE_REFERENCE` and `JQMC_RS_ECP_COMPLEX_REFERENCE` are no
  longer read, and the alternative code paths they selected are removed, so each
  computation has one production path. The GFMC_t observables reuse the
  carried geminal inverse, the ECP force and periodic stress use the cached
  Jastrow mesh, the mesh contractions use the fused kernels wherever the basis
  is covered, and the Cartesian ECP contraction uses one kernel on every
  architecture (the per-shell kernel; aarch64 builds previously used a
  shell-family kernel, whose results differ at the rounding level).
  `JQMC_FLAG_RUST_ON_CPU`, `JQMC_RS_NUM_THREADS` and `JQMC_RS_PROFILE` stay.

### LRDMC debug switch

* **`JQMC_GFMC_POT_FULL_RECOMPUTE` is removed.** The LRDMC projection
  (`GFMC_t`, `GFMC_n`) always carries the diagonal potential incrementally
  across the hops of a projection interval (on periodic systems with XLA, on
  all systems with the native CPU backend); the environment variable no longer
  selects a per-step recomputation and is ignored.

### Linux x86_64 wheel

* **Breaking: the Linux x86_64 wheel requires an x86-64-v3 CPU** (AVX2,
  FMA, BMI1 and BMI2: Intel Haswell, AMD Excavator and Zen, and later). It was
  built for the baseline x86-64 level, which has no FMA instruction, so every
  fused multiply-add of the native kernels became a function call, and on
  CPUs with AVX-512 the code after each matrix multiplication ran in a slow
  state. An MCMC or LRDMC step was up to about 3 times slower than with a
  source build on a CPU without AVX-512, and up to about 140 times slower on
  a CPU with AVX-512. The wheel now runs within about 5 % of a source build
  built for the machine. The build level does not change results: on the two
  CPU types tested, the same source built for x86-64, for x86-64-v3 and for
  the machine gave bitwise identical results. On an older x86_64 CPU the wheel
  is not supported; build jQMC from source there (see the installation
  guide). The aarch64 and macOS wheels are unchanged.

### Bug fixes

* **A source checkout whose git fails reports `git commit = unknown`.** In a
  checkout (an editable install), the run header, `--version`, the output
  files and checkpoints reported the commit recorded at install time when a
  git call failed or exceeded its time limit. That commit can be older than
  the code that runs. They now report `git commit = unknown`, and the version
  is marked `(metadata, may be stale)`. An installed wheel or sdist, which is
  not a checkout, still reports the commit recorded when it was built.

* **Determinants of 3x3 geminals are as accurate as those of larger
  geminals.** On the XLA route the determinant and the whole-determinant
  ratio of a geminal with three electrons of the majority spin used the
  closed-form 3x3 rule of `jnp.linalg.det`, which is not backward stable: on
  ill-conditioned geminals it lost up to about two digits more than an LU
  factorization (relative errors near 1e-9 at a condition number of 5e5,
  against 2e-12 for LU). The determinant and the ratio, used by the
  wavefunction value, the discretized kinetic energy, the non-local ECP
  energy and the ECP forces, now come from an LU factorization with partial
  pivoting for every size; for one to three electrons it is written out
  without a LAPACK call, and its derivative stays finite at a nodal
  configuration. Results change at the float64 rounding level, by more only
  for ill-conditioned 3x3 geminals.

* **The LRDMC `dltmove` force correction and the periodic Jastrow stress no
  longer compile a LAPACK call into their derivative programs.** On the XLA
  route the `dltmove` correction of the LRDMC Hellmann-Feynman force
  recomputed an SVD pseudo-inverse of the geminal inside the compiled force
  program instead of using the walk's carried inverse, and the periodic
  two-body Jastrow strain terms inverted the cell with an LU factorization.
  Under multi-process JAX the LAPACK custom call of such a program can be
  unregistered (`No registered implementation for untyped custom call to
  lapack_dgesdd_ffi`), which stops the run. The `dltmove` correction now uses
  the carried inverse, as the rest of the force already did, and the cell
  inverse uses the closed 3x3 form. The reference (debug) VMC and LRDMC
  drivers compute their fresh SVD pseudo-inverse of each walker's geminal in
  a separate program and pass it to their force, stress and ln|Psi|
  derivatives, so their reference values are unchanged. Two `dltmove` stress
  paths still invert displaced mesh configurations inside the stress program:
  the molecular `dltmove` strain (`grad_e_L_t_wrt_strain(...,
  non_local_move="dltmove")` and its `GFMC_n` counterpart) and the periodic
  `dltmove` strain on the rank-one mesh route. Production results change only
  at the float64 rounding level.

* **Native GFMC_n dropped part of the ECP non-local energy of tight periodic
  orbitals.** The periodic determinant and three-body Jastrow candidate rows
  of the native GFMC_n projection, and the value column of a hopped electron,
  used a relative image screen that drops an AO value well above the 1e-12
  absolute bound of the FAST screens (about 2e-9 for a normalized exponent-6
  s orbital at exponent times r^2 = 21), while the carried rows keep it. On a
  one-orbital periodic input the non-local energy came out as 0, or about half
  its value after a hop, in full and mixed precision. These rows are now the
  unscreened value kernel of the carried rows.

* **Native FAST derivatives used the value screen.** The native FAST
  periodic force, stress, drift and kinetic-gradient kernels, and the native
  complex and molecular ECP mesh force and strain, gated AO derivatives by the
  AO value screen, which bounds only the dropped value. Every AO derivative now
  takes the derivative screen of the FAST kinetic (or no screen), and values
  keep the value screen. The grouped complex Cartesian ECP mesh force and
  stress fold the unscreened moved orbital value, as the base column they are
  folded against; with an orbital below the value cut at the electrons they
  were NaN.

* **The LRDMC Ewald electron-ion term added an offset to every distance.**
  The discretized Ewald electron-ion energy formed its distances as
  sqrt(r^2 + 1e-12), on XLA and on the native route; both now use the exact
  distance, so at a zero lattice spacing it equals the plain Ewald
  electron-ion energy bit for bit.

* **`lrdmc-bra` (`GFMC_n`) silently used negative projector weights.** The
  weight of each lattice hop divides by `H_diag - E_scf`, the diagonal of the
  lattice Hamiltonian minus the projection energy, which must be positive.
  Nothing checked it: an `E_scf` above `H_diag`, for example with a large
  `alat` or a trial wavefunction with local-energy outliers, gave negative
  weights that biased the branching and the energy and, about 20 steps later,
  a NaN `E_scf` that failed at an unrelated walker check. Each walker now
  carries the minimum of `H_diag - E_scf` over its hops, on XLA and on the
  native route. A branching step where it is not positive raises an error
  naming the cause, the step and the walker. A non-finite on-the-fly `E_scf` is
  refused instead of stored. `lrdmc-tau` (`GFMC_t`) weights are
  `exp(-tau e_L)` and have no such denominator.

* **ECP parameter gradients were NaN when an ECP mesh point landed on a
  node.** The native ECP derivatives with respect to the MO coefficients and
  the pairing matrix returned NaN when one quadrature point of an electron
  coincided with another same-spin electron (an exact node in full precision,
  and within the float32 orbital rounding in mixed precision), even from a
  well-conditioned configuration. Each mesh point now contributes its finite
  limit, weighted without the determinant ratio, so the gradients equal the XLA
  ones there.

* **`to_spherical()` of an AGPn or an MO-basis AGP left non-orthonormal
  MOs, and `to_spherical()` / `to_cartesian()` turned an AGPn into an AGP.**
  When the Cartesian basis does not project losslessly onto the spherical
  one, the projected MO rows are no longer orthonormal, so
  `Hamiltonian_data.sanity_check` and an HDF5 reload refused the result. An
  AGPn is now re-expressed in orthonormal natural orbitals; an MO-basis AGP
  takes Loewdin-orthonormalized MOs with its pairing matrix re-expressed in
  them. The projected state is kept up to a constant factor: a closed-shell
  AO-space geminal up to a scalar, an open-shell determinant (brought to the
  open-shell canonical form) up to a constant factor. A geminal already over
  spherical AOs, including implicit-identity MOs, is returned as it is; when
  only one spin channel is Cartesian, each channel is converted on its own. A
  projected MO set that is linearly dependent in the spherical basis (for example more
  MOs than spherical functions) is refused with a `ValueError`. Both
  conversions now keep the geminal type: an `AGPn_data` stays an
  `AGPn_data`. SD and AO-basis AGP conversions are unchanged.

* **`vmc average-wf` wrote non-orthonormal MOs.** The mean of the MO
  coefficients of several optimization steps is not orthonormal in the AO
  overlap, and with an optimized Gaussian basis the overlap of the mean basis
  differs from that of every step. For an SD or AGPn whose MOs or basis were
  averaged, the averaged rows are now orthonormalized in the overlap of the
  averaged basis: an SD changes by a constant factor only, an AGPn keeps its
  geminal matrix. The rewritten geminals are recorded in the
  `opt_step_average_mo_orthonormalized` attribute.

* **Basis optimization of an SD or AGPn geminal was discarded.**
  With an SD or AGPn geminal (for example a closed-shell TREXIO input, or
  after `fix_geminal_rank`), `opt_lambda_basis_exp` /
  `opt_lambda_basis_coeff` computed the basis update and then discarded it
  without a warning, and the unused coordinates changed the steps of the
  other optimized parameters. For an SD the update is now applied: after
  each basis step the occupied MO coefficients are re-orthonormalized in the
  updated AO overlap, which changes the determinant by a constant factor
  only. For an AGPn geminal, and for an AGP input with a positive
  `fix_geminal_rank` (which converts it to AGPn), `run_optimize` raises a
  `ValueError` before sampling.

* **Basis flags were ignored for plane-wave and B-spline bases.**
  Plane-wave and B-spline AO bases have no Gaussian exponents or
  coefficients. With such a geminal or J3 basis, `opt_lambda_basis_exp` /
  `opt_lambda_basis_coeff` (or `opt_J3_basis_exp` / `opt_J3_basis_coeff`)
  were silently dropped when other parameters were optimized, and failed
  with an unrelated error when set alone. `run_optimize` now refuses the
  flag before sampling with an error that names the flag and the AO basis
  type. A Gaussian + plane-wave or Gaussian + B-spline composite basis is
  still optimized through its Gaussian part.

* **Basis optimization broke time reversal.** For a geminal with
  `time_reversal = true`, `opt_lambda_basis_exp` / `opt_lambda_basis_coeff`
  moved the Gaussian exponents and coefficients of the up- and down-spin
  orbitals independently, so the two spins no longer shared one basis and
  the declared time reversal no longer held. An up parameter and its
  down-spin counterpart are now one optimized parameter. A wavefunction
  whose up- and down-spin bases already differ is refused with an error when
  these flags are set.

* **`parse_lrdmc_ext_output` found no extrapolated energy.** In the directory
  of an `LRDMC_Ext_Workflow`, which has no job records,
  `parse_lrdmc_ext_output` always returned `extrapolated_energy = None`. It
  now returns the value of the last `lrdmc extrapolate-energy` record of
  `jqmc_tool_output.jsonl` in that directory.

* **Pressure of a twist directory missing from the `jqmc-tool` record.**
  `jqmc-tool mcmc compute-force` and `lrdmc compute-force` on a twist
  checkpoint directory printed the hydrostatic pressure
  (`P_hydro = ... +- ... Ha/bohr^3.`), but their record in
  `jqmc_tool_output.jsonl` did not hold it, so a run with only
  `compute_stress = true` recorded no value. The record now has a `pressure`
  field, `{"P_hydro": ..., "P_hydro_err": ...}` as in `jqmc_output.jsonl`,
  and null when the pressure is not printed. The printed text is unchanged.

* **Printed numbers missing from the `jqmc-tool` records.** Some lines with
  numbers that `jqmc-tool` prints as part of a result were not in
  `jqmc_tool_output.jsonl`. The `lrdmc extrapolate-energy` record now has
  `mpc_cutoff` (from `Extrapolating both E and E_MPC (mpc_cutoff = ... Ha).`,
  null without MPC) and `checkpoints`, one
  `{"checkpoint", "num_mpi_ranks", "num_binned_samples"}` per checkpoint read
  (`Found N MPI ranks in ....` and `Total number of binned samples = N`).
  For a complex plane-wave basis, `Number of AOs (complex plane waves) = N`
  is now `num_aos` of the `system` object, in `jqmc_output.jsonl` too. The
  printed text is unchanged.

* **Optimization after a rejected step.** On the GPU optimizer path
  (`use_device_optimizer=True`, which the command line selects on a GPU), an
  optimization step that was rejected after its sampling (a non-finite energy
  or update, a refused wavefunction) left the energies of that step without
  their parameter derivatives. Continuing the optimization with the same
  sampler, or from a checkpoint written at that point, stopped with "source
  moments require matching step-by-walker weights and energies". A rejected
  step now consumes its samples as an accepted step does, on GPU and on CPU:
  the walkers and the wavefunction are kept, the next step samples again, and
  the checkpoint holds no sample history.
* **Input validation.** An `mpc_cutoff` below the first non-zero reciprocal
  shell of the cell is now refused: it would keep only `G = 0` and omit the
  long-range MPC correction. A cutoff at the stated first-shell minimum is
  accepted, with a margin for floating-point rounding. `ewald_tol` must be a
  finite real value with `0 < ewald_tol <= exp(-1)`; a larger value used to be
  silently clamped and is now refused by `build_ewald_data` and
  `jqmc-tool qe --ewald-tol`. A negative, NaN or infinite `epsilon_AS` is
  refused when an MCMC driver is constructed or restored from a checkpoint.
* **Explicit MPC grids.** `build_mpc_data(..., grid=(N1, N2, N3))` from the
  Python API accepted an odd entry, whose MPC kernel carried an error about
  10^3 times that of an even grid (up to 5e-4 Ha in the e-e energy of the test
  cells), and a grid too coarse for `cutoff_ha`, on which the reciprocal
  vectors it cannot hold were dropped silently, so a cutoff scan on a fixed
  grid looked converged. Both are now refused with an error that names the
  grid; the entries must be positive even integers and hold every vector of the
  cutoff sphere. The command line and the samplers use the automatic grid and
  are unchanged.
* **`fix_geminal_rank` of 2 or more on an AGP.** An optimization with
  `fix_geminal_rank` of 2 or more on an AGP whose natural-orbital occupations
  differ stopped in the first sampling on the default CPU route with
  "C contiguous (C-order)": the converted molecular-orbital coefficients were
  not stored in row order. The AO-to-MO conversion now stores them in row
  order, so the native route runs at every rank.
* **Periodic Gaussian J3 beside a B-spline or plane-wave determinant.** With
  a periodic Gaussian three-body Jastrow and a B-spline or plane-wave
  determinant, the native (Rust) route evaluated the J3 orbitals of the
  non-local ECP term at electron and quadrature positions outside the home
  cell without wrapping them into it, and did the same in the J3
  contributions to the local-energy parameter derivatives. Once an electron
  had moved out of the home cell, the native MCMC local energy and the J3
  parameter derivatives then differed from the XLA route. The J3 orbitals are
  now wrapped into the home cell of their own basis, as on the XLA route.
* **`compute_nodal_distance` at a twist.** For a complex (twisted)
  wavefunction, `jqmc.wavefunction.compute_nodal_distance` returned a wrong,
  complex value; it now returns the real `1/|grad ln|Psi||`.
* **`jqmc-tool` in a read-only directory.** In a working directory that
  cannot be written, a `jqmc-tool` command that writes a record to
  `jqmc_tool_output.jsonl` printed its result and then stopped with a
  `PermissionError` and exit status 1; a command that failed showed that
  `PermissionError` instead of its own error. The command now prints one
  warning line on standard error and writes no record; its output, error and
  exit status are those it has in a writable directory.
* **Analytic derivatives on a badly scaled geminal.** Called without a
  running inverse, the analytic derivatives of `jqmc.derivatives` inverted
  the geminal matrix with a plain SVD pseudo-inverse, which loses a badly
  scaled direction of a nearly singular geminal. They now use the
  equilibrated pseudo-inverse of the `ln|det G|` backward pass, and agree
  with automatic differentiation on such matrices. MCMC and LRDMC sampling,
  which pass the running inverse, are unchanged.
* **TREXIO ECPs with a zero local channel or an all-electron placeholder.**
  A physical ECP with no term tagged `max_ang_mom_plus_1` (a zero local
  potential) was converted, but `jqmc` then stopped with a `ValueError` about
  a missing local channel. An example is the Stuttgart ECP10MDF of Cu, whose
  zero local part PySCF omits when it writes TREXIO. The reader now adds one
  zero local term, so the energy equals that of the same file with the term
  written explicitly. Separately, PySCF can write an all-electron atom beside
  ECP atoms as a "vanishing ECP", with `z_core = 0` and only zero-coefficient
  terms. Such an atom used to be classified as pseudized, which suppressed
  its Kato electron-nucleus cusp and could consume a nearest-ECP projector
  slot. The reader now removes those placeholder terms and treats the atom as
  all-electron. An analytic zero-core ECP with a nonzero potential remains an
  ECP.
* **An explicit zero QE core charge is all-electron.** When no analytic ECP
  record is available, `jqmc-tool qe --ecp-z-core 0` used to build a
  zero-coefficient ECP placeholder and suppress the Kato electron-nucleus
  cusp. Zero now marks that atom as all-electron; in a mixed list only atoms
  with a positive core charge receive the core-charge-only placeholder. A
  parsed UPF record takes precedence, so a physical zero-core potential stays
  an ECP.
* **Geminal Gaussian-basis optimization at a complex twist keeps the phase
  derivative.** The optimizer source for `opt_lambda_basis_exp` and
  `opt_lambda_basis_coeff` took the real part of
  $\partial\ln\Psi/\partial q$ before forming the SR or LM covariance. At a
  non-Gamma twist this dropped the phase derivative, including the
  $\operatorname{Im}O\,\operatorname{Im}e_L$ contribution to the force. The
  XLA and native CPU routes now keep the full complex derivative for these
  real basis parameters and take the real part only after the covariance is
  formed. Molecular and real-Gamma optimization is unchanged.
* **Determinant ratios of large systems.** Several determinant-ratio paths
  divided two whole determinants, each of which can underflow to 0 or overflow
  to infinity in double precision for a large system or a small or large
  overall geminal scale, although the ratio is well defined. LRDMC without fast
  updates (discretized kinetic and non-local ECP elements) and some ECP force
  paths (for example the LRDMC force with the `dltmove` non-local move) then
  gave NaN. These ratios are now computed from log-determinants and do not
  depend on the geminal scale.
* **Workflow re-runs reused an old pilot estimate.** `VMC_Workflow`,
  `MCMC_Workflow` and `LRDMC_Workflow` stored the step estimate of their pilot
  (and the calibrated `num_projection_per_measurement`) in the `[estimation]`
  table of `workflow_state.toml` and reused it on a re-run without checking
  what it was computed from, so a re-run with a changed `target_error` (or
  warm-up, bin blocks or queues) sized its first production run for the old
  settings. The estimate is now recomputed on every launch from the pilot runs
  and the current settings, and is not stored; pilot jobs already fetched are
  not submitted again, and the estimate takes the step count, walkers per
  process and MPI processes of such a pilot from its own input file and job
  record (job records now store `num_mpi`, the MPI processes of their queue at
  submission), not from the current `pilot_steps` or pilot queue. For
  `MCMC_Workflow` and `LRDMC_Workflow` the pilot measurement steps are read
  from the pilot checkpoint (its step counter minus the warm-up steps and, for
  LRDMC, the weight-collection steps), so a pilot that stopped at `max_time`
  before its planned steps is counted with the steps behind its error bar; a
  pilot whose checkpoint counter cannot be read is run again. A pilot job
  recorded by an earlier version, without `num_mpi`, is run again. An
  `[estimation]` table of an older state file is ignored, and
  `jqmc-jobmanager` no longer shows one.
* **`JQMC_RS_NUM_THREADS` is honored when an MCMC checkpoint is saved before
  the first run.** On the Rust route, `MCMC.save_to_hdf5` rebuilds the
  determinants of the walkers with the native kernels. When this save was the
  first native call of a Python process, the native thread pool was built at
  its default width, and a later `MCMC.run` in the same process stopped with
  `configure_threads(...): the rayon global pool is already initialized` if
  `JQMC_RS_NUM_THREADS` asked for another width. The save now applies the
  requested width first, as `run` does. The `jqmc` command was not affected.
* **Saving a Hamiltonian or a checkpoint no longer leaves out a value it
  cannot store.** The HDF5 writer of Hamiltonian data (`save_to_hdf5` and the
  Hamiltonian part of restart checkpoints) skipped, without a message, a field
  value whose type it could not write as an HDF5 attribute, so the file lacked
  the item and loading filled in the field's default. The per-rank part of a
  restart checkpoint did the same: a driver setting or optimizer
  hyperparameter it could not write was dropped with only a log warning, and
  an RNG or walker-state value that was neither an array nor a Python scalar
  was skipped. Such a value now stops the save with an error naming the item
  and its type. The values that jQMC objects and drivers hold were all written
  before and are written unchanged, so the file format is the same.
* **A periodic TREXIO file without k-point weights is refused.** When
  `pbc_k_point_weight` was missing, the reader gave every k point the same
  weight without a message, and the twist-average converter, the orbital
  selection and the tiling planner used those weights. The reader now stops
  with an error; uniform weights are used only when the file stores them.
  PySCF's `to_trexio` stores the weights.
* **A Hamiltonian file group of unknown structure is refused.** The HDF5
  loader read a group that carried none of the markers jQMC writes (a list, a
  dictionary or a named data class) as a dictionary, so the loaded object
  could hold a value of the wrong type. Such a group now stops the load with an
  error naming the group. Every group that jQMC writes carries a marker, so
  files written by jQMC load unchanged.
* **A failed JAX distributed initialization stops an MPI run.** The `jqmc`
  command caught any error of the JAX distributed initialization and went on
  without it; under several MPI processes the run then stopped later at the
  check that JAX sees every process. A run launched with several MPI processes
  now stops at once with the initialization error. A single-process run does
  not initialize JAX distributed, and its header says that the initialization
  is skipped.

* **The complex local-energy parameter derivative of the three-body Jastrow
  keeps its imaginary part at a twist.** With a complex (twist) determinant,
  the complex derivative of the local energy that the VMC sampler records for
  the three-body Jastrow parameters lost its imaginary part in three places:
  on the XLA route, the non-local ECP part for the J3 basis exponents and
  contraction coefficients when the J3 basis is real (the phase-free basis that
  a twist-averaged file shares across its twists) and the kinetic part for the
  J3 basis; on the Rust route, the kinetic and non-local ECP parts for the J3
  `j_matrix` and the J3 basis. All three now keep it. The real part, which the
  optimizer uses, was right and is unchanged; Gamma-point and molecular results
  and the real-part derivatives are unchanged bit for bit.

* **ECP forces and stresses stay accurate when a quadrature point lands near a
  node.** The force and stress kernels that recompute an ECP quadrature
  candidate (one electron moved to a mesh point) took its determinant
  derivative fields from a fresh inverse of the moved geminal. Near a node of
  the moved geminal that inverse loses accuracy in proportion to its condition
  number, and the candidate's weighted contribution lost digits roughly as
  1/|R| for a determinant ratio R (relative errors near 1e-2 at |R| = 1e-12,
  and not a number when the point lands on another electron of the same
  spin). These candidates now take their fields from the moved geminal's
  inverse times R, formed from the inverse at the walker position, which is
  exact through R = 0 and needs no new matrix inversion. In runs this covers
  the native VMC and LRDMC ECP forces of periodic systems with B-spline
  orbitals or with tiled orbitals at a twist, and, on the XLA route, the ECP
  stress correction of `dltmove` LRDMC moves; the native standalone ECP
  force and stress kernels are changed the same way. Away from nodes the
  results are unchanged to round-off.

* **MO optimization of a time-reversal open-shell SD runs on CPU.** With
  `time_reversal = true` and more up- than down-spin electrons (an ROHF-type
  SD), the down-spin MO block has fewer rows than the up-spin block it is tied
  to, and the CPU (Rust) route added the two parameter derivatives without
  placing the down-spin rows in the up-spin layout, so a VMC run with
  `opt_geminal` stopped with a shape error. The CPU route now places them as
  the GPU (XLA) route does. Closed-shell, untied and AGPn results are unchanged
  bit for bit.

* **TREXIO files whose AO rows interleave shells are read correctly.** The
  TREXIO reader read `ao_shell`, which names the shell of every AO row, only
  for molecular Cartesian files. A spherical or periodic file whose AO rows
  are not stored shell by shell had its MO coefficients attached to the wrong
  AOs, without a message. The reader now uses `ao_shell` for every file.
  Files stored shell by shell, such as those written by PySCF, are read
  unchanged bit for bit.

### Known limitations of this alpha

* Optimizing Gaussian exponents (`opt_lambda_basis_exp`, `opt_J3_basis_exp`)
  with the default optimizer settings can stop within the first optimization
  steps with "GTO exponents update must be finite and strictly positive" on
  systems other than H2. A fix is planned for the next release.

### Technical changes

* **Kinetic energy near a node.** The local kinetic energy is assembled from
  $\nabla^2 D / D$ directly, as
  $-\frac12[\nabla^2 D/D + \nabla^2 J + \nabla J\cdot(\nabla J + 2\nabla\ln D)]$
  per electron, instead of forming $\nabla^2 \ln D$ and adding
  $|\nabla \ln \Psi|^2$ back, on both backends and in every VMC and LRDMC
  route. Near a node of the determinant the old assembly added a rounding
  error of about machine epsilon times $|\nabla \ln D|^2$ to each
  electron's term: relative to that term, machine epsilon times the
  condition number of the geminal matrix. In the summed kinetic energy, and
  so in the local energy, the large per-electron parts cancel and this
  rounding remained as an absolute error, which reached order one hartree
  and more very close to a node on both backends. The new assembly adds no
  such error. Away from nodes the results agree with the previous ones to
  round-off. See the Hamiltonian notes.
* **Memory of VMC optimization.** On CPU, each optimization step now keeps
  the per-sample parameter derivatives once instead of several times, so a
  VMC optimization needs about half the memory it needed before, with plain
  SR and with the linear method. Optimized parameters and energies are
  unchanged.
* **Memory of plane-wave orbitals.** Orbitals in a plane-wave basis (the
  `qe-pw` route at Gamma or at a general k point, the plane-wave part of a
  pGTO+PW basis, and tiled plane-wave k blocks) are summed over chunks of
  plane waves instead of forming the value of every plane wave at every point
  at once. The memory of an orbital evaluation, at the electrons or at the
  ECP and LRDMC mesh points, now grows with the number of orbitals and points
  plus one chunk, not with the number of plane waves times the points; a
  large plane-wave basis at a general k point no longer runs out of GPU
  memory in the ECP evaluation. Orbital values and derivatives agree with the
  previous ones to round-off.
* **AO overlap matrices.** The analytic overlap of Gaussian bases is
  evaluated shell pair by shell pair, for molecular and periodic (pGTO)
  leaves: about 30 times faster for a 3,712-AO molecular basis and 10 to
  30 times faster for periodic cells of 232 to 768 AOs. The matrices agree
  with the previous ones to round-off. The overlap, the S-Stiefel metric of
  MO optimization and the MO orthonormality check are recomputed from the
  current basis and orbitals every time instead of being kept per object.
* **Image-layout log in periodic basis optimization.** With
  `opt_lambda_basis_exp` / `opt_lambda_basis_coeff` / `opt_J3_basis_exp` /
  `opt_J3_basis_coeff` on a periodic (pGTO) basis, each accepted step chooses
  the lattice images of every shell again from the new exponents and
  coefficients. When that changes the image layout, which is part of the
  compiled MCMC sweep, the sampling kernels are compiled again; this is
  expected and happens mostly in the first optimization steps. Such a step
  now logs one INFO line with the kernel-AO count, the number of image cells
  and the number of primitive AOs (old -> new) and the note that the
  sampling kernels will be recompiled.
* **No reused results across runs.** Each `run()` of an MCMC or LRDMC driver
  builds its native context and its projection executables from the current
  Hamiltonian and settings (JAX's compile cache still reuses an unchanged
  executable), so a Hamiltonian edited in place or a changed LRDMC setting is
  never served by an earlier run's data. `Ewald_data` no longer stores
  Cartesian tables or an ion-ion energy: they are built from the integer index
  sets and the current cell where needed. `MCMC_Workflow` and
  `LRDMC_Workflow` run `jqmc-tool ... compute-energy` on the checkpoint every
  time they need the energy instead of reusing a value recorded in
  `workflow_state.toml`; recorded `last_energy` entries of an older state file
  are ignored.

### Structure

* **Breaking: `Structure_data.primitive_image_list` is removed.** No jqmc code
  used it. The periodic AO setup chooses the lattice images of each primitive
  internally, as before.

## v0.3.0a1 (alpha)

The first alpha of the 0.3 series adds periodic-system calculations,
primitive-cell orbital tiling and a native Rust-CPU backend. The changes below
are relative to v0.2.2.

### Highlights

* **Periodic systems and complex wavefunctions.** Read Quantum ESPRESSO
  output directly, or import output from other packages (such as PySCF and
  CP2K) via TREXIO. Real Gamma-point and complex Bloch wavefunctions support
  plane-wave, B-spline, periodic Gaussian and composite orbital
  representations.
* **Primitive-cell orbital tiling.** Build a supercell trial wavefunction from
  primitive-cell Quantum ESPRESSO or multi-k TREXIO orbitals. Occupied orbitals
  remain in primitive k blocks instead of being expanded into a global dense
  supercell coefficient matrix. Plane-wave, B-spline, periodic Gaussian and
  PW+pGTO composite representations support Gamma and general supertwists.
* **Twist averaging.** Run VMC, MCMC and LRDMC across multiple twists,
  distribute work over MPI ranks, and combine results with their
  Brillouin-zone weights. Optimized multi-twist Hamiltonians can be passed
  from VMC to subsequent MCMC/LRDMC stages.
* **Periodic interactions, forces and stress.** Ewald and model periodic
  Coulomb (MPC) interactions and the Drummond--Towler--Needs (DTN) polynomial
  Jastrow extend the molecular functionality. Atomic forces, stress and
  pressure are available on supported periodic routes, including both
  LRDMC drivers.
* **Rust-CPU execution and analytic derivatives.** Supported CPU MCMC and
  LRDMC runs use the Rust backend by default in full and mixed precision.
  GPU execution remains on JAX. Wavefunction optimization, force and stress
  calculations use analytic derivatives by default.
* **Prebuilt packages for more platforms.** Release wheels include the
  Rust extension for Linux x86_64, Linux aarch64 and macOS arm64, for
  Python 3.11, 3.12 and 3.13.

### Input, workflow and analysis improvements

* **Unversioned scientific HDF5.** Hamiltonian inputs and restart checkpoints
  carry no schema or format version; restart checkpoints no longer store the
  `format_version` attribute of v0.2.2. Single-twist and combined-twist layouts remain separate. Readers require
  their prescribed payloads, with no legacy-format fallback; regenerate inputs
  that do not satisfy the current content and normalization contracts. Software
  version and Git commit provenance remain available.

* **Periodic input conversion.** `jqmc-tool qe` / `QE_Workflow` convert
  Quantum ESPRESSO output directly without using TREXIO. This route supports
  mixed all-electron/ECP structures when analytic UPF records are available.
  `--twist-average` or `twist_average=True` creates combined multi-twist
  inputs. The same option is available in `jqmc-tool trexio convert-to` /
  `WF_Workflow` for multi-k TREXIO files. Both routes accept the `ao*` J3
  bases: every twist shares one J3 basis without the Bloch phase and one J3
  matrix, which twist-averaged optimization updates for all twists together.
  See [AO conventions](notes/ao.md) for orbital representations and
  conversion options.
* **Tiled supercell conversion.** `jqmc-tool qe` and
  `jqmc-tool trexio convert-to` accept a quoted `--tiling` matrix containing
  three diagonal or nine row-major integers. Use `--supertwist` to select one
  complete primitive-k sector or `--twist-average` to convert all complete
  sectors; workflow APIs accept `tiling` as an integer list. Each requested
  supercell twist, including Gamma, requires its corresponding complete
  primitive k-point coset. The converted Hamiltonian, Jastrow and optional J3
  basis use the physical supercell. See [Orbital tiling](notes/orbital_tiling.md)
  for supported inputs and examples.
* **Twist-aware workflows and analysis.** Combined multi-twist Hamiltonians
  and checkpoint directories flow through VMC, MCMC and both LRDMC drivers,
  their workflow hand-offs and the corresponding energy, force and
  extrapolation tools. Results are combined with the stored Brillouin-zone
  weights, including compatible MPC corrections.
* **Public Python API and examples.** Package-level exports include orbital
  containers/evaluators and Hamiltonian interaction kernels;
  `jqmc-example11` demonstrates their use. `jqmc-workflow-example04` adds
  a silicon equation of state and LRDMC lattice-spacing extrapolation.
* **CLI and diagnostics.** `jqmc --help`, invocation without an input, and
  `jqmc --version` provide usage/version output. Missing input files give a
  concise error. Plotting works with headless backends, and Hamiltonian basis
  listings preserve shell and atom identity. MO diagnostics check
  normalization and orthogonality using the AO overlap where supported.
* **Local workflow execution.** Project paths containing spaces work, and
  nonzero command exit codes are reported without repeated retries. VMC step
  estimates respect the bin-block requirements enforced by the CLI.
* **Twist-averaged optimization diagnostics.** `Max generalized force`,
  `Max generalized force signal-to-noise` and the `verbosity = "high"` list
  of top coordinates cover every optimized variable: the shared Jastrow
  coordinates and each twist's own orbital coordinates. Top rows of a twist's
  own coordinates carry its twist index, e.g. `mo_coefficients_up[t3:q980]`
  for `twist_003.h5`. Each step also logs one line per twist with that twist's
  largest signal-to-noise. The counts of variational parameters and real
  optimization coordinates are given over all twists. With
  `verbosity = "high"`, the per-block lines give each twist's own orbital
  blocks, e.g. `mo_coefficients_up[t3]`, and the coordinate summary adds a
  line of totals over all twists.
* **Log parser.** `jqmc.output_parser` reads `jqmc` logs.
  `parse_system_info` reads the system information, including each spin
  channel's tiled-orbital summary (`tiled_orbitals`). `parse_vmc_steps` reads
  each optimization step, including the per-block `[SR update]`,
  `[aSR update]` and `[LM update]` lines (with the `theta=ALL ZERO (no update)`
  form) into `steps[].parameter_updates` with a `method` field; every aSR
  fallback line into `steps[].asr["fallbacks"]`, one record per line with a
  `reason` and the printed numbers, and the negative-discriminant clipping
  into `asr["clipped_discriminant"]`; each MO block's `S-Stiefel tangent`
  line into `blocks[].s_stiefel_tangent`; and the linear-method lines
  (`LM conditioning input`, `LM conditioning`, `LM selected state`,
  `LM subspace`, `LM decision` and the rejected candidate's reference weight)
  into `steps[].lm`. A `Derivative source` line that prints `D shape=None`,
  as plain SR does, gives `D_shape` set to `None`. Numeric lines it does not
  recognize are listed in `unparsed_numeric_lines`.
* **Opposite spin twists for every input.** At a complex Bloch twist the
  down-spin channel is the complex conjugate of its own `+k` orbitals, stored
  as conjugated coefficients on the `-k` basis: the conjugated up
  coefficients for restricted inputs and the conjugated beta coefficients for
  spin-polarized (LSDA / UHF) inputs from QE and TREXIO, tiled or not. This
  requires a real Hamiltonian per spin channel (no vector potential, no
  spin-orbit coupling). `time_reversal` states whether the down coefficients
  are tied to the up coefficients. Every geminal is checked on construction
  and on loading: a spin-polarized complex-twist `hamiltonian_data.h5`,
  checkpoint or twist-average file with both spins at one twist is refused
  with an error.

### Upgrading from v0.2.2

* **Python 3.11 or later is required.** Python 3.10 is no longer supported.
  Prebuilt wheels include `jqmc_rs`; source and editable installs require a
  Rust toolchain and compile the extension during installation. Local builds
  use host-native CPU tuning and should be rebuilt for a different CPU.
  MPI remains a runtime dependency; GPU users install the appropriate JAX
  CUDA extras separately. Use `JQMC_FLAG_RUST_ON_CPU=0` to select XLA on CPU.
* **Neural-network Jastrow support is removed.** `NNJastrow`,
  `Jastrow_NN_data`, their CLI/workflow options and `opt_JNN_param` are no
  longer supported. Remove obsolete keys and replace inputs that require
  this ansatz.
* **Optax optimizers are removed.** Use
  `optimizer_kwargs["method"] = "sr"` with the SR/aSR/LM options. The optax
  dependency is removed, and old optax checkpoint state is ignored.
* **Workflow submodule imports have changed.** Direct imports of
  `jqmc_workflow._state`, `_machine` and `_output_parser` move to `state`,
  `machine` and `output_parser`; force/stress parsing helpers are in
  `forces_parser`. `_setting`, `_header_footer` and `_lrdmc_calibration` were
  removed. Package-level workflow re-exports are unchanged.

### Convention changes

* **LRDMC measurement energy.** Both LRDMC drivers now use the continuum
  local energy for reported energies, checkpoints and force estimators.
  Projection and branching continue to use the sign-flip-clipped lattice
  local energy. Reported energies and forces can therefore differ from
  v0.2.2 at finite `alat`; an `alat -> 0` extrapolation is still required.
  See [LRDMC notes](notes/lrdmc.md) for the estimator definitions.
* **`lrdmc-bra` projection count is explicit.**
  `num_mcmc_per_measurement` has no CLI or Python default. Set it explicitly,
  or let `LRDMC_Workflow` determine it by setting
  `target_survived_walkers_ratio`. Checkpoint-restored values are retained.
  `lrdmc-tau` is unchanged.
* **Linear Method fallback policy.** Rejected LM steps now attempt centered
  aSR before falling back to a fixed SR step. Optimization paths can
  therefore differ from v0.2.2 even with the same starting wavefunction.
* **Optimized-wavefunction hand-off.** `VMC_Workflow` now passes the average
  of the last 20 optimization steps to downstream stages by default. Set
  `handoff_mode="last"` to retain the previous single-dump behavior; use
  `handoff_average_steps` to change the averaging window.
* **`cg_tol` is a relative tolerance.** Every SR conjugate-gradient solve
  (CPU NumPy, CPU Rust and GPU JAX; wide and tall) now stops once
  `norm(r) <= cg_tol * norm(b)`, where `b` is the right-hand side of the
  solved system, instead of `norm(r) <= cg_tol`. The default changes from
  `1e-8` to `1e-5`. The previous default was about 9 orders of magnitude
  below the statistical noise of `b`. Inputs that set `cg_tol` explicitly
  change meaning: an old absolute value `t` corresponds to `t / norm(b)`, and
  `norm(b)` varies between systems and steps.
  With `verbosity = "high"` the `SR solve:` line reports the absolute
  threshold `cg_tol * norm(b)` as `tolerance`.
* **`cg_max_iter` default in the Python API.** When `optimizer_kwargs` does
  not set `cg_max_iter`, `run_optimize` now caps every SR conjugate-gradient
  solve at `10000` iterations, the value the command-line input already used
  and documented. It was `1000000`. Set `cg_max_iter` explicitly to keep the
  previous cap.
* **`use_device_collectives` removed.** `MCMC.run_optimize` and
  `OptimizationConfig` no longer accept `use_device_collectives`; passing it
  raises `TypeError`. `use_device_optimizer` (default `True`) still selects
  the device optimizer, and its reduction route now follows from the MPI
  communicators: a sampler that spans every rank reduces with the device
  collectives, a twist sampler of a twist-averaged run with the host MPI
  conjugate-gradient solve. The `jqmc` command-line driver chose this value
  itself from the JAX backend; it was never an input option.

### Bug fixes

* **SciPy 1.16.x and 1.17.x are excluded.** SciPy 1.16.2-1.17.x bundle
  OpenBLAS 0.3.29.dev/0.3.30, whose multi-threaded LU factorization can hang
  forever. The device SR direct solve hung this way on many-core hosts. SciPy 1.16.0-1.16.1 fail the SLSQP solve of the pGTO exponent
  optimizer. jQMC now requires `scipy >= 1.12.0, != 1.16.*, != 1.17.*`.
  Python 3.11 resolves SciPy 1.15.3 and Python 3.12 or later resolves 1.18.
  The supported Python and JAX ranges are unchanged.
* **J1 Pade wavefunctions.** The one-body Pade Jastrow now uses the correct
  cusp normalization. Inputs selecting this form produce a different
  wavefunction, energy and derivatives than in v0.2.2. Reoptimize and rerun
  affected calculations; do not combine their old and new sampling
  statistics. The exponential J1 form is unaffected by this correction.
* **LRDMC lattice kinetic coefficients.** Corrected a factor-of-two error
  in the reconstructed diagonal and background terms of the lattice kinetic
  operator. Recheck finite-`alat` results with appreciable sign-flip clipping;
  historical continuum extrapolations are not automatically invalidated.
* **Short-distance Jastrow evaluation.** Exponential J1/J2 values and
  derivatives are evaluated more stably near coalescence, reducing
  cancellation in mixed precision.
* **SR/LM solver checks.** An SR conjugate-gradient solve that stops above
  its tolerance (at `cg_max_iter` or on a breakdown) is now reported with
  one warning per solve at the default verbosity; the step is still applied.
  Invalid `cg_tol`, `cg_max_iter`, `epsilon` or `lm_subspace_dim` values
  stop the run before sampling, and non-finite SR samples stop the GPU
  optimizer as they already stopped the CPU one. The `jqmc-example04` JAGP
  inputs now allow 2000 CG iterations instead of truncating every solve at
  200.
* **Force post-processing memory.** `jqmc-tool mcmc compute-force` and
  `jqmc-tool lrdmc compute-force` no longer load the per-atom force
  observables (`force_HF`, `force_PP`, `E_L_force_PP`) whole, and no longer
  make a full-size weighted copy of each. They now read one bin block of one
  observable at a time, as the new twist-directory force estimate does. Peak
  memory drops from several times the checkpoint's force data to about two
  bin blocks of one observable plus the 2-D energies and weights, so long
  runs no longer run out of memory. The printed forces and errors are unchanged, bit for bit.
* **Hamiltonian summary printed once for every job type.** In v0.2.2 an
  `lrdmc-bra` or `lrdmc-tau` run started without a restart checkpoint printed
  the Hamiltonian summary twice. The `jqmc` log now prints it exactly once per
  run for `mcmc`, `vmc`, `lrdmc-bra` and `lrdmc-tau`.
* **`jqmc-tool lrdmc` analysis defaults.** `compute-energy`, `compute-force`
  and `extrapolate-energy` default to `-w 25`, `-b 10` and `-c 5`, the minima
  that the commands accept, so they run without these flags. In v0.2.2 they
  defaulted to `-w 0` and `-b 5`, below these minima: `compute-energy`
  refused its own defaults, `compute-force` printed a warning, and
  `extrapolate-energy` did not check them.

### Known limitations of this alpha

* Periodic cells must be charge neutral; charged-cell corrections are not
  implemented.
* Tiled determinant orbitals are frozen: orbital/geminal optimization and
  conversion to a dense supercell orbital representation are not supported.
* QE and periodic TREXIO conversion require a fixed integer electron count at
  every twist; fractional band occupations from smearing are not supported.
  Metallic systems can be converted from orbitals generated with fixed
  occupations.
* Twist-average and tiled conversion accept `ao*` J3 bases but reject
  `-j3 mo`, whose orbitals depend on the twist. On the TREXIO route, both
  `--twist-average` and `--tiling` preserve the source angular form and
  cannot be combined with
  `--ao-conv-to`.
* All-electron J1 parameter optimization can remain frozen or overshoot,
  depending on the initial value.
* APIs and input fields may change in subsequent 0.3 alphas. Preserve the
  exact version, conversion inputs and Hamiltonians used for scientific
  results.

### Technical changes

* **Calculation kernels.** Analytic parameter, force and stress derivatives
  extend the analytic orbital derivatives available in v0.2.2. LRDMC reuses
  determinant derivative tables and projection state on supported routes;
  carried inverses are checked and rebuilt when needed to control numerical
  drift. Molecular AO overlap evaluation is vectorized.
* **Orbital tiling storage and execution.** Tiled occupied orbitals retain
  their primitive k blocks in Hamiltonian and checkpoint HDF5 files. The XLA
  and native Rust-CPU paths evaluate these blocks directly for energies,
  forces and stress, and MPC density is formed from occupied values without a
  dense supercell expansion. J3 remains an independent ordinary supercell
  basis and can couple functions across replicated cells.
* **Analytic extrapolation errors.** The 1,000-draw Gaussian resampling in
  v0.2.2 is replaced by analytic error propagation for the same unweighted
  polynomial fit and independent input errors. This removes resampling
  noise from the extrapolated energy and error bar while retaining the
  input statistical uncertainties. Both `E` and `E_MPC` use this method.
* **Release validation.** Releases are validated by guarantee-driven tests,
  including tests of the installed wheels.
* **Documentation.** The manual adds periodic/complex conventions, orbital
  tiling overview and examples, public kernel APIs, solid-state workflow examples
  and GDD references.

## May-29-2026: v0.2.2

First stable release since v0.1.0. v0.2.2 ships everything accumulated across four alphas (v0.2.0a1, v0.2.1a1, v0.2.1a2, v0.2.2a1) plus a final round of polish. Per-alpha sections are preserved below; this entry is a roll-up of the highlights from v0.1.0 to v0.2.2.

### Highlights (v0.1.0 -> v0.2.2)

#### Optimization

* **Linear Method (LM) optimizer** integrated under `method="sr"` with a unified `use_lm` / `lm_subspace_dim` hierarchy (plain SR / aSR / LM). New `|v_0|^2 < 0.9` fallback to plain SR keeps non-linear-regime updates from producing NaN energies.
* **Adaptive learning rate** for Stochastic Reconfiguration.
* **MO optimization** for JSD via the projection method with Attaccalite-Sorella regularization, plus geminal AO -> MO projection.
* **AO basis optimization** (`opt_J3_basis_coeff/exp`, `opt_lambda_basis_coeff/exp`) with shell-shared constraint and dual symmetrization.
* **Distributed tall-CG SR** solver via `psum`, removing `mpi_size`-scaling memory in the SR solve.

#### Performance

* **Fast-update use** across MCMC / VMC / LRDMC, with mat-vec hot paths converted to GEMM for better GPU utilization.
* **On-GPU VMC optimization** with `use_device_collectives` auto-selected by JAX backend; multi-GPU `run_optimize` supported.
* **LU -> SVD** in determinant / geminal / GFMC_n / GFMC_t for ill-conditioned stability; Cartesian / Spherical AO conversion (Cartesian GTOs are substantially faster on GPU); ECP fast path (`compute_ecp_coulomb_potential_fast`).

#### Numerical precision

* **Mixed-precision support** with `"full"` / `"mixed"` modes and per-zone dtype control. Three explicit design principles. AGP/SD geminal stays fp64 to prevent `log|det|` amplification; electron-nucleus `r - R` differences are reconstructed in fp64 before downcast to avoid catastrophic cancellation. `ao_grad_lap` and `mo_grad_lap` zones are split for finer-grained control.

#### Features

* **LRDMC atomic forces** with the Pathak-Wagner regularization.
* **Runtime-selectable Jastrow forms**: `jastrow_1b_type` and `jastrow_2b_type` (`exp` / `pade`).
* **`use_swct` flag** to toggle Space Warp Coordinate Transformation in MCMC and GFMC_n / GFMC_t.

#### `jqmc_workflow` automation package

* **jqmc-workflow** is introduced as a multi-stage QMC pipeline orchestrator (WF conversion -> VMC opt -> MCMC / LRDMC production) with automatic step estimation, checkpointing, and remote job management.

#### bug fixes

* GFMC_n / GFMC_t spin-polarized (`n_up != n_dn`, `n_dn >= 1`) MPI bug.
* MPI deadlock in `max_time` / `stop_flag` checks; `Allreduce` vs `allreduce` for scalars.
* Optimizer step estimation; force NaN; MCMC memory overflow from `r_up_history` / `r_dn_history` storage.

#### Infrastructure

* **Restart files** migrated from pickle `.chk` to HDF5 `.h5` (no backward compatibility).
* **Examples**: 11 end-to-end tutorials (`jqmc-example01` to `jqmc-example08`, `jqmc-workflow-example01` to `jqmc-workflow-example03`).
* **Project ownership** transferred to the `jqmc-project` GitHub organization; URLs updated.

### Breaking changes since v0.1.0

* Restart files: pickle `.chk` is no longer supported; HDF5 `.h5` is the only format.
* Optimizer API: `num_param_opt`, `opt_filter_min_SN_ratio`, `adaptive_learning_rate`, and `method="lm"` are all removed or replaced; the Linear Method is now accessed via `method="sr"` with `use_lm=true` (and the new `lm_subspace_dim` / `lm_cond` parameters).

See the per-alpha sections below for full details.

## May-18-2026: v0.2.2a1

This release brings configurable mixed-precision support, deep kernel-level performance work (AOs, Jastrow, det/Jastrow ratios, GFMC), on-GPU VMC optimization, and a project-wide lint/cleanup.

### New features

* **Mixed precision support**: Added a configurable precision system with per-zone dtype control (fp64 by default; fp32 in selected zones in `"mixed"` mode). Refactored as selectable-precision modules with three explicit design principles. The geminal/AGP/SD path remains in fp64 to prevent fp32 amplification of `log|det|`, and electron-nucleus `r - R` differences are computed in fp64 before downcasting to avoid catastrophic cancellation. `ao_grad_lap` and `mo_grad_lap` precision zones are split for finer-grained control. The public API is reduced to a single mode selector: `"full"` or `"mixed"`.
* **On-GPU VMC optimization**: VMC parameter optimization can now run entirely on GPU. Added `use_device_collectives` (auto-selected by the JAX backend: GPU=`True`, otherwise `False`) with an MPI/JAX consistency check; the `jqmc` command-line driver selects it from the JAX backend. Multi-GPU `run_optimize` is supported.

### Performance & memory

* **AO module (HLO-level)**: Reduced L1/L2/DRAM traffics. Replaced `segment_sum` with a bucketed reduce+gather scheme (including `V_l`). Unrolled `(8Z)**l` in the Cartesian kernels to avoid XLA `while` loops. Removed `eps` from Cartesian GTOs. Fused AO/MO value/grad/lap into a single dispatch on hot paths.
* **Streaming caches on hot paths**: Stream cached AO and paired tables into every det-ratio / jas-ratio hot paths. Improved the J3 streaming cache in `jastrow_factor.py`. Reused J3 streaming-state AOs in LRDMC mesh / ECP non-local ratios. Improved the K state carry in `jqmc/wavefunction.py`.
* **Jastrow ratios**: Optimized J2 ratio from an `O(N^2)` baseline to `O(N * N_grid)` per-grid sums. Introduced a slim J3 state carry in the MCMC wavefunction update. Polished Jastrow with a dense `(N, N)` up-up / dn-dn pair reduction and removed scatter-add `while` loops.
* **GFMC_t**: Added a streaming kinetic-state path (parity with GFMC_n) and replaced a Python `while` loop with `lax.while_loop` in the projection.
* **Misc**: Vectorized the electron-configuration generator and PRNG key initialization. Switched the jackknife standard deviation to a two-pass centered sum-of-squares for better numerical stability. Replaced `hessian()` with `jvp(grad)` for the NN-Jastrow Laplacian.

### Bug fixes

* **GFMC/MCMC logging**: Improved loggers in `jqmc/jqmc_gfmc.py` and `jqmc/jqmc_mcmc.py`.

### Workflow (`jqmc_workflow`)

* Refactored workflow modules (`vmc_workflow.py`, `mcmc_workflow.py`, `lrdmc_workflow.py`, `lrdmc_ext_workflow.py`, `workflow.py`, and the `_*.py` helpers) for readability, with no behavior change.

## Apr-24-2026: v0.2.1a2

Minor update focusing on workflow improvements, bug fixes, and new benchmark infrastructure.

### New features

* **Kernel benchmark suite**: Added benchmark modules and tests for profiling kernel performance.
* **`cleanup_patterns` option**: Added a `cleanup_patterns` configuration option to `jqmc_workflow` for automatic post-run file cleanup, with support for recursive matching in subdirectories.

### Bug fixes

* **MPI deadlock in `max_time` / `stop_flag`**: Fixed a deadlock that could occur during `max_time` and `stop_flag` checks in MPI runs.

## Apr-16-2026: v0.2.1a1

This release focuses on a major update of the VMC optimizer (Linear Method), extended AO basis optimization, memory/performance improvements of the `jqmc` kernel package, and substantial hardening of the `jqmc_workflow` automation package.

### New features

*   **Linear Method (LM) optimizer**: Implemented the Linear Method optimizer that solves the generalized eigenvalue problem $\bar{H} v = E \bar{S} v$ for optimal parameter updates, providing a powerful alternative to the naive Stochastic Reconfiguration (SR). The optimization is robust and fast.
    *   LM is now integrated into the `method="sr"` code path, controlled by the `use_lm` flag and `lm_subspace_dim` parameter (inspired by TurboRVB's `ncg=1` design).
    *   **Unified optimizer hierarchy** under `method="sr"`:
        *   `use_lm=false`: plain SR
        *   `use_lm=true, lm_subspace_dim=0`: adaptive SR (aSR) with gamma scaling
        *   `use_lm=true, lm_subspace_dim>0`: LM with SR collective variable + top-$p$ S/N ratio parameters
        *   `use_lm=true, lm_subspace_dim=-1`: LM with SR collective variable + all parameters
    *   SR collective variable ($g = S^{-1}f$) is used as the first LM basis vector for stability.
    *   `dgelscut`-based preconditioning with iterative eigenvalue conditioning on the correlation matrix (condition number $\leq 1/\epsilon$), inspired by TurboRVB's implementation.
    *   S-orthonormalization ($P = U \Lambda^{-1/2}$) converts the generalized eigenvalue problem to standard form.
    *   Symmetrization of $H = K + B$ before eigenvalue solve to suppress finite-sample noise.
    *   Eigenvector selection by $\max |v_0|^2$ criterion.
    *   Separate `epsilon` (SR regularization) and `lm_cond` (LM dgelscut threshold) parameters.
    *   Fallback mechanisms: aSR selects the smaller-$|\gamma|$, reference-connected stationary root and falls back to plain SR ($\gamma=0.1$) when that root is not a positive descent direction; LM falls back to $0.1 \cdot g_\mathrm{sr}$ when its candidate fails the acceptance gates.
*   **Extended AO basis optimization**: Implemented `opt_J3_basis_coeff`, `opt_J3_basis_exp`, `opt_lambda_basis_coeff`, and `opt_lambda_basis_exp` options for optimizing three-body Jastrow and geminal AO basis exponents and coefficients in VMC.
    *   **Shell-shared constraint**: Same-atom, same-shell primitives share exponents/coefficients via `symmetrize_metric` (size-preserving shell averaging), consistent with `j3_matrix`/`lambda_matrix` symmetrization.
    *   **Dual symmetrization strategy**: $O_k$ derivatives are symmetrized at source in `get_dln_WF` for accurate $f$ and $S$, and post-hoc symmetrization is applied after `apply_block_update` to prevent floating-point drift over hundreds of optimization steps.
    *   Improved AO basis exponent selection using a log-spaced median window with widened margin (`/2.5`).
*   **`use_swct` parameter**: Added `use_swct` flag to MCMC, GFMC_t, and GFMC_n classes to control Space Warp Coordinate Transformation (SWCT) on/off for atomic force calculations. Default is `True` for MCMC and `False` for GFMC (LRDMC). When disabled, zero arrays are used for `omega`/`grad_omega`, and force formulas reduce to bare Hellmann-Feynman and Pulay forces.
*   **S/N ratio filter**: Applied S/N ratio filtering before SR matrix construction to reduce the effective matrix dimension, improving both speed and numerical stability. `O_matrix_local` is sliced to selected parameters before building $S$, so all SR computations operate in the reduced space.
*   **Shape assertions**: Added rigorous shape assertions (using `mcmc_counter`, `num_walkers`, `n_atoms`) to `get_E`, `get_aF`, `get_gF`, `get_aH` in MCMC, GFMC_t, GFMC_n, and their debug counterparts.

### Performance & memory

*   **Buffer-based MPI reduce in SR**: Eliminated `list()` round-trips and switched to buffer-based MPI reduce in the SR optimizer for lower overhead.
*   **Pre-compute collective observable**: Compute $O_\mathrm{SR} = \delta O \cdot g$ while the full $O$-matrix is still in memory during the SR solve, avoiding a redundant `get_dln_WF` call in the LM path.
*   **Avoid redundant JIT compilation**: Refactored `run_optimize` in `jqmc_mcmc.py` to skip redundant computation via early `continue`, reducing unnecessary recompilation.
*   **`jax.clear_caches()` after optimization loop**: Added cache clearing after the optimization loop as an OOM workaround.
*   **Store `np.array` instead of `list(np.array)`**: Refactored internal data storage to use `np.array` directly, reducing memory fragmentation.
*   **Wrapped properties with `np.asarray()`**: Prevent accidental storage of JAX arrays in checkpoint data to avoid OOM.
*   **Avoid redundant energy/force post-processing**: Skip unnecessary re-computation of energy and force post-processing.
*   **Better memory management**: Improved memory handling in `jqmc_gfmc.py` and `jqmc_mcmc.py`.


### Bug fixes

*   **GFMC_n / GFMC_t spin-polarized MPI bug**: Fixed a critical bug for systems where `n_up != n_dn` and `n_dn >= 1` with MPI >= 2 processes.
*   **GFMC_t projection averaging**: Fixed incorrect averaging of the number of projections across MPI ranks in GFMC_t.
*   **SR with `num_params >= num_samples`**: Fixed MPI bug when the number of optimizable parameters exceeds the number of samples.
*   **MPI `Allreduce` for scalars**: Replaced `Allreduce` with `allreduce` for scalar `int` and `float` values in `jqmc_mcmc.py` and `jqmc_gfmc.py`, as `Allreduce` for scalars exhibits implementation-dependent behavior.
*   **Optimizer step estimation**: Fixed `estimate_required_steps` -- removed incorrect `ceil` rounding and `max` clamp that ignored `walker_ratio`; added `min_steps` parameter.
*   **SR stability near convergence**: Improved stability of SR with adaptive learning rate in the vicinity of convergence.
*   **Pytree inconsistency**: Fixed a JAX pytree structural mismatch.
*   **S/N ratio diagnostics**: Fixed averaging (last S/N ratio -> averaged S/N ratios) and trivial output bugs.


### Workflow (`jqmc_workflow`)

*   **Major refactoring**: Comprehensive overhaul of all workflow modules (`vmc_workflow.py`, `mcmc_workflow.py`, `lrdmc_workflow.py`, `workflow.py`) with improved robustness, cleaner code structure, and new `_phase.py` module for phase management.
*   **SSH / file-descriptor leak fixes**: Fixed SSH connection hangs and leaks; consolidated `Machine` objects to prevent resource exhaustion.
*   **Continuation behavior**: Changed and improved the behavior of workflow continuations with `SHA256`-based input fingerprinting for reliable restart detection.
*   **Step count accumulation**: Fixed a bug in accumulated step counts for VMC and LRDMC workflows.
*   **VMC convergence check**: Implemented a new VMC energy-slope-based convergence check.
*   **New VMC workflow parameters**: Introduced additional configurable parameters for `vmc_workflow.py`.
*   **Output parser fixes**: Fixed parsers for workflow output processing.
*   **`FileFrom` handling**: Fixed and polished `FileFrom` file-transfer logic.
*   **Job ID checks**: Updated and improved job ID check logic for remote execution.
*   **Error estimation in workflows**: Fixed error estimation methods used by workflows.


### Breaking changes

*   **Removed `num_param_opt` and `opt_filter_min_SN_ratio`**: These parameters have been removed from `run_optimize()`, CLI, workflow, and TOML config. SR and optax now always optimize all parameters; parameter selection is handled internally by the LM subspace mechanism.
*   **Replaced `adaptive_learning_rate` with `use_lm`**: The `adaptive_learning_rate` flag is replaced by the `use_lm` flag, which controls the unified LM/aSR optimizer hierarchy.
*   **Removed `method="lm"` as separate code path**: The Linear Method is now accessed via `method="sr"` with `use_lm=true`.
*   **New optimizer parameter names**: `lm_cond` (default 0.001) replaces the previous LM-specific delta/epsilon naming.


## Mar-10-2026: v0.2.0a1

This is a major update with drastic performance improvements, new features, and a new workflow automation package (`jqmc-workflow`).

### Performance

*   **Drastic speedups**: MCMC, VMC, and LRDMC are all significantly faster than the previous version thanks to pervasive use of fast-update algorithms throughout the code.
*   **LU -> SVD replacement**: Replaced LU factorizations with SVD across determinant, geminal, `GFMC_n`, and `GFMC_t` modules, greatly improving numerical stability for ill-conditioned matrices.
*   **GEMM optimization**: Converted matrix-vector operations to matrix-matrix (GEMM) operations in Coulomb potential, determinant, and Jastrow factor modules for better GPU utilization.
*   **Cartesian / Spherical AO conversion**: Implemented Cartesian AO <-> Spherical AO conversion. Cartesian GTOs are substantially faster than spherical GTOs on GPUs, so users can now exploit this for better throughput.
*   **ECP fast computation**: Implemented `compute_ecp_coulomb_potential_fast` for efficient pseudopotential evaluation.
*   **`vmap` + `jit` fix**: `vmap`-ed functions are now explicitly wrapped with `jit`, as `vmap` does not automatically JIT-compile the mapped function.
*   **Removed `mpi4jax` dependency for CG**: Conjugate gradient (CG) solver now uses pure MPI on CPUs, eliminating the `mpi4jax` dependency.

### Optimization

*   **Adaptive learning rate for Stochastic Reconfiguration**: Implemented a linear-method-inspired automatic learning-rate adjustment scheme, leading to dramatically faster optimization convergence.
*   **Molecular orbital optimization**: Added MO optimization for JSD wavefunctions via the projection method with Attacalite-Sorella regularization.
*   **Geminal AO -> MO projection**: Implemented AO overlap matrix computation and geminal AO -> MO projection for constrained optimization.

### New features

*   **LRDMC force calculations**: Implemented LRDMC atomic forces with the Pathak-Wagner regularization.
*   **Jastrow functions**: Added `jastrow_1b_type` (`'exp'` / `'pade'`) and `jastrow_2b_type` (`'pade'` / `'exp'`) fields to `Jastrow_one_body_data` and `Jastrow_two_body_data`, enabling runtime selection of the one-body and two-body Jastrow functional forms.
    *   Exponential form: $u(r) = \frac{1}{2b}(1 - e^{-br})$
    *   Pade form: $u(r) = \frac{r}{2(1 + br)}$

### Bug fixes

*   Fixed force calculations producing NaN values; added NaN checks in all tests.
*   Fixed MCMC memory overflow caused by storing `r_up_history` / `r_dn_history`.
*   Fixed wavefunction without Jastrow not working for MCMC.
*   Fixed missing NN-Jastrow derivatives in `_GFMC_n_debug`.

### Infrastructure

*   **Restart file format change**: Switched restart files from pickle-based `*.chk` to HDF5-based `*.h5`. **Note:** backward compatibility with old `*.chk` files is *not* maintained.
*   **`jqmc_workflow` package**: Introduced the `jqmc_workflow` automation package for orchestrating multi-stage QMC pipelines (WF conversion -> VMC optimization -> MCMC / LRDMC production) with automatic step estimation, checkpointing, and remote job management.
*   **Removed `SWCT_data`**: Cleaned up legacy `SWCT_data` class as part of codebase refactoring.
*   **More comprehensive tests**: Substantially expanded the test suite to cover the new features and improve overall reliability.
*   **Expanded examples**: Reorganized and enriched the `examples/` directory with 11 end-to-end tutorials (`jqmc-example01`-`jqmc-example08`, `jqmc-workflow-example01`-`jqmc-workflow-example03`) covering single-point VMC/LRDMC, force calculations, GPU walker-scaling benchmarks, interaction-energy workflows, and PES scans with automated `jqmc_workflow` pipelines.


## Feb-5-2026: v0.1.0

- Release of the first stable version of **jQMC**.

### Known Limitations

*   Periodic Boundary Condition (PBC) calculations are being implemented for the next major release.

## Jan-23-2026: v0.1.0a3

- Release of the third alpha version of **jQMC**.

### Key Features

*   **Analytical derivatives**:
    *   Implemented analytical gradients and Laplacians for atomic and molecular orbitals in both spherical and Cartesian GTO bases.
    *   JAX autograd is now used primarily for validating the analytical gradients.
    *   Logarithmic derivatives of the wavefunction and derivatives of atomic force calculations still use JAX autograd.
*   **Testing precision**:
    *   Tightened and systematized decimal controls in tests, improving overall reliability.
*   **Fast updates**:
    *   Expanded fast-update implementations to more functions, yielding significant speedups in both MCMC and GFMC modules.

## Jan-14-2026: v0.1.0a1

- Release of the second alpha version of **jQMC**.

### Key Features

*   **Neural Network Jastrow**:
    *   Introduced `NNJastrow`, a PauliNet-inspired neural network architecture for many-body Jastrow factors, enabling more accurate wavefunction ansatz.
*   **Optimization Control**:
    *   Implemented proper gradient masking mechanisms (e.g., `with_param_grad_mask`). This allows for selectively freezing or optimizing specific parameter blocks (One-body, Two-body, Three-body, NN, and Geminal coefficients) during the VMC optimizations.

### Enhancements & Fixes

*   **I/O**: Changed the storage format for `hamiltonian_data` from pickled binary files to HDF5 (`.h5`) for better portability and compatibility.
*   **Documentation**: Updated `README.md`, docstrings, and API references to reflect recent changes and fix Sphinx warnings.
*   **Code Quality**: Refactored code based on suggestions and improved type hinting.

## Aug-20-2025: v0.1.0a0

- Release of the first alpha version of **jQMC**.

We are pleased to announce the first alpha release of **jQMC**, a Python-based Quantum Monte Carlo package built on **JAX**.

### Key Features

*   **JAX-based Core**: Fully utilizes JAX's Just-In-Time (JIT) compilation and automatic vectorization (`vmap`) for high-performance simulations on GPUs and TPUs.
*   **Algorithms**:
    *   **Variational Monte Carlo (VMC)**: Supports wavefunction optimization via Stochastic Reconfiguration (SR) and Natural Gradient methods.
    *   **Lattice Regularized Diffusion Monte Carlo (LRDMC)**: A stable and efficient projection method for ground state calculations.
*   **Wavefunctions**:
    *   **Ansatz**: Supports Jastrow-Slater Determinant (JSD) and Jastrow-Antisymmetrized Geminal Power (JAGP).
    *   **Jastrow Factors**: Includes One-body, Two-body, Three/Four-body terms.
    *   **Determinant Types**: Single Determinant (SD), Antisymmetrized Geminal Power (AGP), and Number-constrained AGP (AGPn).
*   **I/O & Interoperability**:
    *   **TREXIO Support**: Interfaces with the [TREXIO](https://github.com/TREX-CoE/trexio) library (HDF5 backend) for standardized input of molecular structure and basis sets (Cartesian & Spherical GTOs).
*   **Parallelization**:
    *   **MPI Support**: Implements `mpi4py` for efficient parallelization across multiple nodes.
*   **Documentation**:
    *   Comprehensive technical notes on Wavefunctions, VMC, LRDMC, and JAX implementation details.
    *   Examples demonstrating usage for various systems (H2, N2, Water, etc.).

### Known Limitations (Alpha)

*   Periodic Boundary Conditions (PBC) are currently in development.
*   Atomic force calculations with spherical harmonics are computationally intensive on current JAX versions.
*   Complex wavefunctions are not yet supported.
