(output_json)=

# Machine-readable output: `jqmc_output.jsonl`

Besides the text log on standard output, `jqmc` writes the values of its
results as data to `jqmc_output.jsonl` in the working directory. Programs read
this file instead of the log: every number is stored at full precision, and no
value has to be recovered from text. `jqmc-tool vmc analyze-output` reads the
optimization steps from it.

The file is written by every `job_type` (`"vmc"`, `"mcmc"`, `"lrdmc-bra"`,
`"lrdmc-tau"`), for a single Hamiltonian and for a twist-averaged input, with
and without `[coulomb] mpc = true`. There is no option to turn it off.

## File, restarts and MPI

* The file is [JSON Lines](https://jsonlines.org/): one JSON object (a
  *record*) per line. Each line is flushed when it is written, so the file is
  readable while the run is going on.
* Only MPI rank 0 writes the file, except with a per-rank verbosity (below).
  A twist-averaged run writes one file, with the values that rank 0 prints;
  its per-twist values are fields of the records (see "Twist-averaged runs
  and MPC" below).
* `restart = false` creates the file anew; an existing file is overwritten,
  as the restart checkpoint and the Hamiltonian dumps are.
* `restart = true` appends to it. Each run starts with its own `run` record,
  and the step numbers (VMC) and the sampling counters (MCMC, LRDMC) continue
  from the checkpoint, so one file holds the whole history of a chain of
  restarts.

The text log goes wherever standard output is redirected, one file per run.
`jqmc_output.jsonl` is always written in the working directory of the run, not
next to `restart_chk`: it accumulates across restarts launched from the same
directory. A restart launched from another directory starts a file of its own
there, even when `restart_chk` points back to the first directory.

In AiiDA (aiida-jQMC), each calculation job runs in its own directory, so
each job directory holds one file with the records of that job. The step
numbers and counters of the files of a restart chain are cumulative.

### Per-rank verbosity

With `verbosity = "mpi-low"`, `"mpi-high"` or `"mpi-devel"` the records follow
the text log. Standard output stays empty and each MPI rank N prints its own
log, `log_jqmc_mpirank_N.log`; in the same way each rank N writes its own file,
`jqmc_output_mpirank_N.jsonl`, and `jqmc_output.jsonl` is not written.

* The per-rank files have the same records and fields as `jqmc_output.jsonl`,
  and the same rules: `restart = false` creates each rank's file anew,
  `restart = true` appends to it, and an exception is recorded as an `error`
  record by the rank that raised it.
* Each file holds what that rank's log prints, no more. The other ranks print
  fewer lines than rank 0, so the fields of their files are partly empty.
* The results of the run are in the file of rank 0,
  `jqmc_output_mpirank_0.jsonl`.

A reader chooses the file from the run's `control.verbosity`:
`jqmc_output_mpirank_0.jsonl` for an `mpi-*` verbosity, `jqmc_output.jsonl`
otherwise. It never chooses by which files exist in the directory, since a
directory can hold files of earlier runs with another verbosity. In AiiDA,
a calculation job with an `mpi-*` verbosity retrieves
`jqmc_output_mpirank_*.jsonl` instead of `jqmc_output.jsonl`.

## Records

Every record has a `"record"` key:

| `record` | Written | Contents |
|---|---|---|
| `run` | VMC: at the first optimization step; MCMC, LRDMC: when sampling starts; twist-averaged runs: just before the twist driver samples; a run that stops before: with its `end` or `error` record | `job_type` and everything printed before: environment, input parameters, system, run metadata, optimizer |
| `step` | when the next step starts, or at the end of the run (VMC only) | one VMC optimization step: everything printed from its `Optimization step = i/N.` line up to the next one |
| `end` | at normal completion | the top-level fields set or changed after the `run` record, with their final values: the outcome and the results |
| `error` | when a Python exception stops the run, instead of `end` | the same fields as `end`, plus `exception` (`"TypeName: message"`), `type` and `message` |

A run whose last record is not `end` did not finish: it stopped with an error
(`error`) or was killed (no final record, for example when the job ran out of
time or memory).

`jqmc` ends every record with a newline, so a record is a line ending with
one. A last line without a newline is a record cut off by a run killed while
writing it: a reader ignores it, and the run it belongs to has no `end`
record, so it did not finish. Every other line is a complete record. Before a
`restart = true` run appends to the file, it removes such a line (printing a
warning), so the next record starts on a line of its own.

### Errors in the input

An error in the input is recorded as a run: a `run` record with everything
printed so far (the environment, the input parameters, ...) and the `error`
record with `exception`, `type` and `message`; the exit status is 1. The
`job_type` of the run depends on where the error is found.

The run gets its `job_type` when the job is accepted: after the `[control]`
section is read, the job type and the LRDMC `tau` and `alat` are checked, and
the route (a single k point or twist averaging) is chosen. An error before
that point is recorded as a run with `"job_type": null`, which has no `steps`.
Examples are a TOML file that cannot be read or has a section that is not a
table, a removed `[control]` key such as `twist_index`, an invalid `verbosity`
or `[precision] mode`, a non-boolean value of a boolean key (of `[control]`,
`[coulomb]` or the job's section), a missing or invalid `[control] job_type`,
an invalid `tau` or `alat`, and, on a fresh run, a Hamiltonian file that does
not exist or cannot be read.

An error after that point is recorded as a run of that `job_type`. Examples
are a missing required key or an invalid value of the job's section or of
`number_of_walkers`, and a missing Hamiltonian file on a restart from an
existing checkpoint directory, where the route is chosen from the checkpoint
and the Hamiltonian is read only later. A VMC run that fails this way has an
empty `steps` list.

The exception depends on the check that finds the error. A missing required
key of a single-k-point run, for example `num_mcmc_steps`, is recorded as
`"type": "SystemExit"` with the printed text `"<key> should be specified."` as
`message`. With a twist-averaged input, a missing `num_mcmc_steps` is found
by the twist driver instead and recorded as a `ValueError`. A missing
Hamiltonian file is a `FileNotFoundError`.

* The file is chosen as for any run: `jqmc_output_mpirank_N.jsonl` by every
  rank with a per-rank verbosity, `jqmc_output.jsonl` by rank 0 otherwise. An
  error found before `verbosity` is known, for example a TOML file that
  cannot be read, is written by rank 0 to `jqmc_output.jsonl`.
* `restart = false` creates the file anew and `restart = true` appends, as
  for any run. When `restart` is not known, for example because the TOML file
  cannot be read, the records are appended, so an earlier history is never
  lost.
* Errors in the command-line arguments (no input file, a file that does not
  exist) are reported before the input file is read and write no records.
  Neither does a failure before `jqmc` starts, such as an error while
  importing its modules or starting MPI; standard error holds its cause.

### MPI: errors on other ranks

With MPI and a verbosity that is not per-rank, only rank 0 writes the file.
An exception on another rank makes that rank abort the whole MPI job, so rank
0 writes no `error` record and the file looks like that of a killed run. The
same can happen when every rank raises, because the abort of another rank can
stop rank 0 before it writes. A reader treats a run without an `end` record
as failed; the cause is then only in the standard error of the job.

An MCMC or LRDMC run has no `step` records: its results (counters, timings,
final energy, force and stress tables) are in its `end` record.

The fields of a run are obtained by updating its `run` record with its `end`
(or `error`) record, merging nested objects key by key, and, for VMC,
collecting its `step` records, in order, as `steps`:

```python
import json


def merge(base, update):
    if isinstance(base, dict) and isinstance(update, dict):
        return {**base, **{key: merge(base.get(key), value) for key, value in update.items()}}
    return update


runs = []
with open("jqmc_output.jsonl", encoding="utf-8") as f:
    for line in f:
        if not line.endswith("\n"):
            break  # the incomplete last record of a killed run
        record = json.loads(line)
        kind = record.pop("record")
        if kind == "run":
            runs.append({**record, "steps": []} if record["job_type"] == "vmc" else record)
        elif kind == "step":
            runs[-1]["steps"].append(record)
        else:
            runs[-1] = merge(runs[-1], record)

last = runs[-1]
if last["job_type"] == "vmc":
    print(last["steps"][-1]["energy"], last["steps"][-1]["energy_error"])
else:
    print(last["energy"], last["energy_error"])
```

jqmc provides these readers (in the module `jqmc.output_json`, also
importable from `jqmc`), so a program that has jqmc installed does not need
its own copy:

```python
from jqmc import merge_run, output_filename, read_runs

runs = [merge_run(records) for records in read_runs(output_filename("low"))]
```

`read_runs(path)` returns the records of a file, one list per run;
`merge_run(records)` returns the fields of one run as above (the `steps`
list for VMC only), except that it leaves out the `exception`, `type` and
`message` of an `error` record, which the snippet above keeps: read them from
the last record of the run, `records[-1]`, when
`records[-1]["record"] == "error"`. `output_filename(verbosity, rank=0)`
names the file of rank `rank` for a run with that `control.verbosity`. `OUTPUT_FILENAME` and
`PER_RANK_VERBOSITIES` are the names used. With a per-rank verbosity,
`rank_log_filename(rank)` names the log of rank `rank`, and the glob patterns
`PER_RANK_OUTPUT_PATTERN` (`jqmc_output_mpirank_*.jsonl`) and
`PER_RANK_LOG_PATTERN` (`log_jqmc_mpirank_*.log`) match the files of every
rank.

## Fields

Each field holds the values of one kind of log line, named after the
quantity the line prints and grouped as listed below; a line printed once per
row of a table (for example a force row) gives one object per row. Every field
of the layout of a job type is present in its records: a field whose line was
not printed is `null`, an empty list or an empty object.

Top level:

* outcome: `program_ended`, `stopped_by_max_time`, `stopped_by_stop_flag`,
  `warnings`, `restart_checkpoint`;
* run metadata: `num_mpi_processes`, `num_walkers_per_process`,
  `jax_backend`, `jax_devices`;
* `environment`: `jqmc_version`, `git_commit`, `library_versions`,
  `device_info`, `process_count`, `platform`, `xla_flags`,
  `jax_environment_variables`, `execution_backend`, `rust_threads`,
  `precision_mode`, `precision_zones`, `started`, `ended`, `memory`;
* `input_parameters`: `input_file`, `explicit` (the input file as echoed, by
  section), `defaults` (keys filled with their default), `restored` (keys a
  restart took from the checkpoint);
* `system`: the summary of the Hamiltonian (`pbc`, `atoms`,
  `lattice_vectors`, `ecp`, `ewald`, the electron and orbital counts, the
  Jastrow and geminal summaries, `mo_orthonormality`, ...);
* final output (MCMC, LRDMC): `energy`, `energy_error`, `variance`,
  `variance_error` (Ha, Ha^2);
* twist-averaged runs and MPC: `twist_dispatch`, `incomplete_twists`,
  `twist_average`, `mpc_setup`, `dE_mpc`, `dE_mpc_error`, `energy_mpc`,
  `energy_mpc_error` (see "Twist-averaged runs and MPC" below); `null` or
  empty for a run that does not print them.

A VMC run does not print the final `energy` and `variance`.

### VMC

Top level: `opt_step_counter`, `total_opt_steps`, `dumped_hamiltonians`,
`total_opt_time_sec`, `opt_timing_breakdown`, `optimizer` (`name`, `mode`,
`hyperparameters`).

Each `step` record:

| Field | Contents |
|---|---|
| `step` | the cumulative optimization step number |
| `energy`, `energy_error` | energy of the wavefunction before the update (Ha) |
| `max_force`, `max_force_error`, `signal_to_noise_ratio` | largest generalized force and its signal-to-noise ratio |
| `avg_walker_weight`, `acceptance_ratio` | sampling diagnostics; the acceptance ratio is a fraction |
| `total_time_sec`, `precompilation_time_sec`, `net_time_sec`, `timing_breakdown` | MCMC times of the step (breakdown in msec per MCMC step) |
| `num_mcmc_steps`, `num_mcmc_warmup_steps`, `num_mcmc_bin_blocks` | sampling of the step |
| `num_variational_parameters`, `num_optimization_coordinates` | sizes of the optimization |
| `diagnostics` | `sr_solve` at every verbosity; `coordinates`, `metric_diagonal`, `sr_direction`, `ln_psi_change_norm` and `final_update` with `verbosity = "high"` |
| `asr`, `lm` | the accelerated-SR or linear-method decisions of the step |
| `optimization_batch`, `derivative_sources`, `top_coordinates`, `blocks` | optimizer details (`verbosity = "high"`) |
| `sr_solver_path`, `theta`, `parameter_updates`, `optimizer` | the solver used and the parameter update |
| `dumped_hamiltonian` | the Hamiltonian file written after the step |
| `memory` | `[memory]` lines printed during the step |
| `num_variational_parameters_all_twists`, `num_optimization_coordinates_all_twists`, `twist_local_max_signal_to_noise` | twist-averaged runs: the sizes over the shared and every twist's local coordinates, and `[{twist, signal_to_noise}]`, the largest signal-to-noise of each twist's local coordinates |

Tables such as `top_coordinates` are lists of objects, one per printed row,
with the same keys in every row.

### MCMC and LRDMC

| Field | Job types | Contents |
|---|---|---|
| `mcmc_counter`, `mcmc_counter_target` | `mcmc` | the cumulative number of measurement steps in the checkpoint, and the number this run was asked to reach (from the last `Progress: MCMC step = i/N` line) |
| `gfmc_counter`, `gfmc_counter_target` | `lrdmc-bra`, `lrdmc-tau` | the same for the branching steps (`Progress: GFMC step = i/N`, `branching step = i/N`) |
| `acceptance_ratio`, `avg_walker_weight` | `mcmc` | sampling diagnostics; the acceptance ratio is a fraction |
| `survived_walkers_ratio` | `lrdmc-bra`, `lrdmc-tau` | fraction of the walkers that survived the branchings |
| `avg_num_projections` | `lrdmc-tau` | average number of projections per branching |
| `e_scf_history` | `lrdmc-bra` | `[{energy, energy_error}]`, the energy shift `E_scf` each time it is updated (`verbosity = "high"`) |
| `total_time_sec`, `precompilation_time_sec`, `net_time_sec` | all | sampling times (sec) |
| `timing_breakdown` | all | times per MCMC step (`mcmc`) or per branching (LRDMC), msec |
| `atomic_forces` | all | `[{label, Fx, Fx_err, Fy, Fy_err, Fz, Fz_err}]` (Ha/bohr), one per atom, with `atomic_force = true` |
| `stress_tensor` | all | `{sigma_xx, sigma_xx_err, ..., sigma_yz, sigma_yz_err}` (Ha/bohr^3), periodic runs with `compute_stress = true` |
| `pressure` | all | `{Px, Px_err, Py, Py_err, Pz, Pz_err, P_hydro, P_hydro_err}` (Ha/bohr^3), with the stress tensor |

The final output prints forces, stresses and pressures as `value(error)`
with two significant digits of the error; the file stores the value and the
error unrounded.

### Twist-averaged runs and MPC

A twist-averaged run has the records and the fields of its job type. The log,
and therefore the file, holds what MPI rank 0 prints: the system of twist 0
and the sampling counters and diagnostics of the twists that rank 0 samples.
The values that concern every twist are these fields:

| Field | Job types | Contents |
|---|---|---|
| `twist_dispatch` | all | `{num_twists, hamiltonian_file, bz_weight_sum}` of the twist-averaged input |
| `incomplete_twists` | `mcmc`, `lrdmc-bra`, `lrdmc-tau` | `[{twist, steps, requested_steps, stopped_by}]`, the twists that stopped before their requested steps (a restart reruns them), also those sampled on other MPI ranks; `stopped_by` is the reason of each twist, `"max_time"` or `"stop_flag"` (`stop = true` in the stop file), and sets `stopped_by_max_time` or `stopped_by_stop_flag` |
| `twist_average` | `mcmc`, `lrdmc-bra`, `lrdmc-tau` | the BZ-averaged final output: `energy`, `energy_error`, `s_twist` (the twist dispersion, apart from the Monte Carlo error), with MPC `dE_mpc`, `dE_mpc_error`, `energy_mpc`, `energy_mpc_error` (otherwise `null`), and `per_twist`, `[{twist, k_point, energy, energy_error}]` (`k_point` is `null` at Gamma) |
| `atomic_forces`, `stress_tensor`, `pressure` | `mcmc`, `lrdmc-bra`, `lrdmc-tau` | the BZ-averaged tables; the `label` of a force row is the atom index, as printed |
| step fields `*_all_twists`, `twist_local_max_signal_to_noise` | `vmc` | see the `step` record above; `max_force` and `signal_to_noise_ratio` are the maxima over the shared and every twist's local coordinates |
| step `diagnostics.coordinates_all_twists` | `vmc` | `{real, storage, active, frozen, atomic_groups}` over the shared and every twist's local coordinates (`verbosity = "high"`) |

At `verbosity = "high"`, the `top_coordinates` and `blocks` of a VMC step are
those of every twist: a twist-local coordinate is labelled `block[tK:qJ]` and
a twist-local block `block[tK]` for twist `K`.

A run with `[coulomb] mpc = true` adds:

| Field | Contents |
|---|---|
| `dE_mpc`, `dE_mpc_error`, `energy_mpc`, `energy_mpc_error` | single-twist runs: the MPC correction and the MPC-corrected total energy (Ha); a twist-averaged run has them in `twist_average` |
| `mpc_setup` | the setup of the MPC tables: `cutoff` (Ha), `grid`, `n_max` and `note` of the first table built, `steps` (`[{step, time_sec}]`, every step printed), `total_time_sec` and `broadcast_ranks` (runs with more than one MPI process per table) |

## Values

* A value is in the file if and only if its line is printed in the log at the
  run's verbosity. With the default `verbosity = "low"` the details printed
  only with `verbosity = "high"` are absent (`null` or empty), exactly as in
  the log.
* Numbers are stored at full precision. The log prints the same values
  rounded; a number of the file, formatted as its log line formats it, gives
  exactly the printed text.
* A non-finite number is written as `NaN`, `Infinity` or `-Infinity`, as
  Python's `json` module writes and reads them.
* Shapes are lists of integers, and input values keep their TOML types,
  except TOML dates and times (offset or local date-time, local date, local
  time): they are stored as the string the log prints for them, for example
  `"2026-11-25 13:00:00+00:00"` for `created = 2026-11-25T13:00:00Z`.

## `jqmc_tool_output.jsonl`

The `jqmc-tool` commands that print a result also write it as data: each
invocation appends one record to `jqmc_tool_output.jsonl` in the working
directory. The file is separate from `jqmc_output.jsonl`. It is never
truncated, since `jqmc-tool` has no restarts; a directory in which several
commands ran holds one record per invocation, in order. There is no option to
turn it off, and the printed text is unchanged. When the file cannot be written
(for example in a read-only directory), the command prints
`jqmc-tool: could not write jqmc_tool_output.jsonl: ...` on standard error,
writes no record and otherwise runs as it would; its exit status is unchanged.

`jqmc-tool` is a serial program and does not initialize MPI: every process
that runs a command appends its own record. As in `jqmc_output.jsonl`, a
record is a line ending with a newline; a last line without one is a record
still being written, or cut off by a killed command, and a reader ignores it.

### Commands and fields

The fields of a record are the values of the result lines the command prints
on standard output:

| Command | Fields (and the lines they come from) |
|---|---|
| `mcmc compute-energy`, `lrdmc compute-energy` | `energy`, `energy_error` (`E = ... +- ... Ha.`), `dE_mpc`, `dE_mpc_error` (`MPC correction: dE_MPC = ...`), `energy_mpc`, `energy_mpc_error` (`Total Energy (MPC-corrected): E_MPC = ...`), `num_mpi_ranks` (`Found N MPI ranks.`), `num_binned_samples` (`Total number of binned samples = N`), `num_twists` (`Found N twist checkpoints.`) |
| `mcmc compute-force`, `lrdmc compute-force` | `atomic_forces` (one object per row of the force table: `label`, `Fx`, `Fx_err`, `Fy`, `Fy_err`, `Fz`, `Fz_err`), `pressure` (`{P_hydro, P_hydro_err}` in Ha/bohr^3, from `P_hydro = ... +- ... Ha/bohr^3.`, printed for a twist checkpoint directory run with `compute_stress = true`; the keys of `pressure` in `jqmc_output.jsonl`), `num_mpi_ranks`, `num_binned_samples` |
| `lrdmc extrapolate-energy` | `extrapolated_energy`, `extrapolated_energy_error` (`For a -> 0 bohr: E = ...`), `extrapolated_energy_mpc`, `extrapolated_energy_mpc_error` (`For a -> 0 bohr: E_MPC = ...`), `polynomial_order`, `per_alat_results` (`[{alat, quantity, energy, energy_error}]`, one per `For a = ... bohr:` line), `mpc_cutoff` (Ha, from `Extrapolating both E and E_MPC (mpc_cutoff = ... Ha).`, printed when the checkpoints carry an MPC correction), `checkpoints` (`[{checkpoint, num_mpi_ranks, num_binned_samples}]`, one per checkpoint read, from `Found N MPI ranks in ....` and `Total number of binned samples = N`) |
| `trexio show-info`, `hamiltonian show-info` | the summary of the system, as the `system` object of `jqmc_output.jsonl` |
| `trexio convert-to`, `qe` | none: the result is the Hamiltonian file |
| `hamiltonian to-xyz`, `hamiltonian conv-wf`, `vmc average-wf` | none: the result is the file the command writes |
| `vmc analyze-output` | none: the table shows values that are in `jqmc_output.jsonl` |

Every field of the command is in its record; a field whose line was not
printed is `null` (or an empty list): for example the MPC fields of a run
without MPC, or `num_twists` for a single checkpoint. The other lines with
numbers on standard output are not results and are not recorded: the
basis details of the system summary (Gaussian exponents and coefficients,
the k-point, `|G|_max`, kinetic cutoff and G-vector counts of a plane-wave
basis), the twist table of a twist-averaged input in `hamiltonian show-info`,
the heading `Extrapolation of the energy with respect to a^2.`, the table of
`vmc analyze-output` (its values are in `jqmc_output.jsonl`) and the summary
of `vmc average-wf` (the number of inputs and the smallest MO-row coherence). The other commands
(`generate-input`, `trexio show-detail`) do not write a record.

### Records

| Key | Contents |
|---|---|
| `record` | `"result"` when the command completed, `"error"` when it failed |
| `command` | the command, for example `"mcmc compute-energy"` |
| `arguments` | the arguments after the command, as given on the command line (a list of strings) |
| `environment` | `jqmc_version` and `git_commit`, printed on standard error; the other keys of the `environment` object of `jqmc_output.jsonl` are empty |
| the fields above | the values the command printed |

An `error` record is written when the command stops with an exception or a
non-zero exit status after its name was recognized, including when its
arguments are rejected. It holds the fields printed before the failure plus
`exception` (`"TypeName: message"`), `type` and `message`; for a command that
prints `Error: ...` and exits with status 1, `type` is `"Exit"` and `message`
is the printed text after `Error: `. `--help` writes no record.

For example:

```python
import json

with open("jqmc_tool_output.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.endswith("\n")]

last = records[-1]
if last["record"] == "error":
    raise RuntimeError(f"{last['command']} failed: {last['exception']}")
print(last["energy"], last["energy_error"])
```

`jqmc.read_tool_records(path)` returns the same list, and
`jqmc.TOOL_OUTPUT_FILENAME` is the file name.

The numbers follow the rules of the section "Values" above: they are stored
at full precision, and formatted as the command prints them they give the
printed text. The forces are printed in the short form of a value and its
uncertainty, for example `+0.0114(14)`; the file holds the unrounded `Fx` and
`Fx_err` that give that text.
