"""MCMC_Workflow -- MCMC production run (sampling) via ``jqmc`` (job_type=mcmc).

Generates an MCMC input TOML, submits ``jqmc`` on a remote/local machine,
monitors until completion, fetches results, and post-processes the checkpoint
with ``jqmc-tool mcmc compute-energy`` to extract the VMC energy +/- error.
"""

# Copyright (C) 2024- Kosuke Nakano
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in
#   the documentation and/or other materials provided with the
#   distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import glob
import os
import shutil
import subprocess  # noqa: F401 (tests patch subprocess.run via this module; jqmc-tool runs in _EstimatorWorkflow)
import time
from logging import getLogger

from ._error_estimator import (
    _format_duration,
    estimate_additional_steps,
    estimate_required_steps,
    read_accumulated_measurement_steps,
)
from ._input_generator import generate_input_toml, resolve_with_defaults
from ._job import get_num_mpi, load_queue_data
from .output_parser import finished_runs, job_run, net_time_sec
from .state import (
    CompletionStatus,
    WorkflowStatus,
    get_job_by_step,
    read_state,
    reconcile_fetched_jobs_recursive,
    validate_completion,
)
from .workflow import _EstimatorWorkflow, reject_per_rank_verbosity

logger = getLogger("jqmc-workflow").getChild(__name__)


class MCMC_Workflow(_EstimatorWorkflow):
    """MCMC (VMC production-run / sampling) workflow.

    Generates a ``job_type=mcmc`` input TOML, submits ``jqmc`` on a
    remote or local machine, monitors until completion, fetches results,
    and post-processes the checkpoint with
    ``jqmc-tool mcmc compute-energy`` to obtain the VMC energy +/- error.

    The workflow supports two modes:

    **Automatic mode** (default, ``num_mcmc_steps=None``):

    1. **Pilot run** (``_0``) -- A short MCMC run with ``pilot_steps``
       measurement steps.  The resulting statistical error is used to
       estimate the total steps required for ``target_error`` via the
       CLT scaling $\\sigma \\propto 1/\\sqrt{N}$.
    2. **Production runs** (``_1``, ``_2``, ...) -- Continuation runs
       with the estimated step count.  After each run, the checkpoint
       is post-processed; if the error is at or below ``target_error``
       the loop terminates.  At most ``max_continuation`` production
       runs are attempted.  The target counts as met when the error is
       within 5 % of ``target_error`` (``error <= 1.05 * target_error``).

    **Fixed-step mode** (``num_mcmc_steps`` is set):

    The pilot run is skipped entirely and ``target_error`` is ignored.
    Each production run uses exactly ``num_mcmc_steps`` measurement
    steps, and ``max_continuation`` runs are executed unconditionally.

    Args:
        server_machine_name (str):
            Name of the target machine (configured in ``~/.jqmc_setting/``).
        hamiltonian_file (str):
            Input ``hamiltonian_data.h5``.
        queue_label (str):
            Queue/partition label.
        jobname (str):
            Scheduler job name.
        number_of_walkers (int):
            Walkers per MPI process.
        max_time (int):
            Wall-time limit (seconds).
        num_mcmc_bin_blocks (int):
            Binning blocks for post-processing.
        num_mcmc_warmup_steps (int):
            Warmup steps to discard in post-processing.
        Dt (float, optional):
            MCMC step size (bohr).  Default from ``jqmc_miscs``.
        epsilon_AS (float, optional):
            Attaccalite-Sorella regularization parameter.  Default from ``jqmc_miscs``.
        num_mcmc_per_measurement (int, optional):
            MCMC updates per measurement.  Default from ``jqmc_miscs``.
        atomic_force (bool, optional):
            Compute atomic forces.  Default from ``jqmc_miscs``.
        compute_stress (bool, optional):
            Compute the symmetric stress tensor (Ha/bohr^3) and the
            diagonal pressure; periodic systems only.  When true, the
            ``stress`` / ``pressure`` tables are read from the ``jqmc``
            run in ``jqmc_output.jsonl`` into ``output_values``.  Default from ``jqmc_miscs``.
        use_swct (bool, optional):
            Apply Space Warp Coordinate Transformation (SWCT) to atomic forces.
            Default is True for MCMC.
        parameter_derivatives (bool, optional):
            Compute parameter derivatives.  Default from ``jqmc_miscs``.
        mcmc_seed (int, optional):
            Random seed for MCMC.  Default from ``jqmc_miscs``.
        verbosity (str, optional):
            Verbosity level.  Default from ``jqmc_miscs``.  The per-rank
            verbosities ``mpi-low``, ``mpi-high`` and ``mpi-devel`` raise
            ``ValueError``: they print only per-rank log files, which the
            workflows do not fetch.
        poll_interval (int):
            Seconds between job-status polls, and between
            submission attempts while the queue's ``max_job_submit`` is reached.
        target_error (float):
            Target statistical error (Ha).  Ignored when
            *num_mcmc_steps* is set.
        target_acceptance_ratio (float):
            Target MCMC acceptance ratio for the ``Dt="auto"`` calibration,
            which runs short MCMC jobs and fits ``Dt`` to this ratio.
            Used only when ``Dt="auto"``.  Default 0.5.
        num_mcmc_steps (int, optional):
            Fixed number of measurement steps per production run.  When
            set, the pilot run is skipped and ``target_error`` is ignored;
            each of the ``max_continuation`` production runs uses exactly
            this many steps.
        pilot_steps (int):
            Measurement steps for the pilot estimation run.  Ignored when
            *num_mcmc_steps* is set.
        pilot_queue_label (str, optional):
            Queue label for the pilot run.  Defaults to *queue_label*.
            Use a shorter/smaller queue for the pilot to save resources.
        max_continuation (int):
            Maximum number of production runs after the pilot.
        cleanup_patterns (list[str], optional):
            Glob patterns for files to delete after successful completion
            (e.g. ``["restart.h5", "hamiltonian_data_opt_step_*.h5"]``).
            Local files are always removed; remote files are removed only
            when the workflow targets a remote machine.  Default *None* (no cleanup).
        precision_mode (str):
            Precision mode written to the ``[precision]`` section
            (``mode``) of the generated TOML: ``"full"`` (all float64) or
            ``"mixed"`` (mixed precision).  Default ``"full"``.
        mpc (bool, optional):
            Enable the passive MPC (Model Periodic Coulomb) finite-size
            correction (``[coulomb] mpc``).  MPC is an energy-only
            observable: it does not enter the sampled Hamiltonian, ``e_L``,
            forces or parameter gradients; only the reported total energy
            is corrected.  ``True`` enables it, ``False`` disables it,
            *None* (default) omits the key so the jqmc default applies.
        mpc_cutoff (float, optional):
            Reciprocal-space kinetic-energy cutoff (Ha) for the MPC
            reciprocal-space sum (``[coulomb] mpc_cutoff``).  A convergence
            parameter.  *None* (default) omits the key so the driver
            default applies.

    Examples:
        Standalone launch (automatic mode)::

            wf = MCMC_Workflow(
                server_machine_name="cluster",
                target_error=0.0005,
                pilot_steps=200,
                number_of_walkers=8,
            )
            status, files, values = wf.launch()
            print(values["energy"], values["energy_error"])

        Fixed-step mode (no pilot, no target_error check)::

            wf = MCMC_Workflow(
                server_machine_name="cluster",
                num_mcmc_steps=5000,
                number_of_walkers=8,
                max_continuation=3,
            )
            status, files, values = wf.launch()

        As part of a :class:`Launcher` pipeline::

            enc = Container(
                label="mcmc",
                dirname="02_mcmc",
                input_files=[FileFrom("vmc-opt", ValueFrom("vmc-opt", "optimized_hamiltonian"))],
                rename_input_files=["hamiltonian_data.h5"],
                workflow=MCMC_Workflow(
                    server_machine_name="cluster",
                    target_error=0.001,
                ),
            )

    Output Values:
        energy (float):
            VMC energy (Ha).
        energy_error (float):
            Statistical error on ``energy`` (Ha).
        restart_chk (str):
            Basename of the restart checkpoint file.
        forces (object):
            Atomic forces (only when ``atomic_force=True``).
        num_mcmc_steps (int):
            Measurement steps per production run (fixed-step mode).
            In automatic mode this key is ``estimated_steps`` instead.
        estimated_steps (int):
            Estimated total measurement steps (automatic mode).

    Notes:
        * The pilot estimate is recomputed on every launch, including a
          re-entrance; it is not stored in ``workflow_state.toml``.  A pilot
          job already fetched in ``_pilot/`` is not submitted again.
        * Continuation runs restart from the most recent ``.h5``
          checkpoint file.

    See Also:
        VMC_Workflow : Wavefunction optimisation (job_type=vmc).
        LRDMC_Workflow : Diffusion Monte Carlo (job_type=lrdmc-bra / lrdmc-tau).
    """

    #: The target counts as met when ``energy_error <= TARGET_ERROR_TOLERANCE * target_error``.
    TARGET_ERROR_TOLERANCE = 1.05

    _tool_subcommand = "mcmc"
    _restart_chk_patterns = ("restart.h5", "mcmc.h5", "*.h5")

    def _estimator_options(self) -> tuple[tuple[str, int], ...]:
        """``jqmc-tool mcmc`` binning options (see :meth:`_EstimatorWorkflow._estimator_options`)."""
        return (
            ("-b", self.num_mcmc_bin_blocks),
            ("-w", self.num_mcmc_warmup_steps),
        )

    def __init__(
        self,
        server_machine_name: str = "localhost",
        hamiltonian_file: str = "hamiltonian_data.h5",
        queue_label: str = "default",
        jobname: str = "jqmc-mcmc",
        number_of_walkers: int = 4,
        max_time: int = 86400,
        num_mcmc_bin_blocks: int = 5,
        num_mcmc_warmup_steps: int = 0,
        # -- [mcmc] section parameters --
        Dt: float | str | None = None,
        epsilon_AS: float | None = None,
        num_mcmc_per_measurement: int | str | None = None,
        atomic_force: bool | None = None,
        compute_stress: bool | None = None,
        use_swct: bool | None = None,
        parameter_derivatives: bool | None = None,
        # -- [control] section parameters --
        mcmc_seed: int | None = None,
        verbosity: str | None = None,
        # -- workflow parameters --
        poll_interval: int = 60,
        target_error: float = 0.001,
        target_acceptance_ratio: float = 0.5,
        num_mcmc_steps: int | None = None,
        pilot_steps: int = 100,
        pilot_queue_label: str | None = None,
        max_continuation: int = 1,
        cleanup_patterns: list | None = None,
        # -- [precision] section --
        precision_mode: str = "full",
        # -- [coulomb] section --
        # MPC (Model Periodic Coulomb) finite-size correction. Under the current
        # design MPC is PASSIVE (``physical = no``): it is an energy-only
        # observable. It does NOT enter the Hamiltonian, the branching weight,
        # ``e_L``, ``aF`` or ``gF`` -- forces and parameter gradients stay on the
        # Ewald channel. Only the REPORTED total energy is corrected
        # (``E_MPC = E_Ewald + dE_mpc``).
        #
        # ``mpc``: True enables the correction, False explicitly disables it,
        # None omits the key (and, with ``mpc_cutoff`` also None, the whole
        # ``[coulomb]`` section) from the generated TOML -- the jqmc default.
        mpc: bool | None = None,
        # ``mpc_cutoff``: reciprocal-space kinetic-energy cutoff in HARTREE for
        # the MPC reciprocal-space sum; default 30.0 (matching CASINO's
        # ``mpc_cutoff`` and QMCPACK's ``cutoff``). This is a CONVERGENCE
        # parameter, not a physical one: DOUBLE it until the correction stops
        # changing. None omits the key from the TOML (driver default).
        mpc_cutoff: float | None = None,
    ):
        super().__init__(cleanup_patterns=cleanup_patterns)
        self.server_machine_name = server_machine_name
        self.hamiltonian_file = hamiltonian_file
        self.queue_label = queue_label
        self.jobname = jobname
        self.number_of_walkers = number_of_walkers
        self.max_time = max_time
        self.num_mcmc_bin_blocks = num_mcmc_bin_blocks
        self.num_mcmc_warmup_steps = num_mcmc_warmup_steps
        # [mcmc] section
        self.Dt = Dt
        self.epsilon_AS = epsilon_AS
        self.num_mcmc_per_measurement = num_mcmc_per_measurement
        # 'auto' resolves to 4 * total electrons, read once
        # from the input h5 and cached so every continuation TOML writes the same
        # concrete int (which must match the checkpoint's frozen value).
        self._resolved_num_mcmc_per_measurement = None
        self.atomic_force = atomic_force
        self.compute_stress = compute_stress
        self.use_swct = use_swct
        self.parameter_derivatives = parameter_derivatives
        # [control] section
        self.mcmc_seed = mcmc_seed
        self.verbosity = verbosity
        reject_per_rank_verbosity(verbosity)
        # workflow
        self.poll_interval = poll_interval
        self.target_error = target_error
        # Dt='auto' calibrates to this acceptance (pilot_a).
        self.target_acceptance_ratio = target_acceptance_ratio
        self.num_mcmc_steps = num_mcmc_steps
        self.pilot_steps = pilot_steps
        self.pilot_queue_label = pilot_queue_label or queue_label
        # The pilot of the current launch (set by the pilot estimate).
        self._pilot_run = None
        self.max_continuation = max_continuation
        # [precision] section
        self.precision_mode = precision_mode
        # [coulomb] section (passive MPC energy-only observable)
        self.mpc = mpc
        self.mpc_cutoff = mpc_cutoff

    # -- Input generation ------------------------------------------

    def _resolve_num_mcmc_per_measurement(self, input_file):
        """Expand ``num_mcmc_per_measurement='auto'`` -> 4 * total electrons.

        'auto' is read once from the input Hamiltonian h5
        (staged next to the generated TOML) and cached, so every continuation
        writes the same concrete int -- matching the checkpoint's frozen value.
        A concrete int, or ``None`` (-> misc default 40 via
        ``resolve_with_defaults``), passes through unchanged. Policy stays in the
        workflow; the driver only ever sees an integer.
        """
        from ._auto_params import resolve_workflow_num_mcmc_per_measurement

        resolved, self._resolved_num_mcmc_per_measurement = resolve_workflow_num_mcmc_per_measurement(
            self.num_mcmc_per_measurement,
            self._resolved_num_mcmc_per_measurement,
            self.hamiltonian_file,
            input_file,
        )
        return resolved

    def _generate_input(
        self,
        num_steps,
        input_file,
        restart=False,
        restart_chk=None,
        dt_override=None,
    ):
        """Generate MCMC TOML input file.

        ``dt_override`` forces a specific ``Dt`` for a
        pilot_a calibration run, bypassing ``self.Dt`` (which is still ``'auto'``
        during calibration).
        """
        control_ov = resolve_with_defaults(
            "control",
            {
                "number_of_walkers": self.number_of_walkers,
                "max_time": self.max_time,
                "hamiltonian_h5": self.hamiltonian_file,
                "restart": restart,
                "mcmc_seed": self.mcmc_seed,
                "verbosity": self.verbosity,
            },
        )
        if restart and restart_chk:
            control_ov["restart_chk"] = restart_chk
        mcmc_ov = resolve_with_defaults(
            "mcmc",
            {
                "num_mcmc_steps": num_steps,
                "Dt": dt_override if dt_override is not None else self.Dt,
                "epsilon_AS": self.epsilon_AS,
                "num_mcmc_per_measurement": self._resolve_num_mcmc_per_measurement(input_file),
                "num_mcmc_warmup_steps": self.num_mcmc_warmup_steps,
                "num_mcmc_bin_blocks": self.num_mcmc_bin_blocks,
                "atomic_force": self.atomic_force,
                "compute_stress": self.compute_stress,
                "use_swct": self.use_swct,
                "parameter_derivatives": self.parameter_derivatives,
            },
        )
        overrides = {
            "control": control_ov,
            "mcmc": mcmc_ov,
        }
        # Add [precision] section
        overrides["precision"] = {"mode": self.precision_mode}
        # Add [coulomb] keys only when explicitly set; a None value omits that
        # key (and, when both are None, the whole section) -- bit-identical to
        # a TOML with no MPC at all. MPC is energy-only (``physical = no``):
        # nothing here changes e_L, the branching weight, aF or gF.
        coulomb_ov = {}
        if self.mpc is not None:
            coulomb_ov["mpc"] = bool(self.mpc)
        if self.mpc_cutoff is not None:
            coulomb_ov["mpc_cutoff"] = float(self.mpc_cutoff)
        if coulomb_ov:
            overrides["coulomb"] = coulomb_ov
        generate_input_toml(
            job_type="mcmc",
            overrides=overrides,
            filename=input_file,
        )

    # -- Submit / poll / fetch -------------------------------------
    # _submit_and_wait() and _make_job() are inherited from Workflow.

    def _get_command(self, input_file: str) -> str:
        """MCMC reads a TOML; the script line is ``mpirun -np N jqmc <input>``."""
        return f"jqmc {input_file}"

    # -- configure / run ------------------------------------------

    def configure(self) -> dict:
        """Validate parameters and return configuration summary."""
        mode = "fixed" if self.num_mcmc_steps is not None else "auto"
        return {
            "jobname": self.jobname,
            "target_error": self.target_error,
            "mode": mode,
            "hamiltonian_file": self.hamiltonian_file,
            "server_machine": self.server_machine_name,
            "number_of_walkers": self.number_of_walkers,
            "max_time": self.max_time,
            "pilot_steps": self.pilot_steps,
            "max_continuation": self.max_continuation,
        }

    def can_resume_after_completed(self, proj_dir: str) -> bool:
        """Return True when a re-launch could still reduce ``energy_error`` toward target.

        A prior ``"completed"`` state may have been written by
        :meth:`_launch_auto` after exhausting ``max_continuation`` without
        meeting ``target_error``.  When the user raises ``max_continuation``
        (or tightens ``target_error``) and relaunches, the recorded
        ``[result].energy_error`` will still exceed ``target_error * TARGET_ERROR_TOLERANCE``
        and this method returns True so ``Container`` bypasses its
        short-circuit and re-enters the production loop.

        Fixed-step mode (``num_mcmc_steps`` set) has no convergence
        criterion and is never resumed automatically.
        """
        if self.target_error is None or self.num_mcmc_steps is not None:
            return False
        result = read_state(proj_dir).get("result", {})
        err = result.get("energy_error")
        if err is None:
            return False
        return err > self.target_error * self.TARGET_ERROR_TOLERANCE

    async def run(self) -> tuple:
        """Run the MCMC workflow.

        **Fixed-step mode** (``num_mcmc_steps`` is set):
        The pilot run is skipped.  Each production run uses exactly
        ``num_mcmc_steps`` steps and all ``max_continuation`` runs
        are executed unconditionally.

        **Automatic mode** (``num_mcmc_steps`` is *None*, default):

        1. Pilot run in ``_pilot/`` subdirectory estimates required steps
           (the estimate is recomputed on every launch).  May use a
           different queue from production (``pilot_queue_label``).
        2. Production runs (``_1``, ``_2``, ...) start from scratch and
           accumulate statistics until ``target_error`` is achieved or
           ``max_continuation`` is reached.
        """
        self._ensure_project_dir()
        _wd = self.project_dir

        # Reconcile any orphaned "submitted"/"completed" job records whose
        # jqmc_output.jsonl run already landed locally with an end record
        # (e.g. workflow killed between job completion and fetch-finalize).
        # Walks the pilot subdirectory (``_pilot/``) too, since it carries
        # its own state file.  Without this, Phase A would break out at
        # the orphan record and the safety-net energy computation would
        # read a stale earlier step.
        n_reconciled = reconcile_fetched_jobs_recursive(_wd)
        if n_reconciled:
            logger.info(f"  Reconciled {n_reconciled} job record(s) to 'fetched' from existing output.")

        # A fetched continuation may have failed before replacing its predecessor's
        # checkpoint. Validate its output before trusting cached convergence or
        # Phase B statistics and before calibration or another production job.
        vstatus, vmsg = validate_completion(_wd)
        if vstatus == CompletionStatus.FAILED:
            logger.error(vmsg)
            self.output_values["error"] = vmsg
            self.status = WorkflowStatus.FAILED
            return self.status, self.output_files, self.output_values

        # -- Dt calibration (pilot_a) ------------------------------
        # Resolve Dt='auto' to the step size hitting
        # target_acceptance_ratio BEFORE either mode, mirroring LRDMC's pilot_a
        # preceding pilot_b. self.Dt becomes a concrete float afterwards, so the
        # step-estimation pilot / production see the tuned value.
        if self.Dt == "auto":
            await self._run_dt_calibration(_wd)

        # -- Fixed-step mode ---------------------------------------
        if self.num_mcmc_steps is not None:
            return await self._launch_fixed_steps(_wd)

        # -- Automatic mode (pilot + target_error) -----------------
        return await self._launch_auto(_wd)

    async def _run_dt_calibration(self, _wd):
        """pilot_a: calibrate ``Dt='auto'`` to ``target_acceptance_ratio``.

        Delegates to the shared MCMC-sampling calibration; for MCMC the
        calibration input is this workflow's own (MCMC) input at the trial Dt.
        """
        from ._auto_params import run_dt_calibration

        def _gen(sub_dir, inp_f, dt_v):
            self._generate_input(self.pilot_steps, os.path.join(sub_dir, inp_f), dt_override=dt_v)

        self.Dt = await run_dt_calibration(
            self,
            _wd,
            self.hamiltonian_file,
            self.pilot_steps,
            self.pilot_queue_label,
            self.target_acceptance_ratio,
            _gen,
        )

    async def _launch_fixed_steps(self, _wd):
        """Fixed-step production: skip pilot, ignore target_error."""
        estimated_steps = self.num_mcmc_steps
        logger.info("")
        logger.info("-- MCMC Fixed-step mode " + "-" * 26)
        logger.info(f"  num_mcmc_steps    = {estimated_steps}\n  max_continuation  = {self.max_continuation}")

        last_run = 0
        step_files = {}  # {step: (input, output, run_id)}
        for i in range(1, self.max_continuation + 1):
            recorded = get_job_by_step(_wd, i)
            status = recorded.get("status")
            already_fetched = status == "fetched"
            if status == "fetched":
                input_i = recorded["input_file"]
                output_i = recorded["output_file"]
                run_id_i = recorded.get("run_id", "")
                logger.info(f"  step {i}: already fetched. Validating before continuation.")
            elif status in ("submitted", "completed"):
                input_i = recorded["input_file"]
                output_i = recorded["output_file"]
                run_id_i = recorded.get("run_id", "")
                logger.info(f"  step {i}: already {status}. Resuming...")
            else:
                run_id_i = self._new_run_id()
                input_i = self._input_filename(i, run_id_i)
                output_i = self._output_filename(i, run_id_i)
                if i == 1:
                    self._generate_input(estimated_steps, os.path.join(_wd, input_i))
                else:
                    restart_chk = self._find_restart_chk(_wd)
                    if restart_chk is None:
                        raise RuntimeError(f"No restart checkpoint found for continuation run {i}. Expected .h5 file in {_wd}")
                    self._generate_input(
                        estimated_steps,
                        os.path.join(_wd, input_i),
                        restart=True,
                        restart_chk=restart_chk,
                    )
                logger.info("")
                logger.info(f"-- MCMC Production run {i}/{self.max_continuation} " + "-" * 10)
                logger.info(f"  {input_i}: {estimated_steps} steps")

            if not already_fetched:
                restart_chk = self._find_restart_chk(_wd) if i > 1 else None
                if i > 1 and restart_chk is None:
                    raise RuntimeError(f"No restart checkpoint found for continuation run {i}. Expected .h5 file in {_wd}")
                extra_from = [restart_chk] if restart_chk else []

                await self._submit_and_wait(
                    input_i,
                    output_i,
                    work_dir=_wd,
                    extra_from_objects=extra_from,
                    step=i,
                    run_id=run_id_i,
                )
            step_files[i] = (input_i, output_i, run_id_i)
            last_run = i

            # Post-process energy (informational only, no convergence check)
            self.output_values.pop("energy", None)
            self.output_values.pop("energy_error", None)
            restart_chk = self._find_restart_chk(_wd)
            if restart_chk:
                energy, error, dE_mpc, dE_mpc_error = self._compute_energy(restart_chk, work_dir=_wd, with_mpc=True)
                if energy is not None:
                    self.output_values["energy"] = energy
                    self.output_values["energy_error"] = error
                    self.output_values["restart_chk"] = restart_chk
                    logger.info(f"  MCMC energy: {energy} +- {error} Ha")
                    self._record_mpc_correction(dE_mpc, dE_mpc_error)
                    if dE_mpc is not None:
                        logger.info(f"  MPC correction: dE_MPC = {dE_mpc} +- {dE_mpc_error} Ha")
                    self._update_force_and_stress(restart_chk, work_dir=_wd, input_file=input_i)

            # -- Abnormal-termination guard (single source of truth) --
            # Fixed-step mode has no convergence criterion, so only the
            # run-ended / non-finite-energy / missing-energy checks are
            # active here.
            vstatus, vmsg = validate_completion(_wd, self.output_values, require_energy=True)
            if vstatus == CompletionStatus.FAILED:
                logger.error(vmsg)
                self.output_values["error"] = vmsg
                self.status = WorkflowStatus.FAILED
                break

        # -- Final energy computation -----------------------------
        last_input = step_files[last_run][0] if last_run in step_files else None
        restart_chk = self._find_restart_chk(_wd)
        if restart_chk:
            energy, error, dE_mpc, dE_mpc_error = self._compute_energy(restart_chk, work_dir=_wd, with_mpc=True)
            if energy is not None:
                self.output_values["energy"] = energy
                self.output_values["energy_error"] = error
                self.output_values["restart_chk"] = restart_chk
                self._record_mpc_correction(dE_mpc, dE_mpc_error)
                self._update_force_and_stress(restart_chk, work_dir=_wd, input_file=last_input)

        # -- Collect outputs ---------------------------------------
        chk_files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.h5")))
        output_logs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.out")))
        self.output_files = chk_files + output_logs
        self.output_values["num_mcmc_steps"] = estimated_steps

        if self.status != WorkflowStatus.FAILED:
            self.status = WorkflowStatus.COMPLETED
        return self.status, self.output_files, self.output_values

    async def _estimate_steps_from_pilot(self, _wd) -> int:
        """Run the pilot in ``_pilot/`` and return the estimated production steps.

        Called on every launch: the estimate is computed with the current
        ``target_error``, warm-up, bin blocks, production queue and walkers, and is
        not stored for a later launch.  A pilot job an earlier launch submitted is
        not submitted again; its checkpoint is evaluated again, and its own walkers
        per process and MPI process count are used, not the current ``pilot_steps``
        or ``pilot_queue_label`` (:meth:`Workflow._run_pilot`).  The pilot
        measurement steps are those of its checkpoint (step counter minus warm-up,
        :meth:`_checkpoint_measurement_steps`), also when it stopped at
        ``max_time`` before its planned steps.
        """
        # -- Run pilot in a subdirectory -----------------------
        pilot_dir = os.path.join(_wd, "_pilot")
        os.makedirs(pilot_dir, exist_ok=True)

        # Symlink hamiltonian file into pilot dir
        h5_src = os.path.join(_wd, self.hamiltonian_file)
        h5_dst = os.path.join(pilot_dir, self.hamiltonian_file)
        if os.path.isfile(h5_src) and not os.path.exists(h5_dst):
            try:
                os.symlink(h5_src, h5_dst)
            except OSError:
                # Filesystems without symlink support (EOPNOTSUPP): copy.
                shutil.copy(h5_src, h5_dst)

        logger.info("")
        logger.info("-- MCMC pilot estimation " + "-" * 26)
        pilot = await self._run_pilot(
            pilot_dir,
            "mcmc",
            lambda path: self._generate_input(self.pilot_steps, path),
            lambda _parameters: self._checkpoint_measurement_steps(pilot_dir),
        )
        self._pilot_run = pilot

        restart_chk = self._find_restart_chk(pilot_dir)
        if not restart_chk:
            raise RuntimeError("No checkpoint found after pilot run. Cannot estimate required steps.")

        _, pilot_error = self._compute_energy(restart_chk, work_dir=pilot_dir)
        if pilot_error is None:
            raise RuntimeError("Could not parse energy error from pilot run.")

        # Walker ratio: the pilot's own walker population over the production one
        prod_mpi = get_num_mpi(load_queue_data(self.server_machine_name, self.queue_label))
        prod_walkers = resolve_with_defaults("control", {"number_of_walkers": self.number_of_walkers})["number_of_walkers"]
        walker_ratio = (pilot.num_mpi * pilot.num_walkers) / (prod_mpi * prod_walkers)

        estimated_steps = estimate_required_steps(
            pilot.measurement_steps,
            pilot_error,
            self.target_error,
            walker_ratio=walker_ratio,
            min_steps=self.num_mcmc_bin_blocks,
        )
        # Add warmup back: production also discards warmup steps
        estimated_steps += self.num_mcmc_warmup_steps

        # Time estimate: only Net time scales with step count
        pilot_wall_sec = pilot.wall_sec
        # Steps the pilot completed (its checkpoint counter), which its net time covers
        pilot_completed_steps = pilot.measurement_steps + self.num_mcmc_warmup_steps
        step_ratio = estimated_steps / pilot_completed_steps
        net_pilot_sec = net_time_sec(job_run(pilot_dir, pilot.input_file))
        if net_pilot_sec is not None and net_pilot_sec > 0:
            overhead_sec = pilot_wall_sec - net_pilot_sec
            est_prod_sec = overhead_sec + net_pilot_sec * step_ratio
        else:
            est_prod_sec = pilot_wall_sec * step_ratio
        logger.info("")
        logger.info("-- MCMC Step Estimation Summary " + "-" * 18)
        logger.info(
            f"  pilot input       = {pilot.input_file}\n"
            f"  pilot steps       = {pilot.num_steps}\n"
            f"  completed steps   = {pilot_completed_steps}\n"
            f"  measurement steps = {pilot.measurement_steps}\n"
            f"  warmup steps      = {self.num_mcmc_warmup_steps}\n"
            f"  pilot error       = {pilot_error:.6g} Ha\n"
            f"  target error      = {self.target_error:.6g} Ha\n"
            f"  pilot walkers     = {pilot.num_walkers} x {pilot.num_mpi} MPI procs\n"
            f"  prod. walkers     = {prod_walkers} x {prod_mpi} MPI procs\n"
            f"  walker ratio      = {walker_ratio:.4g}\n"
            f"  estimated steps   = {estimated_steps}\n"
            f"  pilot wall time   = {_format_duration(pilot_wall_sec)}\n"
            f"  pilot net time    = "
            f"{_format_duration(net_pilot_sec) if net_pilot_sec else 'N/A'}\n"
            f"  est. prod. time   = {_format_duration(est_prod_sec)}"
        )
        logger.info("-" * 50)

        return estimated_steps

    async def _launch_auto(self, _wd):
        """Automatic mode: pilot + target_error convergence."""
        # -- Pilot estimation (on every launch) --------------------
        estimated_steps = await self._estimate_steps_from_pilot(_wd)

        # -- Production runs ---------------------------------------
        # Three phases:
        #   A. Scan existing runs -> find resume point
        #   B. Re-estimate from accumulated data (if resuming)
        #   C. Production loop for remaining runs
        #
        # Checkpoint preserves all accumulated statistics across
        # production restarts.  accumulated_measurement tracks
        # total measurement steps (excluding warmup); it is read
        # from the checkpoint's mcmc_counter on every resume.

        warmup = self.num_mcmc_warmup_steps
        step_files = {}  # {step: (input, output, run_id)}
        last_run = 0
        first_new_run = self.max_continuation + 1  # assume all done

        # -- Phase A: scan existing runs --
        for i in range(1, self.max_continuation + 1):
            recorded = get_job_by_step(_wd, i)
            status = recorded.get("status")
            if status == "fetched":
                step_files[i] = (recorded["input_file"], recorded["output_file"], recorded.get("run_id", ""))
                logger.info(f"  step {i}: already fetched. Skipping.")
                last_run = i
            else:
                first_new_run = i
                break

        # -- Phase B: re-estimate from accumulated data --
        accumulated_measurement = 0  # measurement steps only (excl. warmup)
        if first_new_run > 1:
            _re_chk = self._find_restart_chk(_wd)
            if _re_chk is None:
                raise RuntimeError(
                    f"Re-estimating from earlier runs: {first_new_run - 1} prior run(s) marked fetched but no restart checkpoint found in {_wd}."
                )
            # mcmc_counter in restart.h5 is the only trustworthy source
            # for accumulated samples (planned step counts over-count
            # when prior runs were cut short by max_time).
            actual = read_accumulated_measurement_steps(
                os.path.join(_wd, _re_chk),
                warmup=warmup,
            )
            if actual is None:
                raise RuntimeError(f"Re-estimating from earlier runs: cannot read mcmc_counter from {_re_chk} in {_wd}.")
            accumulated_measurement = actual

            _re_energy, _re_error, _re_dE_mpc, _re_dE_mpc_error = self._compute_energy(_re_chk, work_dir=_wd, with_mpc=True)
            if _re_energy is None or _re_error is None:
                raise RuntimeError(
                    f"Re-estimating from earlier runs: compute-energy failed for {_re_chk} in {_wd}. Cannot decide whether to resume or stop."
                )
            if _re_error <= self.target_error * self.TARGET_ERROR_TOLERANCE:
                logger.info(
                    f"  Target already met after prior runs: {_re_error:.6g} <= {self.target_error * self.TARGET_ERROR_TOLERANCE:.6g} Ha"
                )
                self.output_values.update(
                    energy=_re_energy,
                    energy_error=_re_error,
                    restart_chk=_re_chk,
                )
                self._record_mpc_correction(_re_dE_mpc, _re_dE_mpc_error)
                if self.atomic_force:
                    forces = self._compute_force(_re_chk, work_dir=_wd)
                    if forces is not None:
                        self.output_values["forces"] = forces
                if self.compute_stress:
                    stress, pressure = self._compute_stress(work_dir=_wd)
                    if stress is not None:
                        self.output_values["stress"] = stress
                    if pressure is not None:
                        self.output_values["pressure"] = pressure
                first_new_run = self.max_continuation + 1  # skip loop
            else:
                _additional = estimate_additional_steps(
                    accumulated_measurement,
                    _re_error,
                    self.target_error,
                )
                estimated_steps = _additional + warmup
                logger.info(
                    f"  Resuming after {first_new_run - 1} prior run(s): "
                    f"error={_re_error:.6g} Ha > target "
                    f"{self.target_error:.6g} Ha -> "
                    f"{estimated_steps} steps "
                    f"(measurement: {_additional}, warmup: {warmup}, "
                    f"accumulated measurement: {accumulated_measurement})"
                )

        # -- Phase C: production loop --
        _prev_run_steps = None
        for i in range(first_new_run, self.max_continuation + 1):
            recorded = get_job_by_step(_wd, i)
            status = recorded.get("status")

            if status in ("submitted", "completed"):
                input_i = recorded["input_file"]
                output_i = recorded["output_file"]
                run_id_i = recorded.get("run_id", "")
                logger.info(f"  step {i}: already {status}. Resuming...")
            else:
                run_id_i = self._new_run_id()
                input_i = self._input_filename(i, run_id_i)
                output_i = self._output_filename(i, run_id_i)
                # First-ever production run starts fresh; all others restart
                if i == 1 and first_new_run == 1:
                    self._generate_input(estimated_steps, os.path.join(_wd, input_i))
                else:
                    restart_chk = self._find_restart_chk(_wd)
                    if restart_chk is None:
                        raise RuntimeError(f"No restart checkpoint found for run {i}. Expected .h5 file in {_wd}")
                    self._generate_input(
                        estimated_steps,
                        os.path.join(_wd, input_i),
                        restart=True,
                        restart_chk=restart_chk,
                    )
                logger.info("")
                logger.info(f"-- MCMC production run {i}/{self.max_continuation} " + "-" * 15)
                logger.info(f"  {input_i}: {estimated_steps} steps")

            need_restart = i > 1 or first_new_run > 1
            restart_chk = self._find_restart_chk(_wd) if need_restart else None
            if need_restart and restart_chk is None:
                raise RuntimeError(f"No restart checkpoint found for run {i}. Expected .h5 file in {_wd}")
            extra_from = [restart_chk] if restart_chk else []

            # Estimate run time from the latest available output
            _ref_net = None
            for _j in range(i - 1, 0, -1):
                if _j not in step_files:
                    continue
                _ref_net = net_time_sec(job_run(_wd, step_files[_j][0]))
                if _ref_net and _ref_net > 0:
                    _ref_steps = _prev_run_steps if _prev_run_steps else estimated_steps
                    _est_sec = _ref_net * (estimated_steps / _ref_steps) if _ref_steps > 0 else _ref_net
                    logger.info(f"  est. Net run time (w/o JAX compilation) = {_format_duration(_est_sec)}")
                    break
            else:
                _pilot = self._pilot_run
                _ref_net = net_time_sec(job_run(os.path.join(_wd, "_pilot"), _pilot.input_file)) if _pilot else None
                if _ref_net and _ref_net > 0:
                    _p_steps = _pilot.measurement_steps + self.num_mcmc_warmup_steps
                    if _p_steps > 0:
                        logger.info(
                            f"  est. Net run time (w/o JAX compilation) = {_format_duration(_ref_net * estimated_steps / _p_steps)}"
                        )

            await self._submit_and_wait(
                input_i,
                output_i,
                work_dir=_wd,
                extra_from_objects=extra_from,
                step=i,
                run_id=run_id_i,
            )
            step_files[i] = (input_i, output_i, run_id_i)
            _prev_run_steps = estimated_steps
            last_run = i

            # -- Side-effects: compute energy from checkpoint (if any) --
            restart_chk = self._find_restart_chk(_wd)
            if restart_chk is None:
                raise RuntimeError(f"Production loop: run {i} completed but no restart checkpoint found in {_wd}.")
            # mcmc_counter in restart.h5 is the only trustworthy source for
            # accumulated samples (planned step counts over-count when the
            # run was cut short by max_time).
            actual = read_accumulated_measurement_steps(
                os.path.join(_wd, restart_chk),
                warmup=warmup,
            )
            if actual is None:
                raise RuntimeError(f"Production loop: cannot read mcmc_counter from {restart_chk} in {_wd}.")
            accumulated_measurement = actual
            energy, error, dE_mpc, dE_mpc_error = self._compute_energy(restart_chk, work_dir=_wd, with_mpc=True)
            if energy is not None:
                self.output_values["energy"] = energy
                self.output_values["energy_error"] = error
                self.output_values["restart_chk"] = restart_chk
                logger.info(f"  MCMC energy: {energy} +- {error} Ha")
                self._record_mpc_correction(dE_mpc, dE_mpc_error)
                if dE_mpc is not None:
                    logger.info(f"  MPC correction: dE_MPC = {dE_mpc} +- {dE_mpc_error} Ha")
                self._update_force_and_stress(restart_chk, work_dir=_wd, input_file=input_i)

            # -- Termination decision -- single source of truth --
            vstatus, vmsg = validate_completion(
                _wd,
                self.output_values,
                target_error=self.target_error,
                target_tol=self.TARGET_ERROR_TOLERANCE,
            )
            if vstatus == CompletionStatus.FAILED:
                logger.error(vmsg)
                self.output_values["error"] = vmsg
                self.status = WorkflowStatus.FAILED
                break
            if vstatus == CompletionStatus.OK:
                logger.info(f"  Target error achieved: {vmsg} (run {i}/{self.max_continuation})")
                break
            # INCOMPLETE -- prepare next iteration if we have an error estimate
            if energy is not None:
                if i < self.max_continuation:
                    old_steps = estimated_steps
                    _additional = estimate_additional_steps(
                        accumulated_measurement,
                        error,
                        self.target_error,
                    )
                    estimated_steps = _additional + warmup
                    logger.info(
                        f"  Re-estimated: {old_steps} -> {estimated_steps} steps "
                        f"(measurement: {_additional}, warmup: {warmup}, "
                        f"accumulated measurement: {accumulated_measurement})"
                    )
                else:
                    logger.warning(
                        f"Error {error:.6g} > target "
                        f"{self.target_error:.6g} Ha -- "
                        f"max_continuation ({self.max_continuation}) reached"
                    )

        # -- Final energy computation (safety net) -----------------
        last_input = step_files[last_run][0] if last_run in step_files else None
        restart_chk = self._find_restart_chk(_wd)
        if restart_chk:
            energy, error, dE_mpc, dE_mpc_error = self._compute_energy(restart_chk, work_dir=_wd, with_mpc=True)
            if energy is not None:
                self.output_values["energy"] = energy
                self.output_values["energy_error"] = error
                self.output_values["restart_chk"] = restart_chk
                self._record_mpc_correction(dE_mpc, dE_mpc_error)
                self._update_force_and_stress(restart_chk, work_dir=_wd, input_file=last_input)

        # -- Collect outputs ---------------------------------------
        chk_files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.h5")))
        output_logs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.out")))
        self.output_files = chk_files + output_logs
        self.output_values["estimated_steps"] = estimated_steps

        if self.status != WorkflowStatus.FAILED:
            self.status = WorkflowStatus.COMPLETED
        return self.status, self.output_files, self.output_values
