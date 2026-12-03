"""LRDMC_Workflow -- Lattice-Regularized Diffusion Monte Carlo run.

Generates an LRDMC input TOML, submits ``jqmc`` (job_type=lrdmc-bra or
job_type=lrdmc-tau) on a remote/local machine, monitors until completion,
fetches the checkpoint, and post-processes with
``jqmc-tool lrdmc compute-energy``.

Two operating modes are available:

* **GFMC_n mode** (``job_type=lrdmc-bra``) -- activated when
  *target_survived_walkers_ratio* or *num_projection_per_measurement* is set.
  Uses discrete projections per measurement.
* **GFMC_t mode** (``job_type=lrdmc-tau``) -- activated when
  *time_projection_tau* is used (default).  Uses a continuous imaginary
  time step between projections.  No calibration pilot is needed.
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

import asyncio
import glob
import os
import math
import shutil
import subprocess  # noqa: F401 (tests patch subprocess.run via this module; jqmc-tool runs in _EstimatorWorkflow)
import time
import h5py

from logging import getLogger

from jqmc._setting import gfmc_analysis_input_problem

from ._error_estimator import (
    _format_duration,
    estimate_additional_steps,
    estimate_required_steps,
    read_accumulated_measurement_steps,
)
from ._input_generator import generate_input_toml, resolve_with_defaults
from ._job import get_num_mpi, load_queue_data
from .output_parser import finished_runs, job_run, net_time_sec, parse_lrdmc_output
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


# -- HDF5 electron count ------------------------------------------


def get_num_electrons(hamiltonian_file: str) -> int:
    """Read the total number of electrons from a hamiltonian HDF5 file.

    Args:
        hamiltonian_file (str):
            Path to ``hamiltonian_data.h5``.

    Returns:
        int:
            Total electron count ``num_electron_up + num_electron_dn``.

    Raises:
        RuntimeError:
            If the electron counts cannot be found in the file.
    """
    try:
        with h5py.File(hamiltonian_file, "r") as f:
            geminal = f["wavefunction_data/geminal_data"]
            n_up = int(geminal.attrs["num_electron_up"])
            n_dn = int(geminal.attrs["num_electron_dn"])
        return n_up + n_dn
    except Exception as e:
        raise RuntimeError(f"Cannot read electron counts from {hamiltonian_file}: {e}") from e


# -- Linear fitting -----------------------------------------------


def fit_num_projection_per_measurement(
    x_values: list[int],
    y_values: list[float],
    target_ratio: float,
) -> int:
    r"""Determine the optimal ``num_projection_per_measurement`` by linear fit.

    Given two or more data points
    ``(num_projection_per_measurement, survived_walkers_ratio)`` the function
    fits a linear model :math:`f(x) = a x + b` via least squares and
    solves for the *x* at which :math:`f(x) = \text{target\_ratio}`.

    Args:
        x_values (list[int]):
            ``num_projection_per_measurement`` values used in calibration runs.
        y_values (list[float]):
            Corresponding survived-walkers ratios (fractions, 0.0-1.0).
        target_ratio (float):
            Target survived-walkers ratio (e.g. 0.97).

    Returns:
        int:
            Optimal ``num_projection_per_measurement`` (rounded up to the nearest
            even integer, minimum 2).

    Raises:
        RuntimeError:
            If the linear fit cannot determine a positive root.
    """
    if len(x_values) < 2 or len(y_values) < 2:
        raise ValueError(f"Need at least 2 data points, got {len(x_values)}")

    # -- Fit linear y = a*x + b via least-squares (no numpy) -----
    n = len(x_values)
    sx = sum(x_values)
    sx2 = sum(xi**2 for xi in x_values)
    sy = sum(y_values)
    sxy = sum(xi * yi for xi, yi in zip(x_values, y_values))

    denom = n * sx2 - sx * sx
    if abs(denom) < 1e-30:
        raise RuntimeError("Degenerate fit: all x values are identical.")

    a = (n * sxy - sx * sy) / denom
    b = (sy * sx2 - sx * sxy) / denom

    logger.info(f"Linear fit: f(x) = {a:.6g}*x + {b:.6g}")
    for xi, yi in zip(x_values, y_values):
        fitted = a * xi + b
        logger.info(f"  nmpm={xi:>6d}: measured={yi:.4f}, fitted={fitted:.4f}")

    # Solve a*x + b = target_ratio  =>  x = (target_ratio - b) / a
    if abs(a) < 1e-15:
        raise RuntimeError(f"Linear fit slope is ~0 (a={a:.6g}). Cannot solve for target_ratio={target_ratio:.4f}.")

    x_opt = (target_ratio - b) / a
    if x_opt <= 0:
        raise RuntimeError(
            f"Linear fit gives non-positive root x={x_opt:.2f} "
            f"for target_ratio={target_ratio:.4f}. "
            f"Coefficients: a={a:.6g}, b={b:.6g}"
        )

    # Round up to nearest even integer, minimum 2
    result = max(2, int(math.ceil(x_opt)))
    if result % 2 != 0:
        result += 1

    logger.info(f"Optimal num_projection_per_measurement for target ratio {target_ratio:.4f}: raw={x_opt:.2f} -> {result}")
    return result


class LRDMC_Workflow(_EstimatorWorkflow):
    r"""Single LRDMC (Lattice-Regularized Diffusion Monte Carlo) run.

    Generates a ``job_type=lrdmc-bra`` (GFMC_n) or ``job_type=lrdmc-tau``
    (GFMC_t) input TOML at a fixed lattice spacing ``alat``, submits
    ``jqmc``, monitors until completion, fetches the checkpoint, and
    post-processes with ``jqmc-tool lrdmc compute-energy`` to extract
    the DMC energy +/- error.

    **Mode selection** (mutually exclusive):

    * **GFMC_t** (default) -- set *time_projection_tau* (default 0.10).
      Uses continuous imaginary-time projection.  Only the error-bar
      pilot is run (no calibration phase).
    * **GFMC_n** -- set *target_survived_walkers_ratio* or
      *num_projection_per_measurement*.  Uses discrete GFMC projections.
      When *target_survived_walkers_ratio* is set (and
      *num_projection_per_measurement* is *None*), an automatic calibration
      pilot determines the optimal *num_projection_per_measurement*.

    The workflow supports two operating modes:

    **Automatic mode** (default, ``num_gfmc_projections=None``):

    1. **Pilot run** (``_0``) -- A short run with ``pilot_steps``
       measurement steps.  The resulting error estimates the steps
       required for ``target_error`` via $\sigma \propto 1/\sqrt{N}$.
       In GFMC_n mode with calibration, three additional short runs
       precede this to determine *num_projection_per_measurement*.
    2. **Production runs** (``_1``, ``_2``, ...) -- Continuation runs
       with the estimated step count.  The loop terminates when the
       error is <= ``target_error`` or ``max_continuation`` is reached.
       The target counts as met when the error is within 20 % of
       ``target_error`` (``error <= 1.20 * target_error``).

    **Fixed-step mode** (``num_gfmc_projections`` is set):

    The error-bar pilot (``_pilot_b``) is skipped and ``target_error``
    is ignored.  If calibration is needed (GFMC_n mode with
    ``target_survived_walkers_ratio``), ``_pilot_a`` still runs.
    Each production run uses exactly ``num_gfmc_projections``
    measurement steps, and ``max_continuation`` runs are executed
    unconditionally.

    Args:
        server_machine_name (str):
            Target machine name.
        alat (float):
            Lattice discretization parameter (bohr).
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
        num_gfmc_bin_blocks (int):
            Binning blocks for post-processing.
        num_gfmc_warmup_steps (int):
            Warmup steps to discard in post-processing.
        num_gfmc_collect_steps (int):
            Weight-collection steps for energy post-processing.
        time_projection_tau (float, optional):
            Imaginary time between branchings (Ha^-1) for GFMC_t mode,
            written as ``[lrdmc-tau] tau``.  Default ``0.10``.  Ignored when
            *target_survived_walkers_ratio* or *num_projection_per_measurement*
            is set.
        target_survived_walkers_ratio (float, optional):
            Target survived-walkers ratio for automatic
            ``num_projection_per_measurement`` calibration.  Setting this
            activates GFMC_n mode.  The pilot phase runs three short
            calculations at ``Ne*k*(0.3/alat)^2`` projections (k=2,4,6),
            fits a linear model to the observed survived-walkers ratio,
            and picks the value that achieves this target.
        num_projection_per_measurement (int, optional):
            GFMC projections per measurement (GFMC_n mode), written as
            ``[lrdmc-bra] num_mcmc_per_measurement``.  When given
            explicitly, the automatic calibration is skipped.  The key has
            no default: in GFMC_n mode it is either given here or
            calibrated through *target_survived_walkers_ratio*.
        non_local_move (str, optional):
            Non-local move treatment (``"tmove"`` or ``"dltmove"``).  Default from ``jqmc_miscs``.
        E_scf (float, optional):
            Initial energy guess for the GFMC shift (GFMC_n only).
            Default from ``jqmc_miscs``.
        atomic_force (bool, optional):
            Compute atomic forces.  Default from ``jqmc_miscs``.
        compute_stress (bool, optional):
            Compute the symmetric stress tensor (Ha/bohr^3) and the
            diagonal pressure; periodic systems only.  Supported by both
            GFMC_n (lrdmc-bra) and GFMC_t (lrdmc-tau).  When true, the
            ``stress`` / ``pressure`` tables are read from the ``jqmc``
            run in ``jqmc_output.jsonl`` into ``output_values``.  Default from ``jqmc_miscs``.
        use_swct (bool, optional):
            Apply Space Warp Coordinate Transformation (SWCT) to atomic forces.
            Default is False for LRDMC.
        epsilon_PW (float, optional):
            Pathak-Wagner regularization parameter (Bohr). When > 0,
            the force estimator is regularized near the nodal surface.
            Default from ``jqmc_miscs``.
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
            Target statistical error (Ha).
        pilot_steps (int):
            Measurement steps for the pilot estimation run.
        num_gfmc_projections (int, optional):
            Fixed number of measurement steps per production run.
            When set, the error-bar pilot (``_pilot_b``) is skipped,
            ``target_error`` is ignored, and all ``max_continuation``
            production runs are executed unconditionally.  Calibration
            (``_pilot_a``) still runs when needed (GFMC_n mode with
            ``target_survived_walkers_ratio``).  Default *None*
            (automatic mode).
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
            observable: it does not enter the sampled Hamiltonian, the
            branching weight, ``e_L``, forces or parameter gradients; only
            the reported total energy is corrected.  ``True`` enables it,
            ``False`` disables it, *None* (default) omits the key so the
            jqmc default applies.
        mpc_cutoff (float, optional):
            Reciprocal-space kinetic-energy cutoff (Ha) for the MPC
            reciprocal-space sum (``[coulomb] mpc_cutoff``).  A convergence
            parameter.  *None* (default) omits the key so the driver
            default applies.

    Examples:
        GFMC_t mode (default)::

            wf = LRDMC_Workflow(
                server_machine_name="cluster",
                alat=0.3,
                target_error=0.0005,
                number_of_walkers=8,
            )
            status, files, values = wf.launch()
            print(values["energy"], values["energy_error"])

        GFMC_n mode with calibration::

            wf = LRDMC_Workflow(
                server_machine_name="cluster",
                alat=0.3,
                target_error=0.0005,
                target_survived_walkers_ratio=0.97,
                number_of_walkers=8,
            )

        Fixed-step mode (skip error-bar pilot)::

            wf = LRDMC_Workflow(
                server_machine_name="cluster",
                alat=0.3,
                num_gfmc_projections=500,
                max_continuation=3,
                number_of_walkers=8,
            )

        As part of a :class:`Launcher` pipeline::

            enc = Container(
                label="lrdmc-a0.30",
                dirname="03_lrdmc",
                input_files=[FileFrom("mcmc-run", "hamiltonian_data.h5")],
                workflow=LRDMC_Workflow(
                    server_machine_name="cluster",
                    alat=0.3,
                    target_error=0.001,
                ),
            )

    Output Values:
        energy (float):
            DMC energy (Ha).
        energy_error (float):
            Statistical error on ``energy`` (Ha).
        alat (float):
            Lattice spacing used for this run.
        restart_chk (str):
            Basename of the restart checkpoint file.
        forces (object):
            Atomic forces (only when ``atomic_force=True``).
        estimated_steps (int):
            Estimated total measurement steps.
        num_projection_per_measurement (int):
            GFMC projections per measurement: the given or calibrated
            value in GFMC_n mode; in GFMC_t mode the average number of
            projections measured in the run (when it can be parsed).
        time_projection_tau (float):
            Imaginary-time projection step (GFMC_t mode only).

    Notes:
        * For a^2->0 continuum-limit extrapolation, use
          :class:`LRDMC_Ext_Workflow` instead.
        * The calibration and the pilot estimate are recomputed on every
          launch, including a re-entrance; they are not stored in
          ``workflow_state.toml``.  Pilot jobs already fetched in
          ``_pilot_a/`` and ``_pilot_b/`` are not submitted again.

    See Also:
        LRDMC_Ext_Workflow : Multi-alat extrapolation wrapper.
        MCMC_Workflow : VMC production sampling (job_type=mcmc).
        VMC_Workflow : Wavefunction optimisation (job_type=vmc).
    """

    #: The target counts as met when ``energy_error <= TARGET_ERROR_TOLERANCE * target_error``.
    TARGET_ERROR_TOLERANCE = 1.20

    _tool_subcommand = "lrdmc"
    _restart_chk_patterns = ("restart.h5", "lrdmc.h5", "*.h5")

    def _estimator_options(self) -> tuple[tuple[str, int], ...]:
        """``jqmc-tool lrdmc`` binning options (see :meth:`_EstimatorWorkflow._estimator_options`)."""
        return (
            ("-b", self.num_gfmc_bin_blocks),
            ("-w", self.num_gfmc_warmup_steps),
            ("-c", self.num_gfmc_collect_steps),
        )

    def __init__(
        self,
        server_machine_name: str = "localhost",
        alat: float = 0.30,
        hamiltonian_file: str = "hamiltonian_data.h5",
        queue_label: str = "default",
        jobname: str = "jqmc-lrdmc",
        number_of_walkers: int = 4,
        max_time: int = 86400,
        num_gfmc_bin_blocks: int = 10,
        num_gfmc_warmup_steps: int = 25,
        num_gfmc_collect_steps: int = 5,
        # -- [lrdmc-bra / lrdmc-tau] section parameters --
        time_projection_tau: float | None = 0.10,
        target_survived_walkers_ratio: float | None = None,
        num_projection_per_measurement: int | None = None,
        non_local_move: str | None = None,
        E_scf: float | None = None,
        atomic_force: bool | None = None,
        compute_stress: bool | None = None,
        use_swct: bool | None = None,
        epsilon_PW: float | None = None,
        # -- [control] section parameters --
        mcmc_seed: int | None = None,
        verbosity: str | None = None,
        # -- workflow parameters --
        poll_interval: int = 60,
        target_error: float = 0.001,
        pilot_steps: int = 100,
        num_gfmc_projections: int | None = None,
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
        self.alat = alat
        self.hamiltonian_file = hamiltonian_file
        self.queue_label = queue_label
        self.jobname = jobname
        self.number_of_walkers = number_of_walkers
        self.max_time = max_time
        # Validate GFMC post-processing parameters
        problem = gfmc_analysis_input_problem(
            num_gfmc_warmup_steps=num_gfmc_warmup_steps,
            num_gfmc_bin_blocks=num_gfmc_bin_blocks,
            num_gfmc_collect_steps=num_gfmc_collect_steps,
        )
        if problem is not None:
            raise ValueError(problem)
        self.num_gfmc_bin_blocks = num_gfmc_bin_blocks
        self.num_gfmc_warmup_steps = num_gfmc_warmup_steps
        self.num_gfmc_collect_steps = num_gfmc_collect_steps
        # Mode selection: GFMC_n vs GFMC_t
        #   GFMC_n: target_survived_walkers_ratio or num_projection_per_measurement is set
        #   GFMC_t: otherwise (uses time_projection_tau)
        self._use_gfmc_n = target_survived_walkers_ratio is not None or num_projection_per_measurement is not None
        # [lrdmc-bra / lrdmc-tau] section
        self.time_projection_tau = time_projection_tau
        self.target_survived_walkers_ratio = target_survived_walkers_ratio
        self.num_projection_per_measurement = num_projection_per_measurement
        self.non_local_move = non_local_move
        self.E_scf = E_scf
        self.atomic_force = atomic_force
        self.compute_stress = compute_stress
        # Stress is supported on both LRDMC drivers: lrdmc-tau (GFMC_t) and
        # lrdmc-bra (GFMC_n) expose the same get_aT / get_aP estimators.
        self.use_swct = use_swct
        self.epsilon_PW = epsilon_PW
        # [control] section
        self.mcmc_seed = mcmc_seed
        self.verbosity = verbosity
        reject_per_rank_verbosity(verbosity)
        # workflow
        self.poll_interval = poll_interval
        self.target_error = target_error
        self.pilot_steps = pilot_steps
        self.num_gfmc_projections = num_gfmc_projections
        self.pilot_queue_label = pilot_queue_label or queue_label
        # The pilot of the current launch (set by the pilot estimate).
        self._pilot_run = None
        self.max_continuation = max_continuation
        # [precision] section
        self.precision_mode = precision_mode
        # [coulomb] section (passive MPC energy-only observable)
        self.mpc = mpc
        self.mpc_cutoff = mpc_cutoff

    @property
    def job_type(self) -> str:
        """Return the jqmc job type string for TOML generation."""
        return "lrdmc-bra" if self._use_gfmc_n else "lrdmc-tau"

    # -- Input generation ------------------------------------------

    def _generate_input(
        self,
        num_steps,
        input_file,
        restart=False,
        restart_chk=None,
        num_projection_per_measurement=None,
    ):
        """Generate LRDMC TOML input file.

        Args:
            num_steps (int):
                Number of measurement steps.
            input_file (str):
                Output filename.
            restart (bool):
                Whether this is a restart run.
            restart_chk (str or None):
                Restart checkpoint filename.
            num_projection_per_measurement (int or None):
                Override for GFMC projections per measurement (GFMC_n only).
                Falls back to ``self.num_projection_per_measurement``. In GFMC_n
                mode one of the two must be set (given or calibrated): the
                key has no default, so ``ValueError`` is raised otherwise.
        """
        jt = self.job_type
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

        if self._use_gfmc_n:
            # GFMC_n mode: job_type="lrdmc-bra"
            nmpm = num_projection_per_measurement or self.num_projection_per_measurement
            if nmpm is None:
                # [lrdmc-bra] num_mcmc_per_measurement is required and has no
                # default: it comes from the user or from the calibration.
                raise ValueError(
                    "GFMC_n (lrdmc-bra) input needs num_projection_per_measurement "
                    "([lrdmc-bra] num_mcmc_per_measurement), which has no default: pass it "
                    "explicitly, or set target_survived_walkers_ratio and let the calibration "
                    "(_pilot_a) choose it before the input is written."
                )
            section_ov = resolve_with_defaults(
                "lrdmc-bra",
                {
                    "num_mcmc_steps": num_steps,
                    "alat": self.alat,
                    "num_mcmc_per_measurement": nmpm,
                    "non_local_move": self.non_local_move,
                    "num_gfmc_warmup_steps": self.num_gfmc_warmup_steps,
                    "num_gfmc_bin_blocks": self.num_gfmc_bin_blocks,
                    "num_gfmc_collect_steps": self.num_gfmc_collect_steps,
                    # E_scf seeds the GFMC energy shift on the FIRST
                    # submission only; on restart it is stripped from the
                    # written TOML entirely via the omit_keys= call below
                    # (see the comment at that call site).
                    "E_scf": self.E_scf,
                    "atomic_force": self.atomic_force,
                    "compute_stress": self.compute_stress,
                    "use_swct": self.use_swct,
                    "epsilon_PW": self.epsilon_PW,
                },
            )
        else:
            # GFMC_t mode: job_type="lrdmc-tau"
            section_ov = resolve_with_defaults(
                "lrdmc-tau",
                {
                    "num_mcmc_steps": num_steps,
                    "tau": self.time_projection_tau,
                    "alat": self.alat,
                    "non_local_move": self.non_local_move,
                    "num_gfmc_warmup_steps": self.num_gfmc_warmup_steps,
                    "num_gfmc_bin_blocks": self.num_gfmc_bin_blocks,
                    "num_gfmc_collect_steps": self.num_gfmc_collect_steps,
                    "atomic_force": self.atomic_force,
                    "compute_stress": self.compute_stress,
                    "use_swct": self.use_swct,
                    "epsilon_PW": self.epsilon_PW,
                },
            )

        overrides = {
            "control": control_ov,
            jt: section_ov,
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

        # E_scf ("frozen on restart") is only a valid SEED for the first
        # submission: the GFMC_n driver self-consistently updates it via
        # population control and freezes the drifted value into the
        # checkpoint. A continuation TOML that re-sends the (necessarily
        # stale) static self.E_scf trips jqmc's
        # assert_restart_frozen_consistency -- omit the key entirely so the
        # checkpoint's evolved value carries forward untouched (an omitted
        # key skips that check; see jqmc._restart_policy).
        omit_keys = {"lrdmc-bra": ["E_scf"]} if (restart and self._use_gfmc_n) else None

        generate_input_toml(
            job_type=jt,
            overrides=overrides,
            filename=input_file,
            omit_keys=omit_keys,
        )

    # -- Submit / poll / fetch -------------------------------------
    # _submit_and_wait() and _make_job() are inherited from Workflow.

    def _get_command(self, input_file: str) -> str:
        """LRDMC reads a TOML; the script line is ``mpirun -np N jqmc <input>``."""
        return f"jqmc {input_file}"

    # -- configure / run ------------------------------------------

    def configure(self) -> dict:
        """Validate parameters and return configuration summary."""
        return {
            "jobname": self.jobname,
            "alat": self.alat,
            "target_error": self.target_error,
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

        Fixed-step mode (``num_gfmc_projections`` set) has no convergence
        criterion and is never resumed automatically.
        """
        if self.target_error is None or self.num_gfmc_projections is not None:
            return False
        result = read_state(proj_dir).get("result", {})
        err = result.get("energy_error")
        if err is None:
            return False
        return err > self.target_error * self.TARGET_ERROR_TOLERANCE

    async def run(self) -> tuple:
        """Run the LRDMC workflow.

        **Fixed-step mode** (``num_gfmc_projections`` is set):
        The error-bar pilot (``_pilot_b``) is skipped.  Calibration
        (``_pilot_a``) still runs if needed.  Each production run
        uses exactly ``num_gfmc_projections`` steps and all
        ``max_continuation`` runs are executed unconditionally.

        **Automatic mode** (``num_gfmc_projections`` is *None*, default):

        1. Calibration pilot (``_pilot_a``, GFMC_n only) -- Three short
           LRDMC runs to determine ``num_projection_per_measurement``.
        2. Error-bar pilot (``_pilot_b``) -- estimates production steps.
        3. Production runs (``_1``, ``_2``, ...) -- accumulate statistics
           until ``target_error`` is achieved or ``max_continuation``
           is reached.
        """
        self._ensure_project_dir()
        _wd = self.project_dir

        # Reconcile any orphaned "submitted"/"completed" job records whose
        # jqmc_output.jsonl run already landed locally with an end record
        # (e.g. workflow killed between job completion and fetch-finalize).
        # Walks pilot subdirectories (``_pilot_a/``, ``_pilot_b/``) too,
        # since each carries its own state file.  Without this, Phase A
        # would break out at the orphan record and the safety-net energy
        # computation would read a stale earlier step.
        n_reconciled = reconcile_fetched_jobs_recursive(_wd)
        if n_reconciled:
            logger.info(f"  Reconciled {n_reconciled} job record(s) to 'fetched' from existing output.")

        # -- Fixed-step mode ---------------------------------------
        if self.num_gfmc_projections is not None:
            return await self._launch_fixed_steps(_wd)

        # -- Automatic mode (pilot + target_error) -----------------
        return await self._launch_auto(_wd)

    async def _launch_fixed_steps(self, _wd):
        """Fixed-step production: skip error-bar pilot, ignore target_error.

        Calibration (``_pilot_a``) still runs when needed (GFMC_n mode
        with ``target_survived_walkers_ratio``).
        """
        estimated_steps = self.num_gfmc_projections

        # -- Phase A: calibrate num_projection_per_measurement (GFMC_n only) --
        need_calibration = (
            self._use_gfmc_n and self.num_projection_per_measurement is None and self.target_survived_walkers_ratio is not None
        )
        if need_calibration:
            await self._run_calibration(_wd)

        mode_info = f"nmpm={self.num_projection_per_measurement}" if self._use_gfmc_n else f"tau={self.time_projection_tau}"
        logger.info("")
        logger.info("-- LRDMC Fixed-step mode " + "-" * 26)
        logger.info(
            f"  num_gfmc_projections = {estimated_steps}\n"
            f"  max_continuation     = {self.max_continuation}\n"
            f"  mode                 = {'GFMC_n' if self._use_gfmc_n else 'GFMC_t'}\n"
            f"  {mode_info}"
        )

        step_files = {}  # {step: (input, output, run_id)}
        last_run = 0
        for i in range(1, self.max_continuation + 1):
            recorded = get_job_by_step(_wd, i)
            status_i = recorded.get("status")

            if status_i == "fetched":
                step_files[i] = (recorded["input_file"], recorded["output_file"], recorded.get("run_id", ""))
                logger.info(f"  step {i}: already fetched. Skipping.")
                last_run = i
                continue
            if status_i in ("submitted", "completed"):
                input_i = recorded["input_file"]
                output_i = recorded["output_file"]
                run_id_i = recorded.get("run_id", "")
                logger.info(f"  step {i}: already {status_i}. Resuming...")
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
                logger.info(f"-- LRDMC Production run {i}/{self.max_continuation} (a={self.alat}) " + "-" * 10)
                logger.info(f"  {input_i}: {estimated_steps} steps")

            step_files[i] = (input_i, output_i, run_id_i)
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
            last_run = i

            # Post-process energy (informational only, no convergence check)
            restart_chk = self._find_restart_chk(_wd)
            if restart_chk:
                energy, error, dE_mpc, dE_mpc_error = self._compute_energy(restart_chk, work_dir=_wd, with_mpc=True)
                if energy is not None:
                    self.output_values["energy"] = energy
                    self.output_values["energy_error"] = error
                    self.output_values["alat"] = self.alat
                    self.output_values["restart_chk"] = restart_chk
                    logger.info(f"  LRDMC energy (a={self.alat}): {energy} +- {error} Ha")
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
                self.output_values["alat"] = self.alat
                self.output_values["restart_chk"] = restart_chk
                self._record_mpc_correction(dE_mpc, dE_mpc_error)
                self._update_force_and_stress(restart_chk, work_dir=_wd, input_file=last_input)

        # -- Collect outputs ---------------------------------------
        chk_files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.h5")))
        output_logs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.out")))
        self.output_files = chk_files + output_logs
        self.output_values["estimated_steps"] = estimated_steps
        if self._use_gfmc_n:
            self.output_values["num_projection_per_measurement"] = self.num_projection_per_measurement
        else:
            self.output_values["time_projection_tau"] = self.time_projection_tau
            avg_nmpm = self._resolve_avg_nmpm(_wd)
            if avg_nmpm is not None:
                self.output_values["num_projection_per_measurement"] = avg_nmpm

        if self.status != WorkflowStatus.FAILED:
            self.status = WorkflowStatus.COMPLETED
        return self.status, self.output_files, self.output_values

    async def _run_calibration(self, _wd):
        """Phase A: calibrate num_projection_per_measurement (GFMC_n only)."""
        h5_src = os.path.join(_wd, self.hamiltonian_file)
        pilot_a_dir = os.path.join(_wd, "_pilot_a")
        os.makedirs(pilot_a_dir, exist_ok=True)

        n_electrons = get_num_electrons(os.path.join(_wd, self.hamiltonian_file))
        alat_scale = (0.3 / self.alat) ** 2
        trial_nmpm = [int(n_electrons * k * alat_scale) for k in (2, 4, 6)]

        logger.info("")
        logger.info(f"-- LRDMC calibration: num_projection_per_measurement (a={self.alat}) " + "-" * 8)
        logger.info(
            f"  Ne={n_electrons}, trial nmpm = {trial_nmpm}, target survived ratio = {self.target_survived_walkers_ratio:.2%}"
        )

        # Run 3 calibration jobs in parallel sub-directories
        calib_tasks = []
        for idx, nmpm_val in enumerate(trial_nmpm, start=1):
            calib_sub = os.path.join(pilot_a_dir, f"_pilot{idx}")
            os.makedirs(calib_sub, exist_ok=True)
            h5_link = os.path.join(calib_sub, self.hamiltonian_file)
            if os.path.isfile(h5_src) and not os.path.exists(h5_link):
                try:
                    os.symlink(h5_src, h5_link)
                except OSError:
                    shutil.copy(h5_src, h5_link)

            async def _run_calib(sub_dir, nmpm_v, _idx=idx):
                rec = get_job_by_step(sub_dir, 0)
                status_c = rec.get("status")
                if status_c in ("fetched", "submitted", "completed"):
                    inp_f = rec["input_file"]
                    out_f = rec["output_file"]
                    run_id_c = rec.get("run_id", "")
                    if status_c == "fetched":
                        logger.info(f"  {inp_f} (nmpm={nmpm_v}): already fetched. Skipping.")
                    else:
                        logger.info(f"  {inp_f} (nmpm={nmpm_v}): already {status_c}. Resuming...")
                else:
                    run_id_c = self._new_run_id()
                    inp_f = self._input_filename(0, run_id_c)
                    out_f = self._output_filename(0, run_id_c)
                    self._generate_input(
                        self.pilot_steps,
                        os.path.join(sub_dir, inp_f),
                        num_projection_per_measurement=nmpm_v,
                    )
                logger.info(f"  _pilot{_idx}: nmpm={nmpm_v}, {self.pilot_steps} steps")
                await self._submit_and_wait(
                    inp_f,
                    out_f,
                    work_dir=sub_dir,
                    queue_label=self.pilot_queue_label,
                    step=0,
                    run_id=run_id_c,
                )
                # Survived walkers ratio of the run
                ratio = parse_lrdmc_output(sub_dir).survived_walkers_ratio
                logger.info(f"  _pilot{_idx} (nmpm={nmpm_v}): survived ratio = {ratio:.4f}" if ratio else "N/A")
                return nmpm_v, ratio

            calib_tasks.append(asyncio.create_task(_run_calib(calib_sub, nmpm_val)))

        calib_results = await asyncio.gather(*calib_tasks)

        # Collect results and fit
        x_vals = []
        y_vals = []
        for nmpm_v, ratio in calib_results:
            if ratio is not None:
                x_vals.append(nmpm_v)
                y_vals.append(ratio)

        if len(x_vals) < 2:
            raise RuntimeError(
                f"Only {len(x_vals)} calibration runs returned a survived walkers ratio. Need at least 2 for linear fit."
            )

        optimal_nmpm = fit_num_projection_per_measurement(
            x_vals,
            y_vals,
            self.target_survived_walkers_ratio,
        )
        self.num_projection_per_measurement = optimal_nmpm

        logger.info("")
        logger.info(f"-- LRDMC Calibration Summary (a={self.alat}) " + "-" * 18)
        for xv, yv in zip(x_vals, y_vals):
            logger.info(f"  nmpm={xv:>6d}: survived ratio = {yv:.4f}")
        logger.info(f"  target ratio  = {self.target_survived_walkers_ratio:.4f}")
        logger.info(f"  optimal nmpm  = {optimal_nmpm}")
        logger.info("-" * 50)

    async def _estimate_steps_from_pilot(self, _wd) -> int:
        """Run the calibration and error-bar pilots and return the estimated production steps.

        Called on every launch: the calibration (GFMC_n with
        ``target_survived_walkers_ratio``) sets ``num_projection_per_measurement``,
        and the estimate is computed from the error-bar pilot (``_pilot_b/``) with the
        current ``target_error``, warm-up, bin blocks, production queue and walkers.
        Neither is stored for a later launch.  Pilot jobs an earlier launch submitted
        are not submitted again; their outputs are evaluated again, and the error-bar
        pilot's own walkers per process and MPI process count are used, not the
        current ``pilot_steps`` or ``pilot_queue_label`` (:meth:`Workflow._run_pilot`).
        The pilot measurement steps are those of its checkpoint (step counter minus
        warm-up and weight-collection steps, :meth:`_checkpoint_measurement_steps`),
        also when it stopped at ``max_time`` before its planned steps.
        """
        # -- Phase A: calibrate num_projection_per_measurement (GFMC_n only) --
        h5_src = os.path.join(_wd, self.hamiltonian_file)

        need_calibration = (
            self._use_gfmc_n and self.num_projection_per_measurement is None and self.target_survived_walkers_ratio is not None
        )

        if need_calibration:
            await self._run_calibration(_wd)

        # -- Phase B: error-bar pilot (_pilot_b) ---------------
        pilot_b_dir = os.path.join(_wd, "_pilot_b")
        os.makedirs(pilot_b_dir, exist_ok=True)
        h5_link_b = os.path.join(pilot_b_dir, self.hamiltonian_file)
        if os.path.isfile(h5_src) and not os.path.exists(h5_link_b):
            try:
                os.symlink(h5_src, h5_link_b)
            except OSError:
                shutil.copy(h5_src, h5_link_b)

        mode_info = f"nmpm={self.num_projection_per_measurement}" if self._use_gfmc_n else f"tau={self.time_projection_tau}"
        logger.info("")
        logger.info(f"-- LRDMC error-bar pilot (a={self.alat}) " + "-" * 12)
        logger.info(f"  {mode_info}")
        pilot = await self._run_pilot(
            pilot_b_dir,
            self.job_type,
            lambda path: self._generate_input(self.pilot_steps, path),
            lambda _parameters: self._checkpoint_measurement_steps(pilot_b_dir),
        )
        self._pilot_run = pilot

        restart_chk = self._find_restart_chk(pilot_b_dir)
        if not restart_chk:
            raise RuntimeError("No checkpoint found after pilot run. Cannot estimate required steps.")

        _, pilot_error = self._compute_energy(restart_chk, work_dir=pilot_b_dir)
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
            min_steps=self.num_gfmc_bin_blocks,
        )
        # Add warmup back: production also discards warmup steps
        estimated_steps += self.num_gfmc_warmup_steps

        # Time estimate: only Net time scales with step count
        pilot_wall_sec = pilot.wall_sec
        # Steps the pilot completed (its checkpoint counter), which its net time covers
        pilot_completed_steps = pilot.measurement_steps + self.num_gfmc_warmup_steps + self.num_gfmc_collect_steps
        step_ratio = estimated_steps / pilot_completed_steps
        net_pilot_sec = net_time_sec(job_run(pilot_b_dir, pilot.input_file))
        if net_pilot_sec is not None and net_pilot_sec > 0:
            overhead_sec = pilot_wall_sec - net_pilot_sec
            est_prod_sec = overhead_sec + net_pilot_sec * step_ratio
        else:
            est_prod_sec = pilot_wall_sec * step_ratio
        logger.info("")
        logger.info(f"-- LRDMC Step Estimation Summary (a={self.alat}) " + "-" * 8)
        logger.info(
            f"  pilot input       = {pilot.input_file}\n"
            f"  pilot steps       = {pilot.num_steps}\n"
            f"  completed steps   = {pilot_completed_steps}\n"
            f"  measurement steps = {pilot.measurement_steps}\n"
            f"  warmup steps      = {self.num_gfmc_warmup_steps}\n"
            f"  pilot error       = {pilot_error:.6g} Ha\n"
            f"  target error      = {self.target_error:.6g} Ha\n"
            f"  mode              = {'GFMC_n' if self._use_gfmc_n else 'GFMC_t'}\n"
            f"  {'nmpm' if self._use_gfmc_n else 'tau':17s} = {self.num_projection_per_measurement if self._use_gfmc_n else self.time_projection_tau}\n"
            f"  pilot walkers     = {pilot.num_walkers} x {pilot.num_mpi} MPI procs\n"
            f"  prod. walkers     = {prod_walkers} x {prod_mpi} MPI procs\n"
            f"  walker ratio      = {walker_ratio:.4g}\n"
            f"  estimated steps   = {estimated_steps}\n"
            f"  pilot wall time   = "
            f"{_format_duration(pilot_wall_sec)}\n"
            f"  pilot net time    = "
            f"{_format_duration(net_pilot_sec) if net_pilot_sec else 'N/A'}\n"
            f"  est. prod. time   = "
            f"{_format_duration(est_prod_sec)}"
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

        warmup = self.num_gfmc_warmup_steps
        step_files = {}  # {step: (input, output, run_id)}
        last_run = 0
        first_new_run = self.max_continuation + 1  # assume all done

        # -- Phase A: scan existing runs --
        for i in range(1, self.max_continuation + 1):
            recorded = get_job_by_step(_wd, i)
            status_i = recorded.get("status")
            if status_i == "fetched":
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
                collect_steps=self.num_gfmc_collect_steps,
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
                    alat=self.alat,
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
            status_i = recorded.get("status")

            if status_i in ("submitted", "completed"):
                input_i = recorded["input_file"]
                output_i = recorded["output_file"]
                run_id_i = recorded.get("run_id", "")
                logger.info(f"  step {i}: already {status_i}. Resuming...")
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
                logger.info(f"-- LRDMC production run {i}/{self.max_continuation} (a={self.alat}) " + "-" * 15)
                logger.info(f"  {input_i}: {estimated_steps} steps")

            step_files[i] = (input_i, output_i, run_id_i)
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
                _ref_net = net_time_sec(job_run(os.path.join(_wd, "_pilot_b"), _pilot.input_file)) if _pilot else None
                if _ref_net and _ref_net > 0:
                    _p_steps = _pilot.measurement_steps + self.num_gfmc_warmup_steps + self.num_gfmc_collect_steps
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
                collect_steps=self.num_gfmc_collect_steps,
            )
            if actual is None:
                raise RuntimeError(f"Production loop: cannot read mcmc_counter from {restart_chk} in {_wd}.")
            accumulated_measurement = actual
            energy, error, dE_mpc, dE_mpc_error = self._compute_energy(restart_chk, work_dir=_wd, with_mpc=True)
            if energy is not None:
                self.output_values["energy"] = energy
                self.output_values["energy_error"] = error
                self.output_values["alat"] = self.alat
                self.output_values["restart_chk"] = restart_chk
                logger.info(f"  LRDMC energy (a={self.alat}): {energy} +- {error} Ha")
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
                self.output_values["alat"] = self.alat
                self.output_values["restart_chk"] = restart_chk
                self._record_mpc_correction(dE_mpc, dE_mpc_error)
                self._update_force_and_stress(restart_chk, work_dir=_wd, input_file=last_input)

        # -- Collect outputs ---------------------------------------
        chk_files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.h5")))
        output_logs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(_wd, "*.out")))
        self.output_files = chk_files + output_logs
        self.output_values["estimated_steps"] = estimated_steps
        if self._use_gfmc_n:
            self.output_values["num_projection_per_measurement"] = self.num_projection_per_measurement
        else:
            self.output_values["time_projection_tau"] = self.time_projection_tau
            avg_nmpm = self._resolve_avg_nmpm(_wd)
            if avg_nmpm is not None:
                self.output_values["num_projection_per_measurement"] = avg_nmpm

        if self.status != WorkflowStatus.FAILED:
            self.status = WorkflowStatus.COMPLETED
        return self.status, self.output_files, self.output_values

    # -- Utility methods -------------------------------------------

    def _resolve_avg_nmpm(self, work_dir: str) -> int | None:
        """Parse the GFMC_t output log for the averaged number of projections.

        Returns the rounded ``avg_num_projections`` as an int (>=1), or
        None if the diagnostic is unavailable.  Used to expose the
        averaged nmpm via ``output_values["num_projection_per_measurement"]``
        so that downstream GFMC_n runs can consume it via ``ValueFrom``.
        """
        try:
            diag = parse_lrdmc_output(work_dir)
        except Exception:
            return None
        avg = getattr(diag, "avg_num_projections", None) if diag is not None else None
        if avg is None:
            return None
        try:
            return max(int(round(float(avg))), 1)
        except (TypeError, ValueError):
            return None
