"""Base Workflow and Encapsulated Workflow for jqmc-workflow.

Workflow state is tracked via workflow_state.toml (human+machine readable).
Dependencies between workflows are declared with FileFrom / ValueFrom.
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
import hashlib
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from logging import getLogger

import toml

from ._error_estimator import read_accumulated_measurement_steps
from ._job import JobSubmission, get_num_mpi, load_queue_data
from ._phase import ScientificPhase, require_action
from .output_parser import OUTPUT_FILENAME, PER_RANK_VERBOSITIES, finished_runs, job_run, new_tool_record, tool_record_count
from .state import (
    CompletionStatus,
    WorkflowStatus,
    _now_iso,
    add_job,
    create_state,
    get_input_fingerprints,
    get_job,
    get_job_by_step,
    get_workflow_summary,
    read_state,
    save_job_accounting,
    set_error,
    set_input_fingerprints,
    update_job,
    update_status,
    validate_completion,
)

logger = getLogger("jqmc-workflow").getChild(__name__)


# Ordered optional Jastrow arguments shared by TREXIO and QE conversion.
_JASTROW_OPTION_FLAGS = (
    ("j1_parameter", "-j1"),
    ("j1_type", "--jastrow-1b-type"),
    ("j2_parameter", "-j2"),
    ("j2_type", "--jastrow-2b-type"),
    ("j3_basis_type", "-j3"),
    ("jastrow_dtn", "--jastrow-dtn"),
    ("dtn_c", "--dtn-C"),
    ("dtn_n_u", "--dtn-Nu"),
    ("dtn_n_chi", "--dtn-Nchi"),
    ("dtn_n_eN", "--dtn-NeN"),
    ("dtn_n_ee", "--dtn-Nee"),
)


def reject_per_rank_verbosity(verbosity) -> None:
    """Refuse a per-rank ``verbosity`` for a jqmc workflow.

    With ``mpi-low``, ``mpi-high`` or ``mpi-devel`` jqmc prints nothing to
    standard output and writes only per-rank files
    (``log_jqmc_mpirank_N.log``, ``jqmc_output_mpirank_N.jsonl``) instead
    of ``jqmc_output.jsonl``, from which the workflows read the results.

    Raises:
        ValueError: *verbosity* is a per-rank verbosity.
    """
    if verbosity in PER_RANK_VERBOSITIES:
        raise ValueError(
            f"verbosity={verbosity!r} is not supported by the jqmc workflows: the per-rank verbosities "
            f"({', '.join(PER_RANK_VERBOSITIES)}) print only per-rank log files, which the workflows do not "
            f"fetch; they are meant for running jqmc by hand. Use 'low', 'high' or 'devel'."
        )


@dataclass(frozen=True)
class _PilotRun:
    """The pilot job of an automatic workflow and the values it ran with.

    The pilot estimate combines the error bar of this pilot only with these
    values, so the error, the sample count and the walker population all come
    from the same run.

    Attributes:
        input_file (str):
            Basename of its input TOML.
        output_file (str):
            Basename of its stdout capture.
        parameters (dict):
            Its input TOML, as written when it was submitted.
        num_steps (int):
            ``num_mcmc_steps`` of its input (MCMC steps per optimization step for VMC).
        measurement_steps (int):
            Measurement steps its error bar is computed from: for MCMC and
            LRDMC the steps its checkpoint holds after the discarded ones,
            which are fewer than *num_steps* minus the warm-up when the run
            stopped at ``max_time``.
        num_walkers (int):
            ``[control] number_of_walkers`` of its input (walkers per MPI process).
        num_mpi (int):
            MPI process count of the queue it was submitted to.
        wall_sec (float):
            Wall time this launch spent on it (about 0 when it had finished before).
    """

    input_file: str
    output_file: str
    parameters: dict
    num_steps: int
    measurement_steps: int
    num_walkers: int
    num_mpi: int
    wall_sec: float


def _pilot_values(input_path: str, section: str) -> tuple[dict, int, int] | None:
    """``(parameters, num_steps, num_walkers)`` of the pilot input *input_path*, or *None* when they are not recorded there."""
    if not os.path.isfile(input_path):
        return None
    try:
        parameters = toml.load(input_path)
    except (OSError, ValueError):
        return None
    num_steps = parameters.get(section, {}).get("num_mcmc_steps")
    num_walkers = parameters.get("control", {}).get("number_of_walkers")
    if not isinstance(num_steps, int) or not isinstance(num_walkers, int):
        return None
    return parameters, num_steps, num_walkers


# ===================================================================
#  Dependency specification helpers
# ===================================================================


class FileFrom:
    """Declare that an input file should come from another workflow's output.

    Used inside :class:`Container` definitions to express
    inter-workflow file dependencies.  The :class:`Launcher` resolves
    these placeholders before a workflow is launched.

    Args:
        label (str):
            Label of the upstream workflow that produces the file.
        filename (str or ValueFrom):
            Filename (basename) to pull from the upstream workflow's
            output directory.  Can be a plain string when the filename is
            known at definition time, or a :class:`ValueFrom` for names
            that are only determined at runtime (e.g. the optimised
            Hamiltonian whose step number depends on convergence).

    Examples:
        Static filename (known in advance; here the averaged hand-off of
        ``VMC_Workflow(handoff_mode="average")``)::

            Container(
                label="mcmc-run",
                dirname="mcmc",
                input_files=[FileFrom("vmc-opt", "hamiltonian_data_opt_averaged.h5")],
                rename_input_files=["hamiltonian_data.h5"],
                workflow=MCMC_Workflow(...),
            )

        Dynamic filename (resolved from upstream ``output_values``)::

            Container(
                label="mcmc-run",
                dirname="mcmc",
                input_files=[
                    FileFrom("vmc-opt",
                             ValueFrom("vmc-opt", "optimized_hamiltonian")),
                ],
                rename_input_files=["hamiltonian_data.h5"],
                workflow=MCMC_Workflow(...),
            )

    See Also:
        ValueFrom : Declare a scalar-value dependency.
        Launcher  : Resolves ``FileFrom`` / ``ValueFrom`` at launch time.
    """

    def __init__(self, label: str, filename):
        self.label = label
        self.filename = filename

    def __repr__(self):
        return f"FileFrom({self.label!r}, {self.filename!r})"


class ValueFrom:
    """Declare that a parameter value should come from another workflow's output.

    Used when a downstream workflow needs a *scalar* result (energy,
    error, filename string, etc.) produced by an upstream workflow.
    The :class:`Launcher` resolves these placeholders before launch.

    Args:
        label (str):
            Label of the upstream workflow that produces the value.
        key (str):
            Key name in the upstream workflow's ``output_values`` dict.
            See the *Output Values* section of each workflow class for
            available keys:

            * :class:`VMC_Workflow` -- ``optimized_hamiltonian``,
              ``energy``, ``energy_error``, ``checkpoint``, ...
            * :class:`MCMC_Workflow` -- ``energy``, ``energy_error``,
              ``restart_chk``, ``forces``, ...
            * :class:`LRDMC_Workflow` -- ``energy``, ``energy_error``,
              ``alat``, ``restart_chk``, ``forces``, ...
            * :class:`LRDMC_Ext_Workflow` -- ``extrapolated_energy``,
              ``extrapolated_energy_error``, ``per_alat_results``, ...

    Examples:
        Feed the MCMC energy into an LRDMC workflow as ``E_scf``::

            LRDMC_Workflow(
                E_scf=ValueFrom("mcmc-run", "energy"),
                ...
            )

        Pass the VMC-optimised Hamiltonian dynamically via ``FileFrom``::

            FileFrom("vmc-opt", ValueFrom("vmc-opt", "optimized_hamiltonian"))

    See Also:
        FileFrom : Declare a file dependency.
        Launcher : Resolves ``FileFrom`` / ``ValueFrom`` at launch time.
    """

    def __init__(self, label: str, key: str):
        self.label = label
        self.key = key

    def __repr__(self):
        return f"ValueFrom({self.label!r}, {self.key!r})"


def _is_dependency(obj) -> bool:
    """Check if an object is a dependency placeholder."""
    return isinstance(obj, (FileFrom, ValueFrom))


# ===================================================================
#  Base Workflow
# ===================================================================


class Workflow:
    """Abstract base class for all jQMC computation workflows.

    Every concrete workflow (VMC, MCMC, LRDMC, WF, ...) inherits from
    this class and overrides :meth:`configure` and :meth:`run`.

    Args:
        project_dir (str, optional):
            Absolute path to the working directory for this workflow.
            When *None* (the default), ``project_dir`` is set to the
            process CWD at the time :meth:`run` is first called.
            :class:`Container` sets this explicitly before launching the
            inner workflow.
        cleanup_patterns (list[str], optional):
            Glob patterns for files to delete after the workflow completes
            successfully (e.g. ``["restart.h5", "hamiltonian_data_opt_step_*.h5"]``).
            Local files matching the patterns are always removed.  Remote
            files are removed only when the workflow targets a remote
            machine.  Default is *None* (empty list -- no cleanup).

    Attributes:
        status (WorkflowStatus):
            Current lifecycle status.
        phase (ScientificPhase):
            Current scientific phase.
        output_files (list[str]):
            Filenames produced by the workflow (populated after run).
        output_values (dict):
            Scalar results (energy, error, ...) produced by the workflow.
        project_dir (str or None):
            Working directory for file I/O.  Resolved to an absolute path.
        cleanup_patterns (list[str]):
            Glob patterns for post-completion file cleanup.

    Notes:
        **Subclass contract:**

        * Override :meth:`configure` and :meth:`run`, return
          ``(status, output_files, output_values)`` from ``run()``.
        * Call ``super().__init__()`` in your constructor.

    Examples:
        Minimal custom workflow::

            class MyWorkflow(Workflow):
                def configure(self):
                    return {"param": 42}

                async def run(self):
                    # ... do work ...
                    self.status = WorkflowStatus.COMPLETED
                    return self.status, ["result.h5"], {"energy": -1.23}
    """

    def __init__(self, project_dir: str | None = None, cleanup_patterns: list[str] | None = None):
        self.status: WorkflowStatus = WorkflowStatus.PENDING
        self.phase: ScientificPhase = ScientificPhase.INIT
        self.output_files: list[str] = []
        self.output_values: dict = {}
        self.project_dir: str | None = os.path.abspath(project_dir) if project_dir else None
        self._bg_task: asyncio.Task | None = None
        self.cleanup_patterns: list[str] = cleanup_patterns or []

    # -- Filename generation (per-job run_id) ----------------------

    @staticmethod
    def _new_run_id() -> str:
        """Generate a short random identifier for a single job."""
        return uuid.uuid4().hex[:8]

    def _input_filename(self, index: int, run_id: str) -> str:
        """Input TOML filename: ``input_{jobname}_{index}_{run_id}.toml``."""
        return f"input_{self.jobname}_{index}_{run_id}.toml"

    def _output_filename(self, index: int, run_id: str) -> str:
        """Stdout-capture filename: ``output_{jobname}_{index}_{run_id}.out``."""
        return f"output_{self.jobname}_{index}_{run_id}.out"

    def _submit_script_name(self, run_id: str) -> str:
        return f"submit_{run_id}.sh"

    def _ensure_project_dir(self):
        """Lazily resolve *project_dir* to CWD when not set explicitly."""
        if self.project_dir is None:
            self.project_dir = os.path.abspath(os.getcwd())

    def _get_command(self, input_file: str) -> str:
        """Return the executable + args substituted into the template's
        ``_COMMAND_`` placeholder. The template line looks like::

            mpirun -np <N> _COMMAND_ > <output> 2>&1

        so the returned string must NOT include ``mpirun`` or the
        output redirection (the template owns both). Concrete
        Workflow subclasses that go through :meth:`_submit_and_wait`
        MUST override this. Subclasses that run entirely via
        ``subprocess.run`` (e.g. :class:`WF_Workflow`, which only
        reads a local TREXIO file) leave it unimplemented.

        Args:
            input_file: Basename of the TOML input written by the
                workflow's ``_generate_input`` (relative to ``work_dir``).
                Workflows that take CLI args instead of a TOML still
                receive this as a state-tracking key; they may ignore
                it when constructing the command.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _get_command(). "
            "If this workflow needs to submit a job through the template "
            "path, override _get_command(input_file). If it runs entirely "
            "via subprocess.run (e.g. local-only), it should not reach this code."
        )

    # Protected file basenames that ``_cleanup_files`` must never delete,
    # regardless of what the user puts in ``cleanup_patterns``.  Losing
    # any of these breaks workflow state, job history, or resume.
    _PROTECTED_CLEANUP_BASENAMES = frozenset(
        {
            "workflow_state.toml",
            "workflow_state.toml.tmp",
        }
    )

    def _cleanup_files(self):
        """Delete files matching *cleanup_patterns* from local and remote.

        Local files are always removed.  Remote files are removed only when
        the workflow targets a remote machine (``server_machine_name`` is set
        and not ``"localhost"``).

        Protected files (``workflow_state.toml`` and its atomic-write
        ``.tmp`` sibling) are *never* deleted, even when matched by an
        over-broad pattern like ``"*.toml"`` -- losing the state file
        would break job history and resume.
        """
        if not self.cleanup_patterns:
            return

        work_dir = self.project_dir
        if work_dir is None:
            return

        server_machine_name = getattr(self, "server_machine_name", None)
        if server_machine_name is None:
            # No remote machine -- local-only cleanup
            import glob as _glob

            for pattern in self.cleanup_patterns:
                for fpath in sorted(_glob.glob(os.path.join(work_dir, "**", pattern), recursive=True)):
                    if not os.path.isfile(fpath):
                        continue
                    if os.path.basename(fpath) in self._PROTECTED_CLEANUP_BASENAMES:
                        logger.warning(f"  Cleanup: refusing to delete protected file {os.path.relpath(fpath, work_dir)}")
                        continue
                    os.remove(fpath)
                    logger.info(f"  Cleanup: removed local file {os.path.relpath(fpath, work_dir)}")
            return

        from ._transfer import Data_transfer

        dt = Data_transfer(server_machine_name)
        try:
            dt.remove_objects(
                patterns=self.cleanup_patterns,
                work_dir=work_dir,
                protected_basenames=self._PROTECTED_CLEANUP_BASENAMES,
            )
        except Exception:
            dt.ssh_close()
            raise
        dt.ssh_close()

    # -- configure / run (new primary interface) ---------------------

    def configure(self) -> dict:
        """Return a summary dict of the workflow's parameters (no side effects).

        Concrete workflows override this to expose their key parameters
        for logging / inspection.  Parameter *validation* happens in
        ``__init__`` (so that invalid configs fail before any I/O), and
        input-file generation happens lazily inside ``run()``.
        """
        return {}

    async def run(self) -> tuple:
        """Execute the workflow (submit -> poll -> fetch -> convergence loop).

        Override in subclass.  Must return
        ``(status, output_files, output_values)``.

        Intermediate progress is written to ``workflow_state.toml``
        via :func:`update_status`.
        """
        self._ensure_project_dir()
        return self.status, self.output_files, self.output_values

    def can_resume_after_completed(self, proj_dir: str) -> bool:
        """Return True if a re-launch from a ``"completed"`` state could improve the result.

        ``Container`` consults this before short-circuiting on a
        previously completed workflow.  Subclasses with a target-error
        convergence criterion (LRDMC, MCMC) override this to allow a
        bumped ``max_continuation`` or tightened ``target_error`` to
        actually re-trigger production runs, instead of silently
        accepting the prior under-converged result.

        Default: False (the workflow is genuinely done).
        """
        return False

    #: Glob patterns, in priority order, of the checkpoint a continuation job
    #: restarts from (:meth:`_find_restart_chk`).  Set by the workflows whose
    #: jobs are ``jqmc`` driver runs (VMC, MCMC, LRDMC); empty otherwise.
    _restart_chk_patterns: tuple[str, ...] = ()

    def _find_restart_chk(self, work_dir: str) -> str | None:
        """Basename of the restart checkpoint in *work_dir*, or *None* when there is none.

        The first pattern of :attr:`_restart_chk_patterns` with a match
        wins, and of its matches the lexicographically last one.  A matching
        directory (a twist checkpoint ``restart.h5/``) is returned as well.
        """
        for pattern in self._restart_chk_patterns:
            matches = sorted(glob.glob(os.path.join(work_dir, pattern)))
            if matches:
                return os.path.basename(matches[-1])
        return None

    # -- Full lifecycle (backward-compatible) ----------------------

    async def async_launch(self):
        """Run configure() + run().  Backward-compatible entry point."""
        self._ensure_project_dir()
        self.configure()
        return await self.run()

    def launch(self):
        """Synchronous entry point: ``asyncio.run(self.async_launch())``.

        Not callable from an already-running event loop (e.g. Jupyter);
        use ``await self.async_launch()`` there, or install ``nest_asyncio``.
        """
        return asyncio.run(self.async_launch())

    # -- Phased execution (for an external driver) -----------------
    #
    # Used by an external driver: submit(action) -> poll() -> collect().
    # submit() starts run() as a background asyncio.Task.
    #
    # Usage pattern::
    #
    #     info = await wf.async_submit(action="run_vmc")
    #     while (status := await wf.async_poll()) == "running":
    #         await asyncio.sleep(60)
    #     result = await wf.async_collect()

    async def async_submit(self, action: str = "run") -> dict:
        """Start the workflow in the background and return tracking info.

        Args:
            action (str):
                Action name (e.g. ``"run_vmc"``).  Checked against
                :func:`allowed_actions` for the current phase and status.

        Returns:
            dict:
                ``{"status": "submitted", "project_dir": ...}``.

        Raises:
            ValueError:
                If *action* is not allowed in the current phase/status.
            RuntimeError:
                If the workflow has already been submitted.
        """
        if self._bg_task is not None and not self._bg_task.done():
            raise RuntimeError("Workflow already submitted and still running.")
        require_action(action, self.phase, self.status)
        self._ensure_project_dir()
        self.configure()
        # Flip self.status so subsequent require_action / async_poll
        # callers see the workflow as RUNNING rather than PENDING.
        self.status = WorkflowStatus.RUNNING
        self._bg_task = asyncio.create_task(self.run())
        return {"status": "submitted", "project_dir": self.project_dir}

    async def async_poll(self) -> dict:
        """Check whether the submitted workflow has completed.

        Returns:
            dict:
                Status dict.  Includes ``get_workflow_summary()`` when
                the task is still running.
        """
        if self._bg_task is None:
            return {"status": "not_submitted"}
        if not self._bg_task.done():
            summary = get_workflow_summary(self.project_dir) if self.project_dir else {}
            return {"status": "running", **summary}
        # Task.exception() raises CancelledError on a cancelled task, so
        # check cancellation BEFORE inspecting the exception.
        if self._bg_task.cancelled():
            return {"status": "cancelled"}
        if self._bg_task.exception() is not None:
            return {"status": "failed", "error": str(self._bg_task.exception())}
        return {"status": "completed"}

    async def async_collect(self) -> dict:
        """Collect results from the completed workflow.

        Returns:
            dict:
                ``{"status": ..., "output_files": [...], **output_values}``.

        Raises:
            RuntimeError:
                If the workflow was not submitted, was cancelled, or is
                still running.
            Exception:
                Re-raises the original exception if the workflow failed.
        """
        if self._bg_task is None:
            raise RuntimeError("No workflow has been submitted. Call async_submit() first.")
        if not self._bg_task.done():
            raise RuntimeError("Workflow is still running. Call async_poll() to check status.")
        if self._bg_task.cancelled():
            raise RuntimeError("Workflow was cancelled before completion.")
        exc = self._bg_task.exception()
        if exc is not None:
            raise exc
        status, output_files, output_values = self._bg_task.result()
        return {
            "status": status,
            "output_files": output_files,
            **output_values,
        }

    # -- Common job helpers (used by VMC / MCMC / LRDMC) -----------
    #
    # These methods require the following attributes on *self*:
    #   server_machine_name, hamiltonian_file, queue_label,
    #   jobname, poll_interval
    # They are therefore only callable from concrete subclasses that
    # set those attributes.

    @staticmethod
    def _collect_job_acct(job: JobSubmission, work_dir: str, input_file: str) -> None:
        """Run scheduler accounting, save to file, and attach to [[jobs]] record."""
        result = job.job_acct()
        if result is None:
            return
        command, stdout, stderr = result
        acct_cmd, acct_file = save_job_accounting(
            work_dir,
            command=command,
            stdout=stdout,
            stderr=stderr,
            job_id=job.job_number or "",
        )
        update_job(work_dir, input_file, job_acct_command=acct_cmd, job_acct_file=acct_file)

    async def _submit_and_wait(
        self,
        input_file,
        output_file,
        work_dir,
        extra_from_objects=None,
        fetch_from_objects=None,
        queue_label=None,
        step=None,
        run_id="",
    ):
        """Submit a job, poll until done, fetch results.

        This method is CWD-safe -- it never calls ``os.chdir()``.
        All path context is passed explicitly via *work_dir*.

        Restart behaviour is driven by ``workflow_state.toml``:

        * ``fetched``   -- skip entirely (already done)
        * ``completed`` -- fetch results only
        * ``submitted`` -- resume waiting, then fetch
        * no record     -- submit a new job

        A new submission that finds the queue's ``max_job_submit``
        reached is retried every ``poll_interval`` seconds until a slot
        frees; it does not fail the workflow.

        Args:
            input_file (str):
                Basename of the input TOML file (relative to *work_dir*).
            output_file (str):
                Basename of the stdout capture file.
            work_dir (str):
                Absolute path to the directory where the job runs.
            extra_from_objects (list, optional):
                Additional files to upload with the job (e.g. checkpoint).
            fetch_from_objects (list, optional):
                Glob patterns for files to fetch.  Defaults to
                ``["*.h5", output_file, "jqmc_output.jsonl"]``.
            queue_label (str, optional):
                Override for the queue label.
            step (int, optional):
                Step index (0 for pilot, 1+ for production).  Used for
                cross-run continuation detection.
            run_id (str):
                Per-job identifier used for scheduler script and stdout/stderr
                naming.
        """
        if fetch_from_objects is None:
            fetch_from_objects = ["*.h5", output_file, OUTPUT_FILENAME]

        # ``jqmc_output.jsonl`` is optional in the transfer: a jqmc run that
        # died before writing it is reported by the completion check
        # (validate_completion), which judges every job by its run there.
        # Include scheduler stdout/stderr in fetch list when queuing.
        # These are non-essential: warn (not error) if missing on server.
        optional_fetch = [OUTPUT_FILENAME]
        job_tmp = self._make_job(input_file, output_file, queue_label=queue_label, run_id=run_id)
        try:
            if job_tmp.server_machine.queuing:
                for jf in (job_tmp.job_stdout, job_tmp.job_stderr):
                    if jf and jf not in fetch_from_objects:
                        fetch_from_objects.append(jf)
                        optional_fetch.append(jf)
        finally:
            job_tmp._close_ssh()

        # -- Restart detection via job history ---------------------
        if step is not None:
            recorded = get_job_by_step(work_dir, step)
        else:
            recorded = get_job(work_dir, input_file)

        if recorded.get("status") == "fetched":
            logger.info(f"  {input_file}: already fetched (step {step}). Skipping.")
            return

        if recorded.get("status") == "completed":
            logger.info(f"  {input_file}: completed but not fetched. Fetching...")
            job = self._make_job(input_file, output_file, queue_label=queue_label, run_id=run_id)
            try:
                # Named in the error raised when the output is missing.
                job.job_number = recorded.get("job_id")
                job.fetch_job(
                    from_objects=fetch_from_objects, exclude_patterns=[], work_dir=work_dir, optional_patterns=optional_fetch
                )
            finally:
                job._close_ssh()
            update_job(work_dir, input_file, status="fetched", fetched_at=_now_iso())
            return

        if recorded.get("status") == "submitted":
            stored_job_id = recorded.get("job_id")
            if not stored_job_id:
                raise RuntimeError(
                    f"State has step in 'submitted' status but no job_id for {input_file}. "
                    f"Edit workflow_state.toml (e.g. remove the malformed record or set status='cancelled') "
                    f"to recover."
                )
            logger.info(f"  Resuming previously submitted job {stored_job_id}")
            job = self._make_job(input_file, output_file, queue_label=queue_label, run_id=run_id)
            try:
                job.job_number = stored_job_id
                while job.jobcheck():
                    logger.info(f"  Job {stored_job_id} still running, waiting {self.poll_interval}s...")
                    await asyncio.sleep(self.poll_interval)
                logger.info("  Job completed.")
                update_job(work_dir, input_file, status="completed", completed_at=_now_iso())
                self._collect_job_acct(job, work_dir, input_file)
                job.fetch_job(
                    from_objects=fetch_from_objects, exclude_patterns=[], work_dir=work_dir, optional_patterns=optional_fetch
                )
            finally:
                job._close_ssh()
            update_job(work_dir, input_file, status="fetched", fetched_at=_now_iso())
            return

        # -- New submission ----------------------------------------
        job = self._make_job(input_file, output_file, queue_label=queue_label, run_id=run_id)
        try:
            submit_sh = self._submit_script_name(run_id)
            job.generate_script(submission_script=submit_sh, work_dir=work_dir)

            # ``self.hamiltonian_file`` is the wfc/hamiltonian artifact:
            # for MCMC/VMC/LRDMC it is the INPUT (must exist before
            # submission), for QE_Workflow it is the OUTPUT (created
            # by the job). Skip it from the upload list when missing
            # locally so both directions work without per-subclass
            # plumbing. Remote transfer of QE inputs (save_dir, UPF)
            # is handed through ``extra_from_objects``.
            from_objects = [input_file, submit_sh]
            ham_path = os.path.join(work_dir, self.hamiltonian_file)
            if os.path.exists(ham_path):
                from_objects.append(self.hamiltonian_file)
            if extra_from_objects:
                from_objects.extend(extra_from_objects)
            # ``job_submit`` returns (False, None) only when the queue's
            # ``max_job_submit`` is reached; nothing was uploaded or
            # submitted, so wait for a slot and try again.  Genuine
            # submission errors raise and fail the workflow.
            while True:
                submitted, job_number = job.job_submit(
                    submission_script=submit_sh, from_objects=from_objects, work_dir=work_dir
                )
                if submitted:
                    break
                logger.info(
                    f"  {input_file}: max_job_submit={job.max_job_submit} reached on "
                    f"{self.server_machine_name}; retrying in {self.poll_interval}s..."
                )
                await asyncio.sleep(self.poll_interval)

            logger.info(f"  Job submitted: {job_number}")
            add_job(
                work_dir,
                input_file=input_file,
                output_file=output_file,
                job_id=str(job_number) if job_number else "local",
                server_machine=self.server_machine_name,
                step=step,
                run_id=run_id,
                job_stdout=job.job_stdout if job.server_machine.queuing else "",
                job_stderr=job.job_stderr if job.server_machine.queuing else "",
                queue_label=queue_label or self.queue_label,
                num_mpi=get_num_mpi(job.queue_data),
            )

            while job.jobcheck():
                logger.info(f"  Job {job_number} still running, waiting {self.poll_interval}s...")
                await asyncio.sleep(self.poll_interval)

            logger.info("  Job completed.")
            update_job(work_dir, input_file, status="completed", completed_at=_now_iso())

            # Collect scheduler accounting before fetch
            self._collect_job_acct(job, work_dir, input_file)

            job.fetch_job(
                from_objects=fetch_from_objects, exclude_patterns=[], work_dir=work_dir, optional_patterns=optional_fetch
            )
        finally:
            job._close_ssh()
        update_job(work_dir, input_file, status="fetched", fetched_at=_now_iso())

    def _make_job(self, input_file, output_file, queue_label=None, run_id=""):
        """Create a :class:`JobSubmission` with current workflow settings.

        Requires *self.server_machine_name*, *self.queue_label*, and
        *self.jobname* to be set by the concrete subclass. The
        ``_COMMAND_`` placeholder in the template is filled by
        :meth:`_get_command` (which subclasses must override).
        """
        return JobSubmission(
            server_machine_name=self.server_machine_name,
            input_file=input_file,
            output_file=output_file,
            queue_label=queue_label or self.queue_label,
            jobname=self.jobname,
            run_id=run_id,
            command=self._get_command(input_file),
        )

    async def _run_pilot(self, pilot_dir: str, section: str, write_input, count_measurements) -> _PilotRun:
        """Run the pilot job (step 0) of *pilot_dir*, or reuse the one an earlier launch submitted.

        A pilot recorded as submitted, completed or fetched by an earlier launch
        is not submitted again; it is waited for or fetched as needed, and the
        values it ran with are read from its own records: the step count
        (``[section] num_mcmc_steps``) and the walkers per process
        (``[control] number_of_walkers``) from its input file, the MPI process
        count from its job record (``num_mpi``, written at submission), and the
        measurement steps its error bar is computed from from
        *count_measurements*.  The current ``pilot_steps``, walkers and
        ``pilot_queue_label`` do not apply to it.  A pilot whose records lack
        any of these values (an input file that is gone or is of another mode,
        a job submitted by a version that did not record ``num_mpi``, or a
        checkpoint whose measurement count cannot be read) is not reused: once
        it has finished, its job record is set to ``cancelled`` and a new pilot
        is submitted with the current settings.

        Args:
            pilot_dir (str):
                Directory of the pilot job.
            section (str):
                TOML section holding ``num_mcmc_steps`` (``"mcmc"``, ``"vmc"``,
                ``"lrdmc-tau"`` or ``"lrdmc-bra"``).
            write_input (callable):
                ``write_input(path)`` writes the input of a new pilot with the
                current settings.
            count_measurements (callable):
                ``count_measurements(parameters)`` returns the measurement steps
                the error bar of the finished pilot with input *parameters* is
                computed from, or *None* when they cannot be established.

        Returns:
            _PilotRun: The pilot and the values it ran with.

        Raises:
            RuntimeError: A new pilot left no input values or no measurement count.
        """
        recorded = get_job_by_step(pilot_dir, 0)
        status = recorded.get("status")
        if status in ("fetched", "submitted", "completed"):
            input_file = recorded["input_file"]
            output_file = recorded["output_file"]
            if status == "fetched":
                logger.info(f"  {input_file}: pilot already fetched. Not submitted again.")
            else:
                logger.info(f"  {input_file}: pilot already {status}. Resuming...")
            pilot_t0 = time.monotonic()
            await self._submit_and_wait(
                input_file,
                output_file,
                work_dir=pilot_dir,
                queue_label=self.pilot_queue_label,
                step=0,
                run_id=recorded.get("run_id", ""),
            )
            wall_sec = time.monotonic() - pilot_t0
            num_mpi = get_job(pilot_dir, input_file).get("num_mpi")
            values = _pilot_values(os.path.join(pilot_dir, input_file), section)
            measurement_steps = count_measurements(values[0]) if values is not None else None
            if values is not None and isinstance(num_mpi, int) and measurement_steps is not None:
                parameters, num_steps, num_walkers = values
                logger.info(
                    f"  {input_file}: reused with the values it ran with: {num_steps} steps "
                    f"({measurement_steps} measurement steps), {num_walkers} walkers x {num_mpi} MPI processes."
                )
                return _PilotRun(
                    input_file, output_file, parameters, num_steps, measurement_steps, num_walkers, num_mpi, wall_sec
                )
            logger.warning(
                f"  {input_file}: the pilot job does not record the steps, walkers per process, MPI processes "
                f"and measurement steps it ran with; it is not reused. Submitting a new pilot."
            )
            update_job(pilot_dir, input_file, status="cancelled")

        run_id = self._new_run_id()
        input_file = self._input_filename(0, run_id)
        output_file = self._output_filename(0, run_id)
        input_path = os.path.join(pilot_dir, input_file)
        write_input(input_path)
        num_mpi = get_num_mpi(load_queue_data(self.server_machine_name, self.pilot_queue_label))
        logger.info(f"  {input_file}: new pilot (queue: {self.pilot_queue_label}, {num_mpi} MPI processes)")
        pilot_t0 = time.monotonic()
        await self._submit_and_wait(
            input_file, output_file, work_dir=pilot_dir, queue_label=self.pilot_queue_label, step=0, run_id=run_id
        )
        wall_sec = time.monotonic() - pilot_t0
        values = _pilot_values(input_path, section)
        if values is None:
            raise RuntimeError(
                f"The pilot input {input_path} has no [{section}] num_mcmc_steps or [control] number_of_walkers."
            )
        parameters, num_steps, num_walkers = values
        measurement_steps = count_measurements(parameters)
        if measurement_steps is None:
            raise RuntimeError(
                f"The pilot {input_file} in {pilot_dir} left no readable count of measurement steps: "
                f"no checkpoint, a checkpoint without its step counter, or no step after the discarded "
                f"warm-up (and collection) steps. Cannot estimate the production steps."
            )
        return _PilotRun(input_file, output_file, parameters, num_steps, measurement_steps, num_walkers, num_mpi, wall_sec)


class _EstimatorWorkflow(Workflow):
    """Base of the workflows whose energy and forces ``jqmc-tool`` estimates from the checkpoint.

    :class:`~jqmc_workflow.mcmc_workflow.MCMC_Workflow` and
    :class:`~jqmc_workflow.lrdmc_workflow.LRDMC_Workflow` post-process their
    runs identically, apart from the ``jqmc-tool`` subcommand and the binning
    options:

    * the energy (and the passive MPC correction) is
      ``jqmc-tool <subcommand> compute-energy <restart_chk> <options>``, and
      the forces, when the run did not report them, are
      ``jqmc-tool <subcommand> compute-force <restart_chk> <options>``; each
      result is the one record the invocation appends to
      ``jqmc_tool_output.jsonl`` in the job directory;
    * the energy is computed from the checkpoint each time it is needed;
      it is not cached in ``workflow_state.toml``;
    * the forces, the stress tensor and the pressure of a run are read from
      ``jqmc_output.jsonl``.

    A subclass sets :attr:`_tool_subcommand` and implements
    :meth:`_estimator_options`.
    """

    #: ``jqmc-tool`` subcommand of the driver (``"mcmc"`` or ``"lrdmc"``).
    _tool_subcommand: str

    def _checkpoint_measurement_steps(self, work_dir: str) -> int | None:
        """Measurement steps of the restart checkpoint in *work_dir* that ``compute-energy`` bins.

        The checkpoint's step counter minus the steps ``compute-energy``
        discards with the current options: the warm-up steps (``-w``) and, for
        LRDMC, the weight-collection steps (``-c``)
        (:func:`~jqmc_workflow._error_estimator.read_accumulated_measurement_steps`).
        This is the count behind the error bar of the checkpoint, also for a
        run that stopped at ``max_time`` before its planned steps.

        Returns:
            int | None: The count, or *None* when there is no checkpoint, its
            counter cannot be read, or no step is left after the discarded ones.
        """
        restart_chk = self._find_restart_chk(work_dir)
        if restart_chk is None:
            return None
        options = dict(self._estimator_options())
        measured = read_accumulated_measurement_steps(
            os.path.join(work_dir, restart_chk),
            warmup=options["-w"],
            collect_steps=options.get("-c", 0),
        )
        if measured is None or measured <= 0:
            return None
        return measured

    def _estimator_options(self) -> tuple[tuple[str, int], ...]:
        """The binning options of ``compute-energy`` and ``compute-force``, in command-line order.

        Returns:
            One ``(flag, value)`` per option: the ``jqmc-tool`` flag (``-b``
            bin blocks, ``-w`` warmup steps and, for LRDMC, ``-c`` collect
            steps) and the workflow's current value.
        """
        raise NotImplementedError

    def _record_mpc_correction(self, dE_mpc: float | None, dE_mpc_error: float | None):
        """Publish the MPC correction into ``output_values`` when present.

        MPC is a passive, energy-only finite-size correction: ``energy``
        stays the pure-Ewald value and the consumer forms
        ``energy + dE_mpc`` itself, so the two error bars stay
        separable.  The keys are left absent for a run without MPC.

        Args:
            dE_mpc (float or None):
                ``dE_MPC`` from ``jqmc-tool <subcommand> compute-energy``.
            dE_mpc_error (float or None):
                Statistical error on the above.
        """
        if dE_mpc is None:
            return
        self.output_values["dE_mpc"] = dE_mpc
        self.output_values["dE_mpc_error"] = dE_mpc_error

    def _run_tool(self, command: str, restart_chk: str, work_dir: str) -> dict | None:
        """Run ``jqmc-tool <subcommand> <command> <restart_chk> <options>`` in *work_dir*.

        Args:
            command (str):
                ``"compute-energy"`` or ``"compute-force"``.
            restart_chk (str):
                Checkpoint filename (basename).
            work_dir (str):
                Directory in which to run the command.

        Returns:
            dict or None:
                The result record this invocation appended to
                ``jqmc_tool_output.jsonl``; *None* (logged) when
                ``jqmc-tool`` is not found or fails.

        Raises:
            RuntimeError:
                ``jqmc-tool`` succeeded but did not append exactly one
                ``<subcommand> <command>`` result record
                (:func:`~jqmc_workflow.output_parser.new_tool_record`).
        """
        cmd = ["jqmc-tool", self._tool_subcommand, command, restart_chk]
        for flag, value in self._estimator_options():
            cmd += [flag, str(value)]
        logger.info(f"  Running: {' '.join(cmd)}")
        count = tool_record_count(work_dir)
        try:
            subprocess.run(
                cmd,
                shell=False,
                capture_output=True,
                text=True,
                errors="replace",
                check=True,
                cwd=work_dir,
            )
        except FileNotFoundError as e:
            logger.error(f"{command}: '{cmd[0]}' not found on PATH ({e})")
            return None
        except subprocess.CalledProcessError as e:
            logger.error(f"{command} failed: {e.stderr}")
            return None
        return new_tool_record(work_dir, count, f"{self._tool_subcommand} {command}")

    def _compute_energy(self, restart_chk: str, work_dir: str, with_mpc: bool = False):
        """Run ``jqmc-tool <subcommand> compute-energy`` against *restart_chk*.

        Always invokes ``jqmc-tool`` so that the returned (energy, error)
        are those of the current checkpoint and post-processing settings.
        The values are read at full precision from the record that this
        invocation appends to ``jqmc_tool_output.jsonl`` in *work_dir*.
        MPC is a passive, energy-only finite-size correction, so ``energy``
        is the pure-Ewald value and the consumer forms ``energy + dE_mpc``
        itself -- keeping the two error bars separable.

        Args:
            restart_chk (str):
                Checkpoint filename (basename).
            work_dir (str):
                Directory in which to run the command.
            with_mpc (bool, optional):
                Also return the MPC finite-size correction (*None* when
                the run had ``mpc = false``).  Default *False* keeps the
                ``(energy, error)`` return shape.

        Returns:
            tuple:
                ``(energy, error)``, or ``(energy, error, dE_mpc,
                dE_mpc_error)`` when *with_mpc*.  All-*None* when the
                command is not found or fails.

        Raises:
            RuntimeError:
                The command succeeded but did not append exactly one
                ``<subcommand> compute-energy`` result record
                (:func:`~jqmc_workflow.output_parser.new_tool_record`).
        """
        record = self._run_tool("compute-energy", restart_chk, work_dir)
        if record is None:
            return (None, None, None, None) if with_mpc else (None, None)
        energy, error = record["energy"], record["energy_error"]
        if not with_mpc:
            return energy, error
        return energy, error, record["dE_mpc"], record["dE_mpc_error"]

    def _compute_force(self, restart_chk: str, work_dir: str, input_file: str | None = None):
        """Read the forces of the job *input_file* or run ``jqmc-tool <subcommand> compute-force``.

        When *input_file* is given, the forces are those of the job's run in
        ``jqmc_output.jsonl`` (``atomic_forces``).  Otherwise, or when that
        run has no forces, ``jqmc-tool`` computes them from *restart_chk* and
        they are read from the record it appends to ``jqmc_tool_output.jsonl``.

        Args:
            restart_chk (str):
                Checkpoint filename (basename).
            work_dir (str):
                Directory in which to run the command.
            input_file (str, optional):
                Input TOML (basename) of the ``jqmc`` job.

        Returns:
            list of dict or None:
                Each dict has keys ``label``, ``Fx``, ``Fx_err``,
                ``Fy``, ``Fy_err``, ``Fz``, ``Fz_err``.
                Returns *None* on failure.

        Raises:
            RuntimeError:
                ``jqmc-tool`` succeeded but did not append exactly one
                ``<subcommand> compute-force`` result record.
        """
        forces = None
        if input_file is not None:
            run = job_run(work_dir, input_file)
            forces = run["atomic_forces"] if run is not None else None
            if forces:
                logger.info(f"  Forces of the run of {input_file} (jqmc-tool skipped):")
        if not forces:
            record = self._run_tool("compute-force", restart_chk, work_dir)
            if record is None:
                return None
            forces = record["atomic_forces"]
        for f in forces or []:
            logger.info(
                f"  {f['label']:8s}"
                f" Fx={f['Fx']:+.6f}+-{f['Fx_err']:.6f}"
                f" Fy={f['Fy']:+.6f}+-{f['Fy_err']:.6f}"
                f" Fz={f['Fz']:+.6f}+-{f['Fz_err']:.6f}"
                f" Ha/bohr"
            )
        return forces

    def _compute_stress(self, work_dir: str, input_file: str | None = None):
        """Read the stress tensor and the pressure of the job *input_file*.

        Stress-only mirror of the fast path of :meth:`_compute_force`:
        ``jqmc-tool`` has no ``compute-stress`` subcommand, so the tables
        are those of the jqmc run in ``jqmc_output.jsonl``
        (``stress_tensor``, ``pressure``), present when the run was
        launched with ``compute_stress=True``.  For LRDMC both drivers,
        lrdmc-bra (GFMC_n) and lrdmc-tau (GFMC_t), write the same tables.

        Args:
            work_dir: Directory of the job.
            input_file: Input TOML (basename) of the ``jqmc`` job.  If
                *None*, the last run of *work_dir* that ended normally is
                used (covers re-estimation paths that don't track the
                per-step filename).

        Returns:
            ``(stress_dict, pressure_dict)`` -- either entry may be
            *None* if the corresponding table is absent, both when there
            is no such run.
        """
        if input_file is None:
            runs = finished_runs(work_dir)
            run = runs[-1] if runs else None
        else:
            run = job_run(work_dir, input_file)
        if run is None:
            return None, None
        stress, pressure = run["stress_tensor"], run["pressure"]
        name = run["input_parameters"]["input_file"]
        if stress is not None:
            logger.info(
                f"  Stress of the run of {name}: "
                f"sigma_xx={stress['sigma_xx']:+.6f}+-{stress['sigma_xx_err']:.6f} Ha/bohr^3, "
                f"sigma_yy={stress['sigma_yy']:+.6f}+-{stress['sigma_yy_err']:.6f} Ha/bohr^3, "
                f"sigma_zz={stress['sigma_zz']:+.6f}+-{stress['sigma_zz_err']:.6f} Ha/bohr^3"
            )
        if pressure is not None:
            logger.info(
                f"  Pressure of the run of {name}: P_hydro={pressure['P_hydro']:+.6f}+-{pressure['P_hydro_err']:.6f} Ha/bohr^3"
            )
        return stress, pressure

    def _update_force_and_stress(self, restart_chk: str, work_dir: str, input_file: str | None) -> None:
        """Compute requested observables for one input and record the available results.

        The caller owns the energy/checkpoint gate and the input selection.
        Forces are computed and recorded before stress and pressure.
        """
        if self.atomic_force:
            forces = self._compute_force(restart_chk, work_dir=work_dir, input_file=input_file)
            if forces is not None:
                self.output_values["forces"] = forces
        if self.compute_stress:
            stress, pressure = self._compute_stress(work_dir=work_dir, input_file=input_file)
            if stress is not None:
                self.output_values["stress"] = stress
            if pressure is not None:
                self.output_values["pressure"] = pressure


# ===================================================================
#  Container
# ===================================================================


class Container:
    """Run a :class:`Workflow` inside a dedicated project directory.

    ``Container`` is the standard wrapper used with the
    :class:`Launcher`.  It manages:

    * **Directory creation** -- a self-contained project directory is
      created under the current working directory.
    * **Input file copying** -- source files (or resolved
      :class:`FileFrom` references) are copied into the project dir.
    * **State tracking** -- a ``workflow_state.toml`` file records
      lifecycle status (``pending`` -> ``running`` -> ``completed``).
    * **Re-entrance** -- if the directory already exists with status
      ``completed``, the workflow is *not* re-run; outputs are read
      from the state file instead.

    Args:
        label (str):
            Human-readable label; also used as the key for dependency
            resolution in the :class:`Launcher`.
        dirname (str):
            Directory name to create (relative to CWD).
        input_files (list[str | FileFrom]):
            Files to copy into the project directory before launch.
            Items may be plain paths or :class:`FileFrom` objects.
        rename_input_files (list[str | None], optional):
            Entry *i* renames input *i*; a ``None`` entry or a missing
            trailing entry keeps the source basename.
        workflow (Workflow):
            The inner :class:`Workflow` instance to execute.

    Attributes:
        output_files (list[str]):
            Output filenames (populated after launch).
        output_values (dict):
            Scalar results from the inner workflow.
        status (str):
            Current status.
        project_dir (str):
            Absolute path to the project directory.

    Examples:
        Wrap a VMC optimization in its own directory::

            enc = Container(
                label="vmc-opt",
                dirname="01_vmc",
                input_files=["hamiltonian_data.h5"],
                workflow=VMC_Workflow(
                    server_machine_name="cluster",
                    num_opt_steps=10,
                    target_error=0.001,
                ),
            )
            status, files, values = enc.launch()

    See Also:
        Launcher : Execute multiple ``Container`` objects as a DAG.
        FileFrom : Reference an output file from another workflow.
    """

    def __init__(
        self,
        label: str | None = "workflow",
        dirname: str | None = "workflow",
        input_files: list | None = None,
        rename_input_files: list | None = None,
        workflow: Workflow | None = None,
    ):
        self.label = label
        self.dirname = dirname
        self.input_files = input_files or []
        self.rename_input_files = rename_input_files or []
        self.workflow = workflow or Workflow()

        # Output placeholders (populated after launch)
        self.output_files: list[str] = []
        self.output_values: dict = {}
        self.status = "init"
        self._bg_task: asyncio.Task | None = None

        # Directories
        self.root_dir = os.getcwd()
        self.project_dir = os.path.join(self.root_dir, self.dirname)

    # -- Preparation -----------------------------------------------

    def _prepare(self):
        """Create project dir, copy input files, write initial state.

        Re-entry behaviour: when ``existing_status`` is ``completed`` or
        ``running``, input files in *project_dir* are left intact and no
        new state is created.  ``async_launch`` will subsequently decide
        whether to short-circuit (default for ``completed``) or resume
        (when the inner workflow opts in via
        :meth:`Workflow.can_resume_after_completed`).
        """
        state = read_state(self.project_dir)
        existing_status = state.get("workflow", {}).get("status", "")

        if existing_status in ("completed", "running"):
            logger.info(
                f"[{self.label}] Existing project dir with status='{existing_status}' "
                f"found; will short-circuit or resume depending on workflow policy. "
                f"Delete project dir to force a clean restart."
            )
            return

        if os.path.isdir(self.project_dir):
            logger.info(f"[{self.label}] Project dir exists, ensuring input files are present.")
            self._ensure_input_files()
        else:
            logger.info(f"[{self.label}] Creating project dir: {self.project_dir}")
            os.makedirs(self.project_dir, exist_ok=False)
            self._copy_input_files()

        # Write state
        create_state(
            directory=self.project_dir,
            label=self.label,
            workflow_type=type(self.workflow).__name__,
            status="pending",
        )

    @staticmethod
    def _dst_basename(src: str, rename_list: list, index: int) -> str:
        """Compute the destination basename for the *index*-th input file.

        If *rename_list* has a non-``None`` entry at *index*, that value
        is used as the destination name; otherwise the source basename
        is preserved.
        """
        if index < len(rename_list) and rename_list[index] is not None:
            return os.path.basename(str(rename_list[index]))
        return os.path.basename(src)

    def _copy_input_files(self):
        """Copy input files into the project directory.

        Raises:
            FileNotFoundError:
                If a required input file or directory does not exist.
        """
        for i, src in enumerate(self.input_files):
            src = str(src)  # resolve pathlib objects
            # Resolve relative paths against root_dir
            if not os.path.isabs(src):
                src = os.path.join(self.root_dir, src)
            dst_name = self._dst_basename(src, self.rename_input_files, i)

            dst = os.path.join(self.project_dir, dst_name)

            if os.path.isfile(src):
                shutil.copy(src, dst)
            elif os.path.isdir(src):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                raise FileNotFoundError(f"[{self.label}] Required input not found: {src}")

    def _ensure_input_files(self):
        """Copy any missing input files into an existing project directory.

        Unlike :meth:`_copy_input_files`, this does *not* overwrite files
        that already exist in the project directory -- it only fills in
        the gaps (e.g. after a failed first run that created the
        directory but never completed the copy).
        """
        for i, src in enumerate(self.input_files):
            src = str(src)
            if not os.path.isabs(src):
                src = os.path.join(self.root_dir, src)
            dst_name = self._dst_basename(src, self.rename_input_files, i)
            dst = os.path.join(self.project_dir, dst_name)

            if os.path.exists(dst):
                continue  # already present

            if os.path.isfile(src):
                shutil.copy(src, dst)
                logger.info(f"[{self.label}] Copied missing input: {dst_name}")
            elif os.path.isdir(src):
                shutil.copytree(src, dst)
                logger.info(f"[{self.label}] Copied missing input dir: {dst_name}")
            else:
                raise FileNotFoundError(f"[{self.label}] Required input not found: {src}")

    def _validate_input_files(self, proj: str):
        """Verify that all files listed in ``input_files`` exist in *proj*.

        Only the entries in ``self.input_files`` (after rename) are
        checked.  Workflow-internal files (e.g. ``hamiltonian_file``)
        are **not** validated here because some workflows (e.g.
        ``WF_Workflow``) *produce* them rather than consume them.

        Raises:
            FileNotFoundError:
                With a clear message listing all missing files, raised
                *before* any job is submitted.
        """
        missing = []

        for i, src in enumerate(self.input_files):
            dst_name = self._dst_basename(str(src), self.rename_input_files, i)
            if not os.path.exists(os.path.join(proj, dst_name)):
                missing.append(dst_name)

        if missing:
            raise FileNotFoundError(
                f"[{self.label}] Required file(s) missing in '{self.dirname}/' "
                f"before workflow launch: {missing}. "
                f"Check that input_files and rename_input_files are "
                f"configured correctly."
            )

    def _compute_input_fingerprints(self) -> dict[str, dict]:
        """Return ``{basename: {sha256: hex_digest | "missing"}}`` per input file.

        For each entry in ``self.input_files``:

        * ``FileFrom`` / ``ValueFrom`` placeholders are skipped (they have
          no on-disk path yet -- Launcher resolves them before launch;
          direct ``.launch()`` may still hold placeholders).
        * Regular files are hashed in 1 MiB chunks.
        * Directories are hashed by walking their contents in sorted
          order -- each file's relative path and content are folded into
          the hash so the digest changes when any nested file changes.
        * Missing source paths are recorded as ``{"sha256": "missing"}``
          so that :meth:`_check_input_staleness` can distinguish
          "input never existed" from "input was deleted since last run".
        """
        fingerprints: dict[str, dict] = {}
        for i, src in enumerate(self.input_files):
            if _is_dependency(src):
                continue
            src = str(src)
            if not os.path.isabs(src):
                src = os.path.join(self.root_dir, src)
            key = self._dst_basename(src, self.rename_input_files, i)
            if os.path.isfile(src):
                h = hashlib.sha256()
                with open(src, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                fingerprints[key] = {"sha256": h.hexdigest()}
            elif os.path.isdir(src):
                # Walk deterministically (sorted dirs and files) so the
                # digest is reproducible across runs.  Folding the
                # relative path into the hash makes additions, removals,
                # and renames all visible.
                h = hashlib.sha256()
                for root, dirs, files in os.walk(src):
                    dirs.sort()
                    for name in sorted(files):
                        p = os.path.join(root, name)
                        rel = os.path.relpath(p, src).encode("utf-8", errors="replace")
                        h.update(rel)
                        h.update(b"\0")
                        try:
                            with open(p, "rb") as f:
                                for chunk in iter(lambda: f.read(1 << 20), b""):
                                    h.update(chunk)
                        except OSError:
                            # Unreadable entry -- fold a marker in so the
                            # digest still changes when readability flips.
                            h.update(b"<unreadable>")
                fingerprints[key] = {"sha256": h.hexdigest()}
            else:
                fingerprints[key] = {"sha256": "missing"}
        return fingerprints

    def _check_input_staleness(self, proj: str) -> bool:
        """Compare current input fingerprints against the recorded ones.

        Returns ``True`` if any input has changed (stale), ``False``
        if everything matches or no fingerprints were recorded.
        """
        recorded = get_input_fingerprints(proj)
        if not recorded:
            return False  # no fingerprints recorded -- cannot check
        current = self._compute_input_fingerprints()
        for name, cur_fp in current.items():
            rec_fp = recorded.get(name)
            if rec_fp is None:
                # New input file not in original -- treat as stale
                return True
            if cur_fp.get("sha256") != rec_fp.get("sha256"):
                logger.warning(
                    f"[{self.label}] Input '{name}' has changed since last run "
                    f"(sha256: {rec_fp.get('sha256', '?')[:12]}... -> {cur_fp.get('sha256', '?')[:12]}...)."
                )
                return True
        return False

    # -- Launch ----------------------------------------------------

    async def async_launch(self):
        proj = os.path.abspath(self.project_dir)

        self._prepare()

        # Check if already completed or running (resume)
        state = read_state(proj)
        prev_status = state.get("workflow", {}).get("status")

        if prev_status in ("completed", "running"):
            if self._check_input_staleness(proj):
                logger.warning(
                    f"[{self.label}] Inputs have changed since the previous run. "
                    f"Delete '{self.dirname}/' to re-run with the updated inputs."
                )

        if prev_status == "completed":
            if self.workflow.can_resume_after_completed(proj):
                logger.info(
                    f"[{self.label}] Previously 'completed' but workflow indicates "
                    f"the result can still be improved (target not yet met); resuming."
                )
            else:
                logger.info(f"[{self.label}] Already completed, no re-run.")
                self.status = WorkflowStatus.COMPLETED
                self._collect_outputs()
                # Record fingerprints even on short-circuit so the next
                # launch's staleness check has an up-to-date baseline.
                set_input_fingerprints(proj, self._compute_input_fingerprints())
                return self.status, self.output_files, self.output_values

        # Validate required files before running.  This may raise; do it
        # before updating the fingerprint baseline so that a failed
        # validation leaves the previous baseline intact.
        self._validate_input_files(proj)

        # Record input-file fingerprints after staleness check + validation
        # but before execution, so even interrupted runs have a baseline.
        set_input_fingerprints(proj, self._compute_input_fingerprints())

        # Run the workflow -- pass project_dir explicitly instead of
        # relying on os.chdir().
        update_status(proj, WorkflowStatus.RUNNING)
        self.workflow.project_dir = proj

        try:
            self.status, self.output_files, self.output_values = await self.workflow.async_launch()
        except Exception as e:
            set_error(proj, str(e))
            update_status(proj, WorkflowStatus.FAILED)
            raise

        # Write completion -- but only if the workflow did not fail.
        if self.status != WorkflowStatus.FAILED:
            # Run all post-completion validation checks in one place.
            # Post-hoc mode (target_error=None): only OK / FAILED are possible.
            status, error_msg = validate_completion(proj, self.output_values)
            if status == CompletionStatus.OK:
                result_fields = {}
                for k, v in self.output_values.items():
                    result_fields[f"result_{k}"] = v
                update_status(proj, WorkflowStatus.COMPLETED, **result_fields)
                # -- Post-completion cleanup --
                # Only run cleanup when the workflow is *truly* done, i.e.
                # ``can_resume_after_completed`` says no further runs would
                # help.  Otherwise restart.h5 / opt-step checkpoints would
                # be deleted while still being needed for the next resume
                # (e.g. when max_continuation was raised after exhausting
                # the original budget without meeting target_error).
                if not self.workflow.can_resume_after_completed(proj):
                    try:
                        self.workflow._cleanup_files()
                    except Exception as e:
                        logger.warning(f"[{self.label}] Cleanup failed (non-fatal): {e}")
                else:
                    logger.info(f"[{self.label}] Skipping cleanup: workflow may still be resumed (target not yet met).")
            else:
                logger.error(error_msg)
                self.status = WorkflowStatus.FAILED
                set_error(proj, error_msg)
                update_status(proj, WorkflowStatus.FAILED)
        else:
            error_msg = self.output_values.get("error", f"workflow returned status={self.status}")
            set_error(proj, error_msg)
            update_status(proj, WorkflowStatus.FAILED)
            logger.warning(f"[{self.label}] {error_msg}")

        return self.status, self.output_files, self.output_values

    # Files emitted by the workflow plumbing itself (state, generated
    # input TOMLs, submit scripts, scheduler stdout/stderr, accounting).
    # They are recorded in [[jobs]] / [workflow] and are not meaningful
    # downstream artefacts, so we exclude them from output_files.
    _INTERNAL_OUTPUT_PREFIXES = ("input_", "output_", "submit_", "job_", "job_accounting_")
    _INTERNAL_OUTPUT_FILES = ("workflow_state.toml", "workflow_state.toml.tmp")

    def _collect_outputs(self):
        """Re-collect output info from state file (for already-completed runs)."""
        state = read_state(self.project_dir)
        self.output_values = state.get("result", {})
        if os.path.isdir(self.project_dir):
            self.output_files = [
                f
                for f in sorted(os.listdir(self.project_dir))
                if os.path.isfile(os.path.join(self.project_dir, f))
                and f not in self._INTERNAL_OUTPUT_FILES
                and not f.startswith(self._INTERNAL_OUTPUT_PREFIXES)
            ]

    def launch(self):
        """Synchronous entry point: ``asyncio.run(self.async_launch())``.

        Not callable from an already-running event loop (e.g. Jupyter);
        use ``await self.async_launch()`` there, or install ``nest_asyncio``.
        """
        return asyncio.run(self.async_launch())

    # -- Phased execution (delegates to inner Workflow) ------------

    async def async_submit(self, action: str = "run") -> dict:
        """Start the container's workflow in the background.

        Prepares the project directory, copies input files, then
        starts the inner workflow via ``asyncio.Task``.  Use
        :meth:`async_poll` and :meth:`async_collect` to monitor
        and retrieve results.

        Args:
            action (str):
                Action name (e.g. ``"run_vmc"``).  Currently not
                validated by :class:`Container`.

        Returns:
            dict:
                ``{"status": "submitted", "label": ..., "project_dir": ...}``.
        """
        if self._bg_task is not None and not self._bg_task.done():
            raise RuntimeError(f"[{self.label}] Already submitted and still running.")
        self._bg_task = asyncio.create_task(self.async_launch())
        return {
            "status": "submitted",
            "label": self.label,
            "project_dir": self.project_dir,
        }

    async def async_poll(self) -> dict:
        """Check whether the container's workflow has completed.

        Returns:
            dict:
                Status dict with ``get_workflow_summary()`` when running.
        """
        if self._bg_task is None:
            return {"status": "not_submitted"}
        if not self._bg_task.done():
            summary = get_workflow_summary(self.project_dir) if self.project_dir else {}
            return {"status": "running", **summary}
        if self._bg_task.cancelled():
            return {"status": "cancelled"}
        if self._bg_task.exception() is not None:
            return {"status": "failed", "error": str(self._bg_task.exception())}
        return {"status": "completed"}

    async def async_collect(self) -> dict:
        """Collect results from the completed container workflow.

        Returns:
            dict:
                ``{"status": ..., "label": ..., "output_files": [...],
                **output_values}``.

        Raises:
            RuntimeError:
                If not submitted, cancelled, or still running.
            Exception:
                Re-raises the original exception if the workflow failed.
        """
        if self._bg_task is None:
            raise RuntimeError(f"[{self.label}] Not submitted. Call async_submit() first.")
        if not self._bg_task.done():
            raise RuntimeError(f"[{self.label}] Still running. Call async_poll() to check.")
        if self._bg_task.cancelled():
            raise RuntimeError(f"[{self.label}] Workflow was cancelled before completion.")
        exc = self._bg_task.exception()
        if exc is not None:
            raise exc
        status, output_files, output_values = self._bg_task.result()
        return {
            "status": status,
            "label": self.label,
            "output_files": output_files,
            **output_values,
        }
