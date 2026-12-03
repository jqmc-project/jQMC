"""Automatic MCMC relaunch must validate fetched failures before using old statistics."""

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
import os

import h5py
import pytest
import toml

from jqmc_workflow.mcmc_workflow import MCMC_Workflow
from jqmc_workflow.state import STATE_FILENAME, WorkflowStatus, add_job, read_state
from tests.test_jqmc_workflow._jqmc_output_records import write_jqmc_run

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]


def _fetched_pilot(estimated_steps):
    """The pilot stage of a relaunch whose pilot job is already fetched: it submits nothing and returns its estimate."""

    async def estimate(_work_dir):
        return estimated_steps

    return estimate


@pytest.mark.parametrize("dt", [2.0, "auto"], ids=["fixed-Dt", "auto-Dt"])
@pytest.mark.parametrize("target_reached", [False, True], ids=["continue", "target-met"])
@pytest.mark.parametrize("failed_continuation", [False, True], ids=["normal", "floating-point-error"])
def test_auto_relaunch_validates_fetched_continuation_before_reusing_checkpoint(
    tmp_path, target_reached, failed_continuation, dt
):
    """An abnormal fetched continuation cannot be hidden by its predecessor's finite checkpoint."""
    work_dir = str(tmp_path)
    # The failed continuation did not replace the last healthy checkpoint.
    with h5py.File(tmp_path / "restart.h5", "w") as checkpoint:
        checkpoint.create_group("rank_0/driver_config").attrs["mcmc_counter"] = 20
    for step in (1, 2):
        # The failed continuation stopped with a FloatingPointError: an error record, no end record.
        write_jqmc_run(tmp_path, f"mcmc_{step}.toml", final="error" if step == 2 and failed_continuation else "end")
        add_job(work_dir, f"mcmc_{step}.toml", f"mcmc_{step}.out", f"job-{step}", "local", status="fetched", step=step)
    error = 0.0001 if target_reached else 0.1
    workflow = MCMC_Workflow(max_continuation=3, target_error=0.001, mpc=False, Dt=dt)
    workflow.project_dir = work_dir
    workflow._estimate_steps_from_pilot = _fetched_pilot(10)
    submissions = []
    calibrations = []

    async def calibrate(_work_dir):
        calibrations.append("Dt")
        workflow.Dt = 2.0

    async def submit(input_file, output_file, **kwargs):
        step = int(kwargs["step"])
        submissions.append(step)
        write_jqmc_run(tmp_path, input_file)
        add_job(work_dir, input_file, output_file, f"job-{step}", "local", status="fetched", step=step)

    workflow._submit_and_wait = submit
    workflow._run_dt_calibration = calibrate
    workflow._compute_energy = lambda *_args, **_kwargs: (-1.0, error, None, None)
    status, _, values = asyncio.run(workflow.run())
    if failed_continuation:
        assert calibrations == []
        assert submissions == []
        assert status == WorkflowStatus.FAILED
        assert "Abnormal termination" in values["error"]
        assert "mcmc_2.toml" in values["error"]
        assert "FloatingPointError" in values["error"]
    else:
        assert calibrations == (["Dt"] if dt == "auto" else [])
        assert status == WorkflowStatus.COMPLETED
        assert submissions == ([] if target_reached else [3])


def test_auto_relaunch_fetches_a_job_that_completed_before_it_was_fetched(tmp_path):
    """A job recorded as completed but not fetched yet is fetched on relaunch, not judged abnormal."""
    work_dir = str(tmp_path)
    with h5py.File(tmp_path / "restart.h5", "w") as checkpoint:
        checkpoint.create_group("rank_0/driver_config").attrs["mcmc_counter"] = 10
    write_jqmc_run(tmp_path, "mcmc_1.toml")
    add_job(work_dir, "mcmc_1.toml", "mcmc_1.out", "job-1", "local", status="fetched", step=1)
    # The remote run of step 2 finished, but the workflow stopped before fetching it.
    add_job(work_dir, "mcmc_2.toml", "mcmc_2.out", "job-2", "local", status="completed", step=2)
    workflow = MCMC_Workflow(max_continuation=2, target_error=0.001, mpc=False, Dt=2.0)
    workflow.project_dir = work_dir
    workflow._estimate_steps_from_pilot = _fetched_pilot(10)
    fetched = []

    async def submit(input_file, output_file, **kwargs):
        # The resume path of a completed job only fetches its outputs.
        fetched.append(input_file)
        write_jqmc_run(tmp_path, input_file)
        add_job(work_dir, input_file, output_file, "job-2", "local", status="fetched", step=int(kwargs["step"]))

    workflow._submit_and_wait = submit
    # The local checkpoint before the fetch is that of step 1 (error above target);
    # after step 2 is fetched the target is met.
    workflow._compute_energy = lambda *_args, **_kwargs: (-1.0, 0.0001 if fetched else 0.1, None, None)
    status, _, values = asyncio.run(workflow.run())
    assert fetched == ["mcmc_2.toml"]
    assert status == WorkflowStatus.COMPLETED, values.get("error")


def test_auto_relaunch_takes_the_energy_from_the_checkpoint_not_a_recorded_value(tmp_path):
    """A relaunch reports the energy of the current checkpoint, not one recorded in workflow_state.toml.

    The state file carries an older energy of -1 Ha with its error, the checkpoint's
    measurement counter and the workflow's binning options (the legacy ``last_*`` keys).
    The checkpoint in the directory now evaluates to -2 Ha. The relaunch must evaluate
    the checkpoint and report -2 Ha.
    """
    work_dir = str(tmp_path)
    with h5py.File(tmp_path / "restart.h5", "w") as checkpoint:
        checkpoint.create_group("rank_0/driver_config").attrs["mcmc_counter"] = 20
    write_jqmc_run(tmp_path, "mcmc_1.toml")
    add_job(work_dir, "mcmc_1.toml", "mcmc_1.out", "job-1", "local", status="fetched", step=1)
    # The [estimation] table that an older version wrote.
    state = read_state(work_dir)
    state["estimation"] = dict(
        estimated_steps=20,
        last_energy=-1.0,
        last_energy_error=0.0001,
        accumulated_measurement_steps=20,
        last_num_mcmc_bin_blocks=5,
        last_num_mcmc_warmup_steps=0,
    )
    with open(os.path.join(work_dir, STATE_FILENAME), "w") as f:
        toml.dump(state, f)
    workflow = MCMC_Workflow(
        max_continuation=2, target_error=0.001, mpc=False, Dt=2.0, num_mcmc_bin_blocks=5, num_mcmc_warmup_steps=0
    )
    workflow.project_dir = work_dir
    workflow._estimate_steps_from_pilot = _fetched_pilot(20)
    evaluated = []

    def checkpoint_energy(restart_chk, *_args, **_kwargs):
        evaluated.append(restart_chk)
        return -2.0, 0.0001, None, None

    async def submit(*_args, **_kwargs):
        raise AssertionError("the target is met; no continuation may be submitted")

    workflow._submit_and_wait = submit
    workflow._compute_energy = checkpoint_energy
    status, _, values = asyncio.run(workflow.run())
    assert status == WorkflowStatus.COMPLETED, values.get("error")
    assert evaluated, "the checkpoint energy was never evaluated"
    assert values["energy"] == -2.0
