"""A relaunched automatic workflow sizes its first production run from the pilot it actually uses.

The pilot of the automatic VMC, MCMC and LRDMC workflows estimates the steps of
the first production run from the pilot error bar and ``target_error``. Each
test launches a workflow whose pilot finishes and whose first production job
is interrupted before it is recorded, then relaunches the same project with
one setting changed. The production input written by the relaunch must carry
the step count of the CLT scaling, computed here by hand (an independent
reference, not the workflow's estimator):

* a tighter ``target_error``: the count for the new target;
* a changed pilot length, pilot queue (another label, or the same label with
  more MPI processes in ``queue_data.toml``) or walkers per process: the
  count from the pilot that was actually run and reused, with the production
  walker population of the relaunch;
* a pilot whose job record does not say how many MPI processes it ran with
  (written by an earlier version): the pilot is run again with the current
  settings, and the count comes from that new pilot.

An MCMC or LRDMC pilot that stops at ``max_time`` before its planned steps
leaves a checkpoint with fewer measurement steps; its error bar comes from
those steps, so the count does too, on the first launch and on a relaunch. The
measurement steps of a checkpoint are its step counter minus the discarded
warm-up steps and, for LRDMC, the weight-collection steps. A pilot whose
checkpoint has no readable step counter is run again.

The jobs go through the workflow's own ``_submit_and_wait`` with a stand-in
for ``JobSubmission`` that runs nothing; the job records are written by the
workflow. The pilot error bar of the stand-in follows the CLT,
``error^2 x measurement steps x walkers x MPI processes = _C2``, so every
pilot length, completed length and population gives the same production count
when the error, the measurement steps and the population of one pilot are
combined.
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
import math
import os
from types import SimpleNamespace

import h5py
import pytest
import toml

from jqmc_workflow._job import load_queue_data
from jqmc_workflow.lrdmc_workflow import LRDMC_Workflow
from jqmc_workflow.mcmc_workflow import MCMC_Workflow
from jqmc_workflow.state import read_state
from jqmc_workflow.vmc_workflow import VMC_Workflow
from tests.test_jqmc_workflow._jqmc_output_records import write_jqmc_run

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

# error^2 x measurement steps x walkers x MPI processes of every stand-in pilot:
# 100 measurement steps of 4 walkers on 1 MPI process give an error of 2^-8.
# Powers of two keep (pilot error / target error)^2 exact.
_C2 = 100 * 4 * 2.0**-16
_FIRST_TARGET = 2.0**-9
_RELAUNCH_TARGET = 2.0**-10

# The pilot queues of queue_data.toml: "default" (also production) and "pilot"
# with 1 MPI process, "four" with 4.
_QUEUES = """
[pilot]
submit_template = "submit_template.sh"
num_cores = 1
max_job_submit = 100

[four]
submit_template = "submit_template.sh"
num_cores = 4
max_job_submit = 100
"""


class _Interrupted(Exception):
    """The driver stopped while the first production job was being submitted."""


class _Cluster:
    """Runs the jobs of one test: pilots finish at once, the first production job stops the driver.

    A pilot writes its error bar, from the CLT with its own input (warm-up,
    collection steps, walkers), the steps it completed and the MPI processes of
    its queue, into its checkpoint (MCMC, LRDMC) or into the last optimization
    step of its jqmc run (VMC). An MCMC or LRDMC pilot completes its planned
    steps, or ``stop_at`` steps when that is set (a stop at ``max_time``); its
    checkpoint records the completed steps as its step counter. A VMC
    optimization step always completes its sampling.
    """

    def __init__(self, job_type, section, warmup_key):
        self.job_type = job_type
        self.section = section
        self.warmup_key = warmup_key
        self.stop_at = None
        self.production_steps = []

    def run(self, work_dir, input_file, num_mpi):
        params = toml.load(os.path.join(work_dir, input_file))
        if not os.path.basename(work_dir).startswith("_pilot"):
            self.production_steps.append(params[self.section]["num_mcmc_steps"])
            raise _Interrupted
        section = params[self.section]
        completed = section["num_mcmc_steps"]
        if self.job_type != "vmc" and self.stop_at is not None:
            completed = min(completed, self.stop_at)
        # Measurement steps: completed steps minus warm-up and (LRDMC) weight-collection steps.
        measured = completed - section[self.warmup_key] - section.get("num_gfmc_collect_steps", 0)
        error = math.sqrt(_C2 / (measured * params["control"]["number_of_walkers"] * num_mpi))
        if self.job_type == "vmc":
            steps = [{"energy": -1.0, "energy_error": 2 * error}, {"energy": -1.0, "energy_error": error}]
            write_jqmc_run(work_dir, input_file, "vmc", steps=steps)
        else:
            with h5py.File(os.path.join(work_dir, "restart.h5"), "w") as checkpoint:
                checkpoint.create_group("rank_0/driver_config").attrs["mcmc_counter"] = completed
                checkpoint.attrs["energy_error"] = error
            write_jqmc_run(work_dir, input_file, self.job_type)
        return True, "pilot-job"


class _Job:
    """Stand-in for JobSubmission: runs the job on the _Cluster with the MPI processes of its queue."""

    def __init__(self, cluster, queue_label, input_file):
        self.cluster = cluster
        self.queue_data = load_queue_data("local-test", queue_label)
        self.input_file = input_file
        self.server_machine = SimpleNamespace(queuing=False)
        self.job_number = None
        self.max_job_submit = 100

    def generate_script(self, submission_script, work_dir=None):
        pass

    def job_submit(self, submission_script, from_objects=None, work_dir=None):
        return self.cluster.run(work_dir, self.input_file, self.queue_data["num_cores"])

    def jobcheck(self):
        return False

    def job_acct(self):
        return None

    def fetch_job(self, **kwargs):
        pass

    def _close_ssh(self):
        pass


def _launch(workflow, work_dir, cluster):
    """Run *workflow* in *work_dir* until its first production job; return that job's step count."""
    workflow.project_dir = str(work_dir)
    workflow._make_job = lambda input_file, output_file, queue_label=None, run_id="": _Job(
        cluster, queue_label or workflow.queue_label, input_file
    )
    if not isinstance(workflow, VMC_Workflow):
        # jqmc-tool compute-energy on the pilot checkpoint returns the pilot error bar.
        def compute_energy(restart_chk, work_dir, with_mpc=False):
            with h5py.File(os.path.join(work_dir, restart_chk), "r") as checkpoint:
                error = float(checkpoint.attrs["energy_error"])
            return (-1.0, error, None, None) if with_mpc else (-1.0, error)

        workflow._compute_energy = compute_energy
    before = len(cluster.production_steps)
    with pytest.raises(_Interrupted):
        asyncio.run(workflow.run())
    assert len(cluster.production_steps) == before + 1
    return cluster.production_steps[-1]


def _mcmc(target_error=_FIRST_TARGET, pilot_steps=120, pilot_queue_label=None, number_of_walkers=4):
    return MCMC_Workflow(
        server_machine_name="local-test",
        queue_label="default",
        pilot_queue_label=pilot_queue_label,
        target_error=target_error,
        pilot_steps=pilot_steps,
        number_of_walkers=number_of_walkers,
        num_mcmc_warmup_steps=20,
        num_mcmc_bin_blocks=10,
        max_continuation=2,
        mpc=False,
    )


def _lrdmc(mode):
    def workflow(target_error=_FIRST_TARGET, pilot_steps=130, pilot_queue_label=None, number_of_walkers=4):
        extra = {"num_projection_per_measurement": 40} if mode == "lrdmc-bra" else {}
        return LRDMC_Workflow(
            server_machine_name="local-test",
            queue_label="default",
            pilot_queue_label=pilot_queue_label,
            target_error=target_error,
            pilot_steps=pilot_steps,
            number_of_walkers=number_of_walkers,
            num_gfmc_warmup_steps=25,
            num_gfmc_collect_steps=5,
            num_gfmc_bin_blocks=10,
            max_continuation=2,
            mpc=False,
            **extra,
        )

    return workflow


def _vmc(target_error=_FIRST_TARGET, pilot_steps=120, pilot_queue_label=None, number_of_walkers=4):
    return VMC_Workflow(
        server_machine_name="local-test",
        queue_label="default",
        pilot_queue_label=pilot_queue_label,
        target_error=target_error,
        pilot_mcmc_steps=pilot_steps,
        pilot_vmc_steps=2,
        number_of_walkers=number_of_walkers,
        num_mcmc_warmup_steps=20,
        num_mcmc_bin_blocks=10,
        num_opt_steps=20,
    )


# (workflow factory, _Cluster arguments, first pilot steps, warm-up steps,
# warm-up plus collection steps, pilot directory). Each first pilot has 100
# measurement steps: MCMC, VMC 120 - 20; LRDMC 130 - 25 warm-up - 5 collection.
_WORKFLOWS = {
    "mcmc": (_mcmc, ("mcmc", "mcmc", "num_mcmc_warmup_steps"), 120, 20, 20, "_pilot"),
    "lrdmc-gfmc_t": (_lrdmc("lrdmc-tau"), ("lrdmc-tau", "lrdmc-tau", "num_gfmc_warmup_steps"), 130, 25, 30, "_pilot_b"),
    "lrdmc-gfmc_n": (_lrdmc("lrdmc-bra"), ("lrdmc-bra", "lrdmc-bra", "num_gfmc_warmup_steps"), 130, 25, 30, "_pilot_b"),
    "vmc": (_vmc, ("vmc", "vmc", "num_mcmc_warmup_steps"), 120, 20, 20, "_pilot"),
}


def test_mcmc_relaunch_estimates_production_steps_for_the_new_target_error(tmp_path, local_machine_with_queue):
    """A relaunch with a tighter target_error writes the step count of the new target, not of the first launch."""
    cluster = _Cluster("mcmc", "mcmc", "num_mcmc_warmup_steps")
    # (120 - 20) measurement steps x (pilot error / target)^2, plus 20 warm-up steps.
    assert _launch(_mcmc(_FIRST_TARGET), tmp_path, cluster) == 100 * 4 + 20
    assert _launch(_mcmc(_RELAUNCH_TARGET), tmp_path, cluster) == 100 * 16 + 20


def test_lrdmc_relaunch_estimates_production_steps_for_the_new_target_error(tmp_path, local_machine_with_queue):
    """A relaunch with a tighter target_error writes the step count of the new target, not of the first launch."""
    cluster = _Cluster("lrdmc-tau", "lrdmc-tau", "num_gfmc_warmup_steps")
    workflow = _lrdmc("lrdmc-tau")
    # (130 - 25 - 5) measurement steps x (pilot error / target)^2, plus 25 warm-up steps.
    assert _launch(workflow(_FIRST_TARGET), tmp_path, cluster) == 100 * 4 + 25
    assert _launch(workflow(_RELAUNCH_TARGET), tmp_path, cluster) == 100 * 16 + 25


def test_vmc_relaunch_estimates_mcmc_steps_for_the_new_target_error(tmp_path, local_machine_with_queue):
    """A relaunch with a tighter target_error writes the MCMC steps per opt step of the new target."""
    cluster = _Cluster("vmc", "vmc", "num_mcmc_warmup_steps")
    # The error bar of the last pilot optimization step drives the estimate.
    # (120 - 20) measurement steps x (pilot error / target)^2, plus 20 warm-up steps.
    assert _launch(_vmc(_FIRST_TARGET), tmp_path, cluster) == 100 * 4 + 20
    assert _launch(_vmc(_RELAUNCH_TARGET), tmp_path, cluster) == 100 * 16 + 20


def _edit_pilot_queue(setting_dir, num_cores):
    """Set the MPI processes of the queue "pilot" in queue_data.toml."""
    path = setting_dir / "local-test" / "queue_data.toml"
    data = toml.load(path)
    data["pilot"]["num_cores"] = num_cores
    path.write_text(toml.dumps(data))


def _forget_pilot_mpi(pilot_dir):
    """Drop num_mpi from the pilot job record, as a state file of an earlier version has it."""
    path = os.path.join(pilot_dir, "workflow_state.toml")
    state = read_state(pilot_dir)
    for job in state["jobs"]:
        job.pop("num_mpi", None)
    with open(path, "w") as f:
        toml.dump(state, f)


# The relaunch changes one setting; target_error stays 2^-9. Expected production
# count by hand, with the production population W of the relaunch (walkers x MPI
# processes) and the CLT constant of the pilots: 100 x 4 x 2^-16 / (2^-18 x W)
# measurement steps, plus the warm-up steps.
_RELAUNCH_CASES = {
    # The first pilot (MCMC, VMC: 120 steps; LRDMC: 130) is reused, not the
    # shorter or longer one: 100 x (2^-8 / 2^-9)^2 = 400, W = 4.
    "pilot_steps shortened by 50": dict(change={"pilot_steps": -50}, measured=400),
    "pilot_steps lengthened by 100": dict(change={"pilot_steps": +100}, measured=400),
    # The 1-MPI pilot is reused; production stays at 4 walkers x 1 MPI process.
    "pilot queue 1 -> 4 MPI (other label)": dict(change={"pilot_queue_label": "four"}, measured=400),
    "pilot queue 1 -> 4 MPI (queue_data.toml edited)": dict(change={"edit_pilot_queue": 4}, measured=400),
    # The 4-walker pilot is reused; production has W = 8 walkers x 1 MPI: 400 x 4 / 8.
    "number_of_walkers 4 -> 8": dict(change={"number_of_walkers": 8}, measured=200),
    # The pilot record has no num_mpi: a pilot 75 steps shorter (25 measurement
    # steps) is run again, error sqrt(100 x 4 x 2^-16 / (25 x 4)) = 2^-7:
    # 25 x (2^-7 / 2^-9)^2 = 400, W = 4.
    "no num_mpi in pilot record, pilot_steps shortened by 75": dict(
        change={"forget_mpi": True, "pilot_steps": -75}, measured=400
    ),
}


@pytest.mark.parametrize("kind", sorted(_WORKFLOWS))
@pytest.mark.parametrize("case", sorted(_RELAUNCH_CASES))
def test_relaunch_estimate_uses_the_pilot_it_runs_with(tmp_path, tmp_jqmc_setting_dir, local_machine_with_queue, kind, case):
    """The relaunch combines the error, the step count and the population of one actual pilot."""
    factory, cluster_args, pilot_steps, warmup, _discarded, pilot_name = _WORKFLOWS[kind]
    change = _RELAUNCH_CASES[case]["change"]
    with open(tmp_jqmc_setting_dir / "local-test" / "queue_data.toml", "a") as f:
        f.write(_QUEUES)
    cluster = _Cluster(*cluster_args)
    project = tmp_path / "project"
    project.mkdir()
    first_queue = "pilot" if "edit_pilot_queue" in change else None

    # 100 measurement steps of 4 walkers x 1 MPI process: error 2^-8, 100 x 4 + warm-up.
    assert _launch(factory(pilot_steps=pilot_steps, pilot_queue_label=first_queue), project, cluster) == 400 + warmup

    kwargs = {"pilot_steps": pilot_steps + change.get("pilot_steps", 0), "pilot_queue_label": first_queue}
    if "pilot_queue_label" in change:
        kwargs["pilot_queue_label"] = change["pilot_queue_label"]
    if "number_of_walkers" in change:
        kwargs["number_of_walkers"] = change["number_of_walkers"]
    if "edit_pilot_queue" in change:
        _edit_pilot_queue(tmp_jqmc_setting_dir, change["edit_pilot_queue"])
    if change.get("forget_mpi"):
        _forget_pilot_mpi(str(project / pilot_name))

    assert _launch(factory(**kwargs), project, cluster) == _RELAUNCH_CASES[case]["measured"] + warmup


def _drop_step_counter(pilot_dir):
    """Remove the step counter from the pilot checkpoint, so its measurement steps cannot be read."""
    with h5py.File(os.path.join(pilot_dir, "restart.h5"), "a") as checkpoint:
        del checkpoint["rank_0/driver_config"].attrs["mcmc_counter"]


# The pilot stops at max_time after 25 measurement steps (MCMC: counter 45 with
# 20 warm-up steps; LRDMC: counter 55 with 5 collection and 25 warm-up steps),
# error sqrt(100 x 4 x 2^-16 / (25 x 4)) = 2^-7: 25 x (2^-7 / 2^-9)^2 = 400. A
# pilot that completes its planned steps has 100 measurement steps, error 2^-8:
# 100 x (2^-8 / 2^-9)^2 = 400.
_PILOT_STOPS = {"stopped at max_time after 25 measurement steps": 25, "all planned steps": None}


@pytest.mark.parametrize("kind", ["mcmc", "lrdmc-gfmc_t", "lrdmc-gfmc_n"])
@pytest.mark.parametrize("stop", sorted(_PILOT_STOPS))
def test_pilot_estimate_counts_the_measurement_steps_of_the_checkpoint(tmp_path, local_machine_with_queue, kind, stop):
    """The first launch and an unchanged relaunch size production from the steps the pilot completed."""
    factory, cluster_args, pilot_steps, warmup, discarded, _pilot_name = _WORKFLOWS[kind]
    cluster = _Cluster(*cluster_args)
    if _PILOT_STOPS[stop] is not None:
        cluster.stop_at = discarded + _PILOT_STOPS[stop]
    assert _launch(factory(pilot_steps=pilot_steps), tmp_path, cluster) == 400 + warmup
    assert _launch(factory(pilot_steps=pilot_steps), tmp_path, cluster) == 400 + warmup


@pytest.mark.parametrize("kind", ["mcmc", "lrdmc-gfmc_t", "lrdmc-gfmc_n"])
def test_pilot_without_a_readable_step_counter_is_run_again(tmp_path, local_machine_with_queue, kind):
    """A pilot whose checkpoint has lost its step counter is run again, and production is sized from the new pilot."""
    factory, cluster_args, pilot_steps, warmup, discarded, pilot_name = _WORKFLOWS[kind]
    cluster = _Cluster(*cluster_args)
    # The first pilot stops at max_time after 25 measurement steps: error 2^-7.
    cluster.stop_at = discarded + 25
    assert _launch(factory(pilot_steps=pilot_steps), tmp_path, cluster) == 400 + warmup
    _drop_step_counter(str(tmp_path / pilot_name))
    # The new pilot completes its 100 measurement steps: error 2^-8, 100 x 4 + warm-up.
    # The planned 100 steps with the first pilot's error 2^-7 would give 100 x 16 + warm-up.
    cluster.stop_at = None
    assert _launch(factory(pilot_steps=pilot_steps), tmp_path, cluster) == 400 + warmup
