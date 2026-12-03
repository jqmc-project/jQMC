"""Tests for jqmc_workflow.output_parser -- results of jqmc and jqmc-tool, and the jQMC log text parsers.

Layer 1 (pure unit): ``jqmc_output.jsonl`` / ``jqmc_tool_output.jsonl``
records in the layout of the jqmc writer, hand-crafted text fixtures
(mirroring real jqmc stdout format, documented in each parser's docstring)
and tmp_path-backed fake workflow directories.

Test class layout (expanded):
    TestParseUfloatShort      -- "+0.123(45)" / scientific notation parser
    TestParseForceTable       -- atomic-force table from jqmc-tool
    TestParseStressTable      -- Stress Tensor (sigma) table
    TestParsePressureTable    -- Pressure (P = -diag(sigma)) table
    TestParseRunMetadata      -- MPI / walkers / JAX backend / devices header
    TestParseVmcLogText       -- per-optimization-step VMC parser
    TestParseVmcOutput        -- VMC results of a work directory
    TestRunSelection          -- the jqmc_output.jsonl run of a job
    TestNetTimeSec            -- net sampling time of a run
    TestParseMcmcOutput       -- MCMC results of a work directory
    TestParseLrdmcOutput      -- LRDMC results of a work directory
    TestParseLrdmcExtOutput   -- a^2->0 extrapolation results
    TestParseInputParams      -- TOML input + restart.h5 -> Input_Parameters
    TestRepairForcesFromOutput
    TestInternalHelpers       -- _read_text / _tail / _find_*_files
    TestVmcOptimizerTimerLabel -- solver label of a real one-step VMC run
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

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import toml

from jqmc_workflow.output_parser import (
    _find_hamiltonian_h5,
    _find_input_files,
    _read_text,
    _tail,
    finished_runs,
    job_run,
    job_run_problem,
    net_time_sec,
    parse_input_params,
    parse_lrdmc_ext_output,
    parse_lrdmc_output,
    parse_mcmc_output,
    parse_vmc_output,
)
from tests.test_jqmc_workflow._jqmc_output_records import write_jqmc_run, write_tool_record

pytestmark = [pytest.mark.with_chdir]


# -- Helpers ---------------------------------------------------------


def _bootstrap_workflow_dir(
    directory: Path,
    output_file: str = "out.o",
    output_text: str = "",
    input_file: str = "input.toml",
    input_text: str = "",
    job_status: str = "fetched",
    step: int = 0,
    result_section: dict | None = None,
) -> None:
    """Create a fake workflow dir with workflow_state.toml + output + input files."""
    directory.mkdir(parents=True, exist_ok=True)
    if output_text:
        (directory / output_file).write_text(output_text)
    if input_text:
        (directory / input_file).write_text(input_text)
    state = {
        "workflow": {"label": "test", "type": "T", "status": "completed"},
        "jobs": [
            {
                "input_file": input_file,
                "output_file": output_file,
                "job_id": "1",
                "server_machine": "local",
                "status": job_status,
                "step": step,
            }
        ],
        "result": result_section or {},
    }
    (directory / "workflow_state.toml").write_text(toml.dumps(state))


# -- Tests -----------------------------------------------------------


class TestJaxEnvironmentEcho:
    """``jax.print_environment_info`` echoes ``JAX_*``/``XLA_*`` variables (issue #348)."""

    _BLOCK = textwrap.dedent(
        """\
        jax:    0.7.2
        platform: uname_result(system='Linux', release='5.15.0-43-generic')
        JAX_COMPILATION_CACHE_DIR=/tmp/runner/_work/_temp/jax-cache/gw0
        XLA_FLAGS=--xla_force_host_platform_device_count=2"""
    )

    @pytest.mark.light
    def test_environment_variables_are_recorded(self):
        from jqmc import _output_json

        printed = _output_json.jax_environment(self._BLOCK)
        assert str(printed) == self._BLOCK
        environment = printed.values
        assert environment["jax_environment_variables"] == {
            "JAX_COMPILATION_CACHE_DIR": "/tmp/runner/_work/_temp/jax-cache/gw0",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        }
        assert environment["xla_flags"] == "--xla_force_host_platform_device_count=2"

    @pytest.mark.light
    def test_logged_platform_omits_host_name_and_kernel(self, monkeypatch):
        """The logged environment keeps OS family and architecture, never the host name or kernel build."""
        import platform

        import jax

        from jqmc import _output_json
        from jqmc.jqmc_cli import _jax_environment_info

        host, release, build = "synthetic-host-7f3a", "9.9.9-synthetic-release", "#42 SMP synthetic-build"
        echoed = (
            "jax:    0.7.2\n"
            f"platform: uname_result(system='Linux', node='{host}', release='{release}', version='{build}', machine='x86_64')\n"
            "XLA_FLAGS=--xla_force_host_platform_device_count=2"
        )
        monkeypatch.setattr(jax, "print_environment_info", lambda return_string=False: echoed)
        logged = _jax_environment_info()
        for secret in (host, release, build):
            assert secret not in logged
        assert "jax:    0.7.2" in logged and "XLA_FLAGS=--xla_force_host_platform_device_count=2" in logged
        assert _output_json.jax_environment(logged).values["platform"] == f"{platform.system()} {platform.machine()}"


_METADATA = {
    "num_mpi_processes": 4,
    "num_walkers_per_process": 8,
    "jax_backend": "gpu",
    "jax_devices": ["CudaDevice(id=0)", "CudaDevice(id=1)", "CudaDevice(id=2)", "CudaDevice(id=3)"],
}


_VMC_STEPS = (
    {"step": 1, "energy": -16.61072, "energy_error": 0.00704, "signal_to_noise_ratio": 126.871, "net_time_sec": 9.72},
    {"step": 2, "energy": -16.62, "energy_error": 0.005, "net_time_sec": 8.0},
)


class TestParseVmcOutput:
    @pytest.mark.light
    def test_two_step_run_parsed(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path)
        write_jqmc_run(
            tmp_path,
            "input.toml",
            "vmc",
            steps=_VMC_STEPS,
            total_opt_steps=2,
            total_opt_time_sec=50.0,
            opt_timing_breakdown={"mcmc_run": 30.0, "get_E": 5.0},
            **_METADATA,
        )
        result = parse_vmc_output(str(tmp_path))
        assert len(result.steps) == 2
        assert result.steps[0].energy == -16.61072
        assert result.steps[0].signal_to_noise_ratio == 126.871
        assert result.total_opt_steps == 2
        assert result.total_opt_time_sec == pytest.approx(50.0)
        assert result.opt_timing_breakdown["mcmc_run"] == pytest.approx(30.0)
        assert result.opt_timing_breakdown["get_E"] == pytest.approx(5.0)
        # Metadata applied
        assert result.num_mpi_processes == 4
        assert result.jax_backend == "gpu"

    @pytest.mark.light
    def test_missing_directory_returns_empty(self, tmp_path):
        result = parse_vmc_output(str(tmp_path / "nope"))
        assert result.steps == []
        assert result.total_opt_steps is None

    @pytest.mark.light
    def test_optimized_hamiltonian_picks_highest_step(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path)
        write_jqmc_run(tmp_path, "input.toml", "vmc", steps=_VMC_STEPS)
        for step in (0, 5, 12, 3):
            (tmp_path / f"hamiltonian_data_opt_step_{step}.h5").touch()
        result = parse_vmc_output(str(tmp_path))
        assert result.optimized_hamiltonian.endswith("hamiltonian_data_opt_step_12.h5")

    @pytest.mark.light
    def test_optimized_hamiltonian_none_when_no_file(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path)
        write_jqmc_run(tmp_path, "input.toml", "vmc", steps=_VMC_STEPS)
        result = parse_vmc_output(str(tmp_path))
        assert result.optimized_hamiltonian is None

    @pytest.mark.light
    def test_restart_checkpoint_captured(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path)
        write_jqmc_run(tmp_path, "input.toml", "vmc", steps=_VMC_STEPS, restart_checkpoint="restart.h5")
        result = parse_vmc_output(str(tmp_path))
        assert result.restart_checkpoint == "restart.h5"

    @pytest.mark.light
    def test_stderr_tail_captured(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path)
        write_jqmc_run(tmp_path, "input.toml", "vmc", steps=_VMC_STEPS)
        (tmp_path / "stderr").write_text("warning: something\n" * 5)
        result = parse_vmc_output(str(tmp_path))
        assert "warning" in result.stderr_tail


class TestRunSelection:
    """The run of a job is its last run in jqmc_output.jsonl, used only when it has an end record."""

    @pytest.mark.light
    def test_run_without_end_record_is_not_used(self, tmp_path):
        """A killed run and its restart repeat step 1: only the restart, which ended, is read."""
        _bootstrap_workflow_dir(tmp_path, input_file="vmc_1.toml", step=1)
        write_jqmc_run(tmp_path, "vmc_1.toml", "vmc", final=None, steps=[{"step": 1, "energy": -1.0, "energy_error": 0.1}])
        write_jqmc_run(tmp_path, "vmc_1.toml", "vmc", steps=[{"step": 1, "energy": -2.0, "energy_error": 0.2}])
        assert [step.energy for step in parse_vmc_output(str(tmp_path)).steps] == [-2.0]
        # A last run without an end record leaves the job without a run.
        write_jqmc_run(tmp_path, "vmc_1.toml", "vmc", final=None, steps=[{"step": 2, "energy": -3.0, "energy_error": 0.3}])
        assert parse_vmc_output(str(tmp_path)).steps == []
        assert "no end record" in job_run_problem(str(tmp_path), "vmc_1.toml")

    @pytest.mark.light
    def test_only_runs_of_fetched_or_completed_jobs_are_used(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path, input_file="mcmc_1.toml", job_status="cancelled")
        write_jqmc_run(tmp_path, "mcmc_1.toml", acceptance_ratio=0.9)
        assert finished_runs(str(tmp_path)) == []
        assert parse_mcmc_output(str(tmp_path)).acceptance_ratio is None

    @pytest.mark.light
    def test_an_error_record_is_abnormal(self, tmp_path):
        write_jqmc_run(tmp_path, "mcmc_1.toml", final="error")
        assert job_run(str(tmp_path), "mcmc_1.toml") is None
        assert "FloatingPointError" in job_run_problem(str(tmp_path), "mcmc_1.toml")
        assert "jqmc wrote no jqmc_output.jsonl run for mcmc_2.toml" == job_run_problem(str(tmp_path), "mcmc_2.toml")

    @pytest.mark.light
    def test_the_run_is_found_by_the_input_file_jqmc_writes(self, tmp_path, monkeypatch):
        """The selection key is the input file as the jqmc writer records it."""
        from jqmc import _output_json as jsonl

        monkeypatch.chdir(tmp_path)
        session = jsonl.Session(writer=True)
        session.activate("mcmc", restart=False)
        session.record(jsonl.INPUT_FILE(input_file="mcmc_1.toml"))
        session.finish()
        assert job_run_problem(str(tmp_path), "mcmc_1.toml") is None


class TestNetTimeSec:
    """Net sampling time of a run: VMC sums its steps, MCMC and LRDMC have one value."""

    @pytest.mark.light
    def test_none_without_a_run(self, tmp_path):
        assert net_time_sec(job_run(str(tmp_path), "input.toml")) is None

    @pytest.mark.light
    @pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-bra", "lrdmc-tau"])
    def test_sampling_run_net_time(self, tmp_path, job_type):
        write_jqmc_run(tmp_path, "input.toml", job_type, net_time_sec=2832.326)
        assert net_time_sec(job_run(str(tmp_path), "input.toml")) == 2832.326

    @pytest.mark.light
    def test_vmc_sums_the_steps(self, tmp_path):
        steps = [{"step": i + 1, "net_time_sec": t} for i, t in enumerate((1.5, 2.5, 3.0))]
        write_jqmc_run(tmp_path, "input.toml", "vmc", steps=steps)
        assert net_time_sec(job_run(str(tmp_path), "input.toml")) == pytest.approx(7.0)

    @pytest.mark.light
    def test_none_when_not_recorded(self, tmp_path):
        write_jqmc_run(tmp_path, "input.toml", "mcmc")
        assert net_time_sec(job_run(str(tmp_path), "input.toml")) is None


class TestParseMcmcOutput:
    @pytest.mark.light
    def test_basic_fields_from_last_run(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path)
        write_jqmc_run(
            tmp_path,
            "input.toml",
            avg_walker_weight=0.799,
            acceptance_ratio=0.5146,
            total_time_sec=21.07,
            precompilation_time_sec=11.35,
            net_time_sec=9.72,
            restart_checkpoint="mcmc_restart.h5",
            **_METADATA,
        )
        result = parse_mcmc_output(str(tmp_path))
        assert result.avg_walker_weight == pytest.approx(0.799)
        assert result.acceptance_ratio == pytest.approx(0.5146)
        assert result.total_time_sec == pytest.approx(21.07)
        assert result.net_time_sec == pytest.approx(9.72)
        assert result.precompilation_time_sec == pytest.approx(11.35)
        assert result.restart_checkpoint == "mcmc_restart.h5"
        assert result.num_mpi_processes == 4

    @pytest.mark.light
    def test_energy_from_state_result_section(self, tmp_path):
        _bootstrap_workflow_dir(
            tmp_path,
            output_text="some output",
            result_section={"energy": -1.234, "energy_error": 1e-3},
        )
        result = parse_mcmc_output(str(tmp_path))
        assert result.energy == pytest.approx(-1.234)
        assert result.energy_error == pytest.approx(1e-3)  # tol-ok: golden parsed value from a text fixture, not a tolerance

    @pytest.mark.light
    def test_forces_stress_pressure_from_state(self, tmp_path):
        _bootstrap_workflow_dir(
            tmp_path,
            output_text="x",
            result_section={
                "forces": [{"label": "H", "Fx": 1.0}],
                "stress": {"sigma_xx": 0.1},
                "pressure": {"P_hydro": -0.1},
            },
        )
        result = parse_mcmc_output(str(tmp_path))
        assert result.atomic_forces == [{"label": "H", "Fx": 1.0}]
        assert result.stress_tensor == {"sigma_xx": 0.1}
        assert result.pressure == {"P_hydro": -0.1}

    @pytest.mark.light
    def test_hamiltonian_data_file_from_input_toml(self, tmp_path):
        input_text = '[control]\nhamiltonian_h5 = "ham.h5"\n'
        _bootstrap_workflow_dir(
            tmp_path,
            input_text=input_text,
            output_text="x",
        )
        result = parse_mcmc_output(str(tmp_path))
        assert result.hamiltonian_data_file == "ham.h5"

    @pytest.mark.light
    def test_missing_directory_returns_empty(self, tmp_path):
        result = parse_mcmc_output(str(tmp_path / "nope"))
        assert result.energy is None
        assert result.acceptance_ratio is None


class TestParseLrdmcOutput:
    @pytest.mark.light
    def test_basic_lrdmc_fields(self, tmp_path):
        _bootstrap_workflow_dir(tmp_path)
        write_jqmc_run(
            tmp_path,
            "input.toml",
            "lrdmc-tau",
            survived_walkers_ratio=0.952,
            avg_num_projections=123.0,
            total_time_sec=3000.0,
            precompilation_time_sec=167.674,
            net_time_sec=2832.326,
            restart_checkpoint="lrdmc.h5",
            **_METADATA,
        )
        result = parse_lrdmc_output(str(tmp_path))
        assert result.survived_walkers_ratio == pytest.approx(0.952)
        assert result.avg_num_projections == pytest.approx(123.0)
        assert result.total_time_sec == pytest.approx(3000.0)
        assert result.precompilation_time_sec == pytest.approx(167.674)
        assert result.net_time_sec == pytest.approx(2832.326)
        assert result.restart_checkpoint == "lrdmc.h5"

    @pytest.mark.light
    def test_missing_dir_returns_empty(self, tmp_path):
        result = parse_lrdmc_output(str(tmp_path / "nope"))
        assert result.net_time_sec is None

    @pytest.mark.light
    def test_energy_from_state(self, tmp_path):
        _bootstrap_workflow_dir(
            tmp_path,
            output_text="x",
            result_section={"energy": -2.5, "energy_error": 1e-4},
        )
        result = parse_lrdmc_output(str(tmp_path))
        assert result.energy == pytest.approx(-2.5)
        assert result.energy_error == pytest.approx(1e-4)  # tol-ok: golden parsed value from a text fixture, not a tolerance


class TestParseLrdmcExtOutput:
    @pytest.mark.light
    def test_extrapolated_energy_of_the_last_extrapolation_record(self, tmp_path):
        """The extrapolation directory has no jqmc jobs: the value is that of jqmc-tool's last record."""
        write_tool_record(tmp_path, "lrdmc extrapolate-energy", extrapolated_energy=-76.0, extrapolated_energy_error=0.1)
        write_tool_record(tmp_path, "lrdmc compute-energy", energy=-1.0, energy_error=0.5)
        write_tool_record(tmp_path, "lrdmc extrapolate-energy", extrapolated_energy=-76.4385, extrapolated_energy_error=0.0123)
        result = parse_lrdmc_ext_output(str(tmp_path))
        assert (result.extrapolated_energy, result.extrapolated_energy_error) == (-76.4385, 0.0123)

    @pytest.mark.light
    def test_no_extrapolated_energy_after_a_failed_last_extrapolation(self, tmp_path):
        """A failed last extrapolation is not hidden by the value of an earlier successful one."""
        write_tool_record(tmp_path, "lrdmc extrapolate-energy", extrapolated_energy=-76.125, extrapolated_energy_error=0.02)
        write_tool_record(tmp_path, "lrdmc extrapolate-energy", record_kind="error", exception="ValueError: fit failed")
        result = parse_lrdmc_ext_output(str(tmp_path))
        assert (result.extrapolated_energy, result.extrapolated_energy_error) == (None, None)

    @pytest.mark.light
    def test_per_alat_results_from_state(self, tmp_path):
        per_alat = [
            {"alat": 0.1, "energy": -1.0, "energy_error": 0.001},
            {"alat": 0.2, "energy": -0.99, "energy_error": 0.001},
        ]
        _bootstrap_workflow_dir(
            tmp_path,
            output_text="For a -> 0 bohr: E = -1.0 +- 0.001 Ha.\n",
            result_section={"per_alat_results": per_alat},
        )
        result = parse_lrdmc_ext_output(str(tmp_path))
        assert result.per_alat_results == per_alat

    @pytest.mark.light
    def test_missing_dir_returns_empty(self, tmp_path):
        result = parse_lrdmc_ext_output(str(tmp_path / "nope"))
        assert result.extrapolated_energy is None


class TestParseInputParams:
    @pytest.mark.light
    def test_parses_per_input(self, tmp_path):
        input_text = textwrap.dedent("""
            [control]
            job_type = "mcmc"
            hamiltonian_h5 = "ham.h5"

            [mcmc]
            num_mcmc_steps = 500
            Dt = 1.5
        """).strip()
        _bootstrap_workflow_dir(tmp_path, input_text=input_text, output_text="x")
        result = parse_input_params(str(tmp_path))
        assert len(result.per_input) == 1
        entry = result.per_input[0]
        assert entry["job_type"] == "mcmc"
        assert entry["control"]["job_type"] == "mcmc"
        assert entry["mcmc"]["num_mcmc_steps"] == 500
        # Defaults merged: Dt explicit, num_mcmc_warmup_steps default
        assert "num_mcmc_warmup_steps" in entry["mcmc"]

    @pytest.mark.light
    def test_missing_dir_returns_empty(self, tmp_path):
        result = parse_input_params(str(tmp_path / "nope"))
        assert result.per_input == []
        assert result.actual_opt_steps is None

    @pytest.mark.light
    def test_unknown_job_type_keeps_raw_section(self, tmp_path):
        input_text = textwrap.dedent("""
            [control]
            job_type = "custom_unknown"

            [custom_unknown]
            x = 1
        """).strip()
        _bootstrap_workflow_dir(tmp_path, input_text=input_text, output_text="x")
        result = parse_input_params(str(tmp_path))
        assert result.per_input[0]["custom_unknown"] == {"x": 1}


class TestInternalHelpers:
    @pytest.mark.light
    def test_read_text_returns_none_on_missing(self, tmp_path):
        assert _read_text(str(tmp_path / "missing")) is None

    @pytest.mark.light
    def test_read_text_round_trip(self, tmp_path):
        p = tmp_path / "x.txt"
        p.write_text("hello\n")
        assert _read_text(str(p)) == "hello\n"

    @pytest.mark.light
    def test_tail_returns_last_n_lines(self):
        text = "\n".join(str(i) for i in range(500))
        out = _tail(text, max_lines=10)
        assert out.splitlines()[-1] == "499"
        assert len(out.splitlines()) == 10

    @pytest.mark.light
    def test_tail_shorter_than_max_returns_full(self):
        text = "a\nb\nc\n"
        assert _tail(text, max_lines=10) == text

    @pytest.mark.light
    def test_find_input_files_filters_unfetched(self, tmp_path):
        (tmp_path / "i1.toml").write_text("x")
        (tmp_path / "i2.toml").write_text("x")
        state = {
            "jobs": [
                {"input_file": "i1.toml", "status": "fetched", "step": 0},
                {"input_file": "i2.toml", "status": "submitted", "step": 1},  # filtered
            ]
        }
        (tmp_path / "workflow_state.toml").write_text(toml.dumps(state))
        files = _find_input_files(str(tmp_path))
        assert len(files) == 1
        assert files[0].endswith("i1.toml")

    @pytest.mark.light
    def test_find_input_files_empty_when_no_state(self, tmp_path):
        assert _find_input_files(str(tmp_path)) == []

    @pytest.mark.light
    def test_find_input_files_sorted_by_step(self, tmp_path):
        (tmp_path / "a.toml").write_text("x")
        (tmp_path / "b.toml").write_text("x")
        (tmp_path / "c.toml").write_text("x")
        state = {
            "jobs": [
                {"input_file": "c.toml", "status": "fetched", "step": 2},
                {"input_file": "a.toml", "status": "fetched", "step": 0},
                {"input_file": "b.toml", "status": "fetched", "step": 1},
            ]
        }
        (tmp_path / "workflow_state.toml").write_text(toml.dumps(state))
        files = _find_input_files(str(tmp_path))
        assert [Path(f).name for f in files] == ["a.toml", "b.toml", "c.toml"]

    @pytest.mark.light
    def test_find_hamiltonian_h5_extracts_from_input(self, tmp_path):
        (tmp_path / "i.toml").write_text('[control]\nhamiltonian_h5 = "ham.h5"\n')
        state = {"jobs": [{"input_file": "i.toml", "status": "fetched", "step": 0}]}
        (tmp_path / "workflow_state.toml").write_text(toml.dumps(state))
        assert _find_hamiltonian_h5(str(tmp_path)) == "ham.h5"

    @pytest.mark.light
    def test_find_hamiltonian_h5_returns_none_when_missing(self, tmp_path):
        (tmp_path / "i.toml").write_text("[control]\n")  # no hamiltonian_h5
        state = {"jobs": [{"input_file": "i.toml", "status": "fetched", "step": 0}]}
        (tmp_path / "workflow_state.toml").write_text(toml.dumps(state))
        assert _find_hamiltonian_h5(str(tmp_path)) is None


class TestVmcOptimizerTimerLabel:
    """A real one-step ``run_optimize`` names the solver that ran in its timer line, and records its time (issue #857).

    The run is H2 (all-electron cc-pVDZ, Pade J1 + J2) with the production
    sampler and optimizer. ``use_lm = true`` with ``lm_subspace_dim = 0`` is
    aSR, with a nonzero ``lm_subspace_dim`` it is the (reduced or full) LM.
    Only the label and its complete recording are checked; the printed
    duration varies between machines and is not compared with a number.
    """

    _TREXIO = Path(__file__).resolve().parents[1] / "trexio_example_files" / "H2_ae_ccpvdz_cart.h5"
    _RE_LINE = r"Time for optimizer \((\w+)\) = ([0-9.eE+-]+) sec\."

    def _run_and_capture_log(self, optimizer_kwargs, caplog) -> list:
        import logging

        from jqmc.hamiltonians import Hamiltonian_data
        from jqmc.jastrow_factor import Jastrow_data, Jastrow_one_body_data, Jastrow_two_body_data
        from jqmc.jqmc_mcmc import MCMC
        from jqmc.trexio_wrapper import read_trexio_file
        from jqmc.wavefunction import Wavefunction_data

        structure_data, _aos, _mos_up, _mos_dn, geminal_mo_data, coulomb_potential_data = read_trexio_file(
            trexio_file=str(self._TREXIO), store_tuple=True
        )
        jastrow_data = Jastrow_data(
            jastrow_one_body_data=Jastrow_one_body_data.init_jastrow_one_body_data(
                jastrow_1b_param=1.0,
                structure_data=structure_data,
                core_electrons=tuple(0.0 for _ in structure_data.atomic_numbers),
                jastrow_1b_type="pade",
            ),
            jastrow_two_body_data=Jastrow_two_body_data.init_jastrow_two_body_data(
                jastrow_2b_param=0.5, jastrow_2b_type="pade"
            ),
            jastrow_three_body_data=None,
        )
        hamiltonian_data = Hamiltonian_data(
            structure_data=structure_data,
            coulomb_potential_data=coulomb_potential_data,
            wavefunction_data=Wavefunction_data(jastrow_data=jastrow_data, geminal_data=geminal_mo_data),
        )
        use_lm = bool(optimizer_kwargs.get("use_lm", False))
        mcmc = MCMC(
            hamiltonian_data=hamiltonian_data,
            Dt=2.0,
            mcmc_seed=20261113,
            num_walkers=4,
            comput_position_deriv=False,
            comput_log_WF_param_deriv=True,
            comput_e_L_param_deriv=use_lm,
        )
        with caplog.at_level(logging.INFO, logger="jqmc"):
            mcmc.run_optimize(
                num_mcmc_steps=25,
                num_opt_steps=1,
                num_mcmc_warmup_steps=0,
                num_mcmc_bin_blocks=5,
                optimizer_kwargs={"method": "sr", "delta": 0.05, "epsilon": 1.0e-3, "cg_flag": False, **optimizer_kwargs},
                opt_J1_param=True,
                opt_J2_param=True,
                opt_J3_param=False,
                dump_wavefunction=False,
                use_device_optimizer=False,
            )
        assert mcmc.optimization_step_index == 1
        return [record.msg for record in caplog.records]

    @pytest.mark.light
    @pytest.mark.parametrize(
        "optimizer_kwargs,expected_label",
        [
            ({}, "SR"),
            ({"use_lm": True, "lm_subspace_dim": 0}, "aSR"),
            ({"use_lm": True, "lm_subspace_dim": 1}, "LM"),
            ({"use_lm": True, "lm_subspace_dim": -1}, "LM"),
        ],
        ids=["sr", "asr", "reduced-lm", "full-lm"],
    )
    def test_timer_line_names_the_method_and_is_recorded(self, optimizer_kwargs, expected_label, caplog):
        import re

        from jqmc import _output_json
        from tests.test_jqmc_kernel._printed_output import recorded_values

        messages = self._run_and_capture_log(optimizer_kwargs, caplog)
        text = "\n".join(str(message) for message in messages)
        lines = re.findall(self._RE_LINE, text)
        assert len(lines) == 1, lines
        label, printed = lines[0]
        assert label == expected_label
        # The timer line is the recorded line, and its recorded value is the printed one.
        (timer,) = [message for message in messages if "Time for optimizer" in str(message)]
        assert isinstance(timer, _output_json.Printed) and timer.line is _output_json.OPT_TIME_OPTIMIZER
        assert f"{recorded_values(messages)['opt_timing_breakdown']['optimizer']:.6f}" == printed
