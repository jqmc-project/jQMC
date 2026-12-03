"""The test files that also run under ``mpirun -np 2``: ``MPI2_FILES``.

This is the single list of MPI-aware test files of ``tests/test_jqmc_kernel``
(file stems, without ``.py``). The CI test matrix runs each of them in its MPI
lane, and ``scripts/check_gdd_required_cases.py`` requires the file of every
guarantee registration with an MPI execution profile to be listed here.

The checker reads the literal tuple without importing this module, so keep
``MPI2_FILES`` one literal assignment. Standard library only.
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

# Files that must also be exercised under `mpirun -np 2`.
# Add a file here only after confirming it is MPI-aware.
MPI2_FILES = (
    "test_estimator_reduction_mpi",
    "test_driver_mpi_jax_mismatch",
    "test_checkpoint_restart_mpi",
    "test_integration_checkpoint_nonfinite_mpi",
    "test_mcmc_checkpoint_fresh_state_mpi",
    "test_twist_partial_resume_mpi",
    "test_twist_tool_values_mpi",
    "test_cli_twist_driver_equivalence_mpi",
    "test_twist_optimize_update_mpi",
    "test_jqmc_mcmc",
    "test_jqmc_gfmc",
    "test_integration_qe_twist_average_mpi",
    "test_twist_decomposition_mpi",
    # QE pw / bspline / composite twists through the decomposition oracle (F-io-08).
    "test_qe_twist_decomposition_nonpgto_mpi",
    "test_optimizer_sr_tall_real_mpi",
    "test_optimizer_stop_coordination_mpi",
    "test_optimizer_twist_normalization",
    # The next two carry module-receipt obligations that only an mpirun -n 2
    # session can pass (an even world split into two twists; the wide-real
    # cross-rank oracle). They previously ran only in the single-process light
    # lane, where those tests skip by design, so their pins could never close
    # -- surfaced by the first all-green full CI.
    "test_integration_gfmc_twist_average",
    "test_optimizer_sr_wide_real",
    # Rust host optimizer kernels with the real mpi4py reduction (issue #815).
    "test_optimizer_host_rust_mpi",
    # Block-mean MCMC history on two ranks and through the twist driver (issue #953).
    "test_mcmc_block_history_mpi",
    # Per-rank JSON output files with the mpi-* verbosities.
    "test_output_json_mpi",
    # MCMC and GFMC/LRDMC MPC correction estimators on two ranks.
    "test_mpc_correction_mpi",
    # A stop request ends every twist of a twist-averaged MCMC or LRDMC job.
    "test_twist_external_stop_mpi",
)
