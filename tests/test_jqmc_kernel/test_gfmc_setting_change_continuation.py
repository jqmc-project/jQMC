"""A GFMC continuation after a setting change equals a fresh continuation from the checkpoint.

One instance advances one branching step, its checkpoint is saved, and a run setting
is changed before the next step. The warm instance (the same object, which already ran
with the old setting) and a fresh instance restored from the checkpoint with the same
new setting must store bit-identical energies, weights, walker positions and forces:
nothing the warm instance built in its first ``run()`` may carry the old setting into
the continuation. A continuation from the same checkpoint with the old setting must
differ, so the comparison is not vacuous. Physical outputs are asserted, not
compilation counts.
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

import numpy as np
import pytest

from jqmc._checkpoint import merge_rank_checkpoints
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t
from tests.test_jqmc_kernel.test_gfmc_compile_tax import _h2_ae_hamiltonian

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

# (driver, constructor arguments, attribute changed before the continuation, new value)
_CASES = {
    "gfmc_t-alat": (GFMC_t, dict(tau=0.05, alat=0.30), "_alat", 0.20),
    "gfmc_n-use_swct": (
        GFMC_n,
        dict(num_mcmc_per_measurement=5, E_scf=-1.0, alat=0.30, comput_position_deriv=True, use_swct=False),
        "_use_swct",
        True,
    ),
}
_STORED = ("_stored_e_L", "_stored_w_L", "_latest_r_up_carts", "_latest_r_dn_carts", "_stored_force_HF", "_stored_force_PP")


def _outputs(driver) -> dict[str, np.ndarray]:
    return {name: np.array(getattr(driver, name), copy=True) for name in _STORED}


def _checkpoint(driver, hamiltonian_data, tmp_path) -> str:
    rank_file = str(tmp_path / "._restart_rank0.h5")
    driver.save_to_hdf5(rank_file)
    merged = str(tmp_path / "restart.h5")
    merge_rank_checkpoints(
        output_path=merged,
        mpi_size=1,
        driver_type=type(driver).__name__,
        hamiltonian_data=hamiltonian_data,
        tmp_pattern=str(tmp_path / "._restart_rank{rank}.h5"),
    )
    return merged


@pytest.mark.parametrize("case", list(_CASES), ids=list(_CASES))
def test_warm_continuation_after_setting_change_equals_fresh_continuation(case, tmp_path):
    """The warm instance continues with the new setting exactly as a fresh restored instance."""
    driver_class, kwargs, attribute, new_value = _CASES[case]
    hamiltonian_data = _h2_ae_hamiltonian()
    warm = driver_class(
        hamiltonian_data=hamiltonian_data,
        num_walkers=2,
        num_gfmc_collect_steps=2,
        mcmc_seed=3446,
        random_discretized_mesh=True,
        **kwargs,
    )
    warm.run(num_mcmc_steps=1)
    merged = _checkpoint(warm, hamiltonian_data, tmp_path)

    fresh = driver_class.load_from_hdf5(merged, rank=0)
    setattr(fresh, attribute, new_value)
    fresh.run(num_mcmc_steps=1)
    expected = _outputs(fresh)

    old_setting = driver_class.load_from_hdf5(merged, rank=0)
    old_setting.run(num_mcmc_steps=1)
    control = _outputs(old_setting)
    assert any(not np.array_equal(control[name], expected[name]) for name in _STORED), (
        f"changing {attribute} does not change the continuation; the comparison is vacuous"
    )

    setattr(warm, attribute, new_value)
    warm.run(num_mcmc_steps=1)
    actual = _outputs(warm)
    for name in _STORED:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
