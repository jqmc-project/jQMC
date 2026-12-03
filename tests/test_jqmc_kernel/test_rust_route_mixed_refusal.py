"""Mixed precision requested on the CPU Rust route is refused before the run starts.

The Rust route computes in fp64 only; mixed precision is a mode of the XLA route.
``_driver_helpers.rust_route_active`` resolves the route for the CLI backend banner
(before any Hamiltonian or checkpoint file is read), for the head of ``MCMC.run``,
``GFMC_t.run`` and ``GFMC_n.run`` and for the native check of ``MCMC.save_to_hdf5``.
With mixed precision configured, the Rust flag on and the CPU backend, every entry
must raise ``ValueError`` before any step, so no silent fp64 run happens.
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

from pathlib import Path

import jax
import pytest

from jqmc._precision import configure, is_mixed_precision_enabled
from jqmc._setting import MCMC_MIN_STEPS
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data, Jastrow_two_body_data
from jqmc.jqmc_cli import _execution_backend_label
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t
from jqmc.jqmc_mcmc import MCMC
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data

pytestmark = [pytest.mark.with_chdir]

_H2_TREXIO = Path(__file__).resolve().parents[1] / "trexio_example_files" / "H2_ae_ccpvdz_cart.h5"
_MESSAGE = "the CPU Rust route computes in fp64 only"


def _h2_hamiltonian() -> Hamiltonian_data:
    """All-electron H2 cc-pVDZ (one up, one down electron) with a Pade two-body Jastrow."""
    structure_data, _, _, _, geminal_data, coulomb_potential_data = read_trexio_file(
        trexio_file=str(_H2_TREXIO), store_tuple=True
    )
    jastrow_data = Jastrow_data(
        jastrow_two_body_data=Jastrow_two_body_data.init_jastrow_two_body_data(jastrow_2b_param=1.0),
    )
    return Hamiltonian_data(
        structure_data=structure_data,
        coulomb_potential_data=coulomb_potential_data,
        wavefunction_data=Wavefunction_data(jastrow_data=jastrow_data, geminal_data=geminal_data),
    )


@pytest.mark.light
@pytest.mark.parametrize("entry", ["cli", "MCMC.run", "GFMC_t.run", "GFMC_n.run", "MCMC.save_to_hdf5"])
def test_mixed_precision_on_the_rust_route_is_refused_before_any_step(monkeypatch, tmp_path, entry):
    """Mixed precision, JQMC_FLAG_RUST_ON_CPU=1 and the CPU backend: every entry raises before any step.

    The sampler's step counter is unchanged by the refused call.
    """
    session_mode = "mixed" if is_mixed_precision_enabled() else "full"
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1")
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    configure("mixed")
    try:
        if entry == "cli":
            with pytest.raises(ValueError, match=_MESSAGE):
                _execution_backend_label()
            return
        common = dict(hamiltonian_data=_h2_hamiltonian(), num_walkers=2, mcmc_seed=12345)
        if entry.startswith("MCMC"):
            sampler = MCMC(**common)
        elif entry == "GFMC_t.run":
            sampler = GFMC_t(**common, alat=0.3, tau=0.05)
        else:
            sampler = GFMC_n(**common, alat=0.3, num_mcmc_per_measurement=1, E_scf=-1.0)
        counter = sampler.mcmc_counter
        with pytest.raises(ValueError, match=_MESSAGE):
            if entry == "MCMC.save_to_hdf5":
                sampler.save_to_hdf5(str(tmp_path / "restart.h5"))
            else:
                sampler.run(num_mcmc_steps=MCMC_MIN_STEPS)
        assert sampler.mcmc_counter == counter
    finally:
        configure(session_mode)
