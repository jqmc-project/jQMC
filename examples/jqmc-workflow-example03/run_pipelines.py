"""Water Energy & Force: J3 + MCMC / LRDMC (2 patterns).

For a water molecule (ccECP, cc-pVTZ, Cartesian), this script:
  1. Converts the TREXIO file to ``hamiltonian_data.h5``
     with Pade J2 (CLI default form) + J3=ao-small, no J1.
  2. Optimizes the Jastrow via VMC_Workflow: MAX_CONTINUATION runs of
     NUM_OPT_STEPS steps each (no convergence criterion is set, so every
     run is executed; 2 x 100 = 200 steps).
  3. Launches MCMC and LRDMC production runs with ``atomic_force=True``.
  4. Prints a summary table with energies and forces.

Patterns
--------
  A) J3 + MCMC   -- SR use_lm=True, delta=0.35
  B) J3 + LRDMC  -- same VMC; LRDMC a=0.30 (default GFMC_t / lrdmc-tau driver)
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

import math
import os
import re
import subprocess
import sys

from jqmc_workflow import (
    Container,
    FileFrom,
    ValueFrom,
    Launcher,
    LRDMC_Workflow,
    MCMC_Workflow,
    VMC_Workflow,
    WF_Workflow,
    parse_lrdmc_output,
    parse_mcmc_output,
)

# -- Configuration -------------------------------------------------
# docs: configuration-begin
SERVER = "cluster"
QUEUE_LABEL = "cores-128-mpi-128-omp-1-1h"
PILOT_QUEUE_LABEL = "cores-128-mpi-128-omp-1-1h"

# VMC
NUM_OPT_STEPS = 100
WF_DUMP_FREQ = 1  # dump every step: VMC_Workflow hands on the average of the last 20 steps
TARGET_VMC_ERROR = 3.0e-3

# MCMC / LRDMC
Dt = 2.0
ALAT = 0.30
TARGET_PROD_ERROR = 5.0e-4

# Common
MAX_TIME = 3000
MAX_CONTINUATION = 2
NUMBER_OF_WALKERS = 1
POLL_INTERVAL = 60

# pySCF output
TREXIO_FILE = "water_ccecp_ccpvtz.h5"
PYSCF_OUTPUT = "water.out"

# docs: configuration-end

# PySCF script, written to _local_pyscf.py and run by the PySCF stage
PYSCF_SCRIPT = '''\
from pyscf import gto, scf
from pyscf.tools import trexio

filename = "{trexio_file}"

mol = gto.Mole()
mol.verbose = 5
mol.atom = """
    O    5.00000000   7.14707700   7.65097100
    H    4.06806600   6.94297500   7.56376100
    H    5.38023700   6.89696300   6.80798400
"""
mol.basis = "ccecp-ccpvtz"
mol.unit = "A"
mol.ecp = "ccecp"
mol.charge = 0
mol.spin = 0
mol.symmetry = False
mol.cart = True
mol.output = "{pyscf_output}"
mol.build()

mf = scf.HF(mol)
mf.max_cycle = 200
mf_scf = mf.kernel()

trexio.to_trexio(mf, filename)
'''


# -- Helpers -------------------------------------------------------
def extract_hf_energy(pyscf_output: str) -> float | None:
    """Parse the converged SCF energy from pySCF output."""
    if not os.path.isfile(pyscf_output):
        return None
    pattern = re.compile(r"converged SCF energy\s*=\s*([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)")
    with open(pyscf_output) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                return float(m.group(1))
    return None


def format_val(val: float | None, err: float | None) -> str:
    """Format a value with error in parentheses, e.g. ``-17.2345(12)``."""
    if val is None or err is None:
        return "N/A"
    if err == 0:
        return f"{val:.5f}(0)"
    n_dec = max(0, -math.floor(math.log10(err)) + 1)
    err_in_last = round(err * 10**n_dec)
    return f"{val:.{n_dec}f}({err_in_last})"


# -- Step 0: Run pySCF locally ------------------------------------
def run_pyscf(base_dir: str) -> float | None:
    """Run pySCF for water and return HF energy."""
    print("=" * 60)
    print("  Step 0: Run pySCF calculation (local)")
    print("=" * 60)

    trexio_path = os.path.join(base_dir, TREXIO_FILE)

    if os.path.isfile(trexio_path):
        print(f"  [skip] {TREXIO_FILE} already exists.")
    else:
        print("  [run]  pySCF for water ...")
        script_path = os.path.join(base_dir, "_local_pyscf.py")
        with open(script_path, "w") as f:
            f.write(
                PYSCF_SCRIPT.format(
                    trexio_file=TREXIO_FILE,
                    pyscf_output=PYSCF_OUTPUT,
                )
            )
        result = subprocess.run(
            [sys.executable, "_local_pyscf.py"],
            cwd=base_dir,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"  [FAIL]:\n{result.stderr}")
            return None
        print(f"  [done] {TREXIO_FILE}")

    hf_energy = extract_hf_energy(os.path.join(base_dir, PYSCF_OUTPUT))
    if hf_energy is not None:
        print(f"         HF energy = {hf_energy:.6f} Ha")
    else:
        print("         [warn] Could not extract HF energy")
    return hf_energy


# -- Step 1: Build pipelines for J3 + MCMC / LRDMC ----------------
def build_pipeline() -> tuple[
    list[Container],
    dict[str, Container],
]:
    """Build Container list for J3 + MCMC / LRDMC.

    Returns:
    -------
    all_workflows : list[Container]
        Flat list of all containers (for Launcher).
    result_containers : dict[str, Container]
        Keyed by ``"mcmc"`` and ``"lrdmc"``.
    """
    workflows: list[Container] = []
    result_containers: dict[str, Container] = {}

    # ==================================================================
    # J2 (Pade) + J3=ao-small  ->  MCMC + LRDMC
    # ==================================================================

    # WF: TREXIO -> hamiltonian_data.h5  (J1=None, J2=Pade, J3=ao-small)
    wf = Container(
        label="wf",
        dirname="01_wf",
        input_files=[TREXIO_FILE],
        workflow=WF_Workflow(
            trexio_file=TREXIO_FILE,
            j1_parameter=None,
            j2_parameter=1.0,
            j3_basis_type="ao-small",
        ),
    )

    # VMC: SR with use_lm=True, delta=0.35
    vmc = Container(
        label="vmc",
        dirname="02_vmc",
        input_files=[FileFrom("wf", "hamiltonian_data.h5")],
        workflow=VMC_Workflow(
            server_machine_name=SERVER,
            queue_label=QUEUE_LABEL,
            pilot_queue_label=PILOT_QUEUE_LABEL,
            jobname="vmc-water",
            wf_dump_freq=WF_DUMP_FREQ,
            Dt=Dt,
            number_of_walkers=NUMBER_OF_WALKERS,
            num_opt_steps=NUM_OPT_STEPS,
            # Recommended minimums (not enforced): 30 warmup measurements and 10 bins.
            num_mcmc_warmup_steps=30,
            num_mcmc_bin_blocks=10,
            pilot_mcmc_steps=50,
            pilot_vmc_steps=20,
            opt_J1_param=False,
            opt_J2_param=True,
            opt_J3_param=True,
            opt_geminal=False,
            target_error=TARGET_VMC_ERROR,
            optimizer_kwargs={
                "method": "sr",
                "delta": 0.350,
                "epsilon": 0.001,
                "use_lm": True,
            },
            max_time=MAX_TIME,
            poll_interval=POLL_INTERVAL,
            max_continuation=MAX_CONTINUATION,
        ),
    )

    # MCMC: production with force
    mcmc = Container(
        label="mcmc",
        dirname="03_mcmc",
        input_files=[
            FileFrom("vmc", ValueFrom("vmc", "optimized_hamiltonian")),
        ],
        rename_input_files=["hamiltonian_data.h5"],
        workflow=MCMC_Workflow(
            server_machine_name=SERVER,
            queue_label=QUEUE_LABEL,
            jobname="mcmc-water",
            Dt=Dt,
            number_of_walkers=NUMBER_OF_WALKERS,
            target_error=TARGET_PROD_ERROR,
            atomic_force=True,
            num_mcmc_warmup_steps=30,
            num_mcmc_bin_blocks=10,
            pilot_steps=100,
            max_time=MAX_TIME,
            poll_interval=POLL_INTERVAL,
            max_continuation=MAX_CONTINUATION,
        ),
    )

    # LRDMC: production with force (a=0.30)
    lrdmc = Container(
        label="lrdmc",
        dirname="04_lrdmc",
        input_files=[
            FileFrom("vmc", ValueFrom("vmc", "optimized_hamiltonian")),
        ],
        rename_input_files=["hamiltonian_data.h5"],
        workflow=LRDMC_Workflow(
            server_machine_name=SERVER,
            queue_label=QUEUE_LABEL,
            jobname="lrdmc-water",
            alat=ALAT,
            number_of_walkers=NUMBER_OF_WALKERS,
            target_error=TARGET_PROD_ERROR,
            atomic_force=True,
            num_gfmc_warmup_steps=30,
            num_gfmc_bin_blocks=10,
            num_gfmc_collect_steps=20,
            pilot_steps=100,
            max_time=MAX_TIME,
            poll_interval=POLL_INTERVAL,
            max_continuation=MAX_CONTINUATION,
        ),
    )

    workflows.extend([wf, vmc, mcmc, lrdmc])
    result_containers["mcmc"] = mcmc
    result_containers["lrdmc"] = lrdmc

    return workflows, result_containers


# -- Step 2: Print summary table ----------------------------------
def print_summary_table(
    hf_energy: float | None,
    result_containers: dict[str, Container],
) -> None:
    """Print a summary table of energies and forces."""
    print()
    print("=" * 100)
    print("  Water Energy & Force Summary  (ccECP / cc-pVTZ, Cartesian)")
    print(f"  LRDMC a = {ALAT},  VMC opt steps = {NUM_OPT_STEPS} x {MAX_CONTINUATION} runs")
    if hf_energy is not None:
        print(f"  HF energy = {hf_energy:.6f} Ha")
    print("=" * 100)
    print()

    PATTERNS = [
        ("mcmc", "MCMC "),
        ("lrdmc", "LRDMC"),
    ]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    header = f"| {'Pattern':>12} | {'Energy (Ha)':>17} | {'Max|F| (Ha/bohr)':>17} | {'t_net (s)':>10} |"
    separator = f"|{'-' * 14}|{'-' * 19}|{'-' * 19}|{'-' * 12}|"
    print(header)
    print(separator)

    dir_map = {"mcmc": "03_mcmc", "lrdmc": "04_lrdmc"}
    parser_map = {"mcmc": parse_mcmc_output, "lrdmc": parse_lrdmc_output}

    for key, label in PATTERNS:
        ctr = result_containers.get(key)
        if ctr is not None and ctr.output_values:
            e = ctr.output_values.get("energy")
            e_err = ctr.output_values.get("energy_error")
            forces = ctr.output_values.get("forces")
        else:
            e, e_err, forces = None, None, None

        e_str = format_val(e, e_err)

        # Max |F| = max over atoms of sqrt(Fx^2 + Fy^2 + Fz^2)
        f_val, f_err = None, None
        if forces:
            max_norm = -1.0
            for f in forces:
                fx, fy, fz = f["Fx"], f["Fy"], f["Fz"]
                norm = math.sqrt(fx**2 + fy**2 + fz**2)
                if norm > max_norm:
                    max_norm = norm
                    if norm > 0:
                        fx_e, fy_e, fz_e = f["Fx_err"], f["Fy_err"], f["Fz_err"]
                        f_err = math.sqrt((fx * fx_e) ** 2 + (fy * fy_e) ** 2 + (fz * fz_e) ** 2) / norm
                    else:
                        f_err = 0.0
            f_val = max_norm

        f_str = format_val(f_val, f_err)

        work_dir = os.path.join(base_dir, dir_map[key])
        t_net = parser_map[key](work_dir).net_time_sec
        t_str = f"{t_net:.1f}" if t_net is not None else "N/A"

        row = f"| {label:>12} | {e_str:>17} | {f_str:>17} | {t_str:>10} |"
        print(row)

    print()


# -- Main ----------------------------------------------------------
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)

    # 0) pySCF (local)
    hf_energy = run_pyscf(base_dir)

    # 1) WF -> VMC -> {MCMC, LRDMC}
    print()
    print("=" * 60)
    print("  Step 1: WF -> VMC -> MCMC + LRDMC  (J3)")
    print("=" * 60)

    workflows, result_containers = build_pipeline()
    launcher = Launcher(workflows=workflows, draw_graph=True)
    launcher.launch()

    # 2) Summary table
    print_summary_table(hf_energy, result_containers)
