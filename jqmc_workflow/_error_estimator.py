"""Step estimation utilities for the target error bar feature.

Given a short pilot run and a desired target statistical error, estimates
the number of measurement steps required for a production run.

The central-limit-theorem scaling sigma prop 1/sqrtN is used. Required-step
estimates truncate the scaled count to an integer; accumulated-data estimates
round the total up before subtracting the steps already collected.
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
from logging import getLogger

logger = getLogger("jqmc-workflow").getChild(__name__)


def estimate_required_steps(
    pilot_steps: int,
    pilot_error: float,
    target_error: float,
    walker_ratio: float = 1.0,
    min_steps: int = 0,
) -> int:
    """Estimate total measurement steps to achieve *target_error*.

    Uses the CLT scaling
    $\\sigma \\propto 1/\\sqrt{N \\times W}$
    where *N* is the number of steps and *W* is the total number of
    walkers.  When the pilot and production runs use different queue
    configurations (different MPI process counts), *walker_ratio*
    accounts for the difference in effective sample rate:

    .. math::

        N_{\\text{prod}} = N_{\\text{pilot}}
            \\times (\\sigma_{\\text{pilot}} / \\sigma_{\\text{target}})^2
            \\times W_{\\text{pilot}} / W_{\\text{prod}}

    Step counts exclude discarded warmup and are not summed over walkers.
    Callers add any required warmup to the returned measurement count.

    Args:
        pilot_steps (int):
            Number of measurement steps underlying *pilot_error*.
        pilot_error (float):
            Statistical error (standard error) obtained from the pilot run.
            Use the same units as *target_error*; workflow callers and log
            labels use Hartree (Ha).
        target_error (float):
            Desired positive statistical error for the production run,
            in the same units as *pilot_error*.
        walker_ratio (float):
            Ratio of effective walker counts: ``pilot_walkers / prod_walkers``.
            When walkers-per-MPI is constant this equals
            ``pilot_num_mpi / prod_num_mpi``.
            Default 1.0 (same queue for pilot and production).
        min_steps (int):
            Minimum measurement count to return (e.g. the bin-block count).
            Default 0 (no minimum).

    Returns:
        int:
            Total measurement steps for the production run. The scaled count
            is truncated toward zero with ``int`` and bounded below by
            *min_steps*. If *pilot_error* is non-positive, logs a warning and
            returns ``max(pilot_steps, min_steps)`` without scaling.

    Raises:
        ValueError: If *target_error* is non-positive.
    """
    if target_error <= 0:
        raise ValueError(f"target_error must be positive, got {target_error}")
    if pilot_error <= 0:
        logger.warning(f"pilot_error={pilot_error} is non-positive; returning pilot_steps={pilot_steps} as fallback.")
        return max(pilot_steps, min_steps)

    ratio_sq = (pilot_error / target_error) ** 2
    n_required = max(int(pilot_steps * ratio_sq * walker_ratio), min_steps)

    logger.info(
        f"Step estimation (sigma ~ 1/sqrt(N*W)):\n"
        f"  pilot_steps    = {pilot_steps}\n"
        f"  pilot_error    = {pilot_error:.6g} Ha\n"
        f"  target_error   = {target_error:.6g} Ha\n"
        f"  (sig_p/sig_t)^2 = ({pilot_error:.6g}/{target_error:.6g})^2 = {ratio_sq:.2f}\n"
        f"  walker_ratio   = {walker_ratio:.4g}\n"
        f"  min_steps      = {min_steps}\n"
        f"  N_required     = max(int({pilot_steps} * {ratio_sq:.2f} * {walker_ratio:.4g}), {min_steps}) = {n_required}"
    )
    return n_required


def estimate_additional_steps(
    accumulated_steps: int,
    current_error: float,
    target_error: float,
    min_additional: int = 100,
) -> int:
    """Estimate **additional** measurement steps when data is accumulated.

    After *accumulated_steps* have already been collected (with the
    checkpoint holding all statistics), compute how many more steps
    are needed to bring the error from *current_error* down to
    *target_error*. The estimate assumes the effective walker count stays
    unchanged. Counts exclude discarded warmup; callers add any warmup
    needed for the next run separately.

    Uses sigma prop 1/sqrtN:

        N_total = ceil( accumulated_steps x (current_error / target_error)^2 )
        additional = N_total - accumulated_steps

    Args:
        accumulated_steps (int):
            Measurement steps already in the checkpoint that underlie
            *current_error*, not a sum over walkers.
        current_error (float):
            Statistical error (standard error) after *accumulated_steps*.
            Use the same units as *target_error*; workflow callers and log
            labels use Hartree (Ha).
        target_error (float):
            Desired positive statistical error, in the same units as
            *current_error*.
        min_additional (int):
            Minimum additional measurement count when *current_error*
            exceeds *target_error*. Default 100.

    Returns:
        int:
            Zero if *current_error* is at or below *target_error*, regardless
            of *min_additional*. Otherwise, the rounded-up total minus
            *accumulated_steps*, bounded below by *min_additional*.

    Raises:
        ValueError: If *target_error* is non-positive.
    """
    if target_error <= 0:
        raise ValueError(f"target_error must be positive, got {target_error}")
    if current_error <= target_error:
        return 0

    ratio_sq = (current_error / target_error) ** 2
    n_total = math.ceil(accumulated_steps * ratio_sq)
    additional = max(n_total - accumulated_steps, min_additional)

    logger.info(
        f"Additional-step estimation (accumulated, sigma ~ 1/sqrt(N)):\n"
        f"  accumulated    = {accumulated_steps}\n"
        f"  current error  = {current_error:.6g} Ha\n"
        f"  target error   = {target_error:.6g} Ha\n"
        f"  N_total needed = {n_total}\n"
        f"  additional     = {additional}"
    )
    return additional


def read_accumulated_measurement_steps(
    restart_chk_path: str,
    warmup: int,
    collect_steps: int = 0,
) -> int | None:
    """Read the actual accumulated measurement steps from a jQMC checkpoint.

    Returns ``raw_mcmc_counter - collect_steps - warmup``, i.e. the number
    of binnable measurement samples reflected in the checkpoint's
    observable arrays (matching :pymeth:`MCMC.get_E` /
    :pymeth:`GFMC_t.get_E` post-processing logic, where the public
    ``mcmc_counter`` property already subtracts ``collect_steps``).

    This is the source of truth for the accumulated sample count when a
    run was interrupted by ``max_time`` and only partially completed its
    planned ``num_mcmc_steps`` -- in that case the planned step count
    over-estimates the actual samples on disk.

    Twist-averaged runs write ``restart.h5`` as a checkpoint DIRECTORY
    (``restart.h5/twist_000.h5 ... + shared_state.h5``); each member is a
    merged per-twist checkpoint with its own ``mcmc_counter``.  Every twist
    advances the same number of steps by construction, so the counter of any
    member is the run's counter -- defensively, all members are read and the
    MINIMUM is used (with a warning when they differ, which would indicate a
    torn checkpoint).  A flat (single-twist) ``restart.h5`` file keeps the
    original read byte-identically.

    Args:
        restart_chk_path: Path to ``restart.h5`` (merged checkpoint file,
            or a twist checkpoint directory).
        warmup: ``num_(gfmc_)mcmc_warmup_steps`` from the workflow.
        collect_steps: ``num_gfmc_collect_steps`` for LRDMC, 0 for MCMC.

    Returns:
        Effective accumulated measurement-step count (>= 0), or *None*
        if the checkpoint cannot be read.
    """
    try:
        from jqmc._checkpoint import load_driver_config_from_checkpoint
    except ImportError as exc:
        logger.warning(f"jqmc not importable; cannot read mcmc_counter from {restart_chk_path}: {exc}")
        return None

    if os.path.isdir(restart_chk_path):
        # Twist-averaged checkpoint directory.
        try:
            from jqmc._twist_checkpoint import load_twist_checkpoint_manifest
        except ImportError as exc:
            logger.warning(f"jqmc not importable; cannot read twist manifest from {restart_chk_path}: {exc}")
            return None
        try:
            manifest = load_twist_checkpoint_manifest(restart_chk_path)
        except Exception as exc:
            logger.warning(f"Cannot read twist checkpoint manifest from {restart_chk_path}: {exc}")
            return None
        counters = []
        for member_path, _weight in manifest:
            try:
                cfg = load_driver_config_from_checkpoint(member_path, rank=0)
            except Exception as exc:
                logger.warning(f"Cannot read driver_config from twist member {member_path}: {exc}")
                return None
            if "mcmc_counter" not in cfg:
                logger.warning(f"driver_config in twist member {member_path} has no 'mcmc_counter' key.")
                return None
            counters.append(int(cfg["mcmc_counter"]))
        raw = min(counters)
        if len(set(counters)) > 1:
            logger.warning(
                f"Twist members of {restart_chk_path} disagree on mcmc_counter "
                f"({sorted(set(counters))}); using the minimum {raw}."
            )
        return max(raw - int(collect_steps) - int(warmup), 0)

    try:
        cfg = load_driver_config_from_checkpoint(restart_chk_path, rank=0)
    except Exception as exc:
        logger.warning(f"Cannot read driver_config from {restart_chk_path}: {exc}")
        return None
    if "mcmc_counter" not in cfg:
        logger.warning(f"driver_config in {restart_chk_path} has no 'mcmc_counter' key.")
        return None
    raw = int(cfg["mcmc_counter"])
    return max(raw - int(collect_steps) - int(warmup), 0)


def suffixed_name(filename: str, index: int) -> str:
    """Insert an integer suffix before the file extension.

    Examples:
        >>> suffixed_name("input.toml", 0)
        'input_0.toml'
        >>> suffixed_name("out.o", 2)
        'out_2.o'
    """
    base, ext = os.path.splitext(filename)
    return f"{base}_{index}{ext}"


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string.

    Examples:
        >>> _format_duration(90)
        '1m 30s'
        >>> _format_duration(3661)
        '1h 1m 1s'
        >>> _format_duration(86400)
        '1d 0h 0m'
    """
    seconds = max(0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = seconds / 60
    if minutes < 60:
        m = int(minutes)
        s = int(seconds - m * 60)
        return f"{m}m {s}s"
    hours = minutes / 60
    if hours < 24:
        h = int(hours)
        m = int(minutes - h * 60)
        s = int(seconds - h * 3600 - m * 60)
        return f"{h}h {m}m {s}s"
    days = int(hours / 24)
    h = int(hours - days * 24)
    m = int(minutes - days * 1440 - h * 60)
    return f"{days}d {h}h {m}m"
