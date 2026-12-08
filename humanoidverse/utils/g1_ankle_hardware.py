"""G1 hardware ankle limits shared by training and physical deployment.

Action scaling follows the configured physical effort limits directly.
Only native force caps are configured here; native position-target limits stay on.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


# Historical geometry reference only; never used to clamp a policy target.
ROLL_LIMIT_RAD = 0.2618
ANKLE_EFFORT_NM = {"ankle_roll": 35.0, "ankle_pitch": 40.0}
ANKLE_JOINT_NAMES = tuple(
    f"{side}_ankle_{axis}_joint"
    for side in ("left", "right")
    for axis in ("roll", "pitch")
)


def uses_configured_native_ankle_caps(robot_config) -> bool:
    """Recognize the new physical-limit config without a deployment-only flag."""
    asset = getattr(robot_config, 'asset', None)
    if getattr(asset, 'robot_type', None) != 'g1_23dof_real_hand':
        return False
    names = list(robot_config.dof_names)
    efforts = list(robot_config.dof_effort_limit_list)
    return all(
        name in names and np.isclose(efforts[names.index(name)], ANKLE_EFFORT_NM[axis])
        for axis in ('ankle_pitch', 'ankle_roll')
        for name in (f'left_{axis}_joint', f'right_{axis}_joint')
    )


def ankle_limit_vectors(
    names: Sequence[str], lower: Sequence[float], upper: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compatibility API: unbounded targets and native roll/pitch force caps."""

    if len(names) != len(lower) or len(names) != len(upper):
        raise ValueError("joint-name/limit length mismatch")
    lo = np.full(len(names), -np.inf, dtype=np.float64)
    hi = np.full(len(names), np.inf, dtype=np.float64)
    effort = np.full(len(names), np.inf, dtype=np.float64)
    for side in ("left", "right"):
        for axis in ("roll", "pitch"):
            name = f"{side}_ankle_{axis}_joint"
            if list(names).count(name) != 1:
                raise ValueError(f"Expected exactly one {name}")
            index = list(names).index(name)
            effort[index] = ANKLE_EFFORT_NM[f"ankle_{axis}"]
    return lo, hi, effort


def clip_target(
    target: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Legacy generic helper; active G1 controllers no longer call this."""

    return np.maximum(np.minimum(np.asarray(target), upper), lower)


def configure_native_ankle_actuators(model, names, actuator_ids):
    """Set native force caps; preserve joint stops and all native ctrl limits.

    Position-actuator ctrllimited/ctrlrange/inheritrange remain at MJLab's
    defaults. Only the separately added ankle-specific software clamps are gone.
    """

    _, _, effort = ankle_limit_vectors(names, [0.] * len(names), [0.] * len(names))
    if len(actuator_ids) != len(names):
        raise ValueError("joint-name/actuator-ID length mismatch")
    indices = np.flatnonzero(np.isfinite(effort))
    for index in indices:
        actuator_id = int(actuator_ids[index])
        model.actuator_forcelimited[actuator_id] = True
        model.actuator_forcerange[actuator_id] = [-effort[index], effort[index]]
    return indices
