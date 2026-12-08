"""Authoritative geometry, physical-contact, and closure profile for bottle tasks.

All bottle task entry points consume this module instead of copying MuJoCo
contact, hand actuator, and staged-close defaults. Task-specific navigation or
scene-wide solver settings remain outside this profile.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from humanoidverse.deploy_gripper.reference_overrides import clamp01
from humanoidverse.deploy_gripper.interaction_profile import (
    VirtualPalmInteractionProfile,
)


@dataclass(frozen=True)
class BottleContactProfile:
    finger_friction: tuple[float, float, float]
    bottle_friction: tuple[float, float, float]
    table_friction: tuple[float, float, float]
    native_hand_solref: tuple[float, float]
    native_hand_solimp: tuple[float, float, float]
    native_hand_margin_m: float
    native_hand_condim: int


@dataclass(frozen=True)
class BottleHandControlProfile:
    stiffness: float
    damping: float
    closed_effort_limits: tuple[float, ...]
    close_ramp_steps: int
    contact_fraction: float
    contact_ramp_steps: int
    contact_hold_steps: int
    thumb_preclose_fraction: float
    thumb_preclose_steps: int
    thumb_tighten_delay_fraction: float
    holding_effort_scale: float = 2.5
    holding_ramp_s: float = 0.4
    holding_release_s: float = 0.6
    opening_effort_limit_nm: float = 0.10


BOTTLE_CONTACT = BottleContactProfile(
    # The 0.35 kg bottle needs less than 2 N of tangential support.  The old
    # coefficient of 24 (plus 1.4 torsional friction) turned small tracker
    # errors into large sticking impulses and could eject the bottle when a
    # multi-triangle native-hand manifold changed.  This remains deliberately
    # above ordinary rubber/plastic friction while avoiding that near-welded
    # contact regime.
    finger_friction=(2.0, 0.02, 0.001),
    bottle_friction=(0.35, 0.02, 0.001),
    table_friction=(0.35, 0.02, 0.001),
    native_hand_solref=(0.010, 2.0),
    native_hand_solimp=(0.90, 0.98, 0.001),
    # Start resolving contact just before the rendered surfaces overlap.  The
    # margin is small relative to the 46 mm bottle radius, but large enough to
    # absorb one 5 ms MuJoCo substep without visible finger penetration.
    native_hand_margin_m=0.0010,
    native_hand_condim=4,
)

BOTTLE_HAND_CONTROL = BottleHandControlProfile(
    # Track the same mechanical-limit closure reference through ordinary PD,
    # but let a real object stop the fingers.  The generic Kp=8 / 0.7 Nm hand
    # can keep driving more than 20 N per phalanx after contact and squeeze a
    # light bottle out of the grasp.  This compliant, torque-limited profile
    # is used while closing. After full-close, the shared holding ramp raises
    # flexion effort from .18 to .45 Nm for transport (below the .7 Nm motors).
    # Do not raise approach/closing stiffness or opposition torque with it.
    stiffness=2.0,
    damping=0.3,
    closed_effort_limits=(
        25.0, 5.0, 5.0, 25.0, 5.0, 5.0,
        0.30, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18,
        0.30, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18,
    ),
    close_ramp_steps=170,
    contact_fraction=0.60,
    contact_ramp_steps=60,
    contact_hold_steps=30,
    thumb_preclose_fraction=0.22,
    thumb_preclose_steps=20,
    thumb_tighten_delay_fraction=0.25,
)

# The gripper-centre frame is robot geometry, not a per-task tuning knob.  All
# bottle routes author their end-effector reference against this same mirrored
# pair so a validated grasp can be reused by translation/rotation alone.
BOTTLE_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL = (0.1023, 0.0773, -0.0349)
BOTTLE_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL = (0.07, -0.10, 0.0)

# Task3/Task10's wide bottle example. Other object/task pairs must declare
# their own profile instead of reusing these pocket coordinates by habit.
TASK10_WIDE_BOTTLE_SIDE_GRASP_PROFILE = VirtualPalmInteractionProfile(
    profile_id="task10_wide_bottle_right_side_grasp_v14",
    object_category="wide_bottle",
    task_semantic="right_side_grasp_then_palm_down_container_drop",
    hand_side="right",
    object_radius_m=0.0322801,
    open_palm_point_local_m=(0.0574, 0.0089, 0.0200),
    closed_palm_point_local_m=(0.0632, 0.0164, -0.0166),
    target_palm_quaternion_wxyz=(
        -0.34346571463876757,
        0.6111315972996061,
        -0.37271343312926575,
        -0.607975468596151,
    ),
    open_gate_xyz_m=(0.036, 0.030, 0.030),
    open_gate_norm_m=0.036,
    closed_gate_xyz_m=(0.012, 0.012, 0.012),
    closed_gate_norm_m=0.015,
    pregrasp_backoff_m=0.12,
    pregrasp_lift_m=0.02,
    max_object_drift_m=0.020,
    max_replan_step_m=0.10,
    max_replan_attempts=8,
    max_replan_wall_time_s=60.0,
)

# Backward-compatible scene presets now share the same bottle contact values.
CONTACT_PRESETS = {
    "low": {
        "finger_friction": (1.0, 0.03, 0.001),
        "bottle_friction": (0.5, 0.02, 0.001),
        "table_friction": (0.5, 0.02, 0.001),
    },
    "stable": {
        "finger_friction": BOTTLE_CONTACT.finger_friction,
        "bottle_friction": BOTTLE_CONTACT.bottle_friction,
        "table_friction": BOTTLE_CONTACT.table_friction,
    },
    "compliant": {
        "finger_friction": BOTTLE_CONTACT.finger_friction,
        "bottle_friction": BOTTLE_CONTACT.bottle_friction,
        "table_friction": BOTTLE_CONTACT.table_friction,
        "compliant_contact": True,
    },
    "high": {
        "finger_friction": (1.8, 0.03, 0.001),
        "bottle_friction": (0.9, 0.02, 0.001),
        "table_friction": (0.9, 0.02, 0.001),
    },
}

SOLREF = (0.0012, 1.35)
SOLIMP = (0.992, 0.9992, 0.00008)
PAD_CONTACT_SOLREF = (0.0008, 1.45)
PAD_CONTACT_SOLIMP = (0.996, 0.9996, 0.00004)
BOTTLE_CONTACT_MARGIN = 0.0020
COMPLIANT_OBJECT_CONTACT_SOLREF = BOTTLE_CONTACT.native_hand_solref
COMPLIANT_OBJECT_CONTACT_SOLIMP = BOTTLE_CONTACT.native_hand_solimp


def _compact_sequence(values: Sequence[float]) -> str:
    return "[" + ",".join(str(value) for value in values) + "]"


BOTTLE_CONTACT_ENV_DEFAULTS: Mapping[str, str] = {
    "G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL": "0.07,0.10,0.0",
    "G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL": "0.07,-0.10,0.0",
    "GROOT_SPATIAL_GRASP_CONTACT_PRESET": "compliant",
    "PICK_PLACE_NATIVE_HAND_CONTACT_ONLY": "true",
    "PICK_PLACE_NATIVE_HAND_CONTACT_ALL_SIDES": "true",
    "PICK_PLACE_PAD_ONLY_GRASP_CONTACT": "false",
    "PICK_PLACE_NATIVE_HAND_FRICTION": _compact_sequence(BOTTLE_CONTACT.finger_friction),
    "PICK_PLACE_FINGER_FRICTION": _compact_sequence(BOTTLE_CONTACT.finger_friction),
    "PICK_PLACE_NATIVE_HAND_CONTACT_SOLREF": _compact_sequence(BOTTLE_CONTACT.native_hand_solref),
    "PICK_PLACE_NATIVE_HAND_CONTACT_SOLIMP": _compact_sequence(BOTTLE_CONTACT.native_hand_solimp),
    "PICK_PLACE_NATIVE_HAND_CONTACT_MARGIN": str(BOTTLE_CONTACT.native_hand_margin_m),
    "PICK_PLACE_NATIVE_HAND_CONTACT_CONDIM": str(BOTTLE_CONTACT.native_hand_condim),
    "GROOT_SPATIAL_GRIPPER_MAX_TARGET_SPEED_RAD_S": "2.0",
}

BOTTLE_GLOBAL_SOLVER_ENV_DEFAULTS: Mapping[str, str] = {
    # Match the final Digua bottle authoring previews. The v2 launcher additionally
    # applies and audits the full compiled-model contract after MJCF loading,
    # so task-local <option> blocks cannot silently change these values.
    "G1_CONTACT_DISABLE_NATIVECCD": "false",
    "G1_MUJOCO_SIM_FPS": "400",
    "G1_MUJOCO_CONTROL_DECIMATION": "8",
    "GROOT_SPATIAL_GRASP_NOSLIP_ITERATIONS": "12",
    "GROOT_SPATIAL_GRASP_CONE": "elliptic",
    "GROOT_SPATIAL_GRASP_IMPRATIO": "12",
}

BOTTLE_CONTROL_ENV_DEFAULTS: Mapping[str, str] = {
    "G1_GRIPPER_HOLD_EFFORT_SCALE": str(BOTTLE_HAND_CONTROL.holding_effort_scale),
    "G1_GRIPPER_HOLD_RAMP_S": str(BOTTLE_HAND_CONTROL.holding_ramp_s),
    "G1_GRIPPER_HOLD_RELEASE_S": str(BOTTLE_HAND_CONTROL.holding_release_s),
    "G1_GRIPPER_OPEN_EFFORT_LIMIT_NM": str(BOTTLE_HAND_CONTROL.opening_effort_limit_nm),
    "G1_EXTRA_CONTROL_HAND_STIFFNESS": str(BOTTLE_HAND_CONTROL.stiffness),
    "G1_EXTRA_CONTROL_HAND_DAMPING": str(BOTTLE_HAND_CONTROL.damping),
    "G1_EXTRA_CONTROL_CLOSED_EFFORT_LIMIT_LIST": _compact_sequence(
        BOTTLE_HAND_CONTROL.closed_effort_limits
    ),
    # Interactive motion files set the hand mode to `motion_reference`, not
    # `closed`, so its ordinary effort limit must use the same physical bottle
    # profile.  The target trajectory itself remains byte-for-byte unchanged.
    "G1_EXTRA_CONTROL_EFFORT_LIMIT_LIST": _compact_sequence(
        BOTTLE_HAND_CONTROL.closed_effort_limits
    ),
    "PICK_PLACE_CLOSE_JOINT_PID_ENABLED": "false",
    "PICK_PLACE_GRIPPER_CLOSE_RAMP_STEPS": str(BOTTLE_HAND_CONTROL.close_ramp_steps),
    "PICK_PLACE_GRIPPER_CLOSE_CONTACT_FRACTION": str(BOTTLE_HAND_CONTROL.contact_fraction),
    "PICK_PLACE_GRIPPER_CLOSE_CONTACT_RAMP_STEPS": str(BOTTLE_HAND_CONTROL.contact_ramp_steps),
    "PICK_PLACE_GRIPPER_CLOSE_CONTACT_HOLD_STEPS": str(BOTTLE_HAND_CONTROL.contact_hold_steps),
    "PICK_PLACE_GRIPPER_CLOSE_THUMB_PRECLOSE_FRACTION": str(
        BOTTLE_HAND_CONTROL.thumb_preclose_fraction
    ),
    "PICK_PLACE_GRIPPER_CLOSE_THUMB_PRECLOSE_STEPS": str(
        BOTTLE_HAND_CONTROL.thumb_preclose_steps
    ),
    "PICK_PLACE_GRIPPER_CLOSE_THUMB_TIGHTEN_DELAY_FRACTION": str(
        BOTTLE_HAND_CONTROL.thumb_tighten_delay_fraction
    ),
    "PICK_PLACE_PICKUP_VERIFY_STEPS": "60",
    "PICK_PLACE_TRANSPORT_LOSS_VERIFY_STEPS": "60",
    "ROUNDTRIP_TERMINAL_PRECLOSE_PHASE": "0.80",
    "ROUNDTRIP_OUTBOUND_CLOSE_DISTANCE_GATE_ENABLED": "true",
    "ROUNDTRIP_OUTBOUND_CLOSE_ERROR_M": "0.075",
    "ROUNDTRIP_OUTBOUND_CLOSE_MAX_HOLD_STEPS": "20",
    "ROUNDTRIP_OUTBOUND_PRE_CLOSE_SETTLE_STEPS": "10",
    "ROUNDTRIP_LEFT_PRE_CLOSE_SETTLE_STEPS": "60",
    # A bilateral fingertip pinch is not sufficient.  The bottle centre must
    # enter the calibrated palm-pocket site before physical closure begins.
    "PICK_PLACE_PALM_CAPTURE_GATE_ENABLED": "true",
    "PICK_PLACE_PALM_CAPTURE_MAX_DISTANCE_M": "0.035",
    "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_X_M": "0.030",
    "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_Y_M": "0.025",
    "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_Z_M": "0.025",
    "PICK_PLACE_PALM_REPLAN_ENABLED": "true",
    "PICK_PLACE_PALM_REPLAN_MAX_ATTEMPTS": "4",
    "PICK_PLACE_PALM_REPLAN_MAX_TOTAL_WALL_S": "60.0",
    "PICK_PLACE_PALM_REPLAN_TRIGGER_SETTLE_STEPS": "10",
    "PICK_PLACE_PALM_REPLAN_TRIGGER_ERROR_M": "0.030",
}


def bottle_grasp_env_defaults(*, include_global_solver: bool = True) -> dict[str, str]:
    defaults = dict(BOTTLE_CONTACT_ENV_DEFAULTS)
    if include_global_solver:
        defaults.update(BOTTLE_GLOBAL_SOLVER_ENV_DEFAULTS)
    defaults.update(BOTTLE_CONTROL_ENV_DEFAULTS)
    return defaults


def shell_default_exports(*, include_global_solver: bool = True) -> str:
    """Render trusted shell defaults while preserving explicit user overrides."""
    return "\n".join(
        f'export {name}="${{{name}:-{value}}}"'
        for name, value in bottle_grasp_env_defaults(
            include_global_solver=include_global_solver
        ).items()
    )


def staged_gripper_close_alpha(
    elapsed_steps: int,
    total_steps: int,
    *,
    contact_fraction: float = 1.0,
    contact_ramp_steps: int | None = None,
    contact_hold_steps: int = 0,
) -> float:
    """Return a contact-friendly close fraction ending at the mechanical target."""
    total = max(1, int(total_steps))
    elapsed = max(0, int(elapsed_steps))
    fraction = float(np.clip(float(contact_fraction), 0.0, 1.0))
    if fraction >= 1.0 - 1.0e-9:
        return clamp01(elapsed / total)
    contact_steps = max(
        1, min(total, int(total if contact_ramp_steps is None else contact_ramp_steps))
    )
    hold_steps = max(0, min(int(contact_hold_steps), total - contact_steps))

    def smoothstep(value: float) -> float:
        value = clamp01(value)
        return value * value * (3.0 - 2.0 * value)

    if elapsed <= contact_steps:
        return fraction * smoothstep(elapsed / contact_steps)
    if elapsed <= contact_steps + hold_steps:
        return fraction
    tighten_steps = max(1, total - contact_steps - hold_steps)
    tighten = smoothstep((elapsed - contact_steps - hold_steps) / tighten_steps)
    return fraction + (1.0 - fraction) * tighten


def staged_gripper_joint_close_alphas(
    elapsed_steps: int,
    total_steps: int,
    *,
    contact_fraction: float = 1.0,
    contact_ramp_steps: int | None = None,
    contact_hold_steps: int = 0,
    thumb_preclose_fraction: float = 0.0,
    thumb_preclose_steps: int = 0,
    thumb_tighten_delay_fraction: float = 0.0,
) -> tuple[float, float]:
    """Return mirrored ``(finger_alpha, thumb_alpha)`` close fractions."""
    total = max(1, int(total_steps))
    elapsed = max(0, int(elapsed_steps))
    thumb_fraction = clamp01(float(thumb_preclose_fraction))
    thumb_steps = max(0, min(int(thumb_preclose_steps), total - 1))
    if thumb_fraction <= 0.0 or thumb_steps <= 0:
        alpha = staged_gripper_close_alpha(
            elapsed,
            total,
            contact_fraction=contact_fraction,
            contact_ramp_steps=contact_ramp_steps,
            contact_hold_steps=contact_hold_steps,
        )
        return alpha, alpha
    if elapsed <= thumb_steps:
        phase = clamp01(elapsed / thumb_steps)
        smooth_phase = phase * phase * (3.0 - 2.0 * phase)
        return 0.0, thumb_fraction * smooth_phase
    finger_alpha = staged_gripper_close_alpha(
        elapsed - thumb_steps,
        total - thumb_steps,
        contact_fraction=contact_fraction,
        contact_ramp_steps=contact_ramp_steps,
        contact_hold_steps=contact_hold_steps,
    )
    contact_fraction = clamp01(float(contact_fraction))
    if finger_alpha <= contact_fraction or contact_fraction >= 1.0 - 1.0e-9:
        catchup = clamp01(finger_alpha / max(contact_fraction, 1.0e-9))
        thumb_alpha = thumb_fraction + (contact_fraction - thumb_fraction) * catchup
    else:
        tighten = clamp01(
            (finger_alpha - contact_fraction)
            / max(1.0 - contact_fraction, 1.0e-9)
        )
        delay = float(np.clip(float(thumb_tighten_delay_fraction), 0.0, 0.95))
        thumb_tighten = clamp01((tighten - delay) / max(1.0 - delay, 1.0e-9))
        thumb_alpha = contact_fraction + (1.0 - contact_fraction) * thumb_tighten
    return finger_alpha, thumb_alpha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell", action="store_true", help="print shell exports")
    parser.add_argument(
        "--omit-global-solver",
        action="store_true",
        help="leave scene-wide cone/no-slip/impratio settings to the task",
    )
    args = parser.parse_args()
    if not args.shell:
        parser.error("--shell is required")
    print(shell_default_exports(include_global_solver=not args.omit_global_solver))


if __name__ == "__main__":
    main()
