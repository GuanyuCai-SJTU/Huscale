"""Inference-only G1 actuator profile and torque limits."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ResolvedActuatorProfile:
    source: str
    robot_type: str
    joint_names: tuple[str, ...]
    matched_exprs: tuple[str, ...]
    actuator_kp: np.ndarray
    actuator_kd: np.ndarray
    actuator_max_torque: np.ndarray
    actuator_max_torque_speed: np.ndarray
    actuator_no_load_speed: np.ndarray


def resolve_control_gains_from_config(
    dof_names: Sequence[str],
    stiffness_map: Mapping[str, float],
    damping_map: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros(len(dof_names), dtype=np.float64)
    kd = np.zeros(len(dof_names), dtype=np.float64)
    for i, joint_name in enumerate(dof_names):
        matched = [key for key in stiffness_map if key in joint_name]
        if not matched:
            raise ValueError(f"No policy gain for joint {joint_name}")
        key = matched[-1]
        kp[i] = float(stiffness_map[key])
        kd[i] = float(damping_map[key])
    return kp, kd


def resolve_actuator_profile(
    robot_type: str,
    dof_names: Sequence[str],
    fallback_kp: np.ndarray,
    fallback_kd: np.ndarray,
    fallback_effort_limit: np.ndarray,
) -> ResolvedActuatorProfile:
    # This is the original G1 runtime envelope, resolved from the original
    # asset profile with the 14490 checkpoint's joint names and effort limits.
    spec = json.loads(Path(__file__).with_name("g1_actuator_envelope.json").read_text(encoding="utf-8"))
    if robot_type != spec["robot_type"] or set(dof_names) != set(spec["joints"]):
        raise ValueError("The collection runtime expects the 14490 G1 actuator layout")
    row_by_name = {name: i for i, name in enumerate(spec["joints"])}
    rows = [row_by_name[n] for n in dof_names]

    def array(field):
        return np.asarray([np.inf if spec[field][i] is None else spec[field][i] for i in rows], dtype=np.float64)

    torque = array("max_torque_nm")
    # Preserve the original native ankle-cap override from the same config
    # used to set the firmware-aligned gains and control action scale.
    order = {n: i for i, n in enumerate(dof_names)}
    for axis in ("pitch", "roll"):
        i, j = (order[f"{side}_ankle_{axis}_joint"] for side in ("left", "right"))
        left, right = float(fallback_effort_limit[i]), float(fallback_effort_limit[j])
        if not np.isfinite(left) or left <= 0 or not np.isclose(left, right):
            raise ValueError(f"Ankle {axis} effort limits must match and be positive")
        torque[[i, j]] = left

    return ResolvedActuatorProfile(
        source="g1_14490_runtime_envelope",
        robot_type=robot_type,
        joint_names=tuple(dof_names),
        matched_exprs=tuple(spec["matches"][i] for i in rows),
        actuator_kp=np.asarray(fallback_kp, dtype=np.float64).copy(),
        actuator_kd=np.asarray(fallback_kd, dtype=np.float64).copy(),
        actuator_max_torque=torque,
        actuator_max_torque_speed=array("plateau_speed_rad_s"),
        actuator_no_load_speed=array("no_load_speed_rad_s"),
    )


def clip_torques_to_actuator_limits(
    tau: np.ndarray,
    dq: np.ndarray,
    max_torque: np.ndarray,
    max_torque_speed: np.ndarray,
    no_load_speed: np.ndarray,
) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    dq = np.asarray(dq, dtype=np.float64)
    torque_limit_curve = np.asarray(max_torque, dtype=np.float64).copy()
    finite_mask = np.isfinite(max_torque_speed) & np.isfinite(no_load_speed)
    if np.any(finite_mask):
        vel_abs = np.abs(dq[finite_mask])
        plateau_speed = max_torque_speed[finite_mask]
        cutoff_speed = no_load_speed[finite_mask]
        slope_denom = np.maximum(cutoff_speed - plateau_speed, 1e-8)
        linear_scale = np.clip((cutoff_speed - vel_abs) / slope_denom, 0.0, 1.0)
        torque_limit_curve[finite_mask] = np.where(
            vel_abs <= plateau_speed,
            max_torque[finite_mask],
            max_torque[finite_mask] * linear_scale,
        )
    return np.clip(tau, -torque_limit_curve, torque_limit_curve)
