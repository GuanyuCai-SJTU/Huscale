"""Shared Cartesian interaction profiles and current-reference compensation.

The algorithm in this module is task invariant.  Object geometry, palm-pocket
calibration and success gates live in :class:`VirtualPalmInteractionProfile`.
See ``docs/G1_TASK_MOTION_STANDARD.md`` before changing either contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VirtualPalmInteractionProfile:
    profile_id: str
    object_category: str
    task_semantic: str
    hand_side: str
    object_radius_m: float
    open_palm_point_local_m: tuple[float, float, float]
    closed_palm_point_local_m: tuple[float, float, float]
    target_palm_quaternion_wxyz: tuple[float, float, float, float]
    open_gate_xyz_m: tuple[float, float, float]
    open_gate_norm_m: float
    closed_gate_xyz_m: tuple[float, float, float]
    closed_gate_norm_m: float
    pregrasp_backoff_m: float
    pregrasp_lift_m: float
    max_object_drift_m: float
    max_replan_step_m: float
    max_replan_attempts: int
    max_replan_wall_time_s: float

    def __post_init__(self) -> None:
        if self.hand_side not in {"left", "right"}:
            raise ValueError("hand_side must be 'left' or 'right'")
        for name in (
            "open_palm_point_local_m",
            "closed_palm_point_local_m",
            "open_gate_xyz_m",
            "closed_gate_xyz_m",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must contain three finite values")
        quaternion = np.asarray(
            self.target_palm_quaternion_wxyz, dtype=np.float64
        )
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
            raise ValueError("target palm quaternion must contain four finite values")
        if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1.0e-5):
            raise ValueError("target palm quaternion must be normalized")
        positive = (
            self.object_radius_m,
            self.open_gate_norm_m,
            self.closed_gate_norm_m,
            self.max_object_drift_m,
            self.max_replan_step_m,
            self.max_replan_wall_time_s,
        )
        if any(float(value) <= 0.0 for value in positive):
            raise ValueError("profile radii, gates and retry budgets must be positive")
        if self.max_replan_attempts < 1:
            raise ValueError("max_replan_attempts must be positive")


@dataclass(frozen=True)
class CurrentReferencePalmCompensation:
    live_virtual_position: np.ndarray
    reference_virtual_position: np.ndarray
    measured_target_error: np.ndarray
    desired_physical_site_position: np.ndarray
    raw_reference_compensation: np.ndarray
    applied_reference_compensation: np.ndarray
    corrected_reference_virtual_position: np.ndarray
    compensated_site_target: np.ndarray
    clipped: bool


def current_reference_palm_compensation(
    *,
    live_site_position: np.ndarray,
    live_site_rotation: np.ndarray,
    reference_site_position: np.ndarray,
    reference_site_rotation: np.ndarray,
    live_object_capture_position: np.ndarray,
    palm_point_local: np.ndarray,
    target_site_rotation: np.ndarray,
    gain: float = 1.0,
    max_step_m: float,
) -> CurrentReferencePalmCompensation:
    """Apply live Cartesian error to this iteration's current reference.

    Physical joints do not enter this function.  The returned site target must
    be solved from the current reference seed as a complete fixed-root IK
    motion; it must never be applied as a direct joint/reference offset.
    """

    live_site_position = np.asarray(live_site_position, dtype=np.float64)
    reference_site_position = np.asarray(reference_site_position, dtype=np.float64)
    live_object_capture_position = np.asarray(
        live_object_capture_position, dtype=np.float64
    )
    palm_point_local = np.asarray(palm_point_local, dtype=np.float64)
    live_site_rotation = np.asarray(live_site_rotation, dtype=np.float64)
    reference_site_rotation = np.asarray(reference_site_rotation, dtype=np.float64)
    target_site_rotation = np.asarray(target_site_rotation, dtype=np.float64)
    for name, value in (
        ("live_site_position", live_site_position),
        ("reference_site_position", reference_site_position),
        ("live_object_capture_position", live_object_capture_position),
        ("palm_point_local", palm_point_local),
    ):
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(f"{name} must have shape [3] and be finite")
    for name, value in (
        ("live_site_rotation", live_site_rotation),
        ("reference_site_rotation", reference_site_rotation),
        ("target_site_rotation", target_site_rotation),
    ):
        if value.shape != (3, 3) or not np.isfinite(value).all():
            raise ValueError(f"{name} must have shape [3,3] and be finite")
    if gain <= 0.0 or max_step_m <= 0.0:
        raise ValueError("gain and max_step_m must be positive")

    live_virtual = live_site_position + live_site_rotation @ palm_point_local
    reference_virtual = (
        reference_site_position + reference_site_rotation @ palm_point_local
    )
    error = live_object_capture_position - live_virtual
    raw = float(gain) * error
    raw_norm = float(np.linalg.norm(raw))
    clipped = raw_norm > float(max_step_m)
    applied = raw * (float(max_step_m) / raw_norm) if clipped else raw.copy()
    corrected_reference_virtual = reference_virtual + applied
    desired_physical_site = (
        live_object_capture_position - target_site_rotation @ palm_point_local
    )
    compensated_site = (
        corrected_reference_virtual - target_site_rotation @ palm_point_local
    )
    return CurrentReferencePalmCompensation(
        live_virtual_position=live_virtual,
        reference_virtual_position=reference_virtual,
        measured_target_error=error,
        desired_physical_site_position=desired_physical_site,
        raw_reference_compensation=raw,
        applied_reference_compensation=applied,
        corrected_reference_virtual_position=corrected_reference_virtual,
        compensated_site_target=compensated_site,
        clipped=clipped,
    )
