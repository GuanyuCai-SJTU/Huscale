#!/usr/bin/env python3
"""Generate a standalone G1 SONIC navigation motion and append task IK.

This is deliberately independent of Kimodo.  SONIC runs offline to create a
50 Hz navigation MotionLib reference, then the project's existing task1 IK
result is appended.  MuJoCo tracks the completed file with the user's trained
low-level policy; no SONIC runtime controller is involved.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Iterable

import joblib
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as Rotation
from scipy.spatial.transform import Slerp


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from humanoidverse.deploy_gripper.route_planner_2d import (  # noqa: E402
    NATURAL_ENDPOINT_SAFETY_MARGIN_CAP_M,
)

CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
MUJOCO_TO_ISAACLAB = np.asarray(
    [
        0,
        6,
        12,
        1,
        7,
        13,
        2,
        8,
        14,
        3,
        9,
        15,
        22,
        4,
        10,
        16,
        23,
        5,
        11,
        17,
        24,
        18,
        25,
        19,
        26,
        20,
        27,
        21,
        28,
    ],
    dtype=np.int64,
)
ISAACLAB_TO_MUJOCO = np.argsort(MUJOCO_TO_ISAACLAB)

from scripts.g1_csv_to_motionlib_pkl import (  # noqa: E402
    G1_29DOF_DOF_NAMES,
    build_g1_pose_aa,
    resolve_g1_extend_body_names,
)
from scripts.append_grasp_ik_motion_segment import (  # noqa: E402
    append_grasp_ik_motion_segment,
)
from scripts.g1_sonic_planner_token_synthesis import (  # noqa: E402
    PlannerTokenMotion,
    PlannerTokenSynthesisConfig,
    SONIC_UPPER_BODY_ISAACLAB_INDICES,
    synthesize_planner_token_motion,
)
from scripts.retarget_npz_to_motionlib_pkl import parse_motion_mjcf  # noqa: E402


DEFAULT_MJCF_PATH = (
    REPO_ROOT
    / "humanoidverse/data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml"
)
DEFAULT_29DOF_CONFIG_PATH = (
    REPO_ROOT / "humanoidverse/config/robot/g1/g1_29dof.yaml"
)


def _normalize_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _yaw_quat_xyzw(yaw: np.ndarray) -> np.ndarray:
    yaw = np.asarray(yaw, dtype=np.float64)
    result = np.zeros((len(yaw), 4), dtype=np.float32)
    result[:, 2] = np.sin(0.5 * yaw)
    result[:, 3] = np.cos(0.5 * yaw)
    return result


def _quat_yaw_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    x, y, z, w = np.moveaxis(quat, -1, 0)
    return np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _interpolate_yaw(start: float, end: float, count: int) -> np.ndarray:
    delta = float(_normalize_angle(float(end) - float(start)))
    return float(start) + np.linspace(0.0, 1.0, count, dtype=np.float64) * delta


def _clamp_facing_to_nonnegative_forward(
    desired_yaw: np.ndarray, movement_yaw: float
) -> np.ndarray:
    return _clamp_facing_to_forward_cone(
        desired_yaw, movement_yaw, max_offset_rad=0.5 * np.pi
    )


def _clamp_facing_to_forward_cone(
    desired_yaw: np.ndarray,
    movement_yaw: float,
    *,
    max_offset_rad: float,
) -> np.ndarray:
    if not 0.0 <= float(max_offset_rad) <= 0.5 * np.pi:
        raise ValueError("max_offset_rad must be in [0, pi/2]")
    relative = _normalize_angle(np.asarray(desired_yaw) - float(movement_yaw))
    relative = np.clip(relative, -float(max_offset_rad), float(max_offset_rad))
    return float(movement_yaw) + relative


def _forward_facing_with_target_visibility(
    target_bearing: np.ndarray,
    movement_yaw: float,
    *,
    max_facing_offset_rad: float,
    target_camera_half_fov_rad: float,
) -> np.ndarray:
    """Stay tangent-facing unless the target would leave the camera FOV."""

    if not 0.0 <= float(target_camera_half_fov_rad) <= np.pi:
        raise ValueError("target_camera_half_fov_rad must be in [0, pi]")
    relative_target = _normalize_angle(
        np.asarray(target_bearing) - float(movement_yaw)
    )
    required_offset = np.sign(relative_target) * np.maximum(
        0.0, np.abs(relative_target) - float(target_camera_half_fov_rad)
    )
    required_offset = np.clip(
        required_offset,
        -float(max_facing_offset_rad),
        float(max_facing_offset_rad),
    )
    return float(movement_yaw) + required_offset


def _omnidirectional_target_facing(
    target_bearing: np.ndarray,
    movement_yaw: float | np.ndarray,
    *,
    segment_length_m: float,
    short_omni_offset_rad: float,
    long_forward_offset_rad: float,
    omni_decay_distance_m: float,
) -> tuple[np.ndarray, float]:
    """Allow omnidirectional facing only for centimetre-scale corrections.

    The compact-support smoother reaches zero at ``omni_decay_distance_m``.
    Beyond that distance the torso stays inside the narrow long-travel cone;
    no 0.8 m corridor or curvature constraint is introduced.
    """

    micro_distance = max(1.0e-6, float(omni_decay_distance_m))
    short_offset = float(short_omni_offset_rad)
    long_offset = float(long_forward_offset_rad)
    normalized = min(1.0, max(0.0, float(segment_length_m)) / micro_distance)
    weight = (1.0 - normalized * normalized) ** 2
    max_offset = long_offset + (short_offset - long_offset) * weight
    movement = np.asarray(movement_yaw, dtype=np.float64)
    relative_target = _normalize_angle(
        np.asarray(target_bearing, dtype=np.float64) - movement
    )
    facing = movement + np.clip(
        relative_target, -max_offset, max_offset
    )
    return np.asarray(facing, dtype=np.float64), float(max_offset)


def _blend_facing_while_moving(
    current_yaw: float,
    desired_yaw: np.ndarray,
    *,
    transition_s: float,
) -> np.ndarray:
    """Remove a segment-boundary yaw jump while translation continues."""

    desired = np.asarray(desired_yaw, dtype=np.float64).reshape(-1)
    if not len(desired):
        return desired
    unwrapped = np.unwrap(np.concatenate(([float(current_yaw)], desired)))[1:]
    transition_count = min(
        len(unwrapped),
        max(1, int(round(max(0.0, float(transition_s)) * CONTROL_HZ)) + 1),
    )
    if transition_count <= 1:
        return unwrapped
    initial_offset = float(unwrapped[0] - float(current_yaw))
    alpha = np.linspace(0.0, 1.0, transition_count, dtype=np.float64)
    smooth = alpha * alpha * (3.0 - 2.0 * alpha)
    result = unwrapped.copy()
    result[:transition_count] -= initial_offset * (1.0 - smooth)
    return result


def _stationary_turn_yaw(
    start_yaw: float,
    end_yaw: float,
    *,
    minimum_duration_s: float,
    max_rate_deg_s: float,
) -> np.ndarray:
    delta = float(_normalize_angle(float(end_yaw) - float(start_yaw)))
    duration = max(
        float(minimum_duration_s),
        abs(math.degrees(delta)) / max(1.0e-6, float(max_rate_deg_s)),
    )
    count = max(2, int(math.ceil(duration * CONTROL_HZ)) + 1)
    amount = np.linspace(0.0, 1.0, count, dtype=np.float64)
    amount = amount**3 * (amount * (amount * 6.0 - 15.0) + 10.0)
    return float(start_yaw) + amount * delta


def _terminal_decelerated_amount(
    length_m: float,
    *,
    speed_m_s: float,
    deceleration_s: float,
) -> np.ndarray:
    """Sample segment progress with a cosine ramp to zero terminal speed."""

    length = float(length_m)
    speed = float(speed_m_s)
    requested_deceleration = float(deceleration_s)
    if length <= 0.0 or speed <= 0.0:
        raise ValueError("terminal segment length and speed must be positive")
    if requested_deceleration <= 0.0:
        count = max(2, int(math.ceil(length / speed * CONTROL_HZ)) + 1)
        return np.linspace(0.0, 1.0, count, dtype=np.float64)

    # Integral of v/2 * (1 + cos(pi*t/T)) over [0,T] is v*T/2.
    # Short segments use the largest feasible T and skip the cruise interval.
    deceleration = min(requested_deceleration, 2.0 * length / speed)
    deceleration_distance = 0.5 * speed * deceleration
    cruise_distance = max(0.0, length - deceleration_distance)
    cruise_duration = cruise_distance / speed
    duration = cruise_duration + deceleration
    count = max(2, int(math.ceil(duration * CONTROL_HZ)) + 1)
    time_s = np.linspace(0.0, duration, count, dtype=np.float64)
    distance = np.empty_like(time_s)
    cruising = time_s <= cruise_duration
    distance[cruising] = speed * time_s[cruising]
    tau = time_s[~cruising] - cruise_duration
    distance[~cruising] = cruise_distance + 0.5 * speed * (
        tau + deceleration / np.pi * np.sin(np.pi * tau / deceleration)
    )
    amount = np.clip(distance / length, 0.0, 1.0)
    amount[0] = 0.0
    amount[-1] = 1.0
    return amount


def _route_slowdown_obstacles(
    obstacles: Iterable[dict[str, Any]] | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Keep table-sized, low obstacles that should influence gait speed."""

    result: list[tuple[np.ndarray, np.ndarray]] = []
    for item in obstacles or ():
        if not isinstance(item, dict):
            continue
        lower = np.asarray(item.get("min_xy", []), dtype=np.float64)
        upper = np.asarray(item.get("max_xy", []), dtype=np.float64)
        z_range = np.asarray(item.get("z_range", [0.0, 0.0]), dtype=np.float64)
        if lower.shape != (2,) or upper.shape != (2,) or z_range.shape != (2,):
            continue
        extent = upper - lower
        source = str(item.get("source", "")).lower()
        table_sized = source == "table" or (
            float(np.max(extent)) >= 0.30 and float(z_range[0]) < 0.90
        )
        if table_sized and np.all(extent > 0.0):
            result.append((lower, upper))
    return result


def _point_aabb_clearance_xy(
    points: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    outside = np.maximum(np.maximum(lower[None, :] - points, 0.0), points - upper[None, :])
    return np.linalg.norm(outside, axis=1)


def _minimum_root_clearance_to_obstacles_xy(
    root_xy: np.ndarray,
    obstacles: Iterable[dict[str, Any]] | None,
) -> float | None:
    boxes = _route_slowdown_obstacles(obstacles)
    if not boxes:
        return None
    points = np.asarray(root_xy, dtype=np.float64).reshape(-1, 2)
    return float(
        min(
            np.min(_point_aabb_clearance_xy(points, lower, upper))
            for lower, upper in boxes
        )
    )


def _adaptive_segment_amount(
    start: np.ndarray,
    end: np.ndarray,
    *,
    max_speed_m_s: float,
    min_speed_m_s: float,
    start_turn_rad: float,
    end_turn_rad: float,
    start_at_rest: bool,
    end_at_rest: bool,
    slowdown_obstacles: list[tuple[np.ndarray, np.ndarray]],
    near_obstacle_clearance_m: float,
    open_obstacle_clearance_m: float,
    curve_slowdown_distance_m: float,
    max_acceleration_m_s2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-parameterize one line segment with continuous speed transitions."""

    delta = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(delta))
    # Sub-millimetre arc-length knots keep the acceleration envelope smooth at
    # 50 Hz; a coarse grid otherwise turns the first/last 5 mm into a constant
    # low-speed step even though the velocity limit itself is continuous.
    dense_count = max(2, int(math.ceil(length / 0.0005)) + 1)
    distance = np.linspace(0.0, length, dense_count, dtype=np.float64)
    points = start[None, :] + distance[:, None] / length * delta[None, :]
    speed_limit = np.full(dense_count, float(max_speed_m_s), dtype=np.float64)

    if slowdown_obstacles:
        clearance = np.min(
            np.stack(
                [
                    _point_aabb_clearance_xy(points, lower, upper)
                    for lower, upper in slowdown_obstacles
                ],
                axis=0,
            ),
            axis=0,
        )
        span = max(
            1.0e-6,
            float(open_obstacle_clearance_m) - float(near_obstacle_clearance_m),
        )
        amount = np.clip(
            (clearance - float(near_obstacle_clearance_m)) / span, 0.0, 1.0
        )
        amount = amount * amount * (3.0 - 2.0 * amount)
        obstacle_limit = float(min_speed_m_s) + amount * (
            float(max_speed_m_s) - float(min_speed_m_s)
        )
        speed_limit = np.minimum(speed_limit, obstacle_limit)

    influence_distance = max(1.0e-6, float(curve_slowdown_distance_m))
    start_severity = min(1.0, abs(float(start_turn_rad)) / (0.5 * np.pi))
    end_severity = min(1.0, abs(float(end_turn_rad)) / (0.5 * np.pi))
    curvature_influence = np.maximum(
        start_severity * np.exp(-distance / influence_distance),
        end_severity * np.exp(-(length - distance) / influence_distance),
    )
    curvature_limit = float(max_speed_m_s) * (1.0 - 0.40 * curvature_influence)
    speed_limit = np.minimum(speed_limit, np.maximum(min_speed_m_s, curvature_limit))

    acceleration = max(1.0e-3, float(max_acceleration_m_s2))
    speed = np.maximum(speed_limit, 1.0e-4)
    if start_at_rest:
        speed[0] = 0.0
    for index in range(1, dense_count):
        ds = distance[index] - distance[index - 1]
        speed[index] = min(
            speed[index], math.sqrt(speed[index - 1] ** 2 + 2.0 * acceleration * ds)
        )
    if end_at_rest:
        speed[-1] = 0.0
    for index in range(dense_count - 2, -1, -1):
        ds = distance[index + 1] - distance[index]
        speed[index] = min(
            speed[index], math.sqrt(speed[index + 1] ** 2 + 2.0 * acceleration * ds)
        )

    average_speed = 0.5 * (speed[:-1] + speed[1:])
    interval_s = np.diff(distance) / np.maximum(average_speed, 1.0e-4)
    dense_time = np.concatenate(([0.0], np.cumsum(interval_s)))
    count = max(2, int(math.ceil(float(dense_time[-1]) * CONTROL_HZ)) + 1)
    # Use uniform samples including the exact endpoint.  Replacing only the
    # last nominal 20 ms timestamp by the shorter residual interval creates a
    # one-frame speed notch at every polyline seam once the output is labelled
    # as fixed-rate 50 Hz.
    sample_time = np.linspace(0.0, dense_time[-1], count, dtype=np.float64)
    sample_distance = np.interp(sample_time, dense_time, distance)
    amount = np.clip(sample_distance / length, 0.0, 1.0)
    sampled_speed = np.interp(sample_time, dense_time, speed)
    return amount, sampled_speed, speed_limit


def _append_phase(
    xy_parts: list[np.ndarray],
    yaw_parts: list[np.ndarray],
    phase_parts: list[np.ndarray],
    xy: np.ndarray,
    yaw: np.ndarray,
    phase: str,
) -> None:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    yaw = np.asarray(yaw, dtype=np.float64).reshape(-1)
    if len(xy) != len(yaw):
        raise ValueError(f"phase {phase!r} has mismatched xy/yaw lengths")
    if xy_parts:
        xy = xy[1:]
        yaw = yaw[1:]
    if not len(xy):
        return
    xy_parts.append(xy)
    yaw_parts.append(yaw)
    phase_parts.append(np.full(len(xy), phase, dtype="<U48"))


def _polyline_points_at_distance(
    points: np.ndarray,
    cumulative_distance: np.ndarray,
    query_distance: np.ndarray,
) -> np.ndarray:
    """Interpolate world-XY points at monotonically increasing arc distances."""

    query = np.clip(
        np.asarray(query_distance, dtype=np.float64),
        float(cumulative_distance[0]),
        float(cumulative_distance[-1]),
    )
    return np.stack(
        [
            np.interp(query, cumulative_distance, points[:, axis])
            for axis in range(2)
        ],
        axis=1,
    )


def _limit_moving_yaw_rate(
    start_yaw: float,
    desired_yaw: np.ndarray,
    *,
    max_rate_deg_s: float,
) -> np.ndarray:
    """Rate-limit an unwrapped facing command without creating a static turn."""

    desired = np.asarray(desired_yaw, dtype=np.float64).reshape(-1)
    if not len(desired):
        return desired
    max_step = math.radians(float(max_rate_deg_s)) / CONTROL_HZ
    result = np.empty_like(desired)
    previous = float(start_yaw)
    for index, target in enumerate(desired):
        delta = float(_normalize_angle(float(target) - previous))
        previous += float(np.clip(delta, -max_step, max_step))
        result[index] = previous
    return result


def sample_route_xy_yaw_50hz(
    route_points_xy: Iterable[Iterable[float]],
    *,
    start_yaw_rad: float,
    goal_yaw_rad: float,
    target_xy: Iterable[float],
    path_facing_only: bool = False,
    obstacles: Iterable[dict[str, Any]] | None = None,
    speed_m_s: float = 0.40,
    slow_speed_m_s: float | None = None,
    corner_dwell_s: float = 0.16,
    terminal_settle_s: float = 0.60,
    terminal_deceleration_s: float = 1.20,
    max_lateral_segment_m: float | None = None,
    max_long_target_facing_offset_deg: float | None = None,
    max_short_omni_facing_offset_deg: float = 110.0,
    min_long_forward_facing_offset_deg: float = 12.0,
    omni_freedom_decay_m: float = 0.10,
    facing_transition_s: float = 0.50,
    max_stationary_turn_rate_deg_s: float = 90.0,
    terminal_turn_excursion_m: float = 0.12,
    terminal_facing_blend_distance_m: float = 0.35,
    facing_lookahead_m: float = 0.28,
    max_moving_turn_rate_deg_s: float = 105.0,
    near_obstacle_clearance_m: float = 0.28,
    open_obstacle_clearance_m: float = 0.60,
    curve_slowdown_distance_m: float = 0.35,
    max_acceleration_m_s2: float = 0.45,
    corner_stop_angle_deg: float = 30.0,
    target_camera_half_fov_deg: float = 45.0,
    departure_retreat_m: float = 0.0,
    validated_start_escape: bool = False,
) -> dict[str, np.ndarray | float | list[dict[str, Any]]]:
    """Sample a route with continuous target-visible omnidirectional facing.

    No curvature or forced straight corridor is imposed here. Short route
    corrections may contain lateral or modest reverse motion, but this freedom
    reaches zero after ``omni_freedom_decay_m``. Longer legs face a point ahead
    on the global polyline and turn continuously while translating. Ordinary
    corners never insert a stationary pre-alignment phase.
    """

    points = np.asarray(list(route_points_xy), dtype=np.float64)
    target_xy = np.asarray(list(target_xy), dtype=np.float64).reshape(2)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError(f"route_points_xy must have shape [N,2], got {points.shape}")
    if not np.isfinite(points).all() or not np.isfinite(target_xy).all():
        raise ValueError("route points and target must be finite")
    if speed_m_s <= 0.0:
        raise ValueError("speed_m_s must be positive")
    if slow_speed_m_s is None:
        slow_speed_m_s = float(speed_m_s)
    if not 0.0 < slow_speed_m_s <= speed_m_s:
        raise ValueError("slow_speed_m_s must be in (0, speed_m_s]")
    if corner_dwell_s < 0.0 or terminal_settle_s < 0.0:
        raise ValueError("dwell/settle durations must be nonnegative")
    if not 90.0 <= max_short_omni_facing_offset_deg <= 120.0:
        raise ValueError("max_short_omni_facing_offset_deg must be in [90, 120]")
    if not 0.0 <= min_long_forward_facing_offset_deg <= 90.0:
        raise ValueError("min_long_forward_facing_offset_deg must be in [0, 90]")
    if min_long_forward_facing_offset_deg > max_short_omni_facing_offset_deg:
        raise ValueError("long forward offset cannot exceed short omni offset")
    if omni_freedom_decay_m <= 0.0 or facing_transition_s < 0.0:
        raise ValueError("omni decay must be positive and facing transition nonnegative")
    if max_stationary_turn_rate_deg_s <= 0.0:
        raise ValueError("max_stationary_turn_rate_deg_s must be positive")
    if terminal_turn_excursion_m < 0.0:
        raise ValueError("terminal_turn_excursion_m must be nonnegative")
    if terminal_facing_blend_distance_m < 0.0:
        raise ValueError("terminal_facing_blend_distance_m must be nonnegative")
    if facing_lookahead_m <= 0.0 or max_moving_turn_rate_deg_s <= 0.0:
        raise ValueError("facing lookahead and moving turn rate must be positive")
    if not 0.0 <= near_obstacle_clearance_m < open_obstacle_clearance_m:
        raise ValueError("obstacle slowdown clearances must be ordered and nonnegative")
    if curve_slowdown_distance_m <= 0.0 or max_acceleration_m_s2 <= 0.0:
        raise ValueError("curve slowdown distance and acceleration must be positive")
    if not 0.0 <= corner_stop_angle_deg <= 180.0:
        raise ValueError("corner_stop_angle_deg must be in [0, 180]")
    if not 0.0 <= target_camera_half_fov_deg <= 180.0:
        raise ValueError("target_camera_half_fov_deg must be in [0, 180]")

    xy_parts: list[np.ndarray] = []
    yaw_parts: list[np.ndarray] = []
    phase_parts: list[np.ndarray] = []
    segment_records: list[dict[str, Any]] = []
    current_yaw = float(start_yaw_rad)
    route_length = 0.0
    slowdown_obstacles = _route_slowdown_obstacles(obstacles)
    segment_delta = np.diff(points, axis=0)
    segment_length = np.linalg.norm(segment_delta, axis=1)
    if np.any(segment_length <= 1.0e-8):
        keep = np.concatenate(([True], segment_length > 1.0e-8))
        points = points[keep]
        segment_delta = np.diff(points, axis=0)
        segment_length = np.linalg.norm(segment_delta, axis=1)
    cumulative_distance = np.concatenate(([0.0], np.cumsum(segment_length)))
    if not math.isfinite(departure_retreat_m) or not 0.0 <= departure_retreat_m <= 0.25:
        raise ValueError("departure_retreat_m must be finite and in [0, 0.25]")
    if departure_retreat_m:
        expected = points[0] - departure_retreat_m * np.array(
            [math.cos(start_yaw_rad), math.sin(start_yaw_rad)])
        if len(points) < 3 or not np.allclose(points[1], expected, atol=1e-5, rtol=0):
            raise ValueError("Route must begin with the collision-checked straight retreat waypoint")
    segment_heading = np.arctan2(segment_delta[:, 1], segment_delta[:, 0])
    boundary_turn = np.zeros(len(points), dtype=np.float64)
    for boundary_index in range(1, len(points) - 1):
        boundary_turn[boundary_index] = abs(
            float(
                _normalize_angle(
                    segment_heading[boundary_index]
                    - segment_heading[boundary_index - 1]
                )
            )
        )
    for segment_index in range(len(points) - 1):
        start = points[segment_index]
        end = points[segment_index + 1]
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1e-8:
            continue
        route_length += length
        movement_yaw = math.atan2(float(delta[1]), float(delta[0]))
        start_turn = float(boundary_turn[segment_index])
        end_turn = float(boundary_turn[segment_index + 1])
        # Internal corners remain moving turns. Curvature severity still lowers
        # the speed limit on both sides of the corner, but never creates an XY
        # dwell followed by a diagonal departure.
        start_at_rest = segment_index == 0
        end_at_rest = segment_index == len(points) - 2
        retreat_segment = bool(
            (departure_retreat_m or validated_start_escape)
            and segment_index == 0
        )
        if (departure_retreat_m or validated_start_escape) and segment_index == 1:
            start_at_rest = True
        if retreat_segment:
            end_at_rest = True
        segment_acceleration = float(max_acceleration_m_s2)
        if segment_index == len(points) - 2 and terminal_deceleration_s > 0.0:
            segment_acceleration = min(
                segment_acceleration,
                float(speed_m_s) / float(terminal_deceleration_s),
            )
        amount, sampled_speed, dense_speed_limit = _adaptive_segment_amount(
            start,
            end,
            max_speed_m_s=min(speed_m_s, 0.15) if retreat_segment else speed_m_s,
            min_speed_m_s=min(slow_speed_m_s, 0.15) if retreat_segment else slow_speed_m_s,
            start_turn_rad=start_turn,
            end_turn_rad=end_turn,
            start_at_rest=start_at_rest,
            end_at_rest=end_at_rest,
            slowdown_obstacles=slowdown_obstacles,
            near_obstacle_clearance_m=near_obstacle_clearance_m,
            open_obstacle_clearance_m=open_obstacle_clearance_m,
            curve_slowdown_distance_m=curve_slowdown_distance_m,
            max_acceleration_m_s2=segment_acceleration,
        )
        move_xy = start[None, :] + amount[:, None] * delta[None, :]
        bearing = np.arctan2(
            target_xy[1] - move_xy[:, 1],
            target_xy[0] - move_xy[:, 0],
        )
        route_distance = cumulative_distance[segment_index] + amount * length
        segment_lookahead_m = min(
            float(facing_lookahead_m),
            max(float(omni_freedom_decay_m), 0.5 * length),
        )
        lookahead_distance = np.minimum(
            route_distance + segment_lookahead_m, cumulative_distance[-1]
        )
        lookahead_xy = _polyline_points_at_distance(
            points, cumulative_distance, lookahead_distance
        )
        lookahead_delta = lookahead_xy - move_xy
        lookahead_norm = np.linalg.norm(lookahead_delta, axis=1)
        path_yaw = np.full(len(move_xy), movement_yaw, dtype=np.float64)
        valid_lookahead = lookahead_norm > 1.0e-8
        path_yaw[valid_lookahead] = np.arctan2(
            lookahead_delta[valid_lookahead, 1],
            lookahead_delta[valid_lookahead, 0],
        )
        if path_facing_only:
            move_yaw, max_offset_rad = path_yaw, 0.0
        else:
            move_yaw, max_offset_rad = _omnidirectional_target_facing(
                bearing,
                path_yaw,
                segment_length_m=length,
                short_omni_offset_rad=math.radians(max_short_omni_facing_offset_deg),
                long_forward_offset_rad=math.radians(min_long_forward_facing_offset_deg),
                omni_decay_distance_m=omni_freedom_decay_m,
            )
        move_yaw = _blend_facing_while_moving(
            current_yaw,
            move_yaw,
            transition_s=facing_transition_s,
        )
        terminal_facing_prealign_used = False
        if (
            segment_index == len(points) - 2
            and terminal_facing_blend_distance_m > 0.0
        ):
            # Finish the ordinary interaction-facing change while the robot is
            # already walking its final leg.  This does not alter route XY or
            # impose a straight corridor; it only avoids postponing a small
            # yaw correction until after the pelvis has arrived and forcing a
            # separate low-speed stepping loop at the goal.
            blend_distance = min(
                float(terminal_facing_blend_distance_m),
                float(cumulative_distance[-1]),
            )
            if blend_distance > 1.0e-8:
                remaining_distance = cumulative_distance[-1] - route_distance
                terminal_amount = np.clip(
                    1.0 - remaining_distance / blend_distance, 0.0, 1.0
                )
                terminal_amount = terminal_amount**3 * (
                    terminal_amount
                    * (terminal_amount * 6.0 - 15.0)
                    + 10.0
                )
                goal_delta = _normalize_angle(float(goal_yaw_rad) - move_yaw)
                move_yaw = move_yaw + terminal_amount * goal_delta
                terminal_facing_prealign_used = bool(
                    np.max(terminal_amount, initial=0.0) > 0.0
                )
        move_yaw = _limit_moving_yaw_rate(
            current_yaw,
            move_yaw,
            max_rate_deg_s=max_moving_turn_rate_deg_s,
        )
        policy = "lookahead_forward_with_micro_omni"
        if retreat_segment:
            # A collision-checked first connector may move in any direction.
            # Keep the interaction heading fixed so the carrying arm does not
            # rotate across the tabletop while clearing the support.
            move_yaw[:] = start_yaw_rad
            policy = (
                "authored_short_backward_departure"
                if departure_retreat_m
                else "validated_shared_connector_departure"
            )
            max_offset_rad = math.pi
        _append_phase(
            xy_parts,
            yaw_parts,
            phase_parts,
            move_xy,
            move_yaw,
            f"route_{policy}_{segment_index}",
        )
        current_yaw = float(move_yaw[-1])
        segment_records.append(
            {
                "segment_index": int(segment_index),
                "length_m": length,
                "movement_yaw_rad": movement_yaw,
                "facing_policy": policy,
                "max_movement_facing_offset_deg": math.degrees(max_offset_rad),
                "max_commanded_movement_facing_offset_deg": float(
                    np.max(
                        np.abs(
                            np.degrees(
                                _normalize_angle(move_yaw - movement_yaw)
                            )
                        )
                    )
                ),
                "command_speed_min_m_s": float(np.min(sampled_speed)),
                "command_speed_max_m_s": float(np.max(sampled_speed)),
                "geometric_speed_limit_min_m_s": float(
                    np.min(dense_speed_limit)
                ),
                "start_turn_deg": math.degrees(start_turn),
                "end_turn_deg": math.degrees(end_turn),
                "start_at_rest": bool(start_at_rest),
                "end_at_rest": bool(end_at_rest),
                "forward_prealign_used": False,
                "terminal_facing_prealign_used": terminal_facing_prealign_used,
                "terminal_facing_blend_distance_m": (
                    float(terminal_facing_blend_distance_m)
                    if terminal_facing_prealign_used
                    else 0.0
                ),
                "moving_turn_used": bool(
                    np.max(np.abs(_normalize_angle(move_yaw - move_yaw[0])))
                    > math.radians(1.0)
                ),
                "facing_lookahead_m": float(segment_lookahead_m),
            }
        )

    if not xy_parts:
        raise ValueError("route contains no nonzero-length segment")
    settle_count = max(2, int(round(terminal_settle_s * CONTROL_HZ)) + 1)
    settle_xy = np.repeat(points[-1][None, :], settle_count, axis=0)
    terminal_turn_delta = abs(
        float(_normalize_angle(float(goal_yaw_rad) - current_yaw))
    )
    # A facing-only target lets the public planner rotate its floating base
    # while both feet remain nearly planted. Give SONIC a small out-and-back
    # translation along the already validated final route corridor, so the
    # learned locomotion policy must transfer support and replant both feet.
    # The excursion returns exactly to the authored endpoint before stand.
    if (
        terminal_turn_delta > math.radians(4.0)
        and terminal_turn_excursion_m > 0.0
        and settle_count >= 3
    ):
        back = points[-2] - points[-1]
        back_norm = float(np.linalg.norm(back))
        if back_norm > 1.0e-8:
            back /= back_norm
            turn_duration_s = max(
                1.0,
                terminal_turn_delta
                / math.radians(float(max_stationary_turn_rate_deg_s)),
            )
            turn_count = min(
                settle_count,
                max(3, int(round(turn_duration_s * CONTROL_HZ)) + 1),
            )
            turn_u = np.linspace(0.0, 1.0, turn_count, dtype=np.float64)
            excursion = float(terminal_turn_excursion_m) * np.sin(
                math.pi * turn_u
            )
            settle_xy[:turn_count] += excursion[:, None] * back[None, :]
    settle_yaw = _interpolate_yaw(current_yaw, goal_yaw_rad, settle_count)
    _append_phase(
        xy_parts,
        yaw_parts,
        phase_parts,
        settle_xy,
        settle_yaw,
        "navigation_settle",
    )
    xy = np.concatenate(xy_parts, axis=0).astype(np.float32)
    yaw = np.unwrap(np.concatenate(yaw_parts, axis=0)).astype(np.float32)
    phase_name = np.concatenate(phase_parts, axis=0)
    return {
        "xy": xy,
        "yaw": yaw,
        "phase_name": phase_name,
        "route_length_m": float(route_length),
        "segments": segment_records,
    }


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _target_xy(metadata: dict[str, Any], target_name: str) -> np.ndarray:
    for item in metadata.get("scene_graph", {}).get("objects", []) or []:
        if isinstance(item, dict) and str(item.get("name")) == str(target_name):
            position = np.asarray(
                item.get("pose", {}).get("position", []), dtype=np.float64
            )
            if position.shape == (3,) and np.isfinite(position[:2]).all():
                return position[:2]
    raise ValueError(f"scene metadata has no finite target object {target_name!r}")


def _normalize_quaternions(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 1e-12):
        raise ValueError("motion contains an invalid quaternion")
    return (quat / norms).astype(np.float32)


def _resample_motion_fields(
    motion: dict[str, Any],
    *,
    start_frame: int,
    source_fps: float,
    target_fps: float,
) -> dict[str, np.ndarray]:
    dof = np.asarray(motion["dof"], dtype=np.float32)[start_frame:]
    extra = np.asarray(motion["extra_dof"], dtype=np.float32)[start_frame:]
    root_pos = np.asarray(motion["root_trans_offset"], dtype=np.float32)[start_frame:]
    root_quat = _normalize_quaternions(
        np.asarray(motion["root_rot"], dtype=np.float32)[start_frame:]
    )
    if len(dof) < 2:
        raise ValueError("IK suffix must contain at least two frames")
    source_times = np.arange(len(dof), dtype=np.float64) / float(source_fps)
    duration = float(source_times[-1])
    target_count = int(round(duration * float(target_fps))) + 1
    target_times = np.arange(target_count, dtype=np.float64) / float(target_fps)
    target_times[-1] = duration

    def linear(values: np.ndarray) -> np.ndarray:
        result = np.empty((target_count, values.shape[1]), dtype=np.float32)
        for column in range(values.shape[1]):
            result[:, column] = np.interp(
                target_times, source_times, values[:, column]
            )
        return result

    rotations = Rotation.from_quat(root_quat)
    root_quat_50 = Slerp(source_times, rotations)(target_times).as_quat()
    return {
        "dof": linear(dof),
        "extra_dof": linear(extra),
        "root_pos": linear(root_pos),
        "root_quat_xyzw": _normalize_quaternions(root_quat_50),
    }


def _assemble_full_mujoco_q(
    dof: np.ndarray,
    motor_names: tuple[str, ...],
    extra_dof: np.ndarray,
    extra_dof_names: tuple[str, ...],
) -> np.ndarray:
    dof = np.asarray(dof, dtype=np.float32)
    extra_dof = np.asarray(extra_dof, dtype=np.float32)
    if dof.shape[0] != extra_dof.shape[0]:
        raise ValueError("body and extra DoF sequences have different lengths")
    source: dict[str, np.ndarray] = {
        name: dof[:, index] for index, name in enumerate(motor_names)
    }
    source.update(
        {
            name: extra_dof[:, index]
            for index, name in enumerate(extra_dof_names)
        }
    )
    missing = [name for name in G1_29DOF_DOF_NAMES if name not in source]
    if missing:
        raise ValueError(f"MotionLib motion is missing G1 joints: {missing}")
    return np.stack([source[name] for name in G1_29DOF_DOF_NAMES], axis=1)


def _trim_terminal_static_motion(
    joint_q_mujoco: np.ndarray,
    root_pos: np.ndarray,
    root_quat_xyzw: np.ndarray,
    *,
    hold_s: float | None,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Limit an exact terminal hold without changing the moving suffix."""

    if hold_s is None:
        return joint_q_mujoco, root_pos, root_quat_xyzw, 0
    if hold_s < 0.0:
        raise ValueError(f"terminal IK hold must be non-negative, got {hold_s}")
    keep_frames = max(1, int(round(float(hold_s) * float(fps))) + 1)
    terminal_q = np.asarray(joint_q_mujoco[-1], dtype=np.float64)
    terminal_pos = np.asarray(root_pos[-1], dtype=np.float64)
    terminal_quat = np.asarray(root_quat_xyzw[-1], dtype=np.float64)
    static_start = len(joint_q_mujoco) - 1
    while static_start > 0:
        previous = static_start - 1
        if not (
            np.allclose(joint_q_mujoco[previous], terminal_q, atol=1.0e-7, rtol=0.0)
            and np.allclose(root_pos[previous], terminal_pos, atol=1.0e-7, rtol=0.0)
            and (
                np.allclose(root_quat_xyzw[previous], terminal_quat, atol=1.0e-7, rtol=0.0)
                or np.allclose(root_quat_xyzw[previous], -terminal_quat, atol=1.0e-7, rtol=0.0)
            )
        ):
            break
        static_start = previous
    static_frames = len(joint_q_mujoco) - static_start
    if static_frames <= keep_frames:
        return joint_q_mujoco, root_pos, root_quat_xyzw, 0
    end = static_start + keep_frames
    trimmed = len(joint_q_mujoco) - end
    return (
        joint_q_mujoco[:end],
        root_pos[:end],
        root_quat_xyzw[:end],
        trimmed,
    )


def _split_full_mujoco_q(
    full_q: np.ndarray,
    motor_names: tuple[str, ...],
    extra_dof_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    index = {name: column for column, name in enumerate(G1_29DOF_DOF_NAMES)}
    body = full_q[:, [index[name] for name in motor_names]].astype(np.float32)
    extra = full_q[:, [index[name] for name in extra_dof_names]].astype(
        np.float32
    )
    rebuilt = _assemble_full_mujoco_q(body, motor_names, extra, extra_dof_names)
    if not np.array_equal(rebuilt, np.asarray(full_q, dtype=np.float32)):
        raise RuntimeError("G1 joint mapping failed its round-trip check")
    return body, extra


def _interpolate_handoff(
    planner_q_mujoco: np.ndarray,
    planner_root_pos: np.ndarray,
    planner_root_quat: np.ndarray,
    ik_q_mujoco: np.ndarray,
    ik_root_pos: np.ndarray,
    ik_root_quat: np.ndarray,
    duration_s: float,
) -> dict[str, np.ndarray]:
    count = max(2, int(round(duration_s * CONTROL_HZ)) + 1)
    amount = np.linspace(0.0, 1.0, count, dtype=np.float64)
    # Quintic smootherstep has zero velocity and acceleration at both seams.
    amount = amount**3 * (amount * (amount * 6.0 - 15.0) + 10.0)
    q = (
        (1.0 - amount[:, None]) * planner_q_mujoco[-1]
        + amount[:, None] * ik_q_mujoco[0]
    ).astype(np.float32)
    root_pos = (
        (1.0 - amount[:, None]) * planner_root_pos[-1]
        + amount[:, None] * ik_root_pos[0]
    ).astype(np.float32)
    rotations = Rotation.from_quat(
        np.stack([planner_root_quat[-1], ik_root_quat[0]], axis=0)
    )
    root_quat = Slerp([0.0, 1.0], rotations)(amount).as_quat()
    return {
        "joint_q_mujoco": q,
        "root_pos": root_pos,
        "root_quat_xyzw": _normalize_quaternions(root_quat),
    }


def _terminal_high_step_handoff(
    source_q_mujoco: np.ndarray,
    source_root_pos: np.ndarray,
    source_root_quat_xyzw: np.ndarray,
    *,
    steps: int,
    target_q_mujoco: np.ndarray | None = None,
    target_root_pos: np.ndarray | None = None,
    target_root_quat_xyzw: np.ndarray | None = None,
    step_duration_s: float = 1.80,
    settle_s: float = 0.80,
    hip_pitch_delta_rad: float = -1.55,
    knee_flexion_rad: float = 2.20,
    support_weight_shift_m: float = 0.0,
) -> dict[str, np.ndarray]:
    """Build a C2 high-step terminal handoff into the requested final pose.

    Each swing leg adds equal-and-opposite sagittal-chain increments so its
    ankle-roll-link orientation follows the interpolated baseline:
    ``hip + knee + ankle == 0``.  At the same time, the baseline full-body and
    root reference moves from the learned SONIC terminal frame to the final
    default/IK pose.  Thus the two visible steps *replace* the old standalone
    joint-space handoff instead of being appended after it.  The default G1
    leg excursion gives more than 30 cm sole clearance on the stock model.
    This is offline MotionLib generation only; it does not add runtime control
    or write physical state.
    """

    steps = int(steps)
    if steps < 0:
        raise ValueError("terminal march steps must be nonnegative")
    if step_duration_s <= 0.0 or settle_s < 0.0:
        raise ValueError("terminal march durations must be positive/nonnegative")
    if knee_flexion_rad <= 0.0:
        raise ValueError("terminal march knee flexion must be positive")
    if support_weight_shift_m < 0.0:
        raise ValueError("terminal support weight shift must be nonnegative")
    q0 = np.asarray(source_q_mujoco, dtype=np.float32).reshape(29)
    q1 = np.asarray(
        q0 if target_q_mujoco is None else target_q_mujoco,
        dtype=np.float32,
    ).reshape(29)
    root0 = np.asarray(source_root_pos, dtype=np.float32).reshape(3)
    root1 = np.asarray(
        root0 if target_root_pos is None else target_root_pos,
        dtype=np.float32,
    ).reshape(3)
    quat0 = _normalize_quaternions(
        np.asarray(source_root_quat_xyzw, dtype=np.float32).reshape(1, 4)
    )[0]
    quat1 = _normalize_quaternions(
        np.asarray(
            quat0
            if target_root_quat_xyzw is None
            else target_root_quat_xyzw,
            dtype=np.float32,
        ).reshape(1, 4)
    )[0]
    if not (
        np.isfinite(q0).all()
        and np.isfinite(q1).all()
        and np.isfinite(root0).all()
        and np.isfinite(root1).all()
        and np.isfinite(quat0).all()
        and np.isfinite(quat1).all()
    ):
        raise ValueError("terminal march input contains non-finite values")

    step_intervals = max(4, int(round(float(step_duration_s) * CONTROL_HZ)))
    active_count = steps * step_intervals + 1
    progress = np.linspace(0.0, 1.0, active_count, dtype=np.float64)
    progress = progress**3 * (
        progress * (progress * 6.0 - 15.0) + 10.0
    )
    q = (
        (1.0 - progress[:, None]) * q0
        + progress[:, None] * q1
    ).astype(np.float32)
    root_pos = (
        (1.0 - progress[:, None]) * root0
        + progress[:, None] * root1
    ).astype(np.float32)
    root_quat = Slerp(
        [0.0, 1.0], Rotation.from_quat(np.stack([quat0, quat1], axis=0))
    )(progress).as_quat()
    phase = np.empty(active_count, dtype="<U48")
    contact_mask = np.ones((active_count, 2), dtype=np.float64)
    lift_amount = np.zeros(active_count, dtype=np.float64)
    index = {name: i for i, name in enumerate(G1_29DOF_DOF_NAMES)}
    ankle_pitch_delta_rad = -float(hip_pitch_delta_rad) - float(knee_flexion_rad)

    for frame_index in range(active_count):
        step_index = min(steps - 1, frame_index // step_intervals)
        local_index = frame_index - step_index * step_intervals
        u = float(local_index) / float(step_intervals)
        half = 2.0 * u if u <= 0.5 else 2.0 * (1.0 - u)
        lift = half**3 * (half * (half * 6.0 - 15.0) + 10.0)
        # This checkpoint unloads both feet reliably when the right leg moves
        # first; the opposite order leaves the first left swing partly loaded.
        side = "right" if step_index % 2 == 0 else "left"
        support_lateral_sign = 1.0 if side == "right" else -1.0
        yaw = float(_quat_yaw_xyzw(root_quat[frame_index]))
        local_left_xy = np.asarray([-math.sin(yaw), math.cos(yaw)])
        root_pos[frame_index, :2] += (
            support_lateral_sign
            * float(support_weight_shift_m)
            * lift
            * local_left_xy
        ).astype(np.float32)
        q[frame_index, index[f"{side}_hip_pitch_joint"]] += float(
            hip_pitch_delta_rad * lift
        )
        q[frame_index, index[f"{side}_knee_joint"]] += float(
            knee_flexion_rad * lift
        )
        q[frame_index, index[f"{side}_ankle_pitch_joint"]] += float(
            ankle_pitch_delta_rad * lift
        )
        if lift > 1.0e-3:
            contact_mask[frame_index, 0 if side == "left" else 1] = 0.0
        phase[frame_index] = f"terminal_high_step_{side}_handoff"
        lift_amount[frame_index] = lift

    settle_count = max(1, int(round(float(settle_s) * CONTROL_HZ)))
    if settle_count:
        q = np.concatenate([q, np.repeat(q1[None, :], settle_count, axis=0)])
        root_pos = np.concatenate(
            [root_pos, np.repeat(root1[None, :], settle_count, axis=0)]
        )
        root_quat = np.concatenate(
            [root_quat, np.repeat(quat1[None, :], settle_count, axis=0)]
        )
        phase = np.concatenate(
            [
                phase,
                np.full(
                    settle_count,
                    "terminal_high_step_double_support_settle",
                    dtype="<U48",
                ),
            ]
        )
        contact_mask = np.concatenate(
            [contact_mask, np.ones((settle_count, 2), dtype=np.float64)]
        )
        lift_amount = np.concatenate(
            [lift_amount, np.zeros(settle_count, dtype=np.float64)]
        )
    return {
        "joint_q_mujoco": q,
        "root_pos": root_pos.astype(np.float32),
        "root_quat_xyzw": _normalize_quaternions(root_quat).astype(np.float32),
        "phase_name": phase,
        "contact_mask": contact_mask,
        "lift_amount": lift_amount,
    }


def _make_support_foot_midpoint_xy_projector(
    *,
    mjcf_path: Path,
    mujoco_model: Any | None = None,
) -> tuple[
    Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], float]
]:
    """Build shared-FK projectors for support midpoint XY and mean foot yaw."""

    import mujoco

    model = (
        mujoco_model
        if mujoco_model is not None
        else mujoco.MjModel.from_xml_path(str(mjcf_path))
    )
    data = mujoco.MjData(model)
    root_joint = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    if root_joint < 0:
        raise ValueError(f"motion MJCF has no floating_base_joint: {mjcf_path}")
    root_address = int(model.jnt_qposadr[root_joint])
    q_addresses: list[int | None] = []
    for name in G1_29DOF_DOF_NAMES:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        q_addresses.append(
            None if joint_id < 0 else int(model.jnt_qposadr[joint_id])
        )
    foot_body_ids = []
    for side in ("left", "right"):
        body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link"
        )
        if body_id < 0:
            raise ValueError(
                f"motion MJCF has no {side}_ankle_roll_link: {mjcf_path}"
            )
        foot_body_ids.append(int(body_id))

    def forward(qpos: np.ndarray) -> None:
        source = np.asarray(qpos, dtype=np.float64)
        if source.shape != (36,) or not np.isfinite(source).all():
            raise ValueError(f"SONIC qpos must be finite (36,), got {source.shape}")
        data.qpos[:] = model.qpos0
        data.qpos[root_address : root_address + 7] = source[:7]
        for address, value in zip(q_addresses, source[7:], strict=True):
            if address is not None:
                data.qpos[address] = float(value)
        mujoco.mj_forward(model, data)

    def project_position(qpos: np.ndarray) -> np.ndarray:
        forward(qpos)
        return np.mean(
            np.asarray(data.xpos[foot_body_ids, :2], dtype=np.float64), axis=0
        )

    def project_heading(qpos: np.ndarray) -> float:
        forward(qpos)
        yaws = []
        for body_id in foot_body_ids:
            rotation = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(
                3, 3
            )
            yaws.append(
                math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
            )
        return float(
            math.atan2(
                float(np.sum(np.sin(yaws))), float(np.sum(np.cos(yaws)))
            )
        )

    return project_position, project_heading


def _planner_support_foot_midpoint_xy(
    planned: PlannerTokenMotion,
    projector: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Evaluate the generated reference support midpoint on its 50 Hz axis."""

    qpos = _planner_qpos36(planned)
    return np.stack([projector(row) for row in qpos], axis=0)


def _planner_qpos36(planned: PlannerTokenMotion) -> np.ndarray:
    q_mujoco = np.asarray(planned.joint_q_isaaclab, dtype=np.float64)[
        :, ISAACLAB_TO_MUJOCO
    ]
    root_quat_wxyz = _normalize_quaternions(planned.root_quat_xyzw)[
        :, [3, 0, 1, 2]
    ]
    return np.concatenate(
        [
            np.asarray(planned.root_pos, dtype=np.float64),
            root_quat_wxyz,
            q_mujoco,
        ],
        axis=1,
    )


def _first_stable_terminal_stand_index(
    planned: PlannerTokenMotion,
    *,
    goal_xy: np.ndarray,
    search_start_index: int,
    root_speed_threshold_m_s: float,
    max_handoff_translation_m: float = 0.12,
    terminal_position_xy: np.ndarray | None = None,
    terminal_heading_rad: np.ndarray | None = None,
    stable_window_s: float = 0.50,
    goal_yaw_rad: float | None = None,
    max_yaw_error_deg: float = float("inf"),
    max_yaw_speed_deg_s: float = float("inf"),
) -> int | None:
    """Return the first stable SONIC stand after position and facing converge.

    A stationary command alone is insufficient: the planner can still be
    finishing a planted/dragging turn.  The accepted raw planner tail must own
    terminal support placement, facing and support-heading rate before handoff.
    ``terminal_position_xy`` replaces pelvis/root only for the endpoint error;
    root speed still detects residual whole-body translation because ankle-link
    XY moves slightly during a planted standing cycle. Root yaw still owns the
    final facing-error check.
    """

    root = np.asarray(planned.root_pos, dtype=np.float32)
    if len(root) < 2:
        return None
    mode = np.asarray(planned.command_mode, dtype=np.int64)
    command_speed = np.asarray(planned.command_speed_m_s, dtype=np.float32)
    if len(mode) != len(root) or len(command_speed) != len(root):
        raise ValueError("planner command arrays must match the root timeline")
    position_xy = root[:, :2]
    if terminal_position_xy is not None:
        position_xy = np.asarray(terminal_position_xy, dtype=np.float32)
        if position_xy.shape != (len(root), 2):
            raise ValueError(
                "terminal_position_xy must match the planner timeline as [T,2]"
            )
    root_speed = np.zeros(len(root), dtype=np.float32)
    root_speed[1:] = (
        np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1) * CONTROL_HZ
    )
    root_yaw = np.unwrap(
        _quat_yaw_xyzw(_normalize_quaternions(planned.root_quat_xyzw))
    )
    stability_heading = root_yaw
    if terminal_heading_rad is not None:
        stability_heading = np.unwrap(
            np.asarray(terminal_heading_rad, dtype=np.float64)
        )
        if stability_heading.shape != (len(root),):
            raise ValueError(
                "terminal_heading_rad must match the planner timeline as [T]"
            )
    heading_speed_deg_s = np.zeros(len(root), dtype=np.float32)
    heading_speed_deg_s[1:] = np.degrees(
        np.abs(np.diff(stability_heading)) * CONTROL_HZ
    )
    window = max(2, int(round(float(stable_window_s) * CONTROL_HZ)))
    first_end = max(int(search_start_index), window - 1)
    goal = np.asarray(goal_xy, dtype=np.float32).reshape(2)
    for end in range(first_end, len(root)):
        start = end - window + 1
        if start < int(search_start_index):
            continue
        tail = slice(start, end + 1)
        if not np.all(mode[tail] == 0):
            continue
        if float(np.max(command_speed[tail], initial=0.0)) > 1.0e-6:
            continue
        if float(np.max(root_speed[tail], initial=0.0)) > float(
            root_speed_threshold_m_s
        ):
            continue
        if float(np.linalg.norm(position_xy[end] - goal)) > float(
            max_handoff_translation_m
        ):
            continue
        if goal_yaw_rad is not None:
            yaw_error_deg = abs(
                math.degrees(
                    float(_normalize_angle(float(goal_yaw_rad) - root_yaw[end]))
                )
            )
            if yaw_error_deg > float(max_yaw_error_deg):
                continue
        if float(np.max(heading_speed_deg_s[tail], initial=0.0)) > float(
            max_yaw_speed_deg_s
        ):
            continue
        return end
    return None


def _terminal_turn_foot_kinematics(
    planned: PlannerTokenMotion,
    *,
    mjcf_path: Path,
    search_start_index: int,
    stable_stand_index: int,
    goal_yaw_rad: float,
    minimum_turn_angle_deg: float = 8.0,
    maximum_foot_heading_error_deg: float = 20.0,
    maximum_interfoot_heading_difference_deg: float = 20.0,
    maximum_final_foot_tilt_deg: float = 5.0,
    mujoco_model: Any | None = None,
) -> dict[str, Any]:
    """Report SONIC swing clearance and validate only the terminal foot pose."""

    import mujoco

    from scripts.retarget_npz_to_motionlib_pkl import (
        find_foot_geom_ids,
        geom_world_bottom_z,
    )

    end = int(stable_stand_index)
    begin = max(0, int(search_start_index))
    mode = np.asarray(planned.command_mode, dtype=np.int64)
    turn_indices = np.flatnonzero(mode[begin : end + 1] == 1) + begin
    root_quat = _normalize_quaternions(planned.root_quat_xyzw)
    root_yaw = np.unwrap(_quat_yaw_xyzw(root_quat))
    turn_angle_deg = (
        0.0
        if len(turn_indices) < 2
        else abs(
            math.degrees(
                float(root_yaw[turn_indices[-1]] - root_yaw[turn_indices[0]])
            )
        )
    )
    step_required = bool(turn_angle_deg >= float(minimum_turn_angle_deg))
    if not step_required:
        return {
            "passed": True,
            "step_required": False,
            "terminal_turn_angle_deg": float(turn_angle_deg),
            "turn_mode_1_frames": int(len(turn_indices)),
            "reason": "terminal_yaw_change_below_step_gate",
        }

    model = (
        mujoco_model
        if mujoco_model is not None
        else mujoco.MjModel.from_xml_path(str(mjcf_path))
    )
    data = mujoco.MjData(model)
    root_joint = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    if root_joint < 0:
        raise ValueError(f"motion MJCF has no floating_base_joint: {mjcf_path}")
    root_address = int(model.jnt_qposadr[root_joint])
    q_addresses = []
    for name in G1_29DOF_DOF_NAMES:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        q_addresses.append(
            None if joint_id < 0 else int(model.jnt_qposadr[joint_id])
        )
    foot_bodies = {
        side: mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link"
        )
        for side in ("left", "right")
    }
    foot_geoms = {
        side: find_foot_geom_ids(
            model, (f"{side}_ankle_roll_link",), collidable_only=True
        )
        for side in foot_bodies
    }
    q_mujoco = np.asarray(planned.joint_q_isaaclab)[
        :, ISAACLAB_TO_MUJOCO
    ]
    frame_indices = np.unique(
        np.concatenate([turn_indices, np.asarray([end], dtype=np.int64)])
    )
    bottoms = np.empty((len(frame_indices), 2), dtype=np.float64)
    yaws = np.empty_like(bottoms)
    tilts = np.empty_like(bottoms)
    for output_index, frame_index in enumerate(frame_indices):
        data.qpos[:] = model.qpos0
        data.qpos[root_address : root_address + 3] = planned.root_pos[frame_index]
        data.qpos[root_address + 3 : root_address + 7] = root_quat[
            frame_index
        ][[3, 0, 1, 2]]
        for address, value in zip(
            q_addresses, q_mujoco[frame_index], strict=True
        ):
            if address is not None:
                data.qpos[address] = float(value)
        mujoco.mj_forward(model, data)
        for side_index, side in enumerate(("left", "right")):
            rotation = np.asarray(
                data.xmat[foot_bodies[side]], dtype=np.float64
            ).reshape(3, 3)
            yaws[output_index, side_index] = math.atan2(
                float(rotation[1, 0]), float(rotation[0, 0])
            )
            tilts[output_index, side_index] = math.degrees(
                math.acos(float(np.clip(rotation[2, 2], -1.0, 1.0)))
            )
            bottoms[output_index, side_index] = min(
                geom_world_bottom_z(model, data, int(geom_id))
                for geom_id in foot_geoms[side]
            )
    turn_count = len(turn_indices)
    relative_bottom = bottoms[:turn_count, 0] - bottoms[:turn_count, 1]
    swing_clearance = {
        "left": float(np.max(relative_bottom, initial=0.0)),
        "right": float(np.max(-relative_bottom, initial=0.0)),
    }
    final_yaws = yaws[-1]
    heading_errors = {
        side: abs(
            math.degrees(
                float(_normalize_angle(final_yaws[index] - goal_yaw_rad))
            )
        )
        for index, side in enumerate(("left", "right"))
    }
    interfoot_heading_difference_deg = abs(
        math.degrees(
            float(_normalize_angle(final_yaws[0] - final_yaws[1]))
        )
    )
    final_tilts = {
        side: float(tilts[-1, index])
        for index, side in enumerate(("left", "right"))
    }
    violations: dict[str, Any] = {}
    for side, error in heading_errors.items():
        if error > float(maximum_foot_heading_error_deg):
            violations[f"{side}_heading_error_deg"] = {
                "value": error,
                "maximum": float(maximum_foot_heading_error_deg),
            }
    if interfoot_heading_difference_deg > float(
        maximum_interfoot_heading_difference_deg
    ):
        violations["interfoot_heading_difference_deg"] = {
            "value": interfoot_heading_difference_deg,
            "maximum": float(maximum_interfoot_heading_difference_deg),
        }
    for side, tilt in final_tilts.items():
        if tilt > float(maximum_final_foot_tilt_deg):
            violations[f"{side}_final_tilt_deg"] = {
                "value": tilt,
                "maximum": float(maximum_final_foot_tilt_deg),
            }
    return {
        "passed": not violations,
        "step_required": True,
        "terminal_turn_angle_deg": float(turn_angle_deg),
        "turn_mode_1_frames": int(turn_count),
        "swing_clearance_m": swing_clearance,
        "minimum_swing_clearance_m": float(min(swing_clearance.values())),
        "swing_clearance_diagnostics_only": True,
        "swing_clearance_gate_enabled": False,
        "final_foot_heading_error_deg": heading_errors,
        "interfoot_heading_difference_deg": float(
            interfoot_heading_difference_deg
        ),
        "final_foot_tilt_deg": final_tilts,
        "violations": violations,
        "measured_from_raw_sonic_reference": True,
    }


def _terminal_high_step_geometry_summary(
    *,
    motion: dict[str, np.ndarray],
    mjcf_path: Path,
    mujoco_model: Any | None = None,
) -> dict[str, Any]:
    """Measure sole clearance and joint margins for a generated handoff."""

    import mujoco

    from scripts.retarget_npz_to_motionlib_pkl import (
        find_foot_geom_ids,
        geom_world_bottom_z,
    )

    q = np.asarray(motion["joint_q_mujoco"], dtype=np.float64)
    root_pos = np.asarray(motion["root_pos"], dtype=np.float64)
    root_quat = _normalize_quaternions(motion["root_quat_xyzw"])
    phase = np.asarray(motion["phase_name"]).astype(str)
    contact = np.asarray(motion["contact_mask"], dtype=np.float64)
    model = (
        mujoco_model
        if mujoco_model is not None
        else mujoco.MjModel.from_xml_path(str(mjcf_path))
    )
    data = mujoco.MjData(model)
    root_joint = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    if root_joint < 0:
        raise ValueError(f"motion MJCF has no floating_base_joint: {mjcf_path}")
    root_address = int(model.jnt_qposadr[root_joint])
    q_address: dict[str, int] = {}
    joint_range: dict[str, np.ndarray] = {}
    for name in G1_29DOF_DOF_NAMES:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            # The tracking MotionLib model intentionally locks the six wrist
            # joints; they remain in the 29-DoF side channel but do not affect
            # either foot geometry or the policy-controlled joint limits.
            continue
        q_address[name] = int(model.jnt_qposadr[joint_id])
        joint_range[name] = np.asarray(model.jnt_range[joint_id]).copy()
    foot_geom_ids = {
        side: find_foot_geom_ids(
            model, (f"{side}_ankle_roll_link",), collidable_only=True
        )
        for side in ("left", "right")
    }
    bottoms = np.empty((len(q), 2), dtype=np.float64)
    minimum_joint_margin = float("inf")
    for frame_index, frame_q in enumerate(q):
        data.qpos[:] = model.qpos0
        data.qpos[root_address : root_address + 3] = root_pos[frame_index]
        data.qpos[root_address + 3 : root_address + 7] = root_quat[
            frame_index
        ][[3, 0, 1, 2]]
        for name, value in zip(G1_29DOF_DOF_NAMES, frame_q, strict=True):
            if name not in q_address:
                continue
            lo, hi = joint_range[name]
            minimum_joint_margin = min(
                minimum_joint_margin,
                float(value) - float(lo),
                float(hi) - float(value),
            )
            data.qpos[q_address[name]] = float(value)
        mujoco.mj_forward(model, data)
        for side_index, side in enumerate(("left", "right")):
            bottoms[frame_index, side_index] = min(
                geom_world_bottom_z(model, data, int(geom_id))
                for geom_id in foot_geom_ids[side]
            )
    if minimum_joint_margin < -1.0e-6:
        raise ValueError(
            "terminal high-step reference exceeds a G1 joint limit: "
            f"minimum_margin={minimum_joint_margin:.6f}rad"
        )
    result: dict[str, Any] = {
        "minimum_joint_limit_margin_rad": float(minimum_joint_margin),
        "minimum_expected_support_sole_bottom_m": float(
            np.min(np.where(contact > 0.5, bottoms, np.inf))
        ),
    }
    clearances = []
    for side_index, side in enumerate(("left", "right")):
        mask = phase == f"terminal_high_step_{side}_handoff"
        if not np.any(mask):
            continue
        relative = bottoms[mask, side_index] - bottoms[mask, 1 - side_index]
        clearance = float(np.max(relative))
        result[f"{side}_maximum_swing_clearance_m"] = clearance
        clearances.append(clearance)
    if not clearances:
        raise ValueError("terminal high-step reference contains no swing phase")
    result["minimum_swing_clearance_m"] = float(min(clearances))
    return result


def _grounded_double_support_root_height(
    *,
    mjcf_path: Path,
    joint_q_mujoco: np.ndarray,
    root_quat_xyzw: np.ndarray,
    initial_root_height_m: float,
    ground_clearance_m: float,
    mujoco_model: Any | None = None,
) -> tuple[float, float]:
    """FK-ground a G1 lower-body target at its actual root orientation.

    SONIC's terminal root can retain a few degrees of roll or pitch.  Computing
    ground height from yaw alone underestimates the required root height and
    makes the first dense IK frame lift abruptly at the navigation/IK seam.
    """

    import mujoco

    from scripts.retarget_npz_to_motionlib_pkl import (
        find_foot_geom_ids,
        geom_world_bottom_z,
    )

    model = (
        mujoco_model
        if mujoco_model is not None
        else mujoco.MjModel.from_xml_path(str(mjcf_path))
    )
    data = mujoco.MjData(model)
    root_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    if root_joint_id < 0:
        raise ValueError(f"motion MJCF has no floating_base_joint: {mjcf_path}")
    root_addr = int(model.jnt_qposadr[root_joint_id])
    data.qpos[root_addr : root_addr + 3] = [0.0, 0.0, initial_root_height_m]
    root_quat_xyzw = np.asarray(root_quat_xyzw, dtype=np.float64).reshape(4)
    root_quat_xyzw /= max(float(np.linalg.norm(root_quat_xyzw)), 1.0e-12)
    data.qpos[root_addr + 3 : root_addr + 7] = root_quat_xyzw[[3, 0, 1, 2]]
    for name, value in zip(
        G1_29DOF_DOF_NAMES,
        np.asarray(joint_q_mujoco, dtype=np.float64),
        strict=True,
    ):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, str(name)
        )
        if joint_id >= 0:
            data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    mujoco.mj_forward(model, data)
    from scripts.g1_interactive_ik_solver import (
        _foot_geom_ids_by_keypoint, _horizontal_ground_height_m,
    )
    foot_geom_ids = np.concatenate(list(_foot_geom_ids_by_keypoint(model).values()))
    ground_height_m, _ = _horizontal_ground_height_m(model, data)
    sole_bottoms = np.asarray(
        [
            geom_world_bottom_z(model, data, int(geom_id))
            for geom_id in foot_geom_ids
        ],
        dtype=np.float64,
    )
    corrected_height = (
        float(initial_root_height_m)
        - float(np.min(sole_bottoms))
        + ground_height_m
        + float(ground_clearance_m)
    )
    return corrected_height, float(np.ptp(sole_bottoms))


def _flatten_near_ground_sonic_feet(
    *,
    joint_q_mujoco: np.ndarray,
    root_pos: np.ndarray,
    root_quat_xyzw: np.ndarray,
    mjcf_path: Path,
    support_clearance_m: float = 0.018,
    smoothing_s: float = 0.40,
    mujoco_model: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Level only near-ground SONIC feet by correcting the two ankle axes.

    The lower foot in each frame is treated as support.  The other foot blends
    into the correction only while it approaches the same support plane, so a
    swing foot keeps SONIC's learned toe-off.  Root, hips, knees, XY and yaw are
    untouched.  This is an offline reference postprocess.
    """

    import mujoco

    from scripts.retarget_npz_to_motionlib_pkl import (
        find_foot_geom_ids,
        geom_world_bottom_z,
    )

    q_input = np.asarray(joint_q_mujoco, dtype=np.float32)
    roots = np.asarray(root_pos, dtype=np.float32)
    quats = _normalize_quaternions(root_quat_xyzw)
    if q_input.ndim != 2 or q_input.shape[1] != len(G1_29DOF_DOF_NAMES):
        raise ValueError(f"SONIC foot leveling expects [T,29], got {q_input.shape}")
    if roots.shape != (len(q_input), 3) or quats.shape != (len(q_input), 4):
        raise ValueError("SONIC foot leveling root timeline shape mismatch")
    threshold = float(support_clearance_m)
    if threshold <= 0.0:
        raise ValueError("support_clearance_m must be positive")
    if smoothing_s < 0.0:
        raise ValueError("foot-leveling smoothing_s must be nonnegative")

    model = (
        mujoco_model
        if mujoco_model is not None
        else mujoco.MjModel.from_xml_path(str(mjcf_path))
    )
    data = mujoco.MjData(model)
    root_joint = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    if root_joint < 0:
        raise ValueError(f"motion MJCF has no floating_base_joint: {mjcf_path}")
    root_address = int(model.jnt_qposadr[root_joint])
    q_address: dict[str, int] = {}
    joint_range: dict[str, np.ndarray] = {}
    for name in G1_29DOF_DOF_NAMES:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id >= 0:
            q_address[name] = int(model.jnt_qposadr[joint_id])
            joint_range[name] = np.asarray(model.jnt_range[joint_id]).copy()
    required = {
        f"{side}_ankle_{axis}_joint"
        for side in ("left", "right")
        for axis in ("pitch", "roll")
    }
    missing = sorted(required - set(q_address))
    if missing:
        raise ValueError(f"motion MJCF lacks ankle joints: {missing}")
    foot_geom_ids = {
        side: find_foot_geom_ids(
            model, (f"{side}_ankle_roll_link",), collidable_only=True
        )
        for side in ("left", "right")
    }
    knee_body_ids = {
        side: mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_knee_link"
        )
        for side in ("left", "right")
    }
    index = {name: i for i, name in enumerate(G1_29DOF_DOF_NAMES)}

    def apply(frame_index: int, full_q: np.ndarray) -> None:
        data.qpos[:] = model.qpos0
        data.qpos[root_address : root_address + 3] = roots[frame_index]
        data.qpos[root_address + 3 : root_address + 7] = quats[frame_index][
            [3, 0, 1, 2]
        ]
        for name, value in zip(G1_29DOF_DOF_NAMES, full_q, strict=True):
            if name in q_address:
                data.qpos[q_address[name]] = float(value)
        mujoco.mj_forward(model, data)

    bottoms = np.empty((len(q_input), 2), dtype=np.float64)
    corrected_target = q_input.copy()
    original_tilt = np.empty((len(q_input), 2), dtype=np.float64)
    for frame_index, frame_q in enumerate(q_input):
        apply(frame_index, frame_q)
        for side_index, side in enumerate(("left", "right")):
            bottoms[frame_index, side_index] = min(
                geom_world_bottom_z(model, data, int(geom_id))
                for geom_id in foot_geom_ids[side]
            )
            foot_body = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link"
            )
            foot_normal = np.asarray(data.xmat[foot_body]).reshape(3, 3)[:, 2]
            original_tilt[frame_index, side_index] = math.degrees(
                math.acos(float(np.clip(foot_normal[2], -1.0, 1.0)))
            )
            # In the stock G1 chain the ankle pitch body is Ry(pitch), followed
            # by the ankle roll body Rx(roll), with identity fixed rotations.
            parent_rotation = np.asarray(
                data.xmat[knee_body_ids[side]], dtype=np.float64
            ).reshape(3, 3)
            vertical_in_parent = parent_rotation.T @ np.asarray(
                [0.0, 0.0, 1.0], dtype=np.float64
            )
            pitch = math.atan2(
                float(vertical_in_parent[0]), float(vertical_in_parent[2])
            )
            roll = -math.asin(float(np.clip(vertical_in_parent[1], -1.0, 1.0)))
            for axis, value in (("pitch", pitch), ("roll", roll)):
                name = f"{side}_ankle_{axis}_joint"
                lo, hi = joint_range[name]
                corrected_target[frame_index, index[name]] = np.clip(
                    value, float(lo), float(hi)
                )

    relative_clearance = bottoms - np.min(bottoms, axis=1, keepdims=True)
    weight = np.clip(1.0 - relative_clearance / threshold, 0.0, 1.0)
    weight = weight * weight * (3.0 - 2.0 * weight)
    correction = np.zeros_like(q_input)
    for side_index, side in enumerate(("left", "right")):
        for axis in ("pitch", "roll"):
            column = index[f"{side}_ankle_{axis}_joint"]
            correction[:, column] = weight[:, side_index].astype(np.float32) * (
                corrected_target[:, column] - q_input[:, column]
            )
    smoothing_frames = min(
        len(correction),
        max(1, int(round(float(smoothing_s) * CONTROL_HZ)) | 1),
    )
    if smoothing_frames % 2 == 0:
        smoothing_frames = max(1, smoothing_frames - 1)
    if smoothing_frames >= 3:
        kernel = np.hanning(smoothing_frames).astype(np.float64)
        kernel /= np.sum(kernel)
        pad = smoothing_frames // 2
        for side in ("left", "right"):
            for axis in ("pitch", "roll"):
                column = index[f"{side}_ankle_{axis}_joint"]
                correction[:, column] = np.convolve(
                    np.pad(correction[:, column], (pad, pad), mode="edge"),
                    kernel,
                    mode="valid",
                ).astype(np.float32)
    result = q_input + correction

    corrected_tilt = np.empty_like(original_tilt)
    for frame_index, frame_q in enumerate(result):
        apply(frame_index, frame_q)
        for side_index, side in enumerate(("left", "right")):
            foot_body = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link"
            )
            foot_normal = np.asarray(data.xmat[foot_body]).reshape(3, 3)[:, 2]
            corrected_tilt[frame_index, side_index] = math.degrees(
                math.acos(float(np.clip(foot_normal[2], -1.0, 1.0)))
            )
    contact_mask = (relative_clearance <= threshold).astype(np.float64)
    support = weight >= 0.999
    return result, contact_mask, {
        "enabled": True,
        "method": "near_ground_ankle_pitch_roll_leveling",
        "support_clearance_m": threshold,
        "smoothing_s": float(smoothing_s),
        "smoothing_frames": int(smoothing_frames),
        "root_and_non_ankle_joints_unchanged": True,
        "support_frame_count": int(np.sum(support)),
        "support_tilt_before_max_deg": float(np.max(original_tilt[support])),
        "support_tilt_after_max_deg": float(np.max(corrected_tilt[support])),
        "maximum_ankle_correction_rad": float(
            np.max(np.abs(result - q_input), initial=0.0)
        ),
        "maximum_adjacent_ankle_step_rad": float(
            np.max(np.abs(np.diff(result - q_input, axis=0)), initial=0.0)
        ),
        "swing_toe_off_preserved_outside_contact_transition": True,
    }


@lru_cache(maxsize=2)
def _create_session_cached(
    planner_path: str,
    planner_size: int,
    planner_mtime_ns: int,
    provider: str,
    intra_op_threads: int = 0,
) -> Any:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider unavailable: {sorted(available)}"
            )
        providers = [("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"]
    elif provider == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
    options = ort.SessionOptions()
    options.log_severity_level = 3
    if intra_op_threads:
        options.intra_op_num_threads = intra_op_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(planner_path), sess_options=options, providers=providers
    )
    if provider == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("Requested CUDA SONIC session silently fell back to CPU")
    return session


def _create_session(planner_path: Path, provider: str) -> Any:
    """Reuse an immutable planner session across SONIC segments in one process."""

    resolved = planner_path.expanduser().resolve()
    stat = resolved.stat()
    threads = int(os.environ.get("G1_SONIC_ORT_INTRA_OP_THREADS", "0"))
    if threads < 0:
        raise ValueError("G1_SONIC_ORT_INTRA_OP_THREADS must be nonnegative")
    return _create_session_cached(
        str(resolved),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        str(provider),
        threads,
    )


def _phase_metrics(
    desired_xy: np.ndarray,
    desired_yaw: np.ndarray,
    phase_name: np.ndarray,
    planner_root_pos: np.ndarray,
    planner_root_quat: np.ndarray,
    goal_xy: np.ndarray,
    target_xy: np.ndarray,
) -> dict[str, float]:
    route_error = np.linalg.norm(planner_root_pos[:, :2] - desired_xy, axis=1)
    delta = np.gradient(desired_xy, CONTROL_DT, axis=0)
    speed = np.linalg.norm(delta, axis=1)
    movement_yaw = np.arctan2(delta[:, 1], delta[:, 0])
    facing_delta_deg = np.degrees(
        np.abs(_normalize_angle(desired_yaw - movement_yaw))
    )
    moving = speed > 0.02
    omni_mask = np.asarray(
        ["micro_omni_else_forward" in str(value) for value in phase_name],
        dtype=bool,
    )
    target_bearing = np.arctan2(
        target_xy[1] - desired_xy[:, 1], target_xy[0] - desired_xy[:, 0]
    )
    target_facing_error = np.degrees(
        np.abs(_normalize_angle(desired_yaw - target_bearing))
    )
    planner_yaw = _quat_yaw_xyzw(planner_root_quat)
    return {
        "route_error_mean_m": float(np.mean(route_error)),
        "route_error_max_m": float(np.max(route_error)),
        "route_error_terminal_m": float(route_error[-1]),
        "planner_terminal_goal_xy_error_m": float(
            np.linalg.norm(planner_root_pos[-1, :2] - goal_xy)
        ),
        "planner_terminal_facing_error_deg": float(
            np.degrees(
                abs(float(_normalize_angle(planner_yaw[-1] - desired_yaw[-1])))
            )
        ),
        "max_omnidirectional_facing_delta_deg": float(
            np.max(facing_delta_deg[moving & omni_mask])
            if np.any(moving & omni_mask)
            else 0.0
        ),
        "max_reverse_component_fraction": float(
            np.max(
                np.maximum(
                    0.0,
                    -np.cos(np.radians(facing_delta_deg[moving & omni_mask])),
                )
            )
            if np.any(moving & omni_mask)
            else 0.0
        ),
        "initial_target_facing_error_deg": float(target_facing_error[0]),
        "max_target_facing_error_deg": float(np.max(target_facing_error)),
        "p95_target_facing_error_deg": float(
            np.percentile(target_facing_error, 95.0)
        ),
        "target_outside_90deg_camera_fraction": float(
            np.mean(target_facing_error > 45.0)
        ),
    }


def map_template_source_phase_to_composed_motion(
    report: dict[str, Any], *, source_phase: float
) -> dict[str, float | int]:
    """Map a validated template event through the composed SONIC prefix."""
    if not 0.0 <= float(source_phase) < 1.0:
        raise ValueError(f"source_phase must be in [0, 1), got {source_phase}")
    ik_append = report.get("ik_append", {})
    source_frames = int(ik_append["template_source_frames"])
    source_start = int(ik_append["template_start_frame"])
    source_fps = float(ik_append["template_source_fps"])
    output_fps = float(report["fps"])
    output_frames = int(report["frames"])
    navigation_frames = int(report["navigation_frames"])
    source_index = int(round(float(source_phase) * max(0, source_frames - 1)))
    if source_index < source_start:
        raise ValueError(
            "Mapped template event precedes the appended suffix: "
            f"frame={source_index}, start={source_start}"
        )
    mapped_index = navigation_frames + int(
        round((source_index - source_start) * output_fps / source_fps)
    )
    mapped_index = min(max(0, mapped_index), output_frames - 1)
    return {
        "source_phase": float(source_phase),
        "source_frame": source_index,
        "source_suffix_start_frame": source_start,
        "composed_frame": mapped_index,
        "composed_phase": mapped_index / max(1, output_frames - 1),
    }


def generate_sonic_navigation_motion(
    *,
    motion_path: Path,
    route_plan_path: Path,
    scene_metadata_path: Path,
    grasp_ik_path: Path,
    ik_motion_template_path: Path | None = None,
    ik_motion_template_start_frame: int = 80,
    navigation_default_full_dof: Iterable[float] | np.ndarray | None = None,
    planner_path: Path,
    debug_reference_path: Path,
    report_path: Path,
    mjcf_path: Path = DEFAULT_MJCF_PATH,
    grounding_mjcf_path: Path | None = None,
    default_config_path: Path = DEFAULT_29DOF_CONFIG_PATH,
    target_object_name: str | None = "pantene_bottle",
    require_initial_target_facing: bool = True,
    provider: str = "auto",
    speed_m_s: float = 0.40,
    slow_speed_m_s: float | None = None,
    corner_dwell_s: float = 0.16,
    terminal_settle_s: float = 2.00,
    max_terminal_settle_s: float = 8.00,
    terminal_stand_speed_m_s: float = 0.02,
    terminal_goal_tolerance_m: float = 0.10,
    terminal_turn_speed_m_s: float = 0.12,
    terminal_turn_yaw_deadband_deg: float = 4.0,
    terminal_yaw_tolerance_deg: float = 5.0,
    terminal_yaw_speed_deg_s: float = 8.0,
    terminal_turn_maximum_foot_heading_error_deg: float = 20.0,
    terminal_turn_excursion_m: float = 0.12,
    terminal_facing_blend_distance_m: float = 0.35,
    terminal_planner_max_attempts: int = 4,
    terminal_goal_gate_diagnostics_only: bool = False,
    terminal_foot_gate_diagnostics_only: bool = False,
    terminal_validation_gates_diagnostics_only: bool = False,
    terminal_deceleration_s: float = 1.20,
    stand_handoff_s: float = 1.50,
    terminal_march_steps: int = 0,
    terminal_march_step_duration_s: float = 1.80,
    terminal_march_settle_s: float = 0.80,
    terminal_march_hip_pitch_delta_rad: float = -1.55,
    terminal_march_knee_flexion_rad: float = 2.20,
    terminal_march_support_weight_shift_m: float = 0.06,
    terminal_march_minimum_swing_clearance_m: float = 0.30,
    flatten_near_ground_feet: bool = False,
    foot_leveling_support_clearance_m: float = 0.008,
    ik_prehold_s: float = 0.80,
    navigation_terminal_hold_s: float = 0.0,
    ik_terminal_hold_s: float | None = None,
    terminal_double_support: bool = False,
    terminal_ground_clearance_m: float = 0.001,
    preserve_planner_terminal_xy_during_stand_handoff: bool = True,
    max_lateral_segment_m: float | None = None,
    max_long_target_facing_offset_deg: float | None = None,
    max_short_omni_facing_offset_deg: float = 110.0,
    min_long_forward_facing_offset_deg: float = 12.0,
    omni_freedom_decay_m: float = 0.10,
    facing_transition_s: float = 0.50,
    max_stationary_turn_rate_deg_s: float = 90.0,
    facing_lookahead_m: float = 0.28,
    max_moving_turn_rate_deg_s: float = 105.0,
    near_obstacle_clearance_m: float = 0.28,
    open_obstacle_clearance_m: float = 0.60,
    curve_slowdown_distance_m: float = 0.35,
    max_acceleration_m_s2: float = 0.45,
    corner_stop_angle_deg: float = 30.0,
    target_camera_half_fov_deg: float = 45.0,
    position_feedback_gain: float = 4.0,
    stationary_position_deadband_m: float = 0.10,
    terminal_braking_offset_m: float = 0.0,
    ik_interp_frames: int = 75,
    ik_hold_frames: int = 33,
    random_seed: int = 0,
    preserve_sonic_lower_body_during_ik: bool = True,
    append_manipulation: bool = True,
    departure_retreat_m: float = 0.0,
    planner_session: Any | None = None,
) -> dict[str, Any]:
    if slow_speed_m_s is None:
        slow_speed_m_s = float(speed_m_s)
    motion_path = motion_path.expanduser().resolve()
    route_plan_path = route_plan_path.expanduser().resolve()
    scene_metadata_path = scene_metadata_path.expanduser().resolve()
    grasp_ik_path = grasp_ik_path.expanduser().resolve()
    if ik_motion_template_path is not None:
        ik_motion_template_path = ik_motion_template_path.expanduser().resolve()
    planner_path = planner_path.expanduser().resolve()
    debug_reference_path = debug_reference_path.expanduser().resolve()
    report_path = report_path.expanduser().resolve()
    mjcf_path = mjcf_path.expanduser().resolve()
    default_config_path = default_config_path.expanduser().resolve()
    for required in (
        route_plan_path,
        scene_metadata_path,
        grasp_ik_path,
        planner_path,
        mjcf_path,
        default_config_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    if ik_motion_template_path is not None and not ik_motion_template_path.is_file():
        raise FileNotFoundError(ik_motion_template_path)

    shared_mujoco_model: Any | None = None

    def motion_kinematics_model() -> Any:
        """Load this call's immutable motion model at most once."""

        nonlocal shared_mujoco_model
        if shared_mujoco_model is None:
            import mujoco

            shared_mujoco_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        return shared_mujoco_model

    plan = _load_json(route_plan_path)
    metadata = _load_json(scene_metadata_path)
    grasp_ik = _load_json(grasp_ik_path)
    route = plan.get("auto_route", {})
    points = np.asarray(route.get("path_scene_xy", []), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("route plan has no usable auto_route.path_scene_xy")
    start_yaw = float(plan.get("start_pose", {}).get("yaw_rad"))
    goal_yaw = float(plan.get("goal_pose", {}).get("yaw_rad"))
    goal_xy = np.asarray(plan.get("goal_pose", {}).get("xy"), dtype=np.float64)
    stationary_position_deadband_m = float(stationary_position_deadband_m)
    if stationary_position_deadband_m <= 0.0:
        raise ValueError("stationary_position_deadband_m must be positive")
    terminal_goal_tolerance_m = float(terminal_goal_tolerance_m)
    if terminal_goal_tolerance_m <= 0.0:
        raise ValueError("terminal_goal_tolerance_m must be positive")
    terminal_turn_speed_m_s = float(terminal_turn_speed_m_s)
    terminal_turn_yaw_deadband_deg = float(terminal_turn_yaw_deadband_deg)
    terminal_yaw_tolerance_deg = float(terminal_yaw_tolerance_deg)
    terminal_yaw_speed_deg_s = float(terminal_yaw_speed_deg_s)
    terminal_turn_maximum_foot_heading_error_deg = float(
        terminal_turn_maximum_foot_heading_error_deg
    )
    if terminal_turn_speed_m_s <= 0.0:
        raise ValueError("terminal_turn_speed_m_s must be positive")
    if terminal_turn_yaw_deadband_deg <= 0.0:
        raise ValueError("terminal_turn_yaw_deadband_deg must be positive")
    if terminal_yaw_tolerance_deg <= 0.0:
        raise ValueError("terminal_yaw_tolerance_deg must be positive")
    if terminal_yaw_speed_deg_s <= 0.0:
        raise ValueError("terminal_yaw_speed_deg_s must be positive")
    if terminal_turn_maximum_foot_heading_error_deg <= 0.0:
        raise ValueError(
            "terminal_turn_maximum_foot_heading_error_deg must be positive"
        )
    terminal_planner_max_attempts = int(terminal_planner_max_attempts)
    if terminal_planner_max_attempts < 1:
        raise ValueError("terminal_planner_max_attempts must be at least one")
    terminal_braking_offset_m = max(0.0, float(terminal_braking_offset_m))
    if terminal_braking_offset_m > 0.0:
        terminal_delta = points[-1] - points[-2]
        terminal_length = float(np.linalg.norm(terminal_delta))
        if terminal_length <= terminal_braking_offset_m + 1.0e-6:
            raise ValueError(
                "terminal braking offset must be shorter than the final route "
                f"segment: offset={terminal_braking_offset_m:.4f}m, "
                f"segment={terminal_length:.4f}m"
            )
        points = points.copy()
        points[-1] -= (
            terminal_braking_offset_m * terminal_delta / terminal_length
        )
    target_xy = _target_xy(metadata, target_object_name) if target_object_name is not None else points[-1]
    expected_start_yaw = math.atan2(
        float(target_xy[1] - points[0, 1]),
        float(target_xy[0] - points[0, 0]),
    )
    start_target_error = abs(
        float(_normalize_angle(start_yaw - expected_start_yaw))
    )
    if require_initial_target_facing and start_target_error > math.radians(1.0):
        raise ValueError(
            "task1 start yaw does not face the target bottle: "
            f"error={math.degrees(start_target_error):.3f}deg"
        )

    body_names, body_to_joint, joint_axes, motor_names_list = parse_motion_mjcf(
        mjcf_path
    )
    motor_names = tuple(str(name) for name in motor_names_list)
    extra_names = tuple(
        name for name in G1_29DOF_DOF_NAMES if name not in set(motor_names)
    )
    if len(motor_names) != 23 or len(extra_names) != 6:
        raise ValueError(
            "expected the 23 policy joints plus six wrist joints, got "
            f"{len(motor_names)} + {len(extra_names)}"
        )

    default_cfg = OmegaConf.load(default_config_path)
    default_angles = {
        str(name): float(value)
        for name, value in OmegaConf.to_container(
            default_cfg.robot.init_state.default_joint_angles, resolve=True
        ).items()
    }
    missing_defaults = [
        name for name in G1_29DOF_DOF_NAMES if name not in default_angles
    ]
    if missing_defaults:
        raise ValueError(
            f"default G1 config is missing joints: {missing_defaults}"
        )
    default_q_mujoco = np.asarray(
        [default_angles[name] for name in G1_29DOF_DOF_NAMES],
        dtype=np.float32,
    )
    navigation_upper_body_source = "g1_config_default_pose"
    if navigation_default_full_dof is not None:
        authored_default_q = np.asarray(
            navigation_default_full_dof, dtype=np.float32
        )
        if authored_default_q.shape != (len(G1_29DOF_DOF_NAMES),):
            raise ValueError(
                "navigation_default_full_dof must use the explicit MuJoCo "
                f"29-DoF order, got {authored_default_q.shape}"
            )
        if not np.isfinite(authored_default_q).all():
            raise ValueError(
                "navigation_default_full_dof contains non-finite values"
            )
        # SONIC owns root and the 12 lower-body joints.  The shared Auto Route
        # default owns waist, arms and wrists for the whole navigation segment.
        # Keeping these responsibilities separate also lets task-segment/JIT
        # execution omit the legacy manipulation suffix without losing the
        # user-authored raised-hand posture.
        default_q_mujoco[12:] = authored_default_q[12:]
        navigation_upper_body_source = (
            "task_segment_shared_auto_route_default_pose"
        )
    elif ik_motion_template_path is not None:
        upper_template_payload = joblib.load(ik_motion_template_path)
        upper_template_motion = upper_template_payload["constrained_motion"]
        upper_template_extra_names = tuple(
            str(name)
            for name in upper_template_motion.get("extra_dof_names", ())
        )
        upper_template_q = _assemble_full_mujoco_q(
            np.asarray(upper_template_motion["dof"][:1], dtype=np.float32),
            motor_names,
            np.asarray(upper_template_motion["extra_dof"][:1], dtype=np.float32),
            upper_template_extra_names,
        )[0]
        default_q_mujoco[12:] = upper_template_q[12:]
        navigation_upper_body_source = "validated_task_default_pose"

    planner_contract = route.get("planner", {})
    validated_start_escape = bool(
        planner_contract.get("start_collision_exempt_obstacle_names", [])
    )
    sampled = sample_route_xy_yaw_50hz(
        points,
        start_yaw_rad=start_yaw,
        departure_retreat_m=departure_retreat_m,
        validated_start_escape=validated_start_escape,
        goal_yaw_rad=goal_yaw,
        target_xy=target_xy,
        path_facing_only=target_object_name is None,
        obstacles=route.get("obstacles", []),
        speed_m_s=speed_m_s,
        slow_speed_m_s=slow_speed_m_s,
        corner_dwell_s=corner_dwell_s,
        terminal_settle_s=terminal_settle_s,
        terminal_deceleration_s=terminal_deceleration_s,
        max_lateral_segment_m=max_lateral_segment_m,
        max_long_target_facing_offset_deg=max_long_target_facing_offset_deg,
        max_short_omni_facing_offset_deg=max_short_omni_facing_offset_deg,
        min_long_forward_facing_offset_deg=min_long_forward_facing_offset_deg,
        omni_freedom_decay_m=omni_freedom_decay_m,
        facing_transition_s=facing_transition_s,
        max_stationary_turn_rate_deg_s=max_stationary_turn_rate_deg_s,
        terminal_turn_excursion_m=terminal_turn_excursion_m,
        terminal_facing_blend_distance_m=terminal_facing_blend_distance_m,
        facing_lookahead_m=facing_lookahead_m,
        max_moving_turn_rate_deg_s=max_moving_turn_rate_deg_s,
        near_obstacle_clearance_m=near_obstacle_clearance_m,
        open_obstacle_clearance_m=open_obstacle_clearance_m,
        curve_slowdown_distance_m=curve_slowdown_distance_m,
        max_acceleration_m_s2=max_acceleration_m_s2,
        corner_stop_angle_deg=corner_stop_angle_deg,
        target_camera_half_fov_deg=target_camera_half_fov_deg,
    )
    desired_xy = np.asarray(sampled["xy"], dtype=np.float32)
    desired_yaw = np.asarray(sampled["yaw"], dtype=np.float32)
    planner_phase = np.asarray(sampled["phase_name"])
    planner_length = len(desired_xy)
    root_pos_desired = np.empty((planner_length, 3), dtype=np.float32)
    root_pos_desired[:, :2] = desired_xy
    root_pos_desired[:, 2] = float(default_cfg.robot.init_state.pos[2])
    root_quat_desired = _yaw_quat_xyzw(desired_yaw)

    # Batch corpus generation may reuse one planner session per worker.  The
    # physical rollout path leaves this unset and retains the exact historical
    # behavior of constructing a session for the segment being planned.
    session = (
        planner_session
        if planner_session is not None
        else _create_session(planner_path, provider)
    )
    (
        support_foot_midpoint_xy,
        support_foot_mean_heading,
    ) = _make_support_foot_midpoint_xy_projector(
        mjcf_path=mjcf_path,
        mujoco_model=motion_kinematics_model(),
    )
    terminal_nominal_qpos = np.concatenate(
        [
            root_pos_desired[-1],
            root_quat_desired[-1][[3, 0, 1, 2]],
            default_q_mujoco,
        ]
    )
    # SONIC owns the authored root/pelvis navigation endpoint.  The default
    # lower-body FK is retained for diagnostics only; it must not replace the
    # authored root target with a derived support-foot target.
    terminal_support_target_xy = support_foot_midpoint_xy(
        terminal_nominal_qpos
    )
    # Retain the nominal lower-body offset for diagnostics.  SONIC's authored
    # root/pelvis goal remains the navigation endpoint used by the handoff.
    terminal_support_offset_from_root_xy = (
        terminal_support_target_xy - goal_xy
    )

    def stationary_support_control_xy(qpos: np.ndarray) -> np.ndarray:
        # Match the data-collection contract: stationary SONIC feedback is
        # measured at the support-foot midpoint and projected back into the
        # authored pelvis frame using the nominal lower-body offset.
        return (
            support_foot_midpoint_xy(qpos)
            - terminal_support_offset_from_root_xy
        )

    terminal_support_xy_cache: tuple[
        PlannerTokenMotion, np.ndarray, np.ndarray
    ] | None = None

    def planner_support_xy(planned: PlannerTokenMotion) -> np.ndarray:
        nonlocal terminal_support_xy_cache
        if (
            terminal_support_xy_cache is None
            or terminal_support_xy_cache[0] is not planned
        ):
            terminal_support_xy_cache = (
                planned,
                _planner_support_foot_midpoint_xy(
                    planned, support_foot_midpoint_xy
                ),
                np.asarray(
                    [
                        support_foot_mean_heading(qpos)
                        for qpos in _planner_qpos36(planned)
                    ],
                    dtype=np.float64,
                ),
            )
        return terminal_support_xy_cache[1]

    def planner_support_heading(planned: PlannerTokenMotion) -> np.ndarray:
        planner_support_xy(planned)
        assert terminal_support_xy_cache is not None
        return terminal_support_xy_cache[2]

    def run_planner(*, attempt_index: int = 0) -> PlannerTokenMotion:
        measured_q_mujoco = np.repeat(
            default_q_mujoco[None, :], len(root_pos_desired), axis=0
        )
        measured_q_isaaclab = measured_q_mujoco[:, MUJOCO_TO_ISAACLAB]
        measured_dq_isaaclab = np.zeros_like(measured_q_isaaclab)
        return synthesize_planner_token_motion(
            session,
            root_pos=root_pos_desired,
            root_quat_xyzw=root_quat_desired,
            measured_joint_q_mujoco=measured_q_mujoco,
            measured_joint_q_isaaclab=measured_q_isaaclab,
            measured_joint_dq_isaaclab=measured_dq_isaaclab,
            source_dt=CONTROL_DT,
            start_index=0,
            mujoco_to_isaaclab=MUJOCO_TO_ISAACLAB,
            stationary_position_xy_fn=stationary_support_control_xy,
            config=PlannerTokenSynthesisConfig(
                position_feedback_gain=float(position_feedback_gain),
                stationary_position_deadband_m=stationary_position_deadband_m,
                stationary_stop_speed_m_s=float(terminal_stand_speed_m_s),
                stationary_turn_yaw_deadband_deg=(
                    terminal_turn_yaw_deadband_deg
                ),
                stationary_turn_speed_m_s=terminal_turn_speed_m_s,
                random_seed=int(random_seed) + int(attempt_index),
            ),
        )

    terminal_hold_indices = np.flatnonzero(
        np.isin(
            np.asarray(planner_phase).astype(str),
            ("navigation_settle", "terminal_stand_catchup"),
        )
    )
    if len(terminal_hold_indices) == 0:
        raise RuntimeError("sampled route has no terminal settle phase")
    terminal_hold_start = int(terminal_hold_indices[0])

    def terminal_stand_index(planned: PlannerTokenMotion) -> int | None:
        index = _first_stable_terminal_stand_index(
            planned,
            goal_xy=terminal_support_target_xy,
            search_start_index=terminal_hold_start,
            root_speed_threshold_m_s=float(terminal_stand_speed_m_s),
            terminal_position_xy=planner_support_xy(planned),
            terminal_heading_rad=planner_support_heading(planned),
            max_handoff_translation_m=(
                float("inf")
                if (
                    terminal_goal_gate_diagnostics_only
                    or terminal_validation_gates_diagnostics_only
                )
                else terminal_goal_tolerance_m
            ),
            goal_yaw_rad=goal_yaw,
            max_yaw_error_deg=terminal_yaw_tolerance_deg,
            max_yaw_speed_deg_s=terminal_yaw_speed_deg_s,
        )
        if index is None and terminal_validation_gates_diagnostics_only:
            # Calibration preview is an observation tool. Preserve the
            # measured rejection in diagnostics, but return the final planner
            # frame so MuJoCo can show the authored physical behavior.
            return len(planned.root_pos) - 1
        return index

    def planner_terminal_acceptance(
        planned: PlannerTokenMotion,
    ) -> dict[str, Any]:
        index = terminal_stand_index(planned)
        if index is None:
            return {
                "passed": False,
                "stable_stand_index": None,
                "failure": "support_foot_terminal_stand_gate",
            }
        foot = _terminal_turn_foot_kinematics(
            planned,
            mjcf_path=mjcf_path,
            search_start_index=terminal_hold_start,
            stable_stand_index=index,
            goal_yaw_rad=goal_yaw,
            maximum_foot_heading_error_deg=(
                terminal_turn_maximum_foot_heading_error_deg
            ),
            maximum_interfoot_heading_difference_deg=(
                terminal_turn_maximum_foot_heading_error_deg
            ),
            mujoco_model=motion_kinematics_model(),
        )
        foot_accepted = bool(foot["passed"]) or bool(
            terminal_foot_gate_diagnostics_only
            or terminal_validation_gates_diagnostics_only
        )
        return {
            "passed": foot_accepted,
            "stable_stand_index": int(index),
            "failure": None if foot_accepted else "foot_terminal_pose_gate",
            "foot_gate_mode": (
                "diagnostic_only"
                if (
                    terminal_foot_gate_diagnostics_only
                    or terminal_validation_gates_diagnostics_only
                )
                else "fail_closed"
            ),
            "foot": foot,
        }

    def planner_has_terminal_stand(planned: PlannerTokenMotion) -> bool:
        return bool(planner_terminal_acceptance(planned)["passed"])

    if max_terminal_settle_s < terminal_settle_s:
        raise ValueError(
            "max_terminal_settle_s must be >= terminal_settle_s"
        )
    planner_attempt_index = 0
    planner = run_planner(attempt_index=planner_attempt_index)
    terminal_stand_extension_applied = False
    effective_terminal_settle_s = float(terminal_settle_s)
    if (
        not planner_has_terminal_stand(planner)
        and max_terminal_settle_s > terminal_settle_s
    ):
        extra_count = int(
            round(
                (float(max_terminal_settle_s) - float(terminal_settle_s))
                * CONTROL_HZ
            )
        )
        if extra_count > 0:
            desired_xy = np.concatenate(
                [desired_xy, np.repeat(desired_xy[-1:], extra_count, axis=0)],
                axis=0,
            )
            desired_yaw = np.concatenate(
                [
                    desired_yaw,
                    np.repeat(desired_yaw[-1:], extra_count, axis=0),
                ],
                axis=0,
            )
            root_pos_desired = np.concatenate(
                [
                    root_pos_desired,
                    np.repeat(root_pos_desired[-1:], extra_count, axis=0),
                ],
                axis=0,
            )
            root_quat_desired = _normalize_quaternions(
                np.concatenate(
                    [
                        root_quat_desired,
                        np.repeat(root_quat_desired[-1:], extra_count, axis=0),
                    ],
                    axis=0,
                )
            )
            planner_phase = np.concatenate(
                [
                    planner_phase,
                    np.full(
                        extra_count,
                        "terminal_stand_catchup",
                        dtype=planner_phase.dtype,
                    ),
                ]
            )
            planner_length = len(root_pos_desired)
            effective_terminal_settle_s = float(max_terminal_settle_s)
            terminal_stand_extension_applied = True
            planner = run_planner(attempt_index=planner_attempt_index)
    terminal_attempt_diagnostics: list[dict[str, Any]] = []
    terminal_attempt_diagnostics.append(
        {
            "attempt_index": int(planner_attempt_index),
            **planner_terminal_acceptance(planner),
        }
    )
    if not planner_has_terminal_stand(planner):
        for attempt_index in range(1, terminal_planner_max_attempts):
            candidate = run_planner(attempt_index=attempt_index)
            acceptance = planner_terminal_acceptance(candidate)
            terminal_attempt_diagnostics.append(
                {"attempt_index": int(attempt_index), **acceptance}
            )
            if acceptance["passed"]:
                planner = candidate
                planner_attempt_index = attempt_index
                break
    if not planner_has_terminal_stand(planner):
        planner_root = np.asarray(planner.root_pos)
        terminal_speed = float(
            np.linalg.norm(planner_root[-1, :2] - planner_root[-2, :2])
            * CONTROL_HZ
        )
        diagnostic_tail = min(
            len(planner_root), max(2, int(round(0.50 * CONTROL_HZ)))
        )
        diagnostic_speed = (
            np.linalg.norm(
                np.diff(planner_root[-diagnostic_tail:, :2], axis=0), axis=1
            )
            * CONTROL_HZ
        )
        diagnostic_yaw = np.unwrap(
            _quat_yaw_xyzw(_normalize_quaternions(planner.root_quat_xyzw))
        )
        diagnostic_yaw_speed = np.degrees(
            np.abs(np.diff(diagnostic_yaw[-diagnostic_tail:])) * CONTROL_HZ
        )
        diagnostic_support_heading = np.unwrap(
            planner_support_heading(planner)[-diagnostic_tail:]
        )
        diagnostic_support_heading_speed = np.degrees(
            np.abs(np.diff(diagnostic_support_heading)) * CONTROL_HZ
        )
        diagnostic_yaw_error_deg = abs(
            math.degrees(
                float(_normalize_angle(goal_yaw - diagnostic_yaw[-1]))
            )
        )
        raise RuntimeError(
            "SONIC did not enter a terminal stand before the IK handoff: "
            f"root_speed={terminal_speed:.4f}m/s, "
            f"tail_max_speed={float(np.max(diagnostic_speed, initial=0.0)):.4f}m/s, "
            f"root_goal_error={float(np.linalg.norm(planner_root[-1, :2] - goal_xy)):.4f}m, "
            f"support_goal_error={float(np.linalg.norm(planner_support_xy(planner)[-1] - terminal_support_target_xy)):.4f}m, "
            f"yaw_error={diagnostic_yaw_error_deg:.3f}deg, "
            f"tail_max_root_yaw_speed={float(np.max(diagnostic_yaw_speed, initial=0.0)):.3f}deg/s, "
            f"tail_max_support_heading_speed={float(np.max(diagnostic_support_heading_speed, initial=0.0)):.3f}deg/s, "
            f"tail_modes={sorted(set(np.asarray(planner.command_mode)[-diagnostic_tail:].tolist()))}, "
            f"settle={effective_terminal_settle_s:.2f}s, "
            f"attempts={terminal_attempt_diagnostics}"
        )
    stable_stand_index = terminal_stand_index(planner)
    if stable_stand_index is None:
        raise RuntimeError("terminal stand index disappeared after validation")
    terminal_turn_foot_kinematics = _terminal_turn_foot_kinematics(
        planner,
        mjcf_path=mjcf_path,
        search_start_index=terminal_hold_start,
        stable_stand_index=stable_stand_index,
        goal_yaw_rad=goal_yaw,
        maximum_foot_heading_error_deg=(
            terminal_turn_maximum_foot_heading_error_deg
        ),
        maximum_interfoot_heading_difference_deg=(
            terminal_turn_maximum_foot_heading_error_deg
        ),
        mujoco_model=motion_kinematics_model(),
    )
    if (
        not terminal_turn_foot_kinematics["passed"]
        and not terminal_foot_gate_diagnostics_only
        and not terminal_validation_gates_diagnostics_only
    ):
        raise RuntimeError(
            "SONIC terminal turn did not produce an accepted terminal foot "
            f"pose: {terminal_turn_foot_kinematics}"
        )
    terminal_goal_error_m = float(
        np.linalg.norm(
            np.asarray(planner.root_pos)[stable_stand_index, :2] - goal_xy
        )
    )
    terminal_support_foot_midpoint_xy = planner_support_xy(planner)[
        stable_stand_index
    ]
    terminal_support_foot_goal_error_m = float(
        np.linalg.norm(
            terminal_support_foot_midpoint_xy - terminal_support_target_xy
        )
    )
    terminal_planner_yaw = float(
        _quat_yaw_xyzw(
            _normalize_quaternions(planner.root_quat_xyzw)
        )[stable_stand_index]
    )
    terminal_yaw_error_deg = abs(
        math.degrees(float(_normalize_angle(goal_yaw - terminal_planner_yaw)))
    )
    terminal_yaw_tail_start = max(
        0, stable_stand_index - int(round(0.50 * CONTROL_HZ)) + 1
    )
    terminal_yaw_tail = np.unwrap(
        _quat_yaw_xyzw(
            _normalize_quaternions(planner.root_quat_xyzw)
        )[terminal_yaw_tail_start : stable_stand_index + 1]
    )
    terminal_root_yaw_speed_tail_deg_s = float(
        np.max(
            np.degrees(np.abs(np.diff(terminal_yaw_tail)) * CONTROL_HZ),
            initial=0.0,
        )
    )
    terminal_support_heading_tail = np.unwrap(
        planner_support_heading(planner)[
            terminal_yaw_tail_start : stable_stand_index + 1
        ]
    )
    terminal_support_heading_speed_tail_deg_s = float(
        np.max(
            np.degrees(
                np.abs(np.diff(terminal_support_heading_tail)) * CONTROL_HZ
            ),
            initial=0.0,
        )
    )
    terminal_tail_trimmed_frames = len(planner.root_pos) - stable_stand_index - 1
    if terminal_tail_trimmed_frames > 0:
        keep = slice(0, stable_stand_index + 1)
        planner = PlannerTokenMotion(
            joint_q_isaaclab=np.asarray(planner.joint_q_isaaclab)[keep],
            joint_dq_isaaclab=np.asarray(planner.joint_dq_isaaclab)[keep],
            root_quat_xyzw=np.asarray(planner.root_quat_xyzw)[keep],
            root_pos=np.asarray(planner.root_pos)[keep],
            command_speed_m_s=np.asarray(planner.command_speed_m_s)[keep],
            command_mode=np.asarray(planner.command_mode)[keep],
        )
        desired_xy = desired_xy[keep]
        desired_yaw = desired_yaw[keep]
        root_pos_desired = root_pos_desired[keep]
        root_quat_desired = root_quat_desired[keep]
        planner_phase = planner_phase[keep]
        planner_length = stable_stand_index + 1
    planner_q_mujoco = np.asarray(planner.joint_q_isaaclab)[
        :, ISAACLAB_TO_MUJOCO
    ].astype(np.float32)
    planner_root_pos = np.asarray(planner.root_pos, dtype=np.float32)
    planner_root_quat = _normalize_quaternions(planner.root_quat_xyzw)
    planner_contact_mask = np.ones(
        (len(planner_q_mujoco), 2), dtype=np.float64
    )
    foot_leveling_summary: dict[str, Any] = {"enabled": False}
    if bool(flatten_near_ground_feet):
        (
            planner_q_mujoco,
            planner_contact_mask,
            foot_leveling_summary,
        ) = _flatten_near_ground_sonic_feet(
            joint_q_mujoco=planner_q_mujoco,
            root_pos=planner_root_pos,
            root_quat_xyzw=planner_root_quat,
            mjcf_path=mjcf_path,
            support_clearance_m=float(foot_leveling_support_clearance_m),
            mujoco_model=motion_kinematics_model(),
        )
    generated_root_table_clearance_m = _minimum_root_clearance_to_obstacles_xy(
        planner_root_pos[:, :2], route.get("obstacles", [])
    )
    nominal_robot_radius_m = float(
        planner_contract.get("robot_radius_m", 0.18)
    )
    nominal_root_clearance_required_m = nominal_robot_radius_m + min(
        NATURAL_ENDPOINT_SAFETY_MARGIN_CAP_M,
        float(planner_contract.get("safety_margin_m", 0.03)),
    )
    endpoint_relaxed_names = set(
        str(name)
        for name in planner_contract.get(
            "endpoint_relaxed_obstacle_names", []
        )
    )
    goal_collision_exempt_names = set(
        str(name)
        for name in planner_contract.get(
            "goal_collision_exempt_obstacle_names", []
        )
    )
    start_collision_exempt_names = set(
        str(name)
        for name in planner_contract.get(
            "start_collision_exempt_obstacle_names", []
        )
    )
    retreat_phase_mask = np.asarray(
        [
            (
                "authored_short_backward_departure" in str(name)
                or "validated_shared_connector_departure" in str(name)
            )
            for name in planner_phase
        ],
        dtype=bool,
    )
    clearance_checks: list[dict[str, Any]] = []
    for obstacle in route.get("obstacles", []):
        if not isinstance(obstacle, dict):
            continue
        obstacle_name = str(obstacle.get("name", ""))
        if obstacle_name in goal_collision_exempt_names:
            continue
        boxes = _route_slowdown_obstacles([obstacle])
        if not boxes:
            continue
        lower, upper = boxes[0]
        clearance = _point_aabb_clearance_xy(
            planner_root_pos[:, :2], lower, upper
        )
        required = (
            nominal_robot_radius_m
            if obstacle_name in endpoint_relaxed_names
            else nominal_root_clearance_required_m
        )
        margin = clearance - required
        departure_escape_frame: int | None = None
        departure_prefix_physical_clearance_m: float | None = None
        if obstacle_name in start_collision_exempt_names:
            retreat_frames = np.flatnonzero(retreat_phase_mask)
            if not len(retreat_frames):
                raise RuntimeError(
                    "route permits an inflated-start departure but sampled "
                    "SONIC motion has no authored retreat phase"
                )
            # SONIC is a learned motion generator and can trail the desired
            # retreat endpoint slightly.  It may use at most one second after
            # the authored retreat phase to clear the nominal root envelope.
            # During that prefix the generated root centre must remain outside
            # the physical obstacle; after first clearance the ordinary gate
            # applies for the rest of the route.
            deadline = min(
                len(clearance) - 1,
                int(retreat_frames[-1]) + int(round(CONTROL_HZ)),
            )
            candidates = np.flatnonzero(clearance[: deadline + 1] >= required)
            departure_prefix_physical_clearance_m = float(
                np.min(clearance[: deadline + 1])
            )
            if departure_prefix_physical_clearance_m < -1.0e-6:
                bad_frame = int(np.argmin(clearance[: deadline + 1]))
                raise RuntimeError(
                    "SONIC departure retreat enters the physical obstacle: "
                    f"obstacle={obstacle_name!r}, "
                    f"clearance={float(clearance[bad_frame]):.4f}m, "
                    f"frame={bad_frame}"
                )
            if not len(candidates):
                raise RuntimeError(
                    "SONIC departure retreat does not clear the nominal robot "
                    "collision envelope: "
                    f"obstacle={obstacle_name!r}, "
                    f"best_clearance={float(np.max(clearance[: deadline + 1])):.4f}m, "
                    f"required={float(required):.4f}m, deadline_frame={deadline}"
                )
            departure_escape_frame = int(candidates[0])
            margin[:departure_escape_frame] = 0.0
        frame = int(np.argmin(margin))
        clearance_checks.append(
            {
                "obstacle_name": obstacle_name,
                "minimum_clearance_m": float(clearance[frame]),
                "required_clearance_m": float(required),
                "minimum_margin_m": float(margin[frame]),
                "frame": frame,
                "endpoint_extra_margin_relaxed": bool(
                    obstacle_name in endpoint_relaxed_names
                ),
                "departure_start_exempt": bool(
                    obstacle_name in start_collision_exempt_names
                ),
                "departure_escape_frame": departure_escape_frame,
                "departure_prefix_physical_clearance_m": (
                    departure_prefix_physical_clearance_m
                ),
            }
        )
    failed_clearance_checks = [
        item
        for item in clearance_checks
        if float(item["minimum_margin_m"]) < -1.0e-6
    ]
    generated_root_collision_diagnostics_only = bool(
        planner_contract.get(
            "generated_root_collision_diagnostics_only", False
        )
    )
    if failed_clearance_checks and not generated_root_collision_diagnostics_only:
        worst = min(
            failed_clearance_checks,
            key=lambda item: float(item["minimum_margin_m"]),
        )
        minimum_clearance_frame = int(worst["frame"])
        raise RuntimeError(
            "SONIC generated root enters the nominal table collision envelope: "
            f"obstacle={worst['obstacle_name']!r}, "
            f"clearance={float(worst['minimum_clearance_m']):.4f}m, "
            f"required={float(worst['required_clearance_m']):.4f}m, "
            f"frame={minimum_clearance_frame}, "
            "root_xy="
            f"{planner_root_pos[minimum_clearance_frame, :2].tolist()}, "
            f"terminal_root_xy={planner_root_pos[-1, :2].tolist()}, "
            f"goal_xy={goal_xy.tolist()}"
        )
    template_ik: dict[str, np.ndarray] | None = None
    template_ik_q_mujoco: np.ndarray | None = None
    if ik_motion_template_path is not None:
        template_payload = joblib.load(ik_motion_template_path)
        if "constrained_motion" not in template_payload:
            raise KeyError(
                f"validated IK template has no constrained_motion: {ik_motion_template_path}"
            )
        template_motion = template_payload["constrained_motion"]
        template_fps = float(template_motion.get("fps", 0.0))
        if template_fps <= 0.0:
            raise ValueError(f"invalid IK template fps={template_fps}")
        template_extra_names = tuple(
            str(name) for name in template_motion.get("extra_dof_names", ())
        )
        if template_extra_names != extra_names:
            raise ValueError(
                "validated IK template wrist order differs from MotionLib: "
                f"{template_extra_names} != {extra_names}"
            )
        template_ik = _resample_motion_fields(
            template_motion,
            start_frame=int(ik_motion_template_start_frame),
            source_fps=template_fps,
            target_fps=CONTROL_HZ,
        )
        template_ik_q_mujoco = _assemble_full_mujoco_q(
            template_ik["dof"],
            motor_names,
            template_ik["extra_dof"],
            extra_names,
        )
        # The verified manipulation segment owns root XY/yaw, waist, arms and
        # wrists. Navigation owns the lower-body handoff. Preserve SONIC's
        # learned terminal stance by default: forcing the config's nominal zero
        # lower pose is geometrically level, but it is not the policy's learned
        # double-support equilibrium and increases physical terminal drift.
        terminal_q_mujoco = (
            planner_q_mujoco[-1].copy()
            if preserve_sonic_lower_body_during_ik
            else template_ik_q_mujoco[0].copy()
        )
        terminal_root_height_m = float(
            planner_root_pos[-1, 2]
            if preserve_sonic_lower_body_during_ik
            else template_ik["root_pos"][0, 2]
        )
        terminal_sole_height_spread_m = float("nan")
        if terminal_double_support:
            terminal_q_mujoco[:12] = default_q_mujoco[:12]
            (
                terminal_root_height_m,
                terminal_sole_height_spread_m,
            ) = _grounded_double_support_root_height(
                mjcf_path=grounding_mjcf_path or mjcf_path,
                joint_q_mujoco=terminal_q_mujoco,
                root_quat_xyzw=template_ik["root_quat_xyzw"][0],
                initial_root_height_m=float(default_cfg.robot.init_state.pos[2]),
                ground_clearance_m=float(terminal_ground_clearance_m),
                mujoco_model=(
                    None if grounding_mjcf_path is not None
                    else motion_kinematics_model()
                ),
            )
        if preserve_sonic_lower_body_during_ik:
            template_ik_q_mujoco[:, :12] = terminal_q_mujoco[None, :12]
            template_ik["root_pos"][:, 2] = terminal_root_height_m
        template_goal_error = float(
            np.linalg.norm(template_ik["root_pos"][0, :2] - goal_xy)
        )
        if template_goal_error > 0.01:
            raise ValueError(
                "validated task1 IK template does not match the planned goal: "
                f"error={template_goal_error:.4f}m"
            )
        handoff_target_q = template_ik_q_mujoco[:1]
        handoff_target_root_pos = template_ik["root_pos"][:1]
        handoff_target_root_quat = template_ik["root_quat_xyzw"][:1]
        handoff_phase_name = "navigation_to_validated_manipulation"
    else:
        terminal_q_mujoco = default_q_mujoco.copy()
        terminal_root_height_m = float(default_cfg.robot.init_state.pos[2])
        terminal_sole_height_spread_m = float("nan")
        if terminal_double_support:
            (
                terminal_root_height_m,
                terminal_sole_height_spread_m,
            ) = _grounded_double_support_root_height(
                mjcf_path=grounding_mjcf_path or mjcf_path,
                joint_q_mujoco=terminal_q_mujoco,
                root_quat_xyzw=planner_root_quat[-1],
                initial_root_height_m=terminal_root_height_m,
                ground_clearance_m=float(terminal_ground_clearance_m),
                mujoco_model=(
                    None if grounding_mjcf_path is not None
                    else motion_kinematics_model()
                ),
            )
        handoff_target_q = terminal_q_mujoco[None, :]
        terminal_xy = (
            planner_root_pos[-1, :2]
            if preserve_planner_terminal_xy_during_stand_handoff
            else goal_xy
        )
        handoff_target_root_pos = np.asarray(
            [[terminal_xy[0], terminal_xy[1], terminal_root_height_m]],
            dtype=np.float32,
        )
        # SONIC owns terminal facing.  Never repair residual yaw by rotating a
        # planted floating base during the default-pose joint handoff.
        handoff_target_root_quat = planner_root_quat[-1:].copy()
        handoff_phase_name = "navigation_to_default_stand"
    stand_handoff_count = 0
    terminal_march_count = 0
    terminal_march_phase = np.empty(0, dtype="<U48")
    terminal_march_summary: dict[str, Any] = {
        "enabled": False,
        "steps": 0,
        "frames": 0,
    }
    if int(terminal_march_steps) > 0:
        terminal_transition = _terminal_high_step_handoff(
            planner_q_mujoco[-1],
            planner_root_pos[-1],
            planner_root_quat[-1],
            steps=int(terminal_march_steps),
            target_q_mujoco=handoff_target_q[0],
            target_root_pos=handoff_target_root_pos[0],
            target_root_quat_xyzw=handoff_target_root_quat[0],
            step_duration_s=float(terminal_march_step_duration_s),
            settle_s=float(terminal_march_settle_s),
            hip_pitch_delta_rad=float(terminal_march_hip_pitch_delta_rad),
            knee_flexion_rad=float(terminal_march_knee_flexion_rad),
            support_weight_shift_m=float(
                terminal_march_support_weight_shift_m
            ),
        )
        terminal_march_phase = terminal_transition["phase_name"][1:]
        terminal_march_count = int(len(terminal_march_phase))
        terminal_step_geometry = _terminal_high_step_geometry_summary(
            motion=terminal_transition,
            mjcf_path=mjcf_path,
            mujoco_model=motion_kinematics_model(),
        )
        required_swing_clearance = float(
            terminal_march_minimum_swing_clearance_m
        )
        if (
            terminal_step_geometry["minimum_swing_clearance_m"]
            <= required_swing_clearance
        ):
            raise ValueError(
                "terminal high-step reference is not visibly high enough: "
                f"clearance={terminal_step_geometry['minimum_swing_clearance_m']:.4f}m, "
                f"required>{required_swing_clearance:.4f}m"
            )
        terminal_march_summary = {
            "enabled": True,
            "mode": "two_high_steps_replace_standalone_handoff",
            "steps": int(terminal_march_steps),
            "frames": terminal_march_count,
            "step_duration_s": float(terminal_march_step_duration_s),
            "settle_s": float(terminal_march_settle_s),
            "root_transition_embedded": True,
            "full_body_transition_embedded": True,
            "right_then_left": True,
            "swing_foot_orientation_rule": "hip_plus_knee_plus_ankle_pitch_delta_zero",
            "hip_pitch_delta_rad": float(terminal_march_hip_pitch_delta_rad),
            "knee_flexion_rad": float(terminal_march_knee_flexion_rad),
            "support_weight_shift_m": float(
                terminal_march_support_weight_shift_m
            ),
            "required_minimum_swing_clearance_m": required_swing_clearance,
            **terminal_step_geometry,
            "ankle_pitch_delta_rad": float(
                -terminal_march_hip_pitch_delta_rad
                - terminal_march_knee_flexion_rad
            ),
            "maximum_adjacent_joint_step_rad": float(
                np.max(
                    np.abs(
                        np.diff(terminal_transition["joint_q_mujoco"], axis=0)
                    ),
                    initial=0.0,
                )
            ),
        }
    else:
        terminal_transition = _interpolate_handoff(
            planner_q_mujoco,
            planner_root_pos,
            planner_root_quat,
            handoff_target_q,
            handoff_target_root_pos,
            handoff_target_root_quat,
            stand_handoff_s,
        )
        stand_handoff_count = int(len(terminal_transition["joint_q_mujoco"]) - 1)

    navigation_q_mujoco = np.concatenate(
        [planner_q_mujoco, terminal_transition["joint_q_mujoco"][1:]], axis=0
    )
    navigation_root_pos = np.concatenate(
        [planner_root_pos, terminal_transition["root_pos"][1:]], axis=0
    )
    navigation_root_quat = _normalize_quaternions(
        np.concatenate(
            [planner_root_quat, terminal_transition["root_quat_xyzw"][1:]],
            axis=0,
        )
    )
    transition_contact_mask = (
        terminal_transition["contact_mask"][1:]
        if int(terminal_march_steps) > 0
        else np.ones((stand_handoff_count, 2), dtype=np.float64)
    )
    navigation_contact_mask = np.concatenate(
        [planner_contact_mask, transition_contact_mask], axis=0
    )
    ik_prehold_count = (
        max(0, int(round(float(ik_prehold_s) * CONTROL_HZ)))
        if template_ik is not None
        else max(0, int(round(float(navigation_terminal_hold_s) * CONTROL_HZ)))
    )
    if ik_prehold_count:
        navigation_q_mujoco = np.concatenate(
            [
                navigation_q_mujoco,
                np.repeat(handoff_target_q, ik_prehold_count, axis=0),
            ],
            axis=0,
        )
        navigation_root_pos = np.concatenate(
            [
                navigation_root_pos,
                np.repeat(handoff_target_root_pos, ik_prehold_count, axis=0),
            ],
            axis=0,
        )
        navigation_root_quat = _normalize_quaternions(
            np.concatenate(
                [
                    navigation_root_quat,
                    np.repeat(handoff_target_root_quat, ik_prehold_count, axis=0),
                ],
                axis=0,
            )
        )
        navigation_contact_mask = np.concatenate(
            [
                navigation_contact_mask,
                np.ones((ik_prehold_count, 2), dtype=np.float64),
            ],
            axis=0,
        )
    nav_phase = np.concatenate(
        [
            planner_phase,
            np.full(
                stand_handoff_count,
                handoff_phase_name,
                dtype="<U48",
            ),
            terminal_march_phase,
            np.full(
                ik_prehold_count,
                "validated_manipulation_prehold",
                dtype="<U48",
            ),
        ]
    )
    nav_length = len(navigation_q_mujoco)
    nav_dof, nav_extra = _split_full_mujoco_q(
        navigation_q_mujoco, motor_names, extra_names
    )
    extend_body_names = resolve_g1_extend_body_names(body_names)
    nav_pose_aa = build_g1_pose_aa(
        nav_dof,
        body_names,
        body_to_joint,
        joint_axes,
        motor_names,
        navigation_root_quat,
        extend_body_names,
    )
    source = {
        "type": "g1_sonic_navigation_plus_validated_manipulation",
        "kimodo_used": False,
        "sonic_navigation_offline": True,
        "runtime_controller": "user_trained_lowlevel_motion_tracking_policy",
        "sonic_runtime_controller_used": False,
        "planner_onnx": str(planner_path),
        "planner_random_seed": int(random_seed),
        "route_plan": str(route_plan_path),
        "scene_metadata": str(scene_metadata_path),
        "grasp_ik": str(grasp_ik_path),
        "validated_ik_motion_template": (
            "" if ik_motion_template_path is None else str(ik_motion_template_path)
        ),
        "validated_ik_motion_start_frame": int(ik_motion_template_start_frame),
        "validated_ik_prehold_s": float(ik_prehold_s),
        "validated_ik_terminal_hold_s": ik_terminal_hold_s,
        "default_pose_config": str(default_config_path),
        "navigation_upper_body": navigation_upper_body_source,
        "navigation_default_full_dof_mujoco": default_q_mujoco.tolist(),
        "navigation_terminal_handoff": handoff_phase_name,
        "terminal_high_step_handoff": terminal_march_summary,
        "terminal_turn_foot_kinematics": terminal_turn_foot_kinematics,
        "sonic_near_ground_foot_leveling": foot_leveling_summary,
        "terminal_double_support": bool(terminal_double_support),
        "terminal_ground_clearance_m": float(terminal_ground_clearance_m),
        "terminal_handoff_xy_policy": (
            "preserve_validated_planner_terminal_xy"
            if preserve_planner_terminal_xy_during_stand_handoff
            else "snap_to_authored_goal_xy"
        ),
        "validated_manipulation_appended": bool(append_manipulation),
        "fixed_root_ik_calibration_used": False,
        # Runtime reverse/recovery seams consume this boundary directly.  It
        # is the last navigation/handoff frame; frames after it belong solely
        # to the validated manipulation suffix and may be reversed without
        # replaying locomotion.
        "navigation_frames": int(nav_length),
        "manipulation_suffix_start_frame": int(nav_length - 1),
    }
    nav_motion: dict[str, Any] = {
        "pose_aa": nav_pose_aa.astype(np.float32),
        "root_trans_offset": navigation_root_pos.astype(np.float32),
        "root_rot": navigation_root_quat.astype(np.float32),
        "dof": nav_dof.astype(np.float32),
        "fps": CONTROL_HZ,
        "contact_mask": navigation_contact_mask,
        "extra_dof_names": list(extra_names),
        "extra_dof": nav_extra.astype(np.float32),
        "source": source,
    }

    motion_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{motion_path.stem}_sonic_",
        suffix=motion_path.suffix,
        dir=motion_path.parent,
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
    try:
        joblib.dump({"constrained_motion": nav_motion}, temp_path, compress=3)
        os.replace(temp_path, motion_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    if not append_manipulation:
        ik_summary = {
            "mode": "runtime_phase_keypoint_jit",
            "appended_frames": 0,
            "ik_resolved_again": False,
            "reference_switch": "current_navigation_endpoint_to_jit_phase",
        }
    elif template_ik is not None and template_ik_q_mujoco is not None:
        full_template_q = np.concatenate(
            [navigation_q_mujoco, template_ik_q_mujoco[1:]], axis=0
        )
        full_template_root_pos = np.concatenate(
            [navigation_root_pos, template_ik["root_pos"][1:]], axis=0
        ).astype(np.float32)
        full_template_root_quat = _normalize_quaternions(
            np.concatenate(
                [navigation_root_quat, template_ik["root_quat_xyzw"][1:]],
                axis=0,
            )
        )
        (
            full_template_q,
            full_template_root_pos,
            full_template_root_quat,
            ik_terminal_trimmed_frames,
        ) = _trim_terminal_static_motion(
            full_template_q,
            full_template_root_pos,
            full_template_root_quat,
            hold_s=ik_terminal_hold_s,
            fps=CONTROL_HZ,
        )
        full_template_dof, full_template_extra = _split_full_mujoco_q(
            full_template_q, motor_names, extra_names
        )
        full_template_pose_aa = build_g1_pose_aa(
            full_template_dof,
            body_names,
            body_to_joint,
            joint_axes,
            motor_names,
            full_template_root_quat,
            extend_body_names,
        )
        nav_motion.update(
            {
                "pose_aa": full_template_pose_aa.astype(np.float32),
                "root_trans_offset": full_template_root_pos,
                "root_rot": full_template_root_quat.astype(np.float32),
                "dof": full_template_dof.astype(np.float32),
                "contact_mask": np.ones(
                    (len(full_template_dof), 2), dtype=np.float64
                ),
                "extra_dof": full_template_extra.astype(np.float32),
            }
        )
        joblib.dump({"constrained_motion": nav_motion}, motion_path, compress=3)
        ik_summary = {
            "mode": "validated_manipulation_motion_template",
            "template": str(ik_motion_template_path),
            "template_start_frame": int(ik_motion_template_start_frame),
            "template_source_frames": int(len(template_motion["dof"])),
            "template_source_fps": template_fps,
            "resampled_frames_including_seam": len(template_ik_q_mujoco),
            "appended_frames_before_terminal_trim": len(template_ik_q_mujoco) - 1,
            "appended_frames": len(full_template_q) - len(navigation_q_mujoco),
            "ik_resolved_again": False,
            "sonic_lower_body_preserved": bool(
                preserve_sonic_lower_body_during_ik
            ),
            "terminal_hold_s": ik_terminal_hold_s,
            "terminal_static_frames_trimmed": int(ik_terminal_trimmed_frames),
        }
    else:
        ik_summary = append_grasp_ik_motion_segment(
            motion_path,
            grasp_ik,
            mjcf_path=mjcf_path,
            interp_frames=max(1, int(ik_interp_frames)),
            hold_frames=max(0, int(ik_hold_frames)),
            # The persisted task1 IK is authoritative.  Do not import the rejected
            # experimental fixed-root re-solve/calibration into this replacement.
            refine_at_fixed_root=False,
        )
    combined = joblib.load(motion_path)["constrained_motion"]
    full_root_pos = np.asarray(combined["root_trans_offset"], dtype=np.float32)
    full_root_quat = _normalize_quaternions(
        np.asarray(combined["root_rot"], dtype=np.float32)
    )
    full_dof = np.asarray(combined["dof"], dtype=np.float32)
    full_extra = np.asarray(combined["extra_dof"], dtype=np.float32)
    total_length = len(full_dof)
    full_q_mujoco = _assemble_full_mujoco_q(
        full_dof, motor_names, full_extra, extra_names
    )
    ik_count = total_length - nav_length
    phase_name = np.concatenate(
        (
            nav_phase,
            np.full(ik_count, "validated_manipulation", dtype="<U48"),
        )
    )
    desired_root_pos_full = full_root_pos.copy()
    desired_root_pos_full[:planner_length] = root_pos_desired
    handoff_end = planner_length + stand_handoff_count
    if stand_handoff_count:
        desired_root_pos_full[planner_length:handoff_end] = terminal_transition[
            "root_pos"
        ][1:]
    if ik_prehold_count:
        desired_root_pos_full[-(ik_count + ik_prehold_count):-ik_count] = (
            handoff_target_root_pos[0]
        )
    desired_root_quat_full = full_root_quat.copy()
    desired_root_quat_full[:planner_length] = root_quat_desired
    if stand_handoff_count:
        desired_root_quat_full[planner_length:handoff_end] = terminal_transition[
            "root_quat_xyzw"
        ][1:]
    if ik_prehold_count:
        desired_root_quat_full[-(ik_count + ik_prehold_count):-ik_count] = (
            handoff_target_root_quat[0]
        )
    full_q_isaaclab = full_q_mujoco[:, MUJOCO_TO_ISAACLAB]
    full_dq_isaaclab = np.gradient(
        full_q_isaaclab, CONTROL_DT, axis=0
    ).astype(np.float32)
    command_speed = np.zeros(total_length, dtype=np.float32)
    command_mode = np.zeros(total_length, dtype=np.int64)
    command_speed[:planner_length] = planner.command_speed_m_s
    command_mode[:planner_length] = planner.command_mode
    planner_root_raw = np.full((total_length, 3), np.nan, dtype=np.float32)
    planner_quat_raw = np.full((total_length, 4), np.nan, dtype=np.float32)
    planner_root_raw[:planner_length] = planner_root_pos
    planner_quat_raw[:planner_length] = planner_root_quat
    timestamp_s = np.arange(total_length, dtype=np.float64) / CONTROL_HZ
    debug_reference_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        debug_reference_path,
        joint_q_mujoco=full_q_mujoco.astype(np.float32),
        joint_q_isaaclab=full_q_isaaclab.astype(np.float32),
        joint_dq_isaaclab=full_dq_isaaclab,
        root_pos=full_root_pos.astype(np.float32),
        root_quat_xyzw=full_root_quat.astype(np.float32),
        desired_root_pos=desired_root_pos_full.astype(np.float32),
        desired_root_quat_xyzw=desired_root_quat_full.astype(np.float32),
        planner_root_pos_raw=planner_root_raw,
        planner_root_quat_xyzw_raw=planner_quat_raw,
        planner_command_speed_m_s=command_speed,
        planner_command_mode=command_mode,
        timestamp_s=timestamp_s,
        phase_name=phase_name,
        dt=np.asarray(CONTROL_DT, dtype=np.float64),
        navigation_frame_count=np.asarray(nav_length, dtype=np.int64),
        planner_frame_count=np.asarray(planner_length, dtype=np.int64),
        stand_handoff_frame_count=np.asarray(
            stand_handoff_count, dtype=np.int64
        ),
        terminal_march_frame_count=np.asarray(
            terminal_march_count, dtype=np.int64
        ),
        ik_prehold_frame_count=np.asarray(ik_prehold_count, dtype=np.int64),
        existing_ik_frame_count=np.asarray(ik_count, dtype=np.int64),
        contact_mask=np.asarray(combined["contact_mask"], dtype=np.float64),
    )

    metrics = _phase_metrics(
        desired_xy,
        desired_yaw,
        planner_phase,
        planner_root_pos,
        planner_root_quat,
        goal_xy,
        target_xy,
    )
    upper_default = default_q_mujoco[MUJOCO_TO_ISAACLAB][
        SONIC_UPPER_BODY_ISAACLAB_INDICES
    ]
    upper_actual = planner.joint_q_isaaclab[
        :, SONIC_UPPER_BODY_ISAACLAB_INDICES
    ]
    metrics.update(
        {
            "navigation_upper_body_max_default_error_rad": float(
                np.max(np.abs(upper_actual - upper_default[None, :]))
            ),
            "composed_max_root_step_m": float(
                np.max(np.linalg.norm(np.diff(full_root_pos, axis=0), axis=1))
            ),
            "planner_terminal_root_speed_m_s": float(
                np.linalg.norm(
                    np.gradient(planner_root_pos[:, :2], CONTROL_DT, axis=0)[-1]
                )
            ),
            # The raw learned planner can cross the goal with residual gait
            # velocity.  The exported navigation segment includes the
            # quintic handoff and stationary prehold, so this is the speed the
            # tracking policy actually sees immediately before manipulation.
            "navigation_terminal_root_speed_m_s": float(
                np.linalg.norm(
                    np.gradient(
                        navigation_root_pos[:, :2], CONTROL_DT, axis=0
                    )[-1]
                )
            ),
            "terminal_double_support_root_height_m": float(
                terminal_root_height_m
            ),
            "terminal_double_support_sole_spread_m": float(
                terminal_sole_height_spread_m
            ),
            "duration_s": float((total_length - 1) / CONTROL_HZ),
            "planner_generated_root_min_table_clearance_m": (
                generated_root_table_clearance_m
            ),
            "terminal_braking_offset_m": float(terminal_braking_offset_m),
            "terminal_braking_goal_xy": points[-1].tolist(),
            "nominal_root_table_clearance_required_m": float(
                nominal_root_clearance_required_m
            ),
            "planner_generated_root_nominal_clearance_margin_m": (
                None
                if generated_root_table_clearance_m is None
                else float(
                    generated_root_table_clearance_m
                    - nominal_root_clearance_required_m
                )
            ),
            "planner_generated_root_clearance_checks": clearance_checks,
            "planner_generated_root_collision_gate_mode": (
                "diagnostic_only"
                if generated_root_collision_diagnostics_only
                else "fail_closed"
            ),
            "planner_generated_root_collision_violation_count": len(
                failed_clearance_checks
            ),
            "planner_generated_root_goal_collision_exempt_obstacle_names": sorted(
                goal_collision_exempt_names
            ),
        }
    )
    report = {
        "motion_file": str(motion_path),
        "debug_reference": str(debug_reference_path),
        "fps": CONTROL_HZ,
        "frames": total_length,
        "duration_s": float((total_length - 1) / CONTROL_HZ),
        "navigation_frames": nav_length,
        "planner_frames": planner_length,
        "stand_handoff_frames": stand_handoff_count,
        "terminal_march_frames": terminal_march_count,
        "terminal_high_step_handoff": terminal_march_summary,
        "sonic_near_ground_foot_leveling": foot_leveling_summary,
        "ik_prehold_frames": ik_prehold_count,
        "existing_ik_frames": ik_count,
        "ik_append": ik_summary,
        "route_length_m": float(sampled["route_length_m"]),
        "route_segments": sampled["segments"],
        "locomotion_command": {
            "planner_mode": 1,
            "planner_style": "slowWalk",
            "planner_random_seed": int(random_seed),
            "planner_selected_random_seed": int(random_seed)
            + int(planner_attempt_index),
            "terminal_planner_attempt_count": int(planner_attempt_index) + 1,
            "terminal_planner_max_attempts": int(
                terminal_planner_max_attempts
            ),
            "terminal_planner_attempt_diagnostics": (
                terminal_attempt_diagnostics
            ),
            "target_velocity_override": True,
            "nominal_speed_m_s": float(speed_m_s),
            "speed_policy": "fast_nonterminal_terminal_only_slowdown",
            "nonterminal_min_speed_m_s": float(slow_speed_m_s),
            "near_obstacle_or_curve_speed_m_s": float(slow_speed_m_s),
            "near_obstacle_clearance_m": float(near_obstacle_clearance_m),
            "open_obstacle_clearance_m": float(open_obstacle_clearance_m),
            "curve_slowdown_distance_m": float(curve_slowdown_distance_m),
            "max_acceleration_m_s2": float(max_acceleration_m_s2),
            "corner_stop_angle_deg": float(corner_stop_angle_deg),
            "facing_policy": "polyline_lookahead_moving_turn_with_micro_omni",
            "long_route_facing_offset_deg": float(
                min_long_forward_facing_offset_deg
            ),
            "micro_omni_max_distance_m": float(omni_freedom_decay_m),
            "max_stationary_turn_rate_deg_s": float(
                max_stationary_turn_rate_deg_s
            ),
            "terminal_turn_excursion_m": float(terminal_turn_excursion_m),
            "terminal_facing_blend_distance_m": float(
                terminal_facing_blend_distance_m
            ),
            "terminal_facing_prealignment": (
                "final_moving_leg_quintic_yaw_blend"
            ),
            "stationary_turn_execution": "sonic_mode_1_low_speed_step",
            "stationary_turn_speed_m_s": terminal_turn_speed_m_s,
            "stationary_turn_yaw_deadband_deg": (
                terminal_turn_yaw_deadband_deg
            ),
            "terminal_turn_swing_clearance_gate_enabled": False,
            "terminal_turn_maximum_foot_heading_error_deg": float(
                terminal_turn_maximum_foot_heading_error_deg
            ),
            "terminal_turn_foot_gate": terminal_turn_foot_kinematics,
            "terminal_turn_foot_gate_mode": (
                "diagnostic_only"
                if (
                    terminal_foot_gate_diagnostics_only
                    or terminal_validation_gates_diagnostics_only
                )
                else "fail_closed"
            ),
            "terminal_validation_gate_mode": (
                "diagnostic_only"
                if terminal_validation_gates_diagnostics_only
                else "fail_closed"
            ),
            "stationary_prealignment_enabled": False,
            "facing_lookahead_m": float(facing_lookahead_m),
            "max_moving_turn_rate_deg_s": float(max_moving_turn_rate_deg_s),
            "forced_terminal_straight_m": 0.0,
            "minimum_turning_radius_m": 0.0,
            "requested_terminal_settle_s": float(terminal_settle_s),
            "effective_terminal_settle_s": float(
                effective_terminal_settle_s
            ),
            "terminal_stand_extension_applied": bool(
                terminal_stand_extension_applied
            ),
            "terminal_tail_trimmed_frames": int(
                terminal_tail_trimmed_frames
            ),
            "terminal_stand_speed_threshold_m_s": float(
                terminal_stand_speed_m_s
            ),
            "terminal_goal_tolerance_m": float(
                terminal_goal_tolerance_m
            ),
            "terminal_goal_error_m": terminal_goal_error_m,
            "terminal_root_goal_error_m": terminal_goal_error_m,
            "terminal_support_foot_midpoint_xy_m": (
                terminal_support_foot_midpoint_xy.tolist()
            ),
            "terminal_support_foot_target_xy_m": (
                terminal_support_target_xy.tolist()
            ),
            "terminal_support_offset_from_root_xy_m": (
                terminal_support_offset_from_root_xy.tolist()
            ),
            "terminal_support_foot_goal_error_m": (
                terminal_support_foot_goal_error_m
            ),
            "terminal_position_gate_metric": (
                "left_right_ankle_support_midpoint_xy"
            ),
            "terminal_yaw_owner": "raw_sonic_planner",
            "terminal_yaw_tolerance_deg": terminal_yaw_tolerance_deg,
            "terminal_yaw_error_deg": terminal_yaw_error_deg,
            "terminal_yaw_speed_threshold_deg_s": terminal_yaw_speed_deg_s,
            "terminal_yaw_speed_tail_deg_s": (
                terminal_support_heading_speed_tail_deg_s
            ),
            "terminal_support_heading_speed_tail_deg_s": (
                terminal_support_heading_speed_tail_deg_s
            ),
            "terminal_root_yaw_speed_tail_deg_s": (
                terminal_root_yaw_speed_tail_deg_s
            ),
            "default_stand_handoff_changes_root_yaw": bool(
                template_ik is not None
            ),
            "terminal_goal_gate_mode": (
                "diagnostic_only"
                if terminal_goal_gate_diagnostics_only
                else "fail_closed"
            ),
            "stationary_position_deadband_m": float(
                stationary_position_deadband_m
            ),
            "stationary_stop_latch_metric": (
                "left_right_ankle_support_midpoint_xy"
            ),
            "stationary_stop_latch_policy": (
                "confirm_support_midpoint_settled_in_tolerance_then_hold"
            ),
        },
        "planner_providers": session.get_providers(),
        "planner_inputs": {
            item.name: [str(value) for value in item.shape]
            for item in session.get_inputs()
        },
        "planner_outputs": {
            item.name: [str(value) for value in item.shape]
            for item in session.get_outputs()
        },
        "metrics": metrics,
        "runtime_contract": {
            "sonic_offline_only": True,
            "sonic_encoder_decoder_controller": False,
            "mujoco_controller": "user_trained_lowlevel_motion_tracking_policy",
            "kimodo_used": False,
            "validated_manipulation_ik_resolved_again": False,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--route-plan", type=Path, required=True)
    parser.add_argument("--scene-metadata", type=Path, required=True)
    parser.add_argument("--grasp-ik", type=Path, required=True)
    parser.add_argument("--ik-motion-template", type=Path, default=None)
    parser.add_argument("--ik-motion-template-start-frame", type=int, default=80)
    parser.add_argument(
        "--planner-onnx",
        type=Path,
        default=os.environ.get("G1_SONIC_PLANNER_PATH"),
        required=not bool(os.environ.get("G1_SONIC_PLANNER_PATH")),
    )
    parser.add_argument("--debug-reference", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF_PATH)
    parser.add_argument(
        "--default-config", type=Path, default=DEFAULT_29DOF_CONFIG_PATH
    )
    parser.add_argument("--target-object-name", default="pantene_bottle")
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--speed-m-s", type=float, default=0.40)
    parser.add_argument(
        "--slow-speed-m-s",
        type=float,
        default=None,
        help="Nonterminal speed floor; defaults to --speed-m-s.",
    )
    parser.add_argument("--corner-dwell-s", type=float, default=0.16)
    parser.add_argument("--terminal-settle-s", type=float, default=2.00)
    parser.add_argument("--max-terminal-settle-s", type=float, default=8.00)
    parser.add_argument("--terminal-stand-speed-m-s", type=float, default=0.02)
    parser.add_argument("--terminal-goal-tolerance-m", type=float, default=0.10)
    parser.add_argument("--terminal-turn-speed-m-s", type=float, default=0.12)
    parser.add_argument(
        "--terminal-turn-yaw-deadband-deg", type=float, default=4.0
    )
    parser.add_argument("--terminal-yaw-tolerance-deg", type=float, default=5.0)
    parser.add_argument("--terminal-yaw-speed-deg-s", type=float, default=8.0)
    parser.add_argument(
        "--terminal-turn-maximum-foot-heading-error-deg",
        type=float,
        default=20.0,
    )
    parser.add_argument(
        "--terminal-goal-gate-diagnostics-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Record terminal double-foot support-midpoint goal error without "
            "rejecting an otherwise stable stand. Intended only for calibration "
            "physics previews."
        ),
    )
    parser.add_argument("--terminal-deceleration-s", type=float, default=1.20)
    parser.add_argument("--stand-handoff-s", type=float, default=1.50)
    parser.add_argument("--terminal-march-steps", type=int, default=0)
    parser.add_argument(
        "--terminal-march-step-duration-s", type=float, default=1.80
    )
    parser.add_argument("--terminal-march-settle-s", type=float, default=0.80)
    parser.add_argument(
        "--terminal-march-hip-pitch-delta-rad", type=float, default=-1.55
    )
    parser.add_argument(
        "--terminal-march-knee-flexion-rad", type=float, default=2.20
    )
    parser.add_argument(
        "--terminal-march-support-weight-shift-m", type=float, default=0.06
    )
    parser.add_argument(
        "--terminal-march-minimum-swing-clearance-m",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--flatten-near-ground-feet",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--foot-leveling-support-clearance-m", type=float, default=0.008
    )
    parser.add_argument("--ik-prehold-s", type=float, default=0.80)
    parser.add_argument("--ik-terminal-hold-s", type=float, default=None)
    parser.add_argument(
        "--terminal-double-support",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--terminal-ground-clearance-m", type=float, default=0.001
    )
    parser.add_argument(
        "--preserve-planner-terminal-xy-during-stand-handoff",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep the validated raw SONIC terminal XY while transitioning to "
            "double support; disable only for legacy goal-snapping diagnostics."
        ),
    )
    parser.add_argument(
        "--max-lateral-segment-m",
        type=float,
        default=None,
        help="Deprecated compatibility option; continuous omni facing ignores it.",
    )
    parser.add_argument(
        "--max-long-target-facing-offset-deg",
        type=float,
        default=None,
        help="Deprecated compatibility option; use --min-long-forward-facing-offset-deg.",
    )
    parser.add_argument(
        "--max-short-omni-facing-offset-deg", type=float, default=110.0
    )
    parser.add_argument(
        "--min-long-forward-facing-offset-deg", type=float, default=12.0
    )
    parser.add_argument("--omni-freedom-decay-m", type=float, default=0.10)
    parser.add_argument("--facing-transition-s", type=float, default=0.50)
    parser.add_argument(
        "--max-stationary-turn-rate-deg-s", type=float, default=90.0
    )
    parser.add_argument("--terminal-turn-excursion-m", type=float, default=0.12)
    parser.add_argument(
        "--terminal-facing-blend-distance-m", type=float, default=0.35
    )
    parser.add_argument("--terminal-planner-max-attempts", type=int, default=4)
    parser.add_argument("--facing-lookahead-m", type=float, default=0.28)
    parser.add_argument(
        "--max-moving-turn-rate-deg-s", type=float, default=105.0
    )
    parser.add_argument("--near-obstacle-clearance-m", type=float, default=0.28)
    parser.add_argument("--open-obstacle-clearance-m", type=float, default=0.60)
    parser.add_argument("--curve-slowdown-distance-m", type=float, default=0.35)
    parser.add_argument("--max-acceleration-m-s2", type=float, default=0.45)
    parser.add_argument("--corner-stop-angle-deg", type=float, default=30.0)
    parser.add_argument("--target-camera-half-fov-deg", type=float, default=45.0)
    parser.add_argument("--position-feedback-gain", type=float, default=4.0)
    parser.add_argument(
        "--stationary-position-deadband-m", type=float, default=0.10,
        help=(
            "Terminal double-foot support-midpoint deadband. The moving route "
            "continues to use root XY feedback."
        ),
    )
    parser.add_argument("--terminal-braking-offset-m", type=float, default=0.0)
    parser.add_argument("--ik-interp-frames", type=int, default=75)
    parser.add_argument("--ik-hold-frames", type=int, default=33)
    parser.add_argument("--random-seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = generate_sonic_navigation_motion(
        motion_path=args.motion_file,
        route_plan_path=args.route_plan,
        scene_metadata_path=args.scene_metadata,
        grasp_ik_path=args.grasp_ik,
        ik_motion_template_path=args.ik_motion_template,
        ik_motion_template_start_frame=args.ik_motion_template_start_frame,
        planner_path=args.planner_onnx,
        debug_reference_path=args.debug_reference,
        report_path=args.report,
        mjcf_path=args.mjcf,
        default_config_path=args.default_config,
        target_object_name=args.target_object_name,
        provider=args.provider,
        speed_m_s=args.speed_m_s,
        slow_speed_m_s=args.slow_speed_m_s,
        corner_dwell_s=args.corner_dwell_s,
        terminal_settle_s=args.terminal_settle_s,
        max_terminal_settle_s=args.max_terminal_settle_s,
        terminal_stand_speed_m_s=args.terminal_stand_speed_m_s,
        terminal_goal_tolerance_m=args.terminal_goal_tolerance_m,
        terminal_turn_speed_m_s=args.terminal_turn_speed_m_s,
        terminal_turn_yaw_deadband_deg=(
            args.terminal_turn_yaw_deadband_deg
        ),
        terminal_yaw_tolerance_deg=args.terminal_yaw_tolerance_deg,
        terminal_yaw_speed_deg_s=args.terminal_yaw_speed_deg_s,
        terminal_turn_maximum_foot_heading_error_deg=(
            args.terminal_turn_maximum_foot_heading_error_deg
        ),
        terminal_goal_gate_diagnostics_only=(
            args.terminal_goal_gate_diagnostics_only
        ),
        terminal_deceleration_s=args.terminal_deceleration_s,
        stand_handoff_s=args.stand_handoff_s,
        terminal_march_steps=args.terminal_march_steps,
        terminal_march_step_duration_s=args.terminal_march_step_duration_s,
        terminal_march_settle_s=args.terminal_march_settle_s,
        terminal_march_hip_pitch_delta_rad=(
            args.terminal_march_hip_pitch_delta_rad
        ),
        terminal_march_knee_flexion_rad=(
            args.terminal_march_knee_flexion_rad
        ),
        terminal_march_support_weight_shift_m=(
            args.terminal_march_support_weight_shift_m
        ),
        terminal_march_minimum_swing_clearance_m=(
            args.terminal_march_minimum_swing_clearance_m
        ),
        flatten_near_ground_feet=args.flatten_near_ground_feet,
        foot_leveling_support_clearance_m=(
            args.foot_leveling_support_clearance_m
        ),
        ik_prehold_s=args.ik_prehold_s,
        ik_terminal_hold_s=args.ik_terminal_hold_s,
        terminal_double_support=args.terminal_double_support,
        terminal_ground_clearance_m=args.terminal_ground_clearance_m,
        preserve_planner_terminal_xy_during_stand_handoff=(
            args.preserve_planner_terminal_xy_during_stand_handoff
        ),
        max_lateral_segment_m=args.max_lateral_segment_m,
        max_long_target_facing_offset_deg=(
            args.max_long_target_facing_offset_deg
        ),
        max_short_omni_facing_offset_deg=(
            args.max_short_omni_facing_offset_deg
        ),
        min_long_forward_facing_offset_deg=(
            args.min_long_forward_facing_offset_deg
        ),
        omni_freedom_decay_m=args.omni_freedom_decay_m,
        facing_transition_s=args.facing_transition_s,
        max_stationary_turn_rate_deg_s=args.max_stationary_turn_rate_deg_s,
        terminal_turn_excursion_m=args.terminal_turn_excursion_m,
        terminal_facing_blend_distance_m=(
            args.terminal_facing_blend_distance_m
        ),
        terminal_planner_max_attempts=args.terminal_planner_max_attempts,
        facing_lookahead_m=args.facing_lookahead_m,
        max_moving_turn_rate_deg_s=args.max_moving_turn_rate_deg_s,
        near_obstacle_clearance_m=args.near_obstacle_clearance_m,
        open_obstacle_clearance_m=args.open_obstacle_clearance_m,
        curve_slowdown_distance_m=args.curve_slowdown_distance_m,
        max_acceleration_m_s2=args.max_acceleration_m_s2,
        corner_stop_angle_deg=args.corner_stop_angle_deg,
        target_camera_half_fov_deg=args.target_camera_half_fov_deg,
        position_feedback_gain=args.position_feedback_gain,
        stationary_position_deadband_m=(
            args.stationary_position_deadband_m
        ),
        terminal_braking_offset_m=args.terminal_braking_offset_m,
        ik_interp_frames=args.ik_interp_frames,
        ik_hold_frames=args.ik_hold_frames,
        random_seed=args.random_seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
