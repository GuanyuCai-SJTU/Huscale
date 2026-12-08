from __future__ import annotations

from typing import Any

import math
import os
import numpy as np
from humanoidverse.deploy_gripper.grasp_pose_config import (
    DEFAULT_DERIVED_PREGRASP_BACKOFF_M,
    DEFAULT_DERIVED_PREGRASP_LIFT_M,
    LEFT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT,
    GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT,
    GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    GRIPPER_FRAME_QUAT_WXYZ_DEFAULT,
    LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    LEFT_GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT,
    LEFT_GRIPPER_EE_FROM_CENTER_LOCAL_DEFAULT,
    RIGHT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT,
    RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    RIGHT_GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT,
    RIGHT_GRIPPER_EE_FROM_CENTER_LOCAL_DEFAULT,
)


def _env_vector3(name: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
    raw = os.environ.get(name)
    if raw is None:
        return tuple(float(value) for value in default)
    try:
        values = tuple(float(value.strip()) for value in raw.split(","))
    except (TypeError, ValueError):
        return tuple(float(value) for value in default)
    if len(values) != 3 or not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        return tuple(float(value) for value in default)
    return values


RIGHT_GRIPPER_EE_OPENING_AXIS_LOCAL_INDEX_DEFAULT = 1
RIGHT_WRIST_TO_TRACKING_POINT = (0.0, -0.000118, -0.122870)
RIGHT_WRIST_TO_GRIPPER_EE = (0.0, -0.00013458, -0.13349989)
RIGHT_HAND_TRACKING_TO_GRIPPER_EE = tuple(
    RIGHT_WRIST_TO_GRIPPER_EE[i] - RIGHT_WRIST_TO_TRACKING_POINT[i]
    for i in range(3)
)
RIGHT_HAND_TRACKING_TO_GRIPPER_EE_QUAT_DEFAULT = (
    0.7055443567799997,
    0.40121486514983123,
    0.1915675127521072,
    0.5518475078803192,
)
G1_RIGHT_GRIPPER_EE_FROM_WRIST_LOCAL = (0.118, -0.003, 0.0)
G1_LEFT_GRIPPER_EE_FROM_WRIST_LOCAL = (0.118, 0.003, 0.0)
G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL = _env_vector3(
    "G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL",
    (0.11181, 0.15144, 0.0),
)
G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL = _env_vector3(
    "G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL",
    (
        G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL[0],
        -G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL[1],
        G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL[2],
    ),
)
# For the G1 three-finger hand, the virtual grasp-center origin is the
# planning point used to place the open hand around the authored target.  This
# default mirrors run_urci_g1_gripper_with_web.sh so headless planning and the
# user-validated Web route solve the same terminal pose.  The frame orientation
# remains colocated with the physical pad frame.
G1_RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT = tuple(GRIPPER_FRAME_QUAT_WXYZ_DEFAULT)
# Reflect the right wrist-local frame across the sagittal (local XZ) plane.
# Position mirroring alone is insufficient because the two wrist frames have
# opposite handed geometry.  M @ R_right @ M, M=diag(1,-1,1), gives this
# proper-rotation quaternion for the left wrist-local grasp-center frame.
G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT = (
    -GRIPPER_FRAME_QUAT_WXYZ_DEFAULT[0],
    GRIPPER_FRAME_QUAT_WXYZ_DEFAULT[1],
    -GRIPPER_FRAME_QUAT_WXYZ_DEFAULT[2],
    GRIPPER_FRAME_QUAT_WXYZ_DEFAULT[3],
)
G1_OBJECT_MID_GRASP_HEIGHT_FRACTION = 0.50


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


G1_GRIPPER_CENTER_PALM_OFFSET_M = _env_float(
    "G1_GRIPPER_CENTER_PALM_OFFSET_M",
    _env_float("MANUAL_ROUTE_TERMINAL_G1_GRASP_PALM_OFFSET_M", 0.0),
)
G1_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M = _env_vector3(
    "G1_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M",
    (0.0, 0.0, 0.0),
)
G1_RIGHT_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M = _env_vector3(
    "G1_RIGHT_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M",
    G1_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M,
)
G1_LEFT_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M = _env_vector3(
    "G1_LEFT_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M",
    G1_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M,
)


def quat_normalize_wxyz(quat: list[float] | tuple[float, ...] | np.ndarray) -> list[float]:
    values = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    return (values / norm).tolist()


def quat_conjugate_wxyz(quat: list[float] | tuple[float, ...] | np.ndarray) -> list[float]:
    w, x, y, z = [float(v) for v in quat]
    return [w, -x, -y, -z]


def quat_multiply_wxyz(
    quat_a: list[float] | tuple[float, ...] | np.ndarray,
    quat_b: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    w1, x1, y1, z1 = [float(v) for v in quat_a]
    w2, x2, y2, z2 = [float(v) for v in quat_b]
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def quat_wxyz_to_matrix(quat: list[float] | tuple[float, ...] | np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotate_vector_wxyz(
    quat: list[float] | tuple[float, ...] | np.ndarray,
    vector: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    rotation = quat_wxyz_to_matrix(quat)
    return (rotation @ np.asarray(vector, dtype=np.float64)).tolist()


def transform_point_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    local_point: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    rotated = rotate_vector_wxyz(quaternion_wxyz, local_point)
    position_np = np.asarray(position, dtype=np.float64)
    return (position_np + np.asarray(rotated, dtype=np.float64)).tolist()


def transform_quaternion_wxyz(
    parent_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    local_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    return quat_normalize_wxyz(quat_multiply_wxyz(parent_quaternion_wxyz, local_quaternion_wxyz))


def _authored_grasp_to_center_rot(hand: str) -> np.ndarray:
    hand = str(hand).strip().lower()
    if hand == "left":
        return np.asarray(LEFT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT, dtype=np.float64)
    if hand == "right":
        return np.asarray(RIGHT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT, dtype=np.float64)
    raise ValueError(f"Unsupported hand {hand!r}; expected 'left' or 'right'")


def authored_grasp_quaternion_to_gripper_center_quaternion_wxyz(
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
) -> list[float]:
    authored_rotation = quat_wxyz_to_matrix(quaternion_wxyz)
    return matrix_to_quat_wxyz(authored_rotation @ _authored_grasp_to_center_rot(hand))


def _center_to_ee_frame_quaternion_wxyz(
    center_quat_wxyz: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    center_rotation = quat_wxyz_to_matrix(center_quat_wxyz)
    ee_rotation = quat_wxyz_to_matrix(GRIPPER_FRAME_QUAT_WXYZ_DEFAULT)
    relative_rotation = center_rotation.T @ ee_rotation
    return matrix_to_quat_wxyz(relative_rotation)


def _normalize_reference_profile(reference_profile: str) -> str:
    profile = str(reference_profile).strip().lower()
    if profile in {"unitree-g1", "unitree_g1"}:
        return "g1"
    return profile or "adam"


def _object_local_mid_grasp_z(target_object: dict[str, Any], *, fraction: float = G1_OBJECT_MID_GRASP_HEIGHT_FRACTION) -> float | None:
    bounds = target_object.get("local_bounds")
    if not isinstance(bounds, dict):
        return None
    lo = bounds.get("min")
    hi = bounds.get("max")
    try:
        lo_z = float(lo[2])
        hi_z = float(hi[2])
    except (TypeError, ValueError, IndexError):
        return None
    if not math.isfinite(lo_z) or not math.isfinite(hi_z) or hi_z <= lo_z:
        return None
    alpha = min(1.0, max(0.0, float(fraction)))
    return float(lo_z + alpha * (hi_z - lo_z))


def _g1_wrist_frame_constants(hand: str) -> tuple[np.ndarray, list[float], np.ndarray, list[float]]:
    hand_name = str(hand).strip().lower()
    if hand_name == "left":
        return (
            np.asarray(G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL, dtype=np.float64),
            list(G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT),
            np.asarray(G1_LEFT_GRIPPER_EE_FROM_WRIST_LOCAL, dtype=np.float64),
            list(GRIPPER_FRAME_QUAT_WXYZ_DEFAULT),
        )
    return (
        np.asarray(G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL, dtype=np.float64),
        list(G1_RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT),
        np.asarray(G1_RIGHT_GRIPPER_EE_FROM_WRIST_LOCAL, dtype=np.float64),
        list(GRIPPER_FRAME_QUAT_WXYZ_DEFAULT),
    )


def _g1_center_pose_to_wrist_pose(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str,
) -> tuple[np.ndarray, list[float]]:
    wrist_to_center_pos, wrist_to_center_quat, _, _ = _g1_wrist_frame_constants(hand)
    wrist_quat = transform_quaternion_wxyz(quaternion_wxyz, quat_conjugate_wxyz(wrist_to_center_quat))
    center_offset_world = np.asarray(rotate_vector_wxyz(wrist_quat, wrist_to_center_pos), dtype=np.float64)
    wrist_pos = np.asarray(position, dtype=np.float64) - center_offset_world
    return wrist_pos, wrist_quat


def _g1_ee_pose_to_wrist_pose(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str,
) -> tuple[np.ndarray, list[float]]:
    _, _, wrist_to_ee_pos, wrist_to_ee_quat = _g1_wrist_frame_constants(hand)
    wrist_quat = transform_quaternion_wxyz(quaternion_wxyz, quat_conjugate_wxyz(wrist_to_ee_quat))
    ee_offset_world = np.asarray(rotate_vector_wxyz(wrist_quat, wrist_to_ee_pos), dtype=np.float64)
    wrist_pos = np.asarray(position, dtype=np.float64) - ee_offset_world
    return wrist_pos, wrist_quat


def _g1_wrist_pose_to_ee_pose(
    wrist_position: np.ndarray,
    wrist_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str,
) -> tuple[np.ndarray, list[float]]:
    _, _, wrist_to_ee_pos, wrist_to_ee_quat = _g1_wrist_frame_constants(hand)
    ee_pos = np.asarray(wrist_position, dtype=np.float64) + np.asarray(
        rotate_vector_wxyz(wrist_quaternion_wxyz, wrist_to_ee_pos),
        dtype=np.float64,
    )
    ee_quat = transform_quaternion_wxyz(wrist_quaternion_wxyz, wrist_to_ee_quat)
    return ee_pos, ee_quat


def _g1_wrist_pose_to_center_pose(
    wrist_position: np.ndarray,
    wrist_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str,
) -> tuple[np.ndarray, list[float]]:
    wrist_to_center_pos, wrist_to_center_quat, _, _ = _g1_wrist_frame_constants(hand)
    center_pos = np.asarray(wrist_position, dtype=np.float64) + np.asarray(
        rotate_vector_wxyz(wrist_quaternion_wxyz, wrist_to_center_pos),
        dtype=np.float64,
    )
    center_quat = transform_quaternion_wxyz(wrist_quaternion_wxyz, wrist_to_center_quat)
    return center_pos, center_quat


def gripper_ee_quaternion_to_tracking_quaternion_wxyz(
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    return quat_normalize_wxyz(quaternion_wxyz)


def gripper_ee_quaternion_to_wrist_quaternion_wxyz(
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        _, wrist_quat = _g1_ee_pose_to_wrist_pose([0.0, 0.0, 0.0], quaternion_wxyz, hand=hand)
        return quat_normalize_wxyz(wrist_quat)
    return quat_normalize_wxyz(quaternion_wxyz)


def gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        wrist_pos, wrist_quat = _g1_center_pose_to_wrist_pose([0.0, 0.0, 0.0], quaternion_wxyz, hand=hand)
        del wrist_pos
        _, ee_quat = _g1_wrist_pose_to_ee_pose(np.zeros(3, dtype=np.float64), wrist_quat, hand=hand)
        return quat_normalize_wxyz(ee_quat)
    local_quat = (
        LEFT_GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT
        if str(hand).strip().lower() == "left"
        else RIGHT_GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT
    )
    return transform_quaternion_wxyz(quaternion_wxyz, local_quat)


def gripper_ee_quaternion_to_gripper_center_quaternion_wxyz(
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        wrist_pos, wrist_quat = _g1_ee_pose_to_wrist_pose([0.0, 0.0, 0.0], quaternion_wxyz, hand=hand)
        del wrist_pos
        _, center_quat = _g1_wrist_pose_to_center_pose(np.zeros(3, dtype=np.float64), wrist_quat, hand=hand)
        return quat_normalize_wxyz(center_quat)
    local_quat = (
        LEFT_GRIPPER_CENTER_FROM_EE_FRAME_QUAT_WXYZ_DEFAULT
        if str(hand).strip().lower() == "left"
        else RIGHT_GRIPPER_CENTER_FROM_EE_FRAME_QUAT_WXYZ_DEFAULT
    )
    return transform_quaternion_wxyz(quaternion_wxyz, local_quat)


def gripper_ee_pose_to_tracking_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    del quaternion_wxyz
    return np.asarray(position, dtype=np.float64).tolist()


def gripper_ee_pose_to_wrist_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        wrist_pos, _ = _g1_ee_pose_to_wrist_pose(position, quaternion_wxyz, hand=hand)
        return wrist_pos.tolist()
    del quaternion_wxyz
    return np.asarray(position, dtype=np.float64).tolist()


def gripper_center_pose_to_gripper_ee_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        wrist_pos, wrist_quat = _g1_center_pose_to_wrist_pose(position, quaternion_wxyz, hand=hand)
        ee_pos, _ = _g1_wrist_pose_to_ee_pose(wrist_pos, wrist_quat, hand=hand)
        return ee_pos.tolist()
    offset_world = rotate_vector_wxyz(quaternion_wxyz, RIGHT_GRIPPER_EE_FROM_CENTER_LOCAL_DEFAULT)
    position_np = np.asarray(position, dtype=np.float64)
    return (position_np + np.asarray(offset_world, dtype=np.float64)).tolist()


def gripper_center_pose_to_tracking_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    gripper_ee_position = gripper_center_pose_to_gripper_ee_pose_wxyz(
        position,
        quaternion_wxyz,
        hand=hand,
        reference_profile=reference_profile,
    )
    gripper_ee_quaternion = gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
        quaternion_wxyz,
        hand=hand,
        reference_profile=reference_profile,
    )
    return gripper_ee_pose_to_tracking_pose_wxyz(gripper_ee_position, gripper_ee_quaternion)


def gripper_center_pose_to_wrist_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        wrist_pos, _ = _g1_center_pose_to_wrist_pose(position, quaternion_wxyz, hand=hand)
        return wrist_pos.tolist()
    gripper_ee_position = gripper_center_pose_to_gripper_ee_pose_wxyz(
        position,
        quaternion_wxyz,
        hand=hand,
        reference_profile=reference_profile,
    )
    gripper_ee_quaternion = gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
        quaternion_wxyz,
        hand=hand,
        reference_profile=reference_profile,
    )
    return gripper_ee_pose_to_wrist_pose_wxyz(
        gripper_ee_position,
        gripper_ee_quaternion,
        hand=hand,
        reference_profile=reference_profile,
    )


def gripper_center_quaternion_to_wrist_quaternion_wxyz(
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        _, wrist_quat = _g1_center_pose_to_wrist_pose([0.0, 0.0, 0.0], quaternion_wxyz, hand=hand)
        return quat_normalize_wxyz(wrist_quat)
    gripper_ee_quaternion = gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
        quaternion_wxyz,
        hand=hand,
        reference_profile=reference_profile,
    )
    return gripper_ee_quaternion_to_wrist_quaternion_wxyz(
        gripper_ee_quaternion,
        hand=hand,
        reference_profile=reference_profile,
    )


def gripper_ee_pose_to_gripper_center_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float]:
    if _normalize_reference_profile(reference_profile) == "g1":
        wrist_pos, wrist_quat = _g1_ee_pose_to_wrist_pose(position, quaternion_wxyz, hand=hand)
        center_pos, _ = _g1_wrist_pose_to_center_pose(wrist_pos, wrist_quat, hand=hand)
        return center_pos.tolist()
    offset_world = rotate_vector_wxyz(quaternion_wxyz, RIGHT_GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT)
    position_np = np.asarray(position, dtype=np.float64)
    return (position_np + np.asarray(offset_world, dtype=np.float64)).tolist()


def resolve_target_world_quaternion_wxyz(
    target: dict[str, Any],
    *,
    position_source: str = "grasp",
    point_role: str = "center",
) -> list[float] | None:
    source = str(position_source).strip().lower()
    role = str(point_role).strip().lower()
    if source == "approach":
        prefixes = ("approach", "pregrasp")
    else:
        prefixes = ("grasp",)
    role_suffixes = {
        "center": ("center_world_quaternion_wxyz", "world_quaternion_wxyz"),
        "ee": ("ee_world_quaternion_wxyz", "world_quaternion_wxyz"),
        "wrist": ("wrist_world_quaternion_wxyz", "center_world_quaternion_wxyz", "world_quaternion_wxyz"),
        "tracking": ("tracking_world_quaternion_wxyz", "ee_world_quaternion_wxyz", "world_quaternion_wxyz"),
    }
    suffixes = role_suffixes.get(role, role_suffixes["center"])
    for prefix in prefixes:
        for suffix in suffixes:
            value = target.get(f"{prefix}_{suffix}")
            if value is None:
                continue
            quat = quat_normalize_wxyz(value)
            if len(quat) == 4 and all(np.isfinite(np.asarray(quat, dtype=np.float64))):
                return quat
    return None


def left_gripper_center_pose_to_gripper_ee_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    offset_world = rotate_vector_wxyz(quaternion_wxyz, LEFT_GRIPPER_EE_FROM_CENTER_LOCAL_DEFAULT)
    position_np = np.asarray(position, dtype=np.float64)
    return (position_np + np.asarray(offset_world, dtype=np.float64)).tolist()


def left_gripper_ee_pose_to_gripper_center_pose_wxyz(
    position: list[float] | tuple[float, ...] | np.ndarray,
    quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    offset_world = rotate_vector_wxyz(quaternion_wxyz, LEFT_GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT)
    position_np = np.asarray(position, dtype=np.float64)
    return (position_np + np.asarray(offset_world, dtype=np.float64)).tolist()


def matrix_to_quat_wxyz(matrix: list[list[float]] | tuple[tuple[float, ...], ...] | np.ndarray) -> list[float]:
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]


RIGHT_GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT = _center_to_ee_frame_quaternion_wxyz(
    RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
)
RIGHT_GRIPPER_CENTER_FROM_EE_FRAME_QUAT_WXYZ_DEFAULT = quat_conjugate_wxyz(
    RIGHT_GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT
)
LEFT_GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT = _center_to_ee_frame_quaternion_wxyz(
    LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
)
LEFT_GRIPPER_CENTER_FROM_EE_FRAME_QUAT_WXYZ_DEFAULT = quat_conjugate_wxyz(
    LEFT_GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT
)

# Backward-compatible aliases for older right-hand callers.
GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT = RIGHT_GRIPPER_EE_FROM_CENTER_FRAME_QUAT_WXYZ_DEFAULT
GRIPPER_CENTER_FROM_EE_FRAME_QUAT_WXYZ_DEFAULT = RIGHT_GRIPPER_CENTER_FROM_EE_FRAME_QUAT_WXYZ_DEFAULT


def _normalize_vec3(
    vector: list[float] | tuple[float, ...] | np.ndarray,
    fallback: list[float] | tuple[float, ...] | np.ndarray | None = None,
) -> list[float] | None:
    values = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm > 1e-8:
        return (values / norm).tolist()
    if fallback is None:
        return None
    fallback_values = np.asarray(fallback, dtype=np.float64)
    fallback_norm = float(np.linalg.norm(fallback_values))
    if fallback_norm <= 1e-8:
        return None
    return (fallback_values / fallback_norm).tolist()


def _dot3(
    vec_a: list[float] | tuple[float, ...] | np.ndarray,
    vec_b: list[float] | tuple[float, ...] | np.ndarray,
) -> float:
    return float(np.dot(np.asarray(vec_a, dtype=np.float64), np.asarray(vec_b, dtype=np.float64)))


def _cross3(
    vec_a: list[float] | tuple[float, ...] | np.ndarray,
    vec_b: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    return np.cross(np.asarray(vec_a, dtype=np.float64), np.asarray(vec_b, dtype=np.float64)).tolist()


def _project_to_plane(
    vector: list[float] | tuple[float, ...] | np.ndarray,
    plane_normal: list[float] | tuple[float, ...] | np.ndarray,
) -> list[float]:
    vector_np = np.asarray(vector, dtype=np.float64)
    plane_normal_np = np.asarray(plane_normal, dtype=np.float64)
    return (vector_np - np.dot(vector_np, plane_normal_np) * plane_normal_np).tolist()


def _fallback_orthogonal_vector(plane_normal: list[float] | tuple[float, ...] | np.ndarray) -> list[float]:
    candidates = (
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    )
    best_vector = None
    best_norm = -1.0
    for candidate in candidates:
        projected = _project_to_plane(candidate, plane_normal)
        norm = float(np.linalg.norm(projected))
        if norm > best_norm:
            best_norm = norm
            best_vector = projected
    return _normalize_vec3(best_vector, fallback=[1.0, 0.0, 0.0]) or [1.0, 0.0, 0.0]


def _infer_grasp_axis_from_quaternion(
    world_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    approach_axis_world: list[float] | tuple[float, ...] | np.ndarray,
) -> tuple[int, float]:
    rotation = np.asarray(quat_wxyz_to_matrix(world_quaternion_wxyz), dtype=np.float64)
    approach_axis_np = np.asarray(approach_axis_world, dtype=np.float64)
    best_axis_index = 2
    best_axis_sign = 1.0
    best_score = -1.0
    for axis_index in range(3):
        axis_world = rotation[:, axis_index]
        score = float(np.dot(axis_world, approach_axis_np))
        if abs(score) > best_score:
            best_score = abs(score)
            best_axis_index = axis_index
            best_axis_sign = 1.0 if score >= 0.0 else -1.0
    return best_axis_index, best_axis_sign


def _resolve_reasonable_grasp_quaternion(
    grasp_world_position: list[float] | tuple[float, ...] | np.ndarray,
    *,
    pregrasp_world_position: list[float] | tuple[float, ...] | np.ndarray | None,
    object_world_position: list[float] | tuple[float, ...] | np.ndarray | None,
    object_world_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray | None,
    metadata_world_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray | None,
    hand: str = "right",
    reference_profile: str = "adam",
) -> list[float] | None:
    del object_world_position
    del object_world_quaternion_wxyz
    hand_name = str(hand).strip().lower()
    profile = _normalize_reference_profile(reference_profile)
    if hand_name == "right" and profile != "g1":
        flat_center_quat = _canonical_flat_right_center_quaternion_from_pregrasp(
            grasp_world_position,
            pregrasp_world_position,
        )
        if flat_center_quat is not None:
            authored_rotation = (
                quat_wxyz_to_matrix(flat_center_quat)
                @ _authored_grasp_to_center_rot(hand_name).T
            )
            return matrix_to_quat_wxyz(authored_rotation)
    return (
        quat_normalize_wxyz(metadata_world_quaternion_wxyz)
        if metadata_world_quaternion_wxyz is not None
        else None
    )


def _canonical_flat_right_center_quaternion_from_pregrasp(
    grasp_world_position: list[float] | tuple[float, ...] | np.ndarray,
    pregrasp_world_position: list[float] | tuple[float, ...] | np.ndarray | None,
) -> list[float] | None:
    """Return the default flat Adam right-gripper center orientation.

    Center +X points toward the right wide jaw/outward side, center +Z points
    down, and center -Y follows the horizontal insertion direction.
    """

    if pregrasp_world_position is None:
        return None
    grasp = np.asarray(grasp_world_position, dtype=np.float64).reshape(-1)
    pregrasp = np.asarray(pregrasp_world_position, dtype=np.float64).reshape(-1)
    if grasp.shape[0] < 3 or pregrasp.shape[0] < 3:
        return None
    approach = grasp[:3] - pregrasp[:3]
    approach[2] = 0.0
    approach_norm = float(np.linalg.norm(approach))
    if approach_norm < 1e-8:
        return None
    approach = approach / approach_norm
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    center_x = np.cross(approach, up)
    center_x_norm = float(np.linalg.norm(center_x))
    if center_x_norm < 1e-8:
        return None
    center_x = center_x / center_x_norm
    center_z = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    center_y = np.cross(center_z, center_x)
    center_y_norm = float(np.linalg.norm(center_y))
    if center_y_norm < 1e-8:
        return None
    center_y = center_y / center_y_norm
    center_rotation = np.column_stack([center_x, center_y, center_z])
    if float(np.linalg.det(center_rotation)) < 0.0:
        center_y = -center_y
        center_rotation = np.column_stack([center_x, center_y, center_z])
    return matrix_to_quat_wxyz(center_rotation)


def _derive_pregrasp_from_grasp_pose(
    grasp_world_position: list[float] | tuple[float, ...] | np.ndarray,
    resolved_world_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray | None,
    *,
    metadata_world_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray | None,
    authored_pregrasp_world_position: list[float] | tuple[float, ...] | np.ndarray | None,
    backoff_m: float = DEFAULT_DERIVED_PREGRASP_BACKOFF_M,
    lift_m: float = DEFAULT_DERIVED_PREGRASP_LIFT_M,
) -> list[float] | None:
    if resolved_world_quaternion_wxyz is None or (backoff_m <= 1e-8 and lift_m <= 1e-8):
        if authored_pregrasp_world_position is None:
            return None
        return [float(v) for v in authored_pregrasp_world_position]

    grasp_axis_local_index = 2
    opening_axis_local_index = RIGHT_GRIPPER_EE_OPENING_AXIS_LOCAL_INDEX_DEFAULT
    approach_axis_local_index = ({0, 1, 2} - {grasp_axis_local_index, opening_axis_local_index}).pop()
    rotation = np.asarray(quat_wxyz_to_matrix(resolved_world_quaternion_wxyz), dtype=np.float64)
    approach_axis_world = _normalize_vec3(rotation[:, approach_axis_local_index])
    if authored_pregrasp_world_position is not None and approach_axis_world is not None:
        authored_delta = _normalize_vec3(
            [
                float(grasp_world_position[0]) - float(authored_pregrasp_world_position[0]),
                float(grasp_world_position[1]) - float(authored_pregrasp_world_position[1]),
                float(grasp_world_position[2]) - float(authored_pregrasp_world_position[2]),
            ]
        )
        if authored_delta is not None and _dot3(approach_axis_world, authored_delta) < 0.0:
            approach_axis_world = [-float(v) for v in approach_axis_world]
    if approach_axis_world is None:
        if authored_pregrasp_world_position is None:
            return None
        return [float(v) for v in authored_pregrasp_world_position]
    return [
        float(grasp_world_position[0] - backoff_m * approach_axis_world[0]),
        float(grasp_world_position[1] - backoff_m * approach_axis_world[1]),
        float(grasp_world_position[2] - backoff_m * approach_axis_world[2] + lift_m),
    ]


def resolve_grasp_pose_default(
    target_object: dict[str, Any],
    object_pos: list[float] | tuple[float, ...] | np.ndarray,
    object_quat_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hand: str = "right",
    reference_profile: str = "adam",
) -> dict[str, Any] | None:
    grasp_pose = target_object.get("grasp_pose")
    if not grasp_pose:
        return None

    frame = str(grasp_pose.get("frame", "object")).lower()
    grasp_position = grasp_pose.get("grasp_position")
    if grasp_position is None:
        grasp_position = grasp_pose.get("position")
    if grasp_position is None:
        raise ValueError("grasp_pose is missing grasp_position/position")
    grasp_position = [float(v) for v in grasp_position]
    profile = _normalize_reference_profile(reference_profile)
    g1_mid_grasp_z = _object_local_mid_grasp_z(target_object) if profile == "g1" else None
    if g1_mid_grasp_z is not None and frame == "object" and len(grasp_position) >= 3:
        grasp_position[2] = float(g1_mid_grasp_z)
    if frame == "object":
        world_grasp_position = transform_point_wxyz(object_pos, object_quat_wxyz, grasp_position)
    elif frame == "world":
        world_grasp_position = grasp_position
        if g1_mid_grasp_z is not None:
            world_grasp_position[2] = float(transform_point_wxyz(object_pos, object_quat_wxyz, [0.0, 0.0, g1_mid_grasp_z])[2])
    else:
        raise ValueError(f"Unsupported grasp_pose frame {frame!r}; expected 'object' or 'world'")

    pregrasp_position = grasp_pose.get("pregrasp_position")
    if pregrasp_position is None:
        pregrasp_position = grasp_pose.get("approach_position")
    approach_vector = grasp_pose.get("approach_vector")
    authored_world_pregrasp = None
    if pregrasp_position is not None:
        pregrasp_position = [float(v) for v in pregrasp_position]
        if g1_mid_grasp_z is not None and frame == "object" and len(pregrasp_position) >= 3:
            pregrasp_position[2] = float(g1_mid_grasp_z)
        if frame == "object":
            authored_world_pregrasp = transform_point_wxyz(object_pos, object_quat_wxyz, pregrasp_position)
        else:
            authored_world_pregrasp = pregrasp_position
            if g1_mid_grasp_z is not None:
                authored_world_pregrasp[2] = float(world_grasp_position[2])
    elif approach_vector is not None:
        approach_vector = [float(v) for v in approach_vector]
        if frame == "object":
            rotated = rotate_vector_wxyz(object_quat_wxyz, approach_vector)
        else:
            rotated = approach_vector
        authored_world_pregrasp = [
            float(world_grasp_position[0] + rotated[0]),
            float(world_grasp_position[1] + rotated[1]),
            float(world_grasp_position[2] + rotated[2]),
        ]

    metadata_world_quaternion = None
    if grasp_pose.get("quaternion"):
        grasp_quaternion = [float(v) for v in grasp_pose["quaternion"]]
        if frame == "object":
            metadata_world_quaternion = transform_quaternion_wxyz(object_quat_wxyz, grasp_quaternion)
        else:
            metadata_world_quaternion = quat_normalize_wxyz(grasp_quaternion)

    world_quaternion = _resolve_reasonable_grasp_quaternion(
        world_grasp_position,
        pregrasp_world_position=authored_world_pregrasp,
        object_world_position=object_pos,
        object_world_quaternion_wxyz=object_quat_wxyz,
        metadata_world_quaternion_wxyz=metadata_world_quaternion,
        hand=hand,
        reference_profile=reference_profile,
    )
    world_pregrasp = _derive_pregrasp_from_grasp_pose(
        world_grasp_position,
        world_quaternion,
        metadata_world_quaternion_wxyz=metadata_world_quaternion,
        authored_pregrasp_world_position=authored_world_pregrasp,
    )
    world_gripper_center_quaternion = (
        authored_grasp_quaternion_to_gripper_center_quaternion_wxyz(world_quaternion, hand=hand)
        if world_quaternion is not None
        else None
    )
    world_gripper_ee_quaternion = (
        gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
            world_gripper_center_quaternion,
            hand=hand,
            reference_profile=reference_profile,
        )
        if world_gripper_center_quaternion is not None
        else None
    )
    applied_g1_palm_offset_m = 0.0
    applied_g1_palm_axis_world = None
    applied_g1_center_local_target_offset_m = [0.0, 0.0, 0.0]
    applied_g1_center_target_offset_world = [0.0, 0.0, 0.0]
    if profile == "g1" and world_gripper_center_quaternion is not None:
        applied_g1_palm_offset_m = float(G1_GRIPPER_CENTER_PALM_OFFSET_M)
        if abs(applied_g1_palm_offset_m) > 1e-8:
            palm_axis = None
            if world_pregrasp is not None:
                approach_axis = (
                    np.asarray(world_grasp_position, dtype=np.float64).reshape(-1)[:3]
                    - np.asarray(world_pregrasp, dtype=np.float64).reshape(-1)[:3]
                )
                approach_axis[2] = 0.0
                approach_norm = float(np.linalg.norm(approach_axis))
                if approach_norm > 1e-8 and np.isfinite(approach_axis).all():
                    palm_axis = -approach_axis / approach_norm
            if palm_axis is None:
                center_rot = quat_wxyz_to_matrix(world_gripper_center_quaternion)
                # G1 virtual center local +Z is finger-forward, so palm direction is -Z.
                palm_axis = -np.asarray(center_rot[:, 2], dtype=np.float64)
                palm_axis[2] = 0.0
            palm_norm = float(np.linalg.norm(palm_axis))
            if palm_norm > 1e-8 and np.isfinite(palm_axis).all():
                palm_axis = palm_axis / palm_norm
                world_grasp_np = np.asarray(world_grasp_position, dtype=np.float64).reshape(-1)[:3]
                world_grasp_position = (
                    world_grasp_np + applied_g1_palm_offset_m * palm_axis
                ).astype(np.float64).tolist()
                if world_pregrasp is not None:
                    world_pregrasp_np = np.asarray(world_pregrasp, dtype=np.float64).reshape(-1)[:3]
                    world_pregrasp = (
                        world_pregrasp_np + applied_g1_palm_offset_m * palm_axis
                    ).astype(np.float64).tolist()
                applied_g1_palm_axis_world = palm_axis.astype(np.float64).tolist()
            else:
                applied_g1_palm_offset_m = 0.0
        side = str(hand).strip().lower()
        center_local_offset = np.asarray(
            G1_LEFT_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M
            if side.startswith("left")
            else G1_RIGHT_GRIPPER_CENTER_LOCAL_TARGET_OFFSET_M,
            dtype=np.float64,
        )
        if float(np.linalg.norm(center_local_offset)) > 1e-8:
            center_rotation = quat_wxyz_to_matrix(world_gripper_center_quaternion)
            center_world_offset = center_rotation @ center_local_offset
            world_grasp_position = (
                np.asarray(world_grasp_position, dtype=np.float64).reshape(-1)[:3]
                + center_world_offset
            ).astype(np.float64).tolist()
            if world_pregrasp is not None:
                world_pregrasp = (
                    np.asarray(world_pregrasp, dtype=np.float64).reshape(-1)[:3]
                    + center_world_offset
                ).astype(np.float64).tolist()
            applied_g1_center_local_target_offset_m = center_local_offset.astype(float).tolist()
            applied_g1_center_target_offset_world = center_world_offset.astype(float).tolist()

    return {
        "world_grasp_position": world_grasp_position,
        "world_pregrasp_position": world_pregrasp,
        "world_quaternion_wxyz": world_quaternion,
        "world_gripper_center_quaternion_wxyz": world_gripper_center_quaternion,
        "world_gripper_ee_quaternion_wxyz": world_gripper_ee_quaternion,
        "g1_gripper_center_palm_offset_m": applied_g1_palm_offset_m,
        "g1_gripper_center_palm_axis_world": applied_g1_palm_axis_world,
        "g1_gripper_center_local_target_offset_m": applied_g1_center_local_target_offset_m,
        "g1_gripper_center_target_offset_world": applied_g1_center_target_offset_world,
        "source_grasp_id": grasp_pose.get("source_grasp_id"),
    }


def rotation_source_quaternion(
    target_quat_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    source: str,
) -> list[float]:
    normalized = quat_normalize_wxyz(target_quat_wxyz)
    source = str(source).lower()
    if source in {"target", "identity"}:
        return normalized
    if source in {"target_conjugate", "conjugate"}:
        return quat_conjugate_wxyz(normalized)
    if source in {"world", "none"}:
        return [1.0, 0.0, 0.0, 0.0]
    raise ValueError(f"Unsupported quaternion source {source!r}")


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def phase_blend_weight(phase: float, start: float, end: float, blend_phase: float) -> float:
    phase = float(phase)
    start = float(start)
    end = float(end)
    if end <= start:
        return 0.0
    if phase < start or phase > end:
        return 0.0
    if blend_phase <= 1e-8:
        return 1.0
    in_weight = clamp01((phase - start) / blend_phase)
    out_weight = clamp01((end - phase) / blend_phase)
    return min(in_weight, out_weight, 1.0)


def yaw_from_quat_wxyz(quat: list[float] | tuple[float, ...] | np.ndarray) -> float:
    w, x, y, z = [float(v) for v in quat]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)
