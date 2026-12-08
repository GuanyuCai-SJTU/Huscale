"""Shared imports, types, constants, and pure helpers for URCIRobot.

This module is intentionally dependency-only: component mixins may import it,
while it never imports the facade or a mixin.
"""

from typing import Dict, List, Tuple, Callable, Optional, Any, Union, TypeVar
import copy
import numpy as np
from omegaconf import OmegaConf, DictConfig, ListConfig
from loguru import logger
import joblib
import mujoco
from humanoidverse.utils.history_handler import HistoryHandler
from humanoidverse.deploy.actuator_profile import (
    resolve_actuator_profile,
    resolve_control_gains_from_config,
)
from humanoidverse.utils.helpers import parse_observation, np2torch, torch2np
from humanoidverse.utils.motion_lib.motion_lib_robot_ztj import MotionLibRobotZTJ as MotionLibRobot
from humanoidverse.utils.lpf import ActionFilterButterTorch
from humanoidverse.deploy_gripper.bottle_grasp_profile import (
    staged_gripper_close_alpha,
    staged_gripper_joint_close_alphas,
)

import time
import torch
import os
import json
import subprocess
import threading
import random
import sys
import re
import hashlib
from pathlib import Path
from scipy.spatial.transform import Rotation as sRot
# from description.robots.dtype import RobotExitException
from isaac_utils.rotations import (
    calc_heading_quat_inv,
    my_quat_rotate,
    calc_yaw_heading_quat_inv,
    quat_mul,
    quat_conjugate,
    slerp,
)
from humanoidverse.deploy_gripper.reference_overrides import (
    G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    clamp01,
    gripper_center_pose_to_gripper_ee_pose_wxyz,
    gripper_center_quaternion_to_gripper_ee_quaternion_wxyz,
    gripper_center_pose_to_wrist_pose_wxyz,
    gripper_center_quaternion_to_wrist_quaternion_wxyz,
    gripper_ee_pose_to_gripper_center_pose_wxyz,
    matrix_to_quat_wxyz,
    phase_blend_weight,
    quat_normalize_wxyz,
    quat_conjugate_wxyz,
    quat_wxyz_to_matrix,
    rotate_vector_wxyz,
    resolve_target_world_quaternion_wxyz,
    rotation_source_quaternion,
    transform_point_wxyz,
    transform_quaternion_wxyz,
)
from humanoidverse.deploy_gripper.roundtrip_grasp_geometry import (
    fallen_bottle_topdown_grasp_center_pose,
    left_robot_right_palm_authored_roll_grasp_center_quaternion_wxyz,
    left_robot_right_palm_grasp_center_quaternion_wxyz,
    opposite_side_grasp_center_position,
)
from humanoidverse.deploy_gripper.roundtrip_motion import (
    build_terminal_hold_motion_seed,
    build_live_state_motion_seed,
    load_locked_carry_pose_dof_targets,
    lock_motion_prefix_carry_pose,
    prepend_static_motion_hold,
    retime_motion_prefix,
    smooth_motion_root_start_seam,
    truncate_motion_at_frame,
    wrap_to_pi_float,
)
from humanoidverse.deploy_gripper.roundtrip_task_geometry import (
    exact_table_normal_facing_yaw_rad,
    map_root_pose_between_tables,
    metadata_with_robot_on_opposite_table_side,
    object_center_supported_by_table,
    open_container_drop_candidates,
    planned_auto_route_terminal_root_pose,
    project_root_xy_outside_inflated_tables,
    select_roundtrip_return_place_position,
    seed_roundtrip_return_place_ik_from_near_table_side,
    table_facing_yaw_rad,
    transport_gripper_pose_for_object_target,
    upright_tabletop_place_candidates,
    upright_error_deg_from_quaternion_wxyz,
)

# Component modules live one directory deeper than the legacy facade. Runtime
# subprocesses and asset resolvers must use this stable repository root instead
# of deriving it from each mixin's ``__file__``.
REPO_ROOT = Path(__file__).resolve().parents[3]

# 全局变量：是否从motion_lib读取初始姿态
USE_MOTION_LIB_INIT = True

URCIRobotType = TypeVar('URCIRobotType', bound='URCIRobot')
ObsCfg = Union[DictConfig, Callable[[URCIRobotType],np.ndarray]]
URCIPolicyObs = Tuple[ObsCfg, Callable]

CfgType = Union[OmegaConf, ListConfig, DictConfig]


def _resolve_numeric_config_array(
    value: Any,
    count: int,
    *,
    default: float | np.ndarray,
    field_name: str,
) -> np.ndarray:
    if count <= 0:
        return np.zeros(0, dtype=np.float64)
    if value is None:
        base = np.asarray(default, dtype=np.float64)
        if base.ndim == 0:
            return np.full(count, float(base), dtype=np.float64)
        if base.shape == (count,):
            return base.astype(np.float64, copy=True)
        raise ValueError(f"{field_name} default shape {base.shape} does not match expected {(count,)}")
    if isinstance(value, (int, float)):
        return np.full(count, float(value), dtype=np.float64)
    if isinstance(value, str):
        return np.full(count, float(value), dtype=np.float64)
    arr = np.asarray(list(value), dtype=np.float64)
    if arr.size == 1:
        return np.full(count, float(arr.item()), dtype=np.float64)
    if arr.shape != (count,):
        raise ValueError(f"{field_name} expects {count} values, got shape {arr.shape}")
    return arr.astype(np.float64, copy=True)


def _keypoint_target_point_role(keypoint_name: str) -> str:
    keypoint = str(keypoint_name).strip().lower()
    if keypoint in {"right_hand", "right_gripper_ee", "left_hand", "left_gripper_ee"}:
        return "ee"
    if keypoint in {"right_wrist_yaw_link", "left_wrist_yaw_link"}:
        return "wrist"
    return "center"


CHEST_WAIT_ARM_POSE = {
    "shoulderPitch_Left": -0.22,
    "shoulderRoll_Left": 0.50,
    "shoulderYaw_Left": -0.18,
    "elbow_Left": -1.00,
    "wristYaw_Left": 0.05,
    "wristPitch_Left": 0.18,
    "wristRoll_Left": 0.0,
    "shoulderPitch_Right": -0.22,
    "shoulderRoll_Right": -0.50,
    "shoulderYaw_Right": 0.18,
    "elbow_Right": -1.00,
    "wristYaw_Right": -0.05,
    "wristPitch_Right": 0.18,
    "wristRoll_Right": 0.0,
}


def quat_xyzw_to_wxyz(quat_xyzw: np.ndarray | list[float] | tuple[float, ...]) -> list[float]:
    x, y, z, w = [float(v) for v in quat_xyzw]
    return [w, x, y, z]


def quat_wxyz_to_xyzw(quat_wxyz: np.ndarray | list[float] | tuple[float, ...]) -> list[float]:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return [x, y, z, w]


def quat_slerp_wxyz(
    quat_start_wxyz: np.ndarray | list[float] | tuple[float, ...],
    quat_end_wxyz: np.ndarray | list[float] | tuple[float, ...],
    alpha: float,
) -> list[float]:
    alpha = clamp01(alpha)
    start = torch.tensor([quat_wxyz_to_xyzw(quat_start_wxyz)], dtype=torch.float32)
    end = torch.tensor([quat_wxyz_to_xyzw(quat_end_wxyz)], dtype=torch.float32)
    blend = torch.tensor([[alpha]], dtype=torch.float32)
    result_xyzw = slerp(start, end, blend)[0].detach().cpu().numpy().tolist()
    return quat_normalize_wxyz(quat_xyzw_to_wxyz(result_xyzw))


def quintic_reference_alpha(value: float) -> float:
    """C2 time parameter for every runtime reference phase transition."""

    alpha = clamp01(float(value))
    return alpha**3 * (alpha * (alpha * 6.0 - 15.0) + 10.0)


def config_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return bool(value)


def config_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "null", "none"}:
        return None
    return int(value)


def config_optional_path(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "null", "none"}:
        return None
    return text


def config_waypoints_scene_xy(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    if isinstance(value, ListConfig):
        value = OmegaConf.to_container(value, resolve=True)
    elif isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "null", "none"}:
            return None
        value = json.loads(text)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Expected root waypoints as a list, got {type(value).__name__}")

    if value and all(not isinstance(item, (list, tuple, ListConfig)) for item in value):
        if len(value) % 2 != 0:
            raise ValueError("Flat root waypoint list must contain x/y pairs")
        value = [[value[idx], value[idx + 1]] for idx in range(0, len(value), 2)]

    waypoints: list[list[float]] = []
    for waypoint in value:
        if isinstance(waypoint, ListConfig):
            waypoint = OmegaConf.to_container(waypoint, resolve=True)
        if not isinstance(waypoint, (list, tuple)) or len(waypoint) < 2:
            raise ValueError(f"Invalid root waypoint entry: {waypoint!r}")
        waypoints.append([float(waypoint[0]), float(waypoint[1])])
    return waypoints


def config_optional_str_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, ListConfig):
        value = OmegaConf.to_container(value, resolve=True)
    elif isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "null", "none"}:
            return None
        value = json.loads(text)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Expected a string list, got {type(value).__name__}")
    return [str(item) for item in value]


def config_optional_int_list(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, ListConfig):
        value = OmegaConf.to_container(value, resolve=True)
    elif isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "null", "none"}:
            return None
        value = json.loads(text)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Expected an int list, got {type(value).__name__}")
    return [int(item) for item in value]


def config_vec3(value: Any, default: list[float] | tuple[float, float, float]) -> list[float]:
    if value is None:
        value = default
    if isinstance(value, ListConfig):
        value = OmegaConf.to_container(value, resolve=True)
    elif isinstance(value, str):
        value = json.loads(value.strip())
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"Expected a 3-vector, got {value!r}")
    result = [float(item) for item in value]
    if not np.isfinite(np.asarray(result, dtype=np.float64)).all():
        raise ValueError(f"Expected a finite 3-vector, got {value!r}")
    return result


def resolve_target_world_position(
    target: dict[str, Any],
    *,
    position_source: str = "grasp",
    point_role: str = "center",
) -> np.ndarray | None:
    source = str(position_source).strip().lower()
    role = str(point_role).strip().lower()
    if source == "approach":
        prefixes = ("approach", "pregrasp")
    else:
        prefixes = ("grasp",)
    role_suffixes = {
        "center": ("center_world_position", "world_position"),
        "ee": ("ee_world_position",),
        "wrist": ("wrist_world_position",),
        "tracking": ("tracking_world_position",),
    }
    suffixes = role_suffixes.get(role, role_suffixes["center"])
    for prefix in prefixes:
        for suffix in suffixes:
            value = target.get(f"{prefix}_{suffix}")
            if value is None:
                continue
            position = np.asarray(value, dtype=np.float64)
            if position.shape == (3,) and np.all(np.isfinite(position)):
                return position
    return None
