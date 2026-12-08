#!/usr/bin/env python3
"""Solve a robot-reachable root pose and grasp posture for a scene grasp target."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from humanoidverse.deploy_gripper.grasp_pose_config import (
    LEFT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT,
    LEFT_GRIPPER_CENTER_SITE_NAME,
    LEFT_GRIPPER_EE_SITE_NAME,
    RIGHT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT,
    RIGHT_GRIPPER_CENTER_SITE_NAME,
    RIGHT_GRIPPER_EE_SITE_NAME,
)
from humanoidverse.deploy_gripper.reference_overrides import (
    G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL,
    G1_LEFT_GRIPPER_EE_FROM_WRIST_LOCAL,
    G1_RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL,
    G1_RIGHT_GRIPPER_EE_FROM_WRIST_LOCAL,
    gripper_center_pose_to_gripper_ee_pose_wxyz,
    quat_normalize_wxyz,
    resolve_grasp_pose_default,
)


ROBOT_BASE_CFG_PATH = REPO_ROOT / "humanoidverse/config/robot/g1/g1_29dof.yaml"
ROBOT_CFG_PATH = REPO_ROOT / "humanoidverse/config/robot/g1/g1_29dof_gripper.yaml"
ROBOT_XML_PATH = REPO_ROOT / "humanoidverse/asset_zoo/robots/unitree_g1/xmls/g1_with_hand.xml"
IK_XML_PATH = REPO_ROOT / "logs/grasp_ik/g1_with_hand_ik_site.xml"
AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT = np.asarray(
    RIGHT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT,
    dtype=np.float64,
)
LEFT_PARALLEL_JAW_SITE_NAME = "left_parallel_jaw"
RIGHT_PARALLEL_JAW_SITE_NAME = "right_parallel_jaw"
LEFT_WRIST_BODY_NAME = "left_wrist_yaw_link"
RIGHT_WRIST_BODY_NAME = "right_wrist_yaw_link"
LEFT_ARM_WORK_PRESET = {
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "waist_yaw_joint": -0.30,
    "left_shoulder_pitch_joint": 0.35,
    "left_shoulder_roll_joint": 0.35,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.10,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": -0.20,
    "left_wrist_yaw_joint": 0.0,
}
RIGHT_ARM_WORK_PRESET = {
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "waist_yaw_joint": 0.30,
    "right_shoulder_pitch_joint": 0.35,
    "right_shoulder_roll_joint": -0.35,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.10,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": -0.20,
    "right_wrist_yaw_joint": 0.0,
}

CONTROLLED_IK_JOINTS = (
    "waist_roll_joint",
    "waist_pitch_joint",
    "waist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
LEFT_CONTROLLED_IK_JOINTS = (
    "waist_roll_joint",
    "waist_pitch_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

VLA_PICKER_DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

VLA_PICKER_DOF_INDEX = {name: idx for idx, name in enumerate(VLA_PICKER_DOF_NAMES)}
CONTROLLED_IK_DOF_INDICES = tuple(VLA_PICKER_DOF_INDEX[name] for name in CONTROLLED_IK_JOINTS)


def _normalize_gripper_side(gripper_side: str) -> str:
    side = str(gripper_side).strip().lower()
    if side not in {"left", "right"}:
        raise ValueError(f"Unsupported gripper_side={gripper_side!r}; expected 'left' or 'right'")
    return side


def _side_ik_config(gripper_side: str) -> dict[str, Any]:
    side = _normalize_gripper_side(gripper_side)
    if side == "left":
        return {
            "side": side,
            "wrist_body_name": LEFT_WRIST_BODY_NAME,
            "ee_site_name": LEFT_GRIPPER_EE_SITE_NAME,
            "center_site_name": LEFT_GRIPPER_CENTER_SITE_NAME,
            "parallel_site_name": LEFT_PARALLEL_JAW_SITE_NAME,
            "ee_position": G1_LEFT_GRIPPER_EE_FROM_WRIST_LOCAL,
            "center_position": G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL,
            "center_quaternion": G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
            "authored_to_center_rotation": LEFT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT,
            "controlled_joints": LEFT_CONTROLLED_IK_JOINTS,
            "work_preset": LEFT_ARM_WORK_PRESET,
        }
    return {
        "side": side,
        "wrist_body_name": RIGHT_WRIST_BODY_NAME,
        "ee_site_name": RIGHT_GRIPPER_EE_SITE_NAME,
        "center_site_name": RIGHT_GRIPPER_CENTER_SITE_NAME,
        "parallel_site_name": RIGHT_PARALLEL_JAW_SITE_NAME,
        "ee_position": G1_RIGHT_GRIPPER_EE_FROM_WRIST_LOCAL,
        "center_position": G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL,
        "center_quaternion": G1_RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
        "authored_to_center_rotation": RIGHT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT,
        "controlled_joints": CONTROLLED_IK_JOINTS,
        "work_preset": RIGHT_ARM_WORK_PRESET,
    }


def _quat_wxyz_to_xyzw(quat: list[float] | tuple[float, ...] | np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def _quat_xyzw_to_wxyz(quat: list[float] | tuple[float, ...] | np.ndarray) -> list[float]:
    q = np.asarray(quat, dtype=np.float64)
    return quat_normalize_wxyz([float(q[3]), float(q[0]), float(q[1]), float(q[2])])


def _yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    quat_xyzw = R.from_euler("z", float(yaw)).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)


def _matrix_to_quat_wxyz(matrix: np.ndarray) -> list[float]:
    quat_xyzw = R.from_matrix(np.asarray(matrix, dtype=np.float64)).as_quat()
    return quat_normalize_wxyz([float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])])


def _grasp_quat_to_gripper_center_frame_quat_wxyz(
    quat_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    *,
    gripper_side: str = "right",
) -> list[float]:
    """Convert authored grasp-frame quaternion to the calibrated grasp-center frame.

    The authored grasp quaternion uses:
      - local +X: jaw-opening axis
      - local +Y: finger vertical axis
      - local +Z: approach / finger-forward axis

    The calibrated grasp-center frame now follows the real robot gripper
    orientation at the pinch center:
      - local +X: finger vertical axis (upward)
      - local +Y: jaw axis, with the robot's native handedness
      - local +Z: approach / finger-forward axis

    That keeps the target frame visually aligned with the physical gripper
    instead of a synthetic 180-deg-flipped variant.
    """

    grasp_rot = R.from_quat(_quat_wxyz_to_xyzw(quat_wxyz)).as_matrix()
    side_cfg = _side_ik_config(gripper_side)
    authored_to_center = np.asarray(side_cfg["authored_to_center_rotation"], dtype=np.float64)
    return _matrix_to_quat_wxyz(grasp_rot @ authored_to_center)


def _grasp_quat_to_gripper_ee_site_quat_wxyz(quat_wxyz: list[float] | tuple[float, ...] | np.ndarray) -> list[float]:
    """Backward-compatible alias for older callers.

    The old name was kept because several debug/render utilities still import
    it, but the returned quaternion now follows the calibrated grasp-center
    frame rather than the legacy ee-site frame.
    """

    return _grasp_quat_to_gripper_center_frame_quat_wxyz(quat_wxyz)


def _gripper_center_from_op_base_local_default() -> np.ndarray:
    return np.asarray(G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL, dtype=np.float64)


def right_parallel_jaw_from_op_base_local_default() -> np.ndarray:
    return np.asarray(G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL, dtype=np.float64)


def right_parallel_jaw_from_op_base_local_quat_wxyz() -> list[float]:
    return parallel_jaw_from_wrist_local_quat_wxyz("right")


def parallel_jaw_from_wrist_local_quat_wxyz(gripper_side: str) -> list[float]:
    side_cfg = _side_ik_config(gripper_side)
    center_rot = R.from_quat(_quat_wxyz_to_xyzw(side_cfg["center_quaternion"])).as_matrix()
    authored_to_center = np.asarray(side_cfg["authored_to_center_rotation"], dtype=np.float64)
    parallel_jaw_rot = center_rot @ authored_to_center.T
    return _matrix_to_quat_wxyz(parallel_jaw_rot)


def _joint_limit_arrays(
    robot_cfg,
    joint_names: tuple[str, ...] | list[str],
    *,
    max_waist_roll_rad: float,
    max_waist_pitch_rad: float,
    max_waist_yaw_rad: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    limit_by_name = {
        name: (float(lo), float(hi))
        for name, lo, hi in zip(
            list(robot_cfg.dof_names),
            list(robot_cfg.dof_pos_lower_limit_list),
            list(robot_cfg.dof_pos_upper_limit_list),
            strict=True,
        )
    }
    lower: list[float] = []
    upper: list[float] = []
    for joint_name in joint_names:
        lo, hi = limit_by_name[joint_name]
        if joint_name == "waist_roll_joint":
            lo = max(lo, -abs(float(max_waist_roll_rad)))
            hi = min(hi, abs(float(max_waist_roll_rad)))
        elif joint_name == "waist_pitch_joint":
            lo = max(lo, -abs(float(max_waist_pitch_rad)))
            hi = min(hi, abs(float(max_waist_pitch_rad)))
        elif joint_name == "waist_yaw_joint" and max_waist_yaw_rad is not None:
            # Keep the CPU/SciPy contract identical to the CUDA implementation:
            # callers that bound torso yaw must not silently receive the full
            # mechanical range.  A missed bound here produced an untrackable
            # 0.74 rad Task19 placement reference despite requesting 0.30 rad.
            lo = max(lo, -abs(float(max_waist_yaw_rad)))
            hi = min(hi, abs(float(max_waist_yaw_rad)))
        lower.append(float(lo))
        upper.append(float(hi))
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


def _joint_qpos_indices(model: mujoco.MjModel, joint_names: tuple[str, ...] | list[str]) -> np.ndarray:
    indices: list[int] = []
    for joint_name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Unknown IK joint {joint_name!r}")
        indices.append(int(model.jnt_qposadr[joint_id]))
    return np.asarray(indices, dtype=np.int32)


def _controlled_nominal_from_work_preset(
    default_qpos: np.ndarray,
    joint_qpos_indices_np: np.ndarray,
    *,
    controlled_ik_joints: tuple[str, ...] = CONTROLLED_IK_JOINTS,
    work_preset: dict[str, float] = RIGHT_ARM_WORK_PRESET,
) -> np.ndarray:
    nominal = np.asarray([float(default_qpos[idx]) for idx in joint_qpos_indices_np], dtype=np.float64)
    for idx, joint_name in enumerate(controlled_ik_joints):
        if joint_name in work_preset:
            nominal[idx] = float(work_preset[joint_name])
    return nominal


def _preset_site_offset_from_root(
    model: mujoco.MjModel,
    default_qpos: np.ndarray,
    joint_qpos_indices_np: np.ndarray,
    controlled_values: np.ndarray,
    site_name: str,
    *,
    root_height: float,
) -> np.ndarray:
    probe = mujoco.MjData(model)
    probe.qpos[:] = default_qpos
    probe.qvel[:] = 0.0
    probe.qpos[0:3] = [0.0, 0.0, float(root_height)]
    probe.qpos[3:7] = _yaw_to_quat_wxyz(0.0)
    probe.qpos[joint_qpos_indices_np] = np.asarray(controlled_values, dtype=np.float64)
    mujoco.mj_forward(model, probe)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, str(site_name))
    if site_id < 0:
        raise ValueError(f"Missing site {site_name!r} while computing preset offset")
    return np.asarray(probe.site_xpos[site_id], dtype=np.float64) - np.array([0.0, 0.0, float(root_height)], dtype=np.float64)


def _preset_site_pose_from_root(
    model: mujoco.MjModel,
    default_qpos: np.ndarray,
    joint_qpos_indices_np: np.ndarray,
    controlled_values: np.ndarray,
    site_name: str,
    *,
    root_height: float,
) -> tuple[np.ndarray, np.ndarray]:
    probe = mujoco.MjData(model)
    probe.qpos[:] = default_qpos
    probe.qvel[:] = 0.0
    probe.qpos[0:3] = [0.0, 0.0, float(root_height)]
    probe.qpos[3:7] = _yaw_to_quat_wxyz(0.0)
    probe.qpos[joint_qpos_indices_np] = np.asarray(controlled_values, dtype=np.float64)
    mujoco.mj_forward(model, probe)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, str(site_name))
    if site_id < 0:
        raise ValueError(f"Missing site {site_name!r} while computing preset pose")
    offset = np.asarray(probe.site_xpos[site_id], dtype=np.float64) - np.array([0.0, 0.0, float(root_height)], dtype=np.float64)
    rot = np.asarray(probe.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
    return offset, rot


def _apply_named_dof_to_qpos(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    dof_names: tuple[str, ...] | list[str],
    dof: np.ndarray,
) -> None:
    dof = np.asarray(dof, dtype=np.float64)
    if dof.shape != (len(dof_names),):
        raise ValueError(f"Expected dof shape {(len(dof_names),)}, got {dof.shape}")
    for idx, joint_name in enumerate(dof_names):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Unknown joint {joint_name!r} while applying dof")
        qpos[int(model.jnt_qposadr[joint_id])] = float(dof[idx])


def _extract_named_dof_from_qpos(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    dof_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    values: list[float] = []
    for joint_name in dof_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Unknown joint {joint_name!r} while extracting dof")
        values.append(float(qpos[int(model.jnt_qposadr[joint_id])]))
    return np.asarray(values, dtype=np.float64)


def _scene_aligned_controlled_nominal(
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    default_qpos: np.ndarray,
    joint_qpos_indices_np: np.ndarray,
    joint_lower_np: np.ndarray,
    joint_upper_np: np.ndarray,
    site_id: int,
    root_position: np.ndarray,
    root_yaw_rad: float,
    target_pos: np.ndarray,
    target_quat_xyzw: np.ndarray,
    initial_controlled: np.ndarray,
    max_nfev: int,
) -> np.ndarray:
    """Build a scene-specific legal arm preset before root optimization.

    We first ask the arm/waist to roughly align with the target grasp
    orientation at the current root seed, while only softly encouraging the
    target position.  This produces a much better working posture prior to
    solving for the final root pose than using a static, hand-authored preset.
    """

    initial_controlled = np.asarray(initial_controlled, dtype=np.float64)

    def apply_variables(x: np.ndarray) -> None:
        data.qpos[:] = default_qpos
        data.qvel[:] = 0.0
        data.qpos[0:3] = root_position
        data.qpos[3:7] = _yaw_to_quat_wxyz(float(root_yaw_rad))
        data.qpos[joint_qpos_indices_np] = x
        mujoco.mj_forward(model, data)

    def residual(x: np.ndarray) -> np.ndarray:
        apply_variables(x)
        pos, quat_xyzw = _site_pose(model, data, site_id)
        pos_err = target_pos - pos
        rot_err = (R.from_quat(target_quat_xyzw) * R.from_quat(quat_xyzw).inv()).as_rotvec()
        joint_err = x - initial_controlled
        limit_margin_lo = x - joint_lower_np
        limit_margin_hi = joint_upper_np - x
        limit_err = np.concatenate(
            [
                np.maximum(0.0, 0.18 - limit_margin_lo),
                np.maximum(0.0, 0.18 - limit_margin_hi),
            ]
        )
        waist_tilt_err = np.array([float(x[0]), float(x[1])], dtype=np.float64)
        return np.concatenate(
            [
                1.8 * pos_err,
                2.0 * rot_err,
                0.18 * joint_err,
                1.2 * limit_err,
                1.0 * waist_tilt_err,
            ]
        )

    x0 = np.clip(initial_controlled, joint_lower_np + 1e-6, joint_upper_np - 1e-6)
    result = least_squares(
        residual,
        x0,
        bounds=(joint_lower_np, joint_upper_np),
        max_nfev=max(80, int(max_nfev)),
        xtol=1e-5,
        ftol=1e-5,
    )
    return np.asarray(result.x, dtype=np.float64)


def _apply_full_dof_to_qpos(qpos: np.ndarray, dof: np.ndarray) -> None:
    dof = np.asarray(dof, dtype=np.float64)
    if dof.shape != (len(VLA_PICKER_DOF_NAMES),):
        raise ValueError(f"Expected dof shape {(len(VLA_PICKER_DOF_NAMES),)}, got {dof.shape}")
    # Kept only for compatibility with older callers that already hold a qpos
    # array from the matching model layout.
    qpos[7 : 7 + len(VLA_PICKER_DOF_NAMES)] = dof


def refine_grasp_ik_at_fixed_root(
    *,
    root_position: list[float] | tuple[float, ...] | np.ndarray,
    root_yaw_rad: float,
    root_quaternion_xyzw: list[float] | tuple[float, ...] | np.ndarray | None = None,
    base_dof: list[float] | tuple[float, ...] | np.ndarray,
    target_site_position: list[float] | tuple[float, ...] | np.ndarray | None = None,
    target_gripper_ee_position: list[float] | tuple[float, ...] | np.ndarray | None = None,
    target_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray,
    target_site_name: str = RIGHT_GRIPPER_CENTER_SITE_NAME,
    gripper_side: str = "right",
    max_waist_roll_rad: float = 0.16,
    max_waist_pitch_rad: float = 0.45,
    max_waist_yaw_rad: float | None = None,
    joint_regularization: float = 0.12,
    limit_avoidance_weight: float = 1.10,
    limit_margin_threshold_rad: float = 0.16,
    waist_tilt_weight: float = 0.85,
    position_weight: float = 7.0,
    rotation_weight: float = 0.85,
    max_nfev: int = 220,
    ik_mjcf_path: str | Path | None = None,
    lock_waist_to_base: bool = False,
    lock_wrist_to_base: bool = False,
) -> dict[str, Any]:
    """Refine only the grasping arm/waist at a fixed root pose.

    This is used after Kimodo generation, where the current motion end already
    carries a natural full-body posture.  We keep all non-controlled joints at
    that posture and only solve the selected arm + waist, which preserves the
    natural opposite-arm/chest configuration much better than reusing the robot's
    default initialization pose.
    """

    fixed_root_backend = str(
        os.environ.get("G1_FIXED_ROOT_IK_BACKEND", "scipy")
    ).strip().lower()
    if fixed_root_backend in {"torch-cuda", "torch_cuda", "cuda", "gpu"}:
        from humanoidverse.deploy_gripper.gpu_fixed_root_ik_client import (
            refine_grasp_ik_at_fixed_root_cuda_subprocess,
        )

        return refine_grasp_ik_at_fixed_root_cuda_subprocess(
            root_position=root_position,
            root_yaw_rad=root_yaw_rad,
            root_quaternion_xyzw=root_quaternion_xyzw,
            base_dof=base_dof,
            target_site_position=target_site_position,
            target_gripper_ee_position=target_gripper_ee_position,
            target_quaternion_wxyz=target_quaternion_wxyz,
            target_site_name=target_site_name,
            gripper_side=gripper_side,
            max_waist_roll_rad=max_waist_roll_rad,
            max_waist_pitch_rad=max_waist_pitch_rad,
            max_waist_yaw_rad=max_waist_yaw_rad,
            joint_regularization=joint_regularization,
            limit_avoidance_weight=limit_avoidance_weight,
            limit_margin_threshold_rad=limit_margin_threshold_rad,
            waist_tilt_weight=waist_tilt_weight,
            position_weight=position_weight,
            rotation_weight=rotation_weight,
            max_nfev=max_nfev,
            ik_mjcf_path=ik_mjcf_path,
            lock_waist_to_base=lock_waist_to_base,
            lock_wrist_to_base=lock_wrist_to_base,
        )
    if fixed_root_backend not in {"scipy", "cpu"}:
        raise ValueError(
            "Unsupported G1_FIXED_ROOT_IK_BACKEND="
            f"{fixed_root_backend!r}; expected 'scipy' or 'torch-cuda'"
        )

    side_cfg = _side_ik_config(gripper_side)
    controlled_ik_joints = tuple(side_cfg["controlled_joints"])
    if lock_waist_to_base:
        controlled_ik_joints = tuple(
            name for name in controlled_ik_joints if not name.startswith("waist_")
        )
    if lock_wrist_to_base:
        controlled_ik_joints = tuple(
            name for name in controlled_ik_joints if "_wrist_" not in name
        )
    controlled_ik_dof_indices = tuple(VLA_PICKER_DOF_INDEX[name] for name in controlled_ik_joints)
    robot_cfg = _load_robot_cfg()
    ik_xml = (
        Path(ik_mjcf_path).expanduser().resolve()
        if ik_mjcf_path is not None
        else _ensure_ik_site_xml()
    )
    if not ik_xml.is_file():
        raise FileNotFoundError(f"IK MJCF does not exist: {ik_xml}")
    model = mujoco.MjModel.from_xml_path(str(ik_xml))
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, str(target_site_name))
    if site_id < 0:
        raise ValueError(f"Missing site {target_site_name!r} in {ik_xml}")

    base_dof_np = np.asarray(base_dof, dtype=np.float64)
    if base_dof_np.shape != (len(VLA_PICKER_DOF_NAMES),):
        raise ValueError(f"Expected base_dof shape {(len(VLA_PICKER_DOF_NAMES),)}, got {base_dof_np.shape}")

    default_qpos = _build_default_qpos(model, robot_cfg)
    joint_qpos_indices_np = _joint_qpos_indices(model, controlled_ik_joints)
    joint_lower_np, joint_upper_np = _joint_limit_arrays(
        robot_cfg,
        controlled_ik_joints,
        max_waist_roll_rad=max_waist_roll_rad,
        max_waist_pitch_rad=max_waist_pitch_rad,
        max_waist_yaw_rad=max_waist_yaw_rad,
    )
    root_position_np = np.asarray(root_position, dtype=np.float64)
    if root_quaternion_xyzw is None:
        root_quaternion_wxyz_np = _yaw_to_quat_wxyz(float(root_yaw_rad))
    else:
        root_quaternion_xyzw_np = np.asarray(
            root_quaternion_xyzw, dtype=np.float64
        )
        if root_quaternion_xyzw_np.shape != (4,):
            raise ValueError(
                "root_quaternion_xyzw must be an XYZW quaternion, got "
                f"{root_quaternion_xyzw_np.shape}"
            )
        root_quaternion_norm = float(np.linalg.norm(root_quaternion_xyzw_np))
        if root_quaternion_norm < 1e-12:
            raise ValueError("root_quaternion_xyzw cannot be zero")
        root_quaternion_xyzw_np /= root_quaternion_norm
        root_quaternion_wxyz_np = root_quaternion_xyzw_np[[3, 0, 1, 2]]
    if target_site_position is None:
        if target_gripper_ee_position is None:
            raise ValueError("refine_grasp_ik_at_fixed_root requires target_site_position")
        target_site_position = target_gripper_ee_position
    target_pos = np.asarray(target_site_position, dtype=np.float64)
    target_quat_xyzw = _quat_wxyz_to_xyzw(target_quaternion_wxyz)
    nominal_controlled_np = base_dof_np[list(controlled_ik_dof_indices)].copy()

    def apply_variables(x: np.ndarray) -> None:
        data.qpos[:] = default_qpos
        data.qvel[:] = 0.0
        data.qpos[0:3] = root_position_np
        data.qpos[3:7] = root_quaternion_wxyz_np
        _apply_named_dof_to_qpos(model, data.qpos, VLA_PICKER_DOF_NAMES, base_dof_np)
        data.qpos[joint_qpos_indices_np] = x
        mujoco.mj_forward(model, data)

    def residual(x: np.ndarray) -> np.ndarray:
        apply_variables(x)
        pos, quat_xyzw = _site_pose(model, data, site_id)
        pos_err = target_pos - pos
        rot_err = (R.from_quat(target_quat_xyzw) * R.from_quat(quat_xyzw).inv()).as_rotvec()
        joint_err = x - nominal_controlled_np
        limit_margin_lo = x - joint_lower_np
        limit_margin_hi = joint_upper_np - x
        limit_err = np.concatenate(
            [
                np.maximum(0.0, limit_margin_threshold_rad - limit_margin_lo),
                np.maximum(0.0, limit_margin_threshold_rad - limit_margin_hi),
            ]
        )
        waist_values = {
            name: x[idx]
            for idx, name in enumerate(controlled_ik_joints)
            if name in {"waist_roll_joint", "waist_pitch_joint"}
        }
        waist_tilt_err = np.array(
            [
                float(waist_values.get("waist_roll_joint", 0.0)),
                float(waist_values.get("waist_pitch_joint", 0.0)),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                position_weight * pos_err,
                rotation_weight * rot_err,
                joint_regularization * joint_err,
                limit_avoidance_weight * limit_err,
                waist_tilt_weight * waist_tilt_err,
            ]
        )

    x0 = np.clip(nominal_controlled_np, joint_lower_np + 1e-6, joint_upper_np - 1e-6)
    result = least_squares(
        residual,
        x0,
        bounds=(joint_lower_np, joint_upper_np),
        max_nfev=max_nfev,
        xtol=1e-5,
        ftol=1e-5,
    )
    apply_variables(result.x)
    site_pos, site_quat_xyzw = _site_pose(model, data, site_id)
    pos_error = float(np.linalg.norm(target_pos - site_pos))
    rot_error = float(np.linalg.norm((R.from_quat(target_quat_xyzw) * R.from_quat(site_quat_xyzw).inv()).as_rotvec()))
    joint_margin = np.minimum(result.x - joint_lower_np, joint_upper_np - result.x)
    refined_dof = _extract_named_dof_from_qpos(model, data.qpos, VLA_PICKER_DOF_NAMES)

    return {
        "site_name": str(target_site_name),
        "root_position": root_position_np.tolist(),
        "root_yaw_rad": float(root_yaw_rad),
        "root_quaternion_xyzw": root_quaternion_wxyz_np[[1, 2, 3, 0]].tolist(),
        "dof_names": list(VLA_PICKER_DOF_NAMES),
        "dof": refined_dof.tolist(),
        "gripper_side": side_cfg["side"],
        "controlled_ik_joints": list(controlled_ik_joints),
        "controlled_ik_values": [float(v) for v in result.x],
        "controlled_ik_nominal_values": [float(v) for v in nominal_controlled_np],
        "controlled_ik_lower": [float(v) for v in joint_lower_np],
        "controlled_ik_upper": [float(v) for v in joint_upper_np],
        "min_controlled_joint_margin_rad": float(np.min(joint_margin)),
        "target_site_position": target_pos.tolist(),
        "target_gripper_ee_position": None if target_gripper_ee_position is None else np.asarray(
            target_gripper_ee_position,
            dtype=np.float64,
        ).tolist(),
        "target_quaternion_wxyz": quat_normalize_wxyz(target_quaternion_wxyz),
        "site_position": site_pos.tolist(),
        "site_quaternion_wxyz": _quat_xyzw_to_wxyz(site_quat_xyzw),
        "position_error_m": pos_error,
        "rotation_error_deg": math.degrees(rot_error),
        "waist_roll_rad": float(
            refined_dof[VLA_PICKER_DOF_INDEX["waist_roll_joint"]]
        ),
        "waist_pitch_rad": float(
            refined_dof[VLA_PICKER_DOF_INDEX["waist_pitch_joint"]]
        ),
        "max_waist_roll_rad": float(max_waist_roll_rad),
        "max_waist_pitch_rad": float(max_waist_pitch_rad),
        "waist_locked_to_base": bool(lock_waist_to_base),
        "wrist_locked_to_base": bool(lock_wrist_to_base),
        "least_squares_cost": float(result.cost),
        "least_squares_success": bool(result.success),
        "least_squares_message": str(result.message),
        "ik_mjcf": str(ik_xml),
    }


def _wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _normalize2(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > 1e-8:
        return vector / norm
    fallback_norm = float(np.linalg.norm(fallback))
    if fallback_norm > 1e-8:
        return fallback / fallback_norm
    return np.array([1.0, 0.0], dtype=np.float64)


def _approach_axis(initial_xy: np.ndarray, table_xy: np.ndarray) -> tuple[int, float]:
    delta = initial_xy - table_xy
    axis = int(np.argmax(np.abs(delta)))
    sign = 1.0 if delta[axis] >= 0.0 else -1.0
    return axis, sign


def _select_table(metadata: dict[str, Any], target_table_name: str | None) -> dict[str, Any] | None:
    tables = metadata.get("tables", [])
    if not tables:
        return None
    if target_table_name is None:
        return tables[0]
    return next((item for item in tables if item.get("name") == target_table_name), tables[0])


def _ensure_ik_site_xml(xml_path: Path = ROBOT_XML_PATH, output_path: Path = IK_XML_PATH) -> Path:
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        meshdir = compiler.attrib.get("meshdir")
        if meshdir:
            meshdir_path = Path(meshdir)
            if not meshdir_path.is_absolute():
                meshdir_path = xml_path.parent / meshdir_path
            compiler.set("meshdir", str(meshdir_path.resolve()))

    body_by_name = {body.attrib.get("name"): body for body in root.iter("body")}
    for gripper_side in ("right", "left"):
        side_cfg = _side_ik_config(gripper_side)
        wrist_body = body_by_name.get(side_cfg["wrist_body_name"])
        if wrist_body is None:
            raise ValueError(f"Could not find {side_cfg['wrist_body_name']} in {xml_path}")

        if all(site.attrib.get("name") != side_cfg["ee_site_name"] for site in wrist_body.findall("site")):
            site = ET.SubElement(wrist_body, "site")
            site.set("name", side_cfg["ee_site_name"])
            site.set("type", "sphere")
            site.set("size", "0.008")
            site.set("pos", " ".join(f"{float(v):.8g}" for v in side_cfg["ee_position"]))
            site.set("quat", " ".join(f"{float(v):.8g}" for v in side_cfg["center_quaternion"]))
            site.set("rgba", "0.1 0.9 0.1 0.8")

        center_body_name = f"{side_cfg['center_site_name']}_frame"
        center_body = next(
            (body for body in wrist_body.findall("body") if body.attrib.get("name") == center_body_name),
            None,
        )
        if center_body is None:
            center_body = ET.SubElement(wrist_body, "body")
            center_body.set("name", center_body_name)
        center_body.set("pos", " ".join(f"{float(v):.8g}" for v in side_cfg["center_position"]))
        center_body.set("quat", " ".join(f"{float(v):.8g}" for v in side_cfg["center_quaternion"]))
        if all(site.attrib.get("name") != side_cfg["center_site_name"] for site in center_body.findall("site")):
            site = ET.SubElement(center_body, "site")
            site.set("name", side_cfg["center_site_name"])
            site.set("type", "sphere")
            site.set("size", "0.008")
            site.set("pos", "0 0 0")
            site.set("rgba", "0.15 0.75 1 0.85")

        parallel_body_name = f"{side_cfg['parallel_site_name']}_frame"
        parallel_body = next(
            (body for body in wrist_body.findall("body") if body.attrib.get("name") == parallel_body_name),
            None,
        )
        if parallel_body is None:
            parallel_body = ET.SubElement(wrist_body, "body")
            parallel_body.set("name", parallel_body_name)
        parallel_body.set("pos", " ".join(f"{float(v):.8g}" for v in side_cfg["center_position"]))
        parallel_body.set("quat", " ".join(f"{float(v):.8g}" for v in parallel_jaw_from_wrist_local_quat_wxyz(gripper_side)))
        if all(site.attrib.get("name") != side_cfg["parallel_site_name"] for site in parallel_body.findall("site")):
            site = ET.SubElement(parallel_body, "site")
            site.set("name", side_cfg["parallel_site_name"])
            site.set("type", "sphere")
            site.set("size", "0.008")
            site.set("pos", "0 0 0")
            site.set("rgba", "1 0.75 0.15 0.90")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


def _load_robot_cfg():
    base_cfg = OmegaConf.load(ROBOT_BASE_CFG_PATH)
    overlay_cfg = OmegaConf.load(ROBOT_CFG_PATH)
    return OmegaConf.merge(base_cfg, overlay_cfg).robot


def _build_default_qpos(model: mujoco.MjModel, robot_cfg) -> np.ndarray:
    qpos = np.zeros(model.nq, dtype=np.float64)
    root_pos = np.asarray(robot_cfg.init_state.pos, dtype=np.float64)
    root_quat_xyzw = np.asarray(robot_cfg.init_state.rot, dtype=np.float64)
    root_quat_wxyz = np.array(
        [root_quat_xyzw[3], root_quat_xyzw[0], root_quat_xyzw[1], root_quat_xyzw[2]],
        dtype=np.float64,
    )
    qpos[:3] = root_pos
    qpos[3:7] = root_quat_wxyz

    default_angles = robot_cfg.init_state.default_joint_angles
    for joint_name, value in default_angles.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(joint_name))
        if joint_id >= 0:
            qpos[int(model.jnt_qposadr[joint_id])] = float(value)

    extra_cfg = getattr(robot_cfg, "extra_control", None)
    if extra_cfg is not None:
        for joint_name, value in extra_cfg.default_joint_angles.items():
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(joint_name))
            if joint_id >= 0:
                qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    return qpos


def _resolve_target(
    metadata: dict[str, Any],
    target_object_name: str,
    *,
    gripper_side: str = "right",
) -> dict[str, Any]:
    gripper_side = _normalize_gripper_side(gripper_side)
    objects = {obj["name"]: obj for obj in metadata.get("scene_graph", {}).get("objects", [])}
    if target_object_name not in objects:
        raise ValueError(f"Scene metadata has no object named {target_object_name!r}")
    target_object = objects[target_object_name]
    pose = target_object.get("pose", {})
    object_pos = [float(v) for v in pose["position"]]
    object_quat_wxyz = quat_normalize_wxyz(pose.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
    grasp = resolve_grasp_pose_default(
        target_object,
        object_pos,
        object_quat_wxyz,
        hand=gripper_side,
        reference_profile="g1",
    )
    if grasp is None:
        raise ValueError(f"Object {target_object_name!r} has no grasp_pose")
    grasp_center = np.asarray(grasp["world_grasp_position"], dtype=np.float64)
    grasp_quat_wxyz = quat_normalize_wxyz(grasp["world_quaternion_wxyz"])
    grasp_center_quat_wxyz = quat_normalize_wxyz(
        grasp.get("world_gripper_center_quaternion_wxyz")
        or _grasp_quat_to_gripper_center_frame_quat_wxyz(grasp_quat_wxyz, gripper_side=gripper_side)
    )
    return {
        "object": target_object,
        "object_position": np.asarray(object_pos, dtype=np.float64),
        "object_quaternion_wxyz": object_quat_wxyz,
        "grasp_center_position": grasp_center,
        "gripper_center_position": grasp_center,
        "grasp_quaternion_wxyz": grasp_quat_wxyz,
        "parallel_jaw_position": grasp_center,
        "parallel_jaw_quaternion_wxyz": grasp_quat_wxyz,
        "gripper_center_quaternion_wxyz": grasp_center_quat_wxyz,
        "gripper_ee_position": np.asarray(
            gripper_center_pose_to_gripper_ee_pose_wxyz(
                grasp_center,
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile="g1",
            ),
            dtype=np.float64,
        ),
        "source_grasp_id": grasp.get("source_grasp_id"),
    }


def _terminal_root_seed(
    metadata: dict[str, Any],
    *,
    target_position: np.ndarray,
    target_table_name: str | None,
    robot_standoff: float,
) -> tuple[np.ndarray, float]:
    robot_root = metadata["robot_state"]["root"]
    initial_pos = np.asarray(robot_root["position"], dtype=np.float64)
    initial_quat_wxyz = quat_normalize_wxyz(robot_root["quaternion"])
    initial_yaw = float(R.from_quat(_quat_wxyz_to_xyzw(initial_quat_wxyz)).as_euler("xyz")[2])

    tables = metadata.get("tables", [])
    if not tables:
        root_xy = target_position[:2] - np.array([robot_standoff, 0.0], dtype=np.float64)
    else:
        if target_table_name is None:
            table = tables[0]
        else:
            table = next((item for item in tables if item.get("name") == target_table_name), tables[0])
        table_pos = np.asarray(table["position"], dtype=np.float64)
        table_size = np.asarray(table["size"], dtype=np.float64)
        axis, sign = _approach_axis(initial_pos[:2], table_pos[:2])
        root_xy = np.zeros(2, dtype=np.float64)
        root_xy[axis] = table_pos[axis] + sign * 0.5 * table_size[axis] + sign * robot_standoff
        root_xy[1 - axis] = target_position[1 - axis]

    root_to_target = target_position[:2] - root_xy
    yaw = math.atan2(root_to_target[1], root_to_target[0])
    if not np.isfinite(yaw):
        yaw = initial_yaw
    root_pos = np.array([root_xy[0], root_xy[1], initial_pos[2]], dtype=np.float64)
    return root_pos, yaw


def _site_pose(model: mujoco.MjModel, data: mujoco.MjData, site_id: int) -> tuple[np.ndarray, np.ndarray]:
    pos = data.site_xpos[site_id].copy()
    quat_xyzw = R.from_matrix(data.site_xmat[site_id].reshape(3, 3)).as_quat()
    return pos, quat_xyzw


def solve_grasp_root_ik(
    metadata: dict[str, Any],
    *,
    target_object_name: str = "pantene_bottle",
    target_table_name: str | None = None,
    target_frame_mode: str = "parallel-jaw",
    target_gripper_center_position: list[float] | tuple[float, ...] | np.ndarray | None = None,
    target_gripper_center_quaternion_wxyz: list[float] | tuple[float, ...] | np.ndarray | None = None,
    gripper_side: str = "right",
    robot_standoff: float = 0.32,
    root_table_clearance_m: float = 0.28,
    root_xy_bounds_m: float = 0.85,
    root_object_lateral_bound_m: float | None = None,
    root_regularization: float = 0.08,
    root_table_side_weight: float = 4.0,
    yaw_facing_weight: float = 0.8,
    joint_regularization: float = 0.055,
    limit_avoidance_weight: float = 1.10,
    limit_margin_threshold_rad: float = 0.16,
    max_waist_roll_rad: float = 0.16,
    max_waist_pitch_rad: float = 0.45,
    waist_tilt_weight: float = 0.7,
    position_weight: float = 7.0,
    rotation_weight: float = 0.85,
    max_nfev: int = 350,
) -> dict[str, Any]:
    root_ik_backend = str(
        os.environ.get(
            "G1_ROOT_IK_BACKEND",
            os.environ.get("G1_FIXED_ROOT_IK_BACKEND", "scipy"),
        )
    ).strip().lower()
    cuda_root_backend = root_ik_backend in {
        "torch-cuda",
        "torch_cuda",
        "cuda",
        "gpu",
    }
    if cuda_root_backend and os.environ.get("G1_ROOT_IK_CUDA_CHILD") != "1":
        from humanoidverse.deploy_gripper.gpu_fixed_root_ik_client import (
            solve_grasp_root_ik_cuda_subprocess,
        )

        return solve_grasp_root_ik_cuda_subprocess(
            metadata,
            target_object_name=target_object_name,
            target_table_name=target_table_name,
            target_frame_mode=target_frame_mode,
            target_gripper_center_position=target_gripper_center_position,
            target_gripper_center_quaternion_wxyz=(
                target_gripper_center_quaternion_wxyz
            ),
            gripper_side=gripper_side,
            robot_standoff=robot_standoff,
            root_table_clearance_m=root_table_clearance_m,
            root_xy_bounds_m=root_xy_bounds_m,
            root_object_lateral_bound_m=root_object_lateral_bound_m,
            root_regularization=root_regularization,
            root_table_side_weight=root_table_side_weight,
            yaw_facing_weight=yaw_facing_weight,
            joint_regularization=joint_regularization,
            limit_avoidance_weight=limit_avoidance_weight,
            limit_margin_threshold_rad=limit_margin_threshold_rad,
            max_waist_roll_rad=max_waist_roll_rad,
            max_waist_pitch_rad=max_waist_pitch_rad,
            waist_tilt_weight=waist_tilt_weight,
            position_weight=position_weight,
            rotation_weight=rotation_weight,
            max_nfev=max_nfev,
        )
    if root_ik_backend not in {"scipy", "cpu"} and not cuda_root_backend:
        raise ValueError(
            f"Unsupported G1_ROOT_IK_BACKEND={root_ik_backend!r}; "
            "expected 'scipy' or 'torch-cuda'"
        )
    side_cfg = _side_ik_config(gripper_side)
    gripper_side = side_cfg["side"]
    controlled_ik_joints = side_cfg["controlled_joints"]
    robot_cfg = _load_robot_cfg()
    ik_xml = _ensure_ik_site_xml()
    model = mujoco.MjModel.from_xml_path(str(ik_xml))
    data = mujoco.MjData(model)
    target_frame_mode = str(target_frame_mode).strip().lower()
    if target_frame_mode in {"parallel-jaw", "parallel_jaw", "authored", "metadata", "grasp"}:
        target_site_name = side_cfg["parallel_site_name"]
    elif target_frame_mode in {"gripper-center", "gripper_center", "center", "virtual-center", "virtual_center"}:
        target_site_name = side_cfg["center_site_name"]
    else:
        raise ValueError(
            f"Unsupported target_frame_mode={target_frame_mode!r}; "
            "expected 'parallel-jaw' or 'gripper-center'"
        )
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, target_site_name)
    if site_id < 0:
        raise ValueError(f"Missing site {target_site_name!r} in {ik_xml}")

    default_qpos = _build_default_qpos(model, robot_cfg)
    target = _resolve_target(metadata, target_object_name, gripper_side=gripper_side)
    direct_center_pose = (
        target_gripper_center_position is not None
        or target_gripper_center_quaternion_wxyz is not None
    )
    if direct_center_pose:
        if target_gripper_center_position is None or target_gripper_center_quaternion_wxyz is None:
            raise ValueError(
                "target_gripper_center_position and "
                "target_gripper_center_quaternion_wxyz must be provided together"
            )
        if target_site_name != side_cfg["center_site_name"]:
            raise ValueError(
                "A direct gripper-center target requires target_frame_mode='gripper-center'"
            )
        direct_position = np.asarray(target_gripper_center_position, dtype=np.float64)
        if direct_position.shape != (3,) or not np.isfinite(direct_position).all():
            raise ValueError("target_gripper_center_position must contain three finite values")
        direct_quaternion = quat_normalize_wxyz(target_gripper_center_quaternion_wxyz)
        target.update(
            {
                "grasp_center_position": direct_position,
                "gripper_center_position": direct_position,
                "grasp_quaternion_wxyz": direct_quaternion,
                "parallel_jaw_position": direct_position,
                "parallel_jaw_quaternion_wxyz": direct_quaternion,
                "gripper_center_quaternion_wxyz": direct_quaternion,
                "gripper_ee_position": np.asarray(
                    gripper_center_pose_to_gripper_ee_pose_wxyz(
                        direct_position,
                        direct_quaternion,
                        hand=gripper_side,
                        reference_profile="g1",
                    ),
                    dtype=np.float64,
                ),
                "source_grasp_id": "transport_relative_pose",
            }
        )
    if target_site_name == side_cfg["parallel_site_name"]:
        target_pos = target["parallel_jaw_position"]
        target_quat_wxyz = target["parallel_jaw_quaternion_wxyz"]
    else:
        target_pos = target["grasp_center_position"]
        target_quat_wxyz = target["gripper_center_quaternion_wxyz"]
    target_quat_xyzw = _quat_wxyz_to_xyzw(target_quat_wxyz)
    root_seed, yaw_seed = _terminal_root_seed(
        metadata,
        target_position=target["grasp_center_position"],
        target_table_name=target_table_name,
        robot_standoff=robot_standoff,
    )
    robot_root = metadata["robot_state"]["root"]
    initial_pos = np.asarray(robot_root["position"], dtype=np.float64)
    table = _select_table(metadata, target_table_name)
    table_constraint: dict[str, Any] | None = None
    if table is not None:
        table_pos = np.asarray(table["position"], dtype=np.float64)
        table_size = np.asarray(table["size"], dtype=np.float64)
        approach_axis, approach_sign = _approach_axis(initial_pos[:2], table_pos[:2])
        edge_coord = float(table_pos[approach_axis] + approach_sign * 0.5 * table_size[approach_axis])
        table_constraint = {
            "name": table.get("name"),
            "position": table_pos,
            "size": table_size,
            "approach_axis": approach_axis,
            "approach_sign": approach_sign,
            "edge_coord": edge_coord,
        }

    def table_side_clearance(root_xy: np.ndarray) -> float | None:
        if table_constraint is None:
            return None
        axis = int(table_constraint["approach_axis"])
        sign = float(table_constraint["approach_sign"])
        edge = float(table_constraint["edge_coord"])
        return float(sign * (float(root_xy[axis]) - edge))

    def desired_facing_yaw(root_xy: np.ndarray) -> float:
        if table_constraint is not None:
            table_pos = np.asarray(table_constraint["position"], dtype=np.float64)
            delta = table_pos[:2] - root_xy[:2]
        else:
            delta = target["grasp_center_position"][:2] - root_xy[:2]
        if float(np.linalg.norm(delta)) < 1e-8:
            return float(yaw_seed)
        return float(math.atan2(delta[1], delta[0]))

    joint_qpos_indices_np = _joint_qpos_indices(model, controlled_ik_joints)
    initial_joint_nominal_np = _controlled_nominal_from_work_preset(
        default_qpos,
        joint_qpos_indices_np,
        controlled_ik_joints=controlled_ik_joints,
        work_preset=side_cfg["work_preset"],
    )
    joint_lower_np, joint_upper_np = _joint_limit_arrays(
        robot_cfg,
        controlled_ik_joints,
        max_waist_roll_rad=max_waist_roll_rad,
        max_waist_pitch_rad=max_waist_pitch_rad,
    )
    if cuda_root_backend:
        # CUDA uses a batched geometric root seed family and optimizes the
        # root+arm variables jointly.  Do not run the historical CPU SciPy
        # scene-alignment pre-solve on this path.
        joint_nominal_np = initial_joint_nominal_np.copy()
    else:
        joint_nominal_np = _scene_aligned_controlled_nominal(
            model=model,
            data=data,
            default_qpos=default_qpos,
            joint_qpos_indices_np=joint_qpos_indices_np,
            joint_lower_np=joint_lower_np,
            joint_upper_np=joint_upper_np,
            site_id=site_id,
            root_position=root_seed,
            root_yaw_rad=yaw_seed,
            target_pos=target_pos,
            target_quat_xyzw=target_quat_xyzw,
            initial_controlled=initial_joint_nominal_np,
            max_nfev=min(max_nfev, 220),
        )
    lower = np.asarray(
        [
            root_seed[0] - root_xy_bounds_m,
            root_seed[1] - root_xy_bounds_m,
            -math.pi,
            *joint_lower_np.tolist(),
        ],
        dtype=np.float64,
    )
    upper = np.asarray(
        [
            root_seed[0] + root_xy_bounds_m,
            root_seed[1] + root_xy_bounds_m,
            math.pi,
            *joint_upper_np.tolist(),
        ],
        dtype=np.float64,
    )
    if table_constraint is not None:
        axis = int(table_constraint["approach_axis"])
        sign = float(table_constraint["approach_sign"])
        side_limit = float(table_constraint["edge_coord"] + sign * float(root_table_clearance_m))
        if sign >= 0.0:
            lower[axis] = max(lower[axis], side_limit)
        else:
            upper[axis] = min(upper[axis], side_limit)
        if lower[axis] >= upper[axis]:
            raise ValueError(
                "root_xy_bounds_m and root_table_clearance_m leave no feasible root interval: "
                f"axis={axis}, lower={lower[axis]:.3f}, upper={upper[axis]:.3f}, "
                f"edge={table_constraint['edge_coord']:.3f}, clearance={root_table_clearance_m:.3f}"
            )
        if root_object_lateral_bound_m is None:
            raw_lateral_bound = os.environ.get(
                "G1_ROOT_IK_OBJECT_LATERAL_BOUND_M", ""
            ).strip()
            if raw_lateral_bound:
                root_object_lateral_bound_m = float(raw_lateral_bound)
        if root_object_lateral_bound_m is not None:
            lateral_axis = 1 - axis
            lateral_bound = max(0.0, float(root_object_lateral_bound_m))
            # The route validator defines this corridor around the physical
            # object's center, not around the task-local virtual grasp point.
            target_lateral = float(target["object_position"][lateral_axis])
            lower[lateral_axis] = max(
                lower[lateral_axis], target_lateral - lateral_bound
            )
            upper[lateral_axis] = min(
                upper[lateral_axis], target_lateral + lateral_bound
            )
            if lower[lateral_axis] >= upper[lateral_axis]:
                raise ValueError(
                    "root bounds and object lateral corridor leave no feasible "
                    f"interval on axis {lateral_axis}: lower={lower[lateral_axis]:.3f}, "
                    f"upper={upper[lateral_axis]:.3f}"
                )

    waist_indices = np.array([0, 1, 2], dtype=np.int32)
    joint_reg_weights = np.array([0.6, 0.6, 0.5, 1.1, 1.1, 1.0, 0.9, 1.0, 1.25, 1.25], dtype=np.float64)
    lower_stage1 = np.concatenate([lower[:3], joint_lower_np[waist_indices]], dtype=np.float64)
    upper_stage1 = np.concatenate([upper[:3], joint_upper_np[waist_indices]], dtype=np.float64)

    def apply_variables(root_xyyaw: np.ndarray, controlled_values: np.ndarray) -> None:
        data.qpos[:] = default_qpos
        data.qvel[:] = 0.0
        data.qpos[0:3] = [float(root_xyyaw[0]), float(root_xyyaw[1]), float(root_seed[2])]
        data.qpos[3:7] = _yaw_to_quat_wxyz(float(root_xyyaw[2]))
        data.qpos[joint_qpos_indices_np] = np.asarray(controlled_values, dtype=np.float64)
        mujoco.mj_forward(model, data)

    def residual_full(
        x: np.ndarray,
        *,
        root_anchor: np.ndarray,
        controlled_anchor: np.ndarray,
    ) -> np.ndarray:
        apply_variables(x[:3], x[3:])
        pos, quat_xyzw = _site_pose(model, data, site_id)
        pos_err = target_pos - pos
        rot_err = (R.from_quat(target_quat_xyzw) * R.from_quat(quat_xyzw).inv()).as_rotvec()
        joint_err = (x[3:] - controlled_anchor) * joint_reg_weights
        joint_values = x[3:]
        limit_margin_lo = joint_values - joint_lower_np
        limit_margin_hi = joint_upper_np - joint_values
        limit_err = np.concatenate(
            [
                np.maximum(0.0, limit_margin_threshold_rad - limit_margin_lo),
                np.maximum(0.0, limit_margin_threshold_rad - limit_margin_hi),
            ]
        )
        root_err = np.array(
            [
                x[0] - root_anchor[0],
                x[1] - root_anchor[1],
                _wrap_angle(float(x[2] - root_anchor[2])),
            ],
            dtype=np.float64,
        )
        table_side_err = np.zeros(1, dtype=np.float64)
        clearance = table_side_clearance(x[:2])
        if clearance is not None:
            table_side_err[0] = max(0.0, float(root_table_clearance_m) - clearance)
        yaw_face_err = np.array(
            [_wrap_angle(float(x[2]) - desired_facing_yaw(x[:2]))],
            dtype=np.float64,
        )
        waist_tilt_err = np.array(
            [
                float(x[3 + controlled_ik_joints.index("waist_roll_joint")]),
                float(x[3 + controlled_ik_joints.index("waist_pitch_joint")]),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                position_weight * pos_err,
                rotation_weight * rot_err,
                joint_regularization * joint_err,
                limit_avoidance_weight * limit_err,
                (root_regularization * 1.75) * root_err,
                root_table_side_weight * table_side_err,
                yaw_facing_weight * yaw_face_err,
                waist_tilt_weight * waist_tilt_err,
            ]
        )

    def residual_stage1(
        x: np.ndarray,
        *,
        root_anchor: np.ndarray,
    ) -> np.ndarray:
        controlled = joint_nominal_np.copy()
        controlled[waist_indices] = x[3:]
        apply_variables(x[:3], controlled)
        pos, quat_xyzw = _site_pose(model, data, site_id)
        pos_err = target_pos - pos
        rot_err = (R.from_quat(target_quat_xyzw) * R.from_quat(quat_xyzw).inv()).as_rotvec()
        waist_err = x[3:] - joint_nominal_np[waist_indices]
        limit_margin_lo = x[3:] - joint_lower_np[waist_indices]
        limit_margin_hi = joint_upper_np[waist_indices] - x[3:]
        limit_err = np.concatenate(
            [
                np.maximum(0.0, limit_margin_threshold_rad - limit_margin_lo),
                np.maximum(0.0, limit_margin_threshold_rad - limit_margin_hi),
            ]
        )
        root_err = np.array(
            [
                x[0] - root_anchor[0],
                x[1] - root_anchor[1],
                _wrap_angle(float(x[2] - root_anchor[2])),
            ],
            dtype=np.float64,
        )
        table_side_err = np.zeros(1, dtype=np.float64)
        clearance = table_side_clearance(x[:2])
        if clearance is not None:
            table_side_err[0] = max(0.0, float(root_table_clearance_m) - clearance)
        yaw_face_err = np.array(
            [_wrap_angle(float(x[2]) - desired_facing_yaw(x[:2]))],
            dtype=np.float64,
        )
        waist_tilt_err = np.array(
            [
                float(x[3 + 0]),
                float(x[3 + 1]),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                (position_weight * 1.2) * pos_err,
                (rotation_weight * 1.1) * rot_err,
                (joint_regularization * 1.8) * waist_err,
                (limit_avoidance_weight * 1.2) * limit_err,
                (root_regularization * 1.2) * root_err,
                root_table_side_weight * table_side_err,
                yaw_facing_weight * yaw_face_err,
                waist_tilt_weight * waist_tilt_err,
            ]
        )

    preset_site_offset, preset_site_rot = _preset_site_pose_from_root(
        model,
        default_qpos,
        joint_qpos_indices_np,
        joint_nominal_np,
        target_site_name,
        root_height=float(root_seed[2]),
    )
    target_rot = R.from_quat(target_quat_xyzw).as_matrix()

    def aligned_yaw_from_axis(axis_idx: int) -> float | None:
        local_xy = np.asarray(preset_site_rot[:2, axis_idx], dtype=np.float64)
        target_xy = np.asarray(target_rot[:2, axis_idx], dtype=np.float64)
        if float(np.linalg.norm(local_xy)) < 1e-6 or float(np.linalg.norm(target_xy)) < 1e-6:
            return None
        local_angle = math.atan2(float(local_xy[1]), float(local_xy[0]))
        target_angle = math.atan2(float(target_xy[1]), float(target_xy[0]))
        return _wrap_angle(target_angle - local_angle)

    table_to_target = target["grasp_center_position"][:2] - root_seed[:2]
    forward_xy = _normalize2(table_to_target, np.array([math.cos(yaw_seed), math.sin(yaw_seed)]))
    left_xy = np.array([-forward_xy[1], forward_xy[0]], dtype=np.float64)
    root_seed_candidates = []
    nominal_distance = max(0.25, float(np.linalg.norm(target["grasp_center_position"][:2] - root_seed[:2])))
    yaw_bases = [
        desired_facing_yaw(root_seed[:2]),
        yaw_seed,
    ]
    for axis_idx in (2, 0):
        candidate_yaw = aligned_yaw_from_axis(axis_idx)
        if candidate_yaw is not None:
            yaw_bases.append(candidate_yaw)

    for base_yaw in yaw_bases:
        for yaw_offset in (-0.35, -0.20, -0.10, 0.0, 0.10, 0.20, 0.35):
            candidate_yaw = _wrap_angle(base_yaw + yaw_offset)
            world_rot = np.array(
                [
                    [math.cos(candidate_yaw), -math.sin(candidate_yaw)],
                    [math.sin(candidate_yaw), math.cos(candidate_yaw)],
                ],
                dtype=np.float64,
            )
            candidate_xy = target_pos[:2] - world_rot @ preset_site_offset[:2]
            if table_constraint is not None:
                axis = int(table_constraint["approach_axis"])
                sign = float(table_constraint["approach_sign"])
                side_limit = float(table_constraint["edge_coord"] + sign * float(root_table_clearance_m))
                if sign >= 0.0:
                    candidate_xy[axis] = max(candidate_xy[axis], side_limit)
                else:
                    candidate_xy[axis] = min(candidate_xy[axis], side_limit)
            root_seed_candidates.append((candidate_xy, candidate_yaw))
    for backoff in (-0.10, 0.0, 0.10, 0.20, 0.32):
        for lateral in (-0.20, -0.12, 0.0, 0.12, 0.20):
            candidate_xy = root_seed[:2] - backoff * forward_xy + lateral * left_xy
            if table_constraint is not None:
                axis = int(table_constraint["approach_axis"])
                sign = float(table_constraint["approach_sign"])
                side_limit = float(table_constraint["edge_coord"] + sign * float(root_table_clearance_m))
                if sign >= 0.0:
                    candidate_xy[axis] = max(candidate_xy[axis], side_limit)
                else:
                    candidate_xy[axis] = min(candidate_xy[axis], side_limit)
            candidate_yaw = desired_facing_yaw(candidate_xy)
            root_seed_candidates.append((candidate_xy, candidate_yaw))
    for yaw_offset in (-1.7, -1.25, -0.9, -0.55, -0.25, 0.25, 0.55, 0.9, 1.25, 1.7):
        candidate_yaw = _wrap_angle(yaw_seed + yaw_offset)
        candidate_forward = np.array([math.cos(candidate_yaw), math.sin(candidate_yaw)], dtype=np.float64)
        candidate_xy = target["grasp_center_position"][:2] - nominal_distance * candidate_forward
        root_seed_candidates.append((candidate_xy, candidate_yaw))
    root_seed_candidates.append((root_seed[:2], yaw_seed))

    if cuda_root_backend:
        from humanoidverse.deploy_gripper.gpu_fixed_root_ik import (
            solve_root_and_grasp_ik_cuda,
        )

        base_dof_np = np.zeros(len(VLA_PICKER_DOF_NAMES), dtype=np.float64)
        for dof_index, joint_name in enumerate(VLA_PICKER_DOF_NAMES):
            joint_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if joint_id < 0:
                raise ValueError(
                    f"Motionlib joint {joint_name!r} is missing from IK model"
                )
            base_dof_np[dof_index] = float(
                default_qpos[int(model.jnt_qposadr[joint_id])]
            )
        for controlled_index, joint_name in enumerate(controlled_ik_joints):
            base_dof_np[VLA_PICKER_DOF_INDEX[joint_name]] = float(
                joint_nominal_np[controlled_index]
            )
        candidate_xyyaw_np = np.asarray(
            [
                [float(candidate_xy[0]), float(candidate_xy[1]), float(candidate_yaw)]
                for candidate_xy, candidate_yaw in root_seed_candidates
            ],
            dtype=np.float64,
        )
        gpu_result = solve_root_and_grasp_ik_cuda(
            ik_mjcf_path=ik_xml,
            target_site_name=target_site_name,
            gripper_side=gripper_side,
            target_site_position=target_pos,
            target_quaternion_wxyz=target_quat_wxyz,
            root_height=float(root_seed[2]),
            root_seed_position=root_seed,
            root_seed_yaw_rad=float(yaw_seed),
            root_lower_xyyaw=lower[:3],
            root_upper_xyyaw=upper[:3],
            root_seed_candidates_xyyaw=candidate_xyyaw_np,
            base_dof=base_dof_np,
            controlled_nominal=joint_nominal_np,
            max_waist_roll_rad=max_waist_roll_rad,
            max_waist_pitch_rad=max_waist_pitch_rad,
            root_table_clearance_m=root_table_clearance_m,
            table_constraint=(
                None
                if table_constraint is None
                else {
                    "position": np.asarray(
                        table_constraint["position"], dtype=np.float64
                    ).tolist(),
                    "approach_axis": int(table_constraint["approach_axis"]),
                    "approach_sign": float(table_constraint["approach_sign"]),
                    "edge_coord": float(table_constraint["edge_coord"]),
                }
            ),
            root_regularization=root_regularization,
            root_table_side_weight=root_table_side_weight,
            yaw_facing_weight=yaw_facing_weight,
            joint_regularization=joint_regularization,
            limit_avoidance_weight=limit_avoidance_weight,
            limit_margin_threshold_rad=limit_margin_threshold_rad,
            waist_tilt_weight=waist_tilt_weight,
            position_weight=position_weight,
            rotation_weight=rotation_weight,
            max_nfev=max_nfev,
        )
        site_quaternion_xyzw = np.asarray(
            gpu_result["site_quaternion_wxyz"], dtype=np.float64
        )[[1, 2, 3, 0]]
        gpu_result.update(
            {
                "target_object_name": target_object_name,
                "gripper_side": gripper_side,
                "source_grasp_id": target["source_grasp_id"],
                "site_name": target_site_name,
                "target_frame_mode": target_frame_mode,
                "target_site_position": target_pos.tolist(),
                "target_grasp_center_position": target[
                    "grasp_center_position"
                ].tolist(),
                "target_gripper_center_position": target[
                    "gripper_center_position"
                ].tolist(),
                "target_virtual_center_position": target[
                    "gripper_center_position"
                ].tolist(),
                "target_gripper_ee_position": target[
                    "gripper_ee_position"
                ].tolist(),
                "target_parallel_jaw_position": target[
                    "parallel_jaw_position"
                ].tolist(),
                "authored_grasp_quaternion_wxyz": target[
                    "grasp_quaternion_wxyz"
                ],
                "target_quaternion_wxyz": quat_normalize_wxyz(
                    target_quat_wxyz
                ),
                "target_parallel_jaw_quaternion_wxyz": quat_normalize_wxyz(
                    target["parallel_jaw_quaternion_wxyz"]
                ),
                "target_gripper_center_quaternion_wxyz": quat_normalize_wxyz(
                    target["gripper_center_quaternion_wxyz"]
                ),
                "target_virtual_center_quaternion_wxyz": quat_normalize_wxyz(
                    target["gripper_center_quaternion_wxyz"]
                ),
                "target_quaternion_frame": target_site_name,
                "target_position_frame": target_site_name,
                "target_virtual_center_frame": side_cfg["center_site_name"],
                "site_to_authored_grasp_rotation_error_deg": math.degrees(
                    float(
                        np.linalg.norm(
                            (
                                R.from_quat(
                                    _quat_wxyz_to_xyzw(
                                        target["grasp_quaternion_wxyz"]
                                    )
                                )
                                * R.from_quat(site_quaternion_xyzw).inv()
                            ).as_rotvec()
                        )
                    )
                ),
                "min_root_table_clearance_m": (
                    float(root_table_clearance_m)
                    if table_constraint is not None
                    else None
                ),
                "max_waist_roll_rad": float(max_waist_roll_rad),
                "max_waist_pitch_rad": float(max_waist_pitch_rad),
                "table_constraint": (
                    None
                    if table_constraint is None
                    else {
                        "name": table_constraint["name"],
                        "position": np.asarray(
                            table_constraint["position"], dtype=np.float64
                        ).tolist(),
                        "size": np.asarray(
                            table_constraint["size"], dtype=np.float64
                        ).tolist(),
                        "approach_axis": int(
                            table_constraint["approach_axis"]
                        ),
                        "approach_sign": float(
                            table_constraint["approach_sign"]
                        ),
                        "edge_coord": float(table_constraint["edge_coord"]),
                    }
                ),
                "cpu_scipy_optimizer_used": False,
            }
        )
        return gpu_result

    best_stage1 = None
    best_stage1_score = float("inf")
    for candidate_xy, candidate_yaw in root_seed_candidates:
        stage1_anchor = np.asarray([candidate_xy[0], candidate_xy[1], candidate_yaw], dtype=np.float64)
        x0 = np.concatenate(
            [
                stage1_anchor,
                joint_nominal_np[waist_indices],
            ]
        )
        x0 = np.clip(x0, lower_stage1 + 1e-6, upper_stage1 - 1e-6)
        result = least_squares(
            lambda x: residual_stage1(x, root_anchor=stage1_anchor),
            x0,
            bounds=(lower_stage1, upper_stage1),
            max_nfev=max_nfev,
            xtol=1e-5,
            ftol=1e-5,
        )
        stage1_controlled = joint_nominal_np.copy()
        stage1_controlled[waist_indices] = result.x[3:]
        apply_variables(result.x[:3], stage1_controlled)
        pos, quat_xyzw = _site_pose(model, data, site_id)
        pos_error = float(np.linalg.norm(target_pos - pos))
        rot_error = float(np.linalg.norm((R.from_quat(target_quat_xyzw) * R.from_quat(quat_xyzw).inv()).as_rotvec()))
        joint_margin = np.minimum(
            stage1_controlled[waist_indices] - joint_lower_np[waist_indices],
            joint_upper_np[waist_indices] - stage1_controlled[waist_indices],
        )
        clearance = table_side_clearance(result.x[:2])
        yaw_face_error = abs(_wrap_angle(float(result.x[2]) - desired_facing_yaw(result.x[:2])))
        waist_roll = float(stage1_controlled[0])
        waist_pitch = float(stage1_controlled[1])
        score = 10.0 * pos_error + 0.35 * rot_error + 0.02 * float(np.sum(np.square(result.x[3:] - joint_nominal_np[waist_indices])))
        score += 2.00 * float(np.sum(np.square(np.maximum(0.0, limit_margin_threshold_rad - joint_margin))))
        score += 0.35 * yaw_face_error
        score += 0.40 * (abs(waist_roll) + abs(waist_pitch))
        if clearance is not None:
            score += 5.0 * max(0.0, float(root_table_clearance_m) - clearance)
        if score < best_stage1_score:
            best_stage1_score = score
            best_stage1 = (result.x.copy(), stage1_controlled.copy())

    if best_stage1 is None:
        raise RuntimeError("Stage-1 IK failed to run")

    stage1_root, stage1_controlled = best_stage1[0][:3], best_stage1[1]
    x0 = np.concatenate([stage1_root, stage1_controlled], dtype=np.float64)
    x0 = np.clip(x0, lower + 1e-6, upper - 1e-6)
    result = least_squares(
        lambda x: residual_full(
            x,
            root_anchor=stage1_root,
            controlled_anchor=stage1_controlled,
        ),
        x0,
        bounds=(lower, upper),
        max_nfev=max_nfev * 2,
        xtol=1e-5,
        ftol=1e-5,
    )
    apply_variables(result.x[:3], result.x[3:])
    site_pos, site_quat_xyzw = _site_pose(model, data, site_id)
    pos_error = float(np.linalg.norm(target_pos - site_pos))
    rot_error = float(np.linalg.norm((R.from_quat(target_quat_xyzw) * R.from_quat(site_quat_xyzw).inv()).as_rotvec()))
    joint_margin = np.minimum(result.x[3:] - joint_lower_np, joint_upper_np - result.x[3:])

    dof = []
    for joint_name in VLA_PICKER_DOF_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Motionlib joint {joint_name!r} is missing from IK model")
        dof.append(float(data.qpos[int(model.jnt_qposadr[joint_id])]))

    root_quat_wxyz = _yaw_to_quat_wxyz(float(result.x[2]))
    root_quat_xyzw = np.array([root_quat_wxyz[1], root_quat_wxyz[2], root_quat_wxyz[3], root_quat_wxyz[0]], dtype=np.float64)
    selected_clearance = table_side_clearance(result.x[:2])
    selected_yaw_facing_error = abs(_wrap_angle(float(result.x[2]) - desired_facing_yaw(result.x[:2])))
    selected_waist_roll = float(result.x[3 + controlled_ik_joints.index("waist_roll_joint")])
    selected_waist_pitch = float(result.x[3 + controlled_ik_joints.index("waist_pitch_joint")])
    output = {
        "target_object_name": target_object_name,
        "gripper_side": gripper_side,
        "source_grasp_id": target["source_grasp_id"],
        "site_name": target_site_name,
        "target_frame_mode": target_frame_mode,
        "root_position": [float(result.x[0]), float(result.x[1]), float(root_seed[2])],
        "root_yaw_rad": float(result.x[2]),
        "root_quaternion_xyzw": root_quat_xyzw.tolist(),
        "root_quaternion_wxyz": root_quat_wxyz.tolist(),
        "dof_names": list(VLA_PICKER_DOF_NAMES),
        "dof": dof,
        "controlled_ik_joints": list(controlled_ik_joints),
        "controlled_ik_values": [float(v) for v in result.x[3:]],
        "controlled_ik_lower": [float(v) for v in joint_lower_np],
        "controlled_ik_upper": [float(v) for v in joint_upper_np],
        "min_controlled_joint_margin_rad": float(np.min(joint_margin)),
        "target_site_position": target_pos.tolist(),
        "target_grasp_center_position": target["grasp_center_position"].tolist(),
        "target_gripper_center_position": target["gripper_center_position"].tolist(),
        "target_virtual_center_position": target["gripper_center_position"].tolist(),
        "target_gripper_ee_position": target["gripper_ee_position"].tolist(),
        "target_parallel_jaw_position": target["parallel_jaw_position"].tolist(),
        "authored_grasp_quaternion_wxyz": target["grasp_quaternion_wxyz"],
        "target_quaternion_wxyz": quat_normalize_wxyz(target_quat_wxyz),
        "target_parallel_jaw_quaternion_wxyz": quat_normalize_wxyz(target["parallel_jaw_quaternion_wxyz"]),
        "target_gripper_center_quaternion_wxyz": quat_normalize_wxyz(target["gripper_center_quaternion_wxyz"]),
        "target_virtual_center_quaternion_wxyz": quat_normalize_wxyz(target["gripper_center_quaternion_wxyz"]),
        "target_quaternion_frame": target_site_name,
        "target_position_frame": target_site_name,
        "target_virtual_center_frame": side_cfg["center_site_name"],
        "site_position": site_pos.tolist(),
        "site_quaternion_wxyz": _quat_xyzw_to_wxyz(site_quat_xyzw),
        "site_to_authored_grasp_rotation_error_deg": math.degrees(
            float(
                np.linalg.norm(
                    (
                        R.from_quat(_quat_wxyz_to_xyzw(target["grasp_quaternion_wxyz"]))
                        * R.from_quat(site_quat_xyzw).inv()
                    ).as_rotvec()
                )
            )
        ),
        "position_error_m": pos_error,
        "rotation_error_deg": math.degrees(rot_error),
        "root_table_clearance_m": selected_clearance,
        "min_root_table_clearance_m": float(root_table_clearance_m) if table_constraint is not None else None,
        "root_yaw_facing_error_deg": math.degrees(selected_yaw_facing_error),
        "waist_roll_rad": selected_waist_roll,
        "waist_pitch_rad": selected_waist_pitch,
        "max_abs_waist_roll_pitch_rad": max(abs(selected_waist_roll), abs(selected_waist_pitch)),
        "max_waist_roll_rad": float(max_waist_roll_rad),
        "max_waist_pitch_rad": float(max_waist_pitch_rad),
        "table_constraint": None
        if table_constraint is None
        else {
            "name": table_constraint["name"],
            "position": np.asarray(table_constraint["position"], dtype=np.float64).tolist(),
            "size": np.asarray(table_constraint["size"], dtype=np.float64).tolist(),
            "approach_axis": int(table_constraint["approach_axis"]),
            "approach_sign": float(table_constraint["approach_sign"]),
            "edge_coord": float(table_constraint["edge_coord"]),
        },
        "root_seed_position": root_seed.tolist(),
        "root_seed_yaw_rad": float(yaw_seed),
        "least_squares_cost": float(result.cost),
        "least_squares_success": bool(result.success),
        "least_squares_message": str(result.message),
    }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-metadata", required=True)
    parser.add_argument("--target-object-name", default="pantene_bottle")
    parser.add_argument("--target-table-name", default=None)
    parser.add_argument("--target-frame-mode", default="parallel-jaw", choices=("parallel-jaw", "gripper-center"))
    parser.add_argument("--gripper-side", default="right", choices=("left", "right"))
    parser.add_argument("--robot-standoff", type=float, default=0.32)
    parser.add_argument("--root-table-clearance-m", type=float, default=0.28)
    parser.add_argument("--max-waist-roll-rad", type=float, default=0.16)
    parser.add_argument("--max-waist-pitch-rad", type=float, default=0.45)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    metadata = json.loads(Path(args.scene_metadata).read_text(encoding="utf-8"))
    result = solve_grasp_root_ik(
        metadata,
        target_object_name=args.target_object_name,
        target_table_name=args.target_table_name,
        target_frame_mode=args.target_frame_mode,
        gripper_side=args.gripper_side,
        robot_standoff=args.robot_standoff,
        root_table_clearance_m=args.root_table_clearance_m,
        max_waist_roll_rad=args.max_waist_roll_rad,
        max_waist_pitch_rad=args.max_waist_pitch_rad,
    )
    text = json.dumps(result, indent=2)
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        print(f"Saved grasp IK result: {output}")
    print(
        "IK root2d="
        f"({result['root_position'][0]:.4f}, {result['root_position'][1]:.4f}, yaw={result['root_yaw_rad']:.4f}), "
        f"site_error={result['position_error_m']:.4f}m/{result['rotation_error_deg']:.2f}deg, "
        f"min_margin={result['min_controlled_joint_margin_rad']:.4f}rad, "
        f"table_clearance={result['root_table_clearance_m']}, "
        f"yaw_face_error={result['root_yaw_facing_error_deg']:.2f}deg, "
        f"waist=({result['waist_roll_rad']:.3f}, {result['waist_pitch_rad']:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
