"""Shared G1 policy/body order and reference pose conversion."""
from pathlib import Path
import math
import mujoco
import numpy as np
from scripts.solve_grasp_root_ik_g1 import VLA_PICKER_DOF_INDEX, VLA_PICKER_DOF_NAMES


POLICY_DOF_NAMES = tuple(name for name in VLA_PICKER_DOF_NAMES if "wrist" not in name)

WRIST_DOF_NAMES = tuple(name for name in VLA_PICKER_DOF_NAMES if "wrist" in name)

POLICY_DOF_INDEX = {name: index for index, name in enumerate(POLICY_DOF_NAMES)}

WRIST_DOF_INDEX = {name: index for index, name in enumerate(WRIST_DOF_NAMES)}

G1_23DOF_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
)

def _quat_xyzw_to_rotvec(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    quat = quat / max(1e-12, float(np.linalg.norm(quat)))
    if quat[3] < 0:
        quat = -quat
    vector = quat[:3]
    vector_norm = float(np.linalg.norm(vector))
    if vector_norm < 1e-10:
        return 2.0 * vector
    angle = 2.0 * math.atan2(vector_norm, float(quat[3]))
    return vector * (angle / vector_norm)

def _split_full_dof(full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    policy = np.stack(
        [full[:, VLA_PICKER_DOF_INDEX[name]] for name in POLICY_DOF_NAMES], axis=1
    )
    wrists = np.stack(
        [full[:, VLA_PICKER_DOF_INDEX[name]] for name in WRIST_DOF_NAMES], axis=1
    )
    return policy.astype(np.float32), wrists.astype(np.float32)

def _build_pose_aa(
    root_quat_xyzw: np.ndarray,
    policy_dof: np.ndarray,
    scene_path: Path,
) -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    pose = np.zeros((len(policy_dof), len(G1_23DOF_BODY_NAMES) + 5, 3), dtype=np.float32)
    for frame, quat in enumerate(root_quat_xyzw):
        pose[frame, 0] = _quat_xyzw_to_rotvec(quat)
    for body_index, body_name in enumerate(G1_23DOF_BODY_NAMES[1:], start=1):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        joint_adr = int(model.body_jntadr[body_id])
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_adr)
        if joint_name not in POLICY_DOF_INDEX:
            continue
        axis = np.asarray(model.jnt_axis[joint_adr], dtype=np.float32)
        pose[:, body_index] = policy_dof[:, POLICY_DOF_INDEX[joint_name], None] * axis[None, :]
    return pose
