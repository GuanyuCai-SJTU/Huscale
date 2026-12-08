# Unified Robot Control Interface for HumanoidVerse
# Weiji Xie @ 2025.03.04

import json
import copy
import mujoco
import mujoco.viewer
import glfw
import os
import time
import signal
import sys
from pathlib import Path
import imageio
from PIL import Image, ImageDraw, ImageFont

import torch
from humanoidverse.deploy_gripper import URCIRobot
from humanoidverse.deploy.actuator_profile import clip_torques_to_actuator_limits
from humanoidverse.deploy_gripper.grasp_scene import (
    ALL_PAD_GEOMS,
    GROOT_EGO_CAMERA_NAME,
    LEFT_GRIPPER_CENTER_SITE_NAME,
    RIGHT_GRIPPER_CENTER_SITE_NAME,
    generate_grasp_scene,
)
from humanoidverse.deploy_gripper.reference_overrides import (
    RIGHT_GRIPPER_EE_OPENING_AXIS_LOCAL_INDEX_DEFAULT,
    gripper_center_quaternion_to_gripper_ee_quaternion_wxyz,
    gripper_center_quaternion_to_wrist_quaternion_wxyz,
    gripper_center_pose_to_gripper_ee_pose_wxyz,
    gripper_center_pose_to_tracking_pose_wxyz,
    gripper_center_pose_to_wrist_pose_wxyz,
    gripper_ee_pose_to_gripper_center_pose_wxyz,
    quat_normalize_wxyz,
    quat_wxyz_to_matrix,
    resolve_grasp_pose_default,
)
from humanoidverse.deploy_gripper.mujoco_replay import MujocoReplayRecorder
from scipy.spatial.transform import Rotation as R
import logging
from typing import Any, Dict, Optional, Tuple
from humanoidverse.utils.config_utils import *  # noqa: E402, F403
from loguru import logger
from humanoidverse.utils.helpers import np2torch, torch2np
from humanoidverse.utils.real.rotation_helper import *
from humanoidverse.utils.noise_tool import noise_process_dict, RadialPerturbation
# from description.robots.dtype import RobotExitException

import numpy as np
from humanoidverse.utils.extend_body import resolve_current_extend_rot_corrections_wxyz

from isaac_utils.rotations import (
    slerp,
    my_quat_rotate,
    calc_heading_quat,
    calc_heading_quat_inv,
    quat_mul,
    quat_rotate_inverse,
    xyzw_to_wxyz,
    wxyz_to_xyzw,
    get_euler_xyz_in_tensor,
    calc_yaw_heading_quat_inv
)


def wrap_to_pi_float(angles:float):
    angles %= 2*np.pi
    angles -= 2*np.pi * (angles > np.pi)
    return angles


def _truncate_filename_component(value: str, max_len: int = 80) -> str:
    value = str(value)
    if len(value) <= max_len:
        return value
    return value[:max_len].rstrip("_-")


def add_visual_capsule(scene, point1, point2, radius, rgba):
    """Adds one capsule to an mjvScene."""
    if scene.ngeom >= scene.maxgeom:
        return False
    scene.ngeom += 1  # increment ngeom
    # initialise a new capsule, add it to the scene using mjv_makeConnector
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom-1],
                        mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                        np.zeros(3), np.zeros(9), rgba.astype(np.float32))
    mujoco.mjv_connector(scene.geoms[scene.ngeom-1],
                            mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                            point1,
                            point2)
    return True


def add_visual_sphere(scene, point, radius, rgba):
    """Adds one sphere marker to an mjvScene."""
    if scene.ngeom >= scene.maxgeom:
        return False
    scene.ngeom += 1
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom - 1],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius], dtype=np.float64),
        np.asarray(point, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        rgba.astype(np.float32),
    )
    return True


def add_visual_box(scene, center, half_extents, rotation_matrix, rgba):
    """Adds one oriented box marker to an mjvScene."""
    if scene.ngeom >= scene.maxgeom:
        return False
    scene.ngeom += 1
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom - 1],
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(half_extents, dtype=np.float64),
        np.asarray(center, dtype=np.float64),
        np.asarray(rotation_matrix, dtype=np.float64).reshape(-1),
        rgba.astype(np.float32),
    )
    return True


def _normalize_marker_rgba(value, default):
    try:
        rgba = np.asarray(value, dtype=np.float32)
        if rgba.shape == (4,):
            return rgba
    except Exception:
        pass
    return np.asarray(default, dtype=np.float32)


RIGHT_GRIPPER_INNER_CONTACT_BODY_NAMES = {
    "narrow": (
        "op_r_hand_narrow1_Link",
        "op_r_hand_narrow2_Link",
        "op_r_hand_narrow3_Link",
        "op_r_hand_narrow_loop_Link",
    ),
    "wide": (
        "op_r_hand_wide1_Link",
        "op_r_hand_wide2_Link",
        "op_r_hand_wide3_Link",
        "op_r_hand_wide_loop_Link",
    ),
}

LEFT_GRIPPER_INNER_CONTACT_BODY_NAMES = {
    "narrow": (
        "op_l_hand_narrow1_Link",
        "op_l_hand_narrow2_Link",
        "op_l_hand_narrow3_Link",
        "op_l_hand_narrow_loop_Link",
    ),
    "wide": (
        "op_l_hand_wide1_Link",
        "op_l_hand_wide2_Link",
        "op_l_hand_wide3_Link",
        "op_l_hand_wide_loop_Link",
    ),
}

RIGHT_G1_GRIPPER_INNER_CONTACT_BODY_NAMES = {
    "narrow": (
        "right_hand_thumb_0_link",
        "right_hand_thumb_1_link",
        "right_hand_thumb_2_link",
    ),
    "wide": (
        "right_hand_index_0_link",
        "right_hand_index_1_link",
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ),
}

LEFT_G1_GRIPPER_INNER_CONTACT_BODY_NAMES = {
    "narrow": (
        "left_hand_thumb_0_link",
        "left_hand_thumb_1_link",
        "left_hand_thumb_2_link",
    ),
    "wide": (
        "left_hand_index_0_link",
        "left_hand_index_1_link",
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ),
}



__all__ = [name for name in globals() if not name.startswith('__')]
