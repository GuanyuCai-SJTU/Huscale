"""Pure object-pose grasp geometry for G1 round-trip tasks."""

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from humanoidverse.deploy_gripper.reference_overrides import (
    G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    matrix_to_quat_wxyz,
    quat_normalize_wxyz,
    quat_wxyz_to_matrix,
)


def left_robot_right_palm_grasp_center_quaternion_wxyz(
    root_yaw_rad: float,
) -> list[float]:
    """Calibrate the left virtual-center rotation for a robot-right palm.

    This helper changes only the endpoint rotation. Opposite-side position
    mirroring is handled separately and has no empirical offset parameter.
    """

    root_yaw = float(root_yaw_rad)
    if not np.isfinite(root_yaw):
        raise ValueError("left palm-right grasp requires a finite root yaw")
    desired_wrist_rotation = sRot.from_euler("z", root_yaw).as_matrix()
    center_from_wrist_rotation = quat_wxyz_to_matrix(
        G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
    )
    return quat_normalize_wxyz(
        matrix_to_quat_wxyz(
            desired_wrist_rotation @ center_from_wrist_rotation
        )
    )


def left_robot_right_palm_authored_roll_grasp_center_quaternion_wxyz(
    root_yaw_rad: float,
    authored_center_quaternion_wxyz: Any,
    *,
    max_abs_twist_deg: float = 0.0,
) -> list[float]:
    """Keep the left palm robot-right with optional authored finger roll.

    The scene grasp is authored for the right-hand pickup on the near side of
    the table.  The left hand approaches the identical upright asset from the
    opposite side, so first rotate that world frame by 180 degrees about Z.
    Express the result as a left-wrist rotation in the robot frame and retain
    only its twist about wrist-local Y.  That axis is the palm normal: applying
    its twist to the canonical palm-right wrist preserves the palm direction.
    The production default deliberately retains no twist: an upright bottle
    must enter the left fingers in the same canonical wrist frame on every
    rollout instead of inheriting an orientation from another grasp.  A caller
    may request a bounded authored twist only for an explicit experiment.
    """

    root_yaw = float(root_yaw_rad)
    twist_limit_deg = float(max_abs_twist_deg)
    authored_quaternion = np.asarray(
        quat_normalize_wxyz(authored_center_quaternion_wxyz), dtype=np.float64
    )
    if (
        not np.isfinite(root_yaw)
        or not np.isfinite(twist_limit_deg)
        or twist_limit_deg < 0.0
        or authored_quaternion.shape != (4,)
        or not np.isfinite(authored_quaternion).all()
    ):
        raise ValueError(
            "left authored-roll palm-right grasp requires finite yaw/quaternion"
        )

    root_rotation = sRot.from_euler("z", root_yaw).as_matrix()
    opposite_side_rotation = sRot.from_euler("z", np.pi).as_matrix()
    authored_center_rotation = quat_wxyz_to_matrix(authored_quaternion)
    center_from_wrist_rotation = quat_wxyz_to_matrix(
        G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
    )
    authored_wrist_in_root = (
        root_rotation.T
        @ opposite_side_rotation
        @ authored_center_rotation
        @ center_from_wrist_rotation.T
    )

    authored_wrist_quaternion_xyzw = sRot.from_matrix(
        authored_wrist_in_root
    ).as_quat()
    palm_axis_twist_xyzw = np.asarray(
        [0.0, authored_wrist_quaternion_xyzw[1], 0.0,
         authored_wrist_quaternion_xyzw[3]],
        dtype=np.float64,
    )
    twist_norm = float(np.linalg.norm(palm_axis_twist_xyzw))
    if twist_norm < 1.0e-8:
        authored_twist_rad = 0.0
    else:
        palm_axis_twist_xyzw /= twist_norm
        authored_twist_rad = float(
            2.0
            * np.arctan2(
                palm_axis_twist_xyzw[1], palm_axis_twist_xyzw[3]
            )
        )
        authored_twist_rad = float(
            (authored_twist_rad + np.pi) % (2.0 * np.pi) - np.pi
        )
    twist_limit_rad = float(np.deg2rad(twist_limit_deg))
    retained_twist_rad = float(
        np.clip(authored_twist_rad, -twist_limit_rad, twist_limit_rad)
    )
    desired_wrist_rotation = (
        root_rotation
        @ sRot.from_euler("y", retained_twist_rad).as_matrix()
    )
    return quat_normalize_wxyz(
        matrix_to_quat_wxyz(
            desired_wrist_rotation @ center_from_wrist_rotation
        )
    )


def opposite_side_grasp_center_position(
    object_position: Any,
    right_authored_grasp_position: Any,
    *,
    approach_axis: int,
) -> np.ndarray:
    """Mirror the proven right grasp point for an opposite-side left pickup.

    The grasp annotation is authored from the first (right-hand) approach side.
    When the robot approaches the same upright asset from the opposite table
    side, reflect only that approach-axis component about the live object
    center. This is exact task geometry, not an empirical contact offset.
    """

    object_position_np = np.asarray(object_position, dtype=np.float64)
    authored_position_np = np.asarray(
        right_authored_grasp_position, dtype=np.float64
    )
    if (
        object_position_np.shape != (3,)
        or authored_position_np.shape != (3,)
        or not np.isfinite(object_position_np).all()
        or not np.isfinite(authored_position_np).all()
    ):
        raise ValueError("opposite-side grasp positions must be finite XYZ values")
    axis = int(approach_axis)
    if axis not in (0, 1):
        raise ValueError("opposite-side grasp approach_axis must be 0 or 1")
    mirrored_position = authored_position_np.copy()
    mirrored_position[axis] = (
        2.0 * object_position_np[axis] - authored_position_np[axis]
    )
    return mirrored_position


def fallen_bottle_topdown_grasp_center_pose(
    object_position: Any,
    object_quaternion_wxyz: Any,
    *,
    center_height_offset_m: float = 0.03,
    long_axis_yaw_offset_deg: float = 0.0,
) -> tuple[np.ndarray, list[float]]:
    """Build a top-down center pose aligned to a fallen bottle's long axis."""

    object_position_np = np.asarray(object_position, dtype=np.float64)
    object_quaternion_np = np.asarray(
        quat_normalize_wxyz(object_quaternion_wxyz), dtype=np.float64
    )
    if object_position_np.shape != (3,) or not np.isfinite(object_position_np).all():
        raise ValueError("fallen-bottle object position must contain three finite values")
    object_rotation = sRot.from_quat(object_quaternion_np[[1, 2, 3, 0]])
    long_axis_world = object_rotation.apply(np.asarray([0.0, 0.0, 1.0]))
    long_axis_xy = np.asarray(long_axis_world[:2], dtype=np.float64)
    long_axis_xy_norm = float(np.linalg.norm(long_axis_xy))
    if long_axis_xy_norm < 1e-4:
        raise ValueError("top-down fallen-bottle grasp requires a horizontal long axis")
    long_axis_xy /= long_axis_xy_norm
    yaw = float(
        np.arctan2(long_axis_xy[1], long_axis_xy[0])
        + np.deg2rad(float(long_axis_yaw_offset_deg))
    )
    local_x_world = np.asarray([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
    local_z_world = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    local_y_world = np.cross(local_z_world, local_x_world)
    local_y_world /= float(np.linalg.norm(local_y_world))
    center_rotation = np.column_stack(
        [local_x_world, local_y_world, local_z_world]
    )
    center_quaternion_xyzw = sRot.from_matrix(center_rotation).as_quat()
    center_position = object_position_np + np.asarray(
        [0.0, 0.0, float(center_height_offset_m)], dtype=np.float64
    )
    return center_position, center_quaternion_xyzw[[3, 0, 1, 2]].tolist()
