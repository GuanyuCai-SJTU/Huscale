from __future__ import annotations

DEFAULT_DERIVED_PREGRASP_BACKOFF_M = 0.20
DEFAULT_DERIVED_PREGRASP_LIFT_M = 0.00

# The MuJoCo `*_gripper_ee` site remains the raw physical gripper-pad frame.
# The calibrated `*_gripper_center` frame is the user-facing canonical grasp
# frame used by scene metadata / IK / Kimodo.  Its position is placed at the
# visible gap center between the two fingers.  Both hands should expose the
# same user-facing grasp-frame orientation in the default pose, so the authored
# grasp mapping is shared while each hand keeps its own fixed local quaternion
# relative to `op_*_base_link`.
GRIPPER_EE_FROM_OP_BASE_LOCAL_DEFAULT = (
    0.0,
    0.0,
    0.0845,
)
GRIPPER_FRAME_QUAT_WXYZ_DEFAULT = (
    0.004648453,
    0.7070902,
    -0.004648057,
    0.7070928,
)

# Authored grasp frame convention:
#   +X = jaw-opening axis
#   +Y = finger vertical axis
#   +Z = approach / finger-forward axis
#
# User-calibrated virtual-center target mapping:
#   center.x <- -grasp.x
#   center.y <- -grasp.z
#   center.z <- -grasp.y
RIGHT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT = (
    (-1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, -1.0, 0.0),
)
LEFT_AUTHORED_GRASP_TO_GRIPPER_CENTER_FRAME_ROT = (
    (-1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, -1.0, 0.0),
)

RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT = (
    0.7117397580,
    -0.0000014980,
    -0.0000011020,
    0.7024432480,
)
LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT = (
    0.7024423510,
    -0.0000085051,
    0.0011276493,
    -0.7117397500,
)

# The virtual-center origin is moved outward into the visible gap between the
# fingers.  For the current Adam hand geometry that coincides with the
# calibrated ee-site position, so the ee/center positional offset is zero and
# only the frame orientation differs.
RIGHT_GRIPPER_CENTER_FROM_OP_BASE_LOCAL_DEFAULT = GRIPPER_EE_FROM_OP_BASE_LOCAL_DEFAULT
LEFT_GRIPPER_CENTER_FROM_OP_BASE_LOCAL_DEFAULT = GRIPPER_EE_FROM_OP_BASE_LOCAL_DEFAULT

RIGHT_GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT = (
    0.0,
    0.0,
    0.0,
)
LEFT_GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT = (
    0.0,
    0.0,
    0.0,
)

RIGHT_GRIPPER_EE_FROM_CENTER_LOCAL_DEFAULT = (
    0.0,
    0.0,
    0.0,
)
LEFT_GRIPPER_EE_FROM_CENTER_LOCAL_DEFAULT = (
    0.0,
    0.0,
    0.0,
)

# Backward-compatible aliases for existing right-hand-centric callers.
GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT = RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT = RIGHT_GRIPPER_CENTER_FROM_EE_LOCAL_DEFAULT

RIGHT_GRIPPER_CENTER_SITE_NAME = "right_gripper_center"
LEFT_GRIPPER_CENTER_SITE_NAME = "left_gripper_center"
RIGHT_GRIPPER_EE_SITE_NAME = "right_gripper_ee"
LEFT_GRIPPER_EE_SITE_NAME = "left_gripper_ee"


# G1 hand / skeleton grasp-frame calibration.
#
# These constants were fixed from the 2026-07-30 visual calibration:
#   skeleton hand-roll endpoint -> virtual grasp center -> target grasp pose.
# Keep all G1 gripper-center rotation biases here so the web/manual-route
# planner, offline dataset generator, and calibration viewer cannot drift apart.
G1_HAND_ROLL_FROM_WRIST_YAW_LOCAL_KIMODO = (
    0.0,
    0.0,
    0.1,
)

# The G1 Kimodo hand-roll endpoint is not a sagittal mirror of the MuJoCo
# wrist-yaw frame.  Apply this after converting the mirrored physical left
# gripper-center site to Kimodo coordinates.  The terminal IK and the motion
# server's deterministic wrist overwrite then target the same physical grasp
# pocket as the established right-hand policy.
G1_LEFT_VIRTUAL_CENTER_FROM_HAND_ROLL_OFFSET_CORRECTION_KIMODO = (
    0.02466331,
    0.00013810,
    -0.01600376,
)

# Fixed hand-roll -> virtual grasp-center rotation in the scene/default
# coordinate convention.  This removes the G1 default-pose hand pitch from the
# mapping instead of treating that pitch as a real grasp-axis bias:
#   C_scene = R_skeleton_hand_roll_default.T
#             @ (R_mujoco_gripper_center_default @ Ry(-90deg) @ Rx(180deg))
G1_SKELETON_VIRTUAL_CENTER_ROTATION_FROM_HAND_ROLL_SCENE = (
    (0.9999135749, 0.0131469665, -0.0000036732),
    (-0.0115063558, 0.8749990754, -0.4839878323),
    (-0.0063597578, 0.4839460459, 0.8750747272),
)

# Same fixed hand-roll -> virtual grasp-center rotation after changing basis
# from scene/default (+Z up, +X forward) to Kimodo (+Y up, +Z forward):
#   C_kimodo = scene_to_kimodo @ C_scene @ scene_to_kimodo.T
G1_SKELETON_VIRTUAL_CENTER_ROTATION_FROM_HAND_ROLL_KIMODO = (
    (0.8749990754, -0.4839878323, -0.0115063558),
    (0.4839460459, 0.8750747272, -0.0063597578),
    (0.0131469665, -0.0000036732, 0.9999135749),
)

# Reflection across the scene sagittal plane is reflection across Kimodo X.
_G1_KIMODO_SAGITTAL_REFLECTION = (-1.0, 1.0, 1.0)
G1_LEFT_SKELETON_VIRTUAL_CENTER_ROTATION_FROM_HAND_ROLL_KIMODO = tuple(
    tuple(
        _G1_KIMODO_SAGITTAL_REFLECTION[row]
        * G1_SKELETON_VIRTUAL_CENTER_ROTATION_FROM_HAND_ROLL_KIMODO[row][col]
        * _G1_KIMODO_SAGITTAL_REFLECTION[col]
        for col in range(3)
    )
    for row in range(3)
)

# Target grasp pose: horizontal authored target frame postmultiplied by Rx(-90deg).
G1_SKELETON_VIRTUAL_TARGET_ROTATION_FROM_HORIZONTAL_GRASP = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
)

# Calibration viewer: MuJoCo hand mesh gripper-center frame postmultiplied by
# Ry(-90deg) and then by the rotated/local Rx(180deg).
G1_MUJOCO_GRIPPER_CENTER_TO_SKELETON_VIRTUAL_CENTER_ROT = (
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
    (1.0, 0.0, 0.0),
)
