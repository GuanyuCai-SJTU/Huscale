#!/usr/bin/env python3
"""Build Manual Route exact constraints from an automatically planned 2D root route."""

from __future__ import annotations

import argparse
import inspect
import copy
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

KIMODO_SRC = Path(os.environ.get("KIMODO_SRC", str(REPO_ROOT / "assets/kinematics")))
if KIMODO_SRC.is_dir() and str(KIMODO_SRC) not in sys.path:
    sys.path.insert(0, str(KIMODO_SRC))

from humanoidverse.deploy_gripper.route_planner_2d import (  # noqa: E402
    PlanarPose,
    load_scene_metadata,
    plan_scene_route,
    quat_wxyz_to_yaw,
    scene_obstacles_from_metadata,
)
from humanoidverse.deploy_gripper.reference_overrides import (  # noqa: E402
    gripper_center_pose_to_gripper_ee_pose_wxyz,
    gripper_center_pose_to_tracking_pose_wxyz,
    gripper_center_pose_to_wrist_pose_wxyz,
    gripper_center_quaternion_to_gripper_ee_quaternion_wxyz,
    gripper_center_quaternion_to_wrist_quaternion_wxyz,
    quat_normalize_wxyz,
    resolve_grasp_pose_default,
)


def _repo_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def apply_roundtrip_default_shoulder_roll_lift(
    default_pose: dict[str, Any],
    lift_rad: float,
) -> dict[str, Any]:
    """Raise both arms in the task default without changing global pose assets."""

    adjusted = copy.deepcopy(default_pose)
    lift_rad = float(lift_rad)
    if not np.isfinite(lift_rad):
        raise ValueError("ROUNDTRIP_DEFAULT_SHOULDER_ROLL_LIFT_RAD must be finite")
    marker = adjusted.get("roundtrip_default_pose_adjustment")
    if isinstance(marker, dict) and bool(marker.get("applied", False)):
        applied_rad = float(marker.get("shoulder_roll_lift_rad", 0.0))
        if not math.isclose(applied_rad, lift_rad, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "roundtrip default pose already has a different shoulder-roll lift: "
                f"applied={applied_rad}, requested={lift_rad}"
            )
        return adjusted
    if abs(lift_rad) <= 1e-12:
        return adjusted

    names = [str(name) for name in adjusted.get("skeleton_bone_order_names", [])]
    local_rotations = np.asarray(adjusted.get("local_joints_rot"), dtype=np.float64)
    if local_rotations.shape != (len(names), 3, 3):
        raise ValueError(
            "roundtrip default pose has inconsistent skeleton rotations: "
            f"names={len(names)}, rotations={local_rotations.shape}"
        )
    for bone_name, signed_delta in (
        ("left_shoulder_roll_skel", lift_rad),
        ("right_shoulder_roll_skel", -lift_rad),
    ):
        if bone_name not in names:
            raise ValueError(f"roundtrip default pose is missing {bone_name}")
        bone_index = names.index(bone_name)
        delta_rotation = R.from_rotvec([0.0, 0.0, signed_delta]).as_matrix()
        local_rotations[bone_index] = local_rotations[bone_index] @ delta_rotation
    adjusted["local_joints_rot"] = local_rotations.astype(float).tolist()
    adjusted["roundtrip_default_pose_adjustment"] = {
        "applied": True,
        "shoulder_roll_lift_rad": lift_rad,
        "left_shoulder_roll_delta_rad": lift_rad,
        "right_shoulder_roll_delta_rad": -lift_rad,
        "scope": "g1_bottle_roundtrip",
    }
    return adjusted


def _pose_from_values(values: list[float] | tuple[float, ...], *, label: str) -> PlanarPose:
    if len(values) != 3:
        raise ValueError(f"{label} must contain exactly x y yaw_rad")
    return PlanarPose(float(values[0]), float(values[1]), float(values[2]))


def _start_pose_from_metadata(metadata: dict[str, Any]) -> PlanarPose:
    root = metadata.get("robot_state", {}).get("root", {})
    position = [float(v) for v in root.get("position", [0.0, 0.0, 0.0])]
    if len(position) < 2:
        raise ValueError("metadata robot_state.root.position must contain at least x/y")
    yaw = quat_wxyz_to_yaw(root.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
    return PlanarPose(float(position[0]), float(position[1]), float(yaw))


def parse_args() -> argparse.Namespace:
    sonic_omni_route = any(
        str(os.environ.get(name, "")).strip().lower()
        in {"1", "true", "yes", "on"}
        for name in ("G1_SONIC_AUTO_ROUTE_ENABLED", "G1_SONIC_NAVIGATION_ENABLED")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-metadata", required=True, help="Scene metadata JSON used for obstacle extraction")
    parser.add_argument(
        "--start",
        type=float,
        nargs=3,
        metavar=("X", "Y", "YAW"),
        default=None,
        help="Start root pose in scene XY plus yaw radians. Defaults to metadata robot_state.root.",
    )
    parser.add_argument(
        "--goal",
        type=float,
        nargs=3,
        metavar=("X", "Y", "YAW"),
        required=True,
        help="Goal root pose in scene XY plus yaw radians.",
    )
    parser.add_argument(
        "--path-waypoints",
        type=float,
        nargs="*",
        default=None,
        metavar="XY",
        help="Optional explicit interior scene-XY waypoints; bypasses the 2D planner.",
    )
    parser.add_argument("--output", type=Path, default=Path("logs/kimodo_planner/auto_route_constraints.json"))
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--kimodo-device", default=os.environ.get("KIMODO_DEVICE"))
    parser.add_argument("--default-pose-path", type=Path, default=None)
    parser.add_argument("--target-object-name", default="pantene_bottle")
    parser.add_argument("--gripper-side", choices=("left", "right"), default="right")
    parser.add_argument(
        "--carry-only",
        action="store_true",
        help="Export dense full-body route constraints without terminal hand IK.",
    )
    parser.add_argument(
        "--preserve-start-pose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Preserve --start position and yaw as the native Manual Route start pose "
            "for globally consistent closed-loop Auto Route planning."
        ),
    )
    parser.add_argument("--planner-only", action="store_true", help="Only plan the 2D route; do not build constraints")
    parser.add_argument(
        "--required-via-points", type=float, nargs="+", default=None,
        help="Required world-XY pairs; search a collision-safe route between them.",
    )
    parser.add_argument(
        "--allow-start-inside-obstacles",
        action="store_true",
        help=(
            "Permit only the first explicitly authored retreat segment to exit "
            "an inflated obstacle envelope. The start must remain outside the "
            "physical obstacle and the retreat must monotonically leave it."
        ),
    )
    parser.add_argument(
        "--allow-goal-inside-obstacles",
        action="store_true",
        help=(
            "Calibration-preview only: exempt obstacle proxies containing the "
            "authored goal. Other route obstacles remain collision checked."
        ),
    )
    parser.add_argument(
        "--generated-root-collision-diagnostics-only",
        action="store_true",
        help=(
            "Calibration-preview only: record generated SONIC root clearance "
            "violations but let MuJoCo physical collision determine the outcome."
        ),
    )
    parser.add_argument("--grid-resolution-m", type=float, default=0.08)
    parser.add_argument("--robot-radius-m", type=float, default=0.18)
    parser.add_argument(
        "--safety-margin-m",
        type=float,
        default=(
            float(os.environ.get("G1_SONIC_ROUTE_SAFETY_MARGIN_M", "0.06"))
            if sonic_omni_route
            else 0.03
        ),
        help=(
            "Global-route obstacle margin. SONIC mode includes an additional "
            "pelvis-sway/tracking envelope by default."
        ),
    )
    parser.add_argument("--robot-z-min", type=float, default=0.02)
    parser.add_argument("--robot-z-max", type=float, default=1.45)
    parser.add_argument("--bounds-margin-m", type=float, default=1.0)
    parser.add_argument(
        "--heading-handle-m", type=float, default=0.0 if sonic_omni_route else 0.35
    )
    parser.add_argument(
        "--terminal-straight-m", type=float, default=0.0 if sonic_omni_route else 0.80
    )
    parser.add_argument(
        "--terminal-turn-table-clearance-m",
        type=float,
        default=0.0 if sonic_omni_route else 0.55,
    )
    parser.add_argument(
        "--terminal-straight-max-m",
        type=float,
        default=0.0 if sonic_omni_route else 1.60,
    )
    parser.add_argument(
        "--min-turning-radius-m",
        type=float,
        default=(
            0.0
            if sonic_omni_route
            else float(os.environ.get("AUTO_ROUTE_MIN_TURNING_RADIUS_M", "0.25"))
        ),
    )
    parser.add_argument(
        "--terminal-heading-settle-m",
        type=float,
        default=(
            0.0
            if sonic_omni_route
            else float(os.environ.get("AUTO_ROUTE_TERMINAL_HEADING_SETTLE_M", "0.15"))
        ),
    )
    parser.add_argument("--anchor-min-distance-m", type=float, default=0.20)
    parser.add_argument("--anchor-target-distance-m", type=float, default=0.40)
    parser.add_argument("--anchor-max-distance-m", type=float, default=0.75)
    parser.add_argument(
        "--terminal-body-facing-yaw-offset-rad",
        type=float,
        default=0.0,
        help=(
            "Optional Kimodo-space root-yaw offset held after Auto Route "
            "translation ends. The hold remains inside the full-body route "
            "constraints and does not change the 2D path."
        ),
    )
    parser.add_argument(
        "--terminal-body-facing-hold-frames",
        type=int,
        default=0,
        help="Frames used for the optional post-arrival Auto Route facing hold.",
    )
    parser.add_argument(
        "--initial-stationary-hold-frames",
        type=int,
        default=0,
        help=(
            "Hard-lock the preserved native Auto Route start pose through this "
            "frame, eliminating unconstrained startup motion."
        ),
    )
    parser.add_argument(
        "--interpolate-upper-body-between-fullbody-keys",
        action="store_true",
        help=(
            "Use the native full-body Auto Route keyframes as interpolation "
            "knots for waist, arms and wrists while preserving generated "
            "root/leg locomotion between those knots."
        ),
    )
    parser.add_argument("--output-json", action="store_true")
    return parser.parse_args()


def _load_dataset_helpers(args: argparse.Namespace) -> Any:
    import scripts.generate_g1_motion_dataset as dataset

    if args.default_pose_path is not None:
        dataset.DEFAULT_POSE = _repo_path(args.default_pose_path)
        dataset._MANUAL_ROUTE_EXACT_CONTEXT = None
    if args.kimodo_device:
        os.environ["KIMODO_DEVICE"] = str(args.kimodo_device)
    return dataset


def _scene_object_by_name(metadata: dict[str, Any], object_name: str) -> dict[str, Any]:
    target_name = str(object_name).strip()
    if not target_name:
        raise ValueError("--target-object-name must not be empty")
    objects = metadata.get("scene_graph", {}).get("objects", [])
    if isinstance(objects, list):
        for scene_object in objects:
            if isinstance(scene_object, dict) and str(scene_object.get("name", "") or "") == target_name:
                return scene_object
    raise ValueError(f"scene metadata does not contain object {target_name!r}")


def _append_terminal_body_facing_hold(
    payload: list[dict[str, Any]],
    *,
    yaw_offset_rad: float,
    hold_frames: int,
    total_frames: int,
) -> dict[str, Any] | None:
    """Append a stationary facing hold to a carry-only Auto Route constraint.

    Kimodo and the retargeted G1 model have different rest-facing conventions.
    Keeping this correction in the full-body route constraint makes the final
    facing hold part of Auto Route while leaving the collision-planned XY path
    intact. A nonzero offset can optionally blend to another terminal facing.
    """

    yaw_offset_rad = float(yaw_offset_rad)
    if int(hold_frames) <= 0:
        return None
    if not np.isfinite(yaw_offset_rad):
        raise ValueError("--terminal-body-facing-yaw-offset-rad must be finite")
    if not payload:
        raise ValueError("terminal body turn requires a non-empty constraints payload")
    fullbody = next(
        (
            item
            for item in payload
            if isinstance(item, dict) and item.get("type") == "fullbody"
        ),
        None,
    )
    if fullbody is None:
        raise ValueError("terminal body turn requires a fullbody constraint")
    frames = [int(value) for value in fullbody.get("frame_indices", [])]
    local = np.asarray(fullbody.get("local_joints_rot", []), dtype=np.float64)
    roots = np.asarray(fullbody.get("root_positions", []), dtype=np.float64)
    if (
        not frames
        or local.ndim != 3
        or roots.ndim != 2
        or local.shape[0] != len(frames)
        or roots.shape[0] != len(frames)
        or local.shape[1] < 1
    ):
        raise ValueError("terminal body turn found an invalid fullbody payload")

    source = fullbody.get("source")
    if not isinstance(source, dict):
        source = {}
        fullbody["source"] = source
    root_end_frame = int(source.get("manual_route_root_end_frame", frames[-1]))
    final_frame = max(root_end_frame, int(total_frames) - 1)
    available_frames = final_frame - root_end_frame
    if available_frames < 1:
        raise ValueError(
            "terminal body turn needs at least one frame after Auto Route translation"
        )
    hold_frames = min(max(1, int(hold_frames)), available_frames)
    hold_end_frame = root_end_frame + hold_frames

    terminal_index = max(
        (index for index, frame in enumerate(frames) if frame <= root_end_frame),
        default=len(frames) - 1,
    )
    terminal_pose = local[terminal_index].copy()
    terminal_root = roots[terminal_index].copy()
    terminal_yaw = float(source.get("terminal_yaw_kimodo_rad", 0.0) or 0.0)
    source_rotation = R.from_euler("y", terminal_yaw)
    target_yaw = terminal_yaw + yaw_offset_rad
    target_rotation = R.from_euler("y", target_yaw)
    # A stationary arrival must remain stationary on every generated frame.
    # Sparse 15-frame anchors still allowed diffusion to swing an elbow past
    # its physical limit between anchors, so make the native Auto Route hold a
    # dense full-body constraint rather than repairing the exported motion.
    hold_sample_frames = np.arange(
        root_end_frame,
        hold_end_frame + 1,
        dtype=np.int64,
    )
    hold_alpha = (
        (hold_sample_frames.astype(np.float64) - float(root_end_frame))
        / float(hold_frames)
    )
    hold_rotations = Slerp(
        [0.0, 1.0], R.concatenate([source_rotation, target_rotation])
    )(hold_alpha).as_rotvec()

    by_frame: dict[int, tuple[np.ndarray, np.ndarray]] = {
        int(frame): (local[index].copy(), roots[index].copy())
        for index, frame in enumerate(frames)
        if int(frame) <= root_end_frame
    }
    for frame, root_rotvec in zip(hold_sample_frames, hold_rotations, strict=True):
        pose = terminal_pose.copy()
        pose[0] = root_rotvec
        by_frame[int(frame)] = (pose, terminal_root.copy())
    if hold_end_frame < final_frame:
        pose = terminal_pose.copy()
        pose[0] = target_rotation.as_rotvec()
        by_frame[final_frame] = (pose, terminal_root.copy())

    sorted_frames = sorted(by_frame)
    fullbody["frame_indices"] = sorted_frames
    fullbody["local_joints_rot"] = [
        by_frame[frame][0].astype(float).tolist() for frame in sorted_frames
    ]
    fullbody["root_positions"] = [
        by_frame[frame][1].astype(float).tolist() for frame in sorted_frames
    ]
    if fullbody.get("smooth_root_2d") is not None:
        # Kimodo's FullBodyConstraint requires one root2d sample per frame.
        # root_positions use [kimodo_x, height, kimodo_z].
        fullbody["smooth_root_2d"] = [
            [
                float(by_frame[frame][1][0]),
                float(by_frame[frame][1][2]),
            ]
            for frame in sorted_frames
        ]
    source["manual_route_fullbody_constraint_frames"] = sorted_frames
    source["manual_route_fullbody_constraint_count"] = len(sorted_frames)
    source["manual_route_terminal_body_facing_hold"] = True
    source["manual_route_terminal_body_facing_hold_start_frame"] = root_end_frame
    source["manual_route_terminal_body_facing_hold_end_frame"] = final_frame
    source["manual_route_terminal_body_yaw_start_kimodo_rad"] = terminal_yaw
    source["manual_route_terminal_body_yaw_target_kimodo_rad"] = target_yaw
    source["manual_route_terminal_body_yaw_offset_rad"] = yaw_offset_rad
    return {
        "enabled": True,
        "start_frame": root_end_frame,
        "facing_target_frame": hold_end_frame,
        "hold_end_frame": final_frame,
        "start_yaw_kimodo_rad": terminal_yaw,
        "target_yaw_kimodo_rad": target_yaw,
        "yaw_offset_rad": yaw_offset_rad,
        "constraint_frames": [int(value) for value in hold_sample_frames],
    }


def _prepend_initial_stationary_hold(
    payload: list[dict[str, Any]],
    *,
    hold_frames: int,
) -> dict[str, Any] | None:
    """Hard-lock the native Auto Route standing pose through route startup."""

    hold_frames = max(0, int(hold_frames))
    if hold_frames <= 0:
        return None
    fullbody = next(
        (
            item
            for item in payload
            if isinstance(item, dict) and item.get("type") == "fullbody"
        ),
        None,
    )
    if fullbody is None:
        raise ValueError("initial stationary hold requires a fullbody constraint")
    frames = [int(value) for value in fullbody.get("frame_indices", [])]
    local = np.asarray(fullbody.get("local_joints_rot", []), dtype=np.float64)
    roots = np.asarray(fullbody.get("root_positions", []), dtype=np.float64)
    if (
        not frames
        or local.ndim != 3
        or roots.ndim != 2
        or local.shape[0] != len(frames)
        or roots.shape[0] != len(frames)
    ):
        raise ValueError("initial stationary hold found an invalid fullbody payload")

    first_index = int(np.argmin(frames))
    first_local = local[first_index].copy()
    first_root = roots[first_index].copy()
    by_frame: dict[int, tuple[np.ndarray, np.ndarray]] = {
        int(frame): (local[index].copy(), roots[index].copy())
        for index, frame in enumerate(frames)
        if int(frame) > hold_frames
    }
    for frame in range(0, hold_frames + 1):
        by_frame[frame] = (first_local.copy(), first_root.copy())
    sorted_frames = sorted(by_frame)
    fullbody["frame_indices"] = sorted_frames
    fullbody["local_joints_rot"] = [
        by_frame[frame][0].astype(float).tolist() for frame in sorted_frames
    ]
    fullbody["root_positions"] = [
        by_frame[frame][1].astype(float).tolist() for frame in sorted_frames
    ]
    if fullbody.get("smooth_root_2d") is not None:
        fullbody["smooth_root_2d"] = [
            [float(by_frame[frame][1][0]), float(by_frame[frame][1][2])]
            for frame in sorted_frames
        ]
    source = fullbody.get("source")
    if not isinstance(source, dict):
        source = {}
        fullbody["source"] = source
    source["manual_route_initial_stationary_hold"] = True
    source["manual_route_initial_stationary_hold_end_frame"] = hold_frames
    source["manual_route_fullbody_constraint_frames"] = sorted_frames
    source["manual_route_fullbody_constraint_count"] = len(sorted_frames)
    return {
        "enabled": True,
        "frame_range": [0, hold_frames + 1],
        "constraint_frames": list(range(0, hold_frames + 1)),
    }


def _runtime_reference_target_from_metadata(
    metadata: dict[str, Any],
    *,
    object_name: str,
    gripper_side: str = "right",
) -> dict[str, Any]:
    """Mirror Mujoco.get_reference_override_target() for offline constraint builds."""

    scene_object = _scene_object_by_name(metadata, object_name)
    pose = scene_object.get("pose", {})
    object_pos = [float(v) for v in pose.get("position", [0.0, 0.0, 0.0])]
    object_quat_wxyz = quat_normalize_wxyz(pose.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
    reference_profile = "g1"
    grasp_pose = resolve_grasp_pose_default(
        scene_object,
        object_pos,
        object_quat_wxyz,
        hand=gripper_side,
        reference_profile=reference_profile,
    )
    if grasp_pose is None:
        raise ValueError(f"scene object {object_name!r} has no grasp_pose")

    grasp_center_pos = grasp_pose["world_grasp_position"]
    pregrasp_center_pos = grasp_pose["world_pregrasp_position"]
    authored_grasp_quat_wxyz = grasp_pose["world_quaternion_wxyz"]
    grasp_center_quat_wxyz = grasp_pose.get("world_gripper_center_quaternion_wxyz")
    grasp_ee_quat_wxyz = grasp_pose.get("world_gripper_ee_quaternion_wxyz")
    if grasp_center_quat_wxyz is not None:
        grasp_ee_pos = gripper_center_pose_to_gripper_ee_pose_wxyz(
            grasp_center_pos,
            grasp_center_quat_wxyz,
            hand=gripper_side,
            reference_profile=reference_profile,
        )
        grasp_tracking_pos = gripper_center_pose_to_tracking_pose_wxyz(
            grasp_center_pos,
            grasp_center_quat_wxyz,
            hand=gripper_side,
            reference_profile=reference_profile,
        )
        grasp_wrist_pos = gripper_center_pose_to_wrist_pose_wxyz(
            grasp_center_pos,
            grasp_center_quat_wxyz,
            hand=gripper_side,
            reference_profile=reference_profile,
        )
        pregrasp_ee_pos = (
            gripper_center_pose_to_gripper_ee_pose_wxyz(
                pregrasp_center_pos,
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
            if pregrasp_center_pos is not None
            else None
        )
        pregrasp_tracking_pos = (
            gripper_center_pose_to_tracking_pose_wxyz(
                pregrasp_center_pos,
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
            if pregrasp_center_pos is not None
            else None
        )
        pregrasp_wrist_pos = (
            gripper_center_pose_to_wrist_pose_wxyz(
                pregrasp_center_pos,
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
            if pregrasp_center_pos is not None
            else None
        )
        if grasp_ee_quat_wxyz is None:
            grasp_ee_quat_wxyz = gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
        grasp_wrist_quat_wxyz = gripper_center_quaternion_to_wrist_quaternion_wxyz(
            grasp_center_quat_wxyz,
            hand=gripper_side,
            reference_profile=reference_profile,
        )
    else:
        grasp_ee_pos = grasp_center_pos
        grasp_tracking_pos = grasp_center_pos
        grasp_wrist_pos = grasp_center_pos
        pregrasp_ee_pos = pregrasp_center_pos
        pregrasp_tracking_pos = pregrasp_center_pos
        pregrasp_wrist_pos = pregrasp_center_pos
        if grasp_ee_quat_wxyz is None:
            grasp_ee_quat_wxyz = authored_grasp_quat_wxyz
        grasp_wrist_quat_wxyz = grasp_ee_quat_wxyz

    return {
        "object_name": str(object_name),
        "object_world_position": object_pos,
        "object_world_quaternion_wxyz": object_quat_wxyz,
        "grasp_world_position": grasp_center_pos,
        "pregrasp_world_position": pregrasp_center_pos,
        "approach_world_position": pregrasp_center_pos,
        "grasp_center_world_position": grasp_center_pos,
        "pregrasp_center_world_position": pregrasp_center_pos,
        "approach_center_world_position": pregrasp_center_pos,
        "grasp_ee_world_position": grasp_ee_pos,
        "pregrasp_ee_world_position": pregrasp_ee_pos,
        "approach_ee_world_position": pregrasp_ee_pos,
        "grasp_tracking_world_position": grasp_tracking_pos,
        "grasp_wrist_world_position": grasp_wrist_pos,
        "pregrasp_tracking_world_position": pregrasp_tracking_pos,
        "pregrasp_wrist_world_position": pregrasp_wrist_pos,
        "approach_tracking_world_position": pregrasp_tracking_pos,
        "approach_wrist_world_position": pregrasp_wrist_pos,
        "authored_grasp_world_quaternion_wxyz": authored_grasp_quat_wxyz,
        "grasp_center_world_quaternion_wxyz": grasp_center_quat_wxyz,
        "grasp_ee_world_quaternion_wxyz": grasp_ee_quat_wxyz,
        "grasp_wrist_world_quaternion_wxyz": grasp_wrist_quat_wxyz,
        "pregrasp_wrist_world_quaternion_wxyz": grasp_wrist_quat_wxyz,
        "approach_wrist_world_quaternion_wxyz": grasp_wrist_quat_wxyz,
        "grasp_world_quaternion_wxyz": grasp_ee_quat_wxyz,
        "g1_gripper_center_palm_offset_m": grasp_pose.get("g1_gripper_center_palm_offset_m"),
        "g1_gripper_center_palm_axis_world": grasp_pose.get("g1_gripper_center_palm_axis_world"),
        "future_step": None,
    }


def _configure_runtime_scene_target(
    *,
    ctx: Any,
    stage_state: Any,
    route_info: dict[str, Any],
    metadata: dict[str, Any],
    metadata_path: Path,
    object_name: str,
    gripper_side: str,
) -> dict[str, Any]:
    target = _runtime_reference_target_from_metadata(
        metadata,
        object_name=object_name,
        gripper_side=gripper_side,
    )
    robot = ctx.planner.robot
    robot._target_name = str(object_name)
    robot._pick_place_sequence = dict(getattr(robot, "_pick_place_sequence", {}) or {})
    robot._pick_place_sequence["pick_object_target_name"] = str(object_name)
    robot._pick_place_sequence["scene_metadata_path"] = str(metadata_path)
    robot._pick_place_sequence["gripper_side"] = str(gripper_side)
    robot._pick_place_sequence["keypoint_name"] = f"{gripper_side}_hand_link"
    robot._pick_place_sequence["current_site_name"] = f"{gripper_side}_gripper_center"
    robot.set_target(target)
    terminal_target = ctx.planner._manual_route_terminal_target("approach", stage_state, route_info)
    return {
        "target_mode": "runtime_reference_override_scene_metadata",
        "target_object_name": str(object_name),
        "gripper_side": str(gripper_side),
        "target_scene_position": np.asarray(
            terminal_target.get("grasp_center_position_scene", target["grasp_center_world_position"]),
            dtype=np.float64,
        ).reshape(3).astype(float).tolist(),
        "raw_target_scene_position": np.asarray(
            terminal_target.get(
                "raw_grasp_center_position_scene",
                target["grasp_center_world_position"],
            ),
            dtype=np.float64,
        ).reshape(3).astype(float).tolist(),
        "approach_scene_position": None
        if target.get("approach_center_world_position") is None
        else [float(v) for v in target["approach_center_world_position"]],
        "target_quaternion_scene_wxyz": None
        if target.get("grasp_center_world_quaternion_wxyz") is None
        else [float(v) for v in target["grasp_center_world_quaternion_wxyz"]],
        "terminal_target": {
            key: (
                value.astype(float).tolist()
                if isinstance(value, np.ndarray)
                else value
            )
            for key, value in terminal_target.items()
            if key
            in {
                "target_name",
                "target_frame",
                "position_scene",
                "raw_grasp_center_position_scene",
                "tracking_reference_bias_scene_xyz",
                "tracking_reference_bias_mode",
                "grasp_center_position_scene",
                "g1_corrected_target_center_enabled",
                "g1_corrected_target_center_source",
                "grasp_inward_offset_m",
                "hand_yaw_scene_rad",
                "approach_axis_source",
            }
        },
        "g1_gripper_center_palm_offset_m": target.get("g1_gripper_center_palm_offset_m"),
        "g1_gripper_center_palm_axis_world": target.get("g1_gripper_center_palm_axis_world"),
        "source_grasp_id": _scene_object_by_name(metadata, object_name).get("grasp_pose", {}).get("source_grasp_id"),
    }


def _build_manual_route_exact_constraints(
    *,
    args: argparse.Namespace,
    metadata: dict[str, Any],
    metadata_path: Path,
    path_scene_xy: list[list[float]],
    route_metadata: dict[str, Any],
) -> dict[str, Any]:
    dataset = _load_dataset_helpers(args)
    from humanoidverse.deploy_gripper.kimodo_planning_execution import StagePlannerState

    ctx = dataset.get_manual_route_exact_context(SimpleNamespace(kimodo_device=args.kimodo_device))
    shoulder_roll_lift_rad = float(
        os.environ.get("ROUNDTRIP_DEFAULT_SHOULDER_ROLL_LIFT_RAD", "0.0")
    )
    ctx.default_pose = apply_roundtrip_default_shoulder_roll_lift(
        ctx.default_pose,
        shoulder_roll_lift_rad,
    )
    planner = ctx.planner
    session = ctx.session
    workflow = ctx.workflow
    stage = "approach"

    stage_state = StagePlannerState()
    workflow.current_stage = stage
    workflow.stage_states[stage] = stage_state
    stage_state.manual_route_enabled = True
    # The collision planner and the full-body heading limiter must consume the
    # same turning-radius contract.  Reading the environment again here let a
    # stale global default silently override ``--min-turning-radius-m``: XY
    # would reach the planned goal while body yaw still followed a much wider
    # arc.  Keep the single explicit CLI value authoritative for both layers.
    stage_state.manual_route_min_turning_radius_m = max(
        0.0, float(args.min_turning_radius_m)
    )
    stage_state.manual_route_hand = "LeftHand" if args.gripper_side == "left" else "RightHand"
    stage_state.manual_route_hold_pose = dataset.json_roundtrip(ctx.default_pose)
    start_pose = dataset.json_roundtrip(ctx.default_pose)
    stage_state.manual_route_default_height_m = float(ctx.default_pose.get("root_y", 0.765))
    stage_state.editor_origin = np.zeros(3, dtype=np.float64)
    stage_state.manual_route_root_points = dataset.scene_xy_to_kimodo_root2d(
        np.asarray(path_scene_xy, dtype=np.float64)
    ).astype(float).tolist()
    if args.preserve_start_pose:
        route_start = route_metadata.get("start", {})
        start_yaw = float(
            args.start[2]
            if args.start is not None
            else route_metadata.get(
                "start_yaw_rad",
                route_start.get("yaw", 0.0),
            )
        )
        start_scene_x = float(path_scene_xy[0][0])
        start_scene_y = float(path_scene_xy[0][1])
        start_pose["source_stage"] = "auto_route_live_endpoint"
        start_pose["source_motion"] = "runtime_closed_loop_terminal_pose"
        start_pose["source_root_scene_position"] = [
            start_scene_x,
            start_scene_y,
            float(stage_state.manual_route_default_height_m),
        ]
        start_pose["source_root_quaternion_wxyz"] = [
            float(math.cos(0.5 * start_yaw)),
            0.0,
            0.0,
            float(math.sin(0.5 * start_yaw)),
        ]
        start_pose["root_2d"] = [
            float(stage_state.manual_route_root_points[0][0]),
            float(stage_state.manual_route_root_points[0][1]),
        ]
        start_pose["root_yaw_kimodo_rad"] = start_yaw
    stage_state.manual_route_start_pose = start_pose
    stage_state.manual_route_prepend_start_pose = bool(args.preserve_start_pose)

    session.cur_duration = float(max(2, int(args.frames))) / 30.0
    session.max_frame_idx = int(max(2, int(args.frames))) - 1

    route_info = planner._get_manual_route_root_info(
        session,
        stage_state,
        total_frames=int(max(2, int(args.frames))),
        reach_frames=int(stage_state.manual_route_reach_frames),
    )
    regular_frames, regular_distances = dataset.walk_distance_anchor_frames(
        route_info,
        min_distance_m=float(args.anchor_min_distance_m),
        target_distance_m=float(args.anchor_target_distance_m),
        max_distance_m=float(args.anchor_max_distance_m),
    )

    target_summary = None
    if not args.carry_only:
        target_summary = _configure_runtime_scene_target(
            ctx=ctx,
            stage_state=stage_state,
            route_info=route_info,
            metadata=metadata,
            metadata_path=metadata_path,
            object_name=str(args.target_object_name),
            gripper_side=str(args.gripper_side),
        )
    output_path = _repo_path(args.output)
    if args.carry_only:
        from kimodo.constraints import TYPE_TO_CLASS, save_constraints_lst
        import torch

        fullbody_data = planner._build_manual_route_fullbody_tensors(
            session,
            stage,
            stage_state,
            route_info,
            include_terminal=False,
        )
        model_skeleton = ctx.planner.load_model(session.model_name).model.skeleton
        frames = [int(value) for value in fullbody_data["frame_indices"]]
        fullbody_cls = TYPE_TO_CLASS["fullbody"]
        constraints = [
            fullbody_cls(
                model_skeleton,
                torch.tensor(frames, dtype=torch.long, device=ctx.planner.device),
                fullbody_data["joints_pos"],
                fullbody_data["joints_rot"],
                smooth_root_2d=None,
            )
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = save_constraints_lst(str(output_path), constraints) or []
        source = planner._manual_route_source_metadata(stage, stage_state, route_info)
        source.update(
            {
                "manual_route_constraint_mode": "dense_fullbody_carry_route",
                "manual_route_uses_terminal_ik": False,
                "manual_route_terminal_constraint_frames": [],
                "manual_route_terminal_fullbody_constraint_frames": [],
                "manual_route_fullbody_constraint_frames": frames,
                "manual_route_fullbody_constraint_count": len(frames),
            }
        )
        decorated = []
        for item in payload:
            entry = dataset.json_roundtrip(item)
            entry["source"] = dataset.json_roundtrip(source)
            decorated.append(entry)
        output_path.write_text(json.dumps(decorated, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        saved_path = str(output_path)
    else:
        saved_path = planner._save_manual_route_constraints_override(
            int(ctx.client_id),
            stage,
            int(max(2, int(args.frames))),
            output_path,
        )
    payload = json.loads(Path(saved_path).read_text(encoding="utf-8"))
    for item in payload:
        if not isinstance(item, dict) or not isinstance(item.get("source"), dict):
            continue
        item["source"]["manual_route_algorithm"] = "auto_2d_planner_manual_route_exact_runtime_scene_target"
        item["source"]["manual_route_exact_entrypoint"] = "scripts/build_auto_route_constraints.py"
        item["source"]["manual_route_target_mode"] = (
            None if target_summary is None else target_summary.get("target_mode")
        )
        item["source"]["manual_route_target_object_name"] = str(args.target_object_name)
        item["source"]["auto_route_planner"] = route_metadata
        item["source"][
            "manual_route_interpolate_upper_body_between_fullbody_keys"
        ] = bool(args.interpolate_upper_body_between_fullbody_keys)
    initial_stationary_hold = _prepend_initial_stationary_hold(
        payload,
        hold_frames=int(args.initial_stationary_hold_frames),
    )
    terminal_body_facing_hold = _append_terminal_body_facing_hold(
        payload,
        yaw_offset_rad=float(args.terminal_body_facing_yaw_offset_rad),
        hold_frames=int(args.terminal_body_facing_hold_frames),
        total_frames=int(max(2, int(args.frames))),
    )
    Path(saved_path).write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    source = payload[0].get("source", {}) if payload and isinstance(payload[0], dict) else {}
    fullbody_frames = [
        int(value)
        for value in (source.get("manual_route_fullbody_constraint_frames") or payload[0].get("frame_indices", []))
    ]
    return {
        "constraints_path": str(Path(saved_path).resolve()),
        "num_frames": int(max(2, int(args.frames))),
        "manual_route_algorithm": "auto_2d_planner_manual_route_exact_runtime_scene_target",
        "manual_route_root_end_frame": int(route_info["root_end_frame"]),
        "manual_route_final_frame": int(route_info["final_frame"]),
        "manual_route_fullbody_constraint_frames": fullbody_frames,
        "manual_route_regular_distance_frames": [int(value) for value in regular_frames],
        "manual_route_regular_distances_m": [float(value) for value in regular_distances],
        "terminal_target": target_summary,
        "initial_stationary_hold": initial_stationary_hold,
        "terminal_body_facing_hold": terminal_body_facing_hold,
    }


def main() -> int:
    args = parse_args()
    metadata_path = _repo_path(args.scene_metadata)
    metadata = load_scene_metadata(metadata_path)
    start = _pose_from_values(args.start, label="--start") if args.start is not None else _start_pose_from_metadata(metadata)
    goal = _pose_from_values(args.goal, label="--goal")

    explicit_values = list(args.path_waypoints or [])
    required_values = list(args.required_via_points or [])
    if len(required_values) % 2:
        raise ValueError("--required-via-points requires X Y pairs")
    if explicit_values and required_values:
        raise ValueError("Choose explicit path waypoints or searched required via points")
    if explicit_values:
        if len(explicit_values) % 2 != 0:
            raise ValueError("--path-waypoints requires X Y pairs")
        interior = [
            [float(explicit_values[idx]), float(explicit_values[idx + 1])]
            for idx in range(0, len(explicit_values), 2)
        ]
        path_scene_xy = [[float(start.x), float(start.y)], *interior, [float(goal.x), float(goal.y)]]
        path_np = np.asarray(path_scene_xy, dtype=np.float64)
        path_length_m = float(np.linalg.norm(np.diff(path_np, axis=0), axis=1).sum())
        obstacles = scene_obstacles_from_metadata(
            metadata,
            robot_z_min=float(args.robot_z_min),
            robot_z_max=float(args.robot_z_max),
        )
        inflation_m = max(
            0.0, float(args.robot_radius_m) + float(args.safety_margin_m)
        )
        inflated_obstacles = [
            obstacle.inflated(inflation_m) for obstacle in obstacles
        ]
        sample_step_m = max(0.02, 0.5 * float(args.grid_resolution_m))
        minimum_inflated_clearance_m = math.inf
        for segment_start, segment_end in zip(path_np[:-1], path_np[1:]):
            segment_length = float(np.linalg.norm(segment_end - segment_start))
            sample_count = max(2, int(math.ceil(segment_length / sample_step_m)) + 1)
            for amount in np.linspace(0.0, 1.0, sample_count):
                point = segment_start + float(amount) * (segment_end - segment_start)
                for obstacle in inflated_obstacles:
                    clearance = float(obstacle.signed_clearance_xy(point[0], point[1]))
                    minimum_inflated_clearance_m = min(
                        minimum_inflated_clearance_m, clearance
                    )
                    if clearance < -1.0e-8:
                        raise RuntimeError(
                            "explicit path waypoint route intersects inflated obstacle "
                            f"{obstacle.name!r} at {point.tolist()}"
                        )
        route_json = {
            "start": {"x": float(start.x), "y": float(start.y), "yaw": float(start.yaw)},
            "goal": {"x": float(goal.x), "y": float(goal.y), "yaw": float(goal.yaw)},
            # Keep the explicit-waypoint ABI identical to RoutePlan.to_json().
            # SONIC consumes these top-level fields; omitting them silently
            # reinterprets the final segment tangent as the requested facing.
            "start_yaw_rad": float(start.yaw),
            "goal_yaw_rad": float(goal.yaw),
            "path_scene_xy": path_scene_xy,
            "root_waypoints_scene_xy": interior,
            "path_length_m": path_length_m,
            "terminal_turn_point_scene_xy": interior[-1] if interior else path_scene_xy[0],
            "terminal_straight_length_m": float(np.linalg.norm(path_np[-1] - path_np[-2])),
            "terminal_turn_table_clearance_m": None,
            "min_inflated_obstacle_clearance_m": (
                None
                if not math.isfinite(minimum_inflated_clearance_m)
                else float(minimum_inflated_clearance_m)
            ),
            "obstacles": [obstacle.to_json() for obstacle in obstacles],
            "inflated_obstacles": [
                obstacle.to_json() for obstacle in inflated_obstacles
            ],
            "planner": {
                "algorithm": "validated-explicit-path-waypoints",
                "grid_resolution_m": float(args.grid_resolution_m),
                "robot_radius_m": float(args.robot_radius_m),
                "safety_margin_m": float(args.safety_margin_m),
                "inflation_m": float(inflation_m),
                "robot_z_range_m": [
                    float(args.robot_z_min),
                    float(args.robot_z_max),
                ],
                "min_turning_radius_m": 0.0,
                "terminal_heading_settle_m": 0.0,
                "explicit_waypoints_collision_validated": True,
            },
        }
    else:
        planner_kwargs = dict(
            grid_resolution_m=float(args.grid_resolution_m),
            robot_radius_m=float(args.robot_radius_m),
            safety_margin_m=float(args.safety_margin_m),
            robot_z_min=float(args.robot_z_min),
            robot_z_max=float(args.robot_z_max),
            bounds_margin_m=float(args.bounds_margin_m),
            heading_handle_m=float(args.heading_handle_m),
            terminal_straight_m=float(args.terminal_straight_m),
            terminal_turn_table_clearance_m=float(args.terminal_turn_table_clearance_m),
            terminal_straight_max_m=float(args.terminal_straight_max_m),
            min_turning_radius_m=float(args.min_turning_radius_m),
            terminal_heading_settle_m=float(args.terminal_heading_settle_m),
            allow_start_inside_obstacles=bool(args.allow_start_inside_obstacles),
            allow_goal_inside_obstacles=bool(args.allow_goal_inside_obstacles),
            generated_root_collision_diagnostics_only=bool(
                args.generated_root_collision_diagnostics_only
            ),
        )
        supported_route_options = inspect.signature(plan_scene_route).parameters
        route = plan_scene_route(
            metadata,
            start=start,
            goal=goal,
            required_via_points=list(zip(required_values[::2], required_values[1::2])),
            **{
                key: value
                for key, value in planner_kwargs.items()
                if key in supported_route_options
            },
        )
        route_json = route.to_json()
        path_scene_xy = route.path_scene_xy
    summary: dict[str, Any] = {"scene_metadata": str(metadata_path), **route_json}
    if not args.planner_only:
        summary["manual_route_constraints"] = _build_manual_route_exact_constraints(
            args=args,
            metadata=metadata,
            metadata_path=metadata_path,
            path_scene_xy=path_scene_xy,
            route_metadata=route_json,
        )

    summary_output = _repo_path(args.summary_output) if args.summary_output is not None else _repo_path(args.output).with_suffix(".summary.json")
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    if args.output_json:
        print(json.dumps(summary, ensure_ascii=True))
    else:
        if not args.planner_only:
            print(summary["manual_route_constraints"]["constraints_path"])
        else:
            print(summary_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
