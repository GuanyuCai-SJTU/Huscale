#!/usr/bin/env python3
"""Serve the G1 interactive end-effector planner in a browser."""

from __future__ import annotations

import argparse
import copy
from functools import lru_cache
import importlib.util
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import viser

from scripts.viser_ui import LocalizedGui, translate
from scripts.viser_ik_worker import solve_preview

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoidverse.deploy_gripper.bottle_grasp_profile import (
    TASK10_WIDE_BOTTLE_SIDE_GRASP_PROFILE,
)
from humanoidverse.deploy_gripper.g1_hand_kinematics import (
    g1_hand_inward_close_position,
)
from scripts.g1_interactive_ik_planner_core import (
    CONTROL_HZ,
    GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
    FOOT_KEYPOINTS,
    KEYPOINT_ORDER,
    VLA_PICKER_DOF_NAMES,
    activate_task_segment,
    add_task_segment,
    annotate_object_frame_permissions,
    apply_global_keypoint_binding,
    apply_object_frame_pose_to_mujoco,
    apply_object_frame_poses_to_mujoco,
    apply_reference,
    create_project,
    current_task_segment,
    delete_project_asset,
    delete_task_segment,
    duplicate_project_asset,
    ensure_phase_schema,
    ensure_task_segment_schema,
    export_task_segment_plan,
    frame_pose,
    global_keypoint_binding_options,
    inherit_hand_only_phase_body_endpoint,
    import_mjcf_asset_into_project,
    invalidate_preview_solution_from_phase,
    insert_phase_from_predecessor,
    keyframe_reference_state,
    legacy_gripper_point_to_physical_palm_local,
    load_or_create_project,
    match_grasp_point,
    mjcf_object_body_properties,
    move_task_segment,
    normalize_wxyz,
    palm_point_local_for_hand,
    phase_allows_body_pose_editing,
    quintic,
    recompute_phase_times,
    reset_to_auto_route_default_pose,
    resolve_linked_keypoint_poses,
    save_project,
    save_current_keypoint_binding_globally,
    save_shared_auto_route_default_full_dof,
    solve_project_keyframes,
    solve_project_fast_preview_timeline,
    set_operation_initial_full_dof,
    spatial_plan_fingerprint,
    sync_active_task_segment,
    synchronize_unconstrained_keypoint_poses,
    task_segment_display_name,
    update_keypoint_object_link_from_world,
    update_object_frame_pose,
    validate_object_pose_physical_stability,
    wxyz_to_matrix,
    yaw_from_wxyz,
    yaw_wxyz,
)
from scripts.g1_interactive_ik_task_profiles import (
    BUILTIN_TASK_PROFILES,
    resolve_interactive_ik_project_inputs,
)


DEFAULT_PORT = 10087
KEYPOINT_COLORS = {
    "pelvis": (245, 210, 65),
    "left_hand": (40, 205, 255),
    "right_hand": (255, 95, 205),
    "head": (145, 255, 110),
    "left_foot": (80, 160, 255),
    "right_foot": (255, 145, 70),
}
KEYPOINT_ZH = {
    "pelvis": "骨盆",
    "left_hand": "左手",
    "right_hand": "右手",
    "head": "头部",
    "left_foot": "左脚",
    "right_foot": "右脚",
}
KEYPOINT_FROM_ZH = {value: key for key, value in KEYPOINT_ZH.items()}
HAND_STATE_ZH = {"open": "张开", "closed": "闭合", "hold": "保持上一状态"}
HAND_STATE_FROM_ZH = {value: key for key, value in HAND_STATE_ZH.items()}
PHASE_TYPE_ZH = {
    "spatial_motion": "空间动作",
    "close_hand": "闭手动作",
    "open_hand": "开手动作",
    "hold": "保持动作",
}
PHASE_TYPE_FROM_ZH = {value: key for key, value in PHASE_TYPE_ZH.items()}
SIDE_ZH = {"left": "左手", "right": "右手"}
SIDE_FROM_ZH = {value: key for key, value in SIDE_ZH.items()}
KEYFRAME_LABEL_ZH = {"ready": "准备", "interact": "交互", "hold": "保持"}
NEW_GLOBAL_BINDING_OPTION = "使用当前姿态新建/覆写共享模板"
NO_EDITABLE_ASSET_OPTION = "当前场景没有可编辑的物理根资产"
KEYPOINT_GIZMO_OCCLUSION_TOLERANCE_M = 0.04


@lru_cache(maxsize=1)
def _lightweight_merge_geoms() -> Any:
    """Load mjlab's pure trimesh conversion without importing mjlab itself.

    Importing ``mjlab`` executes task registration plus Warp/Torch/CUDA setup.
    The default browser renderer only needs this standalone conversion module,
    whose own dependencies are CPU-only.  Full mjlab import remains available
    on demand for the explicit ``--render-mode mesh`` path.
    """

    package_spec = importlib.util.find_spec("mjlab")
    locations = (
        list(package_spec.submodule_search_locations or [])
        if package_spec is not None
        else []
    )
    if not locations:
        raise ImportError("Cannot locate the mjlab package")
    module_path = Path(locations[0]) / "viewer" / "viser_conversions.py"
    module_spec = importlib.util.spec_from_file_location(
        "_g1_lightweight_viser_conversions", module_path
    )
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Cannot load MuJoCo mesh converter: {module_path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.merge_geoms


def _camera_frustum_contains_point(
    camera_state: dict[str, Any], point_world: Any
) -> bool:
    """Return whether a world point is inside the current browser viewport.

    Viser uses an OpenCV-style camera frame: +X right, +Y down and +Z
    forward.  Keeping this test server-side means a stale browser transform
    event cannot edit a gizmo that is behind the camera or outside the canvas.
    """

    point = np.asarray(point_world, dtype=np.float64).reshape(3)
    position = np.asarray(camera_state["position"], dtype=np.float64).reshape(3)
    quaternion = normalize_wxyz(camera_state["quaternion_wxyz"])
    fov = float(camera_state["fov"])
    aspect = float(camera_state["aspect"])
    near = max(1.0e-4, float(camera_state.get("near", 0.01)))
    far = float(camera_state.get("far", 1000.0))
    if not (
        np.isfinite(point).all()
        and np.isfinite(position).all()
        and np.isfinite(quaternion).all()
        and math.isfinite(fov)
        and 0.0 < fov < math.pi
        and math.isfinite(aspect)
        and aspect > 0.0
        and math.isfinite(far)
        and far > near
    ):
        return False
    camera_point = wxyz_to_matrix(quaternion).T @ (point - position)
    depth = float(camera_point[2])
    if depth < near or depth > far:
        return False
    half_height = depth * math.tan(0.5 * fov)
    half_width = half_height * aspect
    return bool(
        abs(float(camera_point[0])) <= half_width
        and abs(float(camera_point[1])) <= half_height
    )


def _mujoco_ray_target_visible(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    camera_position: Any,
    target_position: Any,
    excluded_body_id: int = -1,
    target_tolerance_m: float = KEYPOINT_GIZMO_OCCLUSION_TOLERANCE_M,
) -> bool:
    """Return whether no visible MuJoCo geom blocks a camera-to-target ray."""

    origin = np.asarray(camera_position, dtype=np.float64).reshape(3)
    target = np.asarray(target_position, dtype=np.float64).reshape(3)
    delta = target - origin
    distance = float(np.linalg.norm(delta))
    if not np.isfinite(origin).all() or not np.isfinite(target).all():
        return False
    if distance <= 1.0e-8:
        return True
    geom_id = np.full(1, -1, dtype=np.int32)
    hit_distance = float(
        mujoco.mj_ray(
            model,
            data,
            origin,
            delta / distance,
            None,
            1,
            int(excluded_body_id),
            geom_id,
        )
    )
    return bool(
        hit_distance < 0.0
        or hit_distance >= distance - max(0.0, float(target_tolerance_m))
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--task",
        choices=(*BUILTIN_TASK_PROFILES, "custom"),
        default=None,
        help="Built-in task1..task7, or custom when importing an MJCF with --scene",
    )
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--scene-metadata", type=Path)
    parser.add_argument(
        "--blank",
        action="store_true",
        help="Start a fresh empty task composition without overwriting a saved project",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--render-mode",
        choices=("lite", "mesh"),
        default="lite",
        help=(
            "lite sends scene boxes plus the complete G1/gripper visual meshes; "
            "mesh sends every scene visual mesh"
        ),
    )
    return parser


def _quat(value: Any) -> np.ndarray:
    return normalize_wxyz(value)


def _trajectory(project: dict[str, Any], keypoint: str) -> np.ndarray:
    return np.asarray(
        [frame["poses"][keypoint]["position"] for frame in project["timeline"]["keyframes"]],
        dtype=np.float32,
    )


def _polyline_segments(points: Any) -> np.ndarray:
    values = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(values) < 2:
        origin = values[0] if len(values) else np.zeros(3, dtype=np.float32)
        return np.asarray([[origin, origin + np.array([0.0, 0.0, 1.0e-6])]], dtype=np.float32)
    segments = np.stack([values[:-1], values[1:]], axis=1)
    finite = np.all(np.isfinite(segments), axis=(1, 2))
    nonzero = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 1.0e-7
    filtered = segments[finite & nonzero]
    if len(filtered):
        return filtered
    origin = values[0]
    return np.asarray([[origin, origin + np.array([0.0, 0.0, 1.0e-6])]], dtype=np.float32)


def _target_category_zh(frame: dict[str, Any]) -> str:
    text = " ".join(
        str(frame.get(key, ""))
        for key in ("name", "object_name", "semantic", "site_name")
    ).lower()
    if any(word in text for word in ("box", "drop", "placement", "container")):
        return "箱内放置点"
    if any(word in text for word in ("bottle", "pantene")):
        return "瓶子抓取点"
    if any(word in text for word in ("drawer",)):
        return "抽屉交互点"
    if any(word in text for word in ("handle", "lever")):
        return "把手交互点"
    if any(word in text for word in ("press", "button")):
        return "按压点"
    if any(word in text for word in ("place", "trash", "bin")):
        return "放置点"
    if "grasp" in text:
        return "抓取点"
    return "交互点"


def _target_display_maps(
    frames: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str]]:
    counts: dict[str, int] = {}
    display_by_name: dict[str, str] = {}
    name_by_display: dict[str, str] = {}
    for frame in frames:
        name = str(frame["name"])
        category = _target_category_zh(frame)
        counts[category] = counts.get(category, 0) + 1
        source = str(frame.get("source", ""))
        qualifier = "场景标定" if source == "mjcf_site" else "元数据"
        display = f"{category}（{qualifier}）"
        if display in name_by_display:
            display = f"{display} {counts[category]}"
        display_by_name[name] = display
        name_by_display[display] = name
    return display_by_name, name_by_display


def _object_display_maps(
    frames: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str]]:
    display_by_name: dict[str, str] = {}
    name_by_display: dict[str, str] = {}
    counts: dict[str, int] = {}
    for frame in frames:
        name = str(frame["name"])
        explicit = str(frame.get("display_name", "")).strip()
        permissions = frame.get("operation_permissions", {})
        if bool(permissions.get("pose_edit", False)):
            permission_label = "物理资产，可编辑"
        elif frame.get("mjcf_body_name"):
            permission_label = "关节/子刚体，仅绑定"
        else:
            permission_label = "语义目标，仅绑定"
        category = explicit or name
        counts[category] = counts.get(category, 0) + 1
        display = f"{category}（{permission_label}）"
        if display in name_by_display:
            display = f"{display} {counts[category]}"
        display_by_name[name] = display
        name_by_display[display] = name
    return display_by_name, name_by_display


def _palm_direction_world(
    project: dict[str, Any], target: dict[str, Any], side: str
) -> np.ndarray:
    """Transform the hand model's physical palm normal into world space."""

    binding = project["robot"]["keypoint_bindings"][f"{side}_hand"]
    local = np.asarray(
        binding.get("palm_normal_local", [0.0, -1.0, 0.0]), dtype=np.float64
    )
    local /= max(float(np.linalg.norm(local)), 1.0e-9)
    correction = (
        project.get("robot", {})
        .get(
            "legacy_target_to_hand_keypoint_quaternion_wxyz_by_hand",
            {side: [1.0, 0.0, 0.0, 0.0]},
        )
        .get(side, [1.0, 0.0, 0.0, 0.0])
    )
    world = (
        wxyz_to_matrix(target["quaternion_wxyz"])
        @ wxyz_to_matrix(correction)
        @ local
    )
    return world / max(float(np.linalg.norm(world)), 1.0e-9)


def _load_browser_visual_model(scene_path: str) -> tuple[mujoco.MjModel, dict[str, int]]:
    """Load a display-only model without transmitting duplicate collision meshes.

    Task scenes contain a high-resolution collision mesh and a visual mesh for
    many robot bodies. Viser otherwise serializes both, even when collision
    visibility is disabled, which can exhaust browser WebGL memory during the
    initial persistent-message replay. The numerical IK model remains intact.
    """

    model = mujoco.MjModel.from_xml_path(scene_path)
    hidden = 0
    hidden_meshes = 0
    for geom_id in range(int(model.ngeom)):
        if not (int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id])):
            continue
        hidden += 1
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            hidden_meshes += 1
        # Keep body/geom indexing stable, but replace the browser-only copy by
        # a transparent negligible primitive and merge it into visual group 1.
        model.geom_type[geom_id] = mujoco.mjtGeom.mjGEOM_SPHERE
        model.geom_dataid[geom_id] = -1
        model.geom_size[geom_id] = (1.0e-5, 1.0e-5, 1.0e-5)
        model.geom_rgba[geom_id, 3] = 0.0
        model.geom_group[geom_id] = 1
        model.geom_contype[geom_id] = 0
        model.geom_conaffinity[geom_id] = 0
    return model, {"hidden_collision_geoms": hidden, "hidden_collision_meshes": hidden_meshes}


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    robot_root = -1
    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            robot_root = int(model.jnt_bodyid[joint_id])
            break
    result: set[int] = set()
    for body_id in range(1, int(model.nbody)):
        current = body_id
        while current > 0:
            if current == robot_root:
                result.add(body_id)
                break
            current = int(model.body_parentid[current])
    return result


def _robot_visual_geoms_by_body(model: mujoco.MjModel) -> dict[int, list[int]]:
    """Return only visible, non-collision robot geoms, grouped by body."""

    robot_bodies = _robot_body_ids(model)
    result: dict[int, list[int]] = {}
    for geom_id in range(int(model.ngeom)):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id not in robot_bodies:
            continue
        if int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id]):
            continue
        if float(model.geom_rgba[geom_id, 3]) <= 0.01:
            continue
        result.setdefault(body_id, []).append(geom_id)
    return result


def _task_visual_geoms_by_body(model: mujoco.MjModel) -> dict[int, list[int]]:
    """Return visible task-scene geoms that are not part of the robot.

    Task assets sometimes intentionally use a visible collision primitive as
    their only visual (for example the Task2 table and open box), so collision
    flags alone must not be used to hide environment geometry.
    """

    robot_bodies = _robot_body_ids(model)
    result: dict[int, list[int]] = {}
    for geom_id in range(int(model.ngeom)):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id in robot_bodies:
            continue
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        if float(model.geom_rgba[geom_id, 3]) <= 0.01:
            continue
        result.setdefault(body_id, []).append(geom_id)
    return result


def _g1_hand_preview_joint_targets(
    model: mujoco.MjModel, side: str
) -> dict[int, tuple[float, float]]:
    """Return qpos address -> (open, mechanical-close) for visual playback.

    Thumb joint 0 is the opposition/rotation joint and deliberately remains at
    its default value. Only thumb flexion and index/middle flexion close.
    """

    result: dict[int, tuple[float, float]] = {}
    prefix = f"{side}_hand_"
    for joint_id in range(int(model.njnt)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        if not name.startswith(prefix):
            continue
        address = int(model.jnt_qposadr[joint_id])
        opened = float(model.qpos0[address])
        lower, upper = (float(v) for v in model.jnt_range[joint_id])
        closed = g1_hand_inward_close_position(
            name,
            open_position=opened,
            lower_limit=lower,
            upper_limit=upper,
        )
        if closed is None:
            continue
        result[address] = (opened, closed)
    return result


def _phase_hand_closure_endpoints(
    keyframes: list[dict[str, Any]], side: str
) -> np.ndarray:
    """Resolve open/closed/hold into a closure value at every phase end."""

    current = 0.0
    result = []
    for keyframe in keyframes:
        state = str(keyframe.get("hands", {}).get(side, "hold"))
        if state == "open":
            current = 0.0
        elif state == "closed":
            current = 1.0
        elif state != "hold":
            raise ValueError(f"Unsupported {side} hand state {state!r}")
        result.append(current)
    return np.asarray(result, dtype=np.float64)


def _box_edges(minimum: np.ndarray, maximum: np.ndarray) -> list[np.ndarray]:
    corners = np.asarray(
        [
            [x, y, z]
            for x in (minimum[0], maximum[0])
            for y in (minimum[1], maximum[1])
            for z in (minimum[2], maximum[2])
        ],
        dtype=np.float32,
    )
    pairs = (
        (0, 1), (0, 2), (0, 4),
        (1, 3), (1, 5),
        (2, 3), (2, 6),
        (3, 7),
        (4, 5), (4, 6),
        (5, 7), (6, 7),
    )
    return [np.stack([corners[a], corners[b]], axis=0) for a, b in pairs]


def compact_scene_segments(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[np.ndarray, np.ndarray]:
    """Return environment boxes and the robot body tree as line segments."""

    robot_bodies = _robot_body_ids(model)
    robot_segments = []
    for body_id in sorted(robot_bodies):
        parent_id = int(model.body_parentid[body_id])
        if parent_id in robot_bodies:
            robot_segments.append(
                np.stack([data.xpos[parent_id], data.xpos[body_id]], axis=0)
            )

    body_geoms: dict[int, list[int]] = {}
    for geom_id in range(int(model.ngeom)):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id in robot_bodies or int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        body_geoms.setdefault(body_id, []).append(geom_id)

    environment_segments = []
    for body_id, geom_ids in body_geoms.items():
        visual = [
            geom_id
            for geom_id in geom_ids
            if not int(model.geom_contype[geom_id])
            and not int(model.geom_conaffinity[geom_id])
            and float(model.geom_rgba[geom_id, 3]) > 0.01
        ]
        selected = visual or geom_ids
        points = []
        for geom_id in selected:
            center_local = np.asarray(model.geom_aabb[geom_id, :3], dtype=np.float64)
            half = np.maximum(
                np.asarray(model.geom_aabb[geom_id, 3:], dtype=np.float64),
                0.005,
            )
            rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
            origin = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
            for signs in (
                (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
                (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1),
            ):
                points.append(origin + rotation @ (center_local + half * np.asarray(signs)))
        if not points:
            continue
        points_array = np.asarray(points, dtype=np.float64)
        environment_segments.extend(
            _box_edges(points_array.min(axis=0), points_array.max(axis=0))
        )
    return (
        np.asarray(environment_segments, dtype=np.float32).reshape(-1, 2, 3),
        np.asarray(robot_segments, dtype=np.float32).reshape(-1, 2, 3),
    )


class CompactMujocoScene:
    """Zero-mesh browser representation used for robust remote editing."""

    def __init__(
        self, server: viser.ViserServer, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        self.server = server
        self.model = model
        environment, robot = compact_scene_segments(model, data)
        self.environment_handle = server.scene.add_line_segments(
            "/compact_scene/environment_boxes",
            environment,
            colors=(135, 145, 165),
            line_width=2.5,
        )
        self.robot_handle = server.scene.add_line_segments(
            "/compact_scene/robot_skeleton",
            robot,
            colors=(240, 245, 255),
            line_width=6.0,
        )

    def update_from_mjdata(self, data: mujoco.MjData) -> None:
        environment, robot = compact_scene_segments(self.model, data)
        self.environment_handle.points = environment
        self.robot_handle.points = robot


class RobotMeshMujocoScene:
    """Task visuals plus the complete articulated G1 visual model.

    Task objects are shown from their visual/visible primitive geoms. Duplicate
    robot collision meshes stay server-side, which keeps remote editing reliable
    while still showing the task layout, hands, fingers, wrists, and body shape.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        namespace: str = "",
        include_environment: bool = True,
        include_task_visuals: bool = True,
        robot_rgba: tuple[float, float, float, float] | None = None,
    ) -> None:
        self.server = server
        self.model = model
        self.namespace = str(namespace).strip("/")

        def scene_path(path: str) -> str:
            suffix = str(path).strip("/")
            if not self.namespace:
                return f"/{suffix}"
            return f"/{self.namespace}/{suffix}"

        self.environment_handle: Any | None = None
        if include_environment:
            environment, _robot = compact_scene_segments(model, data)
            self.environment_handle = server.scene.add_line_segments(
                scene_path("compact_scene/environment_boxes"),
                environment,
                colors=(135, 145, 165),
                line_width=2.5,
            )
        self.robot_handles: dict[int, Any] = {}
        self.task_handles: dict[int, Any] = {}

        def add_body_mesh(
            *, body_id: int, geom_ids: list[int], path_prefix: str, vertex_budget: float
        ) -> Any:
            mesh = _lightweight_merge_geoms()(model, geom_ids)
            if robot_rgba is not None and path_prefix == "g1_visual":
                rgba = np.asarray(robot_rgba, dtype=np.float64).reshape(4)
                rgba_u8 = np.asarray(
                    np.clip(np.rint(255.0 * rgba), 0.0, 255.0), dtype=np.uint8
                )
                mesh.visual.vertex_colors = np.tile(
                    rgba_u8[None, :], (len(mesh.vertices), 1)
                )
            body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, body_id
            ) or f"body_{body_id}"
            lod_ratio = min(
                1.0, vertex_budget / max(float(mesh.vertices.shape[0]), 1.0)
            )
            return server.scene.add_batched_meshes_trimesh(
                scene_path(f"{path_prefix}/{body_name}"),
                mesh,
                batched_wxyzs=np.asarray(data.xquat[body_id], dtype=np.float64)[None],
                batched_positions=np.asarray(data.xpos[body_id], dtype=np.float64)[None],
                lod=((1.2, lod_ratio),) if lod_ratio < 0.5 else "off",
            )

        if include_task_visuals:
            for body_id, geom_ids in _task_visual_geoms_by_body(model).items():
                self.task_handles[body_id] = add_body_mesh(
                    body_id=body_id,
                    geom_ids=geom_ids,
                    path_prefix="task_visual",
                    vertex_budget=6000.0,
                )
        for body_id, geom_ids in _robot_visual_geoms_by_body(model).items():
            self.robot_handles[body_id] = add_body_mesh(
                body_id=body_id,
                geom_ids=geom_ids,
                path_prefix="g1_visual",
                vertex_budget=2500.0,
            )

    def update_from_mjdata(self, data: mujoco.MjData) -> None:
        with self.server.atomic():
            for body_id, handle in (
                list(self.task_handles.items()) + list(self.robot_handles.items())
            ):
                handle.batched_positions = np.asarray(
                    data.xpos[body_id], dtype=np.float64
                )[None]
                handle.batched_wxyzs = np.asarray(
                    data.xquat[body_id], dtype=np.float64
                )[None]

    def update_task_from_mjdata(self, data: mujoco.MjData) -> None:
        """Update only Task assets during a high-frequency authoring drag."""

        with self.server.atomic():
            for body_id, handle in self.task_handles.items():
                handle.batched_positions = np.asarray(
                    data.xpos[body_id], dtype=np.float64
                )[None]
                handle.batched_wxyzs = np.asarray(
                    data.xquat[body_id], dtype=np.float64
                )[None]

    def set_robot_visible(self, visible: bool) -> None:
        """Show or hide only the articulated G1 meshes in this scene layer."""

        for handle in self.robot_handles.values():
            handle.visible = bool(visible)

    def refresh_environment_from_mjdata(self, data: mujoco.MjData) -> None:
        """Refresh static outlines after an asset drag has finished."""

        if self.environment_handle is None:
            return
        environment, _robot = compact_scene_segments(self.model, data)
        self.environment_handle.points = environment


class InteractivePlannerServer:
    def __init__(
        self,
        project: dict[str, Any],
        *,
        host: str,
        port: int,
        render_mode: str,
    ) -> None:
        startup_started = time.perf_counter()

        def startup_progress(label: str) -> None:
            elapsed = time.perf_counter() - startup_started
            print(f"[interactive-ik] {elapsed:5.1f}s {label}", flush=True)

        self.project = project
        ensure_phase_schema(self.project)
        ensure_task_segment_schema(self.project)
        resolve_linked_keypoint_poses(self.project)
        self.lock = threading.RLock()
        self.suppress_events = False
        self.model = mujoco.MjModel.from_xml_path(project["scene"]["mjcf_path"])
        self.data = mujoco.MjData(self.model)
        self.project["object_frames"] = annotate_object_frame_permissions(
            self.model, self.project["object_frames"]
        )
        startup_progress("已加载 IK / 场景 MuJoCo 模型")
        synchronize_unconstrained_keypoint_poses(
            self.project, model=self.model, data=self.data
        )
        self.visual_model, self.visual_model_stats = _load_browser_visual_model(
            project["scene"]["mjcf_path"]
        )
        startup_progress("已准备浏览器可视模型")
        self.server = viser.ViserServer(
            host=host,
            port=port,
            label=translate("G1 人机交互式 IK 规划器", os.environ.get("HUSCALE_VISER_LANG", "en")),
            show_timeline_arrow_keys=True,
        )
        self.ui = LocalizedGui(self.server)
        startup_progress("网页端口已监听，正在上传场景几何")
        self.render_mode = str(render_mode)
        if self.render_mode == "mesh":
            try:
                from mjlab.viewer.viser_scene import ViserMujocoScene
            except (ImportError, OSError) as exc:
                print(f"Optional mesh viewer unavailable ({exc}); using the built-in viewer.", file=sys.stderr)
                self.render_mode = "lite"
        if self.render_mode == "mesh":
            from mjlab.viewer.viser_scene import ViserMujocoScene

            self.scene = ViserMujocoScene.create(self.server, self.visual_model, num_envs=1)
            self.scene.create_visualization_gui(
                camera_distance=3.2,
                camera_azimuth=215.0,
                camera_elevation=20.0,
                show_debug_viz_control=False,
            )
        else:
            self.scene = RobotMeshMujocoScene(self.server, self.model, self.data)
        startup_progress("场景与完整 G1 几何已加入网页")
        self.status = self.ui.add_markdown(
            "### 状态\n就绪。网页显示 task 场景、完整 G1 与夹爪；"
            "IK 使用完整机器人运动学与脚底支撑几何，不对场景包围盒避让。"
        )
        self.target_display_by_name, self.target_name_by_display = _target_display_maps(
            self.project["interaction_frames"]
        )
        self.object_display_by_name, self.object_name_by_display = _object_display_maps(
            self.project["object_frames"]
        )
        editable_assets = [
            frame
            for frame in self.project["object_frames"]
            if bool(
                frame.get("operation_permissions", {}).get("pose_edit", False)
            )
        ]
        self.asset_display_by_name, self.asset_name_by_display = (
            _object_display_maps(editable_assets)
            if editable_assets
            else ({}, {NO_EDITABLE_ASSET_OPTION: ""})
        )
        self.keypoint_frames: dict[str, Any] = {}
        self.keypoint_paths: dict[str, Any] = {}
        self.interaction_frames: dict[str, Any] = {}
        self.interaction_labels: dict[str, Any] = {}
        self.palm_line: Any | None = None
        self.palm_label: Any | None = None
        self.virtual_palm_marker: Any | None = None
        self.virtual_palm_link: Any | None = None
        self.root_control: Any | None = None
        self.target_control: Any | None = None
        self.object_pose_control: Any | None = None
        self.keypoint_controls: dict[str, Any] = {}
        self.keypoint_control_visibility = {
            keypoint: False for keypoint in KEYPOINT_ORDER
        }
        self.active_camera_state: dict[str, Any] | None = None
        self.active_camera_client_id: int | None = None
        self.keypoint_drag_state: dict[str, dict[str, Any]] = {}
        self.last_keypoint_undo: dict[str, Any] | None = None
        self.initial_joint_controls: dict[str, Any] = {}
        self.initial_joint_control_ids: dict[str, int] = {}
        self.initial_joint_drag_state: dict[str, dict[str, Any]] = {}
        self.active_initial_joint: str | None = None
        self.playback_generation = 0
        self.playback_running = False
        self.phase_playback_cache: dict[str, Any] | None = None
        self.phase_playback_cache_fingerprint = ""
        self.sonic_route_line: Any | None = None
        # Scene handles become invalid after ``scene.reset()``.  Event
        # callbacks can still arrive from a browser for the previous page for
        # a short time, so every lazily-created authoring gizmo is tied to a
        # monotonically increasing scene generation.
        self.scene_generation = 0
        self._build_scene()
        self._build_gui()
        self.refresh_all()
        self._install_camera()
        from scripts.g1_shared_binding_sync import attach_shared_binding_sync
        attach_shared_binding_sync(self)
        startup_progress("控件与交互回调已就绪")

    @property
    def keyframes(self) -> list[dict[str, Any]]:
        return self.project["timeline"]["keyframes"]

    @property
    def task_segments(self) -> list[dict[str, Any]]:
        return self.project["task_timeline"]["segments"]

    def _active_segment(self) -> dict[str, Any] | None:
        return current_task_segment(self.project)

    def _active_segment_is_ik(self) -> bool:
        segment = self._active_segment()
        return segment is not None and str(segment["segment_type"]) == "ik"

    def _active_segment_is_sonic(self) -> bool:
        segment = self._active_segment()
        return segment is not None and str(segment["segment_type"]) == "sonic"

    def _active_segment_is_first_sonic(self) -> bool:
        return self._active_segment_is_sonic() and self._selected_segment_index() == 0

    def _primary_editor_stage_for_active_segment(self) -> int:
        """Return the authoring stage that makes the active segment editable.

        An IK segment's main authoring surface is the phase-endpoint editor
        (stage 1).  Stage 0 is an optional shared-default-pose tool, not a
        prerequisite for editing an already-authored segment.  SONIC uses its
        root goal gizmo directly and therefore remains on stage 0.
        """

        return 1 if self._active_segment_is_ik() else 0

    def _segment_option(self, index: int, segment: dict[str, Any]) -> str:
        kind = "IK 操作" if str(segment["segment_type"]) == "ik" else "SONIC 导航"
        return f"{index + 1:02d}｜{kind}｜{segment['name']}"

    def _segment_options(self) -> tuple[str, ...]:
        if not self.task_segments:
            return ("时间线异常：缺失首段 SONIC",)
        return tuple(self._segment_option(i, item) for i, item in enumerate(self.task_segments))

    def _selected_segment_index(self) -> int:
        active_id = str(self.project["task_timeline"]["active_segment_id"])
        for index, segment in enumerate(self.task_segments):
            if str(segment["segment_id"]) == active_id:
                return index
        return -1

    def _current_task_id(self) -> str:
        configured = str(
            self.project.get("task_profile", {}).get("profile_id", "")
        )
        if configured in (*BUILTIN_TASK_PROFILES, "custom"):
            return configured
        scene_path = str(self.project.get("scene", {}).get("mjcf_path", ""))
        for task_id in BUILTIN_TASK_PROFILES:
            if f"/scene/{task_id}/" in scene_path:
                return task_id
        return "custom"

    @staticmethod
    def _task_option(task_id: str) -> str:
        if task_id == "custom":
            return "自定义场景（导入 MJCF）"
        profile = BUILTIN_TASK_PROFILES[task_id]
        return f"{profile.display_name_zh}（{task_id}）"

    def _replace_project_in_page(self, project: dict[str, Any]) -> None:
        """Rebuild one task scene and its GUI without changing the web port."""

        # Validate incoming assets before discarding the active scene.
        ensure_phase_schema(project)
        ensure_task_segment_schema(project)
        resolve_linked_keypoint_poses(project)
        model = mujoco.MjModel.from_xml_path(project["scene"]["mjcf_path"])
        self.shared_binding_sync.close()
        self.playback_generation += 1
        self.playback_running = False
        self.scene_generation += 1
        # ``reset()`` removes this node on both server and browser.  Clear the
        # Python reference first so a late callback from the old page cannot
        # operate on a handle belonging to the new Task.
        self.object_pose_control = None
        self.server.scene.reset()
        self.ui.reset()
        self.project = project
        self.model = model
        self.data = mujoco.MjData(self.model)
        self.project["object_frames"] = annotate_object_frame_permissions(
            self.model, self.project["object_frames"]
        )
        synchronize_unconstrained_keypoint_poses(
            self.project, model=self.model, data=self.data
        )
        self.visual_model, self.visual_model_stats = _load_browser_visual_model(
            project["scene"]["mjcf_path"]
        )
        if self.render_mode == "mesh":
            from mjlab.viewer.viser_scene import ViserMujocoScene

            self.scene = ViserMujocoScene.create(
                self.server, self.visual_model, num_envs=1
            )
            self.scene.create_visualization_gui(
                camera_distance=3.2,
                camera_azimuth=215.0,
                camera_elevation=20.0,
                show_debug_viz_control=False,
            )
        else:
            self.scene = RobotMeshMujocoScene(self.server, self.model, self.data)
        self.status = self.ui.add_markdown(
            "### 状态\n场景已加载。第一段 SONIC 导航已创建；请设置终点、"
            "朝向和共享默认全身姿态。"
        )
        self.target_display_by_name, self.target_name_by_display = _target_display_maps(
            self.project["interaction_frames"]
        )
        self.object_display_by_name, self.object_name_by_display = _object_display_maps(
            self.project["object_frames"]
        )
        editable_assets = [
            frame
            for frame in self.project["object_frames"]
            if bool(
                frame.get("operation_permissions", {}).get("pose_edit", False)
            )
        ]
        self.asset_display_by_name, self.asset_name_by_display = (
            _object_display_maps(editable_assets)
            if editable_assets
            else ({}, {NO_EDITABLE_ASSET_OPTION: ""})
        )
        self.keypoint_frames = {}
        self.keypoint_paths = {}
        self.interaction_frames = {}
        self.interaction_labels = {}
        self.palm_line = None
        self.palm_label = None
        self.virtual_palm_marker = None
        self.virtual_palm_link = None
        self.root_control = None
        self.target_control = None
        self.object_pose_control = None
        self.keypoint_controls = {}
        self.keypoint_control_visibility = {
            keypoint: False for keypoint in KEYPOINT_ORDER
        }
        self.keypoint_drag_state = {}
        self.last_keypoint_undo = None
        self.initial_joint_controls = {}
        self.initial_joint_control_ids = {}
        self.initial_joint_drag_state = {}
        self.active_initial_joint = None
        self.phase_playback_cache = None
        self.phase_playback_cache_fingerprint = ""
        self.sonic_route_line = None
        self._build_scene()
        self._build_gui()
        self.refresh_all()
        root = np.asarray(
            self.project["robot"]["initial_root_position"], dtype=np.float64
        )
        for client in self.server.get_clients().values():
            client.camera.position = root + np.array([-2.7, -2.6, 1.7])
            client.camera.look_at = root + np.array([0.6, 0.0, 0.65])
            client.camera.up_direction = np.array([0.0, 0.0, 1.0])

        from scripts.g1_shared_binding_sync import attach_shared_binding_sync
        attach_shared_binding_sync(self)

    def _load_builtin_task(self, task_id: str, *, blank: bool) -> None:
        profile = BUILTIN_TASK_PROFILES[task_id]
        composition_path = profile.default_project_path.with_name(
            "task_composition_project.json"
        )
        if blank:
            project = create_project(
                scene_mjcf_path=profile.scene_mjcf_path,
                scene_metadata_path=profile.scene_metadata_path,
                project_path=composition_path,
            )
        else:
            saved_path = (
                composition_path
                if composition_path.is_file()
                else profile.default_project_path
            )
            project = load_or_create_project(
                project_path=saved_path,
                scene_mjcf_path=profile.scene_mjcf_path,
                scene_metadata_path=profile.scene_metadata_path,
            )
        project.setdefault("task_profile", {})["profile_id"] = task_id
        self._replace_project_in_page(project)
        mode = "新编排" if blank else "已保存编排"
        self._set_status(
            f"已加载 {profile.display_name_zh} 场景和{mode}。"
            + "第一段 SONIC 已就绪，可设置终点并标定共享默认姿态。"
        )

    def _load_custom_task(self, *, blank: bool) -> None:
        scene_path = Path(str(self.custom_scene_path.value)).expanduser().resolve()
        metadata_text = str(self.custom_metadata_path.value).strip()
        metadata_path = (
            None
            if not metadata_text
            else Path(metadata_text).expanduser().resolve()
        )
        project_path = Path(
            str(self.custom_project_path.value)
        ).expanduser().resolve()
        if blank:
            project = create_project(
                scene_mjcf_path=scene_path,
                scene_metadata_path=metadata_path,
                project_path=project_path,
            )
        else:
            project = load_or_create_project(
                project_path=project_path,
                scene_mjcf_path=scene_path if scene_path.is_file() else None,
                scene_metadata_path=metadata_path,
            )
        project.setdefault("task_profile", {})["profile_id"] = "custom"
        self._replace_project_in_page(project)
        self._set_status(
            "已加载自定义场景。"
            + (
                "第一段 SONIC 已自动创建，请设置导航终点和共享默认姿态。"
                if blank
                else "已恢复保存的完整任务编排。"
            )
        )

    def _selected_keyframe_index(self) -> int:
        label = str(self.keyframe_select.value)
        for index, item in enumerate(self.keyframes):
            if self._keyframe_option(index, item) == label:
                return index
        return 0

    @staticmethod
    def _keyframe_option(index: int, item: dict[str, Any]) -> str:
        label = KEYFRAME_LABEL_ZH.get(str(item["label"]), str(item["label"]))
        end = float(item["time_s"])
        start = end - float(item.get("duration_s", 0.5))
        return f"{index:02d}｜{start:.2f}–{end:.2f} 秒｜{label}"

    def _selected_keypoint(self) -> str:
        return KEYPOINT_FROM_ZH[str(self.keypoint_select.value)]

    def _selected_phase_allows_body_pose_editing(self) -> bool:
        return phase_allows_body_pose_editing(
            self.keyframes[self._selected_keyframe_index()]
        )

    def _keyframe_options(self) -> tuple[str, ...]:
        return tuple(self._keyframe_option(i, item) for i, item in enumerate(self.keyframes))

    def _editing_initial_pose(self) -> bool:
        return bool(
            hasattr(self, "initial_pose_mode")
            and self.initial_pose_mode.value
            and self._active_segment_is_first_sonic()
        )

    def _expected_rollout_target_path(self) -> Path:
        return (
            Path(self.project["outputs"]["directory"]).expanduser().resolve()
            / "interactive_task_segments.json"
        )

    @staticmethod
    def _rollout_target_markdown(path: Path | None) -> str:
        if path is None:
            return "**物理 Rollout 目标：** 尚未保存并导出。"
        absolute = str(path.expanduser().resolve())
        return (
            "**物理 Rollout 目标完整绝对路径：**\n\n"
            f"```text\n{absolute}\n```\n\n"
            "**实际物理验证命令：**\n\n"
            "```bash\n"
            f"./run_g1_interactive_task_rollout_v2.sh {absolute}\n"
            "```"
        )

    def _editable_keypoint_poses(self) -> dict[str, dict[str, Any]]:
        return self.keyframes[self._selected_keyframe_index()]["poses"]

    def _binding_records(self) -> list[tuple[str, int, str, str]]:
        records: list[tuple[str, int, str, str]] = []
        for phase_index, phase in enumerate(self.keyframes):
            phase_label = KEYFRAME_LABEL_ZH.get(
                str(phase["label"]), str(phase["label"])
            )
            for keypoint in KEYPOINT_ORDER:
                pose = phase["poses"][keypoint]
                if not bool(pose.get("link_enabled", False)):
                    continue
                object_name = str(pose.get("linked_object_name", ""))
                object_display = self.object_display_by_name.get(
                    object_name, object_name
                )
                display = (
                    f"阶段 {phase_index + 1} {phase_label}｜"
                    f"{KEYPOINT_ZH[keypoint]} ↔ {object_display}｜"
                    f"{'已启用补偿' if keypoint in phase['runtime_compensation'].get('keypoints', []) else '仅绑定'}"
                )
                records.append((display, phase_index, keypoint, object_name))
        return records

    def _refresh_binding_list(self) -> None:
        if not hasattr(self, "binding_list"):
            return
        records = self._binding_records()
        self.binding_record_by_display = {
            display: (phase_index, keypoint, object_name)
            for display, phase_index, keypoint, object_name in records
        }
        options = tuple(self.binding_record_by_display) or ("当前没有绑定关系",)
        self.suppress_events = True
        try:
            self.binding_list.options = options
            self.binding_list.value = options[0]
        finally:
            self.suppress_events = False
        if hasattr(self, "delete_binding"):
            self.delete_binding.disabled = not bool(records)

    def _refresh_global_binding_options(self) -> None:
        """Show shared templates compatible with the selected object/keypoint."""

        if not hasattr(self, "global_binding_template"):
            return
        keypoint = KEYPOINT_FROM_ZH[str(self.binding_keypoint.value)]
        object_name = self.object_name_by_display[str(self.binding_object.value)]
        records = global_keypoint_binding_options(
            self.project,
            object_name=object_name,
            keypoint=keypoint,
        )
        self.global_binding_id_by_display = {}
        for record in records:
            display = (
                f"{record['display_name']}｜来源 "
                f"{record.get('source_task_profile', 'custom')}｜"
                f"{str(record['binding_id'])[-6:]}"
            )
            self.global_binding_id_by_display[display] = str(
                record["binding_id"]
            )
        options = (NEW_GLOBAL_BINDING_OPTION, *self.global_binding_id_by_display)
        previous = str(getattr(self.global_binding_template, "value", ""))
        self.suppress_events = True
        try:
            self.global_binding_template.options = options
            self.global_binding_template.value = (
                previous if previous in options else options[0]
            )
        finally:
            self.suppress_events = False

    def _apply_selected_global_binding(
        self, *, allow_create: bool
    ) -> dict[str, Any] | None:
        """Apply the visible shared-template selection and refresh immediately."""

        if not self._selected_phase_allows_body_pose_editing():
            self._set_status(
                "开爪/闭爪阶段不允许建立身体关键点绑定。", error=True
            )
            return None
        index = self._selected_keyframe_index()
        keypoint = KEYPOINT_FROM_ZH[str(self.binding_keypoint.value)]
        object_name = self.object_name_by_display[str(self.binding_object.value)]
        attempts = max(1, int(self.comp_replan_attempts.value))
        selected_template = str(self.global_binding_template.value)
        try:
            if selected_template == NEW_GLOBAL_BINDING_OPTION:
                if not allow_create:
                    return None
                record = save_current_keypoint_binding_globally(
                    self.project,
                    keyframe_index=index,
                    keypoint=keypoint,
                    object_name=object_name,
                    display_name=str(self.global_binding_name.value),
                    replan_attempts=attempts,
                )
                action = "已将当前姿态保存为全局共享点"
            else:
                binding_id = self.global_binding_id_by_display[selected_template]
                record = apply_global_keypoint_binding(
                    self.project,
                    keyframe_index=index,
                    keypoint=keypoint,
                    object_name=object_name,
                    binding_id=binding_id,
                    replan_attempts=attempts,
                )
                action = "已用共享点立即覆写当前关键点目标"
        except Exception as exc:
            self._set_status(f"绑定/共享点应用失败：{exc}", error=True)
            return None
        invalidate_preview_solution_from_phase(self.project, index)
        sync_active_task_segment(self.project)
        self._refresh_binding_list()
        self._refresh_global_binding_options()
        self.suppress_events = True
        try:
            self.keypoint_select.value = KEYPOINT_ZH[keypoint]
            self.keypoint_constrained.value = True
        finally:
            self.suppress_events = False
        self.refresh_keyframe_editor()
        self.refresh_robot()
        pose = self.keyframes[index]["poses"][keypoint]
        position = np.asarray(pose["position"], dtype=np.float64)
        self._set_status(
            f"{action}：{record['display_name']}。"
            f"{KEYPOINT_ZH[keypoint]}目标已按当前"
            f"{self.object_display_by_name[object_name]}位姿重建为 "
            f"[{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}] m。"
            "关键点坐标系已经移动；机器人网格仍按约定在点击“预览求解当前 Phase IK”后更新。"
            "物体绑定不会自动启用补偿；需要时请单独勾选“所选绑定点启用 Rollout 补偿”。"
        )
        return record

    def _refresh_compensation_keypoint_control(self) -> None:
        if not hasattr(self, "compensate_selected_keypoint"):
            return
        index = self._selected_keyframe_index()
        phase = self.keyframes[index]
        keypoint = KEYPOINT_FROM_ZH[str(self.binding_keypoint.value)]
        pose = phase["poses"][keypoint]
        selected = set(
            str(name)
            for name in phase["runtime_compensation"].get("keypoints", [])
        )
        self.suppress_events = True
        try:
            self.compensate_selected_keypoint.value = keypoint in selected
            self.compensate_selected_keypoint.disabled = not (
                self._selected_phase_allows_body_pose_editing()
                and bool(pose.get("link_enabled", False))
            )
        finally:
            self.suppress_events = False

    def _keypoint_solution_is_qualified(
        self, keyframe_index: int, keypoint: str
    ) -> bool:
        records = self.project.get("solution", {}).get("records", [])
        if int(keyframe_index) >= len(records):
            return False
        error = records[int(keyframe_index)].get("errors", {}).get(str(keypoint))
        if error is None:
            return False
        return (
            float(error["position_error_m"])
            <= float(self.project["solver"]["position_gate_m"])
            and float(error["rotation_error_deg"])
            <= float(self.project["solver"]["rotation_gate_deg"])
        )

    def _build_scene(self) -> None:
        self.server.scene.add_grid(
            "/editor/grid",
            width=8.0,
            height=8.0,
            cell_size=0.25,
            cell_thickness=0.5,
            section_size=1.0,
            section_thickness=1.0,
            position=(0.0, 0.0, 0.002),
        )
        for frame in self.project["interaction_frames"]:
            name = str(frame["name"])
            safe = name.replace("/", "_").replace(":", "_")
            self.interaction_frames[name] = self.server.scene.add_frame(
                f"/interaction_targets/{safe}/frame",
                axes_length=0.12,
                axes_radius=0.004,
                origin_color=(255, 165, 35),
                position=np.asarray(frame["position"]),
                wxyz=_quat(frame["quaternion_wxyz"]),
            )
            self.interaction_labels[name] = self.server.scene.add_label(
                f"/interaction_targets/{safe}/label",
                self.target_display_by_name[name],
                position=np.asarray(frame["position"]) + np.array([0.0, 0.0, 0.14]),
                font_size_mode="scene",
                font_scene_height=0.048,
            )
        for keypoint in KEYPOINT_ORDER:
            color = KEYPOINT_COLORS[keypoint]
            self.keypoint_frames[keypoint] = self.server.scene.add_frame(
                f"/keypoints/{keypoint}/frame",
                axes_length=0.09,
                axes_radius=0.003,
                origin_color=color,
            )
            self.keypoint_paths[keypoint] = self.server.scene.add_line_segments(
                f"/keypoints/{keypoint}/trajectory",
                points=_polyline_segments(_trajectory(self.project, keypoint)),
                colors=color,
                line_width=3.0 if "hand" in keypoint else 1.5,
            )
        root = self.project["robot"]["interaction_start"]
        self.root_control = self.server.scene.add_transform_controls(
            "/controls/interaction_start_root",
            scale=0.55,
            active_axes=(True, True, False),
            disable_sliders=False,
            translation_limits=((-10, 10), (-10, 10), (float(root["position"][2]), float(root["position"][2]))),
            rotation_limits=((0.0, 0.0), (0.0, 0.0), (-math.pi, math.pi)),
            position=np.asarray(root["position"]),
            wxyz=yaw_wxyz(float(root["yaw_rad"])),
        )
        self.sonic_route_line = self.server.scene.add_line_segments(
            "/sonic_navigation/previous_to_goal",
            points=np.asarray([[root["position"], root["position"]]], dtype=np.float32),
            colors=(40, 220, 255),
            line_width=4.0,
            visible=False,
        )

        @self.root_control.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            with self.lock:
                position = np.asarray(self.root_control.position, dtype=np.float64)
                yaw = yaw_from_wxyz(self.root_control.wxyz)
                if self._active_segment_is_ik():
                    previous_z = float(
                        self.project["robot"]["interaction_start"]["position"][2]
                    )
                    position[2] = previous_z
                    self.project["robot"]["interaction_start"] = {
                        "position": position.tolist(),
                        "yaw_rad": yaw,
                    }
                    self.project.pop("solution", None)
                    synchronize_unconstrained_keypoint_poses(
                        self.project, model=self.model, data=self.data
                    )
                    self.refresh_paths()
                elif self._active_segment_is_sonic():
                    navigation = self._active_segment()["navigation"]
                    editing_start = bool(
                        self._active_segment_is_first_sonic()
                        and hasattr(self, "sonic_edit_start")
                        and self.sonic_edit_start.value
                    )
                    if editing_start:
                        position[2] = float(
                            navigation["start_root_position"][2]
                        )
                        navigation["start_root_position"] = position.tolist()
                        navigation["start_facing_yaw_rad"] = yaw
                    else:
                        position[2] = float(
                            navigation["goal_root_position"][2]
                        )
                        navigation["goal_root_position"] = position.tolist()
                        navigation["goal_facing_yaw_rad"] = yaw
                else:
                    return
                self._sync_root_control()
                self._refresh_segment_controls()
                self._refresh_sonic_visualization()
                self.refresh_robot()

        @self.root_control.on_drag_end
        def _(_) -> None:
            if self._active_segment_is_ik():
                self._set_status("当前 IK 段交互起点已更新；确认后请保存项目。")
            elif (
                self._active_segment_is_first_sonic()
                and hasattr(self, "sonic_edit_start")
                and self.sonic_edit_start.value
            ):
                self._set_status(
                    "首段 SONIC 起点已更新。"
                    "关闭“编辑首段 SONIC 起点”后继续设置终点。"
                )
            else:
                self._set_status("SONIC 导航终点和朝向已更新。")

        self._build_initial_joint_controls()
        # The asset-pose transform control is created only when authoring mode
        # is enabled.  Creating it hidden during page construction left an
        # orphaned Three.js transform node after a Task/GUI reset in Viser
        # 1.0.x; revealing that stale node was the source of the immediate
        # browser error reported when enabling asset editing.
        self.object_pose_control = None

    def _create_object_pose_control(self) -> Any:
        """Create the Task-global asset gizmo for the current scene generation."""

        if self.object_pose_control is not None:
            return self.object_pose_control
        frame = self._selected_object_frame()
        generation = int(self.scene_generation)
        control = self.server.scene.add_transform_controls(
            "/controls/selected_object_rigid_pose",
            scale=0.38,
            position=np.asarray(frame["position"], dtype=np.float64),
            wxyz=_quat(frame["quaternion_wxyz"]),
            visible=True,
        )
        self.object_pose_control = control

        @control.on_update
        def _(_, *, source_control: Any = control) -> None:
            if (
                self.suppress_events
                or generation != int(self.scene_generation)
                or self.object_pose_control is not source_control
                or not hasattr(self, "object_pose_select")
            ):
                return
            with self.lock:
                self._commit_selected_object_pose(
                    position=np.asarray(source_control.position, dtype=np.float64),
                    quaternion_wxyz=_quat(source_control.wxyz),
                    continuous_drag=True,
                )

        @control.on_drag_end
        def _(_, *, source_control: Any = control) -> None:
            if (
                generation == int(self.scene_generation)
                and self.object_pose_control is source_control
                and hasattr(self, "object_pose_select")
            ):
                with self.lock:
                    self._commit_selected_object_pose(
                        position=np.asarray(
                            source_control.position, dtype=np.float64
                        ),
                        quaternion_wxyz=_quat(source_control.wxyz),
                        continuous_drag=False,
                    )
                    self._check_selected_object_stability()
        return control

    def _remove_object_pose_control(self) -> None:
        """Remove the optional asset gizmo without touching authored poses."""

        control = self.object_pose_control
        self.object_pose_control = None
        if control is None:
            return
        try:
            control.remove()
        except KeyError:
            # A page-level scene reset may already have removed the handle.
            pass

    def _selected_object_frame(self) -> dict[str, Any]:
        object_name = self.asset_name_by_display[str(self.object_pose_select.value)]
        if not object_name:
            raise ValueError("当前场景没有可编辑的物理根资产")
        return next(
            item
            for item in self.project["object_frames"]
            if str(item["name"]) == object_name
        )

    @staticmethod
    def _object_rpy_deg(frame: dict[str, Any]) -> np.ndarray:
        quaternion = _quat(frame["quaternion_wxyz"])
        return Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_euler(
            "xyz", degrees=True
        )

    def _commit_selected_object_pose(
        self,
        *,
        position: np.ndarray,
        quaternion_wxyz: np.ndarray,
        continuous_drag: bool = False,
    ) -> None:
        """Commit one authoring pose and preserve all object-relative targets."""

        frame = self._selected_object_frame()
        object_name = str(frame["name"])
        old_position = np.asarray(frame["position"], dtype=np.float64)
        old_quaternion = _quat(frame["quaternion_wxyz"])
        new_position = np.asarray(position, dtype=np.float64).reshape(3)
        new_quaternion = _quat(quaternion_wxyz)
        old_rotation = wxyz_to_matrix(old_quaternion)
        new_rotation = wxyz_to_matrix(new_quaternion)
        for target in self.project["interaction_frames"]:
            if str(target.get("object_name", "")) != object_name:
                continue
            relative_position = old_rotation.T @ (
                np.asarray(target["position"], dtype=np.float64) - old_position
            )
            relative_rotation = old_rotation.T @ wxyz_to_matrix(
                target["quaternion_wxyz"]
            )
            target["position"] = (
                new_position + new_rotation @ relative_position
            ).tolist()
            target["quaternion_wxyz"] = Rotation.from_matrix(
                new_rotation @ relative_rotation
            ).as_quat()[[3, 0, 1, 2]].tolist()
        update_object_frame_pose(
            self.project,
            object_name,
            position=new_position,
            quaternion_wxyz=new_quaternion,
        )
        self.project["scene"].setdefault("object_pose_overrides", {})[
            object_name
        ] = {
            "position": new_position.tolist(),
            "quaternion_wxyz": new_quaternion.tolist(),
            "mjcf_body_name": frame.get("mjcf_body_name"),
        }
        frame.pop("physical_stability_check", None)
        self.project.pop("solution", None)
        self.phase_playback_cache = None
        self.phase_playback_cache_fingerprint = ""
        self._apply_object_pose_to_preview(frame)
        self._sync_interaction_target_handles()
        self.refresh_paths()
        if self.keypoint_frames:
            self.refresh_keypoint_frames()
            self._sync_keypoint_controls_to_targets()
        self._refresh_asset_preview_scene(drag_finished=not continuous_drag)
        if not continuous_drag:
            self._refresh_object_pose_details()
            # Task-global scene layout is authoring data, not a transient UI
            # preview. Persist once per completed drag/numeric apply so a
            # restart cannot silently restore the source MJCF layout. The
            # tracked project JSON then correctly appears as a repository
            # modification until the user commits it.
            save_project(self.project)

    def _sync_interaction_target_handles(self) -> None:
        """Move existing target handles without rebuilding scene nodes."""

        selected_name = str(self.project["selected_interaction_frame"])
        selected_target: dict[str, Any] | None = None
        for target in self.project["interaction_frames"]:
            name = str(target["name"])
            position = np.asarray(target["position"], dtype=np.float64)
            quaternion = _quat(target["quaternion_wxyz"])
            if name in self.interaction_frames:
                self.interaction_frames[name].position = position
                self.interaction_frames[name].wxyz = quaternion
                self.interaction_labels[name].position = position + np.asarray(
                    [0.0, 0.0, 0.14], dtype=np.float64
                )
            if name == selected_name:
                selected_target = target
        if self.target_control is not None and selected_target is not None:
            self.suppress_events = True
            try:
                self.target_control.position = np.asarray(
                    selected_target["position"], dtype=np.float64
                )
                self.target_control.wxyz = _quat(
                    selected_target["quaternion_wxyz"]
                )
            finally:
                self.suppress_events = False

    def _refresh_asset_preview_scene(self, *, drag_finished: bool) -> None:
        """Publish authored asset poses without resetting the robot preview."""

        if isinstance(self.scene, RobotMeshMujocoScene):
            self.scene.update_task_from_mjdata(self.data)
            if drag_finished:
                self.scene.refresh_environment_from_mjdata(self.data)
            return
        # Mesh render mode is not the default remote editor, and its upstream
        # scene wrapper does not expose separate Task/robot update methods.
        self.scene.update_from_mjdata(self.data)

    def _refresh_object_pose_details(
        self, result: dict[str, Any] | None = None
    ) -> None:
        if not hasattr(self, "object_property_panel"):
            return
        frame = self._selected_object_frame()
        properties = mjcf_object_body_properties(self.model, frame)
        if result is None:
            result = frame.get("physical_stability_check")
        position = np.asarray(frame["position"], dtype=np.float64)
        rpy = self._object_rpy_deg(frame)
        self.suppress_events = True
        try:
            self.object_pose_position.value = position
            self.object_pose_rpy_deg.value = rpy
        finally:
            self.suppress_events = False
        mass = (
            "未知"
            if properties["mass_kg"] is None
            else f"{float(properties['mass_kg']):.3f} kg"
        )
        if result is None:
            stability = "尚未检查"
        elif result.get("stable") is True:
            stability = (
                "稳定（固定约束）"
                if result.get("stability_source") == "fixed_constraint"
                else "稳定（隔离物理释放 1.0 s）"
            )
        elif result.get("stable") is False:
            stability = "⚠ 不稳定"
        else:
            stability = "⚠ 无法检查"
        self.object_property_panel.content = (
            f"### 当前物体：{self.object_display_by_name[str(frame['name'])]}\n"
            f"- 物理属性：**{properties['mobility_zh']}**\n"
            f"- MJCF body：`{properties['body_name'] or '无'}`\n"
            f"- 质量：{mass}\n"
            f"- 直接碰撞/视觉 geom 数：{int(properties['geom_count'])}\n"
            f"- 稳定性：**{stability}**"
        )
        if result is None:
            self.object_stability_panel.content = (
                "拖动场景坐标系后会自动检查；也可以输入数值位姿后点击应用。"
            )
        elif result.get("stable") is True and result.get(
            "stability_source"
        ) == "isolated_free_body_release":
            self.object_stability_panel.content = (
                f"物理检查通过：最大位移 "
                f"{1000.0 * float(result['max_translation_m']):.1f} mm，"
                f"最大转角 {float(result['max_rotation_deg']):.2f}°，"
                "检查使用隔离 MuJoCo 状态。"
            )
        elif result.get("stable") is True:
            self.object_stability_panel.content = (
                "该物体由 MJCF 固定约束保持位姿，不依赖重力平衡。"
            )
        else:
            self.object_stability_panel.content = (
                f"⚠ {result.get('warning', '当前设定位姿未通过稳定性检查')}"
            )

    def _check_selected_object_stability(self) -> dict[str, Any]:
        frame = self._selected_object_frame()
        result = validate_object_pose_physical_stability(
            mjcf_path=self.project["scene"]["mjcf_path"],
            object_frames=self.project["object_frames"],
            object_name=str(frame["name"]),
        )
        result["checked_unix_time"] = time.time()
        frame["physical_stability_check"] = copy.deepcopy(result)
        self._refresh_object_pose_details(result)
        if result.get("stable") is True:
            detail = (
                "固定刚体由约束保持"
                if result.get("stability_source") == "fixed_constraint"
                else f"自由刚体最大漂移 {1000.0 * float(result['max_translation_m']):.1f} mm"
            )
            self._set_status(
                "物体位姿已写入当前项目，绑定与交互点已同步；"
                f"物理稳定性检查通过（{detail}）。"
            )
        else:
            self._set_status(
                "物体位姿已保留，但物理稳定性检查给出警告："
                f"{result.get('warning', '未知原因')} ",
                error=True,
            )
        return result

    def _apply_object_pose_to_preview(self, frame: dict[str, Any]) -> None:
        """Apply an authored asset-root pose to this browser preview only."""
        del frame  # All authored poses must survive the next robot ref refresh.
        apply_object_frame_poses_to_mujoco(
            self.model, self.data, self.project["object_frames"]
        )

    def _sync_object_pose_control(self) -> None:
        if not hasattr(self, "object_pose_select"):
            return
        if self.object_pose_control is None:
            if not bool(self.object_pose_mode.value):
                return
            self._create_object_pose_control()
        object_name = self.asset_name_by_display[str(self.object_pose_select.value)]
        if not object_name:
            self._remove_object_pose_control()
            return
        frame = next(
            item
            for item in self.project["object_frames"]
            if str(item["name"]) == object_name
        )
        self.suppress_events = True
        try:
            self.object_pose_control.position = np.asarray(frame["position"])
            self.object_pose_control.wxyz = _quat(frame["quaternion_wxyz"])
        finally:
            self.suppress_events = False
        self._refresh_object_pose_details()

    def _joint_control_basis(self, joint_id: int) -> np.ndarray:
        """Return a world basis whose local Z axis is the MuJoCo hinge axis."""

        axis = np.asarray(self.data.xaxis[int(joint_id)], dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1.0e-12)
        helper = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(axis[2])) < 0.85
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        local_x = np.cross(helper, axis)
        local_x /= max(float(np.linalg.norm(local_x)), 1.0e-12)
        local_y = np.cross(axis, local_x)
        return np.column_stack([local_x, local_y, axis])

    def _build_initial_joint_controls(self) -> None:
        root = self.project["robot"]["interaction_start"]
        apply_reference(
            self.model,
            self.data,
            root_position=root["position"],
            root_quaternion_wxyz=yaw_wxyz(float(root["yaw_rad"])),
            full_dof=self.project["robot"]["default_full_dof"],
        )
        for dof_index, joint_name in enumerate(VLA_PICKER_DOF_NAMES):
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if joint_id < 0:
                raise ValueError(f"场景缺少全身姿态关节：{joint_name}")
            basis = self._joint_control_basis(joint_id)
            control = self.server.scene.add_transform_controls(
                f"/controls/operation_initial_joints/{joint_name}",
                scale=0.075,
                line_width=4.0,
                active_axes=(True, True, False),
                disable_axes=True,
                disable_sliders=True,
                disable_rotations=False,
                depth_test=False,
                position=np.asarray(self.data.xanchor[joint_id], dtype=np.float64),
                wxyz=_quat(
                    Rotation.from_matrix(basis).as_quat()[[3, 0, 1, 2]]
                ),
                visible=False,
            )
            self.initial_joint_controls[joint_name] = control
            self.initial_joint_control_ids[joint_name] = int(joint_id)

            def on_drag_start(
                _: Any,
                *, joint_name: str = joint_name,
                joint_id: int = int(joint_id),
                dof_index: int = dof_index,
                control: Any = control,
            ) -> None:
                if not self._editing_initial_pose():
                    return
                self.active_initial_joint = joint_name
                self.initial_joint_drag_state[joint_name] = {
                    "start_q": float(
                        self.project["robot"]["default_full_dof"][dof_index]
                    ),
                    "start_rotation": wxyz_to_matrix(control.wxyz),
                    "axis_world": np.asarray(
                        self.data.xaxis[joint_id], dtype=np.float64
                    ).copy(),
                }

            def on_update(
                _: Any,
                *, joint_name: str = joint_name,
                dof_index: int = dof_index,
                control: Any = control,
            ) -> None:
                if self.suppress_events or not self._editing_initial_pose():
                    return
                state = self.initial_joint_drag_state.get(joint_name)
                if state is None:
                    return
                try:
                    delta_rotation = (
                        wxyz_to_matrix(control.wxyz)
                        @ np.asarray(
                            state["start_rotation"], dtype=np.float64
                        ).T
                    )
                    delta_angle = float(
                        np.dot(
                            Rotation.from_matrix(
                                delta_rotation
                            ).as_rotvec(),
                            np.asarray(
                                state["axis_world"], dtype=np.float64
                            ),
                        )
                    )
                    edited = np.asarray(
                        self.project["robot"]["default_full_dof"],
                        dtype=np.float64,
                    ).copy()
                    edited[dof_index] = (
                        float(state["start_q"]) + delta_angle
                    )
                    set_operation_initial_full_dof(
                        self.project, edited, model=self.model
                    )
                    self.phase_playback_cache = None
                    self.phase_playback_cache_fingerprint = ""
                    self.refresh_robot()
                except Exception as exc:
                    self.active_initial_joint = None
                    self.initial_joint_drag_state.pop(joint_name, None)
                    self._set_status(
                        f"{joint_name} 姿态预览更新失败：{exc}。"
                        "共享 Auto Route 姿态文件没有被修改。",
                        error=True,
                    )

            def on_drag_end(
                _: Any,
                *, joint_name: str = joint_name,
            ) -> None:
                if not self._editing_initial_pose():
                    return
                self.active_initial_joint = None
                self.initial_joint_drag_state.pop(joint_name, None)
                self.refresh_robot()
                self._set_status(
                    f"已预览更新 {joint_name}，尚未写入共用姿态文件。"
                    "确认整体姿态后请点击“保存为 Auto Route / IK 共用默认姿态”。"
                )

            control.on_drag_start(on_drag_start)
            control.on_update(on_update)
            control.on_drag_end(on_drag_end)

    def _refresh_initial_joint_controls(self) -> None:
        if not self.initial_joint_controls:
            return
        self.suppress_events = True
        try:
            for joint_name, control in self.initial_joint_controls.items():
                if joint_name == self.active_initial_joint:
                    continue
                joint_id = self.initial_joint_control_ids[joint_name]
                basis = self._joint_control_basis(joint_id)
                control.position = np.asarray(
                    self.data.xanchor[joint_id], dtype=np.float64
                )
                control.wxyz = _quat(
                    Rotation.from_matrix(basis).as_quat()[[3, 0, 1, 2]]
                )
        finally:
            self.suppress_events = False

    def _build_gui(self) -> None:
        self.stage_index = 0
        # Two mutually exclusive editor surfaces: shared pose in first SONIC
        # (0), and the single-page IK phase editor (1).
        self.stage_handles: list[list[Any]] = [[] for _ in range(2)]
        self.task_header = self.ui.add_markdown(
            "## 第一步：选择 Task 与场景"
        )
        task_options = tuple(
            self._task_option(task_id)
            for task_id in (*BUILTIN_TASK_PROFILES, "custom")
        )
        current_task_id = self._current_task_id()
        self.task_select = self.ui.add_dropdown(
            "Task 场景",
            task_options,
            initial_value=self._task_option(current_task_id),
        )
        custom_selected = current_task_id == "custom"
        self.custom_scene_path = self.ui.add_text(
            "自定义 MJCF/XML 路径",
            initial_value=str(self.project["scene"]["mjcf_path"]),
            visible=custom_selected,
        )
        self.custom_metadata_path = self.ui.add_text(
            "自定义 metadata JSON 路径（可留空）",
            initial_value=str(self.project["scene"].get("metadata_path") or ""),
            visible=custom_selected,
        )
        self.custom_project_path = self.ui.add_text(
            "自定义 Task 项目保存路径",
            initial_value=str(
                self.project.get(
                    "project_path",
                    REPO_ROOT
                    / "data/g1_interactive_ik_projects/custom/task_composition_project.json",
                )
            ),
            visible=custom_selected,
        )
        self.new_blank_task_button = self.ui.add_button(
            "加载所选场景并新建编排（含首段 SONIC）", color="blue"
        )
        self.open_saved_task_button = self.ui.add_button(
            "打开所选 Task 已保存的编排"
        )
        self.save_and_export_task_button = self.ui.add_button(
            "保存整个 Task 并导出物理 Rollout", color="green"
        )
        existing_rollout_target = self._expected_rollout_target_path()
        self.export_task_target_path = self.ui.add_markdown(
            self._rollout_target_markdown(
                existing_rollout_target if existing_rollout_target.is_file() else None
            )
        )
        self.task_asset_folder = self.ui.add_folder(
            "场景资产（可选）", expand_by_default=False
        )
        with self.task_asset_folder:
            self.task_asset_header = self.ui.add_markdown(
                "系统会从当前 Task 的 MJCF 自动识别物理根资产。只有物理根资产可改位姿；"
                "关节/子刚体和 metadata 语义点仍可用于关键点绑定，但不能当作独立资产移动。"
            )
            editable_count = len(self.asset_display_by_name)
            binding_only_count = len(self.object_display_by_name) - editable_count
            self.task_asset_inventory = self.ui.add_markdown(
                f"已识别 **{editable_count}** 个可编辑物理根资产，"
                f"**{binding_only_count}** 个仅绑定对象/语义目标。"
            )
            self.object_pose_mode = self.ui.add_checkbox(
                "编辑场景物体", False
            )
            self.object_pose_mode.disabled = editable_count == 0
            self.object_pose_select = self.ui.add_dropdown(
                "当前物理根资产",
                tuple(self.asset_name_by_display),
                initial_value=next(iter(self.asset_name_by_display)),
                visible=False,
            )
            self.object_property_panel = self.ui.add_markdown(
                "选择一个物体后显示其 MJCF 物理属性。", visible=False
            )
            self.object_pose_position = self.ui.add_vector3(
                "位置 XYZ（m）",
                initial_value=np.zeros(3, dtype=np.float64),
                step=0.005,
                visible=False,
            )
            self.object_pose_rpy_deg = self.ui.add_vector3(
                "姿态 RPY（度）",
                initial_value=np.zeros(3, dtype=np.float64),
                step=1.0,
                visible=False,
            )
            self.object_pose_apply_button = self.ui.add_button(
                "应用位姿并检查稳定性", color="blue", visible=False
            )
            self.object_stability_check_button = self.ui.add_button(
                "重新检查稳定性", visible=False
            )
            self.object_stability_panel = self.ui.add_markdown(
                "尚未检查。", visible=False
            )
            self.duplicate_selected_asset_button = self.ui.add_button(
                "复制当前资产（添加同类实例）",
                color="green",
                visible=False,
            )
            self.delete_selected_asset_button = self.ui.add_button(
                "从当前 Task 删除该资产",
                color="red",
                visible=False,
            )
            self.custom_asset_mjcf_path = self.ui.add_text(
                "添加独立资产 MJCF/XML 路径",
                initial_value="",
            )
            self.custom_asset_display_name = self.ui.add_text(
                "新增资产显示名称（可留空）",
                initial_value="",
            )
            self.add_custom_asset_button = self.ui.add_button(
                "将该资产加入当前 Task 场景", color="blue"
            )
            self.custom_asset_help = self.ui.add_markdown(
                "路径应指向独立场景资产 MJCF，不应包含另一台机器人。导入后会生成当前"
                "项目专属场景 XML；预览、保存和物理 Rollout 都读取同一份资产清单。"
            )
        self.segment_header = self.ui.add_markdown(
            "## 第二步：编排任务段\n第一段固定为 SONIC 导航；第二段起按执行顺序组合 IK 与后续 SONIC。"
        )
        segment_options = self._segment_options()
        self.segment_select = self.ui.add_dropdown(
            "当前任务段",
            segment_options,
            initial_value=segment_options[max(0, self._selected_segment_index())],
        )
        self.add_ik_segment_button = self.ui.add_button(
            "在当前段后新增 IK 操作段", color="blue"
        )
        self.add_sonic_segment_button = self.ui.add_button(
            "在当前段后新增 SONIC 导航段", color="blue"
        )
        self.move_segment_up_button = self.ui.add_button("当前段上移")
        self.move_segment_down_button = self.ui.add_button("当前段下移")
        self.delete_segment_button = self.ui.add_button("删除当前段", color="red")
        self.segment_summary = self.ui.add_markdown("")
        self.sonic_edit_start = self.ui.add_checkbox(
            "编辑首段 SONIC 起点（关闭时编辑终点）", False
        )
        self.sonic_speed = self.ui.add_number(
            "SONIC 中段期望速度（m/s）", initial_value=0.40, min=0.10, max=0.45, step=0.01
        )
        self.sonic_handoff = self.ui.add_number(
            "进入本段的平滑交接时间（秒）", initial_value=1.0, min=0.8, max=1.5, step=0.02
        )
        self.stage_header = self.ui.add_markdown("")
        self.stage_help = self.ui.add_markdown("")

        def add(stage: int, handle: Any) -> Any:
            self.stage_handles[stage].append(handle)
            return handle

        def selected_task_id() -> str:
            selected = str(self.task_select.value)
            return next(
                task_id
                for task_id in (*BUILTIN_TASK_PROFILES, "custom")
                if self._task_option(task_id) == selected
            )

        def refresh_custom_task_inputs(_: Any) -> None:
            visible = selected_task_id() == "custom"
            self.custom_scene_path.visible = visible
            self.custom_metadata_path.visible = visible
            self.custom_project_path.visible = visible

        self.task_select.on_update(refresh_custom_task_inputs)

        @self.new_blank_task_button.on_click
        def _(_) -> None:
            try:
                task_id = selected_task_id()
                if task_id == "custom":
                    self._load_custom_task(blank=True)
                else:
                    self._load_builtin_task(task_id, blank=True)
            except Exception as exc:
                self._set_status(f"Task 场景加载失败：{exc}", error=True)

        @self.open_saved_task_button.on_click
        def _(_) -> None:
            try:
                task_id = selected_task_id()
                if task_id == "custom":
                    self._load_custom_task(blank=False)
                else:
                    self._load_builtin_task(task_id, blank=False)
            except Exception as exc:
                self._set_status(f"已保存 Task 打开失败：{exc}", error=True)

        @self.save_and_export_task_button.on_click
        def _(_) -> None:
            try:
                project_path = save_project(self.project)
                result = export_task_segment_plan(self.project)
                exported_path = Path(
                    result["task_segment_plan_file"]
                ).expanduser().resolve()
                self.export_task_target_path.content = (
                    self._rollout_target_markdown(exported_path)
                )
                self._set_status(
                    f"已保存完整可编辑 Task：`{project_path}`；"
                    f"已导出可直接执行的物理 Rollout 目标："
                    f"`{exported_path}`。共 {result['segment_count']} 段，"
                    f"其中 IK {result['ik_segment_count']} 段、SONIC "
                    f"{result['sonic_segment_count']} 段。"
                    + self.shared_binding_sync.last_summary
                )
            except Exception as exc:
                self._set_status(f"保存/物理 Rollout 导出失败：{exc}", error=True)

        @self.segment_select.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            if not self.task_segments:
                return
            selected = str(self.segment_select.value)
            index = self._segment_options().index(selected)
            segment = self.task_segments[index]
            activate_task_segment(
                self.project, str(segment["segment_id"]), sync_current=True
            )
            self._after_segment_change()
            self._set_status(
                f"已切换到 {task_segment_display_name(index, segment)}。"
            )

        @self.add_ik_segment_button.on_click
        def _(_) -> None:
            active = self._active_segment()
            if active is None:
                self._set_status(
                    "第一段必须先添加 SONIC 导航，用它定义随机初始状态之后的导航终点。",
                    error=True,
                )
                return
            current_id = str(active["segment_id"])
            segment = add_task_segment(
                self.project, "ik", after_segment_id=current_id
            )
            self._after_segment_change()
            self._set_status(
                f"已新增 {segment['name']}。其内部可继续按原方式增删和编辑 phase。"
            )

        @self.add_sonic_segment_button.on_click
        def _(_) -> None:
            active = self._active_segment()
            current_id = None if active is None else str(active["segment_id"])
            segment = add_task_segment(
                self.project, "sonic", after_segment_id=current_id
            )
            self._after_segment_change()
            self._set_status(
                f"已新增 {segment['name']}。请拖动场景中的 root 控件设置终点 XY 和朝向。"
            )

        def move_active_segment(offset: int) -> None:
            segment = self._active_segment()
            if segment is None:
                return
            move_task_segment(self.project, str(segment["segment_id"]), offset)
            self._after_segment_change()

        @self.move_segment_up_button.on_click
        def _(_) -> None:
            move_active_segment(-1)

        @self.move_segment_down_button.on_click
        def _(_) -> None:
            move_active_segment(1)

        @self.delete_segment_button.on_click
        def _(_) -> None:
            segment = self._active_segment()
            if segment is None:
                return
            try:
                delete_task_segment(self.project, str(segment["segment_id"]))
                self._after_segment_change()
                self._set_status(f"已删除任务段：{segment['name']}。")
            except Exception as exc:
                self._set_status(f"无法删除当前任务段：{exc}", error=True)

        def update_sonic_settings(_: Any) -> None:
            if self.suppress_events or not self._active_segment_is_sonic():
                return
            segment = self._active_segment()
            navigation = segment["navigation"]
            navigation["nominal_speed_m_s"] = float(self.sonic_speed.value)
            segment["handoff_duration_s"] = float(self.sonic_handoff.value)
            self._refresh_segment_controls()

        self.sonic_speed.on_update(update_sonic_settings)
        self.sonic_handoff.on_update(update_sonic_settings)

        @self.sonic_edit_start.on_update
        def _(_) -> None:
            if self.suppress_events or not self._active_segment_is_first_sonic():
                return
            self._sync_root_control()
            self._refresh_sonic_visualization()
            self._refresh_segment_controls()
            mode = "起点" if self.sonic_edit_start.value else "终点"
            self._set_status(f"当前 root 控件正在编辑首段 SONIC {mode}。")

        # 共享默认姿态只在首段 SONIC 中编辑。
        self.initial_pose_mode = add(0, self.ui.add_checkbox(
            "编辑 Auto Route / IK 共用默认姿态（29 个全身关节）", False
        ))
        self.solve_initial_pose_button = add(0, self.ui.add_button(
            "保存为 Auto Route / IK 共用默认姿态", color="blue"
        ))
        self.reset_initial_pose_button = add(0, self.ui.add_button(
            "放弃修改并重新读取共用默认姿态"
        ))
        @self.object_pose_mode.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            try:
                if self.object_pose_mode.value:
                    self._sync_object_pose_control()
                else:
                    self._remove_object_pose_control()
                self._apply_stage_visibility()
                if self.object_pose_mode.value:
                    self._set_status(
                        "已进入物体位姿配置模式。选择物体后才显示它的固定/自由属性与"
                        "位姿；拖动结束会立即保存项目，并在隔离物理状态中自动检查稳定性。"
                    )
            except Exception as exc:
                # Keep the editor usable and surface the actual failure instead
                # of letting an uncaught Viser callback disconnect the page.
                self.suppress_events = True
                try:
                    self.object_pose_mode.value = False
                finally:
                    self.suppress_events = False
                self._remove_object_pose_control()
                self._apply_stage_visibility()
                self._set_status(f"场景物体编辑模式启用失败：{exc}", error=True)

        @self.object_pose_select.on_update
        def _(_) -> None:
            if not self.suppress_events:
                self._sync_object_pose_control()

        @self.object_pose_apply_button.on_click
        def _(_) -> None:
            if self.suppress_events:
                return
            try:
                quaternion_xyzw = Rotation.from_euler(
                    "xyz",
                    np.asarray(self.object_pose_rpy_deg.value, dtype=np.float64),
                    degrees=True,
                ).as_quat()
                self._commit_selected_object_pose(
                    position=np.asarray(
                        self.object_pose_position.value, dtype=np.float64
                    ),
                    quaternion_wxyz=quaternion_xyzw[[3, 0, 1, 2]],
                )
                self._sync_object_pose_control()
                self._check_selected_object_stability()
            except Exception as exc:
                self._set_status(f"物体位姿应用失败：{exc}", error=True)

        @self.object_stability_check_button.on_click
        def _(_) -> None:
            try:
                self._check_selected_object_stability()
            except Exception as exc:
                self._set_status(f"物理稳定性检查失败：{exc}", error=True)

        @self.duplicate_selected_asset_button.on_click
        def _(_) -> None:
            if self.suppress_events:
                return
            try:
                sync_active_task_segment(self.project)
                source = self._selected_object_frame()
                source_display = self.asset_display_by_name[str(source["name"])]
                record = duplicate_project_asset(
                    self.project,
                    object_name=str(source["name"]),
                )
                new_name = str(record["new_object_name"])
                self._replace_project_in_page(self.project)
                self.suppress_events = True
                try:
                    self.object_pose_mode.value = True
                    self.object_pose_select.value = self.asset_display_by_name[
                        new_name
                    ]
                finally:
                    self.suppress_events = False
                self._sync_object_pose_control()
                self._apply_stage_visibility()
                self._set_status(
                    f"已复制“{source_display}”并添加同类资产“{record['display_name']}”。"
                    "新实例默认沿世界 +X 平移 0.20 m，已自动选中；可继续拖动并检查稳定性。"
                    f"场景已原子保存到 `{record['generated_scene_mjcf_path']}`。"
                )
            except Exception as exc:
                self._set_status(f"复制当前资产失败：{exc}", error=True)

        @self.delete_selected_asset_button.on_click
        def _(_) -> None:
            if self.suppress_events:
                return
            try:
                sync_active_task_segment(self.project)
                source = self._selected_object_frame()
                source_name = str(source["name"])
                source_display = self.asset_display_by_name[source_name]
                record = delete_project_asset(
                    self.project,
                    object_name=source_name,
                )
                self._replace_project_in_page(self.project)
                self._set_status(
                    f"已从当前 Task 删除资产“{source_display}”，同时移除 "
                    f"{len(record['removed_interaction_frame_names'])} 个所属交互点并解除 "
                    f"{record['unlinked_binding_count']} 条 Phase 绑定。"
                    "外部源 MJCF/mesh 和跨 Task 共享绑定模板均未删除。"
                    f"场景已原子保存到 `{record['generated_scene_mjcf_path']}`。"
                )
            except Exception as exc:
                self._set_status(f"删除当前资产失败：{exc}", error=True)

        @self.add_custom_asset_button.on_click
        def _(_) -> None:
            source_text = str(self.custom_asset_mjcf_path.value).strip()
            if not source_text:
                self._set_status("请先填写要添加的独立资产 MJCF/XML 路径。", error=True)
                return
            try:
                sync_active_task_segment(self.project)
                record = import_mjcf_asset_into_project(
                    self.project,
                    asset_mjcf_path=source_text,
                    display_name=str(self.custom_asset_display_name.value),
                )
                imported_names = record.get("discovered_object_names", [])
                self._replace_project_in_page(self.project)
                self._set_status(
                    f"已导入资产“{record['display_name']}”，识别到 "
                    f"{len(imported_names)} 个物理根对象。项目专属场景为："
                    f"`{record['generated_scene_mjcf_path']}`。"
                )
            except Exception as exc:
                self._set_status(f"自定义资产导入失败：{exc}", error=True)

        @self.initial_pose_mode.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            self.refresh_robot()
            self._apply_stage_visibility()
            if self.initial_pose_mode.value:
                self._set_status(
                    "已显示 29 个局部关节旋转环。当前姿态从 Auto Route "
                    "共用默认姿态开始；可旋转腿、腰、肩、肘和腕的全部关节。"
                    "调整完成后必须点击保存，Auto Route 才会读取新姿态。"
                )

        @self.solve_initial_pose_button.on_click
        def _(_) -> None:
            try:
                result = save_shared_auto_route_default_full_dof(
                    self.project, model=self.model
                )
                save_project(self.project)
                self.phase_playback_cache = None
                self.phase_playback_cache_fingerprint = ""
                self.suppress_events = True
                try:
                    self.initial_pose_mode.value = False
                finally:
                    self.suppress_events = False
                self.refresh_robot()
                self._apply_stage_visibility()
                self._set_status(
                    "共用默认姿态已保存。IK 与 Auto Route 现在读取同一个 "
                    f"29-DoF 姿态文件：`{result['path']}`；"
                    f"回读误差 {result['reload_max_joint_error_rad']:.2e} rad。"
                    + (
                        "已返回首段 SONIC 终点编辑。"
                        if self._active_segment_is_first_sonic()
                        else "已返回当前 IK 段；该段起点继续自动继承上一段终态。"
                    )
                )
            except Exception as exc:
                self._set_status(
                    f"共用默认姿态保存失败，原文件未替换：{exc}",
                    error=True,
                )

        @self.reset_initial_pose_button.on_click
        def _(_) -> None:
            reset_to_auto_route_default_pose(self.project)
            self.phase_playback_cache = None
            self.phase_playback_cache_fingerprint = ""
            self.suppress_events = True
            try:
                self.initial_pose_mode.value = False
            finally:
                self.suppress_events = False
            self.refresh_robot()
            self._apply_stage_visibility()
            self._set_status(
                "已放弃未保存修改，并重新读取 Auto Route / IK 共用默认姿态。"
                + (
                    "已返回首段 SONIC 终点编辑。"
                    if self._active_segment_is_first_sonic()
                    else "已返回当前 IK 段；该段起点继续自动继承上一段终态。"
                )
            )

        # IK 单页：编辑 phase 结束姿势、动作类型和物体绑定。
        self.keyframe_select = add(1, self.ui.add_dropdown(
            "当前动作阶段", self._keyframe_options(), initial_value=self._keyframe_options()[0]
        ))
        self.phase_name = add(1, self.ui.add_text(
            "阶段名称", KEYFRAME_LABEL_ZH.get(str(self.keyframes[0]["label"]), str(self.keyframes[0]["label"]))
        ))
        self.phase_type = add(1, self.ui.add_dropdown(
            "阶段类型",
            tuple(PHASE_TYPE_ZH.values()),
            initial_value=PHASE_TYPE_ZH[str(self.keyframes[0]["phase_type"])],
        ))
        self.phase_duration = add(1, self.ui.add_number(
            "阶段持续时间（秒）",
            float(self.keyframes[0]["duration_s"]),
            min=0.02,
            max=30.0,
            step=0.02,
        ))
        self.keypoint_select = add(1, self.ui.add_dropdown(
            "当前关键点", tuple(KEYPOINT_ZH[key] for key in KEYPOINT_ORDER), initial_value=KEYPOINT_ZH["right_hand"]
        ))
        self.orientation_enabled = add(1, self.ui.add_checkbox("同时约束朝向", True))
        self.foot_constraint_help = add(
            1,
            self.ui.add_markdown(
                "脚约束：XYZ 固定，roll/pitch 保持；IK 可在基准朝向 ±15° 内调整平面 yaw。"
            ),
        )
        self.keypoint_constrained = add(1, self.ui.add_checkbox("启用这个关键点约束", False))
        self.undo_keypoint_edit = add(1, self.ui.add_button(
            "撤回上一个关键点修改",
            color="yellow",
            disabled=True,
        ))
        self.binding_keypoint = add(1, self.ui.add_dropdown(
            "要绑定的机器人关键点",
            tuple(KEYPOINT_ZH[key] for key in KEYPOINT_ORDER),
            initial_value=KEYPOINT_ZH["right_hand"],
        ))
        self.binding_object = add(1, self.ui.add_dropdown(
            "要绑定的物体刚体",
            tuple(self.object_name_by_display),
            initial_value=next(iter(self.object_name_by_display)),
        ))
        self.global_binding_name = add(1, self.ui.add_text(
            "共享模板名称",
            f"{self.project.get('task_profile', {}).get('profile_id', 'custom')}"
            " / 抓取点",
        ))
        self.global_binding_template = add(1, self.ui.add_dropdown(
            "可跨 Task 复用的绑定模板",
            (NEW_GLOBAL_BINDING_OPTION,),
            initial_value=NEW_GLOBAL_BINDING_OPTION,
        ))
        self.global_binding_id_by_display: dict[str, str] = {}
        initial_comp = self.keyframes[0]["runtime_compensation"]
        self.comp_replan_attempts = add(1, self.ui.add_number(
            "补偿重规划最大次数",
            int(initial_comp["replan_attempts"]),
            min=1,
            max=20,
            step=1,
        ))
        self.bind_and_compensate = add(1, self.ui.add_button(
            "绑定／应用共享点（不自动启用补偿）",
            color="green",
        ))
        self.compensate_selected_keypoint = add(1, self.ui.add_checkbox(
            "所选绑定点启用 Rollout 补偿",
            False,
        ))
        self.binding_list = add(1, self.ui.add_dropdown(
            "当前绑定关系列表", ("当前没有绑定关系",),
            initial_value="当前没有绑定关系",
        ))
        self.delete_binding = add(1, self.ui.add_button(
            "删除选中的绑定关系", color="red"
        ))
        self.binding_record_by_display: dict[str, tuple[int, str, str]] = {}
        self.left_hand = add(1, self.ui.add_dropdown(
            "左手状态", tuple(HAND_STATE_ZH.values()), initial_value=HAND_STATE_ZH["open"]
        ))
        self.right_hand = add(1, self.ui.add_dropdown(
            "右手状态", tuple(HAND_STATE_ZH.values()), initial_value=HAND_STATE_ZH["open"]
        ))
        self.solve_current_phase_button = add(1, self.ui.add_button(
            "预览求解当前 Phase IK", color="blue"
        ))
        self.phase_solve_feedback = add(1, self.ui.add_markdown(
            "当前 Phase 尚未预览求解。该结果只检查可达性，不供正式 rollout 使用。"
        ))
        duplicate = add(1, self.ui.add_button("在后面插入动作阶段"))
        insert_before = add(1, self.ui.add_button(
            "在前面插入动作阶段"
        ))
        delete = add(1, self.ui.add_button("删除当前动作阶段"))
        play_all_phases = add(1, self.ui.add_button(
            "预览播放全部 Phase", color="green"
        ))
        stop_playback = add(1, self.ui.add_button("停止动作预览"))

        @self.keyframe_select.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            self.refresh_keyframe_editor()
            self._apply_stage_visibility()

        @self.solve_current_phase_button.on_click
        def _(_) -> None:
            self.run_current_phase_ik()

        @self.undo_keypoint_edit.on_click
        def _(_) -> None:
            self._undo_last_keypoint_edit()

        @self.keypoint_select.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            self.refresh_keyframe_editor()
            self._apply_stage_visibility()

        @self.phase_name.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            index = self._selected_keyframe_index()
            label = str(self.phase_name.value).strip()
            if not label:
                self._set_status("阶段名称不能为空。", error=True)
                return
            self.keyframes[index]["label"] = label
            self.refresh_keyframe_options(index)

        @self.phase_type.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            index = self._selected_keyframe_index()
            self.keyframes[index]["phase_type"] = PHASE_TYPE_FROM_ZH[
                str(self.phase_type.value)
            ]
            phase_type = str(self.keyframes[index]["phase_type"])
            hands = self.keyframes[index]["hands"]
            active_hand = str(self.project["grasp_match"].get("hand", "right"))
            other_hand = "left" if active_hand == "right" else "right"
            if phase_type == "close_hand":
                hands[active_hand] = "closed"
                hands[other_hand] = "hold"
            elif phase_type == "open_hand":
                hands[active_hand] = "open"
                hands[other_hand] = "hold"
            elif phase_type == "hold":
                hands["left"] = "hold"
                hands["right"] = "hold"
            self.suppress_events = True
            try:
                self.left_hand.value = HAND_STATE_ZH[str(hands["left"])]
                self.right_hand.value = HAND_STATE_ZH[str(hands["right"])]
            finally:
                self.suppress_events = False
            ensure_phase_schema(self.project)
            inherit_hand_only_phase_body_endpoint(
                self.project,
                index,
                model=self.model,
                data=self.data,
            )
            invalidate_preview_solution_from_phase(self.project, index)
            self.phase_playback_cache = None
            self.phase_playback_cache_fingerprint = ""
            self.refresh_keyframe_editor()
            self._apply_stage_visibility()
            if not phase_allows_body_pose_editing(self.keyframes[index]):
                self._set_status(
                    "当前为开爪/闭爪阶段：完整身体姿态强制继承上一 Phase，"
                    "关键点编辑、物体绑定和 IK 补偿均已禁用。"
                )

        @self.phase_duration.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            index = self._selected_keyframe_index()
            self.keyframes[index]["duration_s"] = max(
                0.02, float(self.phase_duration.value)
            )
            recompute_phase_times(self.project)
            invalidate_preview_solution_from_phase(self.project, index)
            self.refresh_keyframe_options(index)

        def refresh_shared_bindings(_: Any) -> None:
            if not self.suppress_events:
                self._refresh_global_binding_options()
                self._refresh_compensation_keypoint_control()

        self.binding_keypoint.on_update(refresh_shared_bindings)
        self.binding_object.on_update(refresh_shared_bindings)

        @self.global_binding_template.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            if str(self.global_binding_template.value) == NEW_GLOBAL_BINDING_OPTION:
                return
            self._apply_selected_global_binding(allow_create=False)

        @self.bind_and_compensate.on_click
        def _(_) -> None:
            if self.suppress_events:
                return
            self._apply_selected_global_binding(allow_create=True)

        @self.compensate_selected_keypoint.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            index = self._selected_keyframe_index()
            phase = self.keyframes[index]
            keypoint = KEYPOINT_FROM_ZH[str(self.binding_keypoint.value)]
            pose = phase["poses"][keypoint]
            requested = bool(self.compensate_selected_keypoint.value)
            if requested and not bool(pose.get("link_enabled", False)):
                self._set_status(
                    "只能对已经绑定物体的关键点启用 Rollout 补偿。",
                    error=True,
                )
                self._refresh_compensation_keypoint_control()
                return
            selected = set(
                str(name)
                for name in phase["runtime_compensation"].get("keypoints", [])
            )
            if requested:
                selected.add(keypoint)
            else:
                selected.discard(keypoint)
            ordered = [name for name in KEYPOINT_ORDER if name in selected]
            phase["runtime_compensation"]["keypoints"] = ordered
            phase["runtime_compensation"]["enabled"] = bool(ordered)
            sync_active_task_segment(self.project)
            self._set_status(
                f"{KEYPOINT_ZH[keypoint]} Rollout 补偿已"
                f"{'启用' if requested else '关闭'}；其他绑定点不受影响。"
            )

        @self.delete_binding.on_click
        def _(_) -> None:
            selected = str(self.binding_list.value)
            record = self.binding_record_by_display.get(selected)
            if record is None:
                self._set_status("当前没有可删除的绑定关系。", error=True)
                return
            phase_index, keypoint, _object_name = record
            pose = self.keyframes[phase_index]["poses"][keypoint]
            pose["link_enabled"] = False
            pose["linked_object_name"] = ""
            pose.pop("global_binding_id", None)
            pose.pop("object_category", None)
            phase = self.keyframes[phase_index]
            selected = [
                name
                for name in phase["runtime_compensation"].get("keypoints", [])
                if name != keypoint
            ]
            phase["runtime_compensation"]["keypoints"] = selected
            phase["runtime_compensation"]["enabled"] = bool(selected)
            invalidate_preview_solution_from_phase(
                self.project, phase_index
            )
            self._refresh_binding_list()
            self._refresh_compensation_keypoint_control()
            self._set_status(
                f"已删除阶段 {phase_index + 1} 的 {KEYPOINT_ZH[keypoint]}绑定；"
                "关键点约束本身仍保留。"
            )

        def update_compensation_attempts(_: Any) -> None:
            if self.suppress_events:
                return
            if not self._selected_phase_allows_body_pose_editing():
                return
            phase = self.keyframes[self._selected_keyframe_index()]
            phase["runtime_compensation"]["replan_attempts"] = max(
                1, int(self.comp_replan_attempts.value)
            )

        self.comp_replan_attempts.on_update(update_compensation_attempts)

        @self.orientation_enabled.on_update
        def _(_) -> None:
            if not self.suppress_events:
                if not self._selected_phase_allows_body_pose_editing():
                    return
                keypoint = self._selected_keypoint()
                self.keyframes[self._selected_keyframe_index()]["poses"][keypoint]["orientation_enabled"] = (
                    True
                    if keypoint in FOOT_KEYPOINTS
                    else bool(self.orientation_enabled.value)
                )
                invalidate_preview_solution_from_phase(
                    self.project, self._selected_keyframe_index()
                )
                self.phase_playback_cache = None
                self.phase_playback_cache_fingerprint = ""
                self._refresh_phase_solve_feedback()

        @self.keypoint_constrained.on_update
        def _(_) -> None:
            if not self.suppress_events:
                if not self._selected_phase_allows_body_pose_editing():
                    return
                pose = self.keyframes[self._selected_keyframe_index()]["poses"][
                    self._selected_keypoint()
                ]
                pose["constrained"] = bool(self.keypoint_constrained.value)
                if not bool(self.keypoint_constrained.value):
                    pose["link_enabled"] = False
                    pose["linked_object_name"] = ""
                    self._refresh_binding_list()
                invalidate_preview_solution_from_phase(
                    self.project, self._selected_keyframe_index()
                )
                self.phase_playback_cache = None
                self.phase_playback_cache_fingerprint = ""
                self._refresh_phase_solve_feedback()

        def update_hand_state(_: Any) -> None:
            if self.suppress_events:
                return
            hands = self.keyframes[self._selected_keyframe_index()]["hands"]
            hands["left"] = HAND_STATE_FROM_ZH[str(self.left_hand.value)]
            hands["right"] = HAND_STATE_FROM_ZH[str(self.right_hand.value)]

        self.left_hand.on_update(update_hand_state)
        self.right_hand.on_update(update_hand_state)

        @duplicate.on_click
        def _(_) -> None:
            index = self._selected_keyframe_index()
            result = insert_phase_from_predecessor(
                self.project,
                index + 1,
                label=f"动作阶段_{len(self.keyframes) + 1}",
                model=self.model,
                data=self.data,
            )
            retained = int(result["retained_preview_phase_count"])
            self.refresh_keyframe_options(index + 1)
            self.refresh_paths()
            if retained == index + 1:
                self._set_status(
                    f"已新增 Phase {index + 2}：终态目标完整继承 Phase "
                    f"{index + 1}，机器人显示该阶段已求解终态；"
                    "现在拖动六个关键点即可定义新终态。"
                )
            else:
                self._set_status(
                    f"已新增 Phase {index + 2}：终态目标完整继承 Phase "
                    f"{index + 1}。上一阶段尚无有效预览解，"
                    "请先返回上一阶段点击 IK 求解，再编辑新阶段。"
                )

        @insert_before.on_click
        def _(_) -> None:
            index = self._selected_keyframe_index()
            result = insert_phase_from_predecessor(
                self.project,
                index,
                label=f"动作阶段_{len(self.keyframes) + 1}",
                model=self.model,
                data=self.data,
            )
            self.phase_playback_cache = None
            self.phase_playback_cache_fingerprint = ""
            self.refresh_keyframe_options(index)
            self.refresh_paths()
            if index == 0:
                self._set_status(
                    "已在最前面新增 Phase 1：起始姿态和默认终态均为 "
                    "Auto Route / IK 共用默认姿态；现在拖动关键点即可定义新终态。"
                )
            elif int(result["retained_preview_phase_count"]) == index:
                self._set_status(
                    f"已在原 Phase {index + 1} 前新增 Phase {index + 1}："
                    "起始姿态和默认终态均继承紧邻的前一 Phase 已解终态。"
                )
            else:
                self._set_status(
                    f"已在原 Phase {index + 1} 前新增动作阶段，笛卡尔终态已复制"
                    "紧邻前一 Phase；请先求解前一 Phase 以显示其完整关节终态。"
                )

        @delete.on_click
        def _(_) -> None:
            if len(self.keyframes) <= 2:
                self._set_status("至少需要保留两个动作阶段。", error=True)
                return
            index = self._selected_keyframe_index()
            self.keyframes.pop(index)
            recompute_phase_times(self.project)
            invalidate_preview_solution_from_phase(self.project, index)
            self.refresh_keyframe_options(max(0, index - 1))
            self.refresh_paths()

        @play_all_phases.on_click
        def _(_) -> None:
            self.start_phase_playback()

        @stop_playback.on_click
        def _(_) -> None:
            self.stop_phase_playback()

        self._apply_selected_target_profile()
        # A saved task must reopen into the same editable authoring surface as
        # a newly created segment.  In particular, do not hide all six IK
        # endpoint gizmos behind the optional default-pose step.
        self._set_stage(self._primary_editor_stage_for_active_segment())

    def _set_stage(self, stage: int) -> None:
        # IK is a single authoring page.  The only alternate editing mode is
        # the shared 29-DoF default pose, exposed explicitly by the first
        # SONIC segment rather than as an IK wizard step.
        self.stage_index = self._primary_editor_stage_for_active_segment()
        if self._active_segment_is_sonic():
            first_note = (
                "本段同时是整个 Task 的默认姿态标定入口：可启用下方 29-DoF 编辑；"
                "保存后自动回到导航终点编辑。"
                if self._active_segment_is_first_sonic()
                else "本段起点严格继承上一段当前 reference 的终态，不单独编辑。"
            )
            self.stage_header.content = "## SONIC 导航段：设置起终点、朝向与平滑接续"
            self.stage_help.content = (
                "拖动场景中的 root 坐标系设置全局 XY，绕全局 Z 轴旋转设置到达后的 facing yaw。"
                "首段可用“编辑首段 SONIC 起点”在起点与终点之间切换；后续 SONIC 起点仍严格继承上一段终态。"
                "青色线只用于显示上一段到当前目标的大致关系；正式路线仍由碰撞感知的全局 route planner "
                "搜索，再由 SONIC 离线生成 motion。拖动结果会直接保存为本段导航目标。"
                + first_note
            )
            self._apply_stage_visibility()
            return
        self.stage_header.content = "## IK 操作段：编辑 Phase 终态"
        self.stage_help.content = (
            "IK 段起点自动继承上一段终态。这里编辑每个 Phase 的结束姿势；"
            "后续 Phase 从上一 Phase 终态用 quintic / SLERP 平滑插值过来。"
            "六个关键点可同时拖动，点击“预览求解当前 Phase IK”才求解；"
            "开/闭爪 Phase 的身体继承上一 Phase。默认全身姿态只在首段 SONIC 编辑。"
            "Task 完成后使用顶部唯一的“保存整个 Task 并导出物理 Rollout”。"
        )
        if self.keypoint_controls:
            self.refresh_keyframe_editor()
        self._apply_stage_visibility()

    def _apply_stage_visibility(self) -> None:
        is_ik = self._active_segment_is_ik()
        is_sonic = self._active_segment_is_sonic()
        is_first_sonic = self._active_segment_is_first_sonic()
        for stage, handles in enumerate(self.stage_handles):
            for handle in handles:
                handle.visible = is_ik and stage == self.stage_index
        if is_first_sonic:
            for handle in (
                self.initial_pose_mode,
                self.solve_initial_pose_button,
                self.reset_initial_pose_button,
            ):
                handle.visible = True
        initial_pose_editing = self._editing_initial_pose()
        object_pose_editing = bool(
            hasattr(self, "object_pose_mode")
            and self.object_pose_mode.value
            and not initial_pose_editing
        )
        body_pose_editable = (
            is_ik and self._selected_phase_allows_body_pose_editing()
        )
        self.foot_constraint_help.visible = (
            body_pose_editable and self._selected_keypoint() in FOOT_KEYPOINTS
        )
        self.solve_initial_pose_button.visible = initial_pose_editing
        binding_details = is_ik and body_pose_editable
        for handle in (
            self.binding_keypoint,
            self.binding_object,
            self.global_binding_name,
            self.global_binding_template,
            self.comp_replan_attempts,
            self.bind_and_compensate,
            self.compensate_selected_keypoint,
            self.binding_list,
            self.delete_binding,
        ):
            handle.visible = binding_details
        self.root_control.visible = is_sonic and not initial_pose_editing
        self.object_pose_select.visible = object_pose_editing
        for handle in (
            self.object_property_panel,
            self.object_pose_position,
            self.object_pose_rpy_deg,
            self.object_pose_apply_button,
            self.object_stability_check_button,
            self.object_stability_panel,
            self.duplicate_selected_asset_button,
            self.delete_selected_asset_button,
        ):
            handle.visible = object_pose_editing
        if self.object_pose_control is not None:
            self.object_pose_control.visible = object_pose_editing
        for control in self.initial_joint_controls.values():
            control.visible = initial_pose_editing
        target_visible = False
        if self.target_control is not None:
            self.target_control.visible = target_visible
        if self.palm_line is not None:
            self.palm_line.visible = target_visible
        if self.palm_label is not None:
            self.palm_label.visible = False
        selected_target = str(self.project["selected_interaction_frame"])
        for name, handle in self.interaction_frames.items():
            handle.visible = target_visible and name == selected_target
            self.interaction_labels[name].visible = False

        keypoint_visible = is_ik and self.stage_index == 1
        self._refresh_keypoint_control_visibility()
        for name, handle in self.keypoint_frames.items():
            handle.visible = keypoint_visible
            pose = self._editable_keypoint_poses()[name]
            self.keypoint_paths[name].visible = (
                keypoint_visible
                and body_pose_editable
                and bool(pose.get("constrained", False))
            )
        virtual_palm_visible = False
        if self.virtual_palm_marker is not None:
            self.virtual_palm_marker.visible = virtual_palm_visible
        if self.virtual_palm_link is not None:
            self.virtual_palm_link.visible = virtual_palm_visible
        self._refresh_sonic_visualization()

    def _apply_selected_target_profile(self) -> None:
        target = next(
            item
            for item in self.project["interaction_frames"]
            if str(item["name"]) == str(self.project["selected_interaction_frame"])
        )
        category = _target_category_zh(target)
        config = self.project["grasp_match"]
        current_profile = str(config.get("profile_id", ""))
        legacy_value = np.allclose(
            np.asarray(config.get("palm_point_local_m", [0, 0, 0]), dtype=np.float64),
            np.asarray([0.0, -0.055, 0.0], dtype=np.float64),
        )
        if category == "瓶子抓取点" and (not current_profile or legacy_value):
            profile = TASK10_WIDE_BOTTLE_SIDE_GRASP_PROFILE
            right_open = legacy_gripper_point_to_physical_palm_local(
                self.model,
                self.data,
                "right",
                profile.open_palm_point_local_m,
            )
            left_open = legacy_gripper_point_to_physical_palm_local(
                self.model,
                self.data,
                "left",
                np.asarray(profile.open_palm_point_local_m, dtype=np.float64)
                * np.asarray([1.0, -1.0, 1.0]),
            )
            right_closed = legacy_gripper_point_to_physical_palm_local(
                self.model,
                self.data,
                "right",
                profile.closed_palm_point_local_m,
            )
            left_closed = legacy_gripper_point_to_physical_palm_local(
                self.model,
                self.data,
                "left",
                np.asarray(profile.closed_palm_point_local_m, dtype=np.float64)
                * np.asarray([1.0, -1.0, 1.0]),
            )
            config["profile_id"] = profile.profile_id
            config["point_frame"] = "physical_palm_mesh_symmetric_v1"
            config["palm_point_local_m_by_hand"] = {
                "right": right_open.tolist(),
                "left": left_open.tolist(),
            }
            config["closed_palm_point_local_m_by_hand"] = {
                "right": right_closed.tolist(),
                "left": left_closed.tolist(),
            }
            active_hand = str(config.get("hand", "right"))
            active_open = np.asarray(
                config["palm_point_local_m_by_hand"][active_hand],
                dtype=np.float64,
            )
            config["palm_point_local_m"] = active_open.tolist()
            config["closed_palm_point_local_m"] = list(
                config["closed_palm_point_local_m_by_hand"][active_hand]
            )
            config["object_radius_m"] = float(profile.object_radius_m)
            if hasattr(self, "palm_x"):
                self.suppress_events = True
                try:
                    self.palm_x.value = float(active_open[0])
                    self.palm_y.value = float(active_open[1])
                    self.palm_z.value = float(active_open[2])
                finally:
                    self.suppress_events = False
            self._set_status(
                "已加载瓶子开放掌心 profile；绿色点表示真正用于匹配的虚拟掌心。"
            )

    def refresh_virtual_palm_marker(self, *, use_actual_solution: bool) -> None:
        hand = str(self.project["grasp_match"].get("hand", "right"))
        keypoint = f"{hand}_hand"
        index = self._selected_keyframe_index()
        pose = self.keyframes[index]["poses"][keypoint]
        site_position = np.asarray(pose["position"], dtype=np.float64)
        site_quaternion = _quat(pose["quaternion_wxyz"])
        if use_actual_solution and "solution" in self.project:
            records = self.project["solution"].get("records", [])
            if index < len(records):
                error = records[index].get("errors", {}).get(keypoint)
                if error is not None:
                    site_position = np.asarray(error["actual_position"], dtype=np.float64)
                    site_quaternion = _quat(error["actual_quaternion_wxyz"])
        palm_local = palm_point_local_for_hand(self.project, hand)
        virtual_position = site_position + wxyz_to_matrix(site_quaternion) @ palm_local
        if self.virtual_palm_marker is None:
            self.virtual_palm_marker = self.server.scene.add_frame(
                "/interaction_targets/virtual_palm_marker",
                show_axes=False,
                origin_radius=0.025,
                origin_color=(30, 255, 90),
                position=virtual_position,
            )
        else:
            self.virtual_palm_marker.position = virtual_position
        link_points = np.asarray([[site_position, virtual_position]], dtype=np.float32)
        if self.virtual_palm_link is None:
            self.virtual_palm_link = self.server.scene.add_line_segments(
                "/interaction_targets/site_to_virtual_palm",
                link_points,
                colors=(30, 255, 90),
                line_width=5.0,
            )
        else:
            self.virtual_palm_link.points = link_points
        if hasattr(self, "stage_index"):
            self._apply_stage_visibility()

    def _keypoint_excluded_body_id(self, keypoint: str) -> int:
        binding = self.project["robot"]["keypoint_bindings"][keypoint]
        kind = str(binding.get("kind", ""))
        name = str(binding.get("name", ""))
        if kind == "body":
            return int(
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, name
                )
            )
        if kind == "mesh_geom":
            for geom_id in range(int(self.model.ngeom)):
                if int(self.model.geom_type[geom_id]) != int(
                    mujoco.mjtGeom.mjGEOM_MESH
                ):
                    continue
                mesh_id = int(self.model.geom_dataid[geom_id])
                mesh_name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_MESH, mesh_id
                )
                if mesh_name == name:
                    return int(self.model.geom_bodyid[geom_id])
        return -1

    def _keypoint_visible_from_active_camera(self, keypoint: str) -> bool:
        camera_state = self.active_camera_state
        if camera_state is None or not self._active_segment_is_ik():
            return False
        position = np.asarray(
            self._editable_keypoint_poses()[keypoint]["position"],
            dtype=np.float64,
        )
        if not _camera_frustum_contains_point(camera_state, position):
            return False
        return _mujoco_ray_target_visible(
            self.model,
            self.data,
            camera_position=camera_state["position"],
            target_position=position,
            excluded_body_id=self._keypoint_excluded_body_id(keypoint),
        )

    def _refresh_keypoint_control_visibility(self) -> None:
        base_visible = bool(
            self._active_segment_is_ik()
            and getattr(self, "stage_index", 0) == 1
            and self._selected_phase_allows_body_pose_editing()
            and not self._editing_initial_pose()
        )
        for keypoint in KEYPOINT_ORDER:
            visible = bool(
                base_visible
                and self._keypoint_visible_from_active_camera(keypoint)
            )
            self.keypoint_control_visibility[keypoint] = visible
            control = self.keypoint_controls.get(keypoint)
            if control is not None:
                control.visible = visible

    def _capture_camera_state(self, camera: viser.CameraHandle) -> None:
        try:
            aspect = float(camera.aspect)
            state = {
                "position": np.asarray(camera.position, dtype=np.float64).copy(),
                "quaternion_wxyz": _quat(camera.wxyz).copy(),
                "fov": float(camera.fov),
                "aspect": aspect,
                "near": float(camera.near),
                "far": float(camera.far),
            }
            if not math.isfinite(aspect) or aspect <= 0.0:
                return
        except (AssertionError, ZeroDivisionError, ValueError):
            return
        with self.lock:
            self.active_camera_client_id = int(camera.client.client_id)
            self.active_camera_state = state
            self._refresh_keypoint_control_visibility()

    def _install_camera(self) -> None:
        configured_client_ids: set[int] = set()

        def configure_client(client: viser.ClientHandle) -> None:
            client_id = int(client.client_id)
            if client_id in configured_client_ids:
                return
            configured_client_ids.add(client_id)
            root = np.asarray(
                self.project["robot"]["initial_root_position"],
                dtype=np.float64,
            )
            client.camera.position = root + np.array([-2.7, -2.6, 1.7])
            client.camera.look_at = root + np.array([0.6, 0.0, 0.65])
            client.camera.up_direction = np.array([0.0, 0.0, 1.0])

            @client.camera.on_update
            def _(camera: viser.CameraHandle) -> None:
                self._capture_camera_state(camera)

        @self.server.on_client_connect
        def _(client: viser.ClientHandle) -> None:
            configure_client(client)

        @self.server.on_client_disconnect
        def _(client: viser.ClientHandle) -> None:
            with self.lock:
                configured_client_ids.discard(int(client.client_id))
                if int(client.client_id) == self.active_camera_client_id:
                    self.active_camera_client_id = None
                    self.active_camera_state = None
                    self._refresh_keypoint_control_visibility()

        # Viser starts accepting connections as soon as the server object is
        # created, while the MuJoCo scene and GUI still take time to build.
        # Configure clients that opened the printed URL during that interval
        # as well as clients that connect later.
        for client in self.server.get_clients().values():
            configure_client(client)

    def _set_status(self, message: str, *, error: bool = False) -> None:
        prefix = "### 错误\n" if error else "### 状态\n"
        self.status.content = prefix + message
        print(message, flush=True)

    def _previous_segment_root_position(self) -> np.ndarray:
        index = self._selected_segment_index()
        if index <= 0:
            return np.asarray(
                self.project["robot"]["initial_root_position"], dtype=np.float64
            )
        previous = self.task_segments[index - 1]
        if str(previous["segment_type"]) == "sonic":
            return np.asarray(
                previous["navigation"]["goal_root_position"], dtype=np.float64
            )
        return np.asarray(previous["interaction_start"]["position"], dtype=np.float64)

    def _refresh_sonic_visualization(self) -> None:
        visible = self._active_segment_is_sonic()
        if self.sonic_route_line is None:
            return
        self.sonic_route_line.visible = visible
        if not visible:
            return
        goal = np.asarray(
            self._active_segment()["navigation"]["goal_root_position"],
            dtype=np.float64,
        )
        if self._selected_segment_index() == 0:
            start = np.asarray(
                self._active_segment()["navigation"]["start_root_position"],
                dtype=np.float64,
            )
        else:
            start = self._previous_segment_root_position()
        self.sonic_route_line.points = np.asarray([[start, goal]], dtype=np.float32)

    def _refresh_segment_controls(self) -> None:
        segment = self._active_segment()
        index = self._selected_segment_index()
        options = self._segment_options()
        self.suppress_events = True
        try:
            self.segment_select.options = options
            self.segment_select.value = options[max(0, index)]
            if segment is not None and str(segment["segment_type"]) == "sonic":
                navigation = segment["navigation"]
                self.sonic_speed.value = float(navigation["nominal_speed_m_s"])
                self.sonic_handoff.value = float(
                    segment.get("handoff_duration_s", 1.0)
                )
        finally:
            self.suppress_events = False
        if segment is None:
            self.sonic_edit_start.visible = False
            self.sonic_speed.visible = False
            self.sonic_handoff.visible = False
            self.move_segment_up_button.disabled = True
            self.move_segment_down_button.disabled = True
            self.delete_segment_button.disabled = True
            self.add_ik_segment_button.disabled = True
            self.add_sonic_segment_button.disabled = True
            self.segment_summary.content = (
                "时间线结构异常：首段 SONIC 缺失。请重新加载 Task；"
                "页面不会在异常时间线上继续追加动作段。"
            )
            return
        is_sonic = str(segment["segment_type"]) == "sonic"
        self.sonic_edit_start.visible = is_sonic and index == 0
        self.sonic_speed.visible = is_sonic
        self.sonic_handoff.visible = is_sonic and index > 0
        self.move_segment_up_button.disabled = index <= 1
        self.move_segment_down_button.disabled = (
            index == 0 or index == len(self.task_segments) - 1
        )
        self.delete_segment_button.disabled = index == 0
        self.move_segment_up_button.visible = index > 0
        self.move_segment_down_button.visible = index > 0
        self.delete_segment_button.visible = index > 0
        self.add_ik_segment_button.disabled = False
        self.add_sonic_segment_button.disabled = False
        if is_sonic:
            navigation = segment["navigation"]
            goal = np.asarray(navigation["goal_root_position"], dtype=np.float64)
            start_description = (
                "起点：人工设置"
                if index == 0
                else "起点：上一任务段实际终态"
            )
            start_detail = ""
            if index == 0:
                start = np.asarray(
                    navigation["start_root_position"], dtype=np.float64
                )
                start_detail = (
                    f"起始 root = ({start[0]:.3f}, {start[1]:.3f}, "
                    f"{start[2]:.3f}) m，起始朝向 = "
                    f"{math.degrees(float(navigation['start_facing_yaw_rad'])):.1f}°；"
                )
            self.segment_summary.content = (
                f"**{task_segment_display_name(index, segment)}** 由 SONIC V2 velocity planner "
                "离线生成导航 motion；rollout 只由训练的底层 policy 跟踪。  "
                f"{start_detail}目标 root = ({goal[0]:.3f}, {goal[1]:.3f}, {goal[2]:.3f}) m，"
                f"朝向 = {math.degrees(float(navigation['goal_facing_yaw_rad'])):.1f}°，"
                f"{start_description}。"
                + (
                    " 本段同时标定 Auto Route / IK 共用的 29-DoF 默认姿态。"
                    if index == 0
                    else " 与上一段使用 quintic / SLERP 平滑交接。"
                )
            )
        else:
            self.segment_summary.content = (
                f"**{task_segment_display_name(index, segment)}** 包含独立的 IK phase 时间线；"
                "下方单页直接编辑各 Phase 的终态、绑定和手爪事件。"
            )

    def _after_segment_change(self) -> None:
        self.playback_generation += 1
        self.playback_running = False
        self.phase_playback_cache = None
        self.phase_playback_cache_fingerprint = ""
        if hasattr(self, "sonic_edit_start"):
            self.suppress_events = True
            try:
                self.sonic_edit_start.value = False
                # Default-pose editing is an explicit, task-wide mode.  It
                # must not leak across a segment switch and hide an existing
                # SONIC goal or IK phase editor.  Unsaved pose edits remain
                # marked in the project and can still be saved/reset later.
                self.initial_pose_mode.value = False
            finally:
                self.suppress_events = False
        if self._active_segment_is_ik():
            resolve_linked_keypoint_poses(self.project)
            synchronize_unconstrained_keypoint_poses(
                self.project, model=self.model, data=self.data
            )
            self.refresh_keyframe_options(0)
            self._apply_selected_target_profile()
            self.refresh_paths()
        self._refresh_segment_controls()
        self._sync_root_control()
        self._refresh_sonic_visualization()
        self._set_stage(self._primary_editor_stage_for_active_segment())
        self.refresh_robot()

    def _sync_root_control(self) -> None:
        if self._active_segment_is_ik():
            root = self.project["robot"]["interaction_start"]
        elif self._active_segment_is_sonic():
            navigation = self._active_segment()["navigation"]
            editing_start = bool(
                self._active_segment_is_first_sonic()
                and hasattr(self, "sonic_edit_start")
                and self.sonic_edit_start.value
            )
            root = (
                {
                    "position": navigation["start_root_position"],
                    "yaw_rad": navigation["start_facing_yaw_rad"],
                }
                if editing_start
                else {
                    "position": navigation["goal_root_position"],
                    "yaw_rad": navigation["goal_facing_yaw_rad"],
                }
            )
        else:
            root = {
                "position": self.project["robot"]["initial_root_position"],
                "yaw_rad": yaw_from_wxyz(
                    self.project["robot"]["initial_root_quaternion_wxyz"]
                ),
            }
        self.suppress_events = True
        try:
            self.root_control.position = np.asarray(root["position"])
            self.root_control.wxyz = yaw_wxyz(float(root["yaw_rad"]))
        finally:
            self.suppress_events = False

    def refresh_target_visibility(self) -> None:
        selected = str(self.project["selected_interaction_frame"])
        for name in self.interaction_frames:
            visible = self.stage_index == 2 and name == selected
            self.interaction_frames[name].visible = visible
            self.interaction_labels[name].visible = False

    def refresh_target_editor(self) -> None:
        if self.target_control is not None:
            self.target_control.remove()
        selected = str(self.project["selected_interaction_frame"])
        target = next(item for item in self.project["interaction_frames"] if str(item["name"]) == selected)
        self.target_control = self.server.scene.add_transform_controls(
            "/controls/selected_interaction_target",
            scale=0.28,
            position=np.asarray(target["position"]),
            wxyz=_quat(target["quaternion_wxyz"]),
        )

        @self.target_control.on_update
        def _(_) -> None:
            target["position"] = np.asarray(self.target_control.position, dtype=np.float64).tolist()
            target["quaternion_wxyz"] = _quat(self.target_control.wxyz).tolist()
            self.project.pop("solution", None)
            self.interaction_frames[selected].position = np.asarray(target["position"])
            self.interaction_frames[selected].wxyz = _quat(target["quaternion_wxyz"])
            self.interaction_labels[selected].position = np.asarray(target["position"]) + np.array([0, 0, 0.14])
            self.refresh_palm_direction()
        self.refresh_target_visibility()
        if hasattr(self, "stage_index"):
            self._apply_stage_visibility()

    def refresh_palm_direction(self) -> None:
        selected = str(self.project["selected_interaction_frame"])
        target = next(item for item in self.project["interaction_frames"] if str(item["name"]) == selected)
        side = str(self.project["grasp_match"].get("hand", "right"))
        # The virtual-palm offset is a position calibration from the MuJoCo
        # gripper site; it is not a surface normal.  The red arrow must use the
        # hand model's physical palm normal transformed by the authored wrist
        # orientation.
        origin = np.asarray(target["position"], dtype=np.float64)
        tip = origin + 0.22 * _palm_direction_world(
            self.project, target, side
        )
        points = np.asarray([[origin, tip]], dtype=np.float32)
        if self.palm_line is None:
            self.palm_line = self.server.scene.add_line_segments(
                "/interaction_targets/selected_palm_direction",
                points,
                colors=(255, 40, 40),
                line_width=8.0,
            )
        else:
            self.palm_line.points = points
        # Do not create a 3D text label here: its opaque billboard blocks the
        # nearby rotation rings. The guided panel states which hand is active.
        self.palm_label = None
        if hasattr(self, "stage_index"):
            self._apply_stage_visibility()

    def refresh_keyframe_options(self, selected_index: int) -> None:
        options = self._keyframe_options()
        self.suppress_events = True
        try:
            self.keyframe_select.options = options
            self.keyframe_select.value = options[min(selected_index, len(options) - 1)]
        finally:
            self.suppress_events = False
        self.refresh_keyframe_editor()

    def _update_keypoint_undo_button(self) -> None:
        if hasattr(self, "undo_keypoint_edit"):
            self.undo_keypoint_edit.disabled = self.last_keypoint_undo is None

    def _undo_last_keypoint_edit(self) -> None:
        record = copy.deepcopy(self.last_keypoint_undo)
        if record is None:
            self._set_status("当前没有可撤回的关键点拖动。", error=True)
            return
        try:
            segment_id = str(record["segment_id"])
            segment = next(
                item
                for item in self.task_segments
                if str(item["segment_id"]) == segment_id
            )
            if str(segment["segment_type"]) != "ik":
                raise ValueError("记录所属任务段已不再是 IK 段")
            if str(self.project["task_timeline"]["active_segment_id"]) != segment_id:
                activate_task_segment(
                    self.project, segment_id, sync_current=True
                )
                self._after_segment_change()
            phase_index = int(record["phase_index"])
            keypoint = str(record["keypoint"])
            if not 0 <= phase_index < len(self.keyframes):
                raise IndexError("记录所属 Phase 已被删除")
            if keypoint not in KEYPOINT_ORDER:
                raise KeyError(f"未知关键点 {keypoint!r}")
            self.keyframes[phase_index]["poses"][keypoint] = copy.deepcopy(
                record["pose_before"]
            )
            invalidate_preview_solution_from_phase(self.project, phase_index)
            self.phase_playback_cache = None
            self.phase_playback_cache_fingerprint = ""
            self.last_keypoint_undo = None
            self.keypoint_drag_state.clear()
            self.suppress_events = True
            try:
                self.keypoint_select.value = KEYPOINT_ZH[keypoint]
            finally:
                self.suppress_events = False
            self.refresh_keyframe_options(phase_index)
            self.refresh_paths()
            self.refresh_robot()
            self._update_keypoint_undo_button()
            self._set_status(
                f"已撤回上一次对阶段 {phase_index + 1} "
                f"{KEYPOINT_ZH[keypoint]}坐标系的拖动修改。"
            )
        except Exception as exc:
            self.last_keypoint_undo = None
            self.keypoint_drag_state.clear()
            self._update_keypoint_undo_button()
            self._set_status(f"无法撤回关键点修改：{exc}", error=True)

    def _refresh_phase_solve_feedback(self) -> None:
        if not hasattr(self, "phase_solve_feedback"):
            return
        index = self._selected_keyframe_index()
        phase = self.keyframes[index]
        allows_body = phase_allows_body_pose_editing(phase)
        self.solve_current_phase_button.disabled = not allows_body
        if not allows_body:
            inherited_from = (
                "操作初始姿态" if index == 0 else f"Phase {index} 的结束姿态"
            )
            self.phase_solve_feedback.content = (
                f"**无需 IK**：这是{PHASE_TYPE_ZH[str(phase['phase_type'])]}，"
                f"完整身体 reference 强制继承{inherited_from}，当前阶段只改变夹爪状态。"
            )
            return
        solution = self.project.get("solution", {})
        globally_fresh = (
            not bool(solution.get("sampled_cartesian_keypoints_at_50hz", False))
            and str(solution.get("input_fingerprint", ""))
            == spatial_plan_fingerprint(self.project)
        )
        prefix_fresh = index <= int(
            solution.get("valid_through_phase_index", -1)
        )
        records = (
            solution.get("records", [])
            if globally_fresh or prefix_fresh
            else []
        )
        if index >= len(records):
            self.phase_solve_feedback.content = (
                "**尚未预览求解**：可以继续调整目标；确认后点击"
                "“预览求解当前 Phase IK”。结果不会供正式 rollout 使用。"
            )
            return
        record = records[index]
        position_error = float(record.get("position_error_m", 0.0))
        rotation_error = float(record.get("rotation_error_deg", 0.0))
        passed = (
            position_error <= float(self.project["solver"]["position_gate_m"])
            and rotation_error
            <= float(self.project["solver"]["rotation_gate_deg"])
        )
        self.phase_solve_feedback.content = (
            f"**{'预览通过' if passed else '预览未通过'}**："
            f"位置误差 {position_error * 1000.0:.1f} 毫米，"
            f"旋转误差 {rotation_error:.1f} 度；"
            f"约束点 {len(record.get('constrained_keypoints', []))} 个。"
            "该解只用于界面检查。"
        )

    def refresh_keyframe_editor(self) -> None:
        self.keypoint_drag_state.clear()
        for control in self.keypoint_controls.values():
            control.remove()
        self.keypoint_controls.clear()
        index = self._selected_keyframe_index()
        resolve_linked_keypoint_poses(self.project)
        synchronize_unconstrained_keypoint_poses(
            self.project,
            model=self.model,
            data=self.data,
            keyframe_indices=(index,),
        )
        item = self.keyframes[index]
        body_pose_editable = phase_allows_body_pose_editing(item)
        editable_poses = self._editable_keypoint_poses()
        selected_keypoint = self._selected_keypoint()
        selected_pose = item["poses"][selected_keypoint]
        self.suppress_events = True
        try:
            self.phase_name.value = KEYFRAME_LABEL_ZH.get(
                str(item["label"]), str(item["label"])
            )
            self.phase_type.value = PHASE_TYPE_ZH[str(item["phase_type"])]
            self.phase_duration.value = float(item["duration_s"])
            self.orientation_enabled.value = bool(
                selected_pose.get("orientation_enabled", False)
            )
            if selected_keypoint in FOOT_KEYPOINTS:
                selected_pose["orientation_enabled"] = True
                self.orientation_enabled.value = True
            self.keypoint_constrained.value = bool(
                selected_pose.get("constrained", False)
            )
            compensation = item["runtime_compensation"]
            self.comp_replan_attempts.value = int(
                compensation["replan_attempts"]
            )
            self.left_hand.value = HAND_STATE_ZH[str(item["hands"]["left"])]
            self.right_hand.value = HAND_STATE_ZH[str(item["hands"]["right"])]
            self.orientation_enabled.disabled = (
                not body_pose_editable or selected_keypoint in FOOT_KEYPOINTS
            )
            self.keypoint_constrained.disabled = not body_pose_editable
            self._update_keypoint_undo_button()
        finally:
            self.suppress_events = False

        self._refresh_binding_list()
        self._refresh_global_binding_options()
        self._refresh_compensation_keypoint_control()

        for keypoint in KEYPOINT_ORDER:
            pose = editable_poses[keypoint]
            editable = bool(
                self.project["robot"]["keypoint_bindings"][keypoint].get(
                    "editable", False
                )
            ) and body_pose_editable
            control = self.server.scene.add_transform_controls(
                f"/controls/keypoints/{keypoint}",
                scale=0.22,
                position=np.asarray(pose["position"]),
                wxyz=_quat(pose["quaternion_wxyz"]),
                disable_axes=not editable,
                disable_sliders=not editable,
                disable_rotations=not editable,
            )
            self.keypoint_controls[keypoint] = control

            def on_drag_start(
                _: Any,
                *,
                keypoint: str = keypoint,
                pose: dict[str, Any] = pose,
                control: Any = control,
                editable: bool = editable,
                phase_index: int = index,
            ) -> None:
                if (
                    not editable
                    or self.suppress_events
                    or self.keypoint_controls.get(keypoint) is not control
                    or not self.keypoint_control_visibility.get(keypoint, False)
                ):
                    return
                active = self._active_segment()
                if active is None:
                    return
                self.keypoint_drag_state[keypoint] = {
                    "segment_id": str(active["segment_id"]),
                    "phase_index": int(phase_index),
                    "keypoint": keypoint,
                    "pose_before": copy.deepcopy(pose),
                }

            def on_update(
                _: Any,
                *,
                keypoint: str = keypoint,
                pose: dict[str, Any] = pose,
                control: Any = control,
                editable: bool = editable,
            ) -> None:
                if (
                    not editable
                    or self.suppress_events
                    or self.keypoint_controls.get(keypoint) is not control
                ):
                    return
                if not self.keypoint_control_visibility.get(keypoint, False):
                    self.suppress_events = True
                    try:
                        control.position = np.asarray(
                            pose["position"], dtype=np.float64
                        )
                        control.wxyz = _quat(pose["quaternion_wxyz"])
                    finally:
                        self.suppress_events = False
                    return
                pose["position"] = np.asarray(
                    control.position, dtype=np.float64
                ).tolist()
                pose["quaternion_wxyz"] = _quat(control.wxyz).tolist()
                pose["constrained"] = True
                if keypoint in FOOT_KEYPOINTS:
                    pose["orientation_enabled"] = True
                if bool(pose.get("link_enabled", False)):
                    update_keypoint_object_link_from_world(
                        self.project,
                        self._selected_keyframe_index(),
                        keypoint,
                    )
                if self._selected_keypoint() == keypoint:
                    self.suppress_events = True
                    try:
                        self.keypoint_constrained.value = True
                    finally:
                        self.suppress_events = False
                invalidate_preview_solution_from_phase(
                    self.project, self._selected_keyframe_index()
                )
                self.phase_playback_cache = None
                self.phase_playback_cache_fingerprint = ""
                self.refresh_paths()
                self.refresh_keypoint_frames()
                self._refresh_phase_solve_feedback()

            def on_drag_end(
                _: Any,
                *,
                keypoint: str = keypoint,
                pose: dict[str, Any] = pose,
                control: Any = control,
                editable: bool = editable,
            ) -> None:
                if (
                    not editable
                    or self.keypoint_controls.get(keypoint) is not control
                ):
                    return
                drag_record = self.keypoint_drag_state.pop(keypoint, None)
                if (
                    drag_record is not None
                    and drag_record["pose_before"] != pose
                ):
                    self.last_keypoint_undo = drag_record
                    self._update_keypoint_undo_button()
                self.suppress_events = True
                try:
                    self.keypoint_select.value = KEYPOINT_ZH[keypoint]
                    self.orientation_enabled.value = bool(
                        True
                        if keypoint in FOOT_KEYPOINTS
                        else pose.get("orientation_enabled", False)
                    )
                    self.keypoint_constrained.value = True
                finally:
                    self.suppress_events = False
                self._set_status(
                    f"{KEYPOINT_ZH[keypoint]}目标已更新，尚未预览求解。"
                    "请点击“预览求解当前 Phase IK”。"
                )

            control.on_drag_start(on_drag_start)
            control.on_update(on_update)
            control.on_drag_end(on_drag_end)

        self.refresh_keypoint_frames()
        self.refresh_robot()
        self._refresh_phase_solve_feedback()
        if hasattr(self, "stage_index"):
            self._apply_stage_visibility()

    def start_phase_playback(self) -> None:
        if self.playback_running:
            self._set_status("全 Phase 动作预览正在播放；这不是 rollout reference。")
            return
        self.playback_generation += 1
        generation = self.playback_generation
        self.playback_running = True
        fingerprint = spatial_plan_fingerprint(self.project)
        cached_solution = (
            copy.deepcopy(self.phase_playback_cache)
            if self.phase_playback_cache is not None
            and self.phase_playback_cache_fingerprint == fingerprint
            else None
        )
        if cached_solution is None:
            self._set_status(
                "当前设置尚无有效预览，正在逐 Phase 求解末端 IK；"
                "随后用 50 Hz 平滑插值生成预览……"
            )
        else:
            self._set_status("检测到未失效的规划结果，直接按时序播放，不重新规划。")

        def worker() -> None:
            preview_project = copy.deepcopy(self.project)
            try:
                solution = cached_solution
                if solution is None:
                    solution = solve_preview(preview_project, timeline=True)
                position_gate = float(preview_project["solver"]["position_gate_m"])
                rotation_gate = float(preview_project["solver"]["rotation_gate_deg"])
                gate_passed = not (
                    float(solution["maximum_position_error_m"]) > position_gate
                    or float(solution["maximum_rotation_error_deg"]) > rotation_gate
                )
                solution["preview_endpoint_gate_passed"] = gate_passed
                if not gate_passed:
                    self._set_status(
                        "部分 Phase 末端 IK 未通过门限，仍播放实际求解结果供调整："
                        f"{float(solution['maximum_position_error_m']) * 1000.0:.1f} 毫米 / "
                        f"{float(solution['maximum_rotation_error_deg']):.1f} 度。",
                        error=True,
                    )
                with self.lock:
                    if fingerprint != spatial_plan_fingerprint(self.project):
                        raise ValueError("规划期间设置已经变化，请重新点击播放。")
                    if cached_solution is None:
                        self.phase_playback_cache = copy.deepcopy(solution)
                        self.phase_playback_cache_fingerprint = fingerprint
                self._play_solved_phase_reference(
                    preview_project, solution, generation
                )
            except Exception as exc:
                if generation == self.playback_generation:
                    self._set_status(f"全 Phase 动作预览失败：{exc}", error=True)
            finally:
                if generation == self.playback_generation:
                    self.playback_running = False
                    self.refresh_robot()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

    def stop_phase_playback(self) -> None:
        self.playback_generation += 1
        self.playback_running = False
        self.refresh_robot()
        self._set_status("已停止全 Phase 动作预览。")

    def _play_solved_phase_reference(
        self,
        preview_project: dict[str, Any],
        solution: dict[str, Any],
        generation: int,
    ) -> None:
        full = np.asarray(solution["solved_full_dof"], dtype=np.float64)
        root_positions = np.asarray(
            solution["solved_root_positions"], dtype=np.float64
        )
        root_quaternions = np.asarray(
            solution["solved_root_quaternions_wxyz"], dtype=np.float64
        )
        phases = preview_project["timeline"]["keyframes"]
        phase_ends = np.asarray(
            [float(item["time_s"]) for item in phases], dtype=np.float64
        )
        handoff_duration = float(
            solution.get("initial_pose_handoff", {}).get("duration_s", 0.0)
        )
        left_end = _phase_hand_closure_endpoints(phases, "left")
        right_end = _phase_hand_closure_endpoints(phases, "right")
        hand_targets = {
            "left": _g1_hand_preview_joint_targets(self.model, "left"),
            "right": _g1_hand_preview_joint_targets(self.model, "right"),
        }
        playback_start = time.monotonic()
        # Updating the browser at 25 Hz keeps the articulated 44-mesh G1
        # responsive while all reference samples remain solved at 50 Hz.
        frame_indices = list(range(0, len(full), 2))
        if frame_indices[-1] != len(full) - 1:
            frame_indices.append(len(full) - 1)
        for frame_index in frame_indices:
            if generation != self.playback_generation:
                return
            timestamp = frame_index / CONTROL_HZ
            phase_timestamp = max(0.0, timestamp - handoff_duration)
            deadline = playback_start + timestamp
            remaining = deadline - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
            phase_index = int(
                np.clip(
                    np.searchsorted(phase_ends, phase_timestamp, side="left"),
                    0,
                    len(phases) - 1,
                )
            )
            phase = phases[phase_index]
            phase_end = float(phase["time_s"])
            phase_duration = float(phase["duration_s"])
            phase_start = phase_end - phase_duration
            amount = float(
                quintic(
                    np.asarray(
                        [
                            np.clip(
                                (phase_timestamp - phase_start) / phase_duration,
                                0.0,
                                1.0,
                            )
                        ]
                    )
                )[0]
            )
            with self.lock:
                self._apply_preview_reference_frame(
                    root_position=root_positions[frame_index],
                    root_quaternion_wxyz=root_quaternions[frame_index],
                    full_dof=full[frame_index],
                    hand_targets=hand_targets,
                    hand_closures={
                        side: (
                            (0.0 if phase_index == 0 else endpoints[phase_index - 1])
                            + amount
                            * (
                                endpoints[phase_index]
                                - (
                                    0.0
                                    if phase_index == 0
                                    else endpoints[phase_index - 1]
                                )
                            )
                        )
                        for side, endpoints in (
                            ("left", left_end),
                            ("right", right_end),
                        )
                    },
                    object_frames=preview_project["object_frames"],
                )
        if generation == self.playback_generation:
            gate_note = (
                "所有 Phase 末端均通过门限。"
                if bool(solution.get("preview_endpoint_gate_passed", True))
                else (
                    "存在未通过门限的 Phase；当前仅用于观察，请返回逐段调整。"
                )
            )
            self._set_status(
                f"全 Phase reference 预览完成，共 {len(full)} 帧，"
                f"时长 {(len(full) - 1) / CONTROL_HZ:.2f} 秒。{gate_note}"
                "正式 rollout 不读取这段关节结果，而是逐 Phase 现解。",
                error=not bool(
                    solution.get("preview_endpoint_gate_passed", True)
                ),
            )

    def _apply_preview_reference_frame(
        self,
        *,
        root_position: np.ndarray,
        root_quaternion_wxyz: np.ndarray,
        full_dof: np.ndarray,
        hand_targets: dict[str, dict[int, tuple[float, float]]],
        hand_closures: dict[str, float],
        object_frames: list[dict[str, Any]],
    ) -> None:
        """Apply one editor playback frame without losing authored assets."""

        apply_reference(
            self.model,
            self.data,
            root_position=root_position,
            root_quaternion_wxyz=root_quaternion_wxyz,
            full_dof=full_dof,
        )
        for side, targets in hand_targets.items():
            closure = float(np.clip(hand_closures.get(side, 0.0), 0.0, 1.0))
            for address, (opened, closed) in targets.items():
                self.data.qpos[address] = opened + closure * (closed - opened)
        mujoco.mj_forward(self.model, self.data)
        # ``apply_reference`` restores all free joints from model.qpos0.  The
        # playback scene must therefore replay the authoring snapshot on every
        # displayed frame before publishing body transforms.
        apply_object_frame_poses_to_mujoco(
            self.model, self.data, object_frames
        )
        self.scene.update_from_mjdata(self.data)

    def refresh_keypoint_frames(self) -> None:
        poses = self._editable_keypoint_poses()
        for keypoint in KEYPOINT_ORDER:
            pose = poses[keypoint]
            self.keypoint_frames[keypoint].position = np.asarray(pose["position"])
            self.keypoint_frames[keypoint].wxyz = _quat(pose["quaternion_wxyz"])

    def _sync_keypoint_controls_to_targets(self) -> None:
        if not self.keypoint_controls:
            return
        poses = self._editable_keypoint_poses()
        self.suppress_events = True
        try:
            for keypoint, control in self.keypoint_controls.items():
                pose = poses[keypoint]
                control.position = np.asarray(pose["position"], dtype=np.float64)
                control.wxyz = _quat(pose["quaternion_wxyz"])
        finally:
            self.suppress_events = False

    def refresh_paths(self) -> None:
        for keypoint in KEYPOINT_ORDER:
            points = _trajectory(self.project, keypoint)
            self.keypoint_paths[keypoint].points = _polyline_segments(points)

    def refresh_robot(self) -> None:
        index = self._selected_keyframe_index() if hasattr(self, "keyframe_select") else 0
        if self._active_segment_is_sonic():
            navigation = self._active_segment()["navigation"]
            root_position = np.asarray(
                navigation["goal_root_position"], dtype=np.float64
            )
            root_quaternion = yaw_wxyz(
                float(navigation["goal_facing_yaw_rad"])
            )
            full = np.asarray(
                self.project["robot"]["default_full_dof"], dtype=np.float64
            )
        elif self._active_segment() is None:
            root_position = np.asarray(
                self.project["robot"]["initial_root_position"], dtype=np.float64
            )
            root_quaternion = normalize_wxyz(
                self.project["robot"]["initial_root_quaternion_wxyz"]
            )
            full = np.asarray(
                self.project["robot"]["default_full_dof"], dtype=np.float64
            )
        elif self._editing_initial_pose():
            root = self.project["robot"]["interaction_start"]
            root_position = np.asarray(root["position"], dtype=np.float64)
            root_quaternion = yaw_wxyz(float(root["yaw_rad"]))
            full = np.asarray(
                self.project["robot"]["default_full_dof"], dtype=np.float64
            )
        else:
            root_position, root_quaternion, full = keyframe_reference_state(
                self.project, index
            )
        apply_reference(
            self.model,
            self.data,
            root_position=root_position,
            root_quaternion_wxyz=root_quaternion,
            full_dof=full,
        )
        if self._active_segment_is_ik() and not self._editing_initial_pose():
            synchronize_unconstrained_keypoint_poses(
                self.project,
                model=self.model,
                data=self.data,
                keyframe_indices=(index,),
            )
        # Both ``apply_reference`` and the sparse-keypoint FK synchronization
        # above reset the complete qpos.  Asset pose replay must therefore be
        # the final state operation before Viser body transforms are published.
        apply_object_frame_poses_to_mujoco(
            self.model, self.data, self.project["object_frames"]
        )
        self.scene.update_from_mjdata(self.data)
        self._refresh_initial_joint_controls()
        if self.keypoint_frames:
            self.refresh_keypoint_frames()
            self._sync_keypoint_controls_to_targets()

    def run_current_phase_ik(self) -> bool:
        index = self._selected_keyframe_index()
        phase = self.keyframes[index]
        if not phase_allows_body_pose_editing(phase):
            self._refresh_phase_solve_feedback()
            self._set_status(
                "开爪/闭爪阶段不求解身体 IK；完整姿态继承上一 Phase。"
            )
            return True
        try:
            # Solve only through the selected phase. Earlier phases are the
            # required continuity seed; later phases remain explicitly
            # unsolved until the user reaches their own solve button.
            preview_project = copy.deepcopy(self.project)
            preview_project["timeline"]["keyframes"] = copy.deepcopy(
                self.keyframes[: index + 1]
            )
            preview_project.pop("solution", None)
            fingerprint = spatial_plan_fingerprint(self.project)
            solution = solve_preview(preview_project)
            if fingerprint != spatial_plan_fingerprint(self.project):
                raise RuntimeError("The project changed during IK. Please run preview again.")
            solution["input_fingerprint"] = spatial_plan_fingerprint(
                self.project
            )
            self.project["solution"] = solution
            record = solution["records"][index]
            position_error = float(record["position_error_m"])
            rotation_error = float(record["rotation_error_deg"])
            gate_position = float(self.project["solver"]["position_gate_m"])
            gate_rotation = float(self.project["solver"]["rotation_gate_deg"])
            accepted = (
                position_error <= gate_position
                and rotation_error <= gate_rotation
            )
            self.refresh_robot()
            self.refresh_virtual_palm_marker(use_actual_solution=True)
            self._refresh_phase_solve_feedback()
            self._set_status(
                f"Phase {index + 1}（{phase['label']}）预览 IK "
                f"{'通过门限' if accepted else '未通过门限'}："
                f"位置误差 {position_error * 1000.0:.1f} 毫米，"
                f"旋转误差 {rotation_error:.1f} 度；"
                f"约束点 {len(record['constrained_keypoints'])} 个。"
                "正式 rollout 会从当时的当前 reference 重新现解这一段。",
                error=not accepted,
            )
            return accepted
        except Exception as exc:
            self.phase_solve_feedback.content = f"**预览求解失败**：{exc}"
            self._set_status(
                f"Phase {index + 1} IK 预览求解失败：{exc}", error=True
            )
            return False

    def run_ik(self) -> bool:
        try:
            constrained_count = sum(
                bool(pose.get("constrained", False))
                for keyframe in self.keyframes
                for pose in keyframe["poses"].values()
            )
            if constrained_count == 0:
                self._set_status(
                    "当前还没有任何关键点约束。请返回第 3 步拖动一个关键点，或先执行掌心匹配。",
                    error=True,
                )
                return False
            fingerprint = spatial_plan_fingerprint(self.project)
            solution = solve_preview(copy.deepcopy(self.project))
            if fingerprint != spatial_plan_fingerprint(self.project):
                raise RuntimeError("The project changed during IK. Please run preview again.")
            self.project["solution"] = solution
            self.refresh_robot()
            self.refresh_virtual_palm_marker(use_actual_solution=True)
            self._refresh_phase_solve_feedback()
            pos = float(solution["maximum_position_error_m"])
            rot = float(solution["maximum_rotation_error_deg"])
            gate_pos = float(self.project["solver"]["position_gate_m"])
            gate_rot = float(self.project["solver"]["rotation_gate_deg"])
            accepted = pos <= gate_pos and rot <= gate_rot
            self._set_status(
                f"IK {'通过门限' if accepted else '未通过门限'}：最大位置误差 {pos * 1000:.1f} 毫米，"
                f"最大旋转误差 {rot:.1f} 度（门限 {gate_pos * 1000:.0f} 毫米 / {gate_rot:.0f} 度）。",
                error=not accepted,
            )
            return accepted
        except Exception as exc:
            self._set_status(f"IK 求解失败：{exc}", error=True)
            return False

    def refresh_all(self) -> None:
        self.refresh_target_editor()
        self.refresh_palm_direction()
        self.refresh_keyframe_editor()
        self.refresh_paths()
        self._refresh_segment_controls()
        self._sync_root_control()
        self._refresh_sonic_visualization()


def main() -> int:
    args = _parser().parse_args()
    inputs = resolve_interactive_ik_project_inputs(
        task_id=args.task,
        project_path=args.project,
        scene_mjcf_path=args.scene,
        scene_metadata_path=args.scene_metadata,
    )
    if args.blank:
        if str(inputs["profile_id"]) not in BUILTIN_TASK_PROFILES:
            raise ValueError("--blank currently requires --task task1..task7")
        profile = BUILTIN_TASK_PROFILES[str(inputs["profile_id"])]
        project = create_project(
            scene_mjcf_path=profile.scene_mjcf_path,
            scene_metadata_path=profile.scene_metadata_path,
            project_path=profile.default_project_path.with_name(
                "task_composition_project.json"
            ),
        )
    else:
        project = load_or_create_project(
            project_path=inputs["project_path"],
            scene_mjcf_path=inputs["scene_mjcf_path"],
            scene_metadata_path=inputs["scene_metadata_path"],
        )
    project.setdefault("task_profile", {})["profile_id"] = str(
        inputs["profile_id"]
    )
    app = InteractivePlannerServer(
        project,
        host=args.host,
        port=args.port,
        render_mode=args.render_mode,
    )
    print(
        f"G1 interactive planner project: {Path(project['project_path'])}\n"
        f"Browser payload removed {app.visual_model_stats['hidden_collision_geoms']} collision geoms "
        f"({app.visual_model_stats['hidden_collision_meshes']} mesh geoms).\n"
        f"Browser render mode: {app.render_mode}.\n"
        f"Open http://127.0.0.1:{args.port} locally, or forward the same port over SSH.",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        save_project(app.project)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
