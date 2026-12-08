#!/usr/bin/env python3
"""Serve the standalone per-object G1 interaction-binding workbench."""

from __future__ import annotations

import argparse
import copy
from functools import wraps
import json
import math
import os
from pathlib import Path
import signal
import shutil
import uuid
import subprocess
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np
import viser

from scripts.viser_ui import LocalizedGui, bounded_output, translate
from scripts.viser_ik_worker import solve_preview
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoidverse.task_generation.interaction_binding_authoring import (
    AUTHORING_SCHEMA,
    POSTURE_REFERENCE_CAPTURED,
    POSTURE_REFERENCE_DEFAULT,
    POSTURE_REFERENCE_INHERIT,
    SONIC_UPPER_BODY_JOINT_NAMES,
    activate_authoring_segment,
    active_authoring_segment,
    add_authoring_segment,
    authoring_segments,
    bind_manually_edited_keypoint_from_world_pose,
    build_preview_project,
    capture_phase_joint_posture_prior,
    create_authoring_draft,
    delete_authoring_segment,
    hand_scope_for_phase,
    hands_for_phase,
    initialize_unset_targets_from_preview,
    load_authoring_draft,
    materialize_default_posture_priors,
    move_authoring_segment,
    publish_authoring_geometry,
    reset_keypoint_to_default_reference,
    resolve_authoring_keypoint_world_pose,
    resolve_stance_world_pose,
    resolve_target_world_pose,
    save_authoring_draft,
    set_sonic_upper_body_reference,
    update_authoring_keypoint_from_world_pose,
    update_stance_from_world_pose,
    update_target_metadata,
    VLA_PICKER_DOF_NAMES,
)
from humanoidverse.task_generation.interaction_binding_workspaces import (
    InteractionBindingWorkspace,
    load_interaction_binding_workspaces,
    workspace_from_draft,
)
from humanoidverse.task_generation.schemas import InteractionTemplate, SceneInstance
from scripts.g1_interactive_ik_planner_core import (
    CONTROL_HZ,
    KEYPOINT_ORDER,
    apply_object_frame_poses_to_mujoco,
    apply_reference,
    inherit_hand_only_phase_body_endpoint,
    keyframe_reference_state,
    normalize_wxyz,
    quintic,
    solve_project_keyframes,
    solve_project_fast_preview_timeline,
    synchronize_unconstrained_keypoint_poses,
    wxyz_to_matrix,
    yaw_from_wxyz,
)
from scripts.serve_g1_interactive_ik_planner import (
    RobotMeshMujocoScene,
    _g1_hand_preview_joint_targets,
    _phase_hand_closure_endpoints,
)


DEFAULT_PORT = 10088
DEFAULT_WORKSPACE_CATALOG = (
    REPO_ROOT
    / "data/g1_task_generation/interaction_binding_workspaces.yaml"
)
KEYPOINT_ZH = {
    "pelvis": "骨盆",
    "left_hand": "左手掌心",
    "right_hand": "右手掌心",
    "head": "头部",
    "left_foot": "左脚",
    "right_foot": "右脚",
}
KEYPOINT_FROM_ZH = {value: key for key, value in KEYPOINT_ZH.items()}
HAND_SCOPE_ZH = {"right": "右手", "left": "左手", "both": "双手"}
HAND_SCOPE_FROM_ZH = {value: key for key, value in HAND_SCOPE_ZH.items()}
YAW_MODE_ZH = {
    "face_object": "朝向物体",
    "object_yaw": "跟随物体朝向",
    "fixed_world": "固定世界朝向",
}
YAW_MODE_FROM_ZH = {value: key for key, value in YAW_MODE_ZH.items()}
PHASE_TYPE_ZH = {
    "spatial_motion": "关键点动作",
    "open_hand": "开手动作",
    "close_hand": "闭手动作",
}
PHASE_TYPE_FROM_ZH = {value: key for key, value in PHASE_TYPE_ZH.items()}
def _next_available_phase_name(
    phases: list[dict[str, Any]], base: str = "new_phase"
) -> str:
    """Return the next deterministic UI name without hiding true duplicates."""

    names = {str(phase.get("name", "")).strip() for phase in phases}
    if base not in names:
        return base
    suffix = 2
    while f"{base}_{suffix}" in names:
        suffix += 1
    return f"{base}_{suffix}"


def _is_automatic_phase_name(name: str) -> bool:
    """Return whether a name belongs to the workbench's generated sequence."""

    value = str(name).strip()
    return value == "new_phase" or (
        value.startswith("new_phase_")
        and value.removeprefix("new_phase_").isdigit()
    )


def _root_tilt_deg(qpos: np.ndarray) -> float:
    """Return root body-Z tilt from world-Z for one MuJoCo free-joint pose."""

    pose = np.asarray(qpos, dtype=np.float64).reshape(-1)
    if pose.size < 7:
        raise ValueError(f"qpos must contain a free-joint pose, got {pose.shape}")
    quat = pose[3:7]
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm <= 1.0e-8:
        return float("nan")
    _w, x, y, _z = quat / norm
    body_z_dot_world_z = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(
        math.acos(float(np.clip(body_z_dot_world_z, -1.0, 1.0)))
    )


def _breakable_markdown(value: Any) -> str:
    """Add invisible break opportunities without changing displayed content."""

    return str(value).replace("/", "/\u200b").replace("_", "_\u200b")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Open an existing authoring draft")
    parser.add_argument("--scene-instance", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--object", dest="object_name")
    parser.add_argument("--object-argument", default="object")
    parser.add_argument("--binding-library", type=Path, default=None)
    parser.add_argument(
        "--workspace-catalog",
        type=Path,
        default=DEFAULT_WORKSPACE_CATALOG,
        help="Single-page object/interaction workspace catalog",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--workspace-id", help="Open a particular workspace from the catalog first")
    return parser


def _default_project_path(template_path: Path, object_name: str) -> Path:
    template = InteractionTemplate.from_path(template_path)
    safe_object = "_".join(
        part for part in object_name.replace("-", "_").split("_") if part
    )
    return (
        template_path.parent
        / "authoring"
        / template.template_id
        / f"{safe_object}.json"
    )


def load_or_create_workspace_authoring(
    workspace: InteractionBindingWorkspace,
    *,
    binding_library: str | Path | None = None,
) -> dict[str, Any]:
    project_path = _default_project_path(
        workspace.interaction_template_path, workspace.object_name
    )
    if project_path.is_file():
        draft = load_authoring_draft(project_path)
        if not workspace.matches_draft(draft):
            raise ValueError(
                f"Workspace {workspace.workspace_id!r} draft does not match its "
                f"scene/template/object declaration: {project_path}"
            )
        return draft
    draft = create_authoring_draft(
        scene_instance_path=workspace.scene_instance_path,
        interaction_template_path=workspace.interaction_template_path,
        object_name=workspace.object_name,
        object_argument=workspace.object_argument,
        project_path=project_path,
        repo_root=REPO_ROOT,
        **(
            {"binding_library_path": binding_library}
            if binding_library is not None
            else {}
        ),
    )
    preview = build_preview_project(draft)
    initialize_unset_targets_from_preview(draft, preview)
    save_authoring_draft(draft)
    return draft


def load_or_create_authoring(
    args: argparse.Namespace,
    workspaces: tuple[InteractionBindingWorkspace, ...] = (),
) -> dict[str, Any]:
    if args.project is not None and args.project.expanduser().is_file():
        return load_authoring_draft(args.project)
    explicit_values = (args.scene_instance, args.template, args.object_name)
    if all(value in {None, ""} for value in explicit_values) and workspaces:
        selected = workspaces[0]
        if args.workspace_id:
            selected = next((entry for entry in workspaces if entry.workspace_id == args.workspace_id), None)
        if selected is None:
            raise ValueError(f"Unknown atomic skill workspace {args.workspace_id!r}; choose from "
                             + ", ".join(entry.workspace_id for entry in workspaces))
        return load_or_create_workspace_authoring(
            selected, binding_library=args.binding_library
        )
    missing = [
        name
        for name, value in (
            ("--scene-instance", args.scene_instance),
            ("--template", args.template),
            ("--object", args.object_name),
        )
        if value in {None, ""}
    ]
    if missing:
        raise ValueError(
            "Creating an authoring page requires " + ", ".join(missing)
        )
    template_path = Path(args.template).expanduser().resolve()
    project_path = (
        Path(args.project).expanduser().resolve()
        if args.project is not None
        else _default_project_path(template_path, str(args.object_name))
    )
    draft = create_authoring_draft(
        scene_instance_path=args.scene_instance,
        interaction_template_path=template_path,
        object_name=str(args.object_name),
        object_argument=str(args.object_argument),
        project_path=project_path,
        repo_root=REPO_ROOT,
        **(
            {"binding_library_path": args.binding_library}
            if args.binding_library is not None
            else {}
        ),
    )
    preview = build_preview_project(draft)
    initialize_unset_targets_from_preview(draft, preview)
    save_authoring_draft(draft)
    return draft


def _locked_authoring_view(method):
    """Serialize access to the view's mutable MuJoCo model/data (GIL is insufficient)."""

    @wraps(method)
    def locked(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)

    return locked


class InteractionBindingAuthorServer:
    """One browser page that switches between isolated object workspaces."""

    def __init__(
        self,
        draft: dict[str, Any],
        *,
        workspaces: tuple[InteractionBindingWorkspace, ...],
        current_workspace_id: str,
        host: str,
        port: int,
    ) -> None:
        if draft.get("schema") != AUTHORING_SCHEMA:
            raise ValueError("This server only accepts an interaction-binding draft")
        self.draft = draft
        self.workspaces = workspaces
        self.current_workspace_id = str(current_workspace_id)
        self.workspace_by_id = {item.workspace_id: item for item in workspaces}
        self.workspace_by_option = {item.option: item for item in workspaces}
        if self.current_workspace_id not in self.workspace_by_id:
            raise ValueError(
                f"Unknown current workspace {self.current_workspace_id!r}"
            )
        self.lock = threading.RLock()
        self.suppress_events = False
        self.preview_project = build_preview_project(self.draft)
        self.playback_generation = 0
        self.playback_running = False
        self.physics_preview_running = False
        self.physics_preview_process: subprocess.Popen[str] | None = None
        self.physics_replay: dict[str, Any] | None = None
        self.physics_replay_generation = 0
        self.physics_replay_running = False
        self.physics_replay_view_active = False
        self.scene_generation = 0
        initialize_unset_targets_from_preview(self.draft, self.preview_project)
        self.model = mujoco.MjModel.from_xml_path(self.draft["scene_mjcf_path"])
        self.data = mujoco.MjData(self.model)
        self.server = viser.ViserServer(
            host=host,
            port=port,
            label=translate("G1 交互绑定工作台", os.environ.get("HUSCALE_VISER_LANG", "en")) + f" · {self.draft['object_name']}",
            show_timeline_arrow_keys=True,
        )
        self.ui = LocalizedGui(self.server)
        self.ui.configure_theme(
            control_layout="fixed",
            control_width="medium",
            show_logo=False,
            show_share_button=False,
        )
        self.scene = RobotMeshMujocoScene(self.server, self.model, self.data)
        self.reference_data = mujoco.MjData(self.model)
        self.reference_scene = RobotMeshMujocoScene(
            self.server,
            self.model,
            self.reference_data,
            namespace="physics_reference",
            include_environment=False,
            include_task_visuals=False,
            robot_rgba=(0.0, 0.82, 1.0, 0.34),
        )
        self.reference_scene.set_robot_visible(False)
        self.target_frames: dict[str, Any] = {}
        self.upper_body_joint_controls: dict[str, Any] = {}
        self.upper_body_joint_control_ids: dict[str, int] = {}
        self.upper_body_joint_drag_state: dict[str, dict[str, Any]] = {}
        self.active_upper_body_joint: str | None = None
        self._build_scene()
        self._build_gui()
        self._refresh_all()
        self._install_camera()

    @_locked_authoring_view
    def _replace_draft_in_page(
        self, draft: dict[str, Any], *, workspace_id: str
    ) -> None:
        """Rebuild one binding scene and its controls without changing the port."""

        if draft.get("schema") != AUTHORING_SCHEMA:
            raise ValueError("This server only accepts an interaction-binding draft")
        preview_project = build_preview_project(draft)
        initialize_unset_targets_from_preview(draft, preview_project)
        model = mujoco.MjModel.from_xml_path(draft["scene_mjcf_path"])
        data = mujoco.MjData(model)

        self.playback_generation += 1
        self.playback_running = False
        self.physics_replay_generation += 1
        self.physics_replay_running = False
        self.physics_replay_view_active = False
        self.physics_replay = None
        self.scene_generation += 1
        self.server.scene.reset()
        self.ui.reset()
        self.draft = draft
        self.current_workspace_id = str(workspace_id)
        self.preview_project = preview_project
        self.model = model
        self.data = data
        self.scene = RobotMeshMujocoScene(self.server, self.model, self.data)
        self.reference_data = mujoco.MjData(self.model)
        self.reference_scene = RobotMeshMujocoScene(
            self.server,
            self.model,
            self.reference_data,
            namespace="physics_reference",
            include_environment=False,
            include_task_visuals=False,
            robot_rgba=(0.0, 0.82, 1.0, 0.34),
        )
        self.reference_scene.set_robot_visible(False)
        self.target_frames = {}
        self.upper_body_joint_controls = {}
        self.upper_body_joint_control_ids = {}
        self.upper_body_joint_drag_state = {}
        self.active_upper_body_joint = None
        self._build_scene()
        self._build_gui()
        self._refresh_all()
        self._center_existing_cameras()

    def _switch_workspace(self, workspace: InteractionBindingWorkspace) -> None:
        if getattr(self, "physics_preview_running", False):
            self._set_status("碰撞物理预览运行中；请先停止再切换工作区。", error=True)
            return
        if workspace.workspace_id == self.current_workspace_id:
            self._set_status("当前已经是所选物体／Interaction 工作区。")
            return
        saved = save_authoring_draft(self.draft)
        draft = load_or_create_workspace_authoring(
            workspace,
            binding_library=self.draft["binding_library_path"],
        )
        self._replace_draft_in_page(draft, workspace_id=workspace.workspace_id)
        self._set_status(
            f"已自动保存 `{saved}`，并切换到 {workspace.label}。"
        )

    @property
    def phases(self) -> list[dict[str, Any]]:
        return self.draft["phases"]

    @property
    def segments(self) -> list[dict[str, Any]]:
        return authoring_segments(self.draft)

    def _segment_options(self) -> tuple[str, ...]:
        return tuple(
            f"{index + 1:02d}｜{str(segment['segment_type']).upper()}｜{segment['name']}"
            for index, segment in enumerate(self.segments)
        )

    def _selected_segment_index(self) -> int:
        active_id = str(self.draft["active_segment_id"])
        return next(
            index
            for index, segment in enumerate(self.segments)
            if str(segment["segment_id"]) == active_id
        )

    def _active_segment(self) -> dict[str, Any]:
        return active_authoring_segment(self.draft)

    def _phase_options(self) -> tuple[str, ...]:
        return tuple(
            f"{index + 1:02d}｜{phase['name']}"
            for index, phase in enumerate(self.phases)
        )

    def _selected_phase_index(self) -> int:
        selected = str(self.phase_select.value)
        return max(0, int(selected.split("｜", 1)[0]) - 1)

    def _selected_keypoint(self) -> str:
        return KEYPOINT_FROM_ZH[str(self.keypoint_select.value)]

    def _navigation_editing_enabled(self) -> bool:
        return str(self._active_segment()["segment_type"]) == "sonic"

    def _sonic_upper_editing_enabled(self) -> bool:
        return str(self._active_segment()["segment_type"]) == "sonic"

    def _ik_phase_editing_enabled(self) -> bool:
        return self._active_segment()["segment_type"] == "ik"

    def _selected_target(self) -> dict[str, Any] | None:
        return self.phases[self._selected_phase_index()]["targets"].get(
            self._selected_keypoint()
        )

    def _selected_target_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        world = resolve_authoring_keypoint_world_pose(
            self.draft, self._selected_phase_index(), self._selected_keypoint()
        )
        return np.asarray(world.xyz), np.asarray(world.quaternion_wxyz)

    @_locked_authoring_view
    def _build_scene(self) -> None:
        generation = int(self.scene_generation)
        # Joint rotation rings need valid world anchors/axes immediately.  Seed
        # a purely kinematic authoring pose before constructing any handles.
        mujoco.mj_resetData(self.model, self.data)
        initial_stance = resolve_stance_world_pose(self.draft)
        apply_reference(
            self.model,
            self.data,
            root_position=initial_stance.xyz,
            root_quaternion_wxyz=initial_stance.quaternion_wxyz,
            full_dof=self._sonic_upper_body_full_dof(),
        )
        apply_object_frame_poses_to_mujoco(
            self.model, self.data, self.preview_project["object_frames"]
        )
        mujoco.mj_forward(self.model, self.data)
        self.server.scene.add_grid(
            "/binding_author/grid",
            width=8.0,
            height=8.0,
            cell_size=0.25,
            position=(0.0, 0.0, 0.002),
        )
        object_pose = self.draft["object_pose"]
        self.server.scene.add_frame(
            "/binding_author/object_frame",
            axes_length=0.18,
            axes_radius=0.006,
            position=np.asarray(object_pose["xyz"], dtype=np.float64),
            wxyz=normalize_wxyz(object_pose["quaternion_wxyz"]),
        )
        stance = resolve_stance_world_pose(self.draft)
        self.stance_control = self.server.scene.add_transform_controls(
            "/binding_author/navigation_terminal",
            scale=0.55,
            active_axes=(True, True, False),
            translation_limits=(
                (-10.0, 10.0),
                (-10.0, 10.0),
                (float(stance.xyz[2]), float(stance.xyz[2])),
            ),
            rotation_limits=((0.0, 0.0), (0.0, 0.0), (-math.pi, math.pi)),
            position=np.asarray(stance.xyz, dtype=np.float64),
            wxyz=np.asarray(stance.quaternion_wxyz, dtype=np.float64),
        )
        self.keypoint_controls: dict[str, Any] = {}
        for keypoint in KEYPOINT_ORDER:
            control = self.server.scene.add_transform_controls(
                f"/binding_author/keypoint_controls/{keypoint}",
                scale=0.22,
            )
            self.keypoint_controls[keypoint] = control
            self.target_frames[keypoint] = self.server.scene.add_frame(
                f"/binding_author/object_bindings/{keypoint}",
                axes_length=0.09,
                axes_radius=0.003,
            )

            @control.on_update
            def _keypoint_update(_, keypoint: str = keypoint, control: Any = control) -> None:
                if self.suppress_events or generation != int(self.scene_generation):
                    return
                with self.lock:
                    if not self._ik_phase_editing_enabled():
                        return
                    if self.phases[self._selected_phase_index()]["phase_type"] != "spatial_motion":
                        return
                    self._apply_keypoint_gizmo_edit(
                        keypoint,
                        world_position=control.position,
                        world_quaternion_wxyz=control.wxyz,
                    )

        @self.stance_control.on_update
        def _(_) -> None:
            if self.suppress_events or generation != int(self.scene_generation):
                return
            with self.lock:
                if not self._navigation_editing_enabled():
                    return
                update_stance_from_world_pose(
                    self.draft,
                    world_position=self.stance_control.position,
                    world_yaw_rad=yaw_from_wxyz(self.stance_control.wxyz),
                )
                self._refresh_unsolved_stance_preview()
                if hasattr(self, "preview_feedback"):
                    self._invalidate_preview("导航终点已修改", all_posture_priors=True)

        self._build_sonic_upper_body_joint_controls(generation)

    def _joint_control_basis(self, joint_id: int) -> np.ndarray:
        axis = np.asarray(self.data.xaxis[int(joint_id)], dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1.0e-12)
        helper = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(axis[2])) < 0.85
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        local_x = np.cross(helper, axis)
        local_x /= max(float(np.linalg.norm(local_x)), 1.0e-12)
        return np.column_stack([local_x, np.cross(axis, local_x), axis])

    def _sonic_upper_body_full_dof(self) -> np.ndarray:
        values = np.asarray(
            self.preview_project["robot"]["default_full_dof"], dtype=np.float64
        ).copy()
        segment = self._active_segment()
        if segment["segment_type"] != "sonic":
            return values
        upper = segment["upper_body_reference"]
        target_by_name = dict(zip(upper["joint_names"], upper["target_rad"], strict=True))
        for index, name in enumerate(VLA_PICKER_DOF_NAMES):
            if name in target_by_name:
                values[index] = float(target_by_name[name])
        return values

    def _build_sonic_upper_body_joint_controls(self, generation: int) -> None:
        for dof_index, joint_name in enumerate(VLA_PICKER_DOF_NAMES):
            if joint_name not in SONIC_UPPER_BODY_JOINT_NAMES:
                continue
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if joint_id < 0:
                raise ValueError(f"场景缺少 SONIC 上身姿态关节：{joint_name}")
            basis = self._joint_control_basis(joint_id)
            control = self.server.scene.add_transform_controls(
                f"/binding_author/sonic_upper_body/{joint_name}",
                scale=0.075,
                line_width=4.0,
                active_axes=(True, True, False),
                disable_axes=True,
                disable_sliders=True,
                disable_rotations=False,
                depth_test=False,
                position=np.asarray(self.data.xanchor[joint_id], dtype=np.float64),
                wxyz=Rotation.from_matrix(basis).as_quat()[[3, 0, 1, 2]],
                visible=False,
            )
            self.upper_body_joint_controls[joint_name] = control
            self.upper_body_joint_control_ids[joint_name] = int(joint_id)

            def on_drag_start(
                _: Any,
                *, joint_name: str = joint_name,
                joint_id: int = int(joint_id),
                dof_index: int = dof_index,
                control: Any = control,
            ) -> None:
                with self.lock:
                    if (
                        generation != int(self.scene_generation)
                        or not self._sonic_upper_editing_enabled()
                        or self.active_upper_body_joint not in {None, joint_name}
                    ):
                        return
                    self.active_upper_body_joint = joint_name
                    self.upper_body_joint_drag_state = {
                        joint_name: {
                            "start_q": float(
                                self._sonic_upper_body_full_dof()[dof_index]
                            ),
                            "start_rotation": wxyz_to_matrix(control.wxyz),
                            "axis_world": np.asarray(
                                self.data.xaxis[joint_id], dtype=np.float64
                            ).copy(),
                        }
                    }

            def on_update(
                _: Any,
                *, joint_name: str = joint_name,
                joint_id: int = int(joint_id),
                dof_index: int = dof_index,
                control: Any = control,
            ) -> None:
                with self.lock:
                    if (
                        self.suppress_events
                        or generation != int(self.scene_generation)
                        or not self._sonic_upper_editing_enabled()
                        or self.active_upper_body_joint != joint_name
                    ):
                        return
                    state = self.upper_body_joint_drag_state.get(joint_name)
                    if state is None:
                        return
                    delta_rotation = (
                        wxyz_to_matrix(control.wxyz)
                        @ np.asarray(state["start_rotation"], dtype=np.float64).T
                    )
                    delta_angle = float(
                        np.dot(
                            Rotation.from_matrix(delta_rotation).as_rotvec(),
                            np.asarray(state["axis_world"], dtype=np.float64),
                        )
                    )
                    edited = self._sonic_upper_body_full_dof()
                    value = float(state["start_q"]) + delta_angle
                    if bool(self.model.jnt_limited[joint_id]):
                        value = float(np.clip(value, *self.model.jnt_range[joint_id]))
                    edited[dof_index] = value
                    set_sonic_upper_body_reference(
                        self.draft, str(self._active_segment()["segment_id"]), edited
                    )
                    self.draft.pop("preview", None)
                    self.preview_project.pop("solution", None)
                    if hasattr(self, "preview_feedback"):
                        self.preview_feedback.content = (
                            "SONIC 上身姿态已修改；物理预览将重新生成 ref。"
                        )
                    # Refresh the robot mesh, but not all 17 ring transforms on
                    # every mouse packet.  Broadcasting those transforms while
                    # Viser is still delivering drag packets can interleave
                    # callbacks against the same MuJoCo MjData.
                    self._refresh_robot_from_preview()

            def on_drag_end(_: Any, *, joint_name: str = joint_name) -> None:
                with self.lock:
                    if (
                        generation != int(self.scene_generation)
                        or self.active_upper_body_joint != joint_name
                    ):
                        return
                    self.active_upper_body_joint = None
                    self.upper_body_joint_drag_state.clear()
                    self._refresh_robot_from_preview()
                    self._set_status(
                        f"已更新当前 SONIC 段的 {joint_name}；只会写入离线 reference。"
                    )

            control.on_drag_start(on_drag_start)
            control.on_update(on_update)
            control.on_drag_end(on_drag_end)

    @_locked_authoring_view
    def _refresh_sonic_upper_body_joint_controls(self) -> None:
        visible = bool(
            self._sonic_upper_editing_enabled()
            and not self.physics_replay_view_active
        )
        self.suppress_events = True
        try:
            for joint_name, control in getattr(
                self, "upper_body_joint_controls", {}
            ).items():
                control.visible = visible
                if not visible or joint_name == self.active_upper_body_joint:
                    continue
                joint_id = self.upper_body_joint_control_ids[joint_name]
                control.position = np.asarray(self.data.xanchor[joint_id], dtype=np.float64)
                control.wxyz = Rotation.from_matrix(
                    self._joint_control_basis(joint_id)
                ).as_quat()[[3, 0, 1, 2]]
        finally:
            self.suppress_events = False

    def _build_gui(self) -> None:
        generation = int(self.scene_generation)
        self.ui.add_markdown(
            "# G1 交互绑定工作台\n"
            "从下面选择一个**物体／Interaction 工作区**；每个工作区仍独立保存绑定草稿。"
            "保存内容不含关节解、轨迹或 MotionLib；正式 rollout 仍按实时物体位姿逐 Phase 解 IK。"
        )
        self.ui.add_markdown("## 工作区切换")
        self.workspace_select = self.ui.add_dropdown(
            "当前物体／Interaction",
            tuple(self.workspace_by_option),
            initial_value=self.workspace_by_id[self.current_workspace_id].option,
        )
        self.switch_workspace_button = self.ui.add_button(
            "保存并切换", color="blue"
        )
        self.status = self.ui.add_markdown("### 状态\n草稿已加载。")
        self.identity = self.ui.add_markdown(
            f"- 物体：`{self.draft['object_name']}` / `{self.draft['object_category']}`\n"
            f"- Interaction：`{self.draft['template_id']}` / `{self.draft['semantic']}`\n"
            f"- 草稿：\n\n{_breakable_markdown(self.draft['project_path'])}\n"
            f"- 模板状态：`{self.draft['template_status']}`（发布几何不会自动改成 ready）"
        )
        self.ui.add_markdown("## 动作段时间线")
        segment_options = self._segment_options()
        self.segment_select = self.ui.add_dropdown(
            "当前动作段",
            segment_options,
            initial_value=segment_options[self._selected_segment_index()],
        )
        self.segment_name = self.ui.add_text(
            "动作段名称", initial_value=str(self._active_segment()["name"])
        )
        self.segment_handoff = self.ui.add_number(
            "进入本段平滑插值（秒）",
            initial_value=float(self._active_segment()["handoff_duration_s"]),
            min=0.8,
            max=1.5,
            step=0.1,
        )
        self.add_sonic_segment_button = self.ui.add_button("在后面添加 SONIC 段")
        self.add_ik_segment_button = self.ui.add_button("在后面添加 IK 段")
        self.move_segment_up_button = self.ui.add_button("动作段上移")
        self.move_segment_down_button = self.ui.add_button("动作段下移")
        self.delete_segment_button = self.ui.add_button("删除当前动作段", color="red")
        self.edit_mode_summary = self.ui.add_markdown("")
        self.ui.add_markdown("## 1. 当前 SONIC 段")
        self.yaw_mode = self.ui.add_dropdown(
            "朝向规则",
            tuple(YAW_MODE_ZH.values()),
            initial_value=YAW_MODE_ZH[self.draft["navigation"]["yaw_mode"]],
        )
        self.stance_summary = self.ui.add_markdown("")
        self.reset_sonic_upper_button = self.ui.add_button(
            "当前 SONIC 段上身恢复默认姿态"
        )
        self.sonic_upper_summary = self.ui.add_markdown("")

        self.ui.add_markdown("## 2. 当前 IK 段的 Phase 关键点序列")
        self.ui.add_markdown(
            "六个彩色坐标轴都参与作者态 IK，并提供好的 IK 初值。拖动任一点会自动把它按"
            " `T_object_to_keypoint` 绑定到当前物体；没有拖动的默认点只用于提取局部 joint 相对姿态。"
            "物体绑定不会自动授予 rollout 补偿；只有在下方对当前关键点单独勾选后，"
            "该点才允许在物理 rollout 中冻结时间重规划。"
            "公共规则仍强制"
            "支撑脚继承 Phase 起点 XYZ/鞋底倾角、脚 yaw 仅允许 ±15°，并执行关节限位、"
            "root/下肢正则、脚底地面与 dense path 检查。"
        )
        options = self._phase_options()
        self.phase_select = self.ui.add_dropdown(
            "当前 Phase", options, initial_value=options[0]
        )
        self.phase_name = self.ui.add_text(
            "Phase 名称", initial_value=str(self.phases[0]["name"])
        )
        self.phase_type = self.ui.add_dropdown(
            "Phase 类型",
            tuple(PHASE_TYPE_ZH.values()),
            initial_value=PHASE_TYPE_ZH[self.phases[0]["phase_type"]],
        )
        self.phase_duration = self.ui.add_number(
            "持续时间（秒）", initial_value=float(self.phases[0]["duration_s"]), min=0.02, step=0.1
        )
        self.hand_scope = self.ui.add_dropdown(
            "开／闭手作用范围",
            tuple(HAND_SCOPE_ZH.values()),
            initial_value=HAND_SCOPE_ZH[hand_scope_for_phase(self.phases[0])],
        )
        self.ui.add_markdown("### 当前 Phase 的关键点")
        self.keypoint_select = self.ui.add_dropdown(
            "当前关键点",
            tuple(KEYPOINT_ZH.values()),
            initial_value=KEYPOINT_ZH["right_hand"],
        )
        self.orientation_enabled = self.ui.add_checkbox("同时约束朝向", True)
        self.binding_name = self.ui.add_text("Binding 名称", initial_value="")
        self.reset_target_button = self.ui.add_button(
            "单点恢复默认（手部将锁定本 Phase 起始姿态）"
        )
        self.reset_phase_posture_button = self.ui.add_button(
            "整段恢复默认（保持当前落脚点和朝向）"
        )
        self.phase_constraint_summary = self.ui.add_markdown("")
        self.ui.add_markdown("### 当前关键点的 Rollout 补偿授权")
        self.runtime_compensation = self.ui.add_checkbox(
            "当前关键点启用 Rollout 补偿", False
        )
        self.replan_attempts = self.ui.add_number("重规划最大次数", initial_value=1, min=1, max=20, step=1)
        self.ui.add_markdown("### Phase 序列编辑")
        self.add_phase_name = self.ui.add_text(
            "新 Phase 名称",
            initial_value=_next_available_phase_name(self.phases),
        )
        self.add_phase_type = self.ui.add_dropdown(
            "新 Phase 类型",
            tuple(PHASE_TYPE_ZH.values()),
            initial_value=PHASE_TYPE_ZH["spatial_motion"],
        )
        self.add_phase_button = self.ui.add_button("后插新 Phase")
        self.duplicate_phase_button = self.ui.add_button("复制 Phase")
        self.move_phase_up_button = self.ui.add_button("Phase 上移")
        self.move_phase_down_button = self.ui.add_button("Phase 下移")
        self.delete_phase_button = self.ui.add_button("删除 Phase", color="red")

        self.ui.add_markdown("## 3. 检查、保存与发布")
        self.current_phase_preview_button = self.ui.add_button(
            "预览当前 Phase", color="blue"
        )
        self.preview_button = self.ui.add_button("播放当前 IK 段全部 Phase", color="blue")
        self.stop_preview_button = self.ui.add_button("停止 Phase 播放")
        self.preview_feedback = self.ui.add_markdown(
            "尚未预览。预览结果只用于可达性检查，不会写入 binding 或正式 rollout。"
        )
        self.ui.add_markdown("### MuJoCo 碰撞物理预览")
        self.ui.add_markdown(
            "该入口固定调用 V2 滑动窗口底层策略（当前帧 + 后续 9 帧、20 ms 间隔），并复用"
            "正式任务相同的 SONIC、JIT IK 和 MuJoCo contact backend。"
            "若 interaction 要求某只手已持物，标定预览只把该手空载闭合；因此它只能检查接触与"
            "机构响应，不能计作抓取、放置或任务成功。"
        )
        self.physics_preview_button = self.ui.add_button(
            "启动物理预览", color="blue"
        )
        self.stop_physics_preview_button = self.ui.add_button(
            "停止物理预览"
        )
        self.load_latest_physics_replay_button = self.ui.add_button(
            "载入最近回放"
        )
        self.physics_preview_feedback = self.ui.add_markdown(
            "尚未运行。输出会保存 actual/reference 视频与物理日志。"
        )
        self.show_physics_reference = self.ui.add_checkbox(
            "叠加青色 Ref", True
        )
        self.ui.add_markdown(
            "物理回放中：实体机器人是 **actual**；半透明青色机器人是同一时刻的 **ref**。"
        )
        self.physics_replay_slider = self.ui.add_slider(
            "页面内物理回放帧", min=0, max=1, step=1, initial_value=0
        )
        self.physics_replay_slider.disabled = True
        self.physics_replay_speed = self.ui.add_dropdown(
            "物理回放速度", ("0.5×", "1×", "2×"), initial_value="1×"
        )
        self.play_physics_replay_button = self.ui.add_button(
            "播放回放", color="blue"
        )
        self.pause_physics_replay_button = self.ui.add_button(
            "暂停回放"
        )
        self.return_authoring_view_button = self.ui.add_button(
            "返回标定视图"
        )
        self.physics_replay_stage = self.ui.add_markdown(
            "尚未载入物理 replay。"
        )
        self.save_button = self.ui.add_button("保存绑定草稿", color="green")
        self.publish_button = self.ui.add_button(
            "发布 Binding / Interaction", color="green"
        )
        self.ui.add_markdown(
            "发布只写导航站位、Phase 结构、人工绑定点的 `T_object_to_keypoint`，以及当前 Phase 解"
            "相对起点的 29-DoF 软姿态先验。它不会保存预览轨迹、不会直接写物理 qpos，也不会把"
            " `needs_authoring` 自动升级为 `ready`。"
        )

        @self.switch_workspace_button.on_click
        def _(_) -> None:
            if self.suppress_events or generation != int(self.scene_generation):
                return
            try:
                workspace = self.workspace_by_option[str(self.workspace_select.value)]
                with self.lock:
                    self._switch_workspace(workspace)
            except Exception as exc:
                self.suppress_events = True
                try:
                    self.workspace_select.value = self.workspace_by_id[
                        self.current_workspace_id
                    ].option
                finally:
                    self.suppress_events = False
                self._set_status(f"工作区切换失败：{exc}", error=True)

        @self.segment_select.on_update
        def _(_) -> None:
            if self.suppress_events or generation != int(self.scene_generation):
                return
            try:
                index = max(0, int(str(self.segment_select.value).split("｜", 1)[0]) - 1)
                self._activate_segment_in_page(index)
            except Exception as exc:
                self._set_status(f"切换动作段失败：{exc}", error=True)

        def update_segment(_: Any) -> None:
            if self.suppress_events:
                return
            segment = self._active_segment()
            new_name = str(self.segment_name.value).strip()
            if new_name and not any(
                item is not segment and str(item["name"]) == new_name
                for item in self.segments
            ):
                segment["name"] = new_name
            segment["handoff_duration_s"] = float(
                np.clip(float(self.segment_handoff.value), 0.8, 1.5)
            )
            self._refresh_segment_options(self._selected_segment_index())
            self._invalidate_preview("动作段属性已修改", all_posture_priors=True)

        self.segment_name.on_update(update_segment)
        self.segment_handoff.on_update(update_segment)

        @self.add_sonic_segment_button.on_click
        def _(_) -> None:
            self._insert_authoring_segment("sonic")

        @self.add_ik_segment_button.on_click
        def _(_) -> None:
            self._insert_authoring_segment("ik")

        @self.move_segment_up_button.on_click
        def _(_) -> None:
            self._move_authoring_segment(-1)

        @self.move_segment_down_button.on_click
        def _(_) -> None:
            self._move_authoring_segment(1)

        @self.delete_segment_button.on_click
        def _(_) -> None:
            self._delete_authoring_segment()

        @self.reset_sonic_upper_button.on_click
        def _(_) -> None:
            try:
                segment = self._active_segment()
                if segment["segment_type"] != "sonic":
                    raise ValueError("当前不是 SONIC 段")
                set_sonic_upper_body_reference(
                    self.draft,
                    str(segment["segment_id"]),
                    self.preview_project["robot"]["default_full_dof"],
                )
                self._refresh_robot_from_preview()
                self._refresh_phase_editor()
                self._invalidate_preview("当前 SONIC 段上身已恢复共享默认姿态")
            except Exception as exc:
                self._set_status(f"恢复 SONIC 默认上身姿态失败：{exc}", error=True)

        @self.yaw_mode.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            self.draft["navigation"]["yaw_mode"] = YAW_MODE_FROM_ZH[str(self.yaw_mode.value)]
            self._sync_stance_control()
            self._refresh_unsolved_stance_preview()
            self._invalidate_preview("导航朝向规则已修改", all_posture_priors=True)

        @self.phase_select.on_update
        def _(_) -> None:
            if not self.suppress_events:
                if len(self.preview_project["timeline"]["keyframes"]) == len(self.phases):
                    self._refresh_robot_from_preview()
                self._refresh_phase_editor()

        @self.phase_type.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            self._change_phase_type(
                PHASE_TYPE_FROM_ZH[str(self.phase_type.value)]
            )

        @self.keypoint_select.on_update
        def _(_) -> None:
            if not self.suppress_events:
                self._refresh_phase_editor()

        def update_phase(_: Any) -> None:
            if self.suppress_events:
                return
            phase = self.phases[self._selected_phase_index()]
            new_name = str(self.phase_name.value).strip()
            if new_name and not any(
                item is not phase and item["name"] == new_name for item in self.phases
            ):
                phase["name"] = new_name
            phase["duration_s"] = max(0.02, float(self.phase_duration.value))
            phase["hands"] = hands_for_phase(
                phase["phase_type"],
                HAND_SCOPE_FROM_ZH[str(self.hand_scope.value)],
            )
            phase["replan_attempts"] = max(1, int(self.replan_attempts.value))
            self._refresh_phase_options(self._selected_phase_index())
            self._invalidate_preview("Phase 属性已修改")

        self.phase_name.on_update(update_phase)
        self.phase_duration.on_update(update_phase)
        self.hand_scope.on_update(update_phase)
        self.replan_attempts.on_update(update_phase)

        @self.runtime_compensation.on_update
        def _(_) -> None:
            if self.suppress_events:
                return
            phase = self.phases[self._selected_phase_index()]
            keypoint = self._selected_keypoint()
            requested = bool(self.runtime_compensation.value)
            if requested and keypoint not in phase["targets"]:
                self._set_status(
                    "只能对已经绑定当前物体的关键点启用 Rollout 补偿。",
                    error=True,
                )
                self._refresh_phase_editor()
                return
            selected = set(
                str(name)
                for name in phase.get("runtime_compensation_keypoints", [])
            )
            if requested:
                selected.add(keypoint)
            else:
                selected.discard(keypoint)
            ordered = [name for name in KEYPOINT_ORDER if name in selected]
            phase["runtime_compensation_keypoints"] = ordered
            phase["runtime_compensation"] = bool(ordered)
            self._invalidate_preview(
                f"{KEYPOINT_ZH[keypoint]} Rollout 补偿已"
                f"{'启用' if requested else '关闭'}；其他绑定点不受影响"
            )
            self._refresh_phase_editor()

        @self.reset_target_button.on_click
        def _(_) -> None:
            self._reset_selected_keypoint_to_default_reference()

        @self.reset_phase_posture_button.on_click
        def _(_) -> None:
            self._reset_current_phase_to_default_posture()

        def update_target(_: Any) -> None:
            if self.suppress_events:
                return
            phase = self.phases[self._selected_phase_index()]
            if phase["phase_type"] != "spatial_motion":
                return
            keypoint = self._selected_keypoint()
            target = self._selected_target()
            authored = phase["authoring_keypoints"][keypoint]
            authored["active"] = True
            authored["orientation_enabled"] = bool(self.orientation_enabled.value)
            if target is not None:
                update_target_metadata(
                    self.draft,
                    self._selected_phase_index(),
                    keypoint,
                    orientation_enabled=bool(self.orientation_enabled.value),
                    display_name=str(self.binding_name.value),
                )
            self._sync_preview_keypoint_from_draft(
                self._selected_phase_index(), keypoint
            )
            self._invalidate_preview("关键点约束属性已修改")
            self._refresh_phase_editor()

        self.orientation_enabled.on_update(update_target)
        self.binding_name.on_update(update_target)

        @self.add_phase_button.on_click
        def _(_) -> None:
            self._insert_phase(copy_source=False)

        @self.duplicate_phase_button.on_click
        def _(_) -> None:
            self._insert_phase(copy_source=True)

        @self.move_phase_up_button.on_click
        def _(_) -> None:
            self._move_phase(-1)

        @self.move_phase_down_button.on_click
        def _(_) -> None:
            self._move_phase(1)

        @self.delete_phase_button.on_click
        def _(_) -> None:
            self._delete_phase()

        @self.current_phase_preview_button.on_click
        def _(_) -> None:
            self._run_preview(current_phase_only=True)

        @self.preview_button.on_click
        def _(_) -> None:
            self._run_preview(current_phase_only=False)

        @self.stop_preview_button.on_click
        def _(_) -> None:
            self._stop_phase_playback()

        @self.physics_preview_button.on_click
        def _(_) -> None:
            self._start_physics_preview()

        @self.stop_physics_preview_button.on_click
        def _(_) -> None:
            process = self.physics_preview_process
            if process is None:
                self._set_status("当前没有运行中的碰撞物理预览。")
                return
            try:
                os.killpg(process.pid, signal.SIGINT)
                self._set_status("已请求停止碰撞物理预览；正在等待物理进程退出。")
            except ProcessLookupError:
                self.physics_preview_process = None
                self._set_status("碰撞物理预览已经结束。")

        @self.load_latest_physics_replay_button.on_click
        def _(_) -> None:
            try:
                replay = self._latest_physics_replay_path()
                self._load_physics_replay(replay)
                self.physics_preview_feedback.content = (
                    "**已载入最近一次物理预览（不计 task success）**\n\n"
                    f"Replay：\n\n{_breakable_markdown(replay)}"
                )
                self._set_status("已在当前页面载入最近一次 actual MuJoCo replay。")
                self._play_loaded_physics_replay()
            except Exception as exc:
                self._set_status(f"载入最近物理 replay 失败：{exc}", error=True)

        @self.physics_replay_slider.on_update
        def _(_) -> None:
            if self.suppress_events or self.physics_replay is None:
                return
            self.physics_replay_generation += 1
            self.physics_replay_running = False
            self.physics_replay_view_active = True
            self._show_physics_replay_frame(int(self.physics_replay_slider.value))

        @self.show_physics_reference.on_update
        def _(_) -> None:
            if self.suppress_events or generation != int(self.scene_generation):
                return
            if self.physics_replay_view_active and self.physics_replay is not None:
                self._show_physics_replay_frame(
                    int(self.physics_replay_slider.value)
                )
            else:
                self.reference_scene.set_robot_visible(False)

        @self.play_physics_replay_button.on_click
        def _(_) -> None:
            self._play_loaded_physics_replay()

        @self.pause_physics_replay_button.on_click
        def _(_) -> None:
            self.physics_replay_generation += 1
            self.physics_replay_running = False
            self._set_status("页面内物理回放已暂停。")

        @self.return_authoring_view_button.on_click
        def _(_) -> None:
            self._return_to_authoring_view()

        @self.save_button.on_click
        def _(_) -> None:
            try:
                self._commit_current_bound_gizmo_poses()
                path = save_authoring_draft(self.draft)
                self._set_status(f"草稿已保存：`{path}`")
            except Exception as exc:
                self._set_status(f"草稿保存失败：{exc}", error=True)

        @self.publish_button.on_click
        def _(_) -> None:
            try:
                self._commit_current_bound_gizmo_poses()
                result = publish_authoring_geometry(self.draft)
                self._set_status(
                    "几何已发布："
                    f"{len(result['binding_ids'])} 条 binding；模板状态仍为 "
                    f"`{result['template_status_preserved']}`。"
                )
            except Exception as exc:
                self._set_status(f"发布被拒绝：{exc}", error=True)

    @_locked_authoring_view
    def _activate_segment_in_page(self, index: int) -> None:
        self.playback_generation += 1
        self.playback_running = False
        segment = self.segments[int(index)]
        activate_authoring_segment(self.draft, str(segment["segment_id"]))
        self.preview_project = build_preview_project(self.draft)
        initialize_unset_targets_from_preview(self.draft, self.preview_project)
        self._refresh_segment_options(int(index))
        self._refresh_phase_options(0)
        self._refresh_all()
        self._set_status(
            f"已切换到第 {int(index) + 1} 段：{segment['name']}。"
        )

    def _refresh_segment_options(self, selected_index: int) -> None:
        self.suppress_events = True
        try:
            options = self._segment_options()
            self.segment_select.options = options
            self.segment_select.value = options[int(selected_index)]
            segment = self.segments[int(selected_index)]
            self.segment_name.value = str(segment["name"])
            self.segment_handoff.value = float(segment["handoff_duration_s"])
        finally:
            self.suppress_events = False

    def _insert_authoring_segment(self, segment_type: str) -> None:
        try:
            source_id = str(self._active_segment()["segment_id"])
            segment = add_authoring_segment(
                self.draft,
                segment_type,
                after_segment_id=source_id,
                default_full_dof=self.preview_project["robot"]["default_full_dof"],
            )
            index = self.segments.index(segment)
            self._activate_segment_in_page(index)
            self._invalidate_preview(
                f"已插入 {segment_type.upper()} 动作段", all_posture_priors=True
            )
        except Exception as exc:
            self._set_status(f"插入动作段失败：{exc}", error=True)

    def _move_authoring_segment(self, delta: int) -> None:
        try:
            segment_id = str(self._active_segment()["segment_id"])
            index = move_authoring_segment(self.draft, segment_id, int(delta))
            self._refresh_segment_options(index)
            self._invalidate_preview("动作段顺序已修改", all_posture_priors=True)
        except Exception as exc:
            self._set_status(f"移动动作段失败：{exc}", error=True)

    def _delete_authoring_segment(self) -> None:
        try:
            removed = delete_authoring_segment(
                self.draft, str(self._active_segment()["segment_id"])
            )
            index = self._selected_segment_index()
            self._activate_segment_in_page(index)
            self._invalidate_preview(
                f"已删除动作段 `{removed['name']}`", all_posture_priors=True
            )
        except Exception as exc:
            self._set_status(f"删除动作段失败：{exc}", error=True)

    def _blank_phase(self, name: str, phase_type: str) -> dict[str, Any]:
        source = self.phases[self._selected_phase_index()]
        phase = copy.deepcopy({
            **{key: value for key, value in source.items() if key != "targets"},
            "name": name,
            "phase_type": phase_type,
            "targets": {},
            "joint_posture_prior": {"enabled": False},
            "phase_start_posture_holds": [],
            "posture_reference_mode": (
                POSTURE_REFERENCE_CAPTURED
                if phase_type == "spatial_motion"
                else POSTURE_REFERENCE_INHERIT
            ),
        })
        if phase_type == "spatial_motion":
            for authored in phase["authoring_keypoints"].values():
                authored["active"] = True
            phase["hands"] = hands_for_phase("spatial_motion")
            if not phase["targets"]:
                phase["runtime_compensation"] = False
                phase["runtime_compensation_keypoints"] = []
        else:
            phase["authoring_keypoints"] = {}
            phase["runtime_compensation"] = False
            phase["runtime_compensation_keypoints"] = []
            phase["hands"] = hands_for_phase(phase_type, "right")
        return phase

    def _insert_phase(self, *, copy_source: bool) -> None:
        index = self._selected_phase_index()
        name = str(self.add_phase_name.value).strip()
        if not name:
            self._set_status("新 Phase 名称不能为空。", error=True)
            return
        if any(item["name"] == name for item in self.phases):
            if _is_automatic_phase_name(name):
                name = _next_available_phase_name(self.phases)
            else:
                self._set_status("自定义 Phase 名称不能重复。", error=True)
                return
        new_type = PHASE_TYPE_FROM_ZH[str(self.add_phase_type.value)]
        phase = (
            copy.deepcopy(self.phases[index])
            if copy_source
            else self._blank_phase(name, new_type)
        )
        phase["name"] = name
        if copy_source:
            for keypoint, target in phase["targets"].items():
                target["binding_id"] = ""
                target["display_name"] = f"{self.draft['template_id']} / {name} / {keypoint}"
            if phase.get("phase_type") == "spatial_motion":
                phase["hands"] = hands_for_phase("spatial_motion")
                if not phase["targets"]:
                    phase["runtime_compensation"] = False
                    phase["runtime_compensation_keypoints"] = []
        self.phases.insert(index + 1, phase)
        self._refresh_phase_options(index + 1)
        self.suppress_events = True
        try:
            self.add_phase_name.value = _next_available_phase_name(self.phases)
        finally:
            self.suppress_events = False
        self._invalidate_preview(f"已新增 Phase `{name}`")

    def _change_phase_type(self, phase_type: str) -> None:
        index = self._selected_phase_index()
        phase = self.phases[index]
        if phase["phase_type"] == phase_type:
            return
        phase["phase_type"] = phase_type
        phase["targets"] = {}
        phase["joint_posture_prior"] = {"enabled": False}
        phase["phase_start_posture_holds"] = []
        phase["runtime_compensation"] = False
        phase["runtime_compensation_keypoints"] = []
        phase["posture_reference_mode"] = (
            POSTURE_REFERENCE_CAPTURED
            if phase_type == "spatial_motion"
            else POSTURE_REFERENCE_INHERIT
        )
        if phase_type == "spatial_motion":
            phase["hands"] = hands_for_phase("spatial_motion")
            phase["authoring_keypoints"] = {}
            preview = build_preview_project(self.draft)
            initialize_unset_targets_from_preview(self.draft, preview)
        else:
            phase["authoring_keypoints"] = {}
            phase["hands"] = hands_for_phase(phase_type, "right")
        self.preview_project = build_preview_project(self.draft)
        self._invalidate_preview(
            f"当前 Phase 已改为{PHASE_TYPE_ZH[phase_type]}；身体/绑定契约已按类型重置",
            all_posture_priors=True,
        )
        self._refresh_phase_editor()

    @_locked_authoring_view
    def _reset_selected_keypoint_to_default_reference(self) -> None:
        index = self._selected_phase_index()
        phase = self.phases[index]
        if phase["phase_type"] != "spatial_motion":
            self._set_status("开手/闭手 Phase 没有可恢复的关键点 Target。", error=True)
            return
        keypoint = self._selected_keypoint()
        reset_keypoint_to_default_reference(
            self.draft,
            self.preview_project,
            self.model,
            self.data,
            index,
            keypoint,
        )
        self._sync_preview_keypoint_from_draft(index, keypoint)
        self._invalidate_preview(
            (
                f"{KEYPOINT_ZH[keypoint]}已取消笛卡尔 IK/物体绑定；"
                "该侧肩、肘、腕将在本 Phase 锁定其起始姿态"
                if keypoint in {"left_hand", "right_hand"}
                else f"{KEYPOINT_ZH[keypoint]}已恢复到机器人默认 FK，并取消物体绑定"
            )
        )
        self._refresh_phase_editor()

    @_locked_authoring_view
    def _reset_current_phase_to_default_posture(self) -> None:
        index = self._selected_phase_index()
        phase = self.phases[index]
        if phase["phase_type"] != "spatial_motion":
            self._set_status("开手/闭手 Phase 只能继承身体姿态。", error=True)
            return
        try:
            base_project = build_preview_project(self.draft)
            for keypoint in KEYPOINT_ORDER:
                reset_keypoint_to_default_reference(
                    self.draft,
                    base_project,
                    self.model,
                    self.data,
                    index,
                    keypoint,
                )
            phase["targets"] = {}
            phase["runtime_compensation"] = False
            phase["runtime_compensation_keypoints"] = []
            phase["posture_reference_mode"] = POSTURE_REFERENCE_DEFAULT
            phase["joint_posture_prior"] = {"enabled": False}
            phase["phase_start_posture_holds"] = []
            self.draft.pop("preview", None)
            materialized = materialize_default_posture_priors(self.draft)
            self.preview_project = materialized["project"]
            self.preview_project["solution"] = materialized["solution"]
            self._refresh_robot_from_preview()
            self._refresh_phase_editor()
            self._set_status(
                "当前 Phase 已设置为整机默认姿态恢复：保持 Phase 起点的落脚 XY 和 yaw，"
                "平滑校平 pelvis roll/pitch，并按真实脚底几何恢复共享默认关节姿态。"
            )
        except Exception as exc:
            self._set_status(f"恢复当前 Phase 默认姿态失败：{exc}", error=True)

    def _move_phase(self, delta: int) -> None:
        index = self._selected_phase_index()
        destination = index + int(delta)
        if destination < 0 or destination >= len(self.phases):
            return
        self.phases[index], self.phases[destination] = self.phases[destination], self.phases[index]
        self._refresh_phase_options(destination)
        self._invalidate_preview("Phase 顺序已修改", all_posture_priors=True)

    def _delete_phase(self) -> None:
        if len(self.phases) <= 1:
            self._set_status("至少保留一个 IK Phase。", error=True)
            return
        index = self._selected_phase_index()
        removed = self.phases.pop(index)
        self._refresh_phase_options(min(index, len(self.phases) - 1))
        self._invalidate_preview(f"已删除 Phase `{removed['name']}`")

    def _refresh_phase_options(self, selected_index: int) -> None:
        self.suppress_events = True
        try:
            options = self._phase_options()
            self.phase_select.options = options
            self.phase_select.value = options[selected_index]
        finally:
            self.suppress_events = False
        self._refresh_phase_editor()

    def _refresh_phase_editor(self) -> None:
        phase = self.phases[self._selected_phase_index()]
        target = self._selected_target()
        spatial = phase["phase_type"] == "spatial_motion"
        authored = (
            phase["authoring_keypoints"][self._selected_keypoint()]
            if spatial
            else None
        )
        ik_editing = self._ik_phase_editing_enabled()
        self.suppress_events = True
        try:
            self.phase_name.value = str(phase["name"])
            self.phase_type.value = PHASE_TYPE_ZH[phase["phase_type"]]
            self.phase_duration.value = float(phase["duration_s"])
            self.hand_scope.value = HAND_SCOPE_ZH[hand_scope_for_phase(phase)]
            self.runtime_compensation.value = (
                self._selected_keypoint()
                in phase.get("runtime_compensation_keypoints", [])
            )
            self.replan_attempts.value = int(phase["replan_attempts"])
            self.orientation_enabled.value = bool(
                authored and authored["orientation_enabled"]
            )
            self.binding_name.value = (
                str(target["display_name"])
                if target is not None
                else f"{self.draft['template_id']} / {phase['name']} / {self._selected_keypoint()}"
            )
            self.phase_select.disabled = not ik_editing
            self.phase_name.disabled = not ik_editing
            self.phase_type.disabled = not ik_editing
            self.phase_duration.disabled = not ik_editing
            self.hand_scope.disabled = not ik_editing or spatial
            self.keypoint_select.disabled = not ik_editing or not spatial
            self.orientation_enabled.disabled = not ik_editing or not spatial
            self.binding_name.disabled = (
                not ik_editing or not spatial or target is None
            )
            self.reset_target_button.disabled = not ik_editing or not spatial
            self.reset_phase_posture_button.disabled = not ik_editing or not spatial
            self.runtime_compensation.disabled = (
                not ik_editing
                or not spatial
                or self._selected_keypoint() not in phase["targets"]
            )
            self.replan_attempts.disabled = (
                not ik_editing
                or not spatial
                or not phase.get("runtime_compensation_keypoints", [])
            )
            self.current_phase_preview_button.disabled = not ik_editing or not spatial
            self.preview_button.disabled = not ik_editing
            self.add_phase_name.disabled = not ik_editing
            self.add_phase_type.disabled = not ik_editing
            self.add_phase_button.disabled = not ik_editing
            self.duplicate_phase_button.disabled = not ik_editing
            self.move_phase_up_button.disabled = not ik_editing
            self.move_phase_down_button.disabled = not ik_editing
            self.delete_phase_button.disabled = not ik_editing
            self.yaw_mode.disabled = not self._navigation_editing_enabled()
            sonic = self._active_segment()["segment_type"] == "sonic"
            self.reset_sonic_upper_button.disabled = not sonic
            segment_index = self._selected_segment_index()
            self.move_segment_up_button.disabled = segment_index <= 1
            self.move_segment_down_button.disabled = segment_index >= len(self.segments) - 1
            self.delete_segment_button.disabled = segment_index == 0
        finally:
            self.suppress_events = False
        if self._active_segment()["segment_type"] == "sonic":
            upper = self._active_segment()["upper_body_reference"]
            self.sonic_upper_summary.content = (
                f"当前段上身姿态：**{'已显式设置' if upper['enabled'] else '继承共享默认'}**。"
                "可直接旋转页面中的腰、肩、肘和手腕关节环；根与腿不会解锁。"
            )
        else:
            self.sonic_upper_summary.content = "当前是 IK 段；请在动作段时间线中选择 SONIC 段。"
        self._refresh_edit_mode_summary()
        if not spatial:
            action = "张开" if phase["phase_type"] == "open_hand" else "闭合"
            sides = [
                KEYPOINT_ZH[f"{side}_hand"]
                for side, mode in phase["hands"].items()
                if mode == ("open" if phase["phase_type"] == "open_hand" else "closed")
            ]
            self.phase_constraint_summary.content = (
                f"- **{PHASE_TYPE_ZH[phase['phase_type']]}**：{', '.join(sides)}{action}\n"
                "- 身体姿态严格继承前一 Phase（若为首段则继承操作初始姿态）\n"
                "- 无关键点绑定、无反馈重规划、无 joint posture prior、无需 IK"
            )
            self._refresh_keypoint_controls()
            return
        bound_names = [KEYPOINT_ZH[name] for name in KEYPOINT_ORDER if name in phase["targets"]]
        default_names = [
            KEYPOINT_ZH[name] for name in KEYPOINT_ORDER if name not in phase["targets"]
        ]
        held_names = [
            KEYPOINT_ZH[name]
            for name in phase.get("phase_start_posture_holds", [])
        ]
        compensated_names = [
            KEYPOINT_ZH[name]
            for name in phase.get("runtime_compensation_keypoints", [])
        ]
        prior = phase["joint_posture_prior"]
        default_recovery = (
            phase["posture_reference_mode"] == POSTURE_REFERENCE_DEFAULT
        )
        self.phase_constraint_summary.content = (
            f"- 已拖动并绑定物体：**{', '.join(bound_names) if bound_names else '无'}**\n"
            f"- 未拖动、仅作姿态参考：**{', '.join(default_names) if default_names else '无'}**\n"
            f"- 本 Phase 起始姿态锁定：**{', '.join(held_names) if held_names else '无'}**\n"
            f"- 明确启用 Rollout 补偿：**{', '.join(compensated_names) if compensated_names else '无'}**\n"
            f"- 姿态目标：**{'当前位置/朝向上的水平整机默认姿态' if default_recovery else '当前 Phase 作者态'}**\n"
            f"- 局部 joint 软先验：{'已记录' if prior.get('enabled', False) else '尚未求解记录'}"
        )
        self._refresh_keypoint_controls()

    def _refresh_target_frames(self) -> None:
        phase_index = self._selected_phase_index()
        visible_in_mode = bool(
            self._ik_phase_editing_enabled()
            and not self.physics_replay_view_active
        )
        for keypoint in KEYPOINT_ORDER:
            handle = self.target_frames[keypoint]
            target = self.phases[phase_index]["targets"].get(keypoint)
            handle.visible = visible_in_mode and target is not None
            if target is not None:
                world = resolve_target_world_pose(self.draft, phase_index, keypoint)
                handle.position = np.asarray(world.xyz, dtype=np.float64)
                handle.wxyz = np.asarray(world.quaternion_wxyz, dtype=np.float64)

    def _refresh_keypoint_controls(self) -> None:
        phase_index = self._selected_phase_index()
        spatial = bool(
            self.phases[phase_index]["phase_type"] == "spatial_motion"
            and self._ik_phase_editing_enabled()
            and not self.physics_replay_view_active
        )
        self.suppress_events = True
        try:
            for keypoint, control in self.keypoint_controls.items():
                if not spatial:
                    control.visible = False
                    continue
                world = resolve_authoring_keypoint_world_pose(
                    self.draft, phase_index, keypoint
                )
                control.position = np.asarray(world.xyz, dtype=np.float64)
                control.wxyz = np.asarray(world.quaternion_wxyz, dtype=np.float64)
                control.visible = True
        finally:
            self.suppress_events = False
        self._refresh_target_frames()

    def _refresh_edit_mode_summary(self) -> None:
        navigation = bool(
            self._navigation_editing_enabled()
            and not self.physics_replay_view_active
        )
        self.stance_control.visible = navigation
        if navigation:
            self.edit_mode_summary.content = (
                "**当前是 SONIC 段**：彩色大坐标轴编辑导航终点 XY/yaw；"
                "腰、肩、肘和手腕关节环同时编辑本段上身姿态。"
                "根与双腿继续由 SONIC 生成，IK Phase 控件隐藏。"
            )
        else:
            self.edit_mode_summary.content = (
                "**当前是 IK 段**：导航终点和 SONIC 上身关节环隐藏，"
                "六个控件编辑当前 Phase。切换动作段不会重置已标定内容。"
            )
        if getattr(self, "active_upper_body_joint", None) is None:
            self._refresh_sonic_upper_body_joint_controls()

    def _sync_stance_control(self) -> None:
        stance = resolve_stance_world_pose(self.draft)
        self.suppress_events = True
        try:
            self.stance_control.position = np.asarray(stance.xyz, dtype=np.float64)
            self.stance_control.wxyz = np.asarray(stance.quaternion_wxyz, dtype=np.float64)
            if hasattr(self, "yaw_mode"):
                self.yaw_mode.value = YAW_MODE_ZH[self.draft["navigation"]["yaw_mode"]]
        finally:
            self.suppress_events = False
        nav = self.draft["navigation"]
        self.stance_summary.content = (
            f"`T_object_to_interaction_root.xyz = {np.round(nav['root_object_relative_xyz'], 4).tolist()}`；"
            f" yaw mode `{nav['yaw_mode']}`，offset `{float(nav['yaw_offset_deg']):.2f}°`。"
        )

    @_locked_authoring_view
    def _invalidate_preview(self, message: str, *, all_posture_priors: bool = False) -> None:
        self.playback_generation += 1
        self.playback_running = False
        self.draft.pop("preview", None)
        self.preview_project.pop("solution", None)
        if all_posture_priors:
            for segment in self.segments:
                if segment["segment_type"] != "ik":
                    continue
                for phase in segment["phases"]:
                    phase["joint_posture_prior"] = {"enabled": False}
        elif hasattr(self, "phase_select"):
            self.phases[self._selected_phase_index()]["joint_posture_prior"] = {
                "enabled": False
            }
        self.preview_feedback.content = "预览已失效；请重新求解。"
        self._set_status(message)

    def _sync_preview_keypoint_from_draft(
        self, phase_index: int, keypoint: str
    ) -> None:
        """Keep the live authoring project aligned with the latest gizmo edit."""

        source = self.phases[int(phase_index)]
        if source["phase_type"] != "spatial_motion":
            return
        pose = self.preview_project["timeline"]["keyframes"][int(phase_index)][
            "poses"
        ][str(keypoint)]
        target = source["targets"].get(str(keypoint))
        world = resolve_authoring_keypoint_world_pose(
            self.draft, int(phase_index), str(keypoint)
        )
        pose.update(
            {
                "position": list(world.xyz),
                "quaternion_wxyz": list(world.quaternion_wxyz),
                "orientation_enabled": bool(
                    source["authoring_keypoints"][str(keypoint)][
                        "orientation_enabled"
                    ]
                ),
                "constrained": target is not None,
                "link_enabled": target is not None,
                "linked_object_name": (
                    str(self.draft["object_name"]) if target is not None else ""
                ),
            }
        )
        if target is not None:
            pose.update(
                {
                    "link_frame_kind": "object_rigid_frame",
                    "link_relative_position": list(
                        (
                            np.asarray(target["relative_position"], dtype=np.float64)
                            + np.asarray(
                                target["extra_offset_object_m"], dtype=np.float64
                            )
                        ).tolist()
                    ),
                    "link_relative_quaternion_wxyz": list(
                        normalize_wxyz(target["relative_quaternion_wxyz"])
                    ),
                }
            )
        else:
            pose.pop("link_frame_kind", None)
            pose.pop("link_relative_position", None)
            pose.pop("link_relative_quaternion_wxyz", None)

    def _apply_keypoint_gizmo_edit(
        self,
        keypoint: str,
        *,
        world_position: Any,
        world_quaternion_wxyz: Any,
    ) -> None:
        """Apply one live transform-control edit to draft and preview input."""

        phase_index = self._selected_phase_index()
        bind_manually_edited_keypoint_from_world_pose(
            self.draft,
            phase_index,
            str(keypoint),
            world_position=world_position,
            world_quaternion_wxyz=world_quaternion_wxyz,
        )
        self._sync_preview_keypoint_from_draft(phase_index, str(keypoint))
        if hasattr(self, "preview_feedback"):
            self._invalidate_preview(
                f"{KEYPOINT_ZH[str(keypoint)]}已拖动，并自动绑定到当前物体"
            )
        if hasattr(self, "phase_select"):
            self._refresh_phase_editor()

    def _commit_current_bound_gizmo_poses(self) -> None:
        """Commit the exact visible controls before save/publish/rollout.

        Viser can deliver a button click immediately after the final transform
        packet.  Re-reading the controls here prevents the redundant
        interaction-root authoring cache from getting one packet ahead of the
        object-relative runtime binding.  Only already-bound points are
        committed, so default posture-reference points remain unbound.
        """

        if (
            getattr(self, "physics_replay_view_active", False)
            or not self._ik_phase_editing_enabled()
        ):
            return
        phase_index = self._selected_phase_index()
        phase = self.phases[phase_index]
        if phase["phase_type"] != "spatial_motion":
            return
        for keypoint in tuple(phase["targets"]):
            control = self.keypoint_controls[str(keypoint)]
            update_authoring_keypoint_from_world_pose(
                self.draft,
                phase_index,
                str(keypoint),
                world_position=control.position,
                world_quaternion_wxyz=control.wxyz,
                activate=True,
            )

    def _run_preview(self, *, current_phase_only: bool) -> None:
        if self.physics_replay_view_active:
            self._return_to_authoring_view(announce=False)
        if not current_phase_only:
            self._start_full_sequence_playback()
            return
        try:
            if (
                current_phase_only
                and self.phases[self._selected_phase_index()]["phase_type"] != "spatial_motion"
            ):
                raise ValueError("开手/闭手 Phase 只继承身体，不执行 IK")
            if not any(
                any(item["active"] for item in phase["authoring_keypoints"].values())
                for phase in self.phases
            ):
                raise ValueError("尚未启用任何作者态 IK 关键点")
            project = build_preview_project(self.draft)
            all_keyframes = project["timeline"]["keyframes"]
            selected_index = self._selected_phase_index()
            if current_phase_only:
                project["timeline"]["keyframes"] = all_keyframes[: selected_index + 1]
            snapshot = copy.deepcopy(self.draft)
            scene_generation = self.scene_generation
            solution = solve_preview(project)
            if scene_generation != self.scene_generation or snapshot != self.draft:
                raise RuntimeError("The draft changed during IK. Please run preview again.")
            project["timeline"]["keyframes"] = all_keyframes
            project["solution"] = solution
            if current_phase_only:
                selected_record = solution["records"][selected_index]
                position_error = float(selected_record["position_error_m"])
                rotation_error = float(selected_record["rotation_error_deg"])
            else:
                position_error = float(solution["maximum_position_error_m"])
                rotation_error = float(solution["maximum_rotation_error_deg"])
            accepted = (
                position_error <= float(project["solver"]["position_gate_m"])
                and rotation_error <= float(project["solver"]["rotation_gate_deg"])
            )
            capture_indices = [selected_index]
            for phase_index in capture_indices:
                capture_phase_joint_posture_prior(
                    self.draft,
                    phase_index,
                    phase_start_full_dof=solution["phase_start_full_dof"][phase_index],
                    solved_full_dof=solution["solved_full_dof"][phase_index],
                )
            # The joint arrays stay only in the in-memory preview. The draft
            # persists the phase-start-relative delta as a soft IK nominal.
            self.draft["preview"] = {
                "accepted": bool(accepted),
                "maximum_position_error_m": position_error,
                "maximum_rotation_error_deg": rotation_error,
                "checked_unix_time": time.time(),
                "solution_persisted": False,
                "phase_scope": "current_prefix" if current_phase_only else "all",
                "joint_posture_prior_phases": capture_indices,
            }
            self.preview_project = project
            self._refresh_robot_from_preview()
            self.preview_feedback.content = (
                f"**{'通过' if accepted else '未通过'}**：最大位置误差 "
                f"{position_error * 1000.0:.1f} mm，最大旋转误差 {rotation_error:.1f}°。"
                "该解只在内存中显示，正式 rollout 不读取它。"
            )
            self._refresh_phase_editor()
            scope = "当前 IK Phase" if current_phase_only else "整条 IK Phase 序列"
            self._set_status(f"{scope}预览完成，局部 joint 软先验已更新。", error=not accepted)
        except Exception as exc:
            self.preview_feedback.content = f"**预览失败**：{exc}"
            self._set_status(f"IK 预览失败：{exc}", error=True)

    @_locked_authoring_view
    def _stop_phase_playback(self) -> None:
        # Do not join the solver: it owns private data and may finish later.
        # Cancellation and restoring the view must be atomic with frame writes.
        self.playback_generation += 1
        self.playback_running = False
        self._refresh_robot_from_preview()
        self._set_status("已停止 Phase 播放；已取消的求解结果不会覆盖当前画面。")

    @_locked_authoring_view
    def _start_full_sequence_playback(self) -> None:
        if self.playback_running:
            self._set_status("整套 Phase 流程正在播放。")
            return
        if not any(
            any(item["active"] for item in phase["authoring_keypoints"].values())
            for phase in self.phases
        ):
            self._set_status("尚未启用任何作者态 IK 关键点。", error=True)
            return
        self.playback_generation += 1
        generation = self.playback_generation
        self.playback_running = True
        draft_snapshot = copy.deepcopy(self.draft)
        capture_indices = [
            index for index, phase in enumerate(self.phases)
            if phase["phase_type"] == "spatial_motion"
        ]
        self._set_status(
            "正在求解所有关键点 Phase；随后按 50 Hz quintic/SLERP 平滑 reference 播放……"
        )

        def worker() -> None:
            try:
                project = build_preview_project(draft_snapshot)
                solution = solve_preview(project, timeline=True)
                position_error = float(solution["maximum_position_error_m"])
                rotation_error = float(solution["maximum_rotation_error_deg"])
                accepted = (
                    position_error <= float(project["solver"]["position_gate_m"])
                    and rotation_error <= float(project["solver"]["rotation_gate_deg"])
                )
                with self.lock:
                    if generation != self.playback_generation:
                        return
                    for phase_index in capture_indices:
                        capture_phase_joint_posture_prior(
                            self.draft,
                            phase_index,
                            phase_start_full_dof=solution["phase_start_full_dof"][phase_index],
                            solved_full_dof=solution["records"][phase_index]["full_dof"],
                        )
                    self.draft["preview"] = {
                        "accepted": bool(accepted),
                        "maximum_position_error_m": position_error,
                        "maximum_rotation_error_deg": rotation_error,
                        "checked_unix_time": time.time(),
                        "solution_persisted": False,
                        "phase_scope": "all_playback",
                        "joint_posture_prior_phases": capture_indices,
                        "reference_interpolation": "50hz_quintic_joint_root_position_plus_shortest_slerp",
                    }
                    self.preview_project = project
                    self.preview_feedback.content = (
                        f"**{'通过' if accepted else '未通过'}**：最大位置误差 "
                        f"{position_error * 1000.0:.1f} mm，最大旋转误差 "
                        f"{rotation_error:.1f}°。正在播放平滑预览。"
                    )
                self._play_full_sequence(project, solution, generation)
            except Exception as exc:
                with self.lock:
                    if generation == self.playback_generation:
                        self.preview_feedback.content = f"**整套流程播放失败**：{exc}"
                        self._set_status(f"整套流程播放失败：{exc}", error=True)
            finally:
                with self.lock:
                    if generation == self.playback_generation:
                        self.playback_running = False
                        self._refresh_robot_from_preview()
                        self._refresh_phase_editor()

        threading.Thread(target=worker, daemon=True).start()

    def _start_physics_preview(self) -> None:
        if self.physics_preview_running:
            self._set_status("碰撞物理预览已经在运行。", error=True)
            return
        if os.name != "posix" or shutil.which("bash") is None:
            self._set_status("[HS_PLATFORM] 物理预览需要 Linux 和 Bash。可保存草稿后在 Linux 上运行。", error=True)
            return
        planner = Path(os.environ.get("G1_SONIC_PLANNER_PATH", REPO_ROOT / "models/sonic/planner_sonic.onnx"))
        if not planner.is_file():
            self._set_status(f"[HS_PLANNER_MISSING] 缺少 SONIC 导航模型：`{planner}`", error=True)
            return
        try:
            self._commit_current_bound_gizmo_poses()
            draft_path = save_authoring_draft(self.draft)
        except Exception as exc:
            self._set_status(f"物理预览前保存草稿失败：{exc}", error=True)
            return
        stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        output_dir = (
            Path(os.environ.get("HUSCALE_PREVIEW_OUTPUT", REPO_ROOT / "logs_eval/interaction_binding_physics_preview"))
            / f"{self.draft['template_id']}_{stamp}"
        )
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts/run_g1_interaction_binding_physics_preview.py"),
            "--draft",
            str(draft_path),
            "--output-dir",
            str(output_dir),
        ]
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "launcher_command.json").write_text(
            json.dumps(
                {
                    "command": command,
                    "cwd": str(REPO_ROOT),
                    "draft": str(draft_path),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        self.physics_preview_running = True
        self.physics_preview_feedback.content = (
            "**正在运行**\n\n"
            f"{output_dir}\n\n"
            "物理预览使用当前配置的 OpenGL 后端。\n\n"
            "这是空载手闭合的 contact preview，不是 task success。"
        )
        self._set_status("碰撞物理预览已启动；IK reference 仍由正式 backend 逐 Phase 实时求解。")

        def worker() -> None:
            process: subprocess.Popen[str] | None = None
            try:
                process = subprocess.Popen(
                    command,
                    cwd=REPO_ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=True,
                )
                self.physics_preview_process = process
                timeout = int(os.environ.get("HUSCALE_PREVIEW_TIMEOUT_S", "300"))
                stdout, stderr, timed_out = bounded_output(process, max(1, timeout))
                if timed_out:
                    stderr += "\nPhysics preview timed out. Child process stopped.\n"
                (output_dir / "launcher_stdout.log").write_text(
                    stdout, encoding="utf-8"
                )
                (output_dir / "launcher_stderr.log").write_text(
                    stderr, encoding="utf-8"
                )
                payload: dict[str, Any] = {}
                if stdout.strip():
                    try:
                        payload = json.loads(stdout.strip().splitlines()[-1])
                    except json.JSONDecodeError:
                        payload = {}
                signal_name: str | None = None
                if process.returncode is not None and process.returncode < 0:
                    try:
                        signal_name = signal.Signals(-process.returncode).name
                    except ValueError:
                        signal_name = f"signal {-process.returncode}"
                (output_dir / "launcher_result.json").write_text(
                    json.dumps(
                        {
                            "returncode": process.returncode,
                            "timed_out": timed_out,
                            "signal": signal_name,
                            "payload": payload,
                            "stdout_log": str(output_dir / "launcher_stdout.log"),
                            "stderr_log": str(output_dir / "launcher_stderr.log"),
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                if process.returncode == 0 and not timed_out:
                    video = str(payload.get("video", output_dir / "rollout/actual_third_person_ego.mp4"))
                    log = str(payload.get("log", output_dir / "physics_preview.log"))
                    acceleration = payload.get("acceleration", {})
                    policy = payload.get("lowlevel_policy", {})
                    timing = payload.get("timing", {})
                    graphics = acceleration.get('render_provider') or {}
                    issues = acceleration.get('runtime_warnings') or []
                    total_s = timing.get("total_s")
                    acceleration_text = f"MuJoCo CPU | GL: {graphics.get('renderer', 'off')}"
                    if isinstance(total_s, (int, float)):
                        acceleration_text += f"；总耗时：{float(total_s):.1f} s"
                    policy_text = (
                        f"底层 ABI：{policy.get('abi', '未知')}\n\n"
                        f"Checkpoint：{_breakable_markdown(policy.get('checkpoint', '未知'))}"
                    )
                    replay = Path(
                        str(payload.get("rollout_dir", output_dir / "rollout"))
                    ) / "actual_replay.npz"
                    self._load_physics_replay(replay)
                    video_status = (f"视频：\n\n{_breakable_markdown(video)}" if Path(video).is_file()
                                    else "回放已保存，视频未导出。请检查日志中的 OpenGL 错误。")
                    if issues:
                        video_status += '\n\n' + '\n'.join(f"- `{item['code']}` {item['message']} {item['hint']}"
                                                               for item in issues)
                    self.physics_preview_feedback.content = (
                        "**物理预览完成（不计 task success）**\n\n"
                        f"{acceleration_text}\n\n"
                        f"{policy_text}\n\n"
                        f"{video_status}\n\n"
                        f"日志：\n\n{_breakable_markdown(log)}"
                    )
                    self._set_status("碰撞物理预览完成，已在当前页面载入 actual MuJoCo replay。")
                    self._play_loaded_physics_replay()
                else:
                    log_path = Path(
                        str(payload.get("log", output_dir / "physics_preview.log"))
                    )
                    replay = Path(
                        str(payload.get("rollout_dir", output_dir / "rollout"))
                    ) / "actual_replay.npz"
                    video = Path(
                        str(
                            payload.get(
                                "video",
                                output_dir / "rollout/actual_third_person_ego.mp4",
                            )
                        )
                    )
                    log_text = (
                        log_path.read_text(encoding="utf-8", errors="replace")
                        if log_path.is_file()
                        else ""
                    )
                    failure = ""
                    if isinstance(payload.get("failure"), dict):
                        failure = str(
                            payload["failure"].get("message")
                            or payload["failure"].get("code")
                            or payload["failure"]
                        )
                    elif log_text.strip():
                        failure = log_text.strip().splitlines()[-1]
                    elif stderr.strip():
                        failure = stderr.strip().splitlines()[-1]
                    elif signal_name is not None:
                        failure = f"子进程被 {signal_name} 终止"
                    else:
                        failure = f"子进程退出码 {process.returncode}"
                    diagnostic_source = log_text or stderr or stdout
                    diagnostic_lines = diagnostic_source.strip().splitlines()[-24:]
                    diagnostic_excerpt = "\n".join(diagnostic_lines)
                    replay_message = ""
                    replay_loaded = False
                    if replay.is_file():
                        try:
                            self._load_physics_replay(replay)
                            replay_loaded = True
                            replay_message = (
                                "\n\n**已载入失败前的物理 replay，可在页面中播放/逐帧查看。**"
                            )
                            if video.is_file():
                                replay_message += (
                                    "\n\n已有视频：\n\n"
                                    f"{_breakable_markdown(video)}"
                                )
                        except Exception as replay_exc:
                            replay_message = (
                                "\n\n存在 replay，但页面载入失败："
                                f"`{replay_exc}`"
                            )
                    self.physics_preview_feedback.content = (
                        f"**物理预览失败**：{failure}\n\n"
                        "错误输出末尾：\n\n"
                        f"```text\n{diagnostic_excerpt or '(无子进程错误输出)'}\n```"
                        f"{replay_message}\n\n"
                        "诊断：\n\n"
                        f"{_breakable_markdown(output_dir / 'launcher_result.json')}\n\n"
                        f"输出目录：\n\n{_breakable_markdown(output_dir)}"
                    )
                    if replay_loaded:
                        self._set_status(
                            f"物理进程未完整结束（exit={process.returncode}），"
                            "但已载入失败前 replay。",
                            error=True,
                        )
                        self._play_loaded_physics_replay()
                    else:
                        self._set_status(
                            f"碰撞物理预览失败（exit={process.returncode}）：{failure}",
                            error=True,
                        )
            except Exception as exc:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "launcher_exception.log").write_text(
                    f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
                )
                self.physics_preview_feedback.content = f"**物理预览启动失败**：`{exc}`"
                self._set_status(f"碰撞物理预览启动失败：{exc}", error=True)
            finally:
                if self.physics_preview_process is process:
                    self.physics_preview_process = None
                self.physics_preview_running = False

        threading.Thread(target=worker, daemon=True).start()

    def _latest_physics_replay_path(self) -> Path:
        root = Path(os.environ.get("HUSCALE_PREVIEW_OUTPUT", REPO_ROOT / "logs_eval/interaction_binding_physics_preview"))
        pattern = f"{self.draft['template_id']}_*/rollout/actual_replay.npz"
        candidates = [path for path in root.glob(pattern) if path.is_file()]
        if not candidates:
            raise FileNotFoundError(
                f"尚无 `{self.draft['template_id']}` 的物理 replay；请先启动碰撞物理预览"
            )
        return max(candidates, key=lambda path: path.stat().st_mtime).resolve()

    def _load_physics_replay(self, path: Path) -> None:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"物理 replay 不存在：{resolved}")
        with np.load(resolved, allow_pickle=True) as payload:
            qpos = np.asarray(payload["qpos"], dtype=np.float64).copy()
            sim_time = np.asarray(payload["sim_time"], dtype=np.float64).copy()
            stages = np.asarray(payload["stage"], dtype=str).copy()
            reference_qpos = (
                np.asarray(payload["reference_qpos"], dtype=np.float64).copy()
                if "reference_qpos" in payload.files
                else np.full_like(qpos, np.nan)
            )
        if qpos.ndim != 2 or qpos.shape[1] != int(self.model.nq):
            raise ValueError(
                f"Replay qpos shape {qpos.shape} 与当前页面模型 nq={self.model.nq} 不一致"
            )
        if len(qpos) < 1 or len(sim_time) != len(qpos) or len(stages) != len(qpos):
            raise ValueError("Replay 帧、时间或 stage 长度不一致")
        if reference_qpos.shape != qpos.shape:
            raise ValueError(
                "Replay reference_qpos shape "
                f"{reference_qpos.shape} 与 actual qpos shape {qpos.shape} 不一致"
            )
        self.physics_replay_generation += 1
        self.physics_replay_running = False
        self.physics_replay_view_active = True
        self.physics_replay = {
            "path": str(resolved),
            "qpos": qpos,
            "reference_qpos": reference_qpos,
            "sim_time": sim_time,
            "stages": stages,
        }
        self.suppress_events = True
        try:
            self.physics_replay_slider.max = len(qpos) - 1
            self.physics_replay_slider.value = 0
            self.physics_replay_slider.disabled = False
        finally:
            self.suppress_events = False
        self._show_physics_replay_frame(0)

    def _show_physics_replay_frame(
        self, frame_index: int, *, expected_generation: int | None = None
    ) -> None:
        with self.lock:
            replay = self.physics_replay
            if replay is None:
                self._set_status("尚未载入物理 replay。", error=True)
                return
            if not self.physics_replay_view_active:
                return
            if (
                expected_generation is not None
                and expected_generation != self.physics_replay_generation
            ):
                return
            qpos = replay["qpos"]
            index = int(np.clip(frame_index, 0, len(qpos) - 1))
            self.data.qpos[:] = qpos[index]
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self.scene.update_from_mjdata(self.data)
            reference_qpos = replay["reference_qpos"][index]
            show_reference = bool(self.show_physics_reference.value) and bool(
                np.all(np.isfinite(reference_qpos))
                and np.linalg.norm(reference_qpos[3:7]) > 1.0e-8
            )
            if show_reference:
                self.reference_data.qpos[:] = reference_qpos
                self.reference_data.qvel[:] = 0.0
                mujoco.mj_forward(self.model, self.reference_data)
                self.reference_scene.update_from_mjdata(self.reference_data)
            self.reference_scene.set_robot_visible(show_reference)
            self.stance_control.visible = False
            for control in self.keypoint_controls.values():
                control.visible = False
            for handle in self.target_frames.values():
                handle.visible = False
            self.suppress_events = True
            try:
                self.physics_replay_slider.value = index
            finally:
                self.suppress_events = False
            tracking_summary = "Ref：本帧无有效记录"
            if show_reference:
                root_xy_error = float(
                    np.linalg.norm(qpos[index, :2] - reference_qpos[:2])
                )
                root_z_error = float(qpos[index, 2] - reference_qpos[2])
                actual_tilt_deg = _root_tilt_deg(qpos[index])
                reference_tilt_deg = _root_tilt_deg(reference_qpos)
                tracking_summary = (
                    f"Root XY 误差：**{root_xy_error:.3f}m**  "
                    f"Root Z 误差：**{root_z_error:+.3f}m**  "
                    f"倾斜 actual/ref：**{actual_tilt_deg:.1f}° / "
                    f"{reference_tilt_deg:.1f}°**"
                )
            self.physics_replay_stage.content = (
                f"Replay：{_breakable_markdown(replay['path'])}  "
                f"帧：**{index + 1}/{len(qpos)}**  "
                f"仿真时间：**{float(replay['sim_time'][index]):.2f}s**  "
                f"Stage：`{replay['stages'][index]}`  "
                f"{tracking_summary}"
            )

    def _return_to_authoring_view(self, *, announce: bool = True) -> None:
        """Atomically stop replay and restore a fresh, editable authoring view."""

        with self.lock:
            self.physics_replay_generation += 1
            self.physics_replay_running = False
            self.physics_replay_view_active = False
            if hasattr(self, "reference_scene"):
                self.reference_scene.set_robot_visible(False)
            # Drop every replay qpos/articulation value and every old IK cache.
            # The next solve is rebuilt from the current draft targets.
            mujoco.mj_resetData(self.model, self.data)
            self.preview_project = build_preview_project(self.draft)
            self._refresh_robot_from_preview()
            self._refresh_phase_editor()
            self.physics_replay_stage.content = (
                "已返回当前标定 Phase；最近 replay 仍可重新播放。"
            )
        if announce:
            self._set_status("已返回当前标定 Phase 视图；六个关键点均可继续编辑。")

    def _play_loaded_physics_replay(self) -> None:
        replay = self.physics_replay
        if replay is None:
            self._set_status("尚未载入物理 replay；请先运行碰撞物理预览。", error=True)
            return
        if self.physics_replay_running:
            self._set_status("页面内物理回放正在播放。")
            return
        start = int(self.physics_replay_slider.value)
        if start >= len(replay["qpos"]) - 1:
            start = 0
        self.physics_replay_generation += 1
        generation = self.physics_replay_generation
        self.physics_replay_running = True
        self.physics_replay_view_active = True
        speed = {"0.5×": 0.5, "1×": 1.0, "2×": 2.0}[str(self.physics_replay_speed.value)]
        self._set_status("正在当前页面播放 actual MuJoCo replay。")

        def worker() -> None:
            try:
                index = start
                while (
                    generation == self.physics_replay_generation
                    and index < len(replay["qpos"])
                ):
                    self._show_physics_replay_frame(
                        index, expected_generation=generation
                    )
                    index += max(1, int(round(2.0 * speed)))
                    time.sleep(1.0 / 25.0)
            finally:
                if generation == self.physics_replay_generation:
                    self.physics_replay_running = False
                    self._set_status("页面内物理回放已结束；可拖动帧滑条逐帧查看。")

        threading.Thread(target=worker, daemon=True).start()

    def _play_full_sequence(
        self,
        project: dict[str, Any],
        solution: dict[str, Any],
        generation: int,
    ) -> None:
        full = np.asarray(solution["solved_full_dof"], dtype=np.float64)
        roots = np.asarray(solution["solved_root_positions"], dtype=np.float64)
        root_quaternions = np.asarray(
            solution["solved_root_quaternions_wxyz"], dtype=np.float64
        )
        phases = project["timeline"]["keyframes"]
        phase_ends = np.asarray([float(item["time_s"]) for item in phases])
        handoff = float(solution.get("initial_pose_handoff", {}).get("duration_s", 0.0))
        hand_endpoints = {
            side: _phase_hand_closure_endpoints(phases, side)
            for side in ("left", "right")
        }
        with self.lock:
            if generation != self.playback_generation:
                return
            hand_targets = {
                side: _g1_hand_preview_joint_targets(self.model, side)
                for side in ("left", "right")
            }
        playback_start = time.monotonic()
        frame_indices = list(range(0, len(full), 2))
        if frame_indices[-1] != len(full) - 1:
            frame_indices.append(len(full) - 1)
        for frame_index in frame_indices:
            if generation != self.playback_generation:
                return
            timestamp = frame_index / CONTROL_HZ
            remaining = playback_start + timestamp - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
            phase_time = max(0.0, timestamp - handoff)
            phase_index = int(
                np.clip(np.searchsorted(phase_ends, phase_time, side="left"), 0, len(phases) - 1)
            )
            phase = phases[phase_index]
            phase_end = float(phase["time_s"])
            phase_start = phase_end - float(phase["duration_s"])
            amount = float(
                quintic(
                    np.asarray(
                        [np.clip((phase_time - phase_start) / float(phase["duration_s"]), 0.0, 1.0)]
                    )
                )[0]
            )
            closures = {}
            for side, endpoints in hand_endpoints.items():
                start = 0.0 if phase_index == 0 else float(endpoints[phase_index - 1])
                closures[side] = start + amount * (float(endpoints[phase_index]) - start)
            with self.lock:
                # Stop/workspace change can happen while sleeping or waiting
                # for this lock. Never write one more stale native frame.
                if generation != self.playback_generation:
                    return
                self._apply_preview_frame(
                    root_position=roots[frame_index],
                    root_quaternion_wxyz=root_quaternions[frame_index],
                    full_dof=full[frame_index],
                    hand_targets=hand_targets,
                    hand_closures=closures,
                    object_frames=project["object_frames"],
                )
        if generation == self.playback_generation:
            self._set_status(
                f"整套 Phase 平滑预览完成：{len(full)} 帧，"
                f"{(len(full) - 1) / CONTROL_HZ:.2f} 秒。正式 rollout 仍逐 Phase 实时求解。"
            )

    @_locked_authoring_view
    def _apply_preview_frame(
        self,
        *,
        root_position: Any,
        root_quaternion_wxyz: Any,
        full_dof: Any,
        hand_targets: dict[str, dict[int, tuple[float, float]]],
        hand_closures: dict[str, float],
        object_frames: list[dict[str, Any]],
    ) -> None:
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
        apply_object_frame_poses_to_mujoco(self.model, self.data, object_frames)
        mujoco.mj_forward(self.model, self.data)
        self.scene.update_from_mjdata(self.data)

    @_locked_authoring_view
    def _refresh_unsolved_stance_preview(self) -> None:
        """Move the authoring robot with the stance gizmo without running IK."""

        stance = resolve_stance_world_pose(self.draft)
        self.preview_project["robot"]["interaction_start"] = {
            "position": list(stance.xyz),
            "yaw_rad": stance.yaw_rad,
        }
        self.preview_project.pop("solution", None)
        for phase_index, (source, phase) in enumerate(
            zip(self.phases, self.preview_project["timeline"]["keyframes"])
        ):
            if source["phase_type"] != "spatial_motion":
                continue
            for keypoint in KEYPOINT_ORDER:
                authored = source["authoring_keypoints"][keypoint]
                pose = phase["poses"][keypoint]
                explicitly_bound = keypoint in source["targets"]
                pose["constrained"] = explicitly_bound
                pose["link_enabled"] = explicitly_bound
                if explicitly_bound:
                    world = resolve_authoring_keypoint_world_pose(
                        self.draft, phase_index, keypoint
                    )
                    pose["position"] = list(world.xyz)
                    pose["quaternion_wxyz"] = list(world.quaternion_wxyz)
                    pose["orientation_enabled"] = bool(
                        authored["orientation_enabled"]
                    )
        synchronize_unconstrained_keypoint_poses(
            self.preview_project,
            model=self.model,
            data=self.data,
        )
        for phase_index, phase in enumerate(
            self.preview_project["timeline"]["keyframes"]
        ):
            if phase["phase_type"] in {"open_hand", "close_hand"}:
                inherit_hand_only_phase_body_endpoint(
                    self.preview_project,
                    phase_index,
                    model=self.model,
                    data=self.data,
                )
        self._refresh_robot_from_preview()
        if hasattr(self, "phase_select"):
            self._refresh_keypoint_controls()

    @_locked_authoring_view
    def _refresh_robot_from_preview(self) -> None:
        # Authoring is a fresh kinematic view. In particular, do not retain an
        # articulated drawer/door state from a physical replay.
        mujoco.mj_resetData(self.model, self.data)
        index = self._selected_phase_index()
        sonic_editing = self._active_segment()["segment_type"] == "sonic"
        solution = self.preview_project.get("solution", {})
        if sonic_editing:
            stance = resolve_stance_world_pose(self.draft)
            root_position = np.asarray(stance.xyz, dtype=np.float64)
            root_quaternion = np.asarray(
                stance.quaternion_wxyz, dtype=np.float64
            )
            full_dof = self._sonic_upper_body_full_dof()
        elif bool(solution.get("sampled_at_50hz", False)):
            handoff = float(
                solution.get("initial_pose_handoff", {}).get("duration_s", 0.0)
            )
            phase = self.preview_project["timeline"]["keyframes"][index]
            frame_index = int(round((handoff + float(phase["time_s"])) * CONTROL_HZ))
            full_array = np.asarray(solution["solved_full_dof"], dtype=np.float64)
            root_array = np.asarray(solution["solved_root_positions"], dtype=np.float64)
            quaternion_array = np.asarray(
                solution["solved_root_quaternions_wxyz"], dtype=np.float64
            )
            frame_index = min(frame_index, len(full_array) - 1)
            root_position = root_array[frame_index]
            root_quaternion = quaternion_array[frame_index]
            full_dof = full_array[frame_index]
        else:
            root_position, root_quaternion, full_dof = keyframe_reference_state(
                self.preview_project, index
            )
        apply_reference(
            self.model,
            self.data,
            root_position=root_position,
            root_quaternion_wxyz=root_quaternion,
            full_dof=full_dof,
        )
        hand_endpoints = {
            side: _phase_hand_closure_endpoints(
                self.preview_project["timeline"]["keyframes"], side
            )
            for side in ("left", "right")
        }
        for side in ("left", "right"):
            closure = (
                0.0
                if sonic_editing
                else float(hand_endpoints[side][index])
            )
            for address, (opened, closed) in _g1_hand_preview_joint_targets(
                self.model, side
            ).items():
                self.data.qpos[address] = opened + closure * (closed - opened)
        apply_object_frame_poses_to_mujoco(
            self.model, self.data, self.preview_project["object_frames"]
        )
        mujoco.mj_forward(self.model, self.data)
        self.scene.update_from_mjdata(self.data)
        if self.active_upper_body_joint is None:
            self._refresh_sonic_upper_body_joint_controls()

    def _refresh_all(self) -> None:
        if hasattr(self, "segment_select"):
            self._refresh_segment_options(self._selected_segment_index())
        self._sync_stance_control()
        self._refresh_robot_from_preview()
        self._refresh_phase_editor()

    def _install_camera(self) -> None:
        configured: set[int] = set()

        def configure(client: viser.ClientHandle) -> None:
            if int(client.client_id) in configured:
                return
            configured.add(int(client.client_id))
            object_position = np.asarray(self.draft["object_pose"]["xyz"], dtype=np.float64)
            client.camera.position = object_position + np.array([-2.2, -2.2, 1.5])
            client.camera.look_at = object_position + np.array([0.0, 0.0, 0.4])
            client.camera.up_direction = np.array([0.0, 0.0, 1.0])

        @self.server.on_client_connect
        def _(client: viser.ClientHandle) -> None:
            configure(client)

        for client in self.server.get_clients().values():
            configure(client)

    def _center_existing_cameras(self) -> None:
        object_position = np.asarray(
            self.draft["object_pose"]["xyz"], dtype=np.float64
        )
        for client in self.server.get_clients().values():
            client.camera.position = object_position + np.array([-2.2, -2.2, 1.5])
            client.camera.look_at = object_position + np.array([0.0, 0.0, 0.4])
            client.camera.up_direction = np.array([0.0, 0.0, 1.0])

    def _set_status(self, message: str, *, error: bool = False) -> None:
        self.status.content = (
            ("### 错误\n" if error else "### 状态\n")
            + _breakable_markdown(message)
        )
        print(message, flush=True)


def main() -> int:
    args = _parser().parse_args()
    workspaces = load_interaction_binding_workspaces(
        args.workspace_catalog, repo_root=REPO_ROOT
    )
    draft = load_or_create_authoring(args, workspaces)
    current = next((item for item in workspaces if item.matches_draft(draft)), None)
    if current is None:
        current = workspace_from_draft(draft)
        workspaces = (*workspaces, current)
    app = InteractionBindingAuthorServer(
        draft,
        workspaces=workspaces,
        current_workspace_id=current.workspace_id,
        host=args.host,
        port=args.port,
    )
    scene = SceneInstance.from_path(draft["scene_instance_path"])
    print(
        f"G1 interaction binding authoring page: {draft['project_path']}\n"
        f"Object: {draft['object_name']} ({draft['object_category']})\n"
        f"Template: {draft['template_id']}\n"
        f"Scene instance: {scene.scene_instance_id}\n"
        f"Open http://127.0.0.1:{args.port} locally, or forward the same port over SSH.",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        save_authoring_draft(app.draft)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
