"""MotionLib export and runtime correction contracts for interactive G1 IK."""


from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterable
import xml.etree.ElementTree as ET

import joblib
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoidverse.deploy_gripper.phase_hand_state import phase_hand_commands

from scripts.g1_motion_layout import (  # noqa: E402
    POLICY_DOF_NAMES,
    VLA_PICKER_DOF_INDEX,
    VLA_PICKER_DOF_NAMES,
    WRIST_DOF_NAMES,
    _build_pose_aa,
    _split_full_dof,
)
from scripts.retarget_npz_to_motionlib_pkl import (  # noqa: E402
    find_foot_geom_ids,
    geom_world_bottom_z,
)

from scripts.g1_interactive_ik_project import *  # noqa: F401,F403

from scripts.g1_interactive_ik_scene_assets import *  # noqa: F401,F403

from scripts.g1_interactive_ik_solver import *  # noqa: F401,F403

def export_manipulation_motion(project: dict[str, Any]) -> dict[str, Any]:
    solution = solve_project_spatial_timeline(project)
    position_gate = float(project["solver"]["position_gate_m"])
    rotation_gate = float(project["solver"]["rotation_gate_deg"])
    if (
        float(solution["maximum_position_error_m"]) > position_gate
        or float(solution["maximum_rotation_error_deg"]) > rotation_gate
    ):
        raise ValueError(
            "IK solution is outside the export gate: "
            f"position={float(solution['maximum_position_error_m']) * 1000.0:.1f} mm "
            f"(gate {position_gate * 1000.0:.1f} mm), "
            f"rotation={float(solution['maximum_rotation_error_deg']):.1f} deg "
            f"(gate {rotation_gate:.1f} deg)"
        )
    output_dir = Path(project["outputs"]["directory"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    motion_path = output_dir / "interactive_manipulation_motion.pkl"
    manifest_path = output_dir / "interactive_manipulation_manifest.json"
    keyframes = project["timeline"]["keyframes"]
    runtime_phases = phase_runtime_contract(project)
    solved = np.asarray(project["solution"]["solved_full_dof"], dtype=np.float64)
    solved_root_positions = np.asarray(project["solution"]["solved_root_positions"], dtype=np.float64)
    solved_root_quaternions = np.asarray(
        project["solution"]["solved_root_quaternions_wxyz"], dtype=np.float64
    )
    full = solved
    root_wxyz_all = solved_root_quaternions
    hand_events = [
        {
            "frame": int(
                round(
                    (
                        operation_initial_pose_handoff_duration_s(project)
                        + float(item["time_s"])
                        - float(item["duration_s"])
                    )
                    * CONTROL_HZ
                )
            ),
            "time_s": (
                operation_initial_pose_handoff_duration_s(project)
                + float(item["time_s"])
                - float(item["duration_s"])
            ),
            "left": phase_hand_commands(item)["left"],
            "right": phase_hand_commands(item)["right"],
            "duration_s": float(item["duration_s"]),
            "phase_type": str(item["phase_type"]),
        }
        for item in keyframes
    ]
    phase_events = runtime_phases
    policy, wrists = _split_full_dof(full)
    root = solved_root_positions.astype(np.float32)
    root_quat = root_wxyz_all[:, [1, 2, 3, 0]].astype(np.float32)
    pose_aa = _build_pose_aa(
        root_quat,
        policy,
        Path(project["scene"]["mjcf_path"]),
    ).astype(np.float32)
    motion = {
        "pose_aa": pose_aa,
        "root_trans_offset": root,
        "root_rot": root_quat,
        "dof": policy.astype(np.float32),
        "fps": CONTROL_HZ,
        "contact_mask": np.ones((len(full), 2), dtype=np.float32),
        "extra_dof_names": list(WRIST_DOF_NAMES),
        "extra_dof": wrists.astype(np.float32),
        "interactive_ik": {
            "schema": SCHEMA,
            "project_path": str(project["project_path"]),
            "keypoint_order": list(KEYPOINT_ORDER),
            "reference_owner": "complete_sparse_keypoint_ik_reference",
            "direct_joint_offset_used": False,
            "hand_schedule": hand_events,
            "phase_schedule": phase_events,
            "runtime_object_linking": True,
            "runtime_compensation_contract": (
                "G1_TASK_MOTION_STANDARD.md section 3"
            ),
            "planning_freezes_simulation_time": True,
            "initial_pose_handoff": copy.deepcopy(
                project["solution"]["initial_pose_handoff"]
            ),
        },
    }
    joblib.dump({"constrained_motion": motion}, motion_path, compress=3)
    foot_ground_validation = validate_motionlib_foot_ground_clearance(
        motion_path,
        mjcf_path=project["scene"]["mjcf_path"],
        ground_clearance_m=0.0,
        penetration_tolerance_m=float(
            project["solver"].get(
                "foot_ground_penetration_tolerance_m", 0.0005
            )
        ),
    )
    if foot_ground_validation["passed"] is not True:
        motion_path.unlink(missing_ok=True)
        raise ValueError(
            "IK MotionLib foot-ground validation failed: "
            f"{foot_ground_validation}"
        )
    manifest = {
        "schema": "g1_interactive_ik_export_v1",
        "motion_file": str(motion_path),
        "frames": len(full),
        "fps": CONTROL_HZ,
        "duration_s": (len(full) - 1) / CONTROL_HZ,
        "hand_schedule": hand_events,
        "phase_schedule": phase_events,
        "initial_pose_handoff": copy.deepcopy(
            project["solution"]["initial_pose_handoff"]
        ),
        "runtime_object_linking": True,
        "runtime_compensation_contract": (
            "G1_TASK_MOTION_STANDARD.md section 3"
        ),
        "solution": project["solution"],
        "project_path": str(project["project_path"]),
        "simulation_time_advanced_during_planning": False,
        "foot_ground_validation": foot_ground_validation,
        "root_or_lower_body_physical_write_used": False,
        "direct_joint_offset_used": False,
    }
    manifest_path.write_text(
        json.dumps(_jsonable(manifest), indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def build_phase_keypoint_plan(project: dict[str, Any]) -> dict[str, Any]:
    """Serialize phase-end Cartesian goals without baking a rollout motion.

    Unbound targets are authoritative in the MuJoCo world frame. Bound targets
    are authoritative only as ``T_asset_base_keypoint`` and must be resolved
    from the live top-level asset pose whenever that phase is planned. A
    drawer/door/handle child pose is never a runtime compensation base.
    """

    ensure_phase_schema(project)
    phases = []
    for phase_index, phase in enumerate(project["timeline"]["keyframes"]):
        editable = phase_allows_body_pose_editing(phase)
        keypoints: dict[str, Any] = {}
        for keypoint in KEYPOINT_ORDER:
            pose = phase["poses"][keypoint]
            active = editable and bool(pose.get("constrained", False))
            record: dict[str, Any] = {
                "active": active,
                "orientation_enabled": bool(
                    pose.get("orientation_enabled", False)
                ),
            }
            if active and bool(pose.get("link_enabled", False)):
                record.update(
                    {
                        "representation": "object_relative",
                        "object_name": str(pose["linked_object_name"]),
                        "interaction_object_name": str(
                            pose.get(
                                "interaction_object_name",
                                pose["linked_object_name"],
                            )
                        ),
                        "binding_frame_kind": str(
                            pose.get(
                                "link_frame_kind",
                                ASSET_BASE_LINK_FRAME_KIND,
                            )
                        ),
                        "binding_base_mjcf_body_name": pose.get(
                            "binding_base_mjcf_body_name"
                        ),
                        "object_category": str(
                            pose.get(
                                "object_category",
                                canonical_object_category(
                                    object_frame_by_name(
                                        project, str(pose["linked_object_name"])
                                    )
                                ),
                            )
                        ),
                        "global_binding_id": str(
                            pose.get("global_binding_id", "")
                        ),
                        "relative_position": copy.deepcopy(
                            pose["link_relative_position"]
                        ),
                        "relative_quaternion_wxyz": copy.deepcopy(
                            pose["link_relative_quaternion_wxyz"]
                        ),
                    }
                )
            elif active:
                record.update(
                    {
                        "representation": "world_absolute",
                        "position_world": copy.deepcopy(pose["position"]),
                        "quaternion_world_wxyz": copy.deepcopy(
                            pose["quaternion_wxyz"]
                        ),
                    }
                )
            else:
                record["representation"] = "unconstrained"
            keypoints[keypoint] = record
        phases.append(
            {
                "index": phase_index,
                "name": str(phase["label"]),
                "phase_type": str(phase["phase_type"]),
                "duration_s": float(phase["duration_s"]),
                "hands": phase_hand_commands(phase),
                "keypoints": keypoints,
                "runtime_compensation": copy.deepcopy(
                    phase["runtime_compensation"]
                ),
                "phase_start_posture_holds": validate_phase_start_posture_holds(
                    phase.get("phase_start_posture_holds"),
                    context=(
                        f"timeline.keyframes[{phase_index}]."
                        "phase_start_posture_holds"
                    ),
                ),
                **({"body_heading_reference": phase["body_heading_reference"]}
                   if phase.get("body_heading_reference") is not None else {}),
                **(
                    {
                        "default_pose_recovery_mode": phase[
                            "default_pose_recovery_mode"
                        ]
                    }
                    if phase.get("default_pose_recovery_mode")
                    else {}
                ),
                **(
                    {"joint_posture_prior": copy.deepcopy(phase["joint_posture_prior"])}
                    if "joint_posture_prior" in phase
                    else {}
                ),
            }
        )

    robot = project["robot"]
    return {
        "schema": "g1_interactive_phase_keypoints_v2",
        "artifact_role": "authoring_targets_only",
        "contains_rollout_joint_reference": False,
        "preview_solution_is_runtime_input": False,
        "project_schema": str(project["schema"]),
        "project_path": str(project["project_path"]),
        "world_frame": "mujoco_scene_world_z_up",
        "quaternion_convention": "wxyz",
        "keypoint_order": list(KEYPOINT_ORDER),
        "robot": {
            "interaction_start": copy.deepcopy(robot["interaction_start"]),
            "auto_route_default_pose_path": str(
                robot["auto_route_default_pose_path"]
            ),
            "auto_route_default_full_dof": copy.deepcopy(
                robot["auto_route_default_full_dof"]
            ),
            "operation_initial_full_dof": copy.deepcopy(
                robot["default_full_dof"]
            ),
            "operation_initial_pose_edited": bool(
                robot["operation_initial_pose_edited"]
            ),
            "handoff_duration_s": operation_initial_pose_handoff_duration_s(
                project
            ),
        },
        "objects_at_authoring_time": copy.deepcopy(project["object_frames"]),
        "phases": phases,
        "runtime_execution_contract": {
            "planning_freezes_simulation_time": True,
            "planning_mode": "just_in_time_one_phase_at_a_time",
            "preview_joint_results_must_be_ignored": True,
            "project_solution_cache_must_be_ignored": True,
            "execution_order": (
                "navigation_terminal_to_operation_default_then_phase_by_phase"
            ),
            "phase_target_semantics": "phase_end_cartesian_pose",
            "phase_seed_source": "previous_phase_current_reference_endpoint",
            "reference_switch_start": "current_tracked_reference_endpoint",
            "position_and_joint_interpolation": "quintic_smootherstep_c2",
            "quaternion_interpolation": "slerp_with_quintic_time_parameter",
            "hand_reference_interpolation": "quintic_smootherstep_c2",
            "reference_seam_failure_policy": "reject_active_motion_switch",
            "plan_next_phase_only_after_previous_phase_execution": True,
            "bound_target_resolution": (
                "live_asset_base_pose_times_immutable_base_relative_pose"
            ),
            "binding_frame_kind": ASSET_BASE_LINK_FRAME_KIND,
            "compensation_error": (
                "immutable_preset_target_minus_actual_same_name_keypoint"
            ),
            "compensated_target_role": "temporary_next_ik_target_only",
            "correction_scope": (
                "same_keypoint_current_and_all_remaining_phases_only"
            ),
            "correction_measurement": "single_sample_at_phase_terminal",
            "correction_update_rule": (
                "current_cumulative_offset_plus_gain_times_immutable_preset_error"
            ),
            # Only the Cartesian target offset accumulates.  Every error sample
            # remains anchored to the immutable preset reconstructed from the
            # live top-level asset base, never to a compensated target.
            "correction_accumulation": True,
            "correction_error_accumulation": False,
            "correction_target_offset_accumulation": True,
            "compensation_stop_rule": "bounded_replan_on_physical_phase_failure",
            "compensation_trigger": "independent_physical_phase_failure_only",
            "compensation_error_role": "next_ik_target_and_diagnostic_only",
            "compensation_has_position_or_rotation_gate": False,
            "correction_storage": "current_cumulative_offset_per_keypoint",
            "clear_corrections_before_sonic_reference": True,
            "downstream_replan": (
                "invalidate_corrected_phase_and_all_remaining_references_then_"
                "replan_in_order_from_updated_previous_reference_endpoint"
            ),
            "correction_domain": "cartesian_keypoint_target",
            "direct_joint_offset_used": False,
            "physical_state_write_used": False,
        },
    }


def export_phase_keypoint_plan(project: dict[str, Any]) -> dict[str, Any]:
    """Write the authoring artifact consumed by the sequential rollout planner."""

    plan = build_phase_keypoint_plan(project)
    output_dir = Path(project["outputs"]["directory"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "interactive_phase_keypoints.json"
    output_path.write_text(
        json.dumps(_jsonable(plan), indent=2) + "\n", encoding="utf-8"
    )
    return {
        "schema": plan["schema"],
        "keypoint_plan_file": str(output_path),
        "phase_count": len(plan["phases"]),
        "project_path": str(project["project_path"]),
        "simulation_time_advanced_during_export": False,
    }


def build_task_segment_plan(project: dict[str, Any]) -> dict[str, Any]:
    """Serialize the complete authored IK/SONIC task timeline."""

    ensure_task_segment_schema(project)
    sync_active_task_segment(project)
    if project["task_timeline"]["segments"] and str(
        project["task_timeline"]["segments"][0]["segment_type"]
    ) != "sonic":
        raise ValueError("任务时间线的第一段必须是 SONIC 导航段")
    exported_segments: list[dict[str, Any]] = []
    for index, segment in enumerate(project["task_timeline"]["segments"]):
        segment_type = str(segment["segment_type"])
        if segment_type == "ik":
            view = copy.deepcopy(project)
            view["timeline"] = copy.deepcopy(segment["timeline"])
            view["robot"]["interaction_start"] = copy.deepcopy(
                segment["interaction_start"]
            )
            view["selected_interaction_frame"] = str(
                segment["selected_interaction_frame"]
            )
            view["grasp_match"] = copy.deepcopy(segment["grasp_match"])
            view.pop("solution", None)
            ik_plan = build_phase_keypoint_plan(view)
            exported_segments.append(
                {
                    "index": index,
                    "segment_id": str(segment["segment_id"]),
                    "segment_type": "ik",
                    "name": str(segment["name"]),
                    "reference_ownership": "manipulation_ik",
                    "handoff_duration_s": float(
                        segment.get(
                            "handoff_duration_s",
                            DEFAULT_SEGMENT_HANDOFF_DURATION_S,
                        )
                    ),
                    "ik_plan": ik_plan,
                }
            )
        elif segment_type == "sonic":
            navigation = copy.deepcopy(segment["navigation"])
            navigation.pop("human_confirmed", None)
            navigation.pop("start_pose_edited", None)
            navigation.pop("handoff_duration_s", None)
            navigation["start_pose_source"] = (
                "authored_task_initial_root_pose"
                if index == 0
                else "previous_segment_terminal_reference"
            )
            if index == 0:
                start_position = np.asarray(
                    navigation.get("start_root_position"), dtype=np.float64
                ).reshape(3)
                start_yaw = float(navigation["start_facing_yaw_rad"])
                if not np.all(np.isfinite(start_position)) or not math.isfinite(
                    start_yaw
                ):
                    raise ValueError("首段 SONIC 起点位置或朝向包含非有限值")
                navigation["start_root_position"] = start_position.tolist()
                navigation["start_facing_yaw_rad"] = start_yaw
            goal_position = np.asarray(
                navigation["goal_root_position"], dtype=np.float64
            ).reshape(3)
            goal_yaw = float(navigation["goal_facing_yaw_rad"])
            speed = float(navigation["nominal_speed_m_s"])
            if not np.all(np.isfinite(goal_position)) or not math.isfinite(
                goal_yaw
            ):
                raise ValueError(
                    f"SONIC segment {segment['name']!r} 的终点位置或朝向包含非有限值"
                )
            if not math.isfinite(speed) or not 0.10 <= speed <= 0.45:
                raise ValueError(
                    f"SONIC segment {segment['name']!r} 的速度 {speed!r} 超出 0.10–0.45 m/s"
                )
            navigation["goal_root_position"] = goal_position.tolist()
            navigation["goal_facing_yaw_rad"] = goal_yaw
            navigation["nominal_speed_m_s"] = speed
            exported_segments.append(
                {
                    "index": index,
                    "segment_id": str(segment["segment_id"]),
                    "segment_type": "sonic",
                    "name": str(segment["name"]),
                    "reference_ownership": "sonic_navigation",
                    "handoff_duration_s": float(
                        segment.get(
                            "handoff_duration_s",
                            DEFAULT_SEGMENT_HANDOFF_DURATION_S,
                        )
                    ),
                    "navigation": navigation,
                }
            )
        else:
            raise ValueError(f"Unsupported task segment type: {segment_type}")

    transitions: list[dict[str, Any]] = []
    for index in range(1, len(exported_segments)):
        source = exported_segments[index - 1]
        target = exported_segments[index]
        duration_s = float(target["handoff_duration_s"])
        if not 0.8 <= duration_s <= 1.5:
            raise ValueError(
                f"任务段 {target['name']!r} 的平滑交接时间 {duration_s:.3f}s "
                "超出公共规范允许的 0.8–1.5s"
            )
        frame_count = int(round(duration_s * CONTROL_HZ))
        transitions.append(
            {
                "transition_index": index - 1,
                "from_segment_id": str(source["segment_id"]),
                "from_segment_type": str(source["segment_type"]),
                "to_segment_id": str(target["segment_id"]),
                "to_segment_type": str(target["segment_type"]),
                "reference_owner_change": (
                    f"{source['reference_ownership']}"
                    f"_to_{target['reference_ownership']}"
                ),
                "source_endpoint": (
                    "current_tracked_reference_endpoint_after_source_settle"
                ),
                "target_start": "destination_segment_reference_start",
                "duration_s": duration_s,
                "fps": CONTROL_HZ,
                "frame_count": frame_count,
                "interpolation": {
                    "root_position": "quintic_smootherstep",
                    "root_quaternion_wxyz": "shortest_path_slerp",
                    "joint_q_29dof": "quintic_smootherstep",
                    "gripper_target": (
                        "preserve_source_then_follow_destination_event_schedule"
                    ),
                    "shared_time_parameter": True,
                    "zero_endpoint_velocity": True,
                    "zero_endpoint_acceleration": True,
                },
                "seam_validation": {
                    "new_motion_frame0_equals_active_reference_last_frame": True,
                    "source_endpoint_kept_once": True,
                    "destination_endpoint_kept_once": True,
                    "strictly_continuous_timestamps": True,
                    "quaternions_normalized_after_slerp": True,
                    "fail_closed_before_reference_activation": True,
                },
                "planning_freezes_simulation_time": True,
                "clear_ik_corrections_before_target": bool(
                    source["segment_type"] == "ik"
                    and target["segment_type"] == "sonic"
                ),
            }
        )

    return {
        "schema": "g1_interactive_task_segments_v1",
        "artifact_role": "task_level_authoring_targets_only",
        **({"physical_success_contract": copy.deepcopy(project["physical_success_contract"])}
           if isinstance(project.get("physical_success_contract"), dict) else {}),
        "project_schema": str(project["schema"]),
        "project_path": str(project["project_path"]),
        "execution_context": {
            "task_id": str(
                project.get("task_profile", {}).get("profile_id", "custom")
            ),
            "scene_mjcf_path": str(
                Path(project["scene"]["mjcf_path"]).expanduser().resolve()
            ),
            "scene_metadata_path": (
                None
                if project["scene"].get("metadata_path") in {None, ""}
                else str(
                    Path(project["scene"]["metadata_path"])
                    .expanduser()
                    .resolve()
                )
            ),
            "navigation_default_full_dof_mujoco": copy.deepcopy(
                project["robot"]["default_full_dof"]
            ),
            "auto_route_default_pose_path": str(
                Path(project["robot"]["auto_route_default_pose_path"])
                .expanduser()
                .resolve()
            ),
            "scene_object_pose_contract": {
                "schema": "g1_scene_object_initial_poses_v1",
                "initialization_only": True,
                "runtime_state_override_allowed": False,
                "object_frames": copy.deepcopy(project["object_frames"]),
            },
        },
        "world_frame": "mujoco_scene_world_z_up",
        "quaternion_convention": "wxyz",
        "segments": exported_segments,
        "transitions": transitions,
        "runtime_execution_contract": {
            "execute_segments_in_order": True,
            "planning_freezes_simulation_time": True,
            "ik_segment_execution": "just_in_time_phase_by_phase",
            "sonic_segment_execution": (
                "offline_sonic_motion_generation_then_trained_lowlevel_tracking"
            ),
            "sonic_is_global_route_planner": False,
            "uses_sonic_online_controller": False,
            "reference_handoff": (
                "quintic_smootherstep_positions_and_joints_plus_slerp_quaternion"
            ),
            "reference_handoff_default_duration_s": (
                DEFAULT_SEGMENT_HANDOFF_DURATION_S
            ),
            "reference_handoff_records": "top_level_transitions",
            "all_segment_boundaries_require_handoff": True,
            "handoff_validation_failure_action": "refuse_reference_activation",
            "clear_ik_corrections_on_ik_to_sonic": True,
            "next_ik_seed": "previous_segment_current_tracked_reference_endpoint",
            "direct_joint_offset_used": False,
            "physical_state_write_used": False,
        },
    }


def export_task_segment_plan(project: dict[str, Any]) -> dict[str, Any]:
    from scripts.g1_shared_binding_sync import atomic_project_write, project_export_context
    with project_export_context(project):
        plan = build_task_segment_plan(project)
        output_dir = Path(project["outputs"]["directory"]).expanduser().resolve()
        output_path = output_dir / "interactive_task_segments.json"
        atomic_project_write(plan, output_path)
    return {
        "schema": plan["schema"],
        "task_segment_plan_file": str(output_path),
        "segment_count": len(plan["segments"]),
        "ik_segment_count": sum(
            item["segment_type"] == "ik" for item in plan["segments"]
        ),
        "sonic_segment_count": sum(
            item["segment_type"] == "sonic" for item in plan["segments"]
        ),
        "simulation_time_advanced_during_export": False,
    }


def new_phase_keypoint_runtime_state(plan: dict[str, Any]) -> dict[str, Any]:
    """Create mutable rollout bookkeeping without modifying authored targets."""

    return {
        "schema": "g1_phase_keypoint_runtime_state_v4",
        "phase_count": len(plan["phases"]),
        # Canonical target state: exactly one current cumulative base-relative
        # offset per keypoint. ``correction_events`` is a compact compatibility
        # and diagnostic view, not an event history to be summed by resolvers.
        "latest_keypoint_corrections": {},
        "correction_events": [],
        "replan_from_phase_index": None,
        "invalidated_phase_indices": [],
        "next_seed_source": "previous_phase_current_reference_endpoint",
        "phase_posture_prior_base_full_dof": {},
        # Captured exactly once, before the first compensation solve for a
        # Phase.  Retries use this immutable original IK endpoint as their
        # whole-body soft nominal instead of drifting from retry to retry.
        "phase_compensation_posture_base_full_dof": {},
        "phase_compensation_posture_base_root_pose": {},
    }


def _latest_runtime_keypoint_corrections(
    state: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return the canonical current cumulative correction map.

    Runtime states created before the map was introduced are upgraded from
    their event list using last-event-wins semantics. A legacy event's stored
    delta becomes the initial cumulative offset. This also makes stale
    duplicate events harmless instead of allowing a resolver to sum history.
    """

    stored = state.get("latest_keypoint_corrections")
    if isinstance(stored, dict):
        return stored
    latest: dict[str, dict[str, Any]] = {}
    for event in state.get("correction_events", []):
        if not isinstance(event, dict):
            continue
        keypoint = str(event.get("keypoint", ""))
        if keypoint in KEYPOINT_ORDER:
            latest[keypoint] = copy.deepcopy(event)
    state["latest_keypoint_corrections"] = latest
    state["correction_events"] = [
        copy.deepcopy(latest[keypoint])
        for keypoint in KEYPOINT_ORDER
        if keypoint in latest
    ]
    return latest


def accumulate_runtime_keypoint_corrections(
    plan: dict[str, Any],
    state: dict[str, Any],
    *,
    start_phase_index: int,
    corrections_by_keypoint: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Atomically accumulate one retry increment per supplied keypoint.

    Inputs are gain-scaled increments measured from the immutable authored
    preset to the actual same-name robot keypoint.  Each supplied increment is
    added to that keypoint's current cumulative offset; omitted keypoints keep
    their existing offsets.  Resolvers apply only the one stored cumulative
    value and therefore never sum an event history.
    """

    phase_index = int(start_phase_index)
    if phase_index < 0 or phase_index >= len(plan["phases"]):
        raise IndexError(f"Invalid phase index {phase_index}")
    prepared: dict[str, dict[str, Any]] = {}
    for raw_keypoint, correction in corrections_by_keypoint.items():
        keypoint = str(raw_keypoint)
        if keypoint not in KEYPOINT_ORDER:
            raise KeyError(f"Unknown keypoint {keypoint!r}")
        if not isinstance(correction, dict):
            raise TypeError(f"Correction for {keypoint!r} must be a mapping")
        incremental_delta = np.asarray(
            correction["position_delta_world"], dtype=np.float64
        ).reshape(3)
        if not np.isfinite(incremental_delta).all():
            raise ValueError(f"Correction for {keypoint!r} must be finite")
        incremental_rotation_delta = normalize_wxyz(
            correction.get("rotation_delta_wxyz", (1.0, 0.0, 0.0, 0.0))
        )
        prepared[keypoint] = {
            "incremental_position_delta_world": incremental_delta.tolist(),
            "incremental_rotation_delta_wxyz": (
                incremental_rotation_delta.tolist()
            ),
        }

    latest = _latest_runtime_keypoint_corrections(state)
    updated = copy.deepcopy(latest)
    accumulated: dict[str, dict[str, Any]] = {}
    for keypoint, increment in prepared.items():
        previous_event = latest.get(keypoint)
        if previous_event is None:
            previous_delta = np.zeros(3, dtype=np.float64)
            previous_rotation_delta = np.asarray(
                [1.0, 0.0, 0.0, 0.0], dtype=np.float64
            )
        else:
            previous_delta = np.asarray(
                previous_event.get("position_delta_world", (0.0, 0.0, 0.0)),
                dtype=np.float64,
            ).reshape(3)
            previous_rotation_delta = normalize_wxyz(
                previous_event.get(
                    "rotation_delta_wxyz", (1.0, 0.0, 0.0, 0.0)
                )
            )
        incremental_delta = np.asarray(
            increment["incremental_position_delta_world"], dtype=np.float64
        )
        incremental_rotation_delta = normalize_wxyz(
            increment["incremental_rotation_delta_wxyz"]
        )
        cumulative_delta = previous_delta + incremental_delta
        cumulative_rotation_delta = matrix_to_wxyz(
            wxyz_to_matrix(incremental_rotation_delta)
            @ wxyz_to_matrix(previous_rotation_delta)
        )
        event = {
            "start_phase_index": phase_index,
            "keypoint": keypoint,
            "previous_position_delta_world": previous_delta.tolist(),
            "incremental_position_delta_world": incremental_delta.tolist(),
            "position_delta_world": cumulative_delta.tolist(),
            "previous_rotation_delta_wxyz": previous_rotation_delta.tolist(),
            "incremental_rotation_delta_wxyz": (
                incremental_rotation_delta.tolist()
            ),
            "rotation_delta_wxyz": cumulative_rotation_delta.tolist(),
            "applies_to": "same_keypoint_current_and_remaining_phases",
            "application_mode": (
                "accumulate_increment_on_current_compensation_offset"
            ),
            "updated_existing_correction": previous_event is not None,
        }
        updated[keypoint] = event
        accumulated[keypoint] = copy.deepcopy(event)
    state["latest_keypoint_corrections"] = updated
    state["correction_events"] = [
        copy.deepcopy(updated[keypoint])
        for keypoint in KEYPOINT_ORDER
        if keypoint in updated
    ]
    if prepared:
        state["replan_from_phase_index"] = phase_index
        state["invalidated_phase_indices"] = list(
            range(phase_index, len(plan["phases"]))
        )
        state["next_seed_source"] = "previous_phase_current_reference_endpoint"
    return accumulated


def replace_runtime_keypoint_corrections(
    plan: dict[str, Any],
    state: dict[str, Any],
    *,
    start_phase_index: int,
    corrections_by_keypoint: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compatibility alias for the corrected cumulative update contract.

    Historical callers imported this name when updates replaced prior offsets.
    Keep the API loadable, but apply the project-wide cumulative-target rule so
    no rollout path can silently retain the superseded behavior.
    """

    return accumulate_runtime_keypoint_corrections(
        plan,
        state,
        start_phase_index=start_phase_index,
        corrections_by_keypoint=corrections_by_keypoint,
    )


def apply_runtime_keypoint_correction(
    plan: dict[str, Any],
    state: dict[str, Any],
    *,
    start_phase_index: int,
    keypoint: str,
    position_delta_world: Any,
    rotation_delta_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """Accumulate one base-relative Cartesian increment for a keypoint.

    ``position_delta_world`` is the current retry's gain-scaled immutable-
    preset error, not an absolute target. Runtime state retains one cumulative
    offset per keypoint; detailed attempt history belongs to rollout logs.
    """

    keypoint_name = str(keypoint)
    return accumulate_runtime_keypoint_corrections(
        plan,
        state,
        start_phase_index=int(start_phase_index),
        corrections_by_keypoint={
            keypoint_name: {
                "position_delta_world": position_delta_world,
                "rotation_delta_wxyz": rotation_delta_wxyz,
            }
        },
    )[keypoint_name]


def clear_runtime_keypoint_corrections(
    state: dict[str, Any],
    *,
    reason: str,
) -> dict[str, Any]:
    """Clear IK compensation ownership before switching back to locomotion."""

    cleared_keypoints = [
        str(keypoint)
        for keypoint in _latest_runtime_keypoint_corrections(state)
    ]
    state["latest_keypoint_corrections"] = {}
    state["correction_events"] = []
    state["replan_from_phase_index"] = None
    state["invalidated_phase_indices"] = []
    state["next_seed_source"] = "previous_phase_current_reference_endpoint"
    state["phase_compensation_posture_base_full_dof"] = {}
    state["phase_compensation_posture_base_root_pose"] = {}
    state["last_correction_clear"] = {
        "reason": str(reason),
        "cleared_keypoints": cleared_keypoints,
    }
    return copy.deepcopy(state["last_correction_clear"])


def _exported_object_pose(
    plan: dict[str, Any], object_name: str, live_object_poses: Any | None
) -> tuple[np.ndarray, np.ndarray]:
    if live_object_poses is None:
        candidates = plan["objects_at_authoring_time"]
    elif isinstance(live_object_poses, dict):
        candidate = live_object_poses[str(object_name)]
        candidates = [candidate]
    else:
        candidates = live_object_poses
    for candidate in candidates:
        if live_object_poses is None and str(candidate.get("name")) != str(
            object_name
        ):
            continue
        return (
            np.asarray(candidate["position"], dtype=np.float64).reshape(3),
            normalize_wxyz(candidate["quaternion_wxyz"]),
        )
    raise KeyError(f"Missing live object pose for {object_name!r}")


def resolve_exported_phase_keypoint_pose(
    plan: dict[str, Any],
    state: dict[str, Any],
    *,
    phase_index: int,
    keypoint: str,
    live_object_poses: Any | None = None,
    apply_runtime_corrections: bool = True,
) -> dict[str, Any]:
    """Resolve one authored base goal and optionally its latest correction."""

    phase = plan["phases"][int(phase_index)]
    target = phase["keypoints"][str(keypoint)]
    if not bool(target["active"]):
        raise ValueError(
            f"Phase {phase_index} keypoint {keypoint!r} is unconstrained"
        )
    if target["representation"] == "world_absolute":
        position = np.asarray(target["position_world"], dtype=np.float64)
        rotation = wxyz_to_matrix(target["quaternion_world_wxyz"])
    elif target["representation"] == "object_relative":
        if str(target.get("binding_frame_kind", "")) != ASSET_BASE_LINK_FRAME_KIND:
            raise ValueError(
                f"Phase {phase_index} keypoint {keypoint!r} is not bound to "
                "an immutable asset-base frame"
            )
        object_position, object_quaternion = _exported_object_pose(
            plan, str(target["object_name"]), live_object_poses
        )
        object_rotation = wxyz_to_matrix(object_quaternion)
        position = object_position + object_rotation @ np.asarray(
            target["relative_position"], dtype=np.float64
        )
        rotation = object_rotation @ wxyz_to_matrix(
            target["relative_quaternion_wxyz"]
        )
    else:
        raise ValueError(f"Unsupported target representation {target['representation']!r}")

    applied_event_indices = []
    latest = (
        _latest_runtime_keypoint_corrections(state)
        if apply_runtime_corrections
        else {}
    )
    event = latest.get(str(keypoint))
    if event is not None and int(phase_index) >= int(event["start_phase_index"]):
        position = position + np.asarray(
            event["position_delta_world"], dtype=np.float64
        )
        rotation = wxyz_to_matrix(event["rotation_delta_wxyz"]) @ rotation
        applied_event_indices.append(
            [name for name in KEYPOINT_ORDER if name in latest].index(
                str(keypoint)
            )
        )
    return {
        "position_world": position.tolist(),
        "quaternion_world_wxyz": matrix_to_wxyz(rotation).tolist(),
        "orientation_enabled": bool(target["orientation_enabled"]),
        "representation": str(target["representation"]),
        "runtime_corrections_applied": bool(apply_runtime_corrections),
        "applied_correction_event_indices": applied_event_indices,
    }


__all__ = ['REPO_ROOT', 'export_manipulation_motion', 'build_phase_keypoint_plan', 'export_phase_keypoint_plan', 'build_task_segment_plan', 'export_task_segment_plan', 'new_phase_keypoint_runtime_state', '_latest_runtime_keypoint_corrections', 'accumulate_runtime_keypoint_corrections', 'replace_runtime_keypoint_corrections', 'apply_runtime_keypoint_correction', 'clear_runtime_keypoint_corrections', '_exported_object_pose', 'resolve_exported_phase_keypoint_pose']
