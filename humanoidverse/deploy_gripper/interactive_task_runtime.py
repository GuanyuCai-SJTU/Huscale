"""Offline reference generation helpers for an exported interactive task."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import joblib
import numpy as np

from humanoidverse.deploy_gripper.motion_reference_postprocess import (
    apply_g1_authored_upper_body_reference,
    interpolate_motion_start_from_reference,
    lock_g1_carry_upper_body_reference,
)
from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
    motion_terminal_reference,
    set_motion_gripper_target,
)
from humanoidverse.deploy_gripper.roundtrip_task_geometry import (
    SHARED_TASK_CONNECTOR_CLEARANCE_M,
    SHARED_TASK_CONNECTOR_TABLE_INFLATION_M,
    project_root_xy_outside_inflated_tables,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
MOTION_MJCF = (
    REPO_ROOT
    / "humanoidverse/data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml"
)


NATURAL_SONIC_ROUTE_ARGUMENTS = (
    "--safety-margin-m",
    "0.12",
    "--heading-handle-m",
    "0",
    "--terminal-straight-m",
    "0",
    "--terminal-turn-table-clearance-m",
    "0",
    "--terminal-straight-max-m",
    "0",
    "--min-turning-radius-m",
    "0",
    "--terminal-heading-settle-m",
    "0",
)
DEFAULT_INTERACTIVE_SONIC_RANDOM_SEED = 0
DEFAULT_IK_TO_SONIC_RETREAT_M = 0.20


def natural_sonic_safety_margin_m() -> float:
    """Shared route/scene-validation planning envelope, not physical geometry."""
    margin = float(os.environ.get("G1_NATURAL_ROUTE_SAFETY_MARGIN_M", "0.12"))
    if not math.isfinite(margin) or not 0.10 <= margin <= 0.20:
        raise ValueError("G1_NATURAL_ROUTE_SAFETY_MARGIN_M must be in [0.10, 0.20]")
    return margin


def natural_sonic_route_arguments() -> tuple[str, ...]:
    """Permit an explicit extra planning shell without changing the default."""
    margin = natural_sonic_safety_margin_m()
    return ("--safety-margin-m", f"{margin:.3f}", *NATURAL_SONIC_ROUTE_ARGUMENTS[2:])


def effective_navigation_retreat_m(
    configured_m: float, *, previous_segment_type: str | None, has_source: bool,
) -> float:
    """All IK→SONIC seams take the same short backward SONIC departure."""
    configured = float(configured_m)
    if not math.isfinite(configured) or not 0.0 <= configured <= 0.25:
        raise ValueError("departure_retreat_m must be finite and in [0, 0.25]")
    if not has_source:
        if previous_segment_type == "ik":
            raise ValueError("IK→SONIC retreat requires the prior reference")
        return 0.0
    if previous_segment_type == "ik":
        return DEFAULT_IK_TO_SONIC_RETREAT_M
    return configured


def resolve_sonic_upper_body_reference(navigation, context):
    """Resolve this segment's posture ownership without carrying a stale mode.

    Old unmarked exports retain their legacy inheritance. New compiler exports
    distinguish the author's shared-default choice from absence of a target.
    """
    source = navigation.get("upper_body_reference_source")
    authored = navigation.get("upper_body_reference")
    if source == "previous_reference_terminal":
        if authored is not None or not navigation.get("carry_reference", {}).get("enabled", False):
            raise ValueError("Preserved carry posture requires a held payload and no authored override")
        return None
    if source in (None, "authored_named_joints"):
        if source == "authored_named_joints" and authored is None:
            raise ValueError("Authored SONIC posture source requires named targets")
        return authored
    if source != "shared_auto_route_default" or authored is not None:
        raise ValueError("Invalid or conflicting SONIC upper-body posture source")
    from scripts.generate_g1_sonic_navigation_motion import G1_29DOF_DOF_NAMES
    values = np.asarray(context.get("navigation_default_full_dof_mujoco"), dtype=float)
    if values.shape != (29,) or not np.isfinite(values).all():
        raise ValueError("Shared SONIC posture requires the exported finite 29-DoF default")
    return {
        "representation": "absolute_named_joint_position",
        "joint_names": list(G1_29DOF_DOF_NAMES[12:]),
        "target_rad": values[12:].tolist(),
        "reference_generation_only": True,
    }


def write_route_planning_metadata_view(
    source_path: str | Path,
    output_path: str | Path,
    excluded_obstacle_names: Sequence[str],
    carried_object_names: Sequence[str] = (),
) -> Path:
    """Materialize an offline-only scene view after an articulated opening.

    The physical MJCF is deliberately untouched.  Exclusions must be declared
    by the scene metadata as state-dependent planning proxies, so a task export
    cannot silently disable an arbitrary wall or fixed obstacle.
    """

    source = Path(source_path).expanduser().resolve()
    exclusions = tuple(str(item).strip() for item in excluded_obstacle_names)
    carried = tuple(sorted(set(str(item).strip() for item in carried_object_names)))
    if any(not name for name in carried):
        raise ValueError("Carried object names must be non-empty")
    if not exclusions and not carried:
        return source
    if any(not item for item in exclusions) or len(exclusions) != len(set(exclusions)):
        raise ValueError(
            "planning_obstacle_exclusions must contain unique non-empty names"
        )
    payload = json.loads(source.read_text(encoding="utf-8"))
    objects = payload.get("scene_graph", {}).get("objects", [])
    if not isinstance(objects, list):
        raise ValueError("Scene metadata has no scene_graph.objects list")
    by_name = {
        str(item.get("name", "")): item
        for item in objects
        if isinstance(item, dict) and str(item.get("name", "")).strip()
    }
    missing = sorted((set(exclusions) | set(carried)) - set(by_name))
    if missing:
        raise ValueError(
            f"Planning obstacle exclusions are absent from scene metadata: {missing}"
        )
    unauthorized = sorted(
        name
        for name in exclusions
        if by_name[name].get("planning_obstacle_excludable_after_open") is not True
    )
    if unauthorized:
        raise ValueError(
            "Only scene-declared post-open planning proxies may be excluded: "
            f"{unauthorized}"
        )
    unauthorized_carried = [name for name in carried
        if by_name[name].get("planning_obstacle_excludable_when_carried") is not True]
    if unauthorized_carried:
        raise ValueError(f"Only scene-declared movable payload proxies may be carried: {unauthorized_carried}")
    planning = copy.deepcopy(payload)
    planning["scene_graph"]["objects"] = [
        item
        for item in planning["scene_graph"]["objects"]
        if str(item.get("name", "")) not in set(exclusions) | set(carried)
    ]
    planning["route_planning_view"] = {
        "mode": "post_articulation_open",
        "excluded_planning_obstacles": list(exclusions),
        "carried_payload_initial_proxies_removed": list(carried),
        "physical_runtime_scene_unchanged": True,
    }
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(planning, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


def _target_object_name(task_plan: dict[str, Any], segment_index: int) -> str:
    for segment in task_plan["segments"][int(segment_index) + 1 :]:
        if str(segment.get("segment_type")) != "ik":
            continue
        ik_plan = segment["ik_plan"]
        for phase in ik_plan.get("phases", []):
            for keypoint in ("left_hand", "right_hand"):
                target = phase.get("keypoints", {}).get(keypoint, {})
                if (
                    bool(target.get("active", False))
                    and str(target.get("representation")) == "object_relative"
                    and str(target.get("object_name", "")).strip()
                ):
                    return str(target["object_name"])
        objects = ik_plan.get("objects_at_authoring_time", [])
        if objects:
            return str(objects[0]["name"])
    context = task_plan.get("execution_context", {})
    metadata_path = Path(str(context.get("scene_metadata_path", "")))
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        objects = metadata.get("scene_graph", {}).get("objects", [])
        if objects:
            return str(objects[0].get("name") or objects[0].get("object_name"))
    raise ValueError("Cannot infer a target object for SONIC facing generation")


def _tag_motion(
    motion_path: Path,
    *,
    task_id: str,
    gripper_closure: Sequence[float],
) -> None:
    set_motion_gripper_target(
        motion_path,
        left_target=float(gripper_closure[0]),
        right_target=float(gripper_closure[1]),
    )
    bundle = joblib.load(motion_path)
    bundle["constrained_motion"]["task_id"] = str(task_id)
    joblib.dump(bundle, motion_path, compress=3)


def generate_task_sonic_segment_motion(
    *,
    task_plan: dict[str, Any],
    segment_index: int,
    output_motion_file: str | Path,
    planner_path: str | Path,
    source_motion_file: str | Path | None = None,
    provider: str = "auto",
    gripper_closure: Sequence[float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Generate one navigation-only SONIC reference from a task segment."""

    index = int(segment_index)
    segment = task_plan["segments"][index]
    if str(segment.get("segment_type")) != "sonic":
        raise ValueError(f"Task segment {index} is not SONIC")
    navigation = segment["navigation"]
    context = task_plan.get("execution_context", {})
    calibration_preview = bool(
        context.get("calibration_contact_preview_only", False)
    )
    metadata_path = Path(str(context.get("scene_metadata_path", ""))).expanduser().resolve()
    planner = Path(planner_path).expanduser().resolve()
    output_path = Path(output_motion_file).expanduser().resolve()
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Exported scene metadata is missing: {metadata_path}")
    if not planner.is_file():
        raise FileNotFoundError(f"SONIC planner is missing: {planner}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    route_path = output_path.with_suffix(".route.json")
    unused_constraints = output_path.with_suffix(".constraints.json")
    scene_objects = json.loads(metadata_path.read_text(encoding="utf-8")).get("scene_graph", {}).get("objects", [])
    movable_planning_proxies = {str(obj.get("name", "")) for obj in scene_objects
        if obj.get("planning_obstacle_excludable_when_carried") is True}
    carry_declaration = navigation.get("carry_reference", {})
    planning_metadata_path = write_route_planning_metadata_view(
        metadata_path,
        output_path.with_suffix(".planning_scene.json"),
        navigation.get("planning_obstacle_exclusions", []),
        carried_object_names=[str(item["object"])
            for item in carry_declaration.get("held_objects", [])
            if carry_declaration.get("enabled", False)
            and str(item.get("object", "")) in movable_planning_proxies],
    )
    goal = np.asarray(navigation["goal_root_position"], dtype=np.float64)
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/build_auto_route_constraints.py"),
        "--scene-metadata",
        str(planning_metadata_path),
        "--goal",
        f"{float(goal[0]):.12f}",
        f"{float(goal[1]):.12f}",
        f"{float(navigation['goal_facing_yaw_rad']):.12f}",
        "--output",
        str(unused_constraints),
        "--summary-output",
        str(route_path),
        "--planner-only",
        *natural_sonic_route_arguments(),
    ]
    allow_authored_target_contact = bool(
        navigation.get("allow_goal_inside_target_obstacle", False)
    )
    allow_calibration_contact = bool(
        context.get("calibration_contact_preview_only", False)
    ) and bool(context.get("allow_route_goal_collision_for_calibration_preview", False))
    if allow_authored_target_contact or allow_calibration_contact:
        command.extend(
            [
                "--allow-goal-inside-obstacles",
            ]
        )
        if allow_calibration_contact:
            command.append("--generated-root-collision-diagnostics-only")
    if source_motion_file is not None:
        terminal = motion_terminal_reference(source_motion_file)
        start_yaw = math.atan2(
            2.0
            * (
                terminal["root_quaternion_wxyz"][0]
                * terminal["root_quaternion_wxyz"][3]
                + terminal["root_quaternion_wxyz"][1]
                * terminal["root_quaternion_wxyz"][2]
            ),
            1.0
            - 2.0
            * (
                terminal["root_quaternion_wxyz"][2] ** 2
                + terminal["root_quaternion_wxyz"][3] ** 2
            ),
        )
        command.extend(
            [
                "--start",
                f"{float(terminal['root_position'][0]):.12f}",
                f"{float(terminal['root_position'][1]):.12f}",
                f"{float(start_yaw):.12f}",
            ]
        )
    elif index == 0:
        start_position = np.asarray(
            navigation["start_root_position"], dtype=np.float64
        ).reshape(3)
        start_yaw = float(navigation["start_facing_yaw_rad"])
        if not np.all(np.isfinite(start_position)) or not math.isfinite(start_yaw):
            raise ValueError("Initial SONIC start pose contains non-finite values")
        command.extend(
            [
                "--start",
                f"{float(start_position[0]):.12f}",
                f"{float(start_position[1]):.12f}",
                f"{float(start_yaw):.12f}",
            ]
        )
    previous_type = (
        str(task_plan["segments"][index - 1].get("segment_type"))
        if index > 0 else None
    )
    retreat_m = effective_navigation_retreat_m(
        navigation.get("departure_retreat_m", 0.0),
        previous_segment_type=previous_type,
        has_source=source_motion_file is not None,
    )
    # Departure is relative to the actual active reference endpoint, never a
    # stale authoring root or a task-specific world-axis offset. Initial
    # navigation has no previous interaction to retreat from.
    via = list(navigation.get("required_via_points_xy_m", []))
    connector_start = {
        "applied": False,
        "source": "shared_task_connector",
    }
    if retreat_m:
        retreat_xy = np.asarray(terminal['root_position'][:2]) - retreat_m * np.array(
            [math.cos(start_yaw), math.sin(start_yaw)])
        via.insert(0, retreat_xy.tolist())
        command.append("--allow-start-inside-obstacles")
        connector_start = {
            "applied": True,
            "source": (
                "shared_fixed_ik_to_sonic_retreat"
                if previous_type == "ik" else "explicit_departure_retreat"
            ),
            "projected_root_xy": retreat_xy.astype(float).tolist(),
            "distance_m": retreat_m,
        }
    elif source_motion_file is not None:
        planning_metadata = json.loads(
            planning_metadata_path.read_text(encoding="utf-8")
        )
        projected_xy, projection = project_root_xy_outside_inflated_tables(
            planning_metadata,
            terminal["root_position"][:2],
            goal_xy=goal[:2],
            inflation_m=SHARED_TASK_CONNECTOR_TABLE_INFLATION_M,
            padding_m=SHARED_TASK_CONNECTOR_CLEARANCE_M,
        )
        connector_start = {
            **projection,
            "source": "shared_task_connector",
        }
        if projection["applied"]:
            via.insert(0, projected_xy.astype(float).tolist())
            command.append("--allow-start-inside-obstacles")
    if via:
        # A connector escape is a protected waypoint, not an instruction to
        # replace obstacle search with a straight polyline to the next skill.
        protected_start_escape = bool(
            retreat_m or connector_start["applied"]
            or (
                os.environ.get("G1_SEMANTIC_VIA_SEARCH", "0") == "1"
                and navigation.get("required_via_points_xy_m")
            )
        )
        command.append(
            "--required-via-points"
            if protected_start_escape
            else "--path-waypoints"
        )
        for point in via:
            command.extend([f"{float(point[0]):.12f}", f"{float(point[1]):.12f}"])
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    route_summary = json.loads(route_path.read_text(encoding="utf-8"))
    route_points = np.asarray(route_summary["path_scene_xy"], dtype=np.float64)
    route_start = route_summary.get("start", {})
    start_xy = (
        [float(route_start["x"]), float(route_start["y"])]
        if "x" in route_start and "y" in route_start
        else route_points[0].tolist()
    )
    start_yaw = float(
        route_start.get("yaw", route_summary["start_yaw_rad"])
    )
    route_path.write_text(
        json.dumps(
            {
                "scene_metadata_path": str(planning_metadata_path),
                "physical_scene_metadata_path": str(metadata_path),
                "planning_obstacle_exclusions": list(
                    navigation.get("planning_obstacle_exclusions", [])
                ),
                "departure_retreat_m": retreat_m,
                "shared_connector_start": connector_start,
                "start_pose": {
                    "xy": [
                        float(start_xy[0]),
                        float(start_xy[1]),
                    ],
                    "yaw_rad": start_yaw,
                },
                "goal_pose": {
                    "xy": [float(goal[0]), float(goal[1])],
                    "yaw_rad": float(navigation["goal_facing_yaw_rad"]),
                },
                "auto_route": route_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    dummy_ik_path = output_path.with_suffix(".no_manipulation.json")
    dummy_ik_path.write_text("{}\n", encoding="utf-8")
    from scripts.generate_g1_sonic_navigation_motion import (
        generate_sonic_navigation_motion,
    )

    report = generate_sonic_navigation_motion(
        motion_path=output_path,
        **(
            {"grounding_mjcf_path": Path(str(context["scene_mjcf_path"])).expanduser().resolve()}
            if os.environ.get("G1_SONIC_USE_RUNTIME_SCENE_MJCF", "0") == "1"
            else {}
        ),
        route_plan_path=route_path,
        scene_metadata_path=planning_metadata_path,
        grasp_ik_path=dummy_ik_path,
        planner_path=planner,
        debug_reference_path=output_path.with_suffix(".reference.npz"),
        report_path=output_path.with_suffix(".report.json"),
        navigation_default_full_dof=context.get(
            "navigation_default_full_dof_mujoco"
        ),
        target_object_name=(
            None if navigation.get("path_facing_only", False) else _target_object_name(task_plan, index)
        ),
        require_initial_target_facing=False,
        provider=str(provider),
        speed_m_s=float(
            navigation.get(
                "nominal_speed_m_s", 0.40
            )
        ),
        slow_speed_m_s=float(
            navigation.get(
                "nominal_speed_m_s", 0.40
            )
        ),
        departure_retreat_m=retreat_m,
        terminal_settle_s=float(
            os.environ.get("G1_SONIC_TERMINAL_SETTLE_S", "2.00")
        ),
        max_terminal_settle_s=float(
            os.environ.get("G1_SONIC_MAX_TERMINAL_SETTLE_S", "8.00")
        ),
        # Match the data-collection path: SONIC must actually converge near the
        # authored target before IK is allowed to take over. The resulting
        # planner terminal is then used as the start of the short, smooth
        # stand-to-IK handoff; a large planner residual is never hidden by a
        # direct snap to the authored goal.
        terminal_goal_gate_diagnostics_only=False,
        terminal_foot_gate_diagnostics_only=False,
        terminal_validation_gates_diagnostics_only=False,
        terminal_deceleration_s=float(
            os.environ.get("G1_SONIC_TERMINAL_DECELERATION_S", "1.20")
        ),
        stand_handoff_s=float(
            os.environ.get("G1_SONIC_STAND_HANDOFF_S", "0.80")
        ),
        ik_prehold_s=float(
            os.environ.get("G1_SONIC_IK_PREHOLD_S", "0.00")
        ),
        navigation_terminal_hold_s=float(navigation.get(
            "terminal_hold_s",
            os.environ.get("G1_SONIC_CARRY_TERMINAL_HOLD_S", "0.00")
            if navigation.get("carry_reference", {}).get("enabled", False) else 0.0,
        )),
        terminal_double_support=str(
            os.environ.get("G1_SONIC_TERMINAL_DOUBLE_SUPPORT", "false")
        ).strip().lower()
        in {"1", "true", "yes", "on"},
        terminal_ground_clearance_m=float(
            os.environ.get("G1_SONIC_TERMINAL_GROUND_CLEARANCE_M", "0.001")
        ),
        # Keep the ordinary C2 SONIC-to-default-stand handoff. High stepping
        # was physically viable but looked deliberately staged, so it is not
        # part of the production interaction rollout.
        terminal_march_steps=0,
        position_feedback_gain=float(
            os.environ.get("G1_SONIC_POSITION_FEEDBACK_GAIN", "4.0")
        ),
        stationary_position_deadband_m=float(
            os.environ.get("G1_SONIC_STATIONARY_POSITION_DEADBAND_M", "0.10")
        ),
        # Match data collection: once the strict terminal gate passes, use the
        # SONIC terminal stance as the start of the smooth IK handoff. The gate
        # above guarantees that this endpoint is already near the authored
        # atomic-skill target.
        preserve_planner_terminal_xy_during_stand_handoff=True,
        random_seed=(
            int(
                os.environ.get(
                    "G1_SONIC_RANDOM_SEED",
                    str(DEFAULT_INTERACTIVE_SONIC_RANDOM_SEED),
                )
            )
            + 17 * index
        ),
        append_manipulation=False,
    )
    seam = {"passed": True, "initial_segment": source_motion_file is None}
    carry_reference = navigation.get("carry_reference", {})
    carry_summary: dict[str, Any] = {"enabled": False}
    if source_motion_file is not None:
        seam_summary = interpolate_motion_start_from_reference(
            output_path,
            source_motion_file,
            motion_mjcf_path=MOTION_MJCF,
            blend_frames=max(
                2,
                int(round(float(segment.get("handoff_duration_s", 1.0)) * 50.0)),
            ),
        )
        seam = {"passed": True, **seam_summary}
        if bool(carry_reference.get("enabled", False)):
            held_objects = carry_reference.get("held_objects", [])
            if not isinstance(held_objects, list) or not held_objects:
                raise ValueError(
                    "Enabled SONIC carry reference must declare at least one held object"
                )
    authored_upper_body = resolve_sonic_upper_body_reference(navigation, context)
    upper_body_summary: dict[str, Any] = {"enabled": False}
    carrying = source_motion_file is not None and bool(carry_reference.get("enabled", False))
    if carrying:
        carry_summary = lock_g1_carry_upper_body_reference(
            output_path, source_motion_file, motion_mjcf_path=MOTION_MJCF,
            # interpolate_motion_start_from_reference already made the C2
            # full-body seam. A second leg-only ramp delays the feet relative
            # to the moving root and must not be applied to this pipeline.
            start_lower_body_blend_frames=0,
        )
    if authored_upper_body is not None:
        if not isinstance(authored_upper_body, dict):
            raise ValueError("SONIC upper_body_reference must be a mapping")
        if authored_upper_body.get("representation") != "absolute_named_joint_position":
            raise ValueError("Unsupported SONIC upper-body reference representation")
        if authored_upper_body.get("reference_generation_only") is not True:
            raise ValueError("SONIC upper-body reference cannot authorize runtime control")
        # An explicitly authored navigation posture owns its named joints,
        # including the carrying arm. Carry is the fallback for unowned joints;
        # it must not silently discard an operator's transport posture.
        authored_pairs = [
            (name, value) for name, value in zip(
                authored_upper_body.get("joint_names", []),
                authored_upper_body.get("target_rad", []), strict=True,
            )
        ]
        if not authored_pairs:
            raise ValueError("Authored SONIC posture must name at least one joint")
        upper_body_summary = apply_g1_authored_upper_body_reference(
            output_path,
            motion_mjcf_path=MOTION_MJCF,
            joint_names=[name for name, _ in authored_pairs],
            target_rad=[value for _, value in authored_pairs],
            source_motion_path=source_motion_file,
            blend_frames=max(
                2,
                int(round(float(segment.get("handoff_duration_s", 1.0)) * 50.0)),
            ),
        )
    if os.environ.get("G1_REFERENCE_TORSO_PITCH_DEG"):
        from humanoidverse.deploy_gripper.reference_posture import upright_motion_file
        report["upright_torso_reference"] = upright_motion_file(output_path, MOTION_MJCF)
        report["upright_torso_reference"]["applies_to_segment_type"] = "sonic"
    _tag_motion(
        output_path,
        task_id=str(context.get("task_id", "custom")),
        gripper_closure=gripper_closure,
    )
    return {
        "motion_file": str(output_path),
        "segment_index": index,
        "route_plan_file": str(route_path),
        "sonic_report": report,
        "seam_validation": seam,
        "carry_reference": carry_summary,
        "upper_body_reference": upper_body_summary,
        "simulation_time_advanced_during_planning": False,
    }
