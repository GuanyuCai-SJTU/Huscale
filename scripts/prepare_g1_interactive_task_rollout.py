#!/usr/bin/env python3
"""Validate one task export and generate its initial SONIC reference."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoidverse.deploy_gripper.interactive_task_runtime import (
    generate_task_sonic_segment_motion,
)
from humanoidverse.deploy_gripper.g1_mujoco_runtime_contract import (
    DIGUA_BOTTLE_PREVIEW_RUNTIME_PROFILE,
    DIGUA_NATIVE_PREVIEW_RUNTIME_PROFILE,
)
from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
    load_interactive_task_segment_plan,
)
from scripts.g1_interactive_ik_planner_core import (
    build_task_segment_plan,
    write_runtime_mjcf_with_object_poses,
)


def resolve_authored_object_frames(plan: dict) -> list[dict]:
    """Resolve one Task-global asset snapshot, including legacy exports."""

    contract = plan.get("execution_context", {}).get(
        "scene_object_pose_contract", {}
    )
    frames = contract.get("object_frames")
    if isinstance(frames, list) and frames:
        return frames
    candidates = [
        segment.get("ik_plan", {}).get("objects_at_authoring_time")
        for segment in plan.get("segments", [])
        if str(segment.get("segment_type", "")) == "ik"
    ]
    candidates = [item for item in candidates if isinstance(item, list) and item]
    if not candidates:
        return []
    canonical = json.dumps(candidates[0], sort_keys=True, separators=(",", ":"))
    for candidate in candidates[1:]:
        if json.dumps(candidate, sort_keys=True, separators=(",", ":")) != canonical:
            raise ValueError(
                "Legacy IK segments disagree on Task-global authored object poses"
            )
    return candidates[0]


def write_runtime_scene_metadata_with_object_aliases(
    source: dict,
    object_frames: list[dict],
    output_path: Path,
) -> Path:
    """Expose SceneInstance semantic names to legacy navigation consumers."""

    payload = copy.deepcopy(source)
    objects = payload.setdefault("scene_graph", {}).setdefault("objects", [])
    existing_records = {
        str(item.get("name", "")): item
        for item in objects
        if isinstance(item, dict)
    }
    existing = set(existing_records)
    for frame in object_frames:
        name = str(frame.get("name", "")).strip()
        if not name:
            continue
        if name in existing:
            record = existing_records[name]
            # Runtime metadata must describe the same Task-authored layout as
            # the generated runtime MJCF. This is also the fallback pose for a
            # metadata-only immutable binding base.
            record["pose"] = {
                "position": [float(value) for value in frame["position"]],
                "quaternion": [
                    float(value) for value in frame["quaternion_wxyz"]
                ],
            }
            # Older scene metadata may name a physical asset without its MJCF
            # body. Enrich that same record from the export's initialization-
            # only object-frame contract for read-only replay validation.
            if not record.get("body_name") and not record.get("mjcf_body_name"):
                record["mjcf_body_name"] = frame.get("mjcf_body_name")
            record.setdefault(
                "pose_source", frame.get("pose_source", "scene_instance")
            )
            continue
        position = [float(value) for value in frame["position"]]
        quaternion = [float(value) for value in frame["quaternion_wxyz"]]
        body = frame.get("mjcf_body_name")
        concrete = [item for item in existing_records.values()
                    if body and (item.get("body_name") or item.get("mjcf_body_name")) == body]
        source_record = existing_records.get(body) if body else None
        if not source_record or (source_record.get("body_name") or source_record.get("mjcf_body_name")) != body:
            source_record = concrete[0] if len(concrete) == 1 else {}
        # An alias for the same physical body can carry its acceptance geometry,
        # but must never create a second planning obstacle or guess missing bounds.
        acceptance_geometry = {key: copy.deepcopy(source_record[key])
                               for key in ("local_bounds", "containment") if key in source_record}
        objects.append(
            {
                **acceptance_geometry,
                "name": name,
                "type": str(frame.get("object_type", "semantic_object")),
                "pose": {
                    "position": position,
                    "quaternion": quaternion,
                },
                "pose_source": str(frame.get("pose_source", "scene_instance")),
                "mjcf_body_name": frame.get("mjcf_body_name"),
                "semantic_alias_generated": True,
                # This entry only exposes a SceneInstance semantic name to
                # target lookup.  It is not an additional physical obstacle;
                # the source scene metadata already owns collision proxies.
                "planning_obstacle": False,
            }
        )
        existing.add(name)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def resolve_physical_contact_profile(
    plan: dict, scene_metadata: dict
) -> dict[str, str]:
    """Select an explicit physical object/hand profile from exported bindings."""

    # An audited task may explicitly request the unmodified calibration contact
    # setup. Merely containing an earlier bottle grasp must not silently turn
    # on a different whole-robot hand/contact profile for a later interaction.
    explicit = plan.get("execution_context", {}).get("physical_contact_profile")
    if explicit is not None:
        if explicit not in {"none", "g1_bottle_grasp_native_other_hand_v1"}:
            raise ValueError(f"Unsupported explicit physical_contact_profile: {explicit!r}")
        if explicit == "none":
            return {
                "physical_contact_profile": "none",
                "target_object_name": "",
                "gripper_side": "right",
            }

    scene_objects = list(scene_metadata.get("scene_graph", {}).get("objects", []))
    bottle_objects = [
        item
        for item in scene_objects
        if str(item.get("type", "")).strip().lower() == "bottle"
    ]
    if not bottle_objects:
        return {
            "physical_contact_profile": "none",
            "target_object_name": "",
            "gripper_side": "right",
        }

    target_object_name = str(bottle_objects[0].get("name", "")).strip()
    bound_sides: list[str] = []
    closing_sides: list[str] = []
    for segment in plan["segments"]:
        if str(segment.get("segment_type", "")) != "ik":
            continue
        for phase in segment.get("ik_plan", {}).get("phases", []):
            keypoints = phase.get("keypoints", {})
            for side in ("left", "right"):
                keypoint_target = keypoints.get(f"{side}_hand", {})
                if (
                    bool(keypoint_target.get("active", False))
                    and str(keypoint_target.get("object_name", ""))
                    == target_object_name
                    and side not in bound_sides
                ):
                    bound_sides.append(side)
            hands = phase.get("hands", {})
            for side in ("left", "right"):
                if (
                    str(hands.get(side, "hold")).strip().lower()
                    in {"close", "closed"}
                    and side not in closing_sides
                ):
                    closing_sides.append(side)

    # A phase may bind both hands to the same object to author a stable
    # whole-body pose.  The physical grasp side is the hand that actually
    # closes, not whichever bound keypoint happens to be visited first.
    gripper_side = next(
        (side for side in closing_sides if side in bound_sides),
        bound_sides[0] if bound_sides else "right",
    )
    if bound_sides:
        templates = plan.get("generator_provenance", {}).get("interaction_templates", [])
        terminal_id = str(templates[-1].get("id", "")) if templates else ""
        # These composed skills have been compared against their native-hand
        # Digua previews. Keep the grasp side compliant without changing the
        # other hand's calibrated geometry or finger PD. Other skills retain
        # their existing profile until they receive the same paired audit.
        default_profile = (
            "g1_bottle_grasp_native_other_hand_v1"
            if terminal_id in {"trash_bin_place_in_right", "real_deploy_drawer_upper_place_close_right"}
            else "g1_bottle_compliant_v2"
        )
        return {
            "physical_contact_profile": explicit or default_profile,
            "target_object_name": target_object_name,
            "gripper_side": gripper_side,
        }
    return {
        "physical_contact_profile": "none",
        "target_object_name": "",
        "gripper_side": "right",
    }


def resolve_mujoco_runtime_profile(plan: dict) -> dict[str, str]:
    """Select the measured preview profile of the terminal atomic skill.

    Full tasks can contain an initial bottle grasp followed by a trash-bin or
    drawer interaction.  The terminal manipulation is the behavior being
    certified, so its Digua preview owns the global MuJoCo solver contract.
    Bottle-specific geom/contact-pair setup remains controlled separately by
    ``physical_contact_profile``.
    """

    provenance = plan.get("generator_provenance", {})
    templates = provenance.get("interaction_templates", [])
    template_ids = [
        str(item.get("id", "")).strip()
        for item in templates
        if isinstance(item, dict) and str(item.get("id", "")).strip()
    ]
    terminal_template_id = template_ids[-1] if template_ids else ""
    native_preview_tokens = ("trash", "drawer", "pedal")
    if any(token in terminal_template_id.lower() for token in native_preview_tokens):
        profile = DIGUA_NATIVE_PREVIEW_RUNTIME_PROFILE
    else:
        profile = DIGUA_BOTTLE_PREVIEW_RUNTIME_PROFILE
    return {
        "mujoco_runtime_profile": profile,
        "mujoco_runtime_profile_source": (
            f"terminal_interaction:{terminal_template_id}"
            if terminal_template_id
            else "fallback:bottle_preview"
        ),
    }


def resolve_runtime_task_id(context: dict, scene_metadata: dict) -> str:
    """Recover the built-in task identity when loading a saved project."""

    task_id = str(context.get("task_id", "custom")).strip()
    if task_id != "saved_project":
        return task_id
    metadata_task_id = scene_metadata.get("task_id")
    if isinstance(metadata_task_id, int):
        return f"task{metadata_task_id}"
    metadata_task_id = str(metadata_task_id or "").strip().lower()
    if metadata_task_id.isdigit():
        return f"task{metadata_task_id}"
    if metadata_task_id.startswith("task"):
        return metadata_task_id
    return task_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--planner", type=Path, required=True)
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    source_target = args.target.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_payload = json.loads(source_target.read_text(encoding="utf-8"))
    source_schema = str(source_payload.get("schema", ""))
    task_snapshot = (
        build_task_segment_plan(source_payload)
        if source_schema == "g1_interactive_ik_project_v1"
        else source_payload
    )
    target = output_dir / "interactive_task_segments.runtime.json"
    target.write_text(
        json.dumps(task_snapshot, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    plan = load_interactive_task_segment_plan(target)
    context = plan["execution_context"]
    for key in ("scene_mjcf_path", "scene_metadata_path"):
        path = Path(str(context.get(key, ""))).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Exported {key} is unavailable: {path}")
    source_scene_mjcf_path = Path(
        str(context["scene_mjcf_path"])
    ).expanduser().resolve()
    scene_metadata_path = Path(
        str(context["scene_metadata_path"])
    ).expanduser().resolve()
    scene_metadata = json.loads(scene_metadata_path.read_text(encoding="utf-8"))
    context["task_id"] = resolve_runtime_task_id(context, scene_metadata)
    authored_object_frames = resolve_authored_object_frames(plan)
    runtime_scene_path = output_dir / "scene_with_authored_assets.xml"
    runtime_scene_summary = write_runtime_mjcf_with_object_poses(
        source_mjcf_path=source_scene_mjcf_path,
        output_mjcf_path=runtime_scene_path,
        object_frames=authored_object_frames,
        ego_camera_profile=context.get("ego_camera_profile"),
    )
    context["source_scene_mjcf_path"] = str(source_scene_mjcf_path)
    context["scene_mjcf_path"] = str(runtime_scene_path)
    runtime_metadata_path = write_runtime_scene_metadata_with_object_aliases(
        scene_metadata,
        authored_object_frames,
        output_dir / "scene_metadata_with_semantic_aliases.json",
    )
    context["source_scene_metadata_path"] = str(scene_metadata_path)
    context["scene_metadata_path"] = str(runtime_metadata_path)
    context["scene_object_pose_contract"] = {
        "schema": "g1_scene_object_initial_poses_v1",
        "initialization_only": True,
        "runtime_state_override_allowed": False,
        "object_frames": authored_object_frames,
        "runtime_scene_validation": runtime_scene_summary,
    }
    target.write_text(
        json.dumps(plan, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    plan = load_interactive_task_segment_plan(target)
    context = plan["execution_context"]
    scene_metadata_path = Path(str(context["scene_metadata_path"])).expanduser().resolve()
    scene_metadata = json.loads(scene_metadata_path.read_text(encoding="utf-8"))
    contact_selection = resolve_physical_contact_profile(plan, scene_metadata)
    runtime_profile_selection = resolve_mujoco_runtime_profile(plan)
    initial_motion = output_dir / "segment_00_sonic.pkl"
    summary = generate_task_sonic_segment_motion(
        task_plan=plan,
        segment_index=0,
        output_motion_file=initial_motion,
        planner_path=args.planner,
        provider=args.provider,
        gripper_closure=(0.0, 0.0),
    )
    manifest = {
                "source_target": str(source_target),
                "task_plan_file": str(target),
                "task_id": str(context["task_id"]),
                "language_prompt": str(context.get("language_prompt") or context["task_id"]),
                "scene_mjcf_path": str(context["scene_mjcf_path"]),
                "source_scene_mjcf_path": str(context["source_scene_mjcf_path"]),
                "scene_metadata_path": str(context["scene_metadata_path"]),
                "runtime_scene_validation": runtime_scene_summary,
                **contact_selection,
                **runtime_profile_selection,
                "segment_count": len(plan["segments"]),
                "ik_segment_count": sum(
                    str(item["segment_type"]) == "ik" for item in plan["segments"]
                ),
                "initial_motion_file": str(initial_motion),
                "initial_motion_duration_s": float(summary["sonic_report"]["duration_s"]),
            }
    if args.manifest is not None:
        manifest_path = args.manifest.expanduser().resolve()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
