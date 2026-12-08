#!/usr/bin/env python3
"""Run one binding draft through the existing collision/physics backend.

This is a calibration contact preview, not a task-success rollout.  For an
interaction whose symbolic precondition says a hand is holding an object, the
preview closes that hand while empty and records the missing payload in
provenance.  Robot/object state is still evolved only by the existing
low-level motion tracker and MuJoCo contacts.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
    load_interactive_task_segment_plan,
)
from humanoidverse.task_generation.export_adapter import (
    build_backend_project_snapshot,
    build_existing_task_export,
    write_backend_project_snapshot,
    write_existing_task_export,
)
from humanoidverse.task_generation.interaction_binding_authoring import (
    load_authoring_draft,
    publish_authoring_geometry,
    save_authoring_draft,
)
from humanoidverse.task_generation.interaction_registry import InteractionRegistry
from humanoidverse.task_generation.scene_graph import SceneGraph
from humanoidverse.task_generation.schemas import (
    FailureCode,
    InteractionTemplate,
    SceneInstance,
    SemanticTask,
    TaskGenerationError,
)
from humanoidverse.task_generation.symbolic_state import SymbolicState
from humanoidverse.task_generation.task_compiler import (
    compile_semantic_task,
    compiled_task_summary,
)
from scripts.collect_g1_interactive_task_rollouts import (
    detect_onnx_providers,
    resolve_gpus,
)
from scripts.validate_g1_lowlevel_receding_v2_deployment import (
    DEFAULT_V2_CHECKPOINT,
)


DEFAULT_INTERACTIONS = REPO_ROOT / "data/g1_task_generation/interactions"
DEFAULT_BINDINGS = (
    REPO_ROOT
    / "data/g1_interactive_ik_projects/shared/global_object_keypoint_bindings_g1.json"
)
DEFAULT_TRACKING_PYTHON = Path(sys.executable)
V2_LOWLEVEL_POLICY_ABI = "g1_spatial_receding_horizon_v2"
V2_ROLLOUT_LAUNCHER = REPO_ROOT / "run_g1_interactive_task_rollout_v2.sh"


def _configure_v2_preview_policy(env: dict[str, str]) -> dict[str, Any]:
    """Pin calibration preview to the fail-closed V2 rollout contract."""

    checkpoint = Path(
        env.get("CHECKPOINT_PATH", str(DEFAULT_V2_CHECKPOINT))
    ).expanduser().resolve()
    env["CHECKPOINT_PATH"] = str(checkpoint)
    env["G1_LOWLEVEL_POLICY_ABI_EXPECTED"] = V2_LOWLEVEL_POLICY_ABI
    env["MOTION_TIME_ADVANCE_ENABLED"] = "false"
    env["G1_MUJOCO_SIM_FPS"] = "400"
    env["G1_MUJOCO_CONTROL_DECIMATION"] = "8"
    env["G1_HARDWARE_ANKLE_LIMITS_ENABLED"] = "true"
    env["POLICY_CONTROL_GAINS_SOURCE"] = "checkpoint"
    return {
        "abi": V2_LOWLEVEL_POLICY_ABI,
        "checkpoint": str(checkpoint),
        "rollout_launcher": str(V2_ROLLOUT_LAUNCHER),
        "tracker_window_horizon": 10,
        "tracker_window_includes_current": True,
        "tracker_reference_dt_s": 0.02,
        "deployment_motion_time_advance": False,
        "simulation_fps": 400,
        "control_decimation": 8,
        "control_dt_s": 0.02,
        "hardware_ankle_limits_enabled": True,
        "policy_control_gains_source": "checkpoint",
    }


def _configure_preview_acceleration(
    env: dict[str, str],
    *,
    gpu_spec: str,
    auto_gpu_min_free_mib: int,
) -> dict[str, Any]:
    """Select one free render GPU without changing physics or policy semantics."""

    # Keep the UI, preparation and rollout child inside one validated runtime,
    # exactly as the Digua interactive calibration preview does. A stale
    # caller-level G1_TRACKING_PYTHON must not select a different MuJoCo/ORT
    # implementation for the child process.
    tracking_python = Path(sys.executable).resolve()
    env["G1_TRACKING_PYTHON"] = str(tracking_python)
    selected_gpus, inventory = resolve_gpus(
        gpu_spec,
        workers=1,
        auto_min_free_mib=auto_gpu_min_free_mib,
    )
    selected_gpu = selected_gpus[0] if selected_gpus else None
    providers = detect_onnx_providers(tracking_python)
    requested_sonic_provider = str(env.get("G1_SONIC_PROVIDER", "auto")).lower()
    if requested_sonic_provider not in {"auto", "cpu", "cuda"}:
        raise ValueError(
            "G1_SONIC_PROVIDER must be auto, cpu, or cuda; got "
            f"{requested_sonic_provider!r}"
        )
    cuda_ort_available = "CUDAExecutionProvider" in providers
    if requested_sonic_provider == "cuda" and not cuda_ort_available:
        raise RuntimeError(
            "GPU SONIC was requested, but the preview Python has no "
            f"CUDAExecutionProvider; available providers are {providers}"
        )
    sonic_provider = (
        requested_sonic_provider
        if requested_sonic_provider != "auto"
        else "cuda" if selected_gpu is not None and cuda_ort_available else "cpu"
    )
    env["G1_SONIC_PROVIDER"] = sonic_provider
    # Colored finite differences preserve the dense solver result on
    # whole-body lifted-foot phases while avoiding most redundant residual
    # evaluations. The analytic path remains available for explicit
    # diagnostics, but is not safe as the physical-preview default yet.
    env["G1_PHASE_DENSE_IK_JACOBIAN_MODE"] = (
        "colored_kinematic_finite_difference"
    )
    env["G1_INTERACTIVE_PARALLEL_VIDEO_RENDER"] = "true"
    gl_backend = env.setdefault("MUJOCO_GL", "egl")
    if gl_backend in ("egl", "osmesa"):
        env.setdefault("PYOPENGL_PLATFORM", gl_backend)
    else:
        env.pop("PYOPENGL_PLATFORM", None)
    # Preserve the validated low-level reduction order. Although four threads
    # benchmarks slightly faster in isolation, small floating-point changes can
    # amplify through long contact rollouts.
    env.setdefault("GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS", "8")
    env.setdefault("GROOT_LOWLEVEL_ORT_INTER_OP_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    selected_record = next(
        (
            item
            for item in inventory
            if str(item.get("index")) == str(selected_gpu)
        ),
        None,
    )
    if selected_gpu is not None and gl_backend == "egl":
        env["CUDA_VISIBLE_DEVICES"] = str(selected_gpu)
        # MuJoCo EGL enumerates physical devices independently from CUDA's
        # remapped visible-device index, matching the batch rollout contract.
        env["MUJOCO_EGL_DEVICE_ID"] = str(selected_gpu)
    return {
        "requested_gpu": gpu_spec,
        "selected_gpu": selected_gpu,
        "selected_gpu_record": selected_record,
        "onnxruntime_providers": providers,
        "sonic_provider": sonic_provider,
        "lowlevel_policy_provider": "CPUExecutionProvider",
        "physics_provider": "MuJoCo CPU",
        "render_provider": (
            f"MuJoCo {gl_backend} GPU" if selected_gpu is not None and gl_backend == "egl" else f"MuJoCo {gl_backend}"
        ),
        "parallel_video_render": True,
        "dense_ik_jacobian_mode": "colored_kinematic_finite_difference",
        "duplicate_training_recorder": False,
    }


def _write_isolated_scene_instance(
    source_path: Path,
    candidate_root: Path,
    *,
    removed_world_bodies: tuple[str, ...],
    removed_scene_objects: tuple[str, ...],
    clear_tables: bool,
) -> Path:
    """Create an initialization-only scene copy for an isolated preview."""

    payload = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    base_scene = payload["base_scene"]
    source_xml = Path(base_scene["mjcf_path"]).expanduser().resolve()
    source_metadata = Path(base_scene["metadata_path"]).expanduser().resolve()

    tree = ET.parse(source_xml)
    worldbody = tree.getroot().find("worldbody")
    if worldbody is None:
        raise ValueError(f"Scene has no worldbody: {source_xml}")
    existing = {
        str(body.get("name", "")): body for body in worldbody.findall("body")
    }
    missing = sorted(set(removed_world_bodies) - set(existing))
    if missing:
        raise ValueError(
            f"Cannot isolate scene; top-level world bodies are missing: {missing}"
        )
    for name in removed_world_bodies:
        worldbody.remove(existing[name])
    isolated_xml = candidate_root / "isolated_scene.xml"
    ET.indent(tree, space="  ")
    tree.write(isolated_xml, encoding="unicode")
    # Fail before rollout if a removed body is still referenced elsewhere.
    mujoco.MjModel.from_xml_path(str(isolated_xml))

    metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
    if clear_tables:
        metadata["tables"] = []
    scene_objects = metadata.setdefault("scene_graph", {}).setdefault("objects", [])
    removed = set(removed_scene_objects)
    metadata["scene_graph"]["objects"] = [
        item for item in scene_objects if str(item.get("name", "")) not in removed
    ]
    isolated_metadata = candidate_root / "isolated_scene_metadata.json"
    isolated_metadata.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    base_scene["mjcf_path"] = str(isolated_xml)
    base_scene["metadata_path"] = str(isolated_metadata)
    payload.setdefault("provenance", {})["isolated_preview"] = {
        "source_scene_instance": str(source_path),
        "removed_world_bodies": list(removed_world_bodies),
        "removed_scene_objects": list(removed_scene_objects),
        "tables_cleared": bool(clear_tables),
        "initialization_only": True,
    }
    isolated_instance = candidate_root / "isolated_scene_instance.yaml"
    isolated_instance.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return isolated_instance


def _filter_removed_object_frames(
    payload: dict[str, Any], removed_scene_objects: tuple[str, ...]
) -> None:
    removed = set(removed_scene_objects)
    if not removed:
        return
    payload["object_frames"] = [
        item
        for item in payload.get("object_frames", [])
        if str(item.get("name", "")) not in removed
    ]


def _has_authored_spatial_geometry(raw: dict[str, Any]) -> bool:
    phases = (
        [
            phase
            for segment in list(raw.get("sequence") or [])
            if str(segment.get("segment_type")) == "ik"
            for phase in list(segment.get("phases") or [])
        ]
        if raw.get("sequence") is not None
        else list((raw.get("manipulation") or {}).get("phases") or [])
    )
    return any(
        str(phase.get("type")) == "spatial"
        and (phase.get("targets") or phase.get("joint_posture_prior"))
        for phase in phases
    )


def _select_scene_argument(
    scene: SceneGraph, categories: tuple[str, ...], *, argument: str
) -> str:
    candidates = sorted(
        obj.name for obj in scene.instance.objects.values() if obj.category in categories
    )
    if len(candidates) != 1:
        raise TaskGenerationError(
            FailureCode.DEPENDENCY_AMBIGUOUS,
            f"Calibration preview needs one {argument} in categories "
            f"{list(categories)}, found {candidates}",
            stage="interaction_physics_preview",
            details={"argument": argument, "candidates": candidates},
        )
    return candidates[0]


def _seed_calibration_state(
    template: InteractionTemplate,
    arguments: dict[str, str],
    scene: SceneGraph,
) -> tuple[SymbolicState, tuple[str, ...]]:
    state = SymbolicState()
    for obj in scene.instance.objects.values():
        if obj.support is not None:
            state.object_support[obj.name] = obj.support
        if obj.initial_state in {"open", "closed"}:
            state.articulation_state[obj.name] = obj.initial_state
    empty_closed_hands: list[str] = []
    for predicate in (item.bind(arguments) for item in template.preconditions):
        args = predicate.arguments
        if predicate.predicate == "holding":
            state.holding[args["hand"]] = args["object"]
            empty_closed_hands.append(args["hand"])
        elif predicate.predicate == "hand_free":
            state.holding[args["hand"]] = None
        elif predicate.predicate == "object_not_held":
            for side, held in state.holding.items():
                if held == args["object"]:
                    state.holding[side] = None
        elif predicate.predicate in {"open", "closed"}:
            state.articulation_state[args["object"]] = predicate.predicate
        elif predicate.predicate == "pressed":
            state.pressed_objects.add(args["object"])
        elif predicate.predicate == "reachable":
            state.reachable_objects.add(args["object"])
        elif predicate.predicate == "robot_in":
            state.robot_region = args["region"]
        else:
            raise TaskGenerationError(
                FailureCode.SYMBOLIC_PRECONDITION_FAILED,
                f"Calibration preview cannot safely synthesize {predicate.to_dict()}",
                stage="interaction_physics_preview",
            )
    return state, tuple(sorted(set(empty_closed_hands)))


def prepare_candidate_export(
    *,
    draft_path: Path,
    output_dir: Path,
    scene_instance_path: Path | None = None,
    phase_through: str | None = None,
    omit_empty_hand_setup: bool = False,
    removed_world_bodies: tuple[str, ...] = (),
    removed_scene_objects: tuple[str, ...] = (),
    clear_tables: bool = False,
) -> dict[str, Any]:
    """Create a disposable current-interaction export with explicit provenance."""

    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_root = output_dir / "candidate"
    interactions = candidate_root / "interactions"
    bindings = candidate_root / "global_object_keypoint_bindings_g1.json"
    interactions.mkdir(parents=True, exist_ok=True)
    for source in sorted(
        [*DEFAULT_INTERACTIONS.glob("*.yaml"), *DEFAULT_INTERACTIONS.glob("*.yml")]
    ):
        shutil.copy2(source, interactions / source.name)
    draft = load_authoring_draft(draft_path)
    shutil.copy2(Path(draft.get("binding_library_path", DEFAULT_BINDINGS)), bindings)
    candidate_draft = copy.deepcopy(draft)
    selected_scene_instance = (
        scene_instance_path.expanduser().resolve()
        if scene_instance_path is not None
        else Path(candidate_draft["scene_instance_path"]).expanduser().resolve()
    )
    if removed_world_bodies or removed_scene_objects or clear_tables:
        selected_scene_instance = _write_isolated_scene_instance(
            selected_scene_instance,
            candidate_root,
            removed_world_bodies=removed_world_bodies,
            removed_scene_objects=removed_scene_objects,
            clear_tables=clear_tables,
        )
    candidate_draft["scene_instance_path"] = str(selected_scene_instance)
    candidate_template_path = (
        interactions / Path(draft["interaction_template_path"]).name
    )
    shutil.copy2(Path(draft["interaction_template_path"]), candidate_template_path)
    candidate_draft_path = candidate_root / "current_authoring_draft.json"
    candidate_draft["interaction_template_path"] = str(candidate_template_path)
    candidate_draft["binding_library_path"] = str(bindings)
    candidate_draft["project_path"] = str(candidate_draft_path)
    candidate_draft.pop("last_publish", None)
    candidate_draft.pop("preview", None)
    save_authoring_draft(candidate_draft, candidate_draft_path)
    publish_authoring_geometry(
        candidate_draft,
        template_path=candidate_template_path,
        binding_library_path=bindings,
    )

    raw_template = yaml.safe_load(candidate_template_path.read_text(encoding="utf-8"))
    if not _has_authored_spatial_geometry(raw_template):
        raise TaskGenerationError(
            FailureCode.TEMPLATE_NOT_READY,
            "Collision preview needs at least one authored spatial binding/posture",
            stage="interaction_physics_preview",
            details={"template_id": draft["template_id"]},
        )
    raw_template["status"] = "ready"
    raw_template["required_authoring"] = []
    if phase_through is not None:
        if raw_template.get("sequence") is None:
            phases = list(raw_template["manipulation"]["phases"])
            matching = [index for index, item in enumerate(phases) if item.get("name") == phase_through]
            if len(matching) != 1:
                raise ValueError(
                    f"--phase-through must identify one phase, got {phase_through!r}: {matching}"
                )
            raw_template["manipulation"]["phases"] = phases[: matching[0] + 1]
        else:
            matches: list[tuple[int, int]] = []
            sequence = list(raw_template["sequence"])
            for segment_index, segment in enumerate(sequence):
                if str(segment.get("segment_type")) != "ik":
                    continue
                for phase_index, phase in enumerate(segment.get("phases") or []):
                    if phase.get("name") == phase_through:
                        matches.append((segment_index, phase_index))
            if len(matches) != 1:
                raise ValueError(
                    f"--phase-through must identify one phase, got {phase_through!r}: {matches}"
                )
            segment_index, phase_index = matches[0]
            sequence = sequence[: segment_index + 1]
            sequence[-1]["phases"] = list(sequence[-1]["phases"])[: phase_index + 1]
            raw_template["sequence"] = sequence

    scene = SceneGraph(SceneInstance.from_path(selected_scene_instance))
    template = InteractionTemplate.from_dict(
        raw_template, source_path=str(candidate_template_path)
    )
    arguments = {key: str(value) for key, value in template.parameters.items()}
    arguments["template"] = template.template_id
    if draft["object_argument"] == "object":
        arguments["object"] = str(draft["object_name"])
    else:
        arguments[str(draft["object_argument"])] = str(draft["object_name"])
        arguments["object"] = _select_scene_argument(
            scene, (template.object_category,), argument="object"
        )
    for argument, categories in template.argument_categories.items():
        if argument not in arguments:
            arguments[argument] = _select_scene_argument(
                scene, categories, argument=argument
            )

    initial_state, empty_closed_hands = _seed_calibration_state(
        template, arguments, scene
    )
    if empty_closed_hands and not omit_empty_hand_setup:
        prefix = [
            {
                "type": "close_hand",
                "name": "calibration_empty_hand_close",
                "duration_s": 1.0,
                "hands": {
                    "left": "closed" if "left" in empty_closed_hands else "hold",
                    "right": "closed" if "right" in empty_closed_hands else "hold",
                },
            }
        ]
        if raw_template.get("sequence") is None:
            raw_template["manipulation"]["phases"] = (
                prefix + list(raw_template["manipulation"]["phases"])
            )
        else:
            first_ik = next(
                segment
                for segment in raw_template["sequence"]
                if str(segment.get("segment_type")) == "ik"
            )
            first_ik["phases"] = prefix + list(first_ik["phases"])
    candidate_template_path.write_text(
        yaml.safe_dump(raw_template, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    task_path = candidate_root / "calibration_contact_preview_task.yaml"
    task_payload = {
        "schema": "g1_semantic_task_v1",
        "id": f"calibration_contact_preview_{template.template_id}",
        "scene_instance": str(Path(draft["scene_instance_path"]).resolve()),
        "steps": [{"op": template.semantic.value, **arguments}],
    }
    task_path.write_text(
        yaml.safe_dump(task_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    task = SemanticTask.from_path(task_path)
    registry = InteractionRegistry.from_paths(interactions, bindings)
    compiled = compile_semantic_task(
        task, scene, registry, initial_symbolic_state=initial_state
    )
    backend_path = candidate_root / "calibration.backend_project.json"
    backend_project = build_backend_project_snapshot(
        compiled, repo_root=REPO_ROOT, project_path=backend_path
    )
    _filter_removed_object_frames(backend_project, removed_scene_objects)
    write_backend_project_snapshot(backend_project, backend_path)
    export = build_existing_task_export(
        compiled, repo_root=REPO_ROOT, backend_project_path=backend_path
    )
    export["execution_context"]["calibration_contact_preview_only"] = True
    export["execution_context"][
        "allow_route_goal_collision_for_calibration_preview"
    ] = True
    export["execution_context"]["empty_closed_hands"] = list(empty_closed_hands)
    export["generator_provenance"]["calibration_contact_preview_only"] = True
    export["generator_provenance"]["physical_task_success"] = None
    frames = export["execution_context"]["scene_object_pose_contract"]["object_frames"]
    export["execution_context"]["scene_object_pose_contract"]["object_frames"] = [
        item
        for item in frames
        if str(item.get("name", "")) not in set(removed_scene_objects)
    ]
    for segment in export["segments"]:
        if segment.get("segment_type") == "ik":
            segment["ik_plan"]["objects_at_authoring_time"] = [
                item
                for item in segment["ik_plan"]["objects_at_authoring_time"]
                if str(item.get("name", "")) not in set(removed_scene_objects)
            ]
    generated = candidate_root / "interactive_task_segments.json"
    write_existing_task_export(export, generated)
    validated = load_interactive_task_segment_plan(generated)
    return {
        "generated_task": str(generated),
        "candidate_root": str(candidate_root),
        "empty_closed_hands": list(empty_closed_hands),
        "calibration_contact_preview_only": True,
        "runtime_schema": validated["schema"],
        "compile": compiled_task_summary(compiled),
        "scene_instance": str(selected_scene_instance),
        "phase_through": phase_through,
        "isolated_scene": bool(
            removed_world_bodies or removed_scene_objects or clear_tables
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--scene-instance", type=Path)
    parser.add_argument("--phase-through")
    parser.add_argument("--omit-empty-hand-setup", action="store_true")
    parser.add_argument("--remove-world-body", action="append", default=[])
    parser.add_argument("--remove-scene-object", action="append", default=[])
    parser.add_argument("--clear-tables", action="store_true")
    parser.add_argument(
        "--gpu",
        default=os.environ.get("G1_INTERACTION_PREVIEW_GPU", "auto"),
        help="auto, none, or one physical GPU index used for EGL rendering",
    )
    parser.add_argument(
        "--auto-gpu-min-free-mib",
        type=int,
        default=int(os.environ.get("G1_INTERACTION_PREVIEW_GPU_MIN_FREE_MIB", "4096")),
    )
    args = parser.parse_args()
    if args.auto_gpu_min_free_mib < 0:
        raise ValueError("--auto-gpu-min-free-mib must be non-negative")
    preview_started = time.monotonic()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else REPO_ROOT
        / "logs_eval/interaction_binding_physics_preview"
        / f"{args.draft.stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    try:
        prepared = prepare_candidate_export(
            draft_path=args.draft.expanduser().resolve(),
            output_dir=output_dir,
            scene_instance_path=args.scene_instance,
            phase_through=args.phase_through,
            omit_empty_hand_setup=args.omit_empty_hand_setup,
            removed_world_bodies=tuple(args.remove_world_body),
            removed_scene_objects=tuple(args.remove_scene_object),
            clear_tables=args.clear_tables,
        )
    except TaskGenerationError as exc:
        print(
            json.dumps({"ok": False, "failure": exc.to_dict()}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    candidate_ready = time.monotonic()
    if args.compile_only:
        print(json.dumps({"ok": True, **prepared}, ensure_ascii=False))
        return 0

    rollout_dir = output_dir / "rollout"
    log_path = output_dir / "physics_preview.log"
    env = dict(os.environ)
    env["G1_INTERACTIVE_ROLLOUT_OUTPUT_DIR"] = str(rollout_dir)
    env.setdefault("G1_INTERACTIVE_RENDER_VIDEO", "true")
    # The workbench consumes the renderer-free MuJoCo replay below, not the
    # training recorder payload.  Disabling the duplicate per-tick recorder is
    # preview-only and leaves regular rollout/data-collection defaults intact.
    env["GROOT_SPATIAL_ROLLOUT_RECORD"] = "false"
    lowlevel_policy = _configure_v2_preview_policy(env)
    acceleration = _configure_preview_acceleration(
        env,
        gpu_spec=args.gpu,
        auto_gpu_min_free_mib=args.auto_gpu_min_free_mib,
    )
    acceleration_path = output_dir / "acceleration.json"
    acceleration["lowlevel_policy"] = lowlevel_policy
    acceleration_path.write_text(
        json.dumps(acceleration, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rollout_started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as stream:
        stream.write(
            "[physics-preview] acceleration="
            + json.dumps(acceleration, ensure_ascii=False)
            + "\n"
        )
        stream.flush()
        completed = subprocess.run(
            [
                str(V2_ROLLOUT_LAUNCHER),
                prepared["generated_task"],
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    rollout_finished = time.monotonic()
    result = {
        "ok": completed.returncode == 0,
        **prepared,
        "rollout_dir": str(rollout_dir),
        "video": str(rollout_dir / "actual_third_person_ego.mp4"),
        "log": str(log_path),
        "returncode": completed.returncode,
        "lowlevel_policy": lowlevel_policy,
        "acceleration": acceleration,
        "timing": {
            "candidate_export_s": candidate_ready - preview_started,
            "rollout_and_render_s": rollout_finished - rollout_started,
            "total_s": rollout_finished - preview_started,
        },
    }
    print(json.dumps(result, ensure_ascii=False))
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
