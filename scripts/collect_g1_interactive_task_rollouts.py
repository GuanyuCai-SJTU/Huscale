#!/usr/bin/env python3
"""Batch physical rollouts for human-authored interactive G1 task exports.

The worker process is the authoritative single-task launcher
``run_g1_interactive_task_rollout.sh``.  This driver only schedules isolated
attempts, assigns CPU/GPU resources and records an honest artifact manifest.
It does not add a controller, compensation path, or success heuristic.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SINGLE_ROLLOUT = REPO_ROOT / "run_g1_interactive_task_rollout.sh"
PREPARE_ROLLOUT = REPO_ROOT / "scripts/prepare_g1_interactive_task_rollout.py"
DEFAULT_SONIC_PLANNER = Path(
    os.environ.get(
        "G1_SONIC_PLANNER_PATH",
        REPO_ROOT / "models" / "gear-sonic" / "planner_sonic.onnx",
    )
)
SUPPORTED_SCHEMAS = {
    "g1_interactive_task_segments_v1",
    "g1_interactive_ik_project_v1",
}
GROUNDED_DEFAULT_POSE_RECOVERY_MODE = (
    "phase_start_xy_yaw_grounded_shared_dof_v1"
)
# Bump this if classify_attempt or its success semantics change.  Legacy
# batch_attempt records from the same classifier have no explicit version.
CLASSIFICATION_SCHEMA_VERSION = 1


def _runtime_failure_evidence(output_dir: Path, *, timed_out: bool = False) -> dict[str, Any]:
    """Map known backend diagnostics onto the shared failure taxonomy.

    This only classifies text emitted by the existing planner/runtime. It does
    not change a reference, gate, controller, or physical state.
    """

    if timed_out:
        return {
            "code": "ROLLOUT_FAILED",
            "stage": "physical_rollout",
            "message": "Physical rollout exceeded its configured timeout",
        }
    text = ""
    source: Path | None = None
    for candidate in (
        output_dir / "batch_console.log",
        output_dir / "runtime.log",
        output_dir / "preflight_console.log",
    ):
        if not candidate.is_file():
            continue
        source = candidate
        try:
            text += candidate.read_text(encoding="utf-8", errors="replace")[-200_000:]
        except OSError:
            continue
    mappings = (
        (
            ("is not a .onnx file", "Selected checkpoint is missing"),
            "SCHEMA_VALIDATION_FAILED",
            "launcher",
        ),
        (
            ("route start lies inside", "generated root enters the nominal", "No collision-aware route"),
            "NAVIGATION_UNREACHABLE",
            "motion_planning",
        ),
        (
            ("did not enter a terminal stand", "terminal stand before the IK handoff"),
            "REF_SEAM_FAILED",
            "motion_planning",
        ),
        (("IK endpoint", "endpoint IK", "endpoint_ik"), "IK_ENDPOINT_FAILED", "motion_planning"),
        (("dense IK", "dense_ik"), "IK_DENSE_PATH_FAILED", "motion_planning"),
        (("ground collision", "ground_collision"), "GROUND_COLLISION_FAILED", "motion_planning"),
        (("reference seam", "REF seam", "seam check"), "REF_SEAM_FAILED", "motion_planning"),
    )
    for needles, code, stage in mappings:
        if any(needle.lower() in text.lower() for needle in needles):
            matching_lines = [
                line.strip()
                for line in text.splitlines()
                if any(needle.lower() in line.lower() for needle in needles)
            ]
            return {
                "code": code,
                "stage": stage,
                "message": matching_lines[-1] if matching_lines else code,
                "source": str(source) if source is not None else None,
            }
    return {
        "code": "ROLLOUT_FAILED",
        "stage": "physical_rollout",
        "message": "Rollout backend exited without a complete replay artifact",
        "source": str(source) if source is not None else None,
    }


@dataclass(frozen=True)
class RolloutJob:
    index: int
    source: str
    source_sha256: str
    task_label: str
    attempt: int
    seed: int
    gpu: str | None
    output_dir: str


def iter_scheduled_jobs(
    jobs,
    function,
    *,
    workers,
    gpu_slots=None,
    initial_start_stagger_s=0.0,
):
    """Yield (assigned job, completed Future), dispatching only to free slots.

    Slot routing is opt-in. A job's seed/export/output never changes when it
    moves to an idle GPU. No queued task can occupy a thread waiting for a GPU.
    A failed Future releases its slot as well; the caller owns error reporting.
    """
    if workers <= 0 or (gpu_slots is not None and len(gpu_slots) != workers):
        raise ValueError("workers must be positive and match the GPU slot count")
    pending_jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {}

        def submit_next(slot):
            job = next(pending_jobs, None)
            if job is None:
                return
            assigned = replace(job, gpu=slot) if gpu_slots is not None else job
            pending[executor.submit(function, assigned)] = (assigned, slot)

        initial_slots = gpu_slots if gpu_slots is not None else [None] * workers
        for slot_index, slot in enumerate(initial_slots):
            submit_next(slot)
            # Initial imports, CUDA/ORT context construction and scene loading
            # amplify one another when every worker starts at once.  Stagger
            # only the first admission wave; steady-state replacements still
            # enter immediately when their exact slot becomes free.
            if initial_start_stagger_s > 0.0 and slot_index + 1 < len(initial_slots):
                time.sleep(initial_start_stagger_s)
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                job, slot = pending.pop(future)
                submit_next(slot)
                yield job, future


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def validate_task_export_motion_contract(path: str | Path) -> None:
    """Reject the known unsafe door-recovery export before a rollout starts.

    A stale collection snapshot used to erase ``default_pose_recovery_mode``
    whenever the other hand carried an object.  The remaining authoring-time
    relative joint prior is not a valid runtime recovery target: for task4 it
    drives the left hand across the torso after opening the door.  Validate
    the executable JSON itself, rather than trusting the source checkout, so
    a previously generated bad scene pool cannot silently be reused.
    """

    source = Path(path)
    payload = _read_json(source)
    if payload.get("schema") != "g1_interactive_task_segments_v1":
        return
    for segment in payload.get("segments", []):
        if not isinstance(segment, dict) or segment.get("segment_type") != "ik":
            continue
        object_names = {
            str(name).lower()
            for name in segment.get("interaction_object_names", [])
        }
        plan = segment.get("ik_plan", {})
        phases = plan.get("phases", []) if isinstance(plan, dict) else []
        has_door_target = any("door" in name for name in object_names)
        if not has_door_target:
            for phase in phases:
                for target in phase.get("keypoints", {}).values():
                    if (
                        isinstance(target, dict)
                        and str(target.get("object_category", "")).lower()
                        == "door"
                    ):
                        has_door_target = True
                        break
                if has_door_target:
                    break
        if not has_door_target:
            continue
        for phase in phases:
            if not isinstance(phase, dict):
                continue
            keypoints = phase.get("keypoints", {})
            all_keypoints_inactive = bool(keypoints) and all(
                not bool(target.get("active", False))
                for target in keypoints.values()
                if isinstance(target, dict)
            )
            prior = phase.get("joint_posture_prior")
            is_relative_recovery = bool(
                all_keypoints_inactive
                and isinstance(prior, dict)
                and prior.get("representation")
                == "phase_start_relative_full_dof_delta"
            )
            if not is_relative_recovery:
                continue
            mode = phase.get("default_pose_recovery_mode")
            if mode != GROUNDED_DEFAULT_POSE_RECOVERY_MODE:
                raise ValueError(
                    "Unsafe door recovery export: "
                    f"{source} segment={segment.get('segment_id')} "
                    f"phase={phase.get('name')} keeps an authoring-relative "
                    "joint prior but is missing the grounded shared-default "
                    "recovery contract. Rebuild the scene with the current "
                    "interaction compiler before collecting data."
                )


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _task_label(path: Path, payload: dict[str, Any]) -> str:
    context = payload.get("execution_context", {})
    candidates = [
        context.get("task_id") if isinstance(context, dict) else None,
        payload.get("task_id"),
        path.parent.parent.name if path.parent.name == "outputs" else path.parent.name,
        path.stem,
    ]
    raw = next((str(item).strip() for item in candidates if str(item or "").strip()), "task")
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return label or "task"


def discover_targets(inputs: Iterable[str | Path]) -> list[Path]:
    """Resolve files or directories without executing project code.

    For a directory, canonical physical exports are preferred.  A composition
    project is selected only when that task directory has no exported plan.
    """

    found: list[Path] = []
    # A scene-pool manifest is already the builder's validated index of
    # canonical generated_task.json files.  Keep this fast path separate from
    # the generic directory/file validation below: reopening tens of thousands
    # of NAS JSON files before workers can start dominates collector startup.
    manifest_targets: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser().resolve()
        if path.is_file():
            # A completed STaG pool already contains the canonical generated
            # task paths.  Reading its manifest avoids an expensive recursive
            # NAS walk over thousands of scene directories at collector start.
            try:
                manifest = _read_json(path)
            except (OSError, ValueError, json.JSONDecodeError):
                manifest = None
            if isinstance(manifest, dict) and manifest.get("schema") == "g1_stag_scene_pool_v1":
                for record in manifest.get("records", []):
                    for target in record.get("targets", []):
                        # Keep the manifest's absolute path text intact.  A
                        # Path.resolve() here triggers a network realpath for
                        # every target on the NAS and defeats the fast path.
                        manifest_targets.append(Path(target).expanduser())
                continue
            found.append(path)
            continue
        if not path.is_dir():
            raise FileNotFoundError(f"Task export path does not exist: {path}")
        exports = sorted(path.rglob("outputs/interactive_task_segments.json"))
        exported_task_dirs = {item.parent.parent.resolve() for item in exports}
        # Deterministic generated suites (including STaG scene pools) keep the
        # canonical physical export beside the scene snapshot. Prefer an
        # editor export if both layouts exist for the same task directory.
        generated = [
            item
            for item in sorted(path.rglob("generated_task.json"))
            if item.parent.resolve() not in exported_task_dirs
        ]
        exported_task_dirs.update(item.parent.resolve() for item in generated)
        projects = [
            item
            for item in sorted(path.rglob("task_composition_project.json"))
            if item.parent.resolve() not in exported_task_dirs
        ]
        physical_exports = [*exports, *generated]
        found.extend(physical_exports or projects)
        if physical_exports:
            found.extend(projects)
    if manifest_targets:
        unique: list[Path] = []
        seen: set[Path] = set()
        for resolved in manifest_targets:
            if resolved in seen:
                continue
            # The builder writes the manifest only after all target exports
            # are complete.  Do not stat every target here: on the remote NAS
            # that turns a cheap index read into tens of thousands of blocking
            # metadata requests before any GPU worker can start.
            seen.add(resolved)
            unique.append(resolved)
        if not unique:
            raise ValueError("No interactive task export was found in scene-pool manifest")
        return unique

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in found:
        resolved = path.resolve()
        if resolved in seen:
            continue
        payload = _read_json(resolved)
        schema = str(payload.get("schema", ""))
        if schema not in SUPPORTED_SCHEMAS:
            raise ValueError(
                f"Unsupported task export schema {schema!r} in {resolved}; "
                f"expected one of {sorted(SUPPORTED_SCHEMAS)}"
            )
        seen.add(resolved)
        unique.append(resolved)
    if not unique:
        raise ValueError("No interactive task export was found")
    return unique


def _query_gpus() -> list[dict[str, Any]]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    result = subprocess.run(
        [
            executable,
            "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return []
    records: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) != 6:
            continue
        try:
            records.append(
                {
                    "index": parts[0],
                    "name": parts[1],
                    "memory_total_mib": int(parts[2]),
                    "memory_free_mib": int(parts[3]),
                    "utilization_gpu_percent": int(parts[4]),
                    "utilization_memory_percent": int(parts[5]),
                }
            )
        except ValueError:
            continue
    return records


def resolve_gpus(
    spec: str, *, workers: int | None, auto_min_free_mib: int = 0
) -> tuple[list[str], list[dict[str, Any]]]:
    inventory = _query_gpus()
    requested = str(spec).strip().lower()
    if requested in {"", "none", "cpu"}:
        return [], inventory
    if requested == "auto":
        ranked = sorted(
            (
                item
                for item in inventory
                if int(item["memory_free_mib"]) >= int(auto_min_free_mib)
            ),
            key=lambda item: item["memory_free_mib"],
            reverse=True,
        )
        limit = len(ranked) if workers is None else max(1, workers)
        return [str(item["index"]) for item in ranked[:limit]], inventory
    selected = [item.strip() for item in spec.split(",") if item.strip()]
    if not selected:
        raise ValueError("--gpus must be auto, none, or a comma-separated GPU list")
    known = {str(item["index"]) for item in inventory}
    missing = [item for item in selected if known and item not in known]
    if missing:
        raise ValueError(f"Requested GPU indices are not present: {missing}")
    return selected, inventory


def detect_onnx_providers(python: Path) -> list[str]:
    result = subprocess.run(
        [
            str(python),
            "-c",
            "import json,onnxruntime as ort; print(json.dumps(ort.get_available_providers()))",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Cannot inspect ONNX Runtime providers with {python}: {result.stderr.strip()}"
        )
    return list(json.loads(result.stdout.strip().splitlines()[-1]))


def build_jobs(
    targets: list[Path],
    *,
    attempts: int,
    base_seed: int,
    gpus: list[str],
    run_root: Path,
    source_seeds: dict[str, int] | None = None,
) -> list[RolloutJob]:
    if source_seeds is not None:
        if set(source_seeds) != {str(p.resolve()) for p in targets}:
            raise ValueError('Source seed map must cover exactly the selected targets')
        if any(type(seed) is not int or seed < 0 for seed in source_seeds.values()):
            raise ValueError('Source seeds must be non-negative integers')
    jobs: list[RolloutJob] = []
    index = 0
    labels_seen: dict[str, int] = {}
    for target in targets:
        payload = _read_json(target)
        base_label = _task_label(target, payload)
        duplicate = labels_seen.get(base_label, 0)
        labels_seen[base_label] = duplicate + 1
        label = base_label if duplicate == 0 else f"{base_label}_{duplicate:02d}"
        source_hash = _sha256(target)
        for attempt in range(attempts):
            gpu = gpus[index % len(gpus)] if gpus else None
            seed = (source_seeds[str(target.resolve())] + attempt
                    if source_seeds is not None else int(base_seed) + index)
            jobs.append(
                RolloutJob(
                    index=index,
                    source=str(target),
                    source_sha256=source_hash,
                    task_label=label,
                    attempt=attempt,
                    seed=seed,
                    gpu=gpu,
                    output_dir=str(run_root / label / f"attempt_{attempt:03d}_seed_{seed}"),
                )
            )
            index += 1
    return jobs


def _rollout_metadata(output_dir: Path) -> tuple[Path | None, dict[str, Any] | None]:
    candidates = sorted((output_dir / "rollout").glob("*.json"))
    if not candidates:
        return None, None
    path = candidates[-1]
    try:
        return path, _read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return path, None


def _phase_planning_evidence(output_dir: Path) -> dict[str, Any]:
    """Summarize optional per-phase timing without affecting rollout validity."""

    runtime_dirs = [
        path
        for path in (output_dir / "runtime", output_dir / "rollout" / "runtime")
        if path.is_dir()
    ]
    records: list[dict[str, Any]] = []
    generation_paths = sorted(
        {
            path
            for runtime_dir in runtime_dirs
            for path in runtime_dir.glob("segment_*_phase_*_generation_*.json")
        }
    )
    for path in generation_paths:
        try:
            payload = _read_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        performance = payload.get("performance")
        if not isinstance(performance, dict):
            continue
        records.append(
            {
                "file": str(path),
                "phase_index": payload.get("phase_index"),
                "phase_name": payload.get("phase_name"),
                "wall_planning_time_s": performance.get("wall_planning_time_s"),
                "endpoint_ik_s": performance.get("endpoint_ik_s"),
                "functional_pregrasp_ik_s": performance.get(
                    "functional_pregrasp_ik_s"
                ),
                "dense_50hz_ik_s": performance.get("dense_50hz_ik_s"),
                "dense_ik_frame_count": performance.get("dense_ik_frame_count"),
                "dense_ik_total_nfev": performance.get("dense_ik_total_nfev"),
                "dense_ik_mean_nfev": performance.get("dense_ik_mean_nfev"),
                "dense_ik_max_observed_nfev": performance.get(
                    "dense_ik_max_observed_nfev"
                ),
                "dense_ik_total_residual_evaluations": performance.get(
                    "dense_ik_total_residual_evaluations"
                ),
                "dense_ik_mean_residual_evaluations": performance.get(
                    "dense_ik_mean_residual_evaluations"
                ),
                "ik_backend": performance.get("ik_backend"),
                "gpu_jacobian_batch_count": performance.get("gpu_jacobian_batch_count", 0),
            }
        )
    planning_seconds = sum(
        float(item.get("wall_planning_time_s") or 0.0) for item in records
    )
    return {
        "available": bool(records),
        "spatial_generation_count": len(records),
        "compensation_generation_count": len(
            {
                path
                for runtime_dir in runtime_dirs
                for path in runtime_dir.glob(
                    "segment_*_phase_*_compensation_*.json"
                )
            }
        ),
        "wall_planning_time_s": planning_seconds,
        "generations": records,
    }


def classify_attempt(
    *, returncode: int, output_dir: Path, require_ego_rgb: bool = False
) -> tuple[str, bool, dict[str, Any]]:
    """Classify artifacts without inventing a task-specific success gate."""

    replay = output_dir / "actual_replay.npz"
    metadata_path, metadata = _rollout_metadata(output_dir)
    contains_ego_rgb = bool(metadata.get("contains_real_ego_rgb", False)) if metadata else False
    payload_validation: dict[str, Any] = {"checked": False, "passed": True}
    if require_ego_rgb and metadata_path is not None and metadata is not None:
        rollout_npz = metadata_path.with_suffix(".npz")
        payload_validation = {
            "checked": True,
            "passed": False,
            "rollout_npz": str(rollout_npz),
        }
        try:
            with np.load(rollout_npz, allow_pickle=False) as payload:
                required = {
                    "image_ego_view",
                    "future_dif_local_key_pos",
                    "future_local_key_pos",
                    "future_local_key_rot",
                    "extra_control_target_q",
                }
                object_state_fields = {
                    "scene_object_qpos",
                    "scene_object_qvel",
                }
                articulated_state_fields = {
                    "scene_articulated_joint_qpos",
                    "scene_articulated_joint_qvel",
                    "scene_articulated_body_xpos",
                    "scene_articulated_body_xquat_wxyz",
                }
                object_declared = bool(metadata.get("scene_object_names", []))
                articulated_declared = bool(
                    metadata.get("scene_articulated_joint_names", [])
                )
                if object_declared:
                    required.update(object_state_fields)
                if articulated_declared:
                    required.update(articulated_state_fields)
                if not object_declared and not articulated_declared:
                    if object_state_fields.issubset(payload.files):
                        required.update(object_state_fields)
                    elif articulated_state_fields.issubset(payload.files):
                        required.update(articulated_state_fields)
                    else:
                        raise ValueError(
                            "rollout has neither complete free-object state nor "
                            "complete articulated-object state"
                        )
                missing = sorted(required.difference(payload.files))
                if missing:
                    raise ValueError(f"missing rollout fields: {missing}")
                expected_steps = int(metadata.get("num_steps", -1))
                cached_images = np.asarray(payload["image_ego_view"])
                lengths = {key: int((cached_images if key == "image_ego_view" else payload[key]).shape[0]) for key in required}
                if expected_steps <= 0 or any(
                    length != expected_steps for length in lengths.values()
                ):
                    raise ValueError(
                        f"rollout field lengths {lengths} do not match {expected_steps}"
                    )
                images = cached_images
                if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
                    raise ValueError(
                        f"invalid image_ego_view shape/dtype: {images.shape} {images.dtype}"
                    )
                sample_indices = np.linspace(
                    0, images.shape[0] - 1, min(12, images.shape[0]), dtype=np.int64
                )
                samples = images[sample_indices]
                unique_samples = len(
                    {np.ascontiguousarray(frame).tobytes() for frame in samples}
                )
                baseline = samples[0].astype(np.int16, copy=False)
                maximum_change = max(
                    (
                        float(
                            np.abs(
                                frame.astype(np.int16, copy=False) - baseline
                            ).mean()
                        )
                        for frame in samples[1:]
                    ),
                    default=0.0,
                )
                if len(samples) > 1 and (unique_samples < 2 or maximum_change < 0.5):
                    raise ValueError(
                        "ego RGB is temporally frozen: "
                        f"unique={unique_samples}, max_mean_abs_diff={maximum_change:.6f}"
                    )
                payload_validation.update(
                    {
                        "passed": True,
                        "field_lengths": lengths,
                        "scene_state_families": [
                            family
                            for family, fields in (
                                ("free_object", object_state_fields),
                                ("articulated_object", articulated_state_fields),
                            )
                            if fields.issubset(payload.files)
                        ],
                        "image_shape": list(images.shape),
                        "image_dtype": str(images.dtype),
                        "sample_unique_frames": unique_samples,
                        "max_sample_mean_abs_diff": maximum_change,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            payload_validation["error"] = str(exc)
    artifacts_complete = bool(
        returncode == 0
        and replay.is_file()
        and metadata_path is not None
        and metadata is not None
        and (contains_ego_rgb or not require_ego_rgb)
        and bool(payload_validation["passed"])
    )
    physical_success: dict[str, Any] = {"available": False}
    if artifacts_complete:
        try:
            from humanoidverse.task_generation.physical_success import (
                evaluate_compiled_task_replay,
            )

            physical_success = evaluate_compiled_task_replay(output_dir)
        except Exception as exc:  # noqa: BLE001
            physical_success = {
                "available": False,
                "reason": "physical_success_evaluation_failed",
                "error": str(exc),
            }
    failure: dict[str, Any] | None = None
    if returncode != 0 or not artifacts_complete:
        failure = _runtime_failure_evidence(output_dir)
    elif physical_success.get("available") is True and physical_success.get("passed") is not True:
        terminal_check = physical_success.get("terminal_check", {})
        contract_type = str(
            terminal_check.get("type", "")
            if isinstance(terminal_check, dict)
            else ""
        )
        failure = {
            "code": (
                "PHYSICAL_GRASP_FAILED"
                if contract_type == "stable_grasp"
                else "PHYSICAL_PLACE_FAILED"
                if contract_type == "full_object_containment"
                else "PHYSICAL_MECHANISM_FAILED"
                if contract_type == "articulation_position"
                else "TASK_GOAL_NOT_SATISFIED"
            ),
            "stage": "physical_validation",
            "message": str(physical_success.get("reason", "Physical success contract was not satisfied")),
        }
    evidence = {
        "returncode": int(returncode),
        "replay": str(replay) if replay.is_file() else None,
        "rollout_metadata": str(metadata_path) if metadata_path else None,
        "recorder_success": metadata.get("success") if metadata else None,
        "finalize_reason": metadata.get("finalize_reason") if metadata else None,
        "num_steps": metadata.get("num_steps") if metadata else None,
        "recorder_metadata": metadata,
        "contains_real_ego_rgb": contains_ego_rgb,
        "ego_rgb_required": bool(require_ego_rgb),
        "payload_validation": payload_validation,
        "phase_planning": _phase_planning_evidence(output_dir),
        "physical_success": physical_success,
        "failure": failure,
    }
    if returncode != 0 or not artifacts_complete:
        return "runtime_failed", False, evidence
    if metadata and metadata.get("success") is True:
        return "verified_success", True, evidence
    if physical_success.get("available") is True:
        if physical_success.get("passed") is True:
            return "verified_success", True, evidence
        return "verified_failure", True, evidence
    # Generic interactive timelines intentionally finalize with
    # success=false/reason=stop_requested because they have no universal task
    # success gate.  It is collected data, but not evidence of task success.
    return "runtime_completed_unverified", True, evidence


def _cached_physical_classification_is_current(
    result: dict[str, Any], status_path: Path, *, require_ego_rgb: bool
) -> bool:
    """Reuse a completed physical verdict only while code and inputs are unchanged.

    A full reclassification loads a ~221 MB MuJoCo model for every old attempt.
    This guard makes --resume cheap without weakening the physical success gate.
    """
    evidence = result.get("evidence") or {}
    physical = evidence.get("physical_success") or {}
    status = result.get("existing_status", result.get("status"))
    if (
        result.get("classification_schema_version", 1) != CLASSIFICATION_SCHEMA_VERSION
        or result.get("data_collected") is not True
        or status not in {"verified_success", "verified_failure"}
        or result.get("verified_task_success") is not (status == "verified_success")
        or evidence.get("returncode") != 0
        or evidence.get("ego_rgb_required") is not require_ego_rgb
        or physical.get("available") is not True
        or not isinstance(physical.get("passed"), bool)
    ):
        return False
    output_dir = status_path.parent
    artifacts = [
        output_dir / "actual_replay.npz",
        output_dir / "actual_replay.mjb",
        output_dir / "runtime/interactive_task_segments.runtime.json",
        Path(str(evidence.get("rollout_metadata") or "")),
    ]
    code_paths = [
        REPO_ROOT / "humanoidverse/task_generation/physical_success.py",
        REPO_ROOT / "humanoidverse/task_generation/containment_regions.py",
    ]
    try:
        status_mtime = status_path.stat().st_mtime_ns
        if any(not path.is_file() or path.stat().st_mtime_ns > status_mtime
               for path in (*artifacts, *code_paths)):
            return False
        plan = _read_json(artifacts[2])
        metadata_path = Path(str(plan["execution_context"]["scene_metadata_path"]))
        if not metadata_path.is_file() or metadata_path.stat().st_mtime_ns > status_mtime:
            return False
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def _existing_result(
    job: RolloutJob, *, require_ego_rgb: bool
) -> dict[str, Any] | None:
    status_path = Path(job.output_dir) / "batch_attempt.json"
    if not status_path.is_file():
        return None
    try:
        result = _read_json(status_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if result.get("source_sha256") == job.source_sha256:
        failure = ((result.get("evidence") or {}).get("failure") or {})
        failure_message = str(failure.get("message") or "")
        static_route_failure = (
            failure.get("code") == "NAVIGATION_UNREACHABLE"
            and (
                "SONIC generated root enters the nominal table collision envelope"
                in failure_message
                or "required route via point lies inside inflated obstacle(s)"
                in failure_message
            )
        )
        if not static_route_failure and failure.get("code") == "ROLLOUT_FAILED":
            console_path = Path(job.output_dir) / "batch_console.log"
            try:
                static_route_failure = (
                    "required route via point lies inside inflated obstacle(s)"
                    in console_path.read_text(encoding="utf-8", errors="replace")
                )
            except OSError:
                static_route_failure = False
        if static_route_failure:
            # This exact scene/seed already entered an authored collision
            # envelope. Preserve the failed attempt and advance to new scenes.
            result["existing_status"] = "runtime_failed"
            result["status"] = "skipped_existing"
            result["data_collected"] = False
            result["verified_task_success"] = False
            result["skipped"] = True
            _atomic_write_json(status_path, result)
            return result
    if result.get("source_sha256") == job.source_sha256 and Path(
        job.output_dir, "actual_replay.npz"
    ).is_file():
        if _cached_physical_classification_is_current(
            result, status_path, require_ego_rgb=require_ego_rgb
        ):
            result["existing_status"] = result.get("existing_status", result["status"])
            result["status"] = "skipped_existing"
            result["skipped"] = True
            result["classification_schema_version"] = CLASSIFICATION_SCHEMA_VERSION
            _atomic_write_json(status_path, result)
            return result
        previous_evidence = result.get("evidence", {})
        previous_returncode = int(previous_evidence.get("returncode", 0))
        status, data_collected, evidence = classify_attempt(
            returncode=previous_returncode,
            output_dir=Path(job.output_dir),
            require_ego_rgb=require_ego_rgb,
        )
        if data_collected:
            result["existing_status"] = status
            result["status"] = "skipped_existing"
            result["data_collected"] = True
            result["verified_task_success"] = status == "verified_success"
            result["evidence"] = evidence
            result["simulated_data_s"] = float(evidence.get("num_steps") or 0) / 50.0
            elapsed_s = float(result.get("elapsed_s", 0.0))
            result["effective_realtime_factor"] = (
                result["simulated_data_s"] / elapsed_s
                if elapsed_s > 0.0
                else 0.0
            )
            result["skipped"] = True
            result["classification_schema_version"] = CLASSIFICATION_SCHEMA_VERSION
            _atomic_write_json(status_path, result)
            return result
    return None


def _worker_env(
    job: RolloutJob,
    *,
    python: Path,
    checkpoint: Path | None,
    planner: Path | None,
    sonic_provider: str,
    render_video: bool,
    capture_ego_rgb: bool,
    ego_width: int,
    ego_height: int,
    cpu_threads: int,
    dense_ik_jacobian_mode: str,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "G1_TRACKING_PYTHON": str(python),
            "G1_INTERACTIVE_ROLLOUT_OUTPUT_DIR": job.output_dir,
            "G1_SONIC_PROVIDER": sonic_provider,
            "G1_SONIC_RANDOM_SEED": str(job.seed),
            "G1_PREPARE_SLOT_TICKET": str(job.index // max(1, int(env.get("G1_COLLECTION_SCHEDULER_GPU_COUNT", "1")))),
            "G1_INTERACTIVE_RENDER_VIDEO": "true" if render_video else "false",
            "GROOT_SPATIAL_INLINE_EGO_RENDER_ENABLED": (
                "true" if capture_ego_rgb else "false"
            ),
            "GROOT_SPATIAL_REQUIRE_EGO_IMAGE": "true" if capture_ego_rgb else "false",
            "GROOT_SPATIAL_EGO_WIDTH": str(ego_width),
            "GROOT_SPATIAL_EGO_HEIGHT": str(ego_height),
            "GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS": str(cpu_threads),
            "GROOT_LOWLEVEL_ORT_INTER_OP_THREADS": "1",
            "G1_SONIC_ORT_INTRA_OP_THREADS": str(cpu_threads),
            "OMP_NUM_THREADS": str(cpu_threads),
            "MKL_NUM_THREADS": str(cpu_threads),
            # Dense IK works on small matrices. Letting NumPy/OpenBLAS create
            # a large pool per rollout oversubscribes the host long before we
            # reach the desired process-level parallelism.
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "G1_PHASE_DENSE_IK_JACOBIAN_MODE": dense_ik_jacobian_mode,
        }
    )
    if checkpoint is not None:
        env["CHECKPOINT_PATH"] = str(checkpoint)
    if planner is not None:
        env["G1_SONIC_PLANNER_PATH"] = str(planner)
    pitch_map_text = env.get("G1_COLLECTION_REFERENCE_PITCH_BY_TASK_JSON", "")
    if pitch_map_text:
        pitches = json.loads(pitch_map_text)
        source = _read_json(Path(job.source))
        context = source.get("execution_context", {})
        task_id = context.get("stag_randomization", {}).get("task_id", context.get("task_id"))
        if task_id in pitches:
            pitch = float(pitches[task_id])
            if not math.isfinite(pitch) or not 0.0 <= pitch <= 15.0:
                raise ValueError("Invalid calibrated SONIC pitch")
            env["G1_REFERENCE_TORSO_PITCH_DEG"] = str(pitch)
    if job.gpu is not None:
        gpu_uuids = json.loads(env.get("HUSCALE_BATCH_CUDA_UUIDS", "{}"))
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuids[str(job.gpu)] if gpu_uuids else str(job.gpu)
        if not gpu_uuids:
            # Legacy caller. The release launcher checks and selects GL separately.
            env["MUJOCO_EGL_DEVICE_ID"] = str(job.gpu)
            env["MUJOCO_GL"] = "egl"
            env["PYOPENGL_PLATFORM"] = "egl"
    elif not render_video and not capture_ego_rgb:
        # A physics-only rollout does not need a GL backend.  Forcing EGL here
        # makes an otherwise CPU-only MuJoCo run fail on hosts without an EGL
        # device in the worker environment.
        env["MUJOCO_GL"] = "disable"
        env.pop("PYOPENGL_PLATFORM", None)
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
    return env


def run_job(
    job: RolloutJob,
    *,
    python: Path,
    checkpoint: Path | None,
    planner: Path | None,
    sonic_provider: str,
    render_video: bool,
    capture_ego_rgb: bool,
    ego_width: int,
    ego_height: int,
    cpu_threads: int,
    dense_ik_jacobian_mode: str,
    timeout_s: float | None,
    resume: bool,
) -> dict[str, Any]:
    validate_task_export_motion_contract(job.source)
    if resume:
        existing = _existing_result(job, require_ego_rgb=capture_ego_rgb)
        if existing is not None:
            return existing
    output_dir = Path(job.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "batch_attempt.json"
    console_path = output_dir / "batch_console.log"
    env = _worker_env(
        job,
        python=python,
        checkpoint=checkpoint,
        planner=planner,
        sonic_provider=sonic_provider,
        render_video=render_video,
        capture_ego_rgb=capture_ego_rgb,
        ego_width=ego_width,
        ego_height=ego_height,
        cpu_threads=cpu_threads,
        dense_ik_jacobian_mode=dense_ik_jacobian_mode,
    )
    started = time.time()
    timed_out = False
    returncode = -1
    with console_path.open("w", encoding="utf-8") as console:
        console.write(
            f"source={job.source}\nseed={job.seed}\ngpu={job.gpu}\n"
            f"sonic_provider={sonic_provider}\ncpu_threads={cpu_threads}\n"
        )
        console.flush()
        process = subprocess.Popen(
            ["bash", str(SINGLE_ROLLOUT), job.source],
            cwd=REPO_ROOT,
            env=env,
            stdout=console,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                returncode = process.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                returncode = process.wait()
    status, data_collected, evidence = classify_attempt(
        returncode=returncode,
        output_dir=output_dir,
        require_ego_rgb=capture_ego_rgb,
    )
    if timed_out:
        status = "runtime_timeout"
        data_collected = False
        evidence["failure"] = _runtime_failure_evidence(output_dir, timed_out=True)
    result = {
        **asdict(job),
        "status": status,
        "data_collected": data_collected,
        "verified_task_success": status == "verified_success",
        "timed_out": timed_out,
        "elapsed_s": time.time() - started,
        "sonic_provider": sonic_provider,
        "cpu_threads": cpu_threads,
        "render_video": render_video,
        "capture_ego_rgb": capture_ego_rgb,
        "console_log": str(console_path),
        "evidence": evidence,
        "videos": sorted(str(item) for item in output_dir.glob("*.mp4")),
        "skipped": False,
        "classification_schema_version": CLASSIFICATION_SCHEMA_VERSION,
    }
    num_steps = int(evidence.get("num_steps") or 0)
    result["simulated_data_s"] = num_steps / 50.0
    result["effective_realtime_factor"] = (
        result["simulated_data_s"] / result["elapsed_s"]
        if result["elapsed_s"] > 0.0
        else 0.0
    )
    _atomic_write_json(status_path, result)
    return result


def run_preflight(
    job: RolloutJob,
    *,
    python: Path,
    planner: Path,
    sonic_provider: str,
    cpu_threads: int,
    dense_ik_jacobian_mode: str,
    run_root: Path,
) -> dict[str, Any]:
    """Prepare one representative attempt before launching a large batch."""

    validate_task_export_motion_contract(job.source)

    output_dir = run_root / "preflight" / job.task_label
    output_dir.mkdir(parents=True, exist_ok=True)
    console_path = output_dir / "preflight_console.log"
    manifest_path = output_dir / "prepared_task.json"
    env = _worker_env(
        job,
        python=python,
        checkpoint=None,
        planner=planner,
        sonic_provider=sonic_provider,
        render_video=False,
        capture_ego_rgb=False,
        ego_width=1,
        ego_height=1,
        cpu_threads=cpu_threads,
        dense_ik_jacobian_mode=dense_ik_jacobian_mode,
    )
    started = time.time()
    with console_path.open("w", encoding="utf-8") as console:
        completed = subprocess.run(
            [
                str(python),
                str(PREPARE_ROLLOUT),
                job.source,
                "--output-dir",
                str(output_dir / "runtime"),
                "--planner",
                str(planner),
                "--provider",
                sonic_provider,
                "--manifest",
                str(manifest_path),
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=console,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return {
        "source": job.source,
        "source_sha256": job.source_sha256,
        "task_label": job.task_label,
        "seed": job.seed,
        "gpu": job.gpu,
        "status": "passed" if completed.returncode == 0 else "failed",
        "returncode": int(completed.returncode),
        "elapsed_s": time.time() - started,
        "console_log": str(console_path),
        "prepared_manifest": str(manifest_path) if manifest_path.is_file() else None,
    }


def summarize_batch_performance(
    results: list[dict[str, Any]], *, elapsed_s: float
) -> dict[str, Any]:
    collected = [item for item in results if bool(item.get("data_collected", False))]
    completed = [
        item
        for item in results
        if int(item.get("evidence", {}).get("returncode", -1)) == 0
        and float(item.get("simulated_data_s", 0.0)) > 0.0
    ]
    validated_data_s = sum(
        float(item.get("simulated_data_s", 0.0)) for item in collected
    )
    executed_simulation_s = sum(
        float(item.get("simulated_data_s", 0.0)) for item in completed
    )
    summed_job_s = sum(float(item.get("elapsed_s", 0.0)) for item in results)
    planning_s = sum(
        float(
            item.get("evidence", {})
            .get("phase_planning", {})
            .get("wall_planning_time_s", 0.0)
        )
        for item in results
    )
    return {
        "simulated_data_s": validated_data_s,
        "simulated_data_minutes": validated_data_s / 60.0,
        "executed_simulation_s": executed_simulation_s,
        "executed_simulation_minutes": executed_simulation_s / 60.0,
        "wall_clock_s": float(elapsed_s),
        "wall_clock_hours": float(elapsed_s) / 3600.0,
        "simulated_data_minutes_per_wall_clock_hour": (
            0.0 if elapsed_s <= 0.0 else validated_data_s * 60.0 / elapsed_s
        ),
        "aggregate_effective_realtime_factor": (
            0.0 if elapsed_s <= 0.0 else validated_data_s / elapsed_s
        ),
        "executed_simulation_minutes_per_wall_clock_hour": (
            0.0 if elapsed_s <= 0.0 else executed_simulation_s * 60.0 / elapsed_s
        ),
        "executed_aggregate_realtime_factor": (
            0.0 if elapsed_s <= 0.0 else executed_simulation_s / elapsed_s
        ),
        "summed_job_wall_s": summed_job_s,
        "observed_average_concurrency": (
            0.0 if elapsed_s <= 0.0 else summed_job_s / elapsed_s
        ),
        "summed_spatial_planning_wall_s": planning_s,
        "planning_share_of_summed_job_wall": (
            0.0 if summed_job_s <= 0.0 else planning_s / summed_job_s
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets",
        nargs="+",
        help="Export/project JSON files, or directories searched recursively for task exports.",
    )
    parser.add_argument("--attempts", type=int, default=1, help="Attempts per task export")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent physical rollouts")
    parser.add_argument(
        "--workers-per-gpu", type=int, default=0,
        help="Opt-in idle-slot routing; overrides --workers with GPU count x this value",
    )
    parser.add_argument(
        "--initial-start-stagger-s",
        type=float,
        default=0.0,
        help="Seconds between workers in the initial admission wave.",
    )
    parser.add_argument(
        "--gpus",
        default="auto",
        help="auto, none, or comma-separated physical GPU indices",
    )
    parser.add_argument(
        "--sonic-provider",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto uses CUDA only when this Python environment provides it",
    )
    parser.add_argument("--require-gpu-sonic", action="store_true")
    parser.add_argument(
        "--render",
        choices=("none", "all"),
        default="none",
        help="Render dual-view and hand close-up videos inside each worker",
    )
    parser.add_argument(
        "--capture-ego-rgb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture synchronized 320x240 robot-camera RGB into rollout NPZ",
    )
    parser.add_argument("--ego-width", type=int, default=320)
    parser.add_argument("--ego-height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=17000)
    parser.add_argument("--source-seed-map", type=Path,
                        help="Optional exact target-path to seed mapping; attempts add their index.")
    parser.add_argument(
        "--output-root", type=Path, default=Path("logs_eval/interactive_task_batch")
    )
    parser.add_argument("--batch-name", default=None)
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--planner", type=Path, default=None)
    parser.add_argument("--cpu-threads-per-worker", type=int, default=0)
    parser.add_argument(
        "--dense-ik-jacobian-mode",
        choices=(
            "mujoco_analytic",
            "colored_kinematic_finite_difference",
            "dense_finite_difference",
            "kinematic_sparsity_finite_difference",
        ),
        default="colored_kinematic_finite_difference",
        help=(
            "Dense phase IK Jacobian implementation. colored is the validated "
            "speed/accuracy default; dense is the slow reference and analytic "
            "is retained for explicit diagnostics."
        ),
    )
    parser.add_argument(
        "--preflight",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Prepare one representative attempt per export before starting all "
            "workers; catches stale schemas/routes without changing the export."
        ),
    )
    parser.add_argument(
        "--auto-gpu-min-free-mib",
        type=int,
        default=0,
        help="For --gpus auto, ignore devices below this free-memory threshold.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail closed unless at least one GPU is assigned.",
    )
    parser.add_argument("--timeout-s", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--require-verified-success",
        action="store_true",
        help="Return failure unless every attempt has an explicit task success signal.",
    )
    return parser.parse_args()


def _prevalidated_lowlevel_rollout_contract(
    *, lowlevel_ort_intra_op_threads: int
) -> dict[str, Any] | None:
    """Record the v2 simulation contract without affecting legacy batches."""

    profile = os.environ.get("G1_LOWLEVEL_V2_PREVALIDATED_ROLLOUT_PROFILE", "")
    if not profile:
        return None

    def required(name: str) -> str:
        value = os.environ.get(name, "")
        if not value:
            raise ValueError(f"Incomplete prevalidated low-level contract: {name}")
        return value

    def boolean(name: str) -> bool:
        value = required(name).strip().lower()
        if value not in {"true", "false"}:
            raise ValueError(f"{name} must be true or false, got {value!r}")
        return value == "true"

    sim_fps = int(required("G1_LOWLEVEL_V2_PREVALIDATED_SIM_FPS"))
    decimation = int(
        required("G1_LOWLEVEL_V2_PREVALIDATED_CONTROL_DECIMATION")
    )
    if sim_fps <= 0 or decimation <= 0:
        raise ValueError("Prevalidated simulation fps and decimation must be positive")
    return {
        "profile": profile,
        "sim_fps": sim_fps,
        "control_decimation": decimation,
        "control_dt_s": decimation / sim_fps,
        "hardware_ankle_limits_enabled": boolean(
            "G1_LOWLEVEL_V2_PREVALIDATED_HARDWARE_ANKLE_LIMITS"
        ),
        "disable_nativeccd": boolean(
            "G1_LOWLEVEL_V2_PREVALIDATED_DISABLE_NATIVECCD"
        ),
        "policy_control_gains_source": "checkpoint",
        "motion_time_advance_enabled": False,
        "lowlevel_ort_intra_op_threads": lowlevel_ort_intra_op_threads,
        "lowlevel_ort_inter_op_threads": 1,
    }


def main() -> int:
    args = parse_args()
    if args.attempts <= 0 or args.workers <= 0:
        raise ValueError("--attempts and --workers must be positive")
    if args.ego_width <= 0 or args.ego_height <= 0:
        raise ValueError("--ego-width and --ego-height must be positive")
    python = args.python.expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(f"Runtime Python is missing: {python}")
    targets = discover_targets(args.targets)
    output_root = args.output_root.expanduser().resolve()
    batch_name = args.batch_name or datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    run_root = output_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", batch_name)
    if run_root.is_dir() and any(run_root.iterdir()) and not args.resume:
        raise FileExistsError(
            f"Batch output already exists: {run_root}. Use a new --batch-name "
            "or pass --resume; existing attempts are never silently overwritten."
        )
    if args.auto_gpu_min_free_mib < 0:
        raise ValueError("--auto-gpu-min-free-mib must be non-negative")
    if args.workers_per_gpu < 0:
        raise ValueError("--workers-per-gpu must be non-negative")
    if args.initial_start_stagger_s < 0.0:
        raise ValueError("--initial-start-stagger-s must be non-negative")
    if args.workers_per_gpu and args.gpus.strip().lower() == "auto" and args.auto_gpu_min_free_mib <= 0:
        raise ValueError("GPU-scaled auto scheduling requires --auto-gpu-min-free-mib > 0, or an explicit --gpus list")
    gpus, gpu_inventory = resolve_gpus(
        args.gpus,
        workers=None if args.workers_per_gpu else args.workers,
        auto_min_free_mib=args.auto_gpu_min_free_mib,
    )
    os.environ["G1_COLLECTION_SCHEDULER_GPU_COUNT"] = str(max(1, len(gpus)))
    gpu_slots = None
    if args.workers_per_gpu:
        if not gpu_inventory or not gpus or len(set(gpus)) != len(gpus):
            raise ValueError("--workers-per-gpu requires distinct available GPUs")
        gpu_slots = gpus * args.workers_per_gpu
        args.workers = len(gpu_slots)
    if args.require_gpu and not gpus:
        raise RuntimeError("--require-gpu was requested, but no GPU was assigned")
    providers = detect_onnx_providers(python)
    cuda_ort = "CUDAExecutionProvider" in providers
    if args.sonic_provider == "cuda":
        if not cuda_ort:
            raise RuntimeError(
                "--sonic-provider=cuda was requested, but this Python has no "
                "CUDAExecutionProvider"
            )
        if not gpus:
            raise RuntimeError("--sonic-provider=cuda requires at least one GPU")
        sonic_provider = "cuda"
    elif args.sonic_provider == "cpu":
        sonic_provider = "cpu"
    else:
        sonic_provider = "cuda" if cuda_ort and gpus else "cpu"
    if args.require_gpu_sonic and sonic_provider != "cuda":
        raise RuntimeError(
            "GPU SONIC was required, but ONNX Runtime CUDA is unavailable; "
            f"available providers are {providers}"
        )
    jobs = build_jobs(
        targets,
        attempts=args.attempts,
        base_seed=args.seed,
        gpus=gpus,
        run_root=run_root,
        source_seeds=(_read_json(args.source_seed_map) if args.source_seed_map else None),
    )
    logical_cpus = os.cpu_count() or 1
    cpu_threads = (
        args.cpu_threads_per_worker
        if args.cpu_threads_per_worker > 0
        else min(8, max(1, logical_cpus // args.workers))
    )
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    planner = args.planner.expanduser().resolve() if args.planner else None
    for name, path in (("checkpoint", checkpoint), ("planner", planner)):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Selected {name} is missing: {path}")
    if checkpoint is not None and checkpoint.suffix.lower() != ".onnx":
        raise ValueError(
            f"Selected checkpoint must be an exported .onnx file, got: {checkpoint}"
        )
    manifest_path = run_root / "batch_manifest.json"
    header = {
        "schema": "g1_interactive_task_batch_v1",
        "status": "dry_run" if args.dry_run else "running",
        "created_at": datetime.now().astimezone().isoformat(),
        "run_root": str(run_root),
        "targets": [str(item) for item in targets],
        "source_seed_map": str(args.source_seed_map.resolve()) if args.source_seed_map else None,
        "source_seed_map_sha256": _sha256(args.source_seed_map) if args.source_seed_map else None,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": _sha256(checkpoint) if checkpoint is not None else None,
        "planner": str(planner) if planner is not None else None,
        "planner_sha256": _sha256(planner) if planner is not None else None,
        "attempts_per_target": args.attempts,
        "workers": args.workers,
        "workers_per_gpu": args.workers_per_gpu or None,
        "initial_start_stagger_s": float(args.initial_start_stagger_s),
        "prepare_max_concurrency_per_gpu": int(
            os.environ.get("G1_PREPARE_MAX_CONCURRENCY_PER_GPU", "0")
        ),
        "prepare_slot_dir": os.environ.get("G1_PREPARE_SLOT_DIR"),
        "gpu_routing": "idle_slot" if gpu_slots is not None else "job_round_robin",
        "job_gpu_assignment": "planned_only_results_are_authoritative" if gpu_slots else "fixed",
        "cpu_threads_per_worker": cpu_threads,
        "sonic_ort_intra_op_threads": cpu_threads,
        "sonic_cuda_use_tf32": False if sonic_provider == "cuda" else None,
        "openblas_threads_per_worker": 1,
        "numexpr_threads_per_worker": 1,
        "dense_ik_jacobian_mode": args.dense_ik_jacobian_mode,
        "ik_residual_backend": os.environ.get("G1_IK_RESIDUAL_BACKEND", "full_forward"),
        "dense_ik_residual_backend": os.environ.get("G1_PHASE_DENSE_IK_RESIDUAL_BACKEND"),
        "requested_gpus": args.gpus,
        "auto_gpu_min_free_mib": int(args.auto_gpu_min_free_mib),
        "assigned_gpus": gpus,
        "gpu_inventory": gpu_inventory,
        "onnxruntime_providers": providers,
        "sonic_provider": sonic_provider,
        "lowlevel_policy_provider": "CPUExecutionProvider",
        "lowlevel_rollout_contract": _prevalidated_lowlevel_rollout_contract(
            lowlevel_ort_intra_op_threads=cpu_threads
        ),
        "physics_provider": "MuJoCo CPU",
        "render_provider": (
            "MuJoCo EGL GPU"
            if (args.render == "all" or args.capture_ego_rgb) and gpus
            and not os.environ.get("HUSCALE_BATCH_CUDA_UUIDS")
            else os.environ.get("MUJOCO_GL", "disabled_or_default")
            if (args.render == "all" or args.capture_ego_rgb)
            else "disabled_or_default"
        ),
        "gpu_workloads": [
            workload
            for workload, enabled in (
                ("sonic_onnx", sonic_provider == "cuda"),
                ("dense_ik_jacobian", os.environ.get("G1_PHASE_DENSE_IK_RESIDUAL_BACKEND")
                 == "gpu_batched_jacobian" and bool(gpus)),
                ("ego_rgb_egl", bool(args.capture_ego_rgb) and bool(gpus)
                 and not os.environ.get("HUSCALE_BATCH_CUDA_UUIDS")),
                ("offline_video_egl", args.render == "all" and bool(gpus)
                 and not os.environ.get("HUSCALE_BATCH_CUDA_UUIDS")),
            )
            if enabled
        ],
        "capture_ego_rgb": bool(args.capture_ego_rgb),
        "preflight_requested": bool(args.preflight),
        "preflight_results": [],
        "ego_rgb_shape": [int(args.ego_height), int(args.ego_width), 3],
        "success_contract": (
            "Recorder success=true or a passing grounded replay-only physical success "
            "contract is verified task success. A complete unsupported replay with "
            "stop_requested is collected but unverified."
        ),
        "jobs": [asdict(job) for job in jobs],
        "results": [],
    }
    _atomic_write_json(manifest_path, header)
    print(f"[batch] manifest={manifest_path}")
    print(
        f"[batch] tasks={len(targets)} jobs={len(jobs)} workers={args.workers} "
        f"gpus={gpus or ['none']} sonic={sonic_provider} render={args.render}"
    )
    if args.sonic_provider == "auto" and sonic_provider == "cpu" and gpus:
        print(
            "[batch] WARNING: GPUs are present, but this ONNX Runtime has no CUDA "
            f"provider ({providers}); SONIC will use CPU.",
            file=sys.stderr,
        )
    if args.dry_run:
        return 0

    jobs_for_rollout = list(jobs)
    preflight_failed_results: list[dict[str, Any]] = []
    if args.preflight:
        selected_by_source: dict[str, RolloutJob] = {}
        for job in jobs:
            selected_by_source.setdefault(job.source, job)
        effective_planner = planner or DEFAULT_SONIC_PLANNER
        if not effective_planner.is_file():
            raise FileNotFoundError(
                f"Selected/default SONIC planner is missing: {effective_planner}"
            )
        preflight_jobs = list(selected_by_source.values())
        preflight_results = [
            future.result()
            for _, future in iter_scheduled_jobs(
                    preflight_jobs,
                    lambda job: run_preflight(
                        job,
                        python=python,
                        planner=effective_planner,
                        sonic_provider=sonic_provider,
                        cpu_threads=cpu_threads,
                        dense_ik_jacobian_mode=args.dense_ik_jacobian_mode,
                        run_root=run_root,
                    ),
                    workers=args.workers,
                    gpu_slots=gpu_slots,
                    initial_start_stagger_s=args.initial_start_stagger_s,
            )
        ]
        header["preflight_results"] = preflight_results
        passed_sources = {
            str(item["source"])
            for item in preflight_results
            if item["status"] == "passed"
        }
        failed_by_source = {
            str(item["source"]): item
            for item in preflight_results
            if item["status"] != "passed"
        }
        jobs_for_rollout = [job for job in jobs if job.source in passed_sources]
        for job in jobs:
            failed_preflight = failed_by_source.get(job.source)
            if failed_preflight is None:
                continue
            diagnostic_dir = Path(str(failed_preflight["console_log"])).parent
            preflight_failed_results.append(
                {
                    **asdict(job),
                    "status": "preflight_failed",
                    "data_collected": False,
                    "verified_task_success": False,
                    "timed_out": False,
                    "elapsed_s": float(failed_preflight.get("elapsed_s", 0.0)),
                    "simulated_data_s": 0.0,
                    "effective_realtime_factor": 0.0,
                    "preflight": failed_preflight,
                    "evidence": {
                        "returncode": int(failed_preflight.get("returncode", 1)),
                        "num_steps": 0,
                        "failure": _runtime_failure_evidence(diagnostic_dir),
                    },
                    "skipped": True,
                }
            )
        if preflight_failed_results:
            print(
                f"[batch] preflight rejected {len(preflight_failed_results)}/{len(jobs)} "
                "jobs; eligible jobs will continue",
                file=sys.stderr,
            )
        _atomic_write_json(manifest_path, header)

    started = time.time()
    resumed_results: list[dict[str, Any]] = []
    if args.resume:
        incomplete_jobs = []
        for job in jobs_for_rollout:
            existing = _existing_result(
                job,
                require_ego_rgb=bool(args.capture_ego_rgb),
            )
            if existing is None:
                incomplete_jobs.append(job)
            else:
                resumed_results.append(existing)
        jobs_for_rollout = incomplete_jobs
        print(
            f"[batch] resume retained {len(resumed_results)} completed jobs; "
            f"remaining={len(jobs_for_rollout)}",
            flush=True,
        )
    results: list[dict[str, Any]] = [
        *preflight_failed_results,
        *resumed_results,
    ]
    if results:
        _atomic_write_json(manifest_path, {**header, "results": results})
    timeout = args.timeout_s if args.timeout_s > 0 else None
    scheduled = iter_scheduled_jobs(
            jobs_for_rollout,
            lambda job: run_job(
                job,
                python=python,
                checkpoint=checkpoint,
                planner=planner,
                sonic_provider=sonic_provider,
                render_video=args.render == "all",
                capture_ego_rgb=bool(args.capture_ego_rgb),
                ego_width=int(args.ego_width),
                ego_height=int(args.ego_height),
                cpu_threads=cpu_threads,
                dense_ik_jacobian_mode=args.dense_ik_jacobian_mode,
                timeout_s=timeout,
                resume=args.resume,
            ),
            workers=args.workers,
            gpu_slots=gpu_slots,
            initial_start_stagger_s=args.initial_start_stagger_s,
    )
    for job, future in scheduled:
        try:
            result = future.result()
        except Exception as exc:  # noqa: BLE001
            result = {
                **asdict(job),
                "status": "scheduler_failed",
                "data_collected": False,
                "verified_task_success": False,
                "error": repr(exc),
            }
        results.append(result)
        header["results"] = sorted(results, key=lambda item: int(item["index"]))
        _atomic_write_json(manifest_path, header)
        print(
            f"[batch] {job.task_label} attempt={job.attempt} gpu={job.gpu} "
            f"status={result['status']} output={job.output_dir}"
        )
    results.sort(key=lambda item: int(item["index"]))
    collected = [item for item in results if bool(item.get("data_collected", False))]
    verified = [item for item in results if bool(item.get("verified_task_success", False))]
    failed = [item for item in results if not bool(item.get("data_collected", False))]
    elapsed_s = time.time() - started
    header.update(
        {
            "status": "completed" if not failed else "partial" if collected else "failed",
            "finished_at": datetime.now().astimezone().isoformat(),
            "elapsed_s": elapsed_s,
            "num_jobs": len(results),
            "num_data_collected": len(collected),
            "num_verified_task_success": len(verified),
            "num_failed": len(failed),
            "performance": summarize_batch_performance(
                results, elapsed_s=elapsed_s
            ),
            "gpu_inventory_at_finish": _query_gpus(),
            "results": results,
        }
    )
    _atomic_write_json(manifest_path, header)
    print(
        f"[batch] collected={len(collected)}/{len(results)} "
        f"verified_success={len(verified)} failed={len(failed)}"
    )
    if failed:
        return 1
    if args.require_verified_success and len(verified) != len(results):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
