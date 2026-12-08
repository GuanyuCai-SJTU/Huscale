"""Just-in-time consumer for interactive per-phase Cartesian keypoint plans."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from scripts.append_grasp_ik_motion_segment import _build_pose_aa_from_root_and_dof
from scripts.g1_interactive_ik_solver import reuse_mjcf_models_during_call
from scripts.g1_interactive_ik_planner_core import (
    ASSET_BASE_LINK_FRAME_KIND,
    CONTROL_HZ,
    GROUNDED_DEFAULT_POSE_RECOVERY_MODE,
    KEYPOINT_ORDER,
    JOINT_POSTURE_PRIOR_ABSOLUTE,
    JOINT_POSTURE_PRIOR_RELATIVE,
    JOINT_POSTURE_REGULARIZATION_SOURCE,
    POLICY_DOF_NAMES,
    VLA_PICKER_DOF_NAMES,
    build_dense_spatial_timeline,
    ensure_phase_schema,
    new_phase_keypoint_runtime_state,
    matrix_to_wxyz,
    normalize_wxyz,
    object_binding_base_frame,
    resolve_exported_phase_keypoint_pose,
    solve_project_keyframes,
    spatial_plan_fingerprint,
    ground_root_height_trajectory_from_foot_geometry,
    validate_motionlib_foot_ground_clearance,
    validate_joint_posture_prior,
    validate_phase_start_posture_holds,
    yaw_from_wxyz,
    yaw_wxyz,
    wxyz_to_matrix,
    activate_task_segment,
)


DENSE_SEAM_MAX_FIRST_ROOT_STEP_M = 5.0e-4
DENSE_SEAM_MAX_FIRST_ROOT_ROTATION_STEP_DEG = 0.105
DENSE_SEAM_MAX_FIRST_DOF_STEP_RAD = 5.0e-3
DENSE_SEAM_MAX_FIRST_EXTRA_DOF_STEP_RAD = 5.0e-3
# Runtime dense IK is sampled every 20 ms.  These limits are deliberately
# generous for authored manipulation, but exclude one-frame branch changes
# that appear as a visible reference twitch and are not physically trackable.
DENSE_MAX_CONSECUTIVE_ROOT_STEP_M = 8.0e-3
DENSE_MAX_CONSECUTIVE_ROOT_ROTATION_STEP_DEG = 2.0
# The freshly authored Digua skills are physically validated at 400 Hz but
# contain short 50 Hz references up to 0.0718 rad between adjacent samples.
# Keep all root/pose gates unchanged and admit only this measured joint-space
# envelope with a small margin; the low-level controller still executes eight
# 400 Hz physics substeps per reference sample.
DENSE_MAX_CONSECUTIVE_DOF_STEP_RAD = 7.5e-2
# Compensation changes one or more authorized Cartesian targets while the
# authored/original IK pose remains the dominant whole-body shape.  These are
# shared runtime weights, never task-local profile knobs or joint offsets.
COMPENSATION_JOINT_REGULARIZATION = 0.50
COMPENSATION_LOWER_BODY_REGULARIZATION = 2.00
COMPENSATION_ROOT_POSITION_REGULARIZATION = 12.00
COMPENSATION_ROOT_ROTATION_REGULARIZATION = 12.00
COMPENSATION_FOOT_POSITION_WEIGHT = 80.00
COMPENSATION_FOOT_TILT_WEIGHT = 32.00
COMPENSATION_MAX_ROOT_POSITION_DELTA_M = 0.06
COMPENSATION_MAX_ROOT_TILT_DELTA_DEG = 4.0
COMPENSATION_MAX_WAIST_TILT_DELTA_RAD = 0.12
COMPENSATION_MAX_FOOT_TILT_DELTA_DEG = 2.0
# In grasp phases the authored palm frame is the functional contact target.
# Pelvis/head targets still shape gaze and stance, but an over-constrained
# whole-body solve must not spend its residual budget by leaving the palm at
# the edge of the 25 mm generic gate.  This remains an IK objective weight,
# never a joint override or runtime state write.
FUNCTIONAL_HAND_POSITION_WEIGHT_SCALE = 1.5
FUNCTIONAL_HAND_ROTATION_WEIGHT_SCALE = 1.5


def _canonicalize_exported_asset_base_bindings(plan: dict[str, Any]) -> None:
    """Normalize legacy object-relative targets to immutable asset bases.

    A movable drawer, door leaf, or lever is a valid authoring contact frame,
    but it is not a stable runtime compensation frame.  Preserve the exact
    authored world target once, rewrite it as ``T_asset_base_keypoint``, and
    never reconstruct the preset from the articulated child again.
    """

    authored_frames = {
        str(item.get("name", "")): item
        for item in plan.get("objects_at_authoring_time", [])
        if isinstance(item, dict) and str(item.get("name", ""))
    }
    project_base_names: dict[str, str] = {}
    project_path = Path(str(plan.get("project_path", ""))).expanduser()
    if project_path.is_file():
        project = json.loads(project_path.resolve().read_text(encoding="utf-8"))
        ensure_phase_schema(project)
        for name in list(authored_frames):
            try:
                project_base_names[name] = str(
                    object_binding_base_frame(project, name)["name"]
                )
            except (KeyError, ValueError):
                # Metadata-only targets need not have a physical project body.
                continue

    for phase_index, phase in enumerate(plan.get("phases", [])):
        for keypoint, target in phase.get("keypoints", {}).items():
            if not bool(target.get("active", False)) or str(
                target.get("representation", "")
            ) != "object_relative":
                continue
            stored_name = str(target.get("object_name", "")).strip()
            if not stored_name or stored_name not in authored_frames:
                raise ValueError(
                    f"Phase {phase_index} binding {keypoint!r} has no authored "
                    f"object frame {stored_name!r}"
                )
            interaction_name = str(
                target.get("interaction_object_name", stored_name)
            ).strip()
            declared_kind = str(target.get("binding_frame_kind", ""))
            if declared_kind == ASSET_BASE_LINK_FRAME_KIND:
                expected_base = project_base_names.get(interaction_name)
                if expected_base is not None and expected_base != stored_name:
                    raise ValueError(
                        f"Phase {phase_index} binding {keypoint!r} declares asset "
                        f"base {stored_name!r}, but {interaction_name!r} belongs "
                        f"to {expected_base!r}"
                    )
                continue

            stored_frame = authored_frames[stored_name]
            base_name = str(
                stored_frame.get("binding_base_object_name", "")
                or project_base_names.get(interaction_name, "")
                or project_base_names.get(stored_name, "")
                or stored_name
            )
            if base_name not in authored_frames:
                raise ValueError(
                    f"Legacy binding {keypoint!r} targets articulated object "
                    f"{stored_name!r}, but immutable asset base {base_name!r} "
                    "is absent from objects_at_authoring_time; reopen and "
                    "re-export the task"
                )
            stored_position = np.asarray(
                stored_frame["position"], dtype=np.float64
            ).reshape(3)
            stored_rotation = wxyz_to_matrix(stored_frame["quaternion_wxyz"])
            world_position = stored_position + stored_rotation @ np.asarray(
                target["relative_position"], dtype=np.float64
            )
            world_rotation = stored_rotation @ wxyz_to_matrix(
                target["relative_quaternion_wxyz"]
            )
            base_frame = authored_frames[base_name]
            base_position = np.asarray(
                base_frame["position"], dtype=np.float64
            ).reshape(3)
            base_rotation = wxyz_to_matrix(base_frame["quaternion_wxyz"])
            target["interaction_object_name"] = interaction_name
            target["object_name"] = base_name
            target["binding_frame_kind"] = ASSET_BASE_LINK_FRAME_KIND
            target["binding_base_mjcf_body_name"] = base_frame.get(
                "mjcf_body_name"
            )
            target["relative_position"] = (
                base_rotation.T @ (world_position - base_position)
            ).tolist()
            target["relative_quaternion_wxyz"] = matrix_to_wxyz(
                base_rotation.T @ world_rotation
            ).tolist()


def resolve_phase_compensation_posture_base(
    state: dict[str, Any],
    *,
    phase_index: int,
    phase_entry_full_dof: Any,
) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    """Capture/reuse the uncompensated Phase terminal as a soft IK nominal.

    A retry is planned from the current reference endpoint, but its posture
    nominal must not move forward to the previously compensated solution.
    Only correction events created for this Phase activate this retry prior;
    inherited Cartesian deltas remain available to later Phases without
    replacing their own authored/phase-entry posture semantics.
    """

    index = int(phase_index)
    current_phase_corrections = [
        copy.deepcopy(event)
        for event in state.get("correction_events", [])
        if int(event.get("start_phase_index", -1)) == index
    ]
    if not current_phase_corrections:
        return None, []
    bases = state.setdefault("phase_compensation_posture_base_full_dof", {})
    key = str(index)
    if key not in bases:
        bases[key] = np.asarray(
            phase_entry_full_dof, dtype=np.float64
        ).reshape(len(VLA_PICKER_DOF_NAMES)).tolist()
    base = np.asarray(bases[key], dtype=np.float64)
    if base.shape != (len(VLA_PICKER_DOF_NAMES),) or not np.isfinite(base).all():
        raise ValueError(
            f"Invalid immutable compensation posture base for phase {index}"
        )
    return base.copy(), current_phase_corrections


def resolve_phase_compensation_root_base(
    state: dict[str, Any],
    *,
    phase_index: int,
    phase_entry_root_position: Any,
    phase_entry_root_quaternion_wxyz: Any,
) -> dict[str, np.ndarray] | None:
    """Capture the pelvis pose paired with the immutable compensation prior.

    Dense IK still starts from the currently active reference endpoint. This
    pose is only a frozen-time soft nominal and stability-gate anchor; it is
    never written into MuJoCo state.
    """

    index = int(phase_index)
    if not any(
        int(event.get("start_phase_index", -1)) == index
        for event in state.get("correction_events", [])
    ):
        return None
    bases = state.setdefault("phase_compensation_posture_base_root_pose", {})
    key = str(index)
    if key not in bases:
        bases[key] = {
            "position": np.asarray(
                phase_entry_root_position, dtype=np.float64
            ).reshape(3).tolist(),
            "quaternion_wxyz": normalize_wxyz(
                phase_entry_root_quaternion_wxyz
            ).tolist(),
        }
    record = bases[key]
    position = np.asarray(record["position"], dtype=np.float64).reshape(3)
    quaternion = normalize_wxyz(record["quaternion_wxyz"])
    if not np.isfinite(position).all():
        raise ValueError(
            f"Invalid immutable compensation root base for phase {index}"
        )
    return {
        "position": position.copy(),
        "quaternion_wxyz": quaternion.copy(),
    }


def resolve_phase_joint_posture_prior_target(
    phase: dict[str, Any],
    state: dict[str, Any],
    *,
    phase_index: int,
    phase_entry_full_dof: Any,
) -> dict[str, Any] | None:
    """Resolve one relative authored posture against a stable phase-entry base."""

    prior = validate_joint_posture_prior(
        phase.get("joint_posture_prior"),
        context=f"phase {int(phase_index)}.joint_posture_prior",
    )
    if prior is None:
        return None
    if prior["representation"] != JOINT_POSTURE_PRIOR_RELATIVE:
        raise ValueError("Runtime phase posture prior must be phase-start relative")
    bases = state.setdefault("phase_posture_prior_base_full_dof", {})
    key = str(int(phase_index))
    if key not in bases:
        bases[key] = np.asarray(phase_entry_full_dof, dtype=np.float64).reshape(
            len(VLA_PICKER_DOF_NAMES)
        ).tolist()
    base = np.asarray(bases[key], dtype=np.float64)
    if base.shape != (len(VLA_PICKER_DOF_NAMES),) or not np.isfinite(base).all():
        raise ValueError(f"Runtime posture-prior base for phase {phase_index} is invalid")
    target = base + np.asarray(prior["delta_rad"], dtype=np.float64)
    return {
        "exported": prior,
        "base_full_dof": base,
        "target_full_dof": target,
        "solver_prior": {
            "enabled": True,
            "representation": JOINT_POSTURE_PRIOR_ABSOLUTE,
            "joint_names": list(VLA_PICKER_DOF_NAMES),
            "target_full_dof": target.tolist(),
            "soft_constraint_only": True,
            "regularization_source": JOINT_POSTURE_REGULARIZATION_SOURCE,
        },
    }
def _resolve_portable_repo_path(
    value: str | Path,
    *,
    anchor_path: str | Path,
) -> Path:
    """Resolve an authored artifact without retaining the author's repo root.

    Interactive task exports intentionally remain immutable, so older exports
    can contain absolute paths from the machine that authored them.  When that
    path is unavailable, recover only the repository-relative ``data/...``
    suffix or a sibling of the export.  This keeps deployment portable while
    still failing closed instead of guessing by filename across the filesystem.
    """

    requested = Path(value).expanduser()
    if requested.is_file():
        return requested.resolve()

    anchor = Path(anchor_path).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = [
        anchor.parent / requested.name,
        anchor.parent.parent / requested.name,
    ]
    parts = requested.parts
    data_indices = [index for index, part in enumerate(parts) if part == "data"]
    if data_indices:
        candidates.append(repo_root.joinpath(*parts[data_indices[-1] :]))

    project_root = os.environ.get("G1_INTERACTIVE_IK_PROJECT_ROOT", "").strip()
    if project_root:
        candidates.append(Path(project_root).expanduser() / requested.name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    attempted = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Authored artifact is unavailable: {requested}; portable candidates: {attempted}"
    )


def _normalize_project_runtime_paths(project: dict[str, Any], project_path: Path) -> None:
    robot = project.get("robot")
    if not isinstance(robot, dict):
        return
    default_pose = robot.get("auto_route_default_pose_path")
    if default_pose not in {None, ""}:
        robot["auto_route_default_pose_path"] = str(
            _resolve_portable_repo_path(default_pose, anchor_path=project_path)
        )
def _quaternion_angle_deg_xyzw(first: Any, second: Any) -> float:
    first_q = normalize_wxyz(np.asarray(first, dtype=np.float64)[[3, 0, 1, 2]])
    second_q = normalize_wxyz(np.asarray(second, dtype=np.float64)[[3, 0, 1, 2]])
    cosine = float(np.clip(abs(np.dot(first_q, second_q)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(cosine)))


def _write_dense_runtime_phase_motion(
    *,
    source_motion_file: str | Path,
    output_motion_file: str | Path,
    solved_full_dof: Any,
    solved_root_positions: Any,
    solved_root_quaternions_wxyz: Any,
    terminal_settle_frames: int,
    motion_mjcf_path: str | Path,
    reference_quality_gates_diagnostics_only: bool = False,
    maximum_consecutive_dof_step_rad: float = DENSE_MAX_CONSECUTIVE_DOF_STEP_RAD,
) -> dict[str, Any]:
    """Write a replacement phase whose complete transition was solved at 50 Hz.

    The first frame is the current reference endpoint, not a newly optimized
    approximation of it.  All later body frames come from Cartesian IK, so
    support-foot constraints apply throughout the transition rather than only
    at its endpoint.
    """

    source_path = Path(source_motion_file).expanduser().resolve()
    output_path = Path(output_motion_file).expanduser().resolve()
    payload = joblib.load(source_path)
    source = payload.get("constrained_motion")
    if not isinstance(source, dict):
        raise ValueError(f"Invalid MotionLib bundle: {source_path}")
    source_frames = int(np.asarray(source["dof"]).shape[0])
    fps = float(source.get("fps", CONTROL_HZ))
    if source_frames < 1 or abs(fps - CONTROL_HZ) > 1.0e-6:
        raise ValueError("Runtime spatial phase requires a non-empty 50 Hz MotionLib")

    full = np.asarray(solved_full_dof, dtype=np.float64)
    roots = np.asarray(solved_root_positions, dtype=np.float64)
    root_wxyz = np.asarray(solved_root_quaternions_wxyz, dtype=np.float64)
    if full.ndim != 2 or full.shape[1] != len(VLA_PICKER_DOF_NAMES):
        raise ValueError(f"Unexpected dense IK DoF shape: {full.shape}")
    if roots.shape != (len(full), 3) or root_wxyz.shape != (len(full), 4):
        raise ValueError("Dense IK root arrays do not match its DoF timeline")
    root_wxyz = np.asarray([normalize_wxyz(q) for q in root_wxyz])

    terminal = motion_terminal_reference(source_path)
    # The seam is owned by the already active reference.  Preserve it exactly;
    # the first dense target is the same Cartesian pose and only numerical IK
    # roundoff may otherwise perturb it.
    full[0] = terminal["full_dof"]
    roots[0] = terminal["root_position"]
    root_wxyz[0] = terminal["root_quaternion_wxyz"]

    initial_seam_bridge_frames = 0
    if len(full) > 1 and os.environ.get("G1_PHASE_DENSE_SEAM_BRIDGE") == "1":
        # A dense Cartesian solve can choose a different IK branch at its first
        # 20 ms target.  Keep the active reference endpoint exact and ease into
        # that solved target over a few 50 Hz frames.  The complete MotionLib
        # still has to pass the strict seam and foot-ground gates below.
        first_root_m = float(np.linalg.norm(roots[1] - roots[0]))
        first_root_deg = _quaternion_angle_deg_xyzw(
            root_wxyz[0, [1, 2, 3, 0]], root_wxyz[1, [1, 2, 3, 0]]
        )
        first_dof_rad = float(np.max(np.abs(full[1] - full[0]), initial=0.0))
        if (
            first_root_m > DENSE_SEAM_MAX_FIRST_ROOT_STEP_M
            or first_root_deg > DENSE_SEAM_MAX_FIRST_ROOT_ROTATION_STEP_DEG
            or first_dof_rad > min(
                DENSE_SEAM_MAX_FIRST_DOF_STEP_RAD,
                DENSE_SEAM_MAX_FIRST_EXTRA_DOF_STEP_RAD,
            )
        ):
            orientation = Slerp(
                [0.0, 1.0],
                Rotation.from_quat(root_wxyz[:2, [1, 2, 3, 0]]),
            )
            for intervals in range(4, 17):
                t = np.arange(intervals + 1, dtype=np.float64) / intervals
                weight = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
                if (
                    weight[1] * first_root_m > DENSE_SEAM_MAX_FIRST_ROOT_STEP_M
                    or weight[1] * first_root_deg
                    > DENSE_SEAM_MAX_FIRST_ROOT_ROTATION_STEP_DEG
                    or weight[1] * first_dof_rad
                    > min(
                        DENSE_SEAM_MAX_FIRST_DOF_STEP_RAD,
                        DENSE_SEAM_MAX_FIRST_EXTRA_DOF_STEP_RAD,
                    )
                ):
                    continue
                bridge_full = full[0] + weight[:, None] * (full[1] - full[0])
                bridge_roots = roots[0] + weight[:, None] * (roots[1] - roots[0])
                bridge_quat = orientation(weight).as_quat()[:, [3, 0, 1, 2]]
                full = np.concatenate([bridge_full, full[2:]], axis=0)
                roots = np.concatenate([bridge_roots, roots[2:]], axis=0)
                root_wxyz = np.concatenate([bridge_quat, root_wxyz[2:]], axis=0)
                initial_seam_bridge_frames = intervals - 1
                break

    settle = max(0, int(terminal_settle_frames))
    if settle:
        full = np.concatenate([full, np.repeat(full[-1:], settle, axis=0)])
        roots = np.concatenate([roots, np.repeat(roots[-1:], settle, axis=0)])
        root_wxyz = np.concatenate(
            [root_wxyz, np.repeat(root_wxyz[-1:], settle, axis=0)]
        )

    by_name = {
        name: full[:, index]
        for index, name in enumerate(VLA_PICKER_DOF_NAMES)
    }
    policy_names = [str(name) for name in source.get("dof_names", POLICY_DOF_NAMES)]
    extra_names = [str(name) for name in source.get("extra_dof_names", [])]
    missing = [name for name in (*policy_names, *extra_names) if name not in by_name]
    if missing:
        raise ValueError(f"Dense IK cannot map active MotionLib joints: {missing}")
    policy = np.stack([by_name[name] for name in policy_names], axis=1)
    extra = (
        np.stack([by_name[name] for name in extra_names], axis=1)
        if extra_names
        else np.empty((len(full), 0), dtype=np.float64)
    )
    root_xyzw = root_wxyz[:, [1, 2, 3, 0]]
    generated: dict[str, Any] = {}
    for key, value in source.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == source_frames:
            generated[key] = np.repeat(value[-1:], len(full), axis=0)
        else:
            generated[key] = copy.deepcopy(value)
    generated["root_trans_offset"] = roots.astype(
        np.asarray(source["root_trans_offset"]).dtype, copy=False
    )
    generated["root_rot"] = root_xyzw.astype(
        np.asarray(source["root_rot"]).dtype, copy=False
    )
    generated["dof"] = policy.astype(np.asarray(source["dof"]).dtype, copy=False)
    generated["extra_dof_names"] = extra_names
    generated["extra_dof"] = extra.astype(
        np.asarray(source.get("extra_dof", extra)).dtype, copy=False
    )
    generated["pose_aa"] = _build_pose_aa_from_root_and_dof(
        root_rot_xyzw=generated["root_rot"],
        dof=generated["dof"],
        mjcf_path=Path(motion_mjcf_path),
    ).astype(np.asarray(source["pose_aa"]).dtype, copy=False)
    generated["contact_mask"] = np.ones(
        (len(full), np.asarray(source.get("contact_mask", np.ones((source_frames, 2)))).shape[1]),
        dtype=np.asarray(source.get("contact_mask", np.ones((source_frames, 2)))).dtype,
    )
    generated["fps"] = CONTROL_HZ
    generated["phase_reference_owner"] = "interactive_dense_cartesian_ik_phase"
    generated["dense_cartesian_ik"] = {
        "fps": CONTROL_HZ,
        "transition_frames": int(len(full) - settle),
        "terminal_settle_frames": settle,
        "support_constraints_applied_per_frame": True,
        "initial_seam_bridge_frames": initial_seam_bridge_frames,
    }

    source_root = np.asarray(source["root_trans_offset"][-1], dtype=np.float64)
    source_quat = np.asarray(source["root_rot"][-1], dtype=np.float64)
    source_policy = np.asarray(source["dof"][-1], dtype=np.float64)
    source_extra = np.asarray(
        source.get("extra_dof", np.empty((source_frames, 0)))[-1], dtype=np.float64
    )
    replacement_start_root_jump_m = float(np.linalg.norm(roots[0] - source_root))
    replacement_start_root_rotation_jump_deg = _quaternion_angle_deg_xyzw(
        root_xyzw[0], source_quat
    )
    replacement_start_dof_jump_max_rad = float(
        np.max(np.abs(policy[0] - source_policy), initial=0.0)
    )
    replacement_start_extra_dof_jump_max_rad = float(
        np.max(np.abs(extra[0] - source_extra), initial=0.0)
    )
    first_interpolation_step_root_m = float(
        np.linalg.norm(roots[1] - roots[0]) if len(roots) > 1 else 0.0
    )
    first_interpolation_step_root_rotation_deg = (
        _quaternion_angle_deg_xyzw(root_xyzw[0], root_xyzw[1])
        if len(root_xyzw) > 1
        else 0.0
    )
    first_interpolation_step_dof_max_rad = float(
        np.max(np.abs(policy[1] - policy[0]), initial=0.0)
        if len(policy) > 1
        else 0.0
    )
    first_interpolation_step_extra_dof_max_rad = float(
        np.max(np.abs(extra[1] - extra[0]), initial=0.0)
        if len(extra) > 1
        else 0.0
    )
    maximum_consecutive_root_step_m = float(
        np.max(np.linalg.norm(np.diff(roots, axis=0), axis=1), initial=0.0)
    )
    maximum_consecutive_root_rotation_step_deg = float(
        max(
            (
                _quaternion_angle_deg_xyzw(root_xyzw[i - 1], root_xyzw[i])
                for i in range(1, len(root_xyzw))
            ),
            default=0.0,
        )
    )
    measured_maximum_consecutive_dof_step_rad = float(
        np.max(np.abs(np.diff(full, axis=0)), initial=0.0)
    )
    dof_step_limit = float(maximum_consecutive_dof_step_rad)
    if not DENSE_MAX_CONSECUTIVE_DOF_STEP_RAD <= dof_step_limit <= 8.0e-2:
        raise ValueError(
            "Dense IK DoF-step acceptance limit must remain in "
            f"[{DENSE_MAX_CONSECUTIVE_DOF_STEP_RAD}, 0.08] rad, got {dof_step_limit}"
        )
    trajectory_continuity_passed = bool(
        maximum_consecutive_root_step_m
        <= DENSE_MAX_CONSECUTIVE_ROOT_STEP_M
        and maximum_consecutive_root_rotation_step_deg
        <= DENSE_MAX_CONSECUTIVE_ROOT_ROTATION_STEP_DEG
        and measured_maximum_consecutive_dof_step_rad
        <= dof_step_limit
    )
    frame_zero_continuous = bool(
        replacement_start_root_jump_m <= 1.0e-6
        and replacement_start_root_rotation_jump_deg <= 1.0e-4
        and replacement_start_dof_jump_max_rad <= 1.0e-6
        and replacement_start_extra_dof_jump_max_rad <= 1.0e-6
    )
    first_step_smooth = bool(
        first_interpolation_step_root_m <= DENSE_SEAM_MAX_FIRST_ROOT_STEP_M
        and first_interpolation_step_root_rotation_deg
        <= DENSE_SEAM_MAX_FIRST_ROOT_ROTATION_STEP_DEG
        and first_interpolation_step_dof_max_rad
        <= DENSE_SEAM_MAX_FIRST_DOF_STEP_RAD
        and first_interpolation_step_extra_dof_max_rad
        <= DENSE_SEAM_MAX_FIRST_EXTRA_DOF_STEP_RAD
    )
    quality_passed = bool(
        frame_zero_continuous
        and first_step_smooth
        and trajectory_continuity_passed
    )
    activation_passed = bool(
        frame_zero_continuous
        and (
            trajectory_continuity_passed
            or reference_quality_gates_diagnostics_only
        )
        and (first_step_smooth or reference_quality_gates_diagnostics_only)
    )
    seam = {
        "passed": activation_passed,
        "quality_passed": quality_passed,
        "gate_mode": (
            "diagnostic_only"
            if reference_quality_gates_diagnostics_only
            else "fail_closed"
        ),
        "interpolation": "cartesian_quintic_targets_with_dense_50hz_ik",
        "quaternion_interpolation": "slerp_with_quintic_time_parameter",
        "source_reference_endpoint_is_output_frame_zero": True,
        "frame_zero_continuous": frame_zero_continuous,
        "first_step_smooth": first_step_smooth,
        "whole_trajectory_continuity_passed": (
            trajectory_continuity_passed
        ),
        "replacement_start_root_jump_m": replacement_start_root_jump_m,
        "replacement_start_root_rotation_jump_deg": (
            replacement_start_root_rotation_jump_deg
        ),
        "replacement_start_dof_jump_max_rad": (
            replacement_start_dof_jump_max_rad
        ),
        "replacement_start_extra_dof_jump_max_rad": (
            replacement_start_extra_dof_jump_max_rad
        ),
        "first_interpolation_step_root_m": first_interpolation_step_root_m,
        "first_interpolation_step_root_rotation_deg": (
            first_interpolation_step_root_rotation_deg
        ),
        "first_interpolation_step_dof_max_rad": (
            first_interpolation_step_dof_max_rad
        ),
        "first_interpolation_step_extra_dof_max_rad": (
            first_interpolation_step_extra_dof_max_rad
        ),
        "first_step_limits": {
            "root_m": DENSE_SEAM_MAX_FIRST_ROOT_STEP_M,
            "root_rotation_deg": DENSE_SEAM_MAX_FIRST_ROOT_ROTATION_STEP_DEG,
            "dof_rad": DENSE_SEAM_MAX_FIRST_DOF_STEP_RAD,
            "extra_dof_rad": DENSE_SEAM_MAX_FIRST_EXTRA_DOF_STEP_RAD,
        },
        "whole_trajectory_maximum_step": {
            "root_m": maximum_consecutive_root_step_m,
            "root_rotation_deg": (
                maximum_consecutive_root_rotation_step_deg
            ),
            "dof_rad": measured_maximum_consecutive_dof_step_rad,
        },
        "whole_trajectory_step_limits": {
            "root_m": DENSE_MAX_CONSECUTIVE_ROOT_STEP_M,
            "root_rotation_deg": (
                DENSE_MAX_CONSECUTIVE_ROOT_ROTATION_STEP_DEG
            ),
            "dof_rad": dof_step_limit,
        },
    }
    if not seam["passed"]:
        raise ValueError(f"Dense runtime MotionLib seam validation failed: {seam}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"constrained_motion": generated}, output_path, compress=3)
    return {
        "motion_pkl": str(output_path),
        "motion_key": "constrained_motion",
        "original_frames": source_frames,
        "retained_generated_frames": 1,
        "retained_last_frame_only": True,
        "appended_interp_frames": int(len(full) - settle - 1),
        "appended_hold_frames": settle,
        "total_frames": int(len(full)),
        "root_delta_xyz": (roots[-1] - roots[0]).tolist(),
        "root_delta_xyz_m": float(np.linalg.norm(roots[-1] - roots[0])),
        "seam_validation": seam,
        "dense_cartesian_ik": True,
    }


def phase_runtime_compensation_authorization(
    plan: dict[str, Any],
    phase_index: int,
) -> dict[str, Any]:
    """Derive rollout-compensation authority from explicit Phase selection.

    A launcher flag is never an authorization source.  A keypoint may be
    corrected during physical rollout only when the selected editable IK phase
    explicitly names that keypoint in ``runtime_compensation.keypoints`` and
    exports it as an active object-relative target. Binding alone grants no
    rollout compensation authority.
    """

    phases = plan.get("phases", [])
    index = int(phase_index)
    if index < 0 or index >= len(phases):
        raise IndexError(f"Phase index {index} is outside [0, {len(phases)})")
    phase = phases[index]
    compensation = phase.get("runtime_compensation", {})
    raw_selected = compensation.get("keypoints", [])
    if not isinstance(raw_selected, (list, tuple)):
        raise ValueError(
            f"Phase {index} runtime_compensation.keypoints must be a list"
        )
    selected = [str(keypoint) for keypoint in raw_selected]
    if len(selected) != len(set(selected)):
        raise ValueError(
            f"Phase {index} runtime compensation keypoints contain duplicates"
        )
    unknown = sorted(set(selected) - set(KEYPOINT_ORDER))
    if unknown:
        raise ValueError(
            f"Phase {index} selects unknown compensation keypoints {unknown}"
        )
    enabled = bool(compensation.get("enabled", False) and selected)
    bound_keypoints: list[dict[str, Any]] = []
    for keypoint in KEYPOINT_ORDER:
        target = phase.get("keypoints", {}).get(keypoint, {})
        if not bool(target.get("active", False)):
            continue
        if str(target.get("representation", "")) != "object_relative":
            continue
        object_name = str(target.get("object_name", "")).strip()
        if not object_name:
            raise ValueError(
                f"Phase {index} object-relative keypoint {keypoint!r} has no object"
            )
        if str(target.get("binding_frame_kind", "")) != ASSET_BASE_LINK_FRAME_KIND:
            raise ValueError(
                f"Phase {index} object-relative keypoint {keypoint!r} is not "
                "expressed in the immutable asset-base frame"
            )
        relative_position = np.asarray(
            target.get("relative_position"), dtype=np.float64
        )
        relative_quaternion = np.asarray(
            target.get("relative_quaternion_wxyz"), dtype=np.float64
        )
        if relative_position.shape != (3,) or not np.isfinite(
            relative_position
        ).all():
            raise ValueError(
                f"Phase {index} binding {keypoint!r} has an invalid relative position"
            )
        if relative_quaternion.shape != (4,) or not np.isfinite(
            relative_quaternion
        ).all() or float(np.linalg.norm(relative_quaternion)) <= 1.0e-12:
            raise ValueError(
                f"Phase {index} binding {keypoint!r} has an invalid relative rotation"
            )
        if keypoint not in selected:
            continue
        bound_keypoints.append(
            {
                "keypoint": keypoint,
                "object_name": object_name,
                "global_binding_id": str(target.get("global_binding_id", "")),
            }
        )

    if enabled:
        if str(phase.get("phase_type", "")) != "spatial_motion":
            raise ValueError(
                f"Phase {index} enables rollout compensation outside an editable "
                "spatial_motion IK phase"
            )
        if not bound_keypoints:
            raise ValueError(
                f"Phase {index} enables rollout compensation without an active "
                "object-relative keypoint binding"
            )
        missing_bindings = [
            keypoint
            for keypoint in selected
            if keypoint not in {item["keypoint"] for item in bound_keypoints}
        ]
        if missing_bindings:
            raise ValueError(
                f"Phase {index} explicitly selects compensation for unbound "
                f"keypoints {missing_bindings}"
            )
        if compensation.get("freeze_simulation_time") is not True:
            raise ValueError(
                f"Phase {index} compensation does not freeze simulation time"
            )
        if compensation.get("direct_joint_offset_used") is not False:
            raise ValueError(
                f"Phase {index} compensation permits direct joint offsets"
            )

    return {
        "phase_index": index,
        "phase_name": str(phase.get("name", "")),
        "phase_type": str(phase.get("phase_type", "")),
        "enabled": enabled,
        "authorized_keypoints": (
            [item["keypoint"] for item in bound_keypoints] if enabled else []
        ),
        "bindings": bound_keypoints if enabled else [],
        "authority_source": "interactive_ik_phase_explicit_compensation_selection",
        "selection_source": "runtime_compensation.keypoints",
        "binding_alone_grants_authority": False,
        "launcher_flags_are_authority": False,
    }


def load_phase_keypoint_plan(
    path: str | Path,
    *,
    task_segment_id: str | None = None,
    ik_segment_index: int | None = None,
) -> dict[str, Any]:
    plan_path = Path(path).expanduser().resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if str(plan.get("schema")) == "g1_interactive_task_segments_v1":
        ik_segments = [
            segment
            for segment in plan.get("segments", [])
            if str(segment.get("segment_type")) == "ik"
            and isinstance(segment.get("ik_plan"), dict)
        ]
        if not ik_segments:
            raise ValueError(
                "Task-segment plan does not contain an embedded IK segment"
            )
        if task_segment_id is not None:
            matches = [
                (index, segment)
                for index, segment in enumerate(ik_segments)
                if str(segment.get("segment_id", "")) == str(task_segment_id)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"IK segment id {task_segment_id!r} matched {len(matches)} segments"
                )
            selected_index, selected_segment = matches[0]
        elif ik_segment_index is not None:
            selected_index = int(ik_segment_index)
            if selected_index < 0 or selected_index >= len(ik_segments):
                raise IndexError(
                    f"IK segment index {selected_index} is outside [0, {len(ik_segments)})"
                )
            selected_segment = ik_segments[selected_index]
        elif len(ik_segments) == 1:
            selected_index, selected_segment = 0, ik_segments[0]
        else:
            raise ValueError(
                "Task-segment plan contains multiple IK segments; select one with "
                "task_segment_id or ik_segment_index"
            )
        task_plan = plan
        plan = copy.deepcopy(selected_segment["ik_plan"])
        plan["_task_segment_plan"] = task_plan
        plan["_task_segment_id"] = str(selected_segment.get("segment_id", ""))
        plan["_task_segment_index"] = selected_index
    plan["project_path"] = str(
        _resolve_portable_repo_path(plan["project_path"], anchor_path=plan_path)
    )
    schema = str(plan.get("schema"))
    if schema not in {
        "g1_interactive_phase_keypoints_v1",
        "g1_interactive_phase_keypoints_v2",
    }:
        raise ValueError(f"Unsupported phase-keypoint schema: {plan.get('schema')}")
    if plan.get("contains_rollout_joint_reference") is not False:
        raise ValueError("Phase plan must not contain a rollout joint reference")
    contract = plan.get("runtime_execution_contract", {})
    if contract.get("planning_mode") != "just_in_time_one_phase_at_a_time":
        raise ValueError("Phase plan does not require just-in-time execution")
    if contract.get("preview_joint_results_must_be_ignored") is not True:
        raise ValueError("Phase plan does not forbid preview-reference reuse")
    legacy_correction_contract = contract.get("correction_update_rule") == (
        "live_bound_base_plus_latest_measured_physical_error"
    )
    cumulative_correction_contract = contract.get("correction_update_rule") == (
        "current_cumulative_offset_plus_gain_times_immutable_preset_error"
    )
    if not (legacy_correction_contract or cumulative_correction_contract):
        raise ValueError("Phase plan does not use immutable-preset compensation")
    if legacy_correction_contract:
        if contract.get("correction_accumulation") is not False:
            raise ValueError("Legacy Phase plan has an invalid correction contract")
    else:
        if contract.get("correction_accumulation") is not True:
            raise ValueError("Phase plan does not accumulate target offsets")
        if contract.get("correction_error_accumulation") is not False:
            raise ValueError("Phase plan permits compensated-target error feedback")
        if contract.get("correction_target_offset_accumulation") is not True:
            raise ValueError("Phase plan does not accumulate retry increments")
    _canonicalize_exported_asset_base_bindings(plan)
    contract["bound_target_resolution"] = (
        "live_asset_base_pose_times_immutable_base_relative_pose"
    )
    contract["compensation_error"] = (
        "immutable_preset_target_minus_actual_same_name_keypoint"
    )
    contract["compensated_target_role"] = "temporary_next_ik_target_only"
    # Existing tracked exports used replacement semantics. Normalize them in
    # memory to the corrected runtime rule without rewriting authoring files.
    contract["correction_update_rule"] = (
        "current_cumulative_offset_plus_gain_times_immutable_preset_error"
    )
    contract["correction_accumulation"] = True
    contract["correction_error_accumulation"] = False
    contract["correction_target_offset_accumulation"] = True
    if schema == "g1_interactive_phase_keypoints_v1":
        if contract.get("gate_target") != "live_bound_base_without_compensation":
            raise ValueError("Legacy Phase plan does not keep compensation out of the gate")
    else:
        legacy_fixed_export = contract.get("compensation_stop_rule") == (
            "fixed_replan_attempt_count"
        )
        if not legacy_fixed_export and contract.get("compensation_stop_rule") != (
            "bounded_replan_on_physical_phase_failure"
        ):
            raise ValueError("Phase plan does not use bounded failure-triggered compensation")
        if not legacy_fixed_export and contract.get("compensation_trigger") != (
            "independent_physical_phase_failure_only"
        ):
            raise ValueError("Phase plan does not require an independent physical failure trigger")
        # Existing user-authored v2 exports predate the clarification that the
        # number is an upper bound, not a mandatory retry count.  Normalize the
        # execution contract in memory; never rewrite the authored artifact.
        contract["compensation_stop_rule"] = (
            "bounded_replan_on_physical_phase_failure"
        )
        contract["compensation_trigger"] = (
            "independent_physical_phase_failure_only"
        )
        contract["compensation_error_role"] = (
            "next_ik_target_and_diagnostic_only"
        )
        if contract.get("compensation_has_position_or_rotation_gate") is not False:
            raise ValueError("Phase plan still permits a compensation error gate")
    if contract.get("correction_storage") not in {
        "latest_only_per_keypoint",
        "current_cumulative_offset_per_keypoint",
    }:
        raise ValueError("Phase plan has unsupported keypoint correction storage")
    contract["correction_storage"] = "current_cumulative_offset_per_keypoint"
    if contract.get("clear_corrections_before_sonic_reference") is not True:
        raise ValueError("Phase plan does not clear IK corrections before SONIC")
    if contract.get("reference_switch_start") != "current_tracked_reference_endpoint":
        raise ValueError("Phase plan does not seed ref switches from the current reference")
    if contract.get("position_and_joint_interpolation") != "quintic_smootherstep_c2":
        raise ValueError("Phase plan does not require C2 quintic reference seams")
    if contract.get("quaternion_interpolation") != "slerp_with_quintic_time_parameter":
        raise ValueError("Phase plan does not require quintic-time quaternion slerp")
    if contract.get("hand_reference_interpolation") != "quintic_smootherstep_c2":
        raise ValueError("Phase plan does not require smooth hand references")
    if contract.get("reference_seam_failure_policy") != "reject_active_motion_switch":
        raise ValueError("Phase plan does not reject failed reference seams")
    for phase in plan.get("phases", []):
        compensation = phase.get("runtime_compensation", {})
        compensation.pop("max_replan_step_m", None)
        compensation.pop("max_replan_wall_time_s", None)
        if "keypoints" not in compensation:
            # Legacy plans inferred authorization from every object binding.
            # Missing explicit selection now migrates fail-closed.
            compensation["keypoints"] = []
            compensation["enabled"] = False
        selected_compensation_keypoints = [
            str(name) for name in compensation.get("keypoints", [])
        ]
        if (
            len(selected_compensation_keypoints)
            != len(set(selected_compensation_keypoints))
            or not set(selected_compensation_keypoints) <= set(KEYPOINT_ORDER)
        ):
            raise ValueError(
                f"Phase {phase.get('name', '')!r} runtime compensation "
                "keypoints must contain unique known keypoint names"
            )
        compensation["keypoints"] = [
            name for name in KEYPOINT_ORDER if name in selected_compensation_keypoints
        ]
        compensation["enabled"] = bool(compensation["keypoints"])
        if schema == "g1_interactive_phase_keypoints_v2":
            forbidden = {
                "position_gate_m",
                "rotation_gate_deg",
                "max_replan_attempts",
            }.intersection(compensation)
            if forbidden:
                raise ValueError(
                    f"Attempt-only Phase plan contains legacy gate fields: {sorted(forbidden)}"
                )
            attempts = int(compensation.get("replan_attempts", 0))
            if bool(compensation.get("enabled", False)) and attempts < 1:
                raise ValueError("Enabled bounded compensation needs at least one attempt")
            compensation["stop_rule"] = (
                "bounded_replan_on_physical_phase_failure"
            )
        else:
            compensation["stop_rule"] = "legacy_error_gate_or_max_attempts"
        prior = validate_joint_posture_prior(
            phase.get("joint_posture_prior"),
            context=f"phase {phase.get('name', '')!r}.joint_posture_prior",
        )
        if prior is not None:
            absolute_default_recovery = (
                prior["representation"] == JOINT_POSTURE_PRIOR_ABSOLUTE
                and phase.get("default_pose_recovery_mode")
                == GROUNDED_DEFAULT_POSE_RECOVERY_MODE
            )
            if prior["representation"] != JOINT_POSTURE_PRIOR_RELATIVE and not absolute_default_recovery:
                raise ValueError("Exported phase posture priors must be phase-start relative")
            phase["joint_posture_prior"] = prior
        phase["phase_start_posture_holds"] = (
            validate_phase_start_posture_holds(
                phase.get("phase_start_posture_holds"),
                context=(
                    f"phase {phase.get('name', '')!r}."
                    "phase_start_posture_holds"
                ),
            )
        )
        heading_reference = phase.get("body_heading_reference")
        if heading_reference is not None and (
            heading_reference != "interaction_entry_v1"
            or phase.get("phase_type") != "spatial_motion"
        ):
            raise ValueError("Unsupported spatial body heading reference")
        recovery_mode = phase.get("default_pose_recovery_mode")
        if recovery_mode in (None, "", False):
            phase.pop("default_pose_recovery_mode", None)
        elif recovery_mode != GROUNDED_DEFAULT_POSE_RECOVERY_MODE:
            raise ValueError(
                f"Phase {phase.get('name', '')!r} has unsupported "
                f"default-pose recovery mode {recovery_mode!r}"
            )
        elif (
            str(phase.get("phase_type")) != "spatial_motion"
            or any(
                bool(target.get("active", False))
                for target in phase.get("keypoints", {}).values()
            )
            or bool(compensation.get("enabled", False))
        ):
            raise ValueError(
                f"Phase {phase.get('name', '')!r} default-pose recovery must "
                "be an unbound spatial phase without compensation"
            )
    authorizations = []
    for phase_index, phase in enumerate(plan.get("phases", [])):
        authorization = phase_runtime_compensation_authorization(
            plan, phase_index
        )
        phase["_runtime_compensation_authorization"] = authorization
        authorizations.append(authorization)
    plan["_source_path"] = str(plan_path)
    plan["_runtime_compensation_authorizations"] = authorizations
    plan["_runtime_compensation_contract_version"] = (
        "explicit_keypoint_cumulative_offset_v4"
        if schema == "g1_interactive_phase_keypoints_v2"
        else "legacy_gate_v1"
    )
    return plan


def load_interactive_task_segment_plan(path: str | Path) -> dict[str, Any]:
    """Load one complete ordered SONIC/IK task export for physical rollout."""

    plan_path = Path(path).expanduser().resolve()
    task_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if str(task_plan.get("schema")) != "g1_interactive_task_segments_v1":
        raise ValueError(
            f"Expected g1_interactive_task_segments_v1, got {task_plan.get('schema')!r}"
        )
    segments = task_plan.get("segments", [])
    if not segments:
        raise ValueError("Interactive task export contains no executable segment")
    if str(segments[0].get("segment_type", "")) != "sonic":
        raise ValueError("The first interactive task segment must be SONIC navigation")
    expected_indices = list(range(len(segments)))
    actual_indices = [int(segment.get("index", -1)) for segment in segments]
    if actual_indices != expected_indices:
        raise ValueError(
            f"Task segment indices must be contiguous: {actual_indices}"
        )
    segment_ids = [str(segment.get("segment_id", "")) for segment in segments]
    if any(not value for value in segment_ids) or len(set(segment_ids)) != len(segment_ids):
        raise ValueError("Task segment ids must be non-empty and unique")
    transitions = task_plan.get("transitions", [])
    if len(transitions) != max(0, len(segments) - 1):
        raise ValueError(
            "Task export must contain exactly one transition per segment boundary"
        )
    for boundary, transition in enumerate(transitions):
        if (
            str(transition.get("from_segment_id")) != segment_ids[boundary]
            or str(transition.get("to_segment_id")) != segment_ids[boundary + 1]
            or transition.get("planning_freezes_simulation_time") is not True
            or transition.get("seam_validation", {}).get(
                "fail_closed_before_reference_activation"
            )
            is not True
        ):
            raise ValueError(f"Invalid task transition at boundary {boundary}")
    normalized = copy.deepcopy(task_plan)
    if not isinstance(normalized.get("execution_context"), dict):
        project_path = _resolve_portable_repo_path(
            str(normalized.get("project_path", "")), anchor_path=plan_path
        )
        project = json.loads(project_path.read_text(encoding="utf-8"))
        _normalize_project_runtime_paths(project, project_path)
        normalized["execution_context"] = {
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
        }
    for index, segment in enumerate(normalized["segments"]):
        segment_type = str(segment.get("segment_type", ""))
        if segment_type == "ik":
            segment["ik_plan"] = load_phase_keypoint_plan(
                plan_path,
                task_segment_id=str(segment.get("segment_id", "")),
            )
        elif segment_type != "sonic":
            raise ValueError(
                f"Segment {index} has unsupported type {segment_type!r}"
            )
    normalized["_source_path"] = str(plan_path)
    return normalized


def live_bound_base_single_sample_compensation(
    *,
    base_target_position_world: Any,
    live_keypoint_position_world: Any,
    current_position_delta_world: Any = (0.0, 0.0, 0.0),
    gain: float = 1.0,
) -> dict[str, Any]:
    """Build one cumulative IK target from an immutable preset error sample.

    A later retry must reconstruct the authored preset from the then-live
    asset base and measure ``preset - actual`` again.  Only the gain-scaled
    increment is accumulated onto ``current_position_delta_world``; the
    compensated target is never used as the error anchor.
    """

    base = np.asarray(base_target_position_world, dtype=np.float64).reshape(3)
    live = np.asarray(live_keypoint_position_world, dtype=np.float64).reshape(3)
    previous_delta = np.asarray(
        current_position_delta_world, dtype=np.float64
    ).reshape(3)
    if (
        not np.isfinite(base).all()
        or not np.isfinite(live).all()
        or not np.isfinite(previous_delta).all()
    ):
        raise ValueError(
            "Base target, live keypoint, and current correction must be finite 3D points"
        )
    gain_value = float(gain)
    if not np.isfinite(gain_value) or gain_value <= 0.0:
        raise ValueError("Compensation gain must be finite and positive")
    measured_error = base - live
    incremental_delta = gain_value * measured_error
    cumulative_delta = previous_delta + incremental_delta
    compensated_target = base + cumulative_delta
    return {
        "base_target_position_world": base.tolist(),
        "live_keypoint_position_world": live.tolist(),
        "measured_error_world": measured_error.tolist(),
        "previous_position_delta_world": previous_delta.tolist(),
        "incremental_position_delta_world": incremental_delta.tolist(),
        "cumulative_position_delta_world": cumulative_delta.tolist(),
        "compensated_target_position_world": compensated_target.tolist(),
        "gate_target_position_world": base.tolist(),
        "gate_uses_compensated_target": False,
        "error_uses_compensated_target": False,
        "accumulates_previous_compensated_target": True,
        "target_offset_accumulates": True,
    }


def bound_keypoint_feedback_error(
    *,
    plan: dict[str, Any],
    runtime_state: dict[str, Any],
    phase_index: int,
    keypoint: str,
    live_object_poses: dict[str, dict[str, Any]],
    live_keypoint_position: Any,
    live_keypoint_quaternion_wxyz: Any,
) -> dict[str, Any]:
    """Measure a live robot keypoint against its immutable object binding.

    The physical goal is always reconstructed from the live top-level asset
    base pose and the immutable base-relative transform stored at export. The
    current cumulative correction is a temporary IK target offset; it never
    rewrites that stored rigid transform and never enters the error/gate.
    """

    target = plan["phases"][int(phase_index)]["keypoints"][str(keypoint)]
    if str(target.get("representation")) != "object_relative":
        raise ValueError(
            f"Runtime bound-keypoint feedback requires object_relative target, "
            f"got {target.get('representation')!r}"
        )
    physical_goal = resolve_exported_phase_keypoint_pose(
        plan,
        runtime_state,
        phase_index=int(phase_index),
        keypoint=str(keypoint),
        live_object_poses=live_object_poses,
        apply_runtime_corrections=False,
    )
    current_reference = resolve_exported_phase_keypoint_pose(
        plan,
        runtime_state,
        phase_index=int(phase_index),
        keypoint=str(keypoint),
        live_object_poses=live_object_poses,
        apply_runtime_corrections=True,
    )
    live_position = np.asarray(live_keypoint_position, dtype=np.float64).reshape(3)
    live_quaternion = normalize_wxyz(live_keypoint_quaternion_wxyz)
    goal_position = np.asarray(physical_goal["position_world"], dtype=np.float64)
    goal_quaternion = normalize_wxyz(physical_goal["quaternion_world_wxyz"])
    position_error = goal_position - live_position
    relative_rotation = wxyz_to_matrix(goal_quaternion) @ wxyz_to_matrix(
        live_quaternion
    ).T
    rotation_cosine = np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0)
    return {
        "object_name": str(target["object_name"]),
        "physical_goal_position_world": goal_position.tolist(),
        "physical_goal_quaternion_wxyz": goal_quaternion.tolist(),
        "gate_target_position_world": goal_position.tolist(),
        "gate_uses_runtime_compensation": False,
        "current_reference_position_world": list(
            current_reference["position_world"]
        ),
        "current_reference_quaternion_wxyz": list(
            current_reference["quaternion_world_wxyz"]
        ),
        "live_keypoint_position_world": live_position.tolist(),
        "live_keypoint_quaternion_wxyz": live_quaternion.tolist(),
        "position_error_world": position_error.tolist(),
        "position_error_m": float(np.linalg.norm(position_error)),
        "rotation_error_deg": float(np.degrees(np.arccos(rotation_cosine))),
        "authored_object_relative_transform_modified": False,
    }


def motion_terminal_reference(
    motion_file: str | Path,
) -> dict[str, np.ndarray]:
    motion_path = Path(motion_file).expanduser().resolve()
    bundle = joblib.load(motion_path)
    motion = bundle.get("constrained_motion")
    if not isinstance(motion, dict):
        raise ValueError(f"Invalid MotionLib bundle: {motion_path}")
    policy = np.asarray(motion["dof"][-1], dtype=np.float64)
    policy_names = [str(name) for name in motion.get("dof_names", POLICY_DOF_NAMES)]
    if len(policy_names) != len(policy):
        raise ValueError(
            f"Policy DoF name/value mismatch: {len(policy_names)} != {len(policy)}"
        )
    extra = np.asarray(
        motion.get("extra_dof", np.empty((len(motion["dof"]), 0)))[-1],
        dtype=np.float64,
    )
    extra_names = [str(name) for name in motion.get("extra_dof_names", [])]
    if len(extra_names) != len(extra):
        raise ValueError(
            f"Extra DoF name/value mismatch: {len(extra_names)} != {len(extra)}"
        )
    by_name = dict(zip(policy_names, policy, strict=True))
    by_name.update(dict(zip(extra_names, extra, strict=True)))
    missing = [name for name in VLA_PICKER_DOF_NAMES if name not in by_name]
    if missing:
        raise ValueError(f"Motion terminal is missing G1 DoFs: {missing}")
    root_quaternion_xyzw = np.asarray(motion["root_rot"][-1], dtype=np.float64)
    root_quaternion_xyzw /= max(
        float(np.linalg.norm(root_quaternion_xyzw)), 1.0e-12
    )
    return {
        "root_position": np.asarray(
            motion["root_trans_offset"][-1], dtype=np.float64
        ),
        "root_quaternion_xyzw": root_quaternion_xyzw,
        "root_quaternion_wxyz": root_quaternion_xyzw[[3, 0, 1, 2]],
        "full_dof": np.asarray(
            [by_name[name] for name in VLA_PICKER_DOF_NAMES], dtype=np.float64
        ),
    }


def plan_hand_phase_motion(
    *,
    source_motion_file: str | Path,
    output_motion_file: str | Path,
    duration_s: float,
    left_target: float,
    right_target: float,
) -> dict[str, Any]:
    """Write a C2 hand-only phase while holding the complete body endpoint."""

    source_path = Path(source_motion_file).expanduser().resolve()
    output_path = Path(output_motion_file).expanduser().resolve()
    bundle = joblib.load(source_path)
    motion = bundle.get("constrained_motion")
    if not isinstance(motion, dict):
        raise ValueError(f"Invalid MotionLib bundle: {source_path}")
    source_frames = int(np.asarray(motion["root_trans_offset"]).shape[0])
    fps = float(motion.get("fps", CONTROL_HZ))
    if source_frames < 1 or abs(fps - CONTROL_HZ) > 1.0e-6:
        raise ValueError(
            f"Hand phase requires a non-empty {CONTROL_HZ} Hz MotionLib"
        )
    frame_count = max(2, int(round(float(duration_s) * fps)) + 1)
    generated: dict[str, Any] = {}
    for key, value in motion.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == source_frames:
            generated[key] = np.repeat(value[-1:], frame_count, axis=0)
        else:
            generated[key] = copy.deepcopy(value)
    old_gripper = np.asarray(
        motion.get("gripper_target", np.zeros((source_frames, 2))),
        dtype=np.float64,
    )
    if old_gripper.shape != (source_frames, 2):
        raise ValueError(
            f"Source gripper_target must have shape ({source_frames}, 2), "
            f"got {old_gripper.shape}"
        )
    start = old_gripper[-1]
    target = np.clip(
        np.asarray([left_target, right_target], dtype=np.float64), 0.0, 1.0
    )
    u = np.linspace(0.0, 1.0, frame_count, dtype=np.float64)
    alpha = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    generated["gripper_target"] = (
        start[None, :] + alpha[:, None] * (target - start)[None, :]
    )
    generated["fps"] = CONTROL_HZ
    generated["phase_reference_owner"] = "interactive_hand_phase"
    generated["reference_seam"] = {
        "source_endpoint_kept_once": True,
        "frame0_equals_source_endpoint": True,
        "interpolation": "quintic_smootherstep_c2",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"constrained_motion": generated}, output_path, compress=3)
    return {
        "motion_file": str(output_path),
        "frames": frame_count,
        "duration_s": (frame_count - 1) / fps,
        "start_gripper_target": start.tolist(),
        "end_gripper_target": target.tolist(),
        "simulation_time_advanced_during_planning": False,
        "seam_validation": {"passed": True, "frame0_equals_source_endpoint": True},
    }


def set_motion_gripper_target(
    motion_file: str | Path,
    *,
    left_target: float,
    right_target: float,
    start_left_target: float | None = None,
    start_right_target: float | None = None,
) -> dict[str, Any]:
    """Attach a constant or C2-transitioned physical hand reference."""

    motion_path = Path(motion_file).expanduser().resolve()
    bundle = joblib.load(motion_path)
    motion = bundle.get("constrained_motion")
    if not isinstance(motion, dict):
        raise ValueError(f"Invalid MotionLib bundle: {motion_path}")
    frames = int(np.asarray(motion["root_trans_offset"]).shape[0])
    closure = np.clip(
        np.asarray([left_target, right_target], dtype=np.float64), 0.0, 1.0
    )
    if start_left_target is None and start_right_target is None:
        values = np.repeat(closure[None, :], frames, axis=0)
        mode = "constant"
    else:
        if start_left_target is None or start_right_target is None:
            raise ValueError("Both start hand targets must be provided together")
        start = np.clip(
            np.asarray(
                [start_left_target, start_right_target], dtype=np.float64
            ),
            0.0,
            1.0,
        )
        u = np.linspace(0.0, 1.0, frames, dtype=np.float64)
        alpha = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        values = start[None, :] + alpha[:, None] * (
            closure - start
        )[None, :]
        mode = "quintic_smootherstep_c2"
    motion["gripper_target"] = values
    joblib.dump(bundle, motion_path, compress=3)
    return {
        "motion_file": str(motion_path),
        "frames": frames,
        "gripper_target": closure.tolist(),
        "interpolation": mode,
    }


def plan_default_pose_return_motion(
    *,
    source_motion_file: str | Path,
    output_motion_file: str | Path,
    default_full_dof_mujoco: Any,
    runtime_mjcf_path: str | Path,
    transition_s: float = 1.0,
    hold_s: float = 2.0,
    left_gripper_target: float = 0.0,
    right_gripper_target: float = 0.0,
    reference_quality_gates_diagnostics_only: bool = False,
) -> dict[str, Any]:
    """Return to the shared default DoFs with a grounded support trajectory."""

    source_path = Path(source_motion_file).expanduser().resolve()
    output_path = Path(output_motion_file).expanduser().resolve()
    bundle = joblib.load(source_path)
    source = bundle.get("constrained_motion")
    if not isinstance(source, dict):
        raise ValueError(f"Invalid MotionLib bundle: {source_path}")
    fps = float(source.get("fps", CONTROL_HZ))
    if abs(fps - CONTROL_HZ) > 1.0e-6:
        raise ValueError("Default-pose return requires a 50 Hz source")
    if not np.isfinite(transition_s) or float(transition_s) <= 0.0:
        raise ValueError("Default-pose return transition_s must be positive")
    if not np.isfinite(hold_s) or float(hold_s) < 0.0:
        raise ValueError("Default-pose return hold_s must be non-negative")
    source_frames = int(np.asarray(source["dof"]).shape[0])
    target_full = np.asarray(default_full_dof_mujoco, dtype=np.float64).copy()
    if target_full.shape != (len(VLA_PICKER_DOF_NAMES),) or not np.isfinite(target_full).all():
        raise ValueError("Default pose must be a finite explicit MuJoCo 29-DoF vector")
    policy_names = [str(v) for v in source.get("dof_names", POLICY_DOF_NAMES)]
    extra_names = [str(v) for v in source.get("extra_dof_names", [])]
    source_policy = np.asarray(source["dof"][-1], dtype=np.float64)
    source_extra = np.asarray(source.get("extra_dof", np.empty((source_frames, 0)))[-1], dtype=np.float64)
    source_by_name = dict(zip(policy_names, source_policy, strict=True))
    source_by_name.update(dict(zip(extra_names, source_extra, strict=True)))
    target_by_name = dict(zip(VLA_PICKER_DOF_NAMES, target_full, strict=True))
    missing = [name for name in (*policy_names, *extra_names) if name not in target_by_name]
    if missing:
        raise ValueError(f"Default pose is missing active MotionLib joints: {missing}")

    transition_frames = max(2, int(round(float(transition_s) * fps)) + 1)
    hold_frames = max(0, int(round(float(hold_s) * fps)))
    total_frames = transition_frames + hold_frames
    u = np.linspace(0.0, 1.0, transition_frames, dtype=np.float64)
    alpha = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    generated: dict[str, Any] = {}
    for key, value in source.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == source_frames:
            generated[key] = np.repeat(value[-1:], total_frames, axis=0)
        else:
            generated[key] = copy.deepcopy(value)
    target_policy = np.asarray([target_by_name[name] for name in policy_names])
    policy_transition = source_policy[None, :] + alpha[:, None] * (
        target_policy - source_policy
    )[None, :]
    generated["dof"][:transition_frames] = policy_transition
    generated["dof"][transition_frames:] = target_policy
    if extra_names:
        target_extra = np.asarray([target_by_name[name] for name in extra_names])
        extra_transition = source_extra[None, :] + alpha[:, None] * (
            target_extra - source_extra
        )[None, :]
        generated["extra_dof"][:transition_frames] = extra_transition
        generated["extra_dof"][transition_frames:] = target_extra
    closure = np.clip(
        np.asarray([left_gripper_target, right_gripper_target], dtype=np.float64),
        0.0,
        1.0,
    )
    generated["gripper_target"] = np.repeat(closure[None, :], total_frames, axis=0)
    source_root_quaternion_xyzw = np.asarray(
        source["root_rot"][-1], dtype=np.float64
    )
    source_root_quaternion_xyzw /= max(
        float(np.linalg.norm(source_root_quaternion_xyzw)), 1.0e-12
    )
    source_root_quaternion_wxyz = source_root_quaternion_xyzw[[3, 0, 1, 2]]
    level_root_quaternion_wxyz = yaw_wxyz(
        yaw_from_wxyz(source_root_quaternion_wxyz)
    )
    level_root_quaternion_xyzw = level_root_quaternion_wxyz[[1, 2, 3, 0]]
    root_rotation_transition = Slerp(
        [0.0, 1.0],
        Rotation.from_quat(
            np.asarray(
                [
                    source_root_quaternion_xyzw,
                    level_root_quaternion_xyzw,
                ],
                dtype=np.float64,
            )
        ),
    )(alpha).as_quat()
    generated["root_rot"][:transition_frames] = root_rotation_transition.astype(
        np.asarray(source["root_rot"]).dtype,
        copy=False,
    )
    generated["root_rot"][transition_frames:] = level_root_quaternion_xyzw
    grounded_roots, grounding = ground_root_height_trajectory_from_foot_geometry(
        root_positions=generated["root_trans_offset"],
        root_quaternions_xyzw=generated["root_rot"],
        policy_dof=generated["dof"],
        mjcf_path=runtime_mjcf_path,
        target_ground_clearance_m=0.0,
        support_transition_progress=np.concatenate([alpha, np.ones(hold_frames)]),
    )
    generated["root_trans_offset"] = grounded_roots.astype(
        np.asarray(source["root_trans_offset"]).dtype,
        copy=False,
    )
    motion_mjcf_path = (
        Path(__file__).resolve().parents[1]
        / "data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml"
    )
    generated["pose_aa"] = _build_pose_aa_from_root_and_dof(
        root_rot_xyzw=np.asarray(generated["root_rot"], dtype=np.float64),
        dof=np.asarray(generated["dof"], dtype=np.float32),
        mjcf_path=motion_mjcf_path,
    ).astype(np.asarray(source["pose_aa"]).dtype, copy=False)
    generated["phase_reference_owner"] = "interactive_default_pose_return"
    generated["default_pose_return"] = {
        "transition_s": (transition_frames - 1) / fps,
        "hold_s": hold_frames / fps,
        "root_xy_and_yaw_held": True,
        "root_roll_pitch_leveled": True,
        "root_z_grounded_from_actual_foot_geometry": True,
        "foot_support_grounding": grounding,
        "interpolation": "quintic_smootherstep_c2",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"constrained_motion": generated}, output_path, compress=3)
    foot_ground_validation = validate_motionlib_foot_ground_clearance(
        output_path,
        mjcf_path=runtime_mjcf_path,
        ground_clearance_m=0.0,
        penetration_tolerance_m=0.0005,
    )
    foot_ground_validation["gate_mode"] = (
        "diagnostic_only"
        if reference_quality_gates_diagnostics_only
        else "fail_closed"
    )
    if (
        foot_ground_validation["passed"] is not True
        and not reference_quality_gates_diagnostics_only
    ):
        raise RuntimeError(
            "Refusing to switch to the final default-pose reference because "
            "its grounded MotionLib places a foot below the floor: "
            f"{foot_ground_validation}"
        )
    return {
        "motion_file": str(output_path),
        "frames": total_frames,
        "transition_s": (transition_frames - 1) / fps,
        "hold_s": hold_frames / fps,
        "foot_support_grounding": grounding,
        "foot_ground_validation": foot_ground_validation,
        "seam_validation": {
            "passed": True,
            "frame0_equals_source_endpoint": True,
            "root_xy_and_yaw_held_at_final_reference": True,
            "root_roll_pitch_leveled_at_final_reference": True,
            "root_z_grounded_from_actual_foot_geometry": True,
        },
        "simulation_time_advanced_during_planning": False,
    }


@reuse_mjcf_models_during_call
def plan_phase_keypoint_motion(
    *,
    plan: dict[str, Any] | str | Path,
    phase_index: int,
    source_motion_file: str | Path,
    runtime_mjcf_path: str | Path,
    output_motion_file: str | Path,
    live_object_poses: dict[str, dict[str, Any]],
    runtime_state: dict[str, Any] | None = None,
    reference_quality_gates_diagnostics_only: bool = False,
) -> dict[str, Any]:
    """Solve and write exactly one phase from the current reference endpoint.

    Every authored active keypoint participates in the full-body IK. The output
    begins with the source reference endpoint exactly once.
    """

    planning_started = time.perf_counter()

    loaded_plan = load_phase_keypoint_plan(plan) if not isinstance(plan, dict) else plan
    index = int(phase_index)
    phase = loaded_plan["phases"][index]
    if str(phase["phase_type"]) in {"open_hand", "close_hand"}:
        raise ValueError("Hand-only phases do not generate a body MotionLib")
    state = (
        runtime_state
        if runtime_state is not None
        else new_phase_keypoint_runtime_state(loaded_plan)
    )
    terminal = motion_terminal_reference(source_motion_file)
    # Capture once for this atomic IK segment; compensation and later phases
    # must never promote their already-drifted endpoint to a new heading goal.
    entry_heading = state.setdefault(
        "interaction_entry_heading_rad",
        float(yaw_from_wxyz(terminal["root_quaternion_wxyz"])),
    )
    heading_reference = phase.get("body_heading_reference")
    if heading_reference not in (None, "interaction_entry_v1"):
        raise ValueError("Unsupported body heading reference")
    project_path = Path(loaded_plan["project_path"]).expanduser().resolve()
    project = json.loads(project_path.read_text(encoding="utf-8"))
    _normalize_project_runtime_paths(project, project_path)
    task_segment_id = str(loaded_plan.get("_task_segment_id", "")).strip()
    if task_segment_id:
        activate_task_segment(project, task_segment_id, sync_current=False)
    ensure_phase_schema(project)
    project.pop("solution", None)
    task_plan = loaded_plan.get("_task_segment_plan", {})
    execution_context = (
        task_plan.get("execution_context", {})
        if isinstance(task_plan, dict)
        else {}
    )
    shared_default_full_dof = np.asarray(
        execution_context.get(
            "navigation_default_full_dof_mujoco",
            project["robot"]["default_full_dof"],
        ),
        dtype=np.float64,
    ).reshape(len(VLA_PICKER_DOF_NAMES)).copy()
    project["scene"]["mjcf_path"] = str(
        Path(runtime_mjcf_path).expanduser().resolve()
    )
    project["robot"]["interaction_start"] = {
        "position": terminal["root_position"].tolist(),
        "yaw_rad": yaw_from_wxyz(terminal["root_quaternion_wxyz"]),
        # Preserve the complete active-reference root orientation for this
        # frozen-time replan.  Yaw-only authoring state is insufficient at a
        # compensation seam because the tracked pelvis may carry legitimate
        # roll/pitch from the preceding whole-body IK reference.
        "quaternion_wxyz": terminal["root_quaternion_wxyz"].tolist(),
    }
    project["robot"]["default_full_dof"] = terminal["full_dof"].tolist()
    root_regularization_override = os.environ.get(
        "G1_PHASE_KEYPOINT_ROOT_POSITION_REGULARIZATION", ""
    ).strip()
    if root_regularization_override:
        project["solver"]["root_position_regularization"] = float(
            root_regularization_override
        )
    authored_phase = copy.deepcopy(
        project["timeline"]["keyframes"][index]
    )
    authored_phase["label"] = str(phase["name"])
    authored_phase["phase_type"] = str(phase["phase_type"])
    authored_phase["duration_s"] = float(phase["duration_s"])
    authored_phase["time_s"] = float(phase["duration_s"])
    authored_phase["phase_start_posture_holds"] = (
        validate_phase_start_posture_holds(
            phase.get("phase_start_posture_holds"),
            context=(
                f"phase {phase.get('name', '')!r}."
                "phase_start_posture_holds"
            ),
        )
    )
    default_pose_recovery_mode = phase.get("default_pose_recovery_mode")
    if default_pose_recovery_mode is not None:
        authored_phase["default_pose_recovery_mode"] = str(
            default_pose_recovery_mode
        )
    else:
        authored_phase.pop("default_pose_recovery_mode", None)
    (
        compensation_posture_base,
        current_phase_corrections,
    ) = resolve_phase_compensation_posture_base(
        state,
        phase_index=index,
        phase_entry_full_dof=terminal["full_dof"],
    )
    compensation_root_base = resolve_phase_compensation_root_base(
        state,
        phase_index=index,
        phase_entry_root_position=terminal["root_position"],
        phase_entry_root_quaternion_wxyz=terminal[
            "root_quaternion_wxyz"
        ],
    )
    # Explicit default recovery owns a shared absolute target. It must not
    # pass through the ordinary phase-relative posture-delta resolver.
    resolved_posture_prior = (
        resolve_phase_joint_posture_prior_target(
            phase,
            state,
            phase_index=index,
            phase_entry_full_dof=terminal["full_dof"],
        )
        if default_pose_recovery_mode is None else None
    )
    exported_posture_prior = None
    posture_prior_base = None
    posture_prior_target = None
    if default_pose_recovery_mode is not None:
        if compensation_posture_base is not None or current_phase_corrections:
            raise RuntimeError(
                "Grounded default-pose recovery cannot own Cartesian "
                "compensation"
            )
        exported_posture_prior = {
            "representation": "shared_navigation_default_full_dof"
        }
        posture_prior_base = terminal["full_dof"].copy()
        posture_prior_target = shared_default_full_dof.copy()
        authored_phase["joint_posture_prior"] = {
            "enabled": True,
            "representation": JOINT_POSTURE_PRIOR_ABSOLUTE,
            "joint_names": list(VLA_PICKER_DOF_NAMES),
            "target_full_dof": shared_default_full_dof.tolist(),
            "soft_constraint_only": True,
            "regularization_source": JOINT_POSTURE_REGULARIZATION_SOURCE,
        }
    elif compensation_posture_base is not None:
        # The corrected palm point is still a Cartesian target.  This nominal
        # only keeps the rest of the robot close to the original authored IK
        # endpoint; it never writes joints or weakens foot/other keypoint
        # constraints.  Repeated attempts reuse the first captured base.
        exported_posture_prior = {
            "enabled": True,
            "representation": JOINT_POSTURE_PRIOR_ABSOLUTE,
            "joint_names": list(VLA_PICKER_DOF_NAMES),
            "target_full_dof": compensation_posture_base.tolist(),
            "soft_constraint_only": True,
            "regularization_source": JOINT_POSTURE_REGULARIZATION_SOURCE,
        }
        posture_prior_base = compensation_posture_base.copy()
        posture_prior_target = compensation_posture_base.copy()
        authored_phase["joint_posture_prior"] = copy.deepcopy(
            exported_posture_prior
        )
        project["solver"]["joint_regularization"] = max(
            float(project["solver"].get("joint_regularization", 0.10)),
            COMPENSATION_JOINT_REGULARIZATION,
        )
        project["solver"]["lower_body_regularization"] = max(
            float(project["solver"].get("lower_body_regularization", 0.65)),
            COMPENSATION_LOWER_BODY_REGULARIZATION,
        )
        project["solver"]["root_position_regularization"] = max(
            float(project["solver"].get("root_position_regularization", 2.5)),
            COMPENSATION_ROOT_POSITION_REGULARIZATION,
        )
        project["solver"]["root_rotation_regularization"] = max(
            float(project["solver"].get("root_rotation_regularization", 1.2)),
            COMPENSATION_ROOT_ROTATION_REGULARIZATION,
        )
        project["solver"]["foot_position_weight"] = max(
            float(project["solver"].get("foot_position_weight", 40.0)),
            COMPENSATION_FOOT_POSITION_WEIGHT,
        )
        project["solver"]["foot_tilt_weight"] = max(
            float(project["solver"].get("foot_tilt_weight", 8.0)),
            COMPENSATION_FOOT_TILT_WEIGHT,
        )
        if compensation_root_base is None:
            raise RuntimeError(
                "Compensation joint and root posture bases must be captured "
                "together"
            )
        project["solver"]["posture_stability_enabled"] = True
        project["solver"]["posture_stability_diagnostics_only"] = bool(
            reference_quality_gates_diagnostics_only
        )
        project["solver"]["posture_stability_root_position"] = (
            compensation_root_base["position"].tolist()
        )
        project["solver"]["posture_stability_root_quaternion_wxyz"] = (
            compensation_root_base["quaternion_wxyz"].tolist()
        )
        project["solver"]["posture_stability_joint_target_full_dof"] = (
            compensation_posture_base.tolist()
        )
        project["solver"]["posture_stability_joint_regularization"] = {
            "waist_roll_joint": 6.0,
            "waist_pitch_joint": 6.0,
            "left_ankle_pitch_joint": 6.0,
            "left_ankle_roll_joint": 6.0,
            "right_ankle_pitch_joint": 6.0,
            "right_ankle_roll_joint": 6.0,
        }
        project["solver"]["posture_stability_max_root_position_delta_m"] = (
            COMPENSATION_MAX_ROOT_POSITION_DELTA_M
        )
        project["solver"]["posture_stability_max_root_tilt_delta_deg"] = (
            COMPENSATION_MAX_ROOT_TILT_DELTA_DEG
        )
        project["solver"]["posture_stability_max_waist_tilt_delta_rad"] = (
            COMPENSATION_MAX_WAIST_TILT_DELTA_RAD
        )
        project["solver"]["posture_stability_max_foot_tilt_delta_deg"] = (
            COMPENSATION_MAX_FOOT_TILT_DELTA_DEG
        )
    elif resolved_posture_prior is not None:
        exported_posture_prior = resolved_posture_prior["exported"]
        posture_prior_base = resolved_posture_prior["base_full_dof"]
        posture_prior_target = resolved_posture_prior["target_full_dof"]
        authored_phase["joint_posture_prior"] = copy.deepcopy(
            resolved_posture_prior["solver_prior"]
        )
    else:
        authored_phase.pop("joint_posture_prior", None)
    runtime_owned_keypoints: list[str] = []
    for keypoint in KEYPOINT_ORDER:
        target = phase["keypoints"][keypoint]
        pose = authored_phase["poses"][keypoint]
        pose["constrained"] = False
        pose["link_enabled"] = False
        if not bool(target["active"]):
            continue
        resolved = resolve_exported_phase_keypoint_pose(
            loaded_plan,
            state,
            phase_index=index,
            keypoint=keypoint,
            live_object_poses=live_object_poses,
        )
        pose["position"] = resolved["position_world"]
        pose["quaternion_wxyz"] = normalize_wxyz(
            resolved["quaternion_world_wxyz"]
        ).tolist()
        pose["orientation_enabled"] = bool(
            resolved["orientation_enabled"]
        )
        pose["constrained"] = True
        runtime_owned_keypoints.append(keypoint)
    functional_hands = [
        keypoint
        for keypoint in ("left_hand", "right_hand")
        if keypoint in runtime_owned_keypoints
        and str(phase["keypoints"][keypoint].get("representation", ""))
        == "object_relative"
    ]
    if functional_hands:
        project["solver"]["keypoint_position_weight_scale"] = {
            keypoint: FUNCTIONAL_HAND_POSITION_WEIGHT_SCALE
            for keypoint in functional_hands
        }
        project["solver"]["keypoint_rotation_weight_scale"] = {
            keypoint: FUNCTIONAL_HAND_ROTATION_WEIGHT_SCALE
            for keypoint in functional_hands
        }
    if heading_reference is not None:
        project["solver"]["interaction_entry_heading_rad"] = float(entry_heading)
        # Preserve existing Cartesian positions and roll/pitch intent. Only
        # explicitly oriented body targets receive the declared heading source.
        for keypoint in ("pelvis", "head"):
            pose = authored_phase["poses"][keypoint]
            if pose.get("constrained") and pose.get("orientation_enabled"):
                rotation = Rotation.from_quat(
                    normalize_wxyz(pose["quaternion_wxyz"])[[1, 2, 3, 0]]
                )
                rpy = rotation.as_euler("xyz")
                rpy[2] = float(entry_heading)
                pose["quaternion_wxyz"] = Rotation.from_euler(
                    "xyz", rpy
                ).as_quat()[[3, 0, 1, 2]].tolist()
    else:
        project["solver"].pop("interaction_entry_heading_rad", None)
    project["timeline"]["keyframes"] = [authored_phase]
    project["timeline"]["duration_defaults_version"] = "phase_default_3s_v1"
    project["solver"]["lock_root"] = False
    project["solver"]["lock_lower_body"] = False
    # The former coarse authored-endpoint solve did not seed or otherwise
    # affect the dense 50 Hz solve below; its result was overwritten by the
    # final dense record before export. Keep the timing field for ABI-stable
    # diagnostics, but avoid paying for a redundant optimization.
    endpoint_solve_s = 0.0
    functional_pregrasp: dict[str, Any] | None = None
    pregrasp_ik_result: dict[str, Any] | None = None
    pregrasp_solve_s = 0.0
    pregrasp_clearance_m = max(
        0.0,
        float(
            os.environ.get(
                "G1_PHASE_KEYPOINT_FUNCTIONAL_PREGRASP_CLEARANCE_M", "0.0"
            )
        ),
    )
    bound_hands = [
        keypoint
        for keypoint in ("left_hand", "right_hand")
        if bool(phase["keypoints"][keypoint]["active"])
        and str(phase["keypoints"][keypoint].get("representation", ""))
        == "object_relative"
    ]
    if pregrasp_clearance_m > 0.0 and len(bound_hands) == 1:
        bound_hand = bound_hands[0]
        object_name = str(phase["keypoints"][bound_hand]["object_name"])
        live_object = live_object_poses.get(object_name)
        if not isinstance(live_object, dict):
            raise ValueError(
                "Functional pregrasp requires the live pose of bound object "
                f"{object_name!r}"
            )
        target_position = np.asarray(
            authored_phase["poses"][bound_hand]["position"], dtype=np.float64
        )
        object_position = np.asarray(
            live_object["position"], dtype=np.float64
        ).reshape(3)
        outward = target_position - object_position
        outward_norm = float(np.linalg.norm(outward))
        if outward_norm <= 1.0e-6:
            raise ValueError(
                "Functional pregrasp cannot infer an outward approach axis "
                f"for {bound_hand!r} and {object_name!r}"
            )
        outward /= outward_norm
        pregrasp_position = target_position + pregrasp_clearance_m * outward
        pregrasp_phase = copy.deepcopy(authored_phase)
        pregrasp_phase.pop("joint_posture_prior", None)
        pregrasp_phase["poses"][bound_hand]["position"] = (
            pregrasp_position.tolist()
        )
        project["timeline"]["keyframes"] = [pregrasp_phase]
        project.pop("solution", None)
        pregrasp_started = time.perf_counter()
        pregrasp_solution = solve_project_keyframes(project)
        pregrasp_solve_s = time.perf_counter() - pregrasp_started
        pregrasp_record = pregrasp_solution["records"][0]
        pregrasp_root_quaternion_wxyz = normalize_wxyz(
            pregrasp_solution["solved_root_quaternions_wxyz"][0]
        )
        pregrasp_ik_result = {
            "root_position": np.asarray(
                pregrasp_solution["solved_root_positions"][0], dtype=np.float64
            ).tolist(),
            "root_quaternion_xyzw": pregrasp_root_quaternion_wxyz[
                [1, 2, 3, 0]
            ].tolist(),
            "dof": np.asarray(
                pregrasp_solution["solved_full_dof"][0], dtype=np.float64
            ).tolist(),
            "dof_names": list(VLA_PICKER_DOF_NAMES),
            "controlled_ik_joints": [
                str(name)
                for name in pregrasp_solution["controlled_joint_names"]
            ],
            "position_error_m": float(pregrasp_record["position_error_m"]),
            "rotation_error_deg": float(
                pregrasp_record["rotation_error_deg"]
            ),
        }
        functional_pregrasp = {
            "enabled": True,
            "keypoint": bound_hand,
            "object_name": object_name,
            "clearance_m": pregrasp_clearance_m,
            "outward_axis_world": outward.tolist(),
            "position_world": pregrasp_position.tolist(),
            "ik_position_error_m": float(pregrasp_record["position_error_m"]),
            "ik_rotation_error_deg": float(
                pregrasp_record["rotation_error_deg"]
            ),
        }
    output_path = Path(output_motion_file).expanduser().resolve()
    total_frames = max(
        1, int(round(float(phase["duration_s"]) * CONTROL_HZ))
    )
    # Finish the C2 move inside the authored phase and use its final 0.6 s as
    # an endpoint settle.  This is not an inter-phase pause: it is part of the
    # phase's declared duration and prevents feedback from sampling the
    # tracker's predictable interpolation tail at the very first terminal
    # frame.
    terminal_settle_frames = min(
        max(0, total_frames - 1),
        int(
            round(
                min(
                    0.10 if functional_pregrasp is not None else 0.60,
                    float(phase["duration_s"]) / 3.0,
                )
                * CONTROL_HZ
            )
        ),
    )
    interpolation_frames = max(1, total_frames - terminal_settle_frames)
    motion_mjcf_path = (
        Path(__file__).resolve().parents[1]
        / "data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml"
    )
    if pregrasp_ik_result is None:
        movement_duration_s = interpolation_frames / CONTROL_HZ
        authored_phase["duration_s"] = movement_duration_s
        authored_phase["time_s"] = movement_duration_s
        project["timeline"]["keyframes"] = [authored_phase]
    else:
        final_approach_duration_s = max(
            1.0 / CONTROL_HZ,
            float(
                os.environ.get(
                    "G1_PHASE_KEYPOINT_FUNCTIONAL_FINAL_APPROACH_S", "0.40"
                )
            ),
        )
        final_approach_frames = min(
            max(1, interpolation_frames - 1),
            int(round(final_approach_duration_s * CONTROL_HZ)),
        )
        pregrasp_frames = max(1, interpolation_frames - final_approach_frames)
        pregrasp_phase = copy.deepcopy(pregrasp_phase)
        pregrasp_phase["duration_s"] = pregrasp_frames / CONTROL_HZ
        pregrasp_phase["time_s"] = pregrasp_frames / CONTROL_HZ
        authored_phase["duration_s"] = final_approach_frames / CONTROL_HZ
        authored_phase["time_s"] = interpolation_frames / CONTROL_HZ
        project["timeline"]["keyframes"] = [pregrasp_phase, authored_phase]

    # Endpoint-only joint interpolation is not safe for a floating-base
    # humanoid: even when both endpoints have grounded feet, nonlinear FK can
    # drive the soles through the floor between them.  Sample the authored
    # Cartesian transition at 50 Hz and solve every sample while MuJoCo time is
    # frozen.  The active source already passed its own ground gate, so use
    # zero requested clearance to preserve the exact frame-0 seam.
    project["solver"]["foot_ground_clearance_m"] = 0.0
    dense_project = copy.deepcopy(project)
    dense_project["timeline"] = build_dense_spatial_timeline(project)
    # Adjacent 20 ms targets use the previous solution as their seed. A small
    # bounded iteration budget is sufficient here and avoids multiplying the
    # endpoint solver's conservative 320-evaluation budget by every frame.
    dense_project["solver"]["max_nfev"] = min(
        int(dense_project["solver"].get("max_nfev", 320)),
        int(os.environ.get("G1_PHASE_DENSE_IK_MAX_NFEV", "24")),
    )
    dense_project["solver"]["jacobian_mode"] = os.environ.get(
        "G1_PHASE_DENSE_IK_JACOBIAN_MODE",
        "colored_kinematic_finite_difference",
    )
    dense_solver_joint_step_rad = float(
        os.environ.get("G1_PHASE_DENSE_IK_MAX_JOINT_STEP_RAD", "0.04")
    )
    dense_acceptance_dof_step_rad = DENSE_MAX_CONSECUTIVE_DOF_STEP_RAD
    runtime_ik_profile = execution_context.get("runtime_ik_profile")
    if runtime_ik_profile is not None:
        if not isinstance(runtime_ik_profile, dict) or runtime_ik_profile.get(
            "schema"
        ) != "g1_task_dense_ik_quality_profile_v1":
            raise ValueError("Unsupported runtime IK quality profile")
        dense_solver_joint_step_rad = float(
            runtime_ik_profile.get(
                "solver_target_maximum_consecutive_joint_step_rad",
                dense_solver_joint_step_rad,
            )
        )
        dense_acceptance_dof_step_rad = float(
            runtime_ik_profile.get(
                "acceptance_maximum_consecutive_dof_step_rad",
                DENSE_MAX_CONSECUTIVE_DOF_STEP_RAD,
            )
        )
        if not 0.0 < dense_solver_joint_step_rad <= dense_acceptance_dof_step_rad:
            raise ValueError(
                "Runtime IK profile requires a positive solver target no larger "
                "than its acceptance limit"
            )
    dense_project["solver"]["maximum_consecutive_joint_step_rad"] = (
        dense_solver_joint_step_rad
    )
    dense_project["solver"]["maximum_consecutive_root_step_m"] = float(
        os.environ.get("G1_PHASE_DENSE_IK_MAX_ROOT_STEP_M", "0.006")
    )
    dense_project["solver"][
        "maximum_consecutive_root_rotation_step_rad"
    ] = float(
        os.environ.get("G1_PHASE_DENSE_IK_MAX_ROOT_ROTATION_STEP_RAD", "0.03")
    )
    dense_project.pop("solution", None)
    dense_started = time.perf_counter()
    dense_backend = os.environ.get("G1_PHASE_DENSE_IK_RESIDUAL_BACKEND")
    dense_solution = (
        solve_project_keyframes(dense_project, residual_backend=dense_backend)
        if dense_backend is not None else solve_project_keyframes(dense_project)
    )
    gpu_batches = sum(int(item.get("gpu_jacobian_batch_count", 0))
                      for item in dense_solution["records"])
    dense_solve_s = time.perf_counter() - dense_started
    # Runtime diagnostics and any downstream acceptance logic must describe
    # the endpoint actually written to MotionLib, not the earlier coarse
    # endpoint solve used to construct optional approach metadata.
    record = dense_solution["records"][-1]
    motion_write_started = time.perf_counter()
    append_summary = _write_dense_runtime_phase_motion(
        source_motion_file=source_motion_file,
        output_motion_file=output_path,
        solved_full_dof=dense_solution["solved_full_dof"],
        solved_root_positions=dense_solution["solved_root_positions"],
        solved_root_quaternions_wxyz=dense_solution[
            "solved_root_quaternions_wxyz"
        ],
        terminal_settle_frames=terminal_settle_frames,
        motion_mjcf_path=motion_mjcf_path,
        reference_quality_gates_diagnostics_only=(
            reference_quality_gates_diagnostics_only
        ),
        maximum_consecutive_dof_step_rad=dense_acceptance_dof_step_rad,
    )
    motion_write_s = time.perf_counter() - motion_write_started
    append_summary["dense_cartesian_source_keyframes"] = len(
        project["timeline"]["keyframes"]
    )
    append_summary["dense_cartesian_maximum_position_error_m"] = float(
        dense_solution["maximum_position_error_m"]
    )
    append_summary["dense_cartesian_maximum_rotation_error_deg"] = float(
        dense_solution["maximum_rotation_error_deg"]
    )
    append_summary["runtime_ik_quality_profile"] = {
        "schema": "g1_applied_dense_ik_quality_profile_v1",
        "task_id": str(execution_context.get("task_id", "")),
        "solver_target_maximum_consecutive_joint_step_rad": (
            dense_solver_joint_step_rad
        ),
        "acceptance_maximum_consecutive_dof_step_rad": (
            dense_acceptance_dof_step_rad
        ),
        "task_profile_applied": runtime_ik_profile is not None,
    }
    if functional_pregrasp is not None:
        append_summary["functional_pregrasp_frames"] = pregrasp_frames
        append_summary["functional_final_approach_frames"] = (
            final_approach_frames
        )
        append_summary["functional_final_approach_duration_s"] = (
            final_approach_frames / CONTROL_HZ
        )
    validation_started = time.perf_counter()
    foot_ground_validation = validate_motionlib_foot_ground_clearance(
        output_path,
        mjcf_path=runtime_mjcf_path,
        ground_clearance_m=0.0,
        penetration_tolerance_m=float(
            project["solver"].get(
                "foot_ground_penetration_tolerance_m", 0.0005
            )
        ),
    )
    validation_s = time.perf_counter() - validation_started
    foot_ground_validation["gate_mode"] = (
        "diagnostic_only"
        if reference_quality_gates_diagnostics_only
        else "fail_closed"
    )
    if (
        foot_ground_validation["passed"] is not True
        and not reference_quality_gates_diagnostics_only
    ):
        raise RuntimeError(
            "Refusing to switch phase reference because its interpolated "
            "MotionLib places a foot below the ground: "
            f"{foot_ground_validation}"
        )
    seam_validation = append_summary.get("seam_validation", {})
    if (
        seam_validation.get("passed") is not True
        and not reference_quality_gates_diagnostics_only
    ):
        raise RuntimeError(
            "Refusing to switch phase reference because its MotionLib seam "
            f"did not pass validation: {seam_validation}"
        )
    summary = {
        "schema": "g1_runtime_phase_keypoint_motion_v1",
        "phase_plan_file": str(loaded_plan.get("_source_path", "")),
        "phase_index": index,
        "phase_name": str(phase["name"]),
        "phase_type": str(phase["phase_type"]),
        "source_motion_file": str(Path(source_motion_file).resolve()),
        "motion_file": str(output_path),
        "source_is_current_reference_endpoint": True,
        "preview_solution_used": False,
        "root_locked": False,
        "lower_body_locked": False,
        "all_authored_active_keypoints_owned": True,
        "runtime_owned_keypoints": runtime_owned_keypoints,
        "functional_hand_priority": {
            "keypoints": functional_hands,
            "position_weight_scale": (
                FUNCTIONAL_HAND_POSITION_WEIGHT_SCALE
                if functional_hands
                else 1.0
            ),
            "rotation_weight_scale": (
                FUNCTIONAL_HAND_ROTATION_WEIGHT_SCALE
                if functional_hands
                else 1.0
            ),
            "joint_override_used": False,
        },
        "phase_start_posture_holds": copy.deepcopy(
            authored_phase["phase_start_posture_holds"]
        ),
        "default_pose_recovery_mode": default_pose_recovery_mode,
        "body_heading_reference": heading_reference,
        "interaction_entry_heading_rad": float(entry_heading),
        "resolved_live_object_poses": copy.deepcopy(live_object_poses),
        "runtime_correction_event_count": len(
            state.get("correction_events", [])
        ),
        "joint_posture_prior": {
            "enabled": exported_posture_prior is not None,
            "representation": (
                exported_posture_prior["representation"]
                if exported_posture_prior is not None
                else None
            ),
            "phase_entry_base_full_dof": (
                posture_prior_base.tolist() if posture_prior_base is not None else None
            ),
            "target_full_dof": (
                posture_prior_target.tolist() if posture_prior_target is not None else None
            ),
            "soft_constraint_only": True,
            "physical_state_write_used": False,
        },
        "compensation_posture_preservation": {
            "enabled": compensation_posture_base is not None,
            "base_source": (
                "immutable_uncompensated_phase_terminal_reference"
                if compensation_posture_base is not None
                else None
            ),
            "current_phase_corrected_keypoints": [
                str(event.get("keypoint"))
                for event in current_phase_corrections
            ],
            "joint_regularization": float(
                project["solver"]["joint_regularization"]
            ),
            "lower_body_regularization": float(
                project["solver"]["lower_body_regularization"]
            ),
            "root_position_regularization": float(
                project["solver"]["root_position_regularization"]
            ),
            "root_rotation_regularization": float(
                project["solver"]["root_rotation_regularization"]
            ),
            "root_pose_base": (
                {
                    "position": compensation_root_base["position"].tolist(),
                    "quaternion_wxyz": compensation_root_base[
                        "quaternion_wxyz"
                    ].tolist(),
                }
                if compensation_root_base is not None
                else None
            ),
            "foot_position_weight": float(
                project["solver"].get("foot_position_weight", 40.0)
            ),
            "foot_tilt_weight": float(
                project["solver"].get("foot_tilt_weight", 8.0)
            ),
            "stability_gate": copy.deepcopy(
                dense_solution.get("posture_stability")
            ),
            "direct_joint_offset_used": False,
            "physical_state_write_used": False,
        },
        "foot_ground_validation": foot_ground_validation,
        "root_position_regularization": float(
            project["solver"]["root_position_regularization"]
        ),
        "functional_pregrasp": functional_pregrasp,
        "ik_record": record,
        "ik_solution_fingerprint": spatial_plan_fingerprint(project),
        "append": append_summary,
        "performance": {
            "wall_planning_time_s": float(time.perf_counter() - planning_started),
            "endpoint_ik_s": float(endpoint_solve_s),
            "functional_pregrasp_ik_s": float(pregrasp_solve_s),
            "dense_50hz_ik_s": float(dense_solve_s),
            "motion_write_s": float(motion_write_s),
            "foot_ground_validation_s": float(validation_s),
            "dense_ik_frame_count": int(
                len(dense_solution["solved_full_dof"])
            ),
            "dense_ik_max_nfev_per_frame": int(
                dense_project["solver"]["max_nfev"]
            ),
            "dense_ik_total_nfev": int(
                sum(
                    int(item.get("least_squares_nfev", 0))
                    for item in dense_solution["records"]
                )
            ),
            "dense_ik_mean_nfev": float(
                np.mean(
                    [
                        int(item.get("least_squares_nfev", 0))
                        for item in dense_solution["records"]
                    ]
                )
            ),
            "dense_ik_max_observed_nfev": int(
                max(
                    int(item.get("least_squares_nfev", 0))
                    for item in dense_solution["records"]
                )
            ),
            "dense_ik_total_residual_evaluations": int(
                sum(
                    int(item.get("residual_evaluation_count", 0))
                    for item in dense_solution["records"]
                )
            ),
            "dense_ik_mean_residual_evaluations": float(
                np.mean(
                    [
                        int(item.get("residual_evaluation_count", 0))
                        for item in dense_solution["records"]
                    ]
                )
            ),
            "ik_backend": "scipy_cpu:warp_cuda_batched_jacobian" if gpu_batches else (
                "scipy_least_squares_cpu:"
                + str(dense_project["solver"]["jacobian_mode"])
            ),
            "gpu_jacobian_batch_count": gpu_batches,
        },
        "reference_switch_contract": {
            "passed": True,
            "quality_passed": bool(
                seam_validation.get("quality_passed", True)
                and foot_ground_validation.get("passed") is True
            ),
            "quality_gate_mode": (
                "diagnostic_only"
                if reference_quality_gates_diagnostics_only
                else "fail_closed"
            ),
            "source": "current_tracked_reference_endpoint",
            "transition": "dense_50hz_cartesian_quintic_slerp_ik",
            "root_quaternion_transition": "slerp_with_quintic_time_parameter",
            "applies_to_runtime_compensation_replans": True,
            "seam_validation": seam_validation,
        },
        "physical_state_modified": False,
    }
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
