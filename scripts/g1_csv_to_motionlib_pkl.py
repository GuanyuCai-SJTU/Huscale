#!/usr/bin/env python3
"""Convert Kimodo direct G1 MuJoCo qpos CSV to a motionlib-compatible pkl."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.spatial.transform import Rotation as sRot


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.retarget_npz_to_motionlib_pkl import (  # noqa: E402
    load_contact_mask,
    load_scene_root_xy_offset,
    parse_motion_mjcf,
)


G1_29DOF_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)

G1_29DOF_DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

G1_23DOF_BODY_NAMES = tuple(
    name
    for name in G1_29DOF_BODY_NAMES
    if name
    not in {
        "left_wrist_roll_link",
        "left_wrist_pitch_link",
        "left_wrist_yaw_link",
        "right_wrist_roll_link",
        "right_wrist_pitch_link",
        "right_wrist_yaw_link",
    }
)

G1_23DOF_DOF_NAMES = tuple(
    name
    for name in G1_29DOF_DOF_NAMES
    if name
    not in {
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    }
)

G1_BASE_EXTEND_BODY_NAMES = (
    "head_link",
    "left_toeend",
    "right_toeend",
)

G1_TERMINAL_GRIPPER_CENTER_ALIGN_MAX_XY_M = 0.25
G1_TERMINAL_GRIPPER_CENTER_ALIGN_MIN_XY_M = 1.0e-4


def validate_g1_layout(body_names: list[str], motor_names: list[str]) -> None:
    known_body_names = set(G1_29DOF_BODY_NAMES)
    unknown_bodies = [name for name in body_names if name not in known_body_names]
    if unknown_bodies:
        raise ValueError(
            "MJCF body order does not match a supported G1 layout. "
            f"Unknown bodies: {unknown_bodies}"
        )
    known_motor_names = set(G1_29DOF_DOF_NAMES)
    unknown_motors = [name for name in motor_names if name not in known_motor_names]
    if unknown_motors:
        raise ValueError(
            "MJCF motor order does not match a supported G1 layout. "
            f"Unknown motors: {unknown_motors}"
        )


def load_g1_qpos_csv(csv_path: Path) -> tuple[np.ndarray, tuple[str, ...]]:
    qpos = np.loadtxt(csv_path, delimiter=",")
    qpos = np.atleast_2d(np.asarray(qpos, dtype=np.float32))
    if qpos.ndim != 2:
        raise ValueError(f"Expected qpos CSV with shape (T, 30) or (T, 36), got {qpos.shape}")
    if qpos.shape[1] == 36:
        return qpos, G1_29DOF_DOF_NAMES
    if qpos.shape[1] == 30:
        return qpos, G1_23DOF_DOF_NAMES
    raise ValueError(f"Expected qpos CSV with shape (T, 30) or (T, 36), got {qpos.shape}")


def validate_g1_qpos_against_mjcf(
    qpos: np.ndarray,
    source_motor_names: tuple[str, ...],
    mjcf_path: Path,
    *,
    tolerance_rad: float = 0.10,
) -> None:
    """Reject malformed direct-G1 generations before they reach a rollout.

    Kimodo emits MuJoCo qpos directly.  Checking those hinge values against the
    same MJCF used by motionlib catches wrong/corrupt model outputs (for example
    an ankle-roll near pi) without modifying or clipping a valid motion.
    """
    if not np.isfinite(qpos).all():
        raise ValueError("Kimodo G1 qpos contains NaN or infinity")

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    violations: list[str] = []
    source_dof = qpos[:, 7:]
    for column, joint_name in enumerate(source_motor_names):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0 or not bool(model.jnt_limited[joint_id]):
            continue
        lower, upper = (float(value) for value in model.jnt_range[joint_id])
        values = source_dof[:, column]
        bad = np.flatnonzero((values < lower - tolerance_rad) | (values > upper + tolerance_rad))
        if bad.size:
            frame = int(bad[0])
            violations.append(
                f"{joint_name}@frame{frame}={float(values[frame]):.4f} "
                f"outside [{lower:.4f}, {upper:.4f}]"
            )
    if violations:
        preview = "; ".join(violations[:8])
        raise ValueError(
            "Rejected malformed Kimodo G1 motion before rollout: "
            f"{preview} (violating joints={len(violations)})"
        )


def project_g1_qpos_to_mjcf_limits(
    qpos: np.ndarray,
    source_motor_names: tuple[str, ...],
    mjcf_path: Path,
) -> list[dict[str, object]]:
    """Project generated hinge references into the exact runtime MJCF limits.

    This is a reference-safety projection, not an IK solve: root translation,
    root orientation, routing, and every in-range joint sample stay untouched.
    """
    if not np.isfinite(qpos).all():
        raise ValueError("Kimodo G1 qpos contains NaN or infinity")

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    source_dof = qpos[:, 7:]
    projections: list[dict[str, object]] = []
    for column, joint_name in enumerate(source_motor_names):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0 or not bool(model.jnt_limited[joint_id]):
            continue
        lower, upper = (float(value) for value in model.jnt_range[joint_id])
        values = source_dof[:, column]
        clipped = np.clip(values, lower, upper)
        changed = np.flatnonzero(clipped != values)
        if not changed.size:
            continue
        before = values[changed].copy()
        values[:] = clipped
        projections.append(
            {
                "joint": joint_name,
                "frames": int(changed.size),
                "first_frame": int(changed[0]),
                "minimum_before_rad": float(np.min(before)),
                "maximum_before_rad": float(np.max(before)),
                "lower_rad": lower,
                "upper_rad": upper,
            }
        )
    return projections


def project_motionlib_pkl_to_mjcf_limits(
    motion_path: Path,
    mjcf_path: Path,
    *,
    motion_key: str = "constrained_motion",
) -> list[dict[str, object]]:
    """Project an already-converted motion reference to exact hinge limits."""
    motion_path = motion_path.resolve()
    payload = joblib.load(motion_path)
    motion = payload[motion_key]
    body_names, body_to_joint, joint_axes, motor_names = parse_motion_mjcf(mjcf_path)

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    projections: list[dict[str, object]] = []
    dof = np.asarray(motion["dof"])
    pose_aa = np.asarray(motion["pose_aa"])
    joint_to_body_index = {
        joint_name: body_index
        for body_index, body_name in enumerate(body_names)
        if (joint_name := body_to_joint.get(body_name)) is not None
    }

    def _clip_column(values: np.ndarray, joint_name: str) -> None:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0 or not bool(model.jnt_limited[joint_id]):
            return
        lower, upper = (float(value) for value in model.jnt_range[joint_id])
        clipped = np.clip(values, lower, upper)
        changed = np.flatnonzero(clipped != values)
        if not changed.size:
            return
        before = values[changed].copy()
        values[:] = clipped
        projections.append(
            {
                "joint": joint_name,
                "frames": int(changed.size),
                "first_frame": int(changed[0]),
                "minimum_before_rad": float(np.min(before)),
                "maximum_before_rad": float(np.max(before)),
                "lower_rad": lower,
                "upper_rad": upper,
            }
        )

    for column, joint_name in enumerate(motor_names):
        _clip_column(dof[:, column], joint_name)
        body_index = joint_to_body_index.get(joint_name)
        axis = joint_axes.get(joint_name)
        if body_index is not None and axis is not None:
            pose_aa[:, body_index, :] = dof[:, column, None] * axis[None, :]

    extra_dof = np.asarray(motion.get("extra_dof", np.zeros((len(dof), 0))))
    extra_names = tuple(str(name) for name in motion.get("extra_dof_names", ()))
    for column, joint_name in enumerate(extra_names):
        _clip_column(extra_dof[:, column], joint_name)

    if projections:
        joblib.dump(payload, motion_path)
    return projections


def resolve_g1_extend_body_names(body_names: list[str]) -> tuple[str, ...]:
    extend_body_names: list[str] = []
    body_set = set(body_names)
    if "left_wrist_yaw_link" not in body_set:
        extend_body_names.append("left_hand_link")
    if "right_wrist_yaw_link" not in body_set:
        extend_body_names.append("right_hand_link")
    extend_body_names.extend(G1_BASE_EXTEND_BODY_NAMES)
    return tuple(extend_body_names)


def _as_bool_env(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _as_float_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return float(default)
    try:
        return float(value)
    except ValueError:
        return float(default)


def _smoothstep(alpha: np.ndarray) -> np.ndarray:
    alpha = np.clip(alpha.astype(np.float64, copy=False), 0.0, 1.0)
    return alpha * alpha * (3.0 - 2.0 * alpha)


def _unique_existing_paths(paths: list[Path]) -> list[Path]:
    output: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        key = str(resolved)
        if key in seen or not resolved.is_file():
            continue
        seen.add(key)
        output.append(resolved)
    return output


def _g1_runtime_gripper_xml_candidates(mjcf_path: Path) -> list[Path]:
    candidates: list[Path] = []
    env_xml = os.environ.get("G1_TERMINAL_GRIPPER_ALIGN_XML")
    if env_xml:
        candidates.append(Path(env_xml))
    candidates.extend(
        [
            REPO_ROOT / "logs/grasp_scene/g1_with_hand_scene_metadata.xml",
            REPO_ROOT / "humanoidverse/asset_zoo/robots/unitree_g1/xmls/g1_with_hand.xml",
            mjcf_path,
        ]
    )
    return _unique_existing_paths(candidates)


def _load_g1_runtime_model_with_site(mjcf_path: Path, site_name: str):
    import mujoco

    last_model = None
    last_path = None
    for candidate in _g1_runtime_gripper_xml_candidates(mjcf_path):
        try:
            model = mujoco.MjModel.from_xml_path(str(candidate))
        except Exception:
            continue
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id >= 0:
            return model, candidate, int(site_id)
        last_model = model
        last_path = candidate
    return last_model, last_path, -1


def _source_from_constraint_item(item: dict[str, Any]) -> dict[str, Any] | None:
    source = item.get("source")
    if not isinstance(source, dict) or not bool(source.get("manual_route")):
        return None
    return source


def _int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    out: list[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def _hand_side_from_terminal_record(record: dict[str, Any], default: str = "right") -> str:
    for key in ("hand_side", "hand_name", "manual_route_terminal_hand"):
        value = str(record.get(key, "") or "").strip().lower()
        if "left" in value:
            return "left"
        if "right" in value:
            return "right"
    return default


def _terminal_record_is_g1_gripper_center(record: dict[str, Any]) -> bool:
    kind = str(record.get("ik_position_target_kind", "") or "").strip().lower()
    if kind == "g1_gripper_center":
        return True
    target_frame = str(record.get("target_frame", "") or "").strip().lower()
    if target_frame.startswith("g1_"):
        return True
    return "g1_gripper_center_offset_kimodo" in record


def _load_terminal_gripper_center_alignment_targets(constraints_path: Path | None) -> list[dict[str, Any]]:
    if constraints_path is None:
        return []
    constraints_path = constraints_path.resolve()
    if not constraints_path.is_file():
        return []
    try:
        constraints = json.loads(constraints_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(constraints, list):
        return []

    targets: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, ...], tuple[float, float, float]]] = set()
    for item in constraints:
        if not isinstance(item, dict):
            continue
        source = _source_from_constraint_item(item)
        if source is None:
            continue
        candidate_records: list[dict[str, Any]] = [source]
        for key in ("manual_route_terminal_ik", "manual_route_terminal_constraint"):
            nested = source.get(key)
            if isinstance(nested, dict):
                candidate_records.insert(0, nested)
        for record in candidate_records:
            if not _terminal_record_is_g1_gripper_center(record):
                continue
            target_raw = (
                record.get("grasp_center_position_scene")
                or record.get("raw_grasp_center_position_scene")
                or record.get("target_position_scene")
            )
            if target_raw is None:
                continue
            frames = (
                _int_list(record.get("frame_indices"))
                or _int_list(source.get("manual_route_terminal_fullbody_constraint_frames"))
                or _int_list(source.get("manual_route_terminal_constraint_frames"))
                or _int_list(item.get("frame_indices"))
            )
            if not frames:
                continue
            try:
                target_position = np.asarray(target_raw, dtype=np.float64).reshape(3)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(target_position).all():
                continue
            side = _hand_side_from_terminal_record(record, default="right")
            frames = sorted(set(int(frame) for frame in frames if int(frame) >= 0))
            key = (side, tuple(frames), tuple(round(float(v), 6) for v in target_position))
            if key in seen:
                continue
            seen.add(key)
            targets.append(
                {
                    "hand_side": side,
                    "frames": frames,
                    "target_position": target_position,
                    "constraints_path": str(constraints_path),
                }
            )
            break
    return targets


def _runtime_gripper_center_position(
    *,
    model: Any,
    data: Any,
    site_id: int,
    frame: int,
    root_trans: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof: np.ndarray,
    motor_names: list[str],
    qpos_addr_by_joint: dict[str, int],
) -> np.ndarray:
    import mujoco

    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    if model.nq < 7:
        raise ValueError("G1 runtime model does not expose a free root qpos")
    data.qpos[:3] = root_trans[frame]
    quat_xyzw = np.asarray(root_rot_xyzw[frame], dtype=np.float64).reshape(4)
    data.qpos[3:7] = [
        float(quat_xyzw[3]),
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
    ]
    for col, joint_name in enumerate(motor_names):
        addr = qpos_addr_by_joint.get(joint_name)
        if addr is not None:
            data.qpos[addr] = float(dof[frame, col])
    mujoco.mj_forward(model, data)
    return np.asarray(data.site_xpos[site_id], dtype=np.float64).copy()


def apply_terminal_gripper_center_xy_alignment(
    *,
    root_trans: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof: np.ndarray,
    motor_names: list[str],
    terminal_constraints: Path | None,
    mjcf_path: Path,
    max_xy_shift_m: float = G1_TERMINAL_GRIPPER_CENTER_ALIGN_MAX_XY_M,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Align terminal direct-G1 motionlib refs to the runtime gripper-center site.

    The direct Kimodo preview constrains the G1 skeleton hand frame, while the
    runtime controller closes the articulated hand around ``right_gripper_center``.
    This pass keeps the generated joint motion intact and only blends a small
    scene-space XY root translation over the terminal reach window.
    """

    targets = _load_terminal_gripper_center_alignment_targets(terminal_constraints)
    if not targets or root_trans.size == 0:
        return []

    import mujoco

    summaries: list[dict[str, Any]] = []
    num_frames = int(root_trans.shape[0])
    max_xy_shift_m = max(0.0, float(max_xy_shift_m))
    for target in targets:
        side = str(target.get("hand_side", "right") or "right").strip().lower()
        if side not in {"left", "right"}:
            side = "right"
        site_name = f"{side}_gripper_center"
        model, model_path, site_id = _load_g1_runtime_model_with_site(mjcf_path, site_name)
        if model is None or site_id < 0:
            if verbose:
                print(f"[g1-motionlib] terminal gripper-center XY alignment skipped; site {site_name!r} not found")
            continue
        data = mujoco.MjData(model)
        qpos_addr_by_joint: dict[str, int] = {}
        for joint_name in motor_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id >= 0:
                qpos_addr_by_joint[joint_name] = int(model.jnt_qposadr[joint_id])
        if not qpos_addr_by_joint:
            if verbose:
                print("[g1-motionlib] terminal gripper-center XY alignment skipped; no policy joints in runtime XML")
            continue

        source_frames = sorted(set(int(frame) for frame in target.get("frames", []) if int(frame) >= 0))
        if not source_frames:
            continue
        max_source_frame = max(source_frames)
        frame_scale = 1.0
        if max_source_frame >= num_frames and max_source_frame > 0 and num_frames > 1:
            frame_scale = float(num_frames - 1) / float(max_source_frame)
        frames = [
            int(np.clip(round(float(frame) * frame_scale), 0, num_frames - 1))
            for frame in source_frames
        ]
        frames = sorted(set(frame for frame in frames if 0 <= frame < num_frames))
        if not frames:
            continue
        final_frame = int(frames[-1])
        before_pos = _runtime_gripper_center_position(
            model=model,
            data=data,
            site_id=site_id,
            frame=final_frame,
            root_trans=root_trans,
            root_rot_xyzw=root_rot_xyzw,
            dof=dof,
            motor_names=motor_names,
            qpos_addr_by_joint=qpos_addr_by_joint,
        )
        target_pos = np.asarray(target["target_position"], dtype=np.float64).reshape(3)
        raw_delta_xy = target_pos[:2] - before_pos[:2]
        raw_delta_norm = float(np.linalg.norm(raw_delta_xy))
        if raw_delta_norm < G1_TERMINAL_GRIPPER_CENTER_ALIGN_MIN_XY_M or max_xy_shift_m <= 0.0:
            applied_delta_xy = np.zeros(2, dtype=np.float64)
        elif raw_delta_norm > max_xy_shift_m:
            applied_delta_xy = raw_delta_xy * (max_xy_shift_m / raw_delta_norm)
        else:
            applied_delta_xy = raw_delta_xy

        ramp_start = int(frames[0])
        ramp_end = final_frame
        if ramp_end <= ramp_start:
            ramp_start = max(0, final_frame - 1)
        if float(np.linalg.norm(applied_delta_xy)) > 0.0:
            apply_frames = np.arange(ramp_start, num_frames, dtype=np.int64)
            denom = max(1.0, float(final_frame - ramp_start))
            alpha = _smoothstep((apply_frames.astype(np.float64) - float(ramp_start)) / denom)
            root_trans[apply_frames, :2] += alpha[:, None].astype(root_trans.dtype, copy=False) * applied_delta_xy[
                None, :
            ].astype(root_trans.dtype, copy=False)

        after_pos = _runtime_gripper_center_position(
            model=model,
            data=data,
            site_id=site_id,
            frame=final_frame,
            root_trans=root_trans,
            root_rot_xyzw=root_rot_xyzw,
            dof=dof,
            motor_names=motor_names,
            qpos_addr_by_joint=qpos_addr_by_joint,
        )
        summary = {
            "hand_side": side,
            "site_name": site_name,
            "runtime_xml": str(model_path) if model_path is not None else "",
            "source_frames": [int(frame) for frame in source_frames],
            "frames": [int(frame) for frame in frames],
            "frame_scale": float(frame_scale),
            "ramp_start_frame": int(ramp_start),
            "final_frame": int(final_frame),
            "target_position": [float(v) for v in target_pos],
            "before_position": [float(v) for v in before_pos],
            "after_position": [float(v) for v in after_pos],
            "raw_delta_xy_m": [float(v) for v in raw_delta_xy],
            "applied_delta_xy_m": [float(v) for v in applied_delta_xy],
            "before_xy_error_m": raw_delta_norm,
            "after_xy_error_m": float(np.linalg.norm(target_pos[:2] - after_pos[:2])),
            "after_xyz_error_m": float(np.linalg.norm(target_pos - after_pos)),
        }
        summaries.append(summary)
        if verbose:
            print(
                "[g1-motionlib] terminal gripper-center XY alignment "
                f"side={side}, frames={frames[0]}-{frames[-1]}, "
                f"xml={Path(str(model_path)).name if model_path is not None else 'unknown'}, "
                f"xy_error {raw_delta_norm:.4f}m -> {summary['after_xy_error_m']:.4f}m, "
                f"applied_delta_xy={summary['applied_delta_xy_m']}",
                flush=True,
            )
    return summaries


def map_source_dof_to_target(
    source_dof: np.ndarray,
    source_motor_names: tuple[str, ...],
    target_motor_names: list[str],
) -> np.ndarray:
    if source_dof.ndim != 2 or source_dof.shape[1] != len(source_motor_names):
        raise ValueError(
            f"Source dof shape {source_dof.shape} does not match {len(source_motor_names)} source motors"
        )
    source_index = {name: idx for idx, name in enumerate(source_motor_names)}
    target_dof = np.zeros((source_dof.shape[0], len(target_motor_names)), dtype=np.float32)
    missing: list[str] = []
    for target_index, motor_name in enumerate(target_motor_names):
        source_idx = source_index.get(motor_name)
        if source_idx is None:
            if "wrist" in motor_name:
                continue
            missing.append(motor_name)
            continue
        target_dof[:, target_index] = source_dof[:, source_idx]
    if missing:
        raise ValueError(
            "Target G1 MJCF contains motors that are not present in the Kimodo qpos source: "
            f"{missing}"
        )
    return target_dof


def append_g1_extend_pose_aa(pose_aa: np.ndarray, extend_body_names: tuple[str, ...]) -> np.ndarray:
    if pose_aa.ndim != 3 or pose_aa.shape[-1] != 3:
        raise ValueError(f"Expected pose_aa shape (T, J, 3), got {pose_aa.shape}")
    extend_pose = np.zeros((pose_aa.shape[0], len(extend_body_names), 3), dtype=pose_aa.dtype)
    return np.concatenate([pose_aa, extend_pose], axis=1)


def build_g1_pose_aa(
    dof_in_motor_order: np.ndarray,
    body_names: list[str],
    body_to_joint: dict[str, str],
    joint_axes: dict[str, np.ndarray],
    motor_names: list[str],
    root_rot_xyzw: np.ndarray,
    extend_body_names: tuple[str, ...],
) -> np.ndarray:
    num_frames = dof_in_motor_order.shape[0]
    pose_aa = np.zeros((num_frames, len(body_names), 3), dtype=np.float32)
    pose_aa[:, 0, :] = sRot.from_quat(root_rot_xyzw).as_rotvec().astype(np.float32)

    motor_index = {name: idx for idx, name in enumerate(motor_names)}
    for body_idx, body_name in enumerate(body_names[1:], start=1):
        joint_name = body_to_joint.get(body_name)
        if not joint_name:
            continue
        axis = joint_axes.get(joint_name)
        if axis is None or joint_name not in motor_index:
            continue
        pose_aa[:, body_idx, :] = dof_in_motor_order[:, motor_index[joint_name], None] * axis[None, :]

    return append_g1_extend_pose_aa(pose_aa, extend_body_names)


def convert_g1_csv_to_motionlib_pkl(
    csv_path: Path,
    *,
    mjcf_path: Path,
    contact_source: Path | None,
    scene_metadata: Path | None,
    motion_key: str,
    output_path: Path,
    terminal_constraints: Path | None = None,
    terminal_gripper_center_align: bool | None = None,
    terminal_gripper_center_align_max_xy_m: float | None = None,
    fps: int = 30,
    verbose: bool = True,
) -> Path:
    csv_path = csv_path.resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"G1 CSV not found: {csv_path}")
    mjcf_path = mjcf_path.resolve()
    if not mjcf_path.exists():
        raise FileNotFoundError(f"MJCF not found: {mjcf_path}")
    output_path = output_path.resolve()

    qpos, source_motor_names = load_g1_qpos_csv(csv_path)
    if _as_bool_env("G1_PROJECT_GENERATED_QPOS_TO_MJCF_LIMITS", False):
        projections = project_g1_qpos_to_mjcf_limits(qpos, source_motor_names, mjcf_path)
        if projections:
            print(
                "[g1-convert] projected generated reference into exact MJCF "
                f"joint limits: {projections}",
                flush=True,
            )
    validate_g1_qpos_against_mjcf(qpos, source_motor_names, mjcf_path)
    num_frames = qpos.shape[0]
    root_trans = qpos[:, :3].astype(np.float32)
    root_rot = qpos[:, 3:7][:, [1, 2, 3, 0]].astype(np.float32)
    root_rot = sRot.from_quat(root_rot).as_quat().astype(np.float32)
    source_dof = qpos[:, 7:].astype(np.float32)

    scene_root_xy_offset = load_scene_root_xy_offset(
        scene_metadata.resolve() if scene_metadata else None,
        terminal_constraints.resolve() if terminal_constraints else None,
    )
    root_trans[:, :2] += scene_root_xy_offset[None, :]

    body_names, body_to_joint, joint_axes, motor_names = parse_motion_mjcf(mjcf_path)
    validate_g1_layout(body_names, motor_names)
    dof = map_source_dof_to_target(source_dof, source_motor_names, motor_names)
    source_motor_index = {name: idx for idx, name in enumerate(source_motor_names)}
    extra_dof_names = [name for name in source_motor_names if name not in set(motor_names)]
    extra_dof = (
        source_dof[:, [source_motor_index[name] for name in extra_dof_names]].astype(np.float32)
        if extra_dof_names
        else np.zeros((num_frames, 0), dtype=np.float32)
    )
    extend_body_names = resolve_g1_extend_body_names(body_names)
    pose_aa = build_g1_pose_aa(
        dof,
        body_names,
        body_to_joint,
        joint_axes,
        motor_names,
        root_rot,
        extend_body_names,
    )

    if contact_source:
        contact_mask = load_contact_mask(contact_source.resolve(), num_frames)
    else:
        contact_mask = np.ones((num_frames, 2), dtype=np.float64)

    alignment_summaries: list[dict[str, Any]] = []
    if terminal_gripper_center_align is None:
        # The authored/exported motion is the contract.  Runtime-site FK/root
        # alignment is an optional diagnostic tool only; never modify a normal
        # VLA reference unless the caller explicitly opts in.
        terminal_gripper_center_align = _as_bool_env("G1_TERMINAL_GRIPPER_CENTER_ALIGN", False)
    if terminal_gripper_center_align_max_xy_m is None:
        terminal_gripper_center_align_max_xy_m = _as_float_env(
            "G1_TERMINAL_GRIPPER_CENTER_ALIGN_MAX_XY_M",
            G1_TERMINAL_GRIPPER_CENTER_ALIGN_MAX_XY_M,
        )
    if terminal_gripper_center_align:
        alignment_summaries = apply_terminal_gripper_center_xy_alignment(
            root_trans=root_trans,
            root_rot_xyzw=root_rot,
            dof=dof,
            motor_names=motor_names,
            terminal_constraints=terminal_constraints.resolve() if terminal_constraints else None,
            mjcf_path=mjcf_path,
            max_xy_shift_m=float(terminal_gripper_center_align_max_xy_m),
            verbose=verbose,
        )

    motion = {
        "pose_aa": pose_aa.astype(np.float32),
        "root_trans_offset": root_trans.astype(np.float32),
        "root_rot": root_rot.astype(np.float32),
        "dof": dof.astype(np.float32),
        "fps": int(fps),
        "contact_mask": contact_mask.astype(np.float64),
    }
    # A 23-DoF tracking policy omits the six physical wrist actuators, but the
    # runtime controls those actuators with a separate PID.  Preserve their
    # original Kimodo/MuJoCo references instead of silently discarding them in
    # the 29 -> 23 DoF conversion.
    if extra_dof_names:
        motion["extra_dof_names"] = extra_dof_names
        motion["extra_dof"] = extra_dof
    if alignment_summaries:
        motion["g1_terminal_gripper_center_xy_alignment"] = alignment_summaries

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({motion_key: motion}, output_path, compress=3)

    if verbose:
        print(f"Saved motionlib pkl: {output_path}")
        print(f"  motion_key       : {motion_key}")
        print(f"  fps              : {fps}")
        print(f"  frames           : {num_frames}")
        print(f"  pose_aa          : {pose_aa.shape}")
        print(f"  dof              : {dof.shape}")
        print(f"  root_trans_offset: {root_trans.shape}")
        print(f"  scene_root_xy_offset: {scene_root_xy_offset.tolist()}")
        print(f"  root_rot         : {root_rot.shape}")
        print(f"  contact_mask     : {contact_mask.shape}")
        print(f"  source_motor_count: {len(source_motor_names)}")
        print(f"  body_count       : {pose_aa.shape[1]} ({len(body_names)} real + {len(extend_body_names)} extend)")
        print(f"  extend_bodies    : {list(extend_body_names)}")
        print(f"  motor_count      : {len(motor_names)}")
        if extra_dof_names:
            print(f"  extra_dof        : {extra_dof.shape} names={extra_dof_names}")
        if alignment_summaries:
            print(f"  g1_terminal_gripper_center_xy_alignment: {len(alignment_summaries)} target(s)")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert G1 qpos CSV to motionlib-compatible pkl")
    parser.add_argument("csv", help="Path to Kimodo-generated G1 MuJoCo qpos CSV")
    parser.add_argument(
        "--mjcf",
        default="humanoidverse/data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml",
        help="Robot MJCF used by motionlib",
    )
    parser.add_argument("--contact_source", default=None, help="Optional Kimodo .npz or compatible raw .pkl for foot contacts")
    parser.add_argument(
        "--scene-metadata",
        default=None,
        help="Optional scene_metadata.json; robot root xy is added back to the local Kimodo root positions",
    )
    parser.add_argument("--motion_key", default="constrained_motion", help="Outer dict key in the saved pkl")
    parser.add_argument("--fps", type=int, default=30, help="Source FPS of the qpos CSV")
    parser.add_argument(
        "--terminal-constraints",
        default=None,
        help="Optional generated constraints JSON used to align terminal G1 gripper-center XY position",
    )
    parser.add_argument(
        "--terminal-gripper-center-align",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly opt in/out of terminal G1 runtime-site XY root alignment (default: off)",
    )
    parser.add_argument(
        "--terminal-gripper-center-align-max-xy-m",
        type=float,
        default=None,
        help="Maximum XY root correction for terminal G1 gripper-center alignment",
    )
    parser.add_argument("-o", "--output", default=None, help="Output pkl path")
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    out_path = Path(args.output).resolve() if args.output else csv_path.with_suffix(".pkl")
    convert_g1_csv_to_motionlib_pkl(
        csv_path,
        mjcf_path=Path(args.mjcf).resolve(),
        contact_source=Path(args.contact_source).resolve() if args.contact_source else None,
        scene_metadata=Path(args.scene_metadata).resolve() if args.scene_metadata else None,
        terminal_constraints=Path(args.terminal_constraints).resolve() if args.terminal_constraints else None,
        terminal_gripper_center_align=args.terminal_gripper_center_align,
        terminal_gripper_center_align_max_xy_m=args.terminal_gripper_center_align_max_xy_m,
        motion_key=args.motion_key,
        output_path=out_path,
        fps=int(args.fps),
    )


if __name__ == "__main__":
    main()
