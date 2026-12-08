"""Reusable offline post-processing for tracked G1 motion references."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np


G1_CARRY_UPPER_BODY_JOINTS = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)
G1_LOWER_BODY_JOINTS = (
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
)


def _slerp_quaternion_pairs_xyzw(
    source: np.ndarray,
    target: np.ndarray,
    amount: np.ndarray,
) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    amount = np.asarray(amount, dtype=np.float64).reshape(-1)
    if source.shape != target.shape or source.shape != (len(amount), 4):
        raise ValueError("quaternion pair arrays must have shape [T,4]")
    source = source / np.linalg.norm(source, axis=1, keepdims=True)
    target = target / np.linalg.norm(target, axis=1, keepdims=True)
    dot = np.sum(source * target, axis=1)
    flip = dot < 0.0
    target = target.copy()
    target[flip] *= -1.0
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    result = np.empty_like(source)
    linear = sin_theta < 1.0e-7
    if np.any(linear):
        a = amount[linear, None]
        result[linear] = (1.0 - a) * source[linear] + a * target[linear]
    curved = ~linear
    if np.any(curved):
        a = amount[curved]
        denom = sin_theta[curved]
        result[curved] = (
            np.sin((1.0 - a) * theta[curved])[:, None]
            / denom[:, None]
            * source[curved]
            + np.sin(a * theta[curved])[:, None]
            / denom[:, None]
            * target[curved]
        )
    return result / np.linalg.norm(result, axis=1, keepdims=True)


def interpolate_motion_start_from_reference(
    motion_path: str | Path,
    source_motion_path: str | Path,
    *,
    motion_mjcf_path: str | Path,
    output_path: str | Path | None = None,
    source_frame: int = -1,
    blend_frames: int = 50,
) -> dict[str, Any]:
    """Quintic+slerp seam from one tracked reference into the next motion.

    The source is a reference frame, never measured simulator joints. All
    root, policy and extra DoFs share one time parameter. The target motion's
    terminal route is unchanged after the blend prefix.
    """

    target_path = Path(motion_path).expanduser().resolve()
    source_path = Path(source_motion_path).expanduser().resolve()
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else target_path
    )
    target_bundle = joblib.load(target_path)
    target_key, target = _single_motion(target_bundle, "constrained_motion")
    source_bundle = joblib.load(source_path)
    _, source = _single_motion(source_bundle, "constrained_motion")

    target_dof = np.asarray(target["dof"], dtype=np.float64)
    source_dof = np.asarray(source["dof"], dtype=np.float64)
    target_extra = np.asarray(
        target.get("extra_dof", np.empty((len(target_dof), 0))), dtype=np.float64
    )
    source_extra = np.asarray(
        source.get("extra_dof", np.empty((len(source_dof), 0))), dtype=np.float64
    )
    target_root = np.asarray(target["root_trans_offset"], dtype=np.float64)
    source_root = np.asarray(source["root_trans_offset"], dtype=np.float64)
    target_quat = np.asarray(target["root_rot"], dtype=np.float64)
    source_quat = np.asarray(source["root_rot"], dtype=np.float64)
    if target_dof.ndim != 2 or source_dof.ndim != 2:
        raise ValueError("source and target policy DoFs must be two-dimensional")
    if target_dof.shape[1] != source_dof.shape[1]:
        raise ValueError("source and target policy DoF layouts differ")
    if target_extra.shape[1] != source_extra.shape[1]:
        raise ValueError("source and target extra DoF layouts differ")
    if [str(v) for v in target.get("extra_dof_names", [])] != [
        str(v) for v in source.get("extra_dof_names", [])
    ]:
        raise ValueError("source and target extra DoF names differ")

    resolved_source = int(source_frame)
    if resolved_source < 0:
        resolved_source += len(source_dof)
    if not 0 <= resolved_source < len(source_dof):
        raise IndexError("source seam frame is outside the source motion")
    count = min(max(2, int(blend_frames) + 1), len(target_dof))
    t = np.linspace(0.0, 1.0, count, dtype=np.float64)
    alpha = t**3 * (t * (t * 6.0 - 15.0) + 10.0)
    retain_source = 1.0 - alpha

    blended_dof = target_dof.copy()
    blended_dof[:count] = (
        retain_source[:, None] * source_dof[resolved_source][None, :]
        + alpha[:, None] * target_dof[:count]
    )
    blended_extra = target_extra.copy()
    if target_extra.shape[1]:
        blended_extra[:count] = (
            retain_source[:, None] * source_extra[resolved_source][None, :]
            + alpha[:, None] * target_extra[:count]
        )
    blended_root = target_root.copy()
    blended_root[:count] += retain_source[:, None] * (
        source_root[resolved_source] - target_root[0]
    )[None, :]
    source_quat_prefix = np.repeat(
        source_quat[resolved_source][None, :], count, axis=0
    )
    blended_quat = target_quat.copy()
    blended_quat[:count] = _slerp_quaternion_pairs_xyzw(
        source_quat_prefix, target_quat[:count], alpha
    )

    target["dof"] = blended_dof.astype(np.asarray(target["dof"]).dtype)
    target["root_trans_offset"] = blended_root.astype(
        np.asarray(target["root_trans_offset"]).dtype
    )
    target["root_rot"] = blended_quat.astype(np.asarray(target["root_rot"]).dtype)
    if target_extra.shape[1]:
        target["extra_dof"] = blended_extra.astype(
            np.asarray(target["extra_dof"]).dtype
        )
    from scripts.append_grasp_ik_motion_segment import (
        _build_pose_aa_from_root_and_dof,
    )

    target["pose_aa"] = _build_pose_aa_from_root_and_dof(
        root_rot_xyzw=np.asarray(target["root_rot"], dtype=np.float64),
        dof=np.asarray(target["dof"], dtype=np.float32),
        mjcf_path=Path(motion_mjcf_path),
    ).astype(np.asarray(target["pose_aa"]).dtype, copy=False)
    summary = {
        "enabled": True,
        "method": "current_reference_quintic_joint_root_and_quaternion_slerp",
        "source_motion": str(source_path),
        "source_frame": resolved_source,
        "target_motion": str(target_path),
        "output_motion": str(destination),
        "blend_frames": count - 1,
        "first_frame_matches_source_reference": True,
        "all_29dof_interpolated": True,
        "root_position_interpolated": True,
        "root_quaternion_slerped": True,
        "terminal_route_unchanged": True,
        "runtime_state_used": False,
    }
    target["g1_atomic_reference_start_seam"] = summary
    target_bundle[target_key] = target
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(target_bundle, destination, compress=3)
    return summary


def smooth_reference_interval_boundaries(
    reference: np.ndarray,
    *,
    start_frame: int,
    end_frame: int,
    column_indices: Sequence[int],
    blend_frames: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend an authored joint excursion continuously into its neighbours.

    ``start_frame:end_frame`` is an existing reference interval, not a newly
    generated correction.  Only its leading and trailing samples are tapered;
    the interior motion and every unselected column remain unchanged.  This is
    useful when concatenated motion clips contain a valid step or arm gesture
    whose first/last sample was cut away without its original blend.

    The function is deliberately offline-only: it transforms a reference
    array and has no access to simulator state, contacts, or control commands.
    """

    values = np.asarray(reference)
    if values.ndim != 2 or len(values) < 3:
        raise ValueError(f"reference must be a 2-D array with >=3 rows, got {values.shape}")
    start = int(start_frame)
    end = int(end_frame)
    if not 0 < start < end < len(values):
        raise IndexError(
            f"interval [{start}, {end}) must have neighbouring frames inside "
            f"a {len(values)}-frame reference"
        )
    columns = np.asarray([int(index) for index in column_indices], dtype=np.int64)
    if columns.ndim != 1 or len(columns) == 0:
        raise ValueError("column_indices must contain at least one column")
    if int(columns.min()) < 0 or int(columns.max()) >= values.shape[1]:
        raise IndexError(
            f"column indices {columns.tolist()} exceed reference width {values.shape[1]}"
        )

    output = values.copy()
    requested_blend = max(1, int(blend_frames))
    blend = min(requested_blend, (end - start) // 2)
    if blend < 1:
        raise ValueError(f"interval [{start}, {end}) is too short to blend")

    before_max_step = float(
        np.max(np.abs(np.diff(values[start - 1 : end + 1, columns], axis=0)))
    )
    alpha = np.linspace(0.0, 1.0, blend + 1, dtype=np.float64)[1:]
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    leading_original = values[start : start + blend, columns]
    leading_anchor = values[start - 1, columns]
    output[start : start + blend, columns] = (
        leading_anchor[None, :]
        + alpha[:, None] * (leading_original - leading_anchor[None, :])
    )

    trailing_original = values[end - blend : end, columns]
    trailing_anchor = values[end, columns]
    reverse_alpha = alpha[::-1]
    output[end - blend : end, columns] = (
        trailing_anchor[None, :]
        + reverse_alpha[:, None] * (trailing_original - trailing_anchor[None, :])
    )
    after_max_step = float(
        np.max(np.abs(np.diff(output[start - 1 : end + 1, columns], axis=0)))
    )
    summary = {
        "enabled": True,
        "method": "offline_reference_interval_boundary_smoothstep",
        "start_frame": start,
        "end_frame_exclusive": end,
        "blend_frames": blend,
        "column_indices": columns.tolist(),
        "maximum_adjacent_step_before_rad": before_max_step,
        "maximum_adjacent_step_after_rad": after_max_step,
        "simulation_state_modified": False,
        "runtime_compensation": False,
    }
    return output, summary


def _single_motion(bundle: dict[str, Any], preferred_key: str) -> tuple[str, dict[str, Any]]:
    if preferred_key in bundle:
        return preferred_key, bundle[preferred_key]
    if len(bundle) != 1:
        raise ValueError(
            f"motion bundle has no {preferred_key!r} and is ambiguous: {list(bundle)}"
        )
    key = next(iter(bundle))
    return key, bundle[key]


def add_planar_root_advance_to_reference(
    motion_path: str | Path,
    offset_xy: Sequence[float],
    *,
    output_path: str | Path | None = None,
    start_frame: int = 0,
    ramp_frames: int = 2,
) -> dict[str, Any]:
    """Smoothly add a world-XY advance to an authored motion reference.

    The first edited frame stays exactly continuous in root position; a cubic
    smoothstep reaches the requested offset over ``ramp_frames`` and the
    terminal hold retains it. This edits only reference data and never reads or
    writes simulator state or introduces a runtime controller.
    """

    source = Path(motion_path).expanduser().resolve()
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else source
    )
    offset = np.asarray(offset_xy, dtype=np.float64)
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError(f"offset_xy must be two finite values, got {offset_xy!r}")
    bundle = joblib.load(source)
    motion_key, motion = _single_motion(bundle, "constrained_motion")
    root = np.asarray(motion["root_trans_offset"], dtype=np.float32).copy()
    if root.ndim != 2 or root.shape[1] != 3 or len(root) < 2:
        raise ValueError(f"invalid root_trans_offset shape: {root.shape}")
    start = int(start_frame)
    if not 0 <= start < len(root):
        raise IndexError(f"start_frame {start} is outside {len(root)} frames")
    ramp = max(2, int(ramp_frames))
    stop = min(len(root), start + ramp)
    weights = np.zeros(len(root), dtype=np.float64)
    alpha = np.linspace(0.0, 1.0, stop - start, dtype=np.float64)
    weights[start:stop] = alpha * alpha * (3.0 - 2.0 * alpha)
    weights[stop:] = 1.0
    root[:, :2] += (weights[:, None] * offset[None, :]).astype(np.float32)
    motion["root_trans_offset"] = root
    summary = {
        "enabled": True,
        "method": "smooth_planar_root_reference_advance",
        "source_motion": str(source),
        "output_motion": str(destination),
        "frames": int(len(root)),
        "start_frame": start,
        "ramp_frames": int(stop - start),
        "offset_xy_m": offset.tolist(),
        "frame0_offset_xy_m": [0.0, 0.0],
        "terminal_offset_xy_m": offset.tolist(),
        "simulation_state_modified": False,
        "runtime_compensation": False,
    }
    motion["g1_planar_root_reference_advance"] = summary
    bundle[motion_key] = motion
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination, compress=3)
    return summary


def lock_g1_carry_upper_body_reference(
    motion_path: str | Path,
    source_motion_path: str | Path,
    *,
    motion_mjcf_path: str | Path,
    output_path: str | Path | None = None,
    source_frame: int = -1,
    policy_joint_names: Sequence[str] = G1_CARRY_UPPER_BODY_JOINTS,
    start_lower_body_blend_frames: int = 45,
) -> dict[str, Any]:
    """Keep route root/legs and reuse one proven physical carry upper body.

    This edits the reference file before execution.  It does not read live
    simulator state, apply forces, or add a runtime controller.
    """

    from scripts.append_grasp_ik_motion_segment import (
        _build_pose_aa_from_root_and_dof,
    )
    from scripts.retarget_npz_to_motionlib_pkl import parse_motion_mjcf

    route_path = Path(motion_path).expanduser().resolve()
    source_path = Path(source_motion_path).expanduser().resolve()
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else route_path
    )
    motion_mjcf = Path(motion_mjcf_path).expanduser().resolve()

    route_bundle = joblib.load(route_path)
    route_key, route = _single_motion(route_bundle, "constrained_motion")
    source_bundle = joblib.load(source_path)
    _, source = _single_motion(source_bundle, "constrained_motion")

    route_dof = np.asarray(route["dof"], dtype=np.float32).copy()
    source_dof = np.asarray(source["dof"], dtype=np.float32)
    resolved_source_frame = int(source_frame)
    if resolved_source_frame < 0:
        resolved_source_frame += int(source_dof.shape[0])
    if not 0 <= resolved_source_frame < int(source_dof.shape[0]):
        raise IndexError(
            f"source carry frame {source_frame} is outside {source_dof.shape[0]} frames"
        )

    _, _, _, policy_names = parse_motion_mjcf(motion_mjcf)
    policy_names = [str(name) for name in policy_names]
    if route_dof.shape[1] != len(policy_names) or source_dof.shape[1] != len(
        policy_names
    ):
        raise ValueError(
            "route/source policy layout does not match motion MJCF: "
            f"route={route_dof.shape}, source={source_dof.shape}, "
            f"names={len(policy_names)}"
        )
    policy_index = {name: index for index, name in enumerate(policy_names)}
    locked_policy_names = [str(name) for name in policy_joint_names]
    missing_policy = [name for name in locked_policy_names if name not in policy_index]
    if missing_policy:
        raise KeyError(f"carry upper-body joints missing from motion MJCF: {missing_policy}")
    locked_policy_indices = [policy_index[name] for name in locked_policy_names]
    raw_route_dof = route_dof.copy()
    route_dof[:, locked_policy_indices] = source_dof[
        resolved_source_frame, locked_policy_indices
    ][None, :]
    lower_body_names = [
        name for name in G1_LOWER_BODY_JOINTS if name in policy_index
    ]
    lower_body_indices = [policy_index[name] for name in lower_body_names]
    lower_body_blend_frames = min(
        max(0, int(start_lower_body_blend_frames)), int(route_dof.shape[0])
    )
    if lower_body_blend_frames > 0 and lower_body_indices:
        alpha = np.linspace(
            0.0, 1.0, lower_body_blend_frames, dtype=np.float32
        )
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        source_lower = source_dof[
            resolved_source_frame, lower_body_indices
        ][None, :]
        route_dof[:lower_body_blend_frames, lower_body_indices] = (
            (1.0 - alpha[:, None]) * source_lower
            + alpha[:, None]
            * raw_route_dof[:lower_body_blend_frames, lower_body_indices]
        )

    route_extra = np.asarray(
        route.get("extra_dof", np.empty((len(route_dof), 0))), dtype=np.float32
    ).copy()
    source_extra = np.asarray(
        source.get("extra_dof", np.empty((len(source_dof), 0))), dtype=np.float32
    )
    route_extra_names = [str(name) for name in route.get("extra_dof_names", [])]
    source_extra_names = [str(name) for name in source.get("extra_dof_names", [])]
    source_extra_by_name = {
        name: float(value)
        for name, value in zip(
            source_extra_names,
            source_extra[resolved_source_frame],
            strict=True,
        )
    }
    missing_extra = [
        name for name in route_extra_names if name not in source_extra_by_name
    ]
    if missing_extra:
        raise KeyError(f"carry wrist joints missing from source reference: {missing_extra}")
    raw_route_extra = route_extra.copy()
    if route_extra_names:
        carry_extra = np.asarray(
            [source_extra_by_name[name] for name in route_extra_names],
            dtype=np.float32,
        )
        route_extra[:] = carry_extra[None, :]

    route["dof"] = route_dof
    route["extra_dof"] = route_extra
    route["pose_aa"] = _build_pose_aa_from_root_and_dof(
        root_rot_xyzw=np.asarray(route["root_rot"], dtype=np.float32),
        dof=route_dof,
        mjcf_path=motion_mjcf,
    ).astype(np.float32)
    summary = {
        "enabled": True,
        "method": "constant_proven_carry_upper_body_reference",
        "source_motion": str(source_path),
        "source_frame": resolved_source_frame,
        "route_motion": str(route_path),
        "output_motion": str(destination),
        "frames": int(route_dof.shape[0]),
        "preserved_route_components": [
            "root_trans_offset",
            "root_rot",
            "contact_mask",
        ],
        "start_lower_body_blend_frames": lower_body_blend_frames,
        "start_lower_body_joint_names": lower_body_names,
        "locked_policy_joint_names": locked_policy_names,
        "locked_extra_joint_names": route_extra_names,
        "raw_policy_max_change_rad": float(
            np.max(
                np.abs(
                    route_dof[:, locked_policy_indices]
                    - raw_route_dof[:, locked_policy_indices]
                )
            )
        ),
        "raw_extra_max_change_rad": float(
            np.max(np.abs(route_extra - raw_route_extra))
            if route_extra.size
            else 0.0
        ),
        "runtime_compensation": False,
    }
    route["g1_carry_upper_body_reference_lock"] = summary
    route_bundle[route_key] = route
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(route_bundle, destination, compress=3)
    return summary


def apply_g1_authored_upper_body_reference(
    motion_path: str | Path,
    *,
    motion_mjcf_path: str | Path,
    joint_names: Sequence[str],
    target_rad: Sequence[float],
    source_motion_path: str | Path | None = None,
    output_path: str | Path | None = None,
    blend_frames: int = 50,
) -> dict[str, Any]:
    """Blend one authored named upper-body pose into an offline SONIC ref.

    Root, legs, contact labels, and path remain owned by SONIC.  The selected
    policy/extra joints use one C2 quintic ramp from the actual preceding
    reference terminal (or the generated initial frame for segment zero) to
    the authored target, then remain constant.  This never reads live physics
    state and does not create a runtime joint controller.
    """

    from scripts.append_grasp_ik_motion_segment import (
        _build_pose_aa_from_root_and_dof,
    )
    from scripts.retarget_npz_to_motionlib_pkl import parse_motion_mjcf

    route_path = Path(motion_path).expanduser().resolve()
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else route_path
    )
    names = [str(name) for name in joint_names]
    target = np.asarray(target_rad, dtype=np.float32).reshape(-1)
    if not names or len(names) != len(set(names)) or len(names) != len(target):
        raise ValueError(
            "Authored SONIC upper-body reference needs unique named joints and matching targets"
        )
    if not np.isfinite(target).all():
        raise ValueError("Authored SONIC upper-body target must be finite")

    bundle = joblib.load(route_path)
    motion_key, motion = _single_motion(bundle, "constrained_motion")
    dof = np.asarray(motion["dof"], dtype=np.float32).copy()
    extra = np.asarray(
        motion.get("extra_dof", np.empty((len(dof), 0))), dtype=np.float32
    ).copy()
    _, _, _, policy_names = parse_motion_mjcf(
        Path(motion_mjcf_path).expanduser().resolve()
    )
    policy_names = [str(name) for name in policy_names]
    extra_names = [str(name) for name in motion.get("extra_dof_names", [])]
    policy_index = {name: index for index, name in enumerate(policy_names)}
    extra_index = {name: index for index, name in enumerate(extra_names)}
    unknown = [name for name in names if name not in policy_index and name not in extra_index]
    if unknown:
        raise KeyError(f"Authored SONIC upper-body joints are absent from the motion ABI: {unknown}")

    if source_motion_path is None:
        start_policy = dof[0].copy()
        start_extra = extra[0].copy() if extra.size else np.empty(0, dtype=np.float32)
        source_description = "generated_sonic_frame0"
    else:
        source_path = Path(source_motion_path).expanduser().resolve()
        source_bundle = joblib.load(source_path)
        _, source = _single_motion(source_bundle, "constrained_motion")
        source_dof = np.asarray(source["dof"], dtype=np.float32)
        source_policy_names = policy_names
        if source_dof.shape[1] != len(source_policy_names):
            raise ValueError("Source reference policy layout differs from SONIC motion ABI")
        start_policy = source_dof[-1].copy()
        source_extra = np.asarray(
            source.get("extra_dof", np.empty((len(source_dof), 0))),
            dtype=np.float32,
        )
        source_extra_names = [str(name) for name in source.get("extra_dof_names", [])]
        source_extra_by_name = {
            name: float(value)
            for name, value in zip(
                source_extra_names,
                source_extra[-1] if source_extra.size else [],
                strict=True,
            )
        }
        missing_source_extra = [name for name in extra_names if name not in source_extra_by_name]
        if missing_source_extra:
            raise KeyError(
                f"Source reference lacks SONIC extra joints: {missing_source_extra}"
            )
        start_extra = np.asarray(
            [source_extra_by_name[name] for name in extra_names], dtype=np.float32
        )
        source_description = str(source_path)

    ramp = min(max(2, int(blend_frames)), len(dof))
    t = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
    alpha = 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3
    target_by_name = dict(zip(names, target.tolist(), strict=True))
    for name in names:
        value = np.float32(target_by_name[name])
        if name in policy_index:
            index = policy_index[name]
            dof[:ramp, index] = (
                (1.0 - alpha) * start_policy[index] + alpha * value
            )
            dof[ramp:, index] = value
        else:
            index = extra_index[name]
            extra[:ramp, index] = (
                (1.0 - alpha) * start_extra[index] + alpha * value
            )
            extra[ramp:, index] = value

    motion["dof"] = dof
    motion["extra_dof"] = extra
    motion["pose_aa"] = _build_pose_aa_from_root_and_dof(
        root_rot_xyzw=np.asarray(motion["root_rot"], dtype=np.float32),
        dof=dof,
        mjcf_path=Path(motion_mjcf_path).expanduser().resolve(),
    ).astype(np.float32)
    summary = {
        "enabled": True,
        "method": "authored_named_upper_body_reference_c2",
        "source_reference": source_description,
        "target_joint_names": names,
        "target_rad": target.tolist(),
        "blend_frames": ramp,
        "interpolation": "quintic_smootherstep_c2",
        "preserved_sonic_components": [
            "root_trans_offset",
            "root_rot",
            "lower_body_dof",
            "contact_mask",
        ],
        "frame0_uses_source_terminal": source_motion_path is not None,
        "runtime_joint_controller": False,
        "physical_state_modified": False,
    }
    motion["g1_authored_upper_body_reference"] = summary
    bundle[motion_key] = motion
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination, compress=3)
    return summary
