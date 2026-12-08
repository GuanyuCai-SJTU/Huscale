#!/usr/bin/env python3
"""Offline SONIC target-velocity planning for G1 navigation references.

This module only calls the public SONIC planner ONNX while authoring a motion
file.  Runtime MuJoCo control is intentionally outside this module: the
project's trained low-level tracking policy consumes the exported MotionLib
reference directly, without a SONIC encoder, decoder, or controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


PLANNER_HZ = 30.0
SONIC_UPPER_BODY_ISAACLAB_INDICES = np.asarray(
    [2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28],
    dtype=np.int64,
)


@dataclass(frozen=True)
class PlannerTokenSynthesisConfig:
    replan_seconds: float = 0.5
    replan_crossfade_seconds: float = 8.0 / 50.0
    move_speed_threshold_m_s: float = 0.035
    move_lookahead_m: float = 0.025
    min_walk_speed_m_s: float = 0.12
    max_walk_speed_m_s: float = 0.45
    position_feedback_gain: float = 2.0
    # At a stationary target this threshold applies to the injected support-
    # foot midpoint, not the floating pelvis.  Pelvis sway is expected while
    # settling and must not repeatedly restart minimum-speed walking.  Callers
    # without robot kinematics retain the historical root-XY fallback.
    stationary_position_deadband_m: float = 0.10
    # A stop request is provisional until the generated braking tail has
    # settled. Otherwise entering the deadband at walking speed can latch an
    # overshoot forever and leave the terminal gate waiting for passive drift.
    stationary_stop_window_s: float = 0.50
    stationary_stop_speed_m_s: float = 0.02
    # When XY has arrived but facing has not, mode=0 tends to twist with both
    # soles nearly planted. A very low-speed mode=1 command makes SONIC lift
    # and replant a foot while position feedback recenters the small drift.
    stationary_turn_yaw_deadband_deg: float = 4.0
    # Keep stationary turns inside the public target-velocity planner's
    # configured locomotion range. Sub-minimum commands mostly rotate the
    # floating base over planted feet and produce weak toe-off.
    stationary_turn_speed_m_s: float = 0.12
    velocity_smoothing_seconds: float = 0.30
    random_seed: int = 0


@dataclass
class PlannerTokenMotion:
    joint_q_isaaclab: np.ndarray
    joint_dq_isaaclab: np.ndarray
    root_quat_xyzw: np.ndarray
    root_pos: np.ndarray
    command_speed_m_s: np.ndarray
    command_mode: np.ndarray


def _generated_stop_is_settled(
    generated: list[np.ndarray],
    command_modes: list[int],
    *,
    window_s: float,
    speed_m_s: float,
) -> bool:
    """Inspect the generated mode-0 braking tail, never rollout physics."""

    count = max(2, int(round(window_s * PLANNER_HZ)) + 1)
    if len(generated) < count or len(command_modes) < count:
        return False
    if not all(mode == 0 for mode in command_modes[-count:]):
        return False
    root_xy = np.asarray(generated[-count:])[:, :2]
    speeds = np.linalg.norm(np.diff(root_xy, axis=0), axis=1) * PLANNER_HZ
    return bool(np.max(speeds) <= speed_m_s)


def _normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    return quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, amount: float) -> np.ndarray:
    q0 = _normalize_quat_wxyz(q0)
    q1 = _normalize_quat_wxyz(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalize_quat_wxyz((1.0 - amount) * q0 + amount * q1)
    angle = np.arccos(dot)
    scale = np.sin(angle)
    return (
        np.sin((1.0 - amount) * angle) / scale * q0
        + np.sin(amount * angle) / scale * q1
    ).astype(np.float32)


def _yaw_from_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    x, y, z, w = np.moveaxis(quat, -1, 0)
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if window <= 1 or len(values) <= 2:
        return values.copy()
    window = min(int(window), len(values))
    if window % 2 == 0:
        window = max(1, window - 1)
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.full(window, 1.0 / window, dtype=np.float32)
    return np.stack(
        [
            np.convolve(padded[:, axis], kernel, mode="valid")
            for axis in range(values.shape[1])
        ],
        axis=-1,
    ).astype(np.float32)


def measured_root_velocity(
    root_pos: np.ndarray, source_dt: float, smoothing_seconds: float
) -> np.ndarray:
    root_xy = np.asarray(root_pos, dtype=np.float32)[:, :2]
    window = max(1, int(round(smoothing_seconds / source_dt)))
    smooth_xy = _moving_average(root_xy, window)
    return np.gradient(smooth_xy, float(source_dt), axis=0).astype(np.float32)


def _input_shape(input_meta: Any, fallback: tuple[int, ...]) -> tuple[int, ...]:
    shape: list[int] = []
    for index, value in enumerate(input_meta.shape):
        shape.append(
            int(value) if isinstance(value, int) and value > 0 else fallback[index]
        )
    return tuple(shape)


def planner_feed(
    session: Any,
    context_qpos: np.ndarray,
    *,
    mode: int,
    target_speed: float,
    movement_direction: np.ndarray,
    facing_direction: np.ndarray,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Construct the public V2 planner's complete input feed."""

    context_qpos = np.asarray(context_qpos, dtype=np.float32)
    if context_qpos.shape != (4, 36):
        raise ValueError(f"planner context must be [4,36], got {context_qpos.shape}")
    values: dict[str, np.ndarray] = {
        "context_mujoco_qpos": context_qpos[None],
        "target_vel": np.asarray([target_speed], dtype=np.float32),
        "mode": np.asarray([mode], dtype=np.int64),
        "movement_direction": np.asarray(
            movement_direction, dtype=np.float32
        ).reshape(1, 3),
        "facing_direction": np.asarray(facing_direction, dtype=np.float32).reshape(
            1, 3
        ),
        "height": np.asarray([-1.0], dtype=np.float32),
        "random_seed": np.asarray([random_seed], dtype=np.int64),
        "has_specific_target": np.zeros((1, 1), dtype=np.int64),
        "specific_target_positions": np.zeros((1, 4, 3), dtype=np.float32),
        "specific_target_headings": np.zeros((1, 4), dtype=np.float32),
    }
    metadata = {item.name: item for item in session.get_inputs()}
    if "allowed_pred_num_tokens" in metadata:
        shape = _input_shape(metadata["allowed_pred_num_tokens"], (1, 11))
        mask = np.zeros(shape, dtype=np.int64)
        mask[..., -1] = 1
        values["allowed_pred_num_tokens"] = mask
    missing = set(metadata) - set(values)
    extra = set(values) - set(metadata)
    if missing:
        raise RuntimeError(
            f"unsupported SONIC planner inputs: missing {sorted(missing)}"
        )
    for name in extra:
        values.pop(name)
    return values


def run_planner_segment(
    session: Any,
    context_qpos: np.ndarray,
    *,
    mode: int,
    target_speed: float,
    movement_direction: np.ndarray,
    facing_direction: np.ndarray,
    random_seed: int,
) -> np.ndarray:
    feed = planner_feed(
        session,
        context_qpos,
        mode=mode,
        target_speed=target_speed,
        movement_direction=movement_direction,
        facing_direction=facing_direction,
        random_seed=random_seed,
    )
    outputs = session.run(None, feed)
    by_name = {
        meta.name: value
        for meta, value in zip(session.get_outputs(), outputs, strict=True)
    }
    if "mujoco_qpos" not in by_name or "num_pred_frames" not in by_name:
        raise RuntimeError(f"unexpected SONIC planner outputs: {sorted(by_name)}")
    qpos = np.asarray(by_name["mujoco_qpos"], dtype=np.float32).reshape(-1, 36)
    valid = int(np.asarray(by_name["num_pred_frames"]).reshape(-1)[0])
    if valid < 5 or valid > len(qpos):
        raise RuntimeError(f"invalid SONIC planner horizon {valid}/{len(qpos)}")
    qpos = qpos[:valid]
    if not np.isfinite(qpos).all():
        raise RuntimeError("SONIC planner produced non-finite qpos")
    qpos[:, 3:7] = _normalize_quat_wxyz(qpos[:, 3:7])
    return qpos


def _resample_qpos(
    qpos_30hz: np.ndarray, target_count: int, source_dt: float
) -> np.ndarray:
    source_times = np.arange(len(qpos_30hz), dtype=np.float64) / PLANNER_HZ
    target_times = np.arange(target_count, dtype=np.float64) * float(source_dt)
    target_times = np.minimum(target_times, source_times[-1])
    result = np.empty((target_count, 36), dtype=np.float32)
    for column in list(range(3)) + list(range(7, 36)):
        result[:, column] = np.interp(
            target_times, source_times, qpos_30hz[:, column]
        )
    fractional = target_times * PLANNER_HZ
    left = np.minimum(
        np.floor(fractional).astype(np.int64), len(qpos_30hz) - 1
    )
    right = np.minimum(left + 1, len(qpos_30hz) - 1)
    for index, (first, second, amount) in enumerate(
        zip(left, right, fractional - left, strict=True)
    ):
        result[index, 3:7] = _quat_slerp_wxyz(
            qpos_30hz[first, 3:7], qpos_30hz[second, 3:7], float(amount)
        )
    return result


def _crossfade_replan(
    previous: np.ndarray,
    current: np.ndarray,
    boundary: int,
    duration_seconds: float,
) -> np.ndarray:
    """Align and blend two 30 Hz plans at the same physical boundary."""

    result = np.asarray(current, dtype=np.float32).copy()
    duration_frames = max(1.0, float(duration_seconds) * PLANNER_HZ)
    count = min(
        len(result),
        len(previous) - boundary,
        int(np.ceil(duration_frames)) + 1,
    )
    for offset in range(max(0, count)):
        weight = float(np.clip(offset / duration_frames, 0.0, 1.0))
        old = previous[boundary + offset]
        new = result[offset]
        result[offset, :3] = (1.0 - weight) * old[:3] + weight * new[:3]
        result[offset, 3:7] = _quat_slerp_wxyz(
            old[3:7], new[3:7], weight
        )
        result[offset, 7:] = (1.0 - weight) * old[7:] + weight * new[7:]
    return result


def synthesize_planner_token_motion(
    session: Any,
    *,
    root_pos: np.ndarray,
    root_quat_xyzw: np.ndarray,
    measured_joint_q_mujoco: np.ndarray,
    measured_joint_q_isaaclab: np.ndarray,
    measured_joint_dq_isaaclab: np.ndarray,
    source_dt: float,
    start_index: int,
    mujoco_to_isaaclab: np.ndarray,
    config: PlannerTokenSynthesisConfig = PlannerTokenSynthesisConfig(),
    stationary_position_xy_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> PlannerTokenMotion:
    """Generate continuous SONIC root/lower-body motion with supplied upper body.

    ``stationary_position_xy_fn`` projects one generated SONIC qpos row
    ``[root_xyz, root_quat_wxyz, joint_q_mujoco]`` to the planar support point
    used only by the terminal hold latch.  Navigation feedback while the route
    is moving continues to use root XY.
    """

    root_pos = np.asarray(root_pos, dtype=np.float32)
    root_quat_xyzw = np.asarray(root_quat_xyzw, dtype=np.float32)
    measured_joint_q_mujoco = np.asarray(
        measured_joint_q_mujoco, dtype=np.float32
    )
    measured_joint_q_isaaclab = np.asarray(
        measured_joint_q_isaaclab, dtype=np.float32
    )
    measured_joint_dq_isaaclab = np.asarray(
        measured_joint_dq_isaaclab, dtype=np.float32
    )
    length = len(root_pos)
    expected = (length, 29)
    for name, value in (
        ("measured_joint_q_mujoco", measured_joint_q_mujoco),
        ("measured_joint_q_isaaclab", measured_joint_q_isaaclab),
        ("measured_joint_dq_isaaclab", measured_joint_dq_isaaclab),
    ):
        if value.shape != expected:
            raise ValueError(f"{name} must be {expected}, got {value.shape}")
    if root_quat_xyzw.shape != (length, 4):
        raise ValueError(
            f"root_quat_xyzw must be {(length, 4)}, got {root_quat_xyzw.shape}"
        )
    if root_pos.shape != (length, 3):
        raise ValueError(f"root_pos must be {(length, 3)}, got {root_pos.shape}")
    if not 0 <= start_index < length:
        raise ValueError(f"invalid start_index {start_index}/{length}")

    quat_wxyz = root_quat_xyzw[:, [3, 0, 1, 2]]
    initial = np.concatenate(
        (
            root_pos[start_index],
            quat_wxyz[start_index],
            measured_joint_q_mujoco[start_index],
        )
    ).astype(np.float32)
    context = np.repeat(initial[None], 4, axis=0)
    generated: list[np.ndarray] = []
    command_speed_30hz: list[float] = []
    command_mode_30hz: list[int] = []
    root_velocity = measured_root_velocity(
        root_pos, source_dt, config.velocity_smoothing_seconds
    )
    yaw = np.unwrap(_yaw_from_xyzw(root_quat_xyzw))
    required_seconds = max(0.0, (length - 1 - start_index) * source_dt)
    required_frames = int(np.ceil(required_seconds * PLANNER_HZ)) + 1
    keep_per_segment = max(1, int(round(config.replan_seconds * PLANNER_HZ)))
    previous_segment: np.ndarray | None = None
    stationary_hold_latched = False
    stationary_hold_confirmed = False

    while len(generated) < required_frames:
        elapsed = max(0, len(generated) - 1) / PLANNER_HZ
        raw_index = min(
            length - 1, start_index + int(round(elapsed / source_dt))
        )
        lookahead_index = min(
            length - 1,
            raw_index + max(1, int(round(config.replan_seconds / source_dt))),
        )
        desired_velocity = root_velocity[raw_index].astype(np.float64)
        current_qpos = initial if not generated else generated[-1]
        current_root_xy = current_qpos[:2]
        desired_lookahead = (
            root_pos[lookahead_index, :2] - root_pos[raw_index, :2]
        )
        desired_speed = float(np.linalg.norm(desired_velocity))
        lookahead_distance = float(np.linalg.norm(desired_lookahead))
        # Classify the command from the *future path displacement*, not the
        # smoothed derivative at the current sample.  The centered velocity
        # filter legitimately carries momentum across the move-to-hold
        # boundary; treating that filter tail as a new moving command was what
        # let terminal feedback accelerate back to open-route speed.
        stationary_target = bool(
            lookahead_distance < config.move_lookahead_m
        )
        current_position_xy = current_root_xy
        if stationary_target and stationary_position_xy_fn is not None:
            current_position_xy = np.asarray(
                stationary_position_xy_fn(current_qpos), dtype=np.float64
            )
            if current_position_xy.shape != (2,) or not np.isfinite(
                current_position_xy
            ).all():
                raise ValueError(
                    "stationary_position_xy_fn must return a finite (2,) XY"
                )
        position_error = root_pos[raw_index, :2] - current_position_xy
        command_velocity = (
            desired_velocity + config.position_feedback_gain * position_error
        )
        speed = float(np.linalg.norm(command_velocity))
        position_error_m = float(np.linalg.norm(position_error))
        current_quat_wxyz = initial[3:7] if not generated else generated[-1][3:7]
        current_yaw = float(
            _yaw_from_xyzw(
                np.asarray(current_quat_wxyz, dtype=np.float32)[[1, 2, 3, 0]]
            )
        )
        yaw_error = float(
            np.arctan2(
                np.sin(float(yaw[raw_index]) - current_yaw),
                np.cos(float(yaw[raw_index]) - current_yaw),
            )
        )
        stationary_turn_required = bool(
            stationary_target
            and abs(np.degrees(yaw_error))
            > float(config.stationary_turn_yaw_deadband_deg)
        )
        if not stationary_target or stationary_turn_required:
            stationary_hold_latched = False
            stationary_hold_confirmed = False
        elif stationary_hold_latched and not stationary_hold_confirmed:
            if _generated_stop_is_settled(
                generated,
                command_mode_30hz,
                window_s=config.stationary_stop_window_s,
                speed_m_s=config.stationary_stop_speed_m_s,
            ):
                # Do not wait seconds for mode-0 drift to cross the acceptance
                # line. Only a settled *in-tolerance* stop earns the permanent
                # latch. An out-of-tolerance braking result resumes the same
                # low-speed SONIC feedback, without a physical-state override.
                stationary_hold_confirmed = bool(
                    position_error_m <= config.stationary_position_deadband_m
                )
                stationary_hold_latched = stationary_hold_confirmed
        elif position_error_m <= float(config.stationary_position_deadband_m):
            # Stop now; validate the braking result before confirming the latch.
            # Once confirmed, residual drift cannot restart ordinary walking.
            stationary_hold_latched = True
        position_trigger_m = (
            float(config.stationary_position_deadband_m)
            if stationary_target
            else float(config.move_lookahead_m)
        )
        should_move = bool(
            stationary_turn_required
            or (
                not stationary_hold_latched
                and (
                    desired_speed >= config.move_speed_threshold_m_s
                    or lookahead_distance >= config.move_lookahead_m
                    or position_error_m >= position_trigger_m
                )
            )
        )
        if stationary_target and should_move:
            mode = 1
            # Every correction of a stationary route target uses the public
            # planner's minimum walking speed.  Previously only yaw correction
            # was clamped here; a pure XY residual fell through to the ordinary
            # moving branch and could command 0.45 m/s near the goal.  That
            # produced the visible out-and-back terminal wandering even though
            # the accepted endpoint itself was accurate.
            target_speed = float(config.stationary_turn_speed_m_s)
            if speed > 1.0e-6:
                movement = np.asarray(
                    [
                        command_velocity[0] / speed,
                        command_velocity[1] / speed,
                        0.0,
                    ]
                )
            else:
                movement = np.asarray(
                    [np.cos(current_yaw), np.sin(current_yaw), 0.0]
                )
        elif should_move and speed > 1e-6:
            mode = 1
            target_speed = float(
                np.clip(
                    speed, config.min_walk_speed_m_s, config.max_walk_speed_m_s
                )
            )
            movement = np.asarray(
                [command_velocity[0] / speed, command_velocity[1] / speed, 0.0]
            )
        else:
            mode = 0
            target_speed = -1.0
            movement = np.zeros(3, dtype=np.float32)
        facing = np.asarray(
            [np.cos(yaw[raw_index]), np.sin(yaw[raw_index]), 0.0]
        )
        segment = run_planner_segment(
            session,
            context,
            mode=mode,
            target_speed=target_speed,
            movement_direction=movement,
            facing_direction=facing,
            random_seed=config.random_seed,
        )
        # The first four outputs are real timeline frames.  Never discard them:
        # doing so advances labels by roughly 100 ms.  Frame zero is the shared
        # replan boundary and only strictly future samples are appended.
        keep = min(keep_per_segment, len(segment) - 4)
        if keep < 1:
            raise RuntimeError("SONIC planner returned too short a horizon")
        if previous_segment is not None:
            segment = _crossfade_replan(
                previous_segment,
                segment,
                keep,
                config.replan_crossfade_seconds,
            )
        command_speed_value = max(0.0, target_speed)
        if not generated:
            generated.extend(segment[: keep + 1])
            command_speed_30hz.extend([command_speed_value] * (keep + 1))
            command_mode_30hz.extend([mode] * (keep + 1))
        else:
            generated[-1] = segment[0]
            command_speed_30hz[-1] = command_speed_value
            command_mode_30hz[-1] = mode
            generated.extend(segment[1 : keep + 1])
            command_speed_30hz.extend([command_speed_value] * keep)
            command_mode_30hz.extend([mode] * keep)
        context = segment[keep : keep + 4].copy()
        previous_segment = segment

    generated_30hz = np.stack(generated[:required_frames])
    synthesized = _resample_qpos(
        generated_30hz, length - start_index, source_dt
    )
    planner_q_isaaclab = synthesized[:, 7:36][
        :, np.asarray(mujoco_to_isaaclab)
    ]
    planner_dq_isaaclab = np.gradient(
        planner_q_isaaclab, source_dt, axis=0
    ).astype(np.float32)

    final_q = measured_joint_q_isaaclab.copy()
    final_dq = measured_joint_dq_isaaclab.copy()
    final_root_quat = root_quat_xyzw.copy()
    final_root_pos = root_pos.copy()
    target = slice(start_index, length)
    lower_mask = np.ones(29, dtype=bool)
    lower_mask[SONIC_UPPER_BODY_ISAACLAB_INDICES] = False
    final_q[target, lower_mask] = planner_q_isaaclab[:, lower_mask]
    final_dq[target, lower_mask] = planner_dq_isaaclab[:, lower_mask]
    final_root_quat[target] = synthesized[:, [4, 5, 6, 3]]
    final_root_pos[target] = synthesized[:, :3]

    speed_30 = np.asarray(
        command_speed_30hz[:required_frames], dtype=np.float32
    )
    mode_30 = np.asarray(command_mode_30hz[:required_frames], dtype=np.int64)
    target_times = np.arange(length - start_index, dtype=np.float64) * source_dt
    sample_index = np.minimum(
        np.rint(target_times * PLANNER_HZ).astype(np.int64), required_frames - 1
    )
    command_speed = np.zeros(length, dtype=np.float32)
    command_mode = np.zeros(length, dtype=np.int64)
    command_speed[target] = speed_30[sample_index]
    command_mode[target] = mode_30[sample_index]
    return PlannerTokenMotion(
        joint_q_isaaclab=final_q,
        joint_dq_isaaclab=final_dq,
        root_quat_xyzw=final_root_quat,
        root_pos=final_root_pos,
        command_speed_m_s=command_speed,
        command_mode=command_mode,
    )
