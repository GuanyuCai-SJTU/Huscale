"""Smooth post-close effort limits for the existing physical finger PD.

Reference targets, PD gains, wrists and thumb opposition are never changed.
Completion is a command state, not a declaration of physical grasp success.
"""

from __future__ import annotations

import numpy as np


class GripperHoldForce:
    def __init__(
        self, names, open_q, closed_q, *, scale=1.0, ramp_s=0.4, release_s=0.6,
        opening_effort_limit_nm=0.0,
    ):
        self.scale = float(scale)
        self.ramp_s = float(ramp_s)
        self.release_s = float(release_s)
        self.opening_effort_limit_nm = float(opening_effort_limit_nm)
        if (
            not np.isfinite([self.scale, self.ramp_s, self.release_s]).all()
            or self.scale < 1
            or min(self.ramp_s, self.release_s) <= 0
        ):
            raise ValueError(
                "Holding effort scale must be >=1 and ramp durations positive/finite"
            )
        if not np.isfinite(self.opening_effort_limit_nm) or self.opening_effort_limit_nm < 0:
            raise ValueError("Opening effort limit must be finite and nonnegative (0 disables)")
        self.open_q = np.asarray(open_q, dtype=np.float64).copy()
        self.span = np.asarray(closed_q, dtype=np.float64) - self.open_q
        self.indices = [
            np.asarray([
                i for i, name in enumerate(names)
                if str(name).startswith(f"{side}_hand_")
                and str(name) != f"{side}_hand_thumb_0_joint"
                and abs(self.span[i]) > 1e-8
            ], dtype=np.int32)
            for side in ("left", "right")
        ]
        # ``None`` preserves legacy reference-driven behavior. The generic
        # interactive runtime installs an explicit per-hand mask so gentle
        # opening belongs to an authored release IK segment and cannot leak
        # into later SONIC/IK segments.
        self.opening_limit_enabled = None
        # Disabled by default so authored collection trajectories retain their
        # exact reference-driven semantics. Diffusion controllers may enable
        # hysteresis because small prediction noise around full close must not
        # repeatedly unload the transport holding force.
        self.reference_hysteresis_enabled = False
        self.hold_engage_closure = 0.995
        self.hold_release_closure = 0.995
        self.reset()

    def reset(self):
        self.amount = np.zeros(2)
        self.previous_closure = np.zeros(2)
        self.reopening = np.zeros(2, dtype=bool)
        self.release_start_amount = np.zeros(2)
        self.release_start_closure = np.ones(2)
        self.multipliers = np.ones(2)
        self.opening_peak_torque_nm = np.zeros(2)
        self.opening_limited_substeps = np.zeros(2, dtype=np.int64)
        self.holding_latched = np.zeros(2, dtype=bool)

    def set_reference_hysteresis(self, *, engage_closure: float, release_closure: float) -> None:
        """Latch transport effort across noisy diffusion close references.

        This changes only the effort-limit schedule. It never modifies the
        predicted joint target, wrist target, PD gains, or grasp-success state.
        """

        engage = float(engage_closure)
        release = float(release_closure)
        if not np.isfinite([engage, release]).all() or not (0.0 <= release < engage <= 1.0):
            raise ValueError(
                "Holding hysteresis requires 0 <= release < engage <= 1"
            )
        self.reference_hysteresis_enabled = True
        self.hold_engage_closure = engage
        self.hold_release_closure = release
        self.holding_latched[:] = False

    def set_opening_limit_enabled(self, left: bool, right: bool) -> None:
        """Set explicit per-hand ownership of the gentle-opening torque cap."""

        self.opening_limit_enabled = np.asarray([left, right], dtype=bool)

    def metadata(self):
        return {
            "enabled": self.scale > 1.0,
            "scale": self.scale,
            "ramp_s": self.ramp_s,
            "release_s": self.release_s,
            "release_mode": "applied_reference_open_progress_v1",
            "release_s_semantics": "minimum_full_scale_unload_time_not_phase_duration",
            "clock": "mujoco_simulation_substeps",
            "trigger": (
                "applied_reference_close_hysteresis_not_grasp_success"
                if self.reference_hysteresis_enabled
                else "applied_reference_full_close_not_grasp_success"
            ),
            "reference_hysteresis_enabled": self.reference_hysteresis_enabled,
            "hold_engage_closure": self.hold_engage_closure,
            "hold_release_closure": self.hold_release_closure,
            "holding_latched": self.holding_latched.tolist(),
            "changes_reference": False,
            "changes_wrist_or_thumb_opposition": False,
            "opening_effort_limit_nm": self.opening_effort_limit_nm,
            "opening_effort_mode": "outward_torque_only_during_reopening_or_open_hold",
            "opening_effort_explicit_side_mask": (
                None
                if self.opening_limit_enabled is None
                else self.opening_limit_enabled.tolist()
            ),
            "opening_peak_torque_nm": self.opening_peak_torque_nm.tolist(),
            "opening_limited_substeps": self.opening_limited_substeps.tolist(),
        }

    def limits(self, base_limits, target_q, *, dt):
        """Ramp only after the commanded target reaches full close.

        The clock is MuJoCo substep time; ref switches do not reset this state.
        Reopen follows the applied reference's opening progress, starting at
        the current holding amount. Repeated/paused targets do not unload the
        whole grip early. A caller may pass an applied rate-limited target for
        hardware parity, or the authored command for collection-replay parity.
        release_s only bounds the unloading rate for abrupt
        commands; it is not a fixed timer started at an open-phase boundary.
        No added waiting phase or contact constraint.
        """
        if self.scale == 1.0 and self.opening_effort_limit_nm == 0.0:
            return base_limits
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Holding force update needs a positive physical timestep")
        result = np.asarray(base_limits, dtype=np.float64).copy()
        for side, indices in enumerate(self.indices):
            if not indices.size:
                continue
            closure = float(np.clip(np.min(
                (target_q[indices] - self.open_q[indices]) / self.span[indices]
            ), 0.0, 1.0))
            decreasing = closure < self.previous_closure[side] - 1e-7
            increasing = closure > self.previous_closure[side] + 1e-7
            if self.reference_hysteresis_enabled:
                if (
                    not self.holding_latched[side]
                    and closure >= self.hold_engage_closure
                    and not self.reopening[side]
                ):
                    self.holding_latched[side] = True
                if (
                    self.holding_latched[side]
                    and decreasing
                    and closure <= self.hold_release_closure
                ):
                    self.release_start_amount[side] = self.amount[side]
                    self.release_start_closure[side] = self.previous_closure[side]
                    self.holding_latched[side] = False
                    self.reopening[side] = True
                elif self.holding_latched[side]:
                    # Ignore close-band diffusion jitter. An explicit open
                    # command must cross the release threshold before effort
                    # starts unloading.
                    self.reopening[side] = False
                elif increasing:
                    self.reopening[side] = False
                full_close = bool(self.holding_latched[side])
            else:
                if decreasing:
                    if not self.reopening[side]:
                        self.release_start_amount[side] = self.amount[side]
                        self.release_start_closure[side] = self.previous_closure[side]
                    self.reopening[side] = True
                elif increasing:
                    self.reopening[side] = False
                full_close = closure >= 0.995 and not self.reopening[side]
            self.previous_closure[side] = closure
            if full_close:
                self.amount[side] = min(1.0, self.amount[side] + dt / self.ramp_s)
            else:
                target_amount = 0.0
                if self.reopening[side]:
                    remaining = np.clip(
                        closure / max(self.release_start_closure[side], 1e-8),
                        0.0, 1.0,
                    )
                    target_amount = self.release_start_amount[side] * remaining
                # Follow opening progress without any upward jump or dumping
                # the entire holding boost in the first few control ticks.
                self.amount[side] = min(
                    self.amount[side],
                    max(target_amount, self.amount[side] - dt / self.release_s),
                )
            t = self.amount[side]
            smooth = t**3 * (10.0 + t * (-15.0 + 6.0 * t))
            self.multipliers[side] = 1.0 + (self.scale - 1.0) * smooth
            result[indices] *= self.multipliers[side]
        return result

    def limit_opening_torque(self, torque):
        """Only reduce outward torque after the ordinary actuator limit.

        Releasing a blocked finger still follows the original PD reference.
        Inward holding torque unloads with reference progress as before. The
        sign comes from each mirrored joint's actual open/closed endpoints;
        wrists and thumb_0 are excluded. No new force or target is added.
        """
        if self.opening_effort_limit_nm == 0.0:
            return torque
        result = np.asarray(torque, dtype=np.float64).copy()
        for side, indices in enumerate(self.indices):
            if (
                self.opening_limit_enabled is not None
                and not bool(self.opening_limit_enabled[side])
            ):
                continue
            if not indices.size or not (
                self.reopening[side] or self.previous_closure[side] <= 1e-7
            ):
                continue
            outward_sign = -np.sign(self.span[indices])
            outward = result[indices] * outward_sign
            self.opening_limited_substeps[side] += int(
                np.any(outward > self.opening_effort_limit_nm)
            )
            outward = np.minimum(outward, self.opening_effort_limit_nm)
            result[indices] = outward * outward_sign
            self.opening_peak_torque_nm[side] = max(
                self.opening_peak_torque_nm[side], float(np.max(outward)), 0.0
            )
        return result
