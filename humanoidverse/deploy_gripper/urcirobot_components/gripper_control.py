"""GripperControl behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class GripperControlMixin:
    def _initialize_pick_place_joint_pid(self):
        cfg = OmegaConf.select(self.cfg, "deploy.pick_place_sequence.close_joint_pid", default=None)
        default_joint_names = [
            "waistRoll",
            "waistPitch",
            "waistYaw",
            "shoulderPitch_Right",
            "shoulderRoll_Right",
            "shoulderYaw_Right",
            "elbow_Right",
            "wristYaw_Right",
            "wristPitch_Right",
            "wristRoll_Right",
        ]
        self.pick_place_joint_pid_enabled = False
        self.pick_place_joint_pid_has_reference = False
        self.pick_place_joint_pid_joint_names: list[str] = []
        self.pick_place_joint_pid_joint_indices = np.zeros(0, dtype=np.int32)
        self.pick_place_joint_pid_active_stages = {"close_gripper"}
        self.pick_place_joint_pid_ramp_steps = 1
        self.pick_place_joint_pid_schedule_activation_phase = 0.0
        self.pick_place_joint_pid_schedule_activation_step = None
        self.pick_place_joint_pid_target_offset = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_target_offset_activation_phase = 0.0
        self.pick_place_joint_pid_target_offset_ramp_phase = 0.0
        self.pick_place_joint_pid_kp = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_ki = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_kd = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_integral_limit = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_integral = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_last_error = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_last_tau = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_ref_q = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_ref_dq = np.zeros(0, dtype=np.float64)
        self.pick_place_joint_pid_logged_active = False

        if cfg is None or not config_bool(cfg.get("enabled", False)):
            return

        joint_names = [str(name) for name in cfg.get("joint_names", default_joint_names)]
        joint_indices = []
        missing_names = []
        for joint_name in joint_names:
            if joint_name not in self.dof_names:
                missing_names.append(joint_name)
                continue
            joint_indices.append(self.dof_names.index(joint_name))
        if missing_names:
            raise ValueError(f"Pick-place close joint PID joints are missing from robot dof_names: {missing_names}")
        if not joint_indices:
            logger.warning("Pick-place close joint PID was enabled but no joints were resolved; disabling it.")
            return

        joint_indices_np = np.asarray(joint_indices, dtype=np.int32)
        count = joint_indices_np.shape[0]
        base_kp = self.actuator_kp[joint_indices_np]
        base_kd = self.actuator_kd[joint_indices_np]

        self.pick_place_joint_pid_joint_names = joint_names
        self.pick_place_joint_pid_joint_indices = joint_indices_np
        self.pick_place_joint_pid_active_stages = {
            str(stage) for stage in cfg.get("active_stages", ["close_gripper"])
        }
        self.pick_place_joint_pid_ramp_steps = max(1, int(cfg.get("ramp_steps", 1)))
        self.pick_place_joint_pid_schedule_activation_phase = clamp01(
            float(cfg.get("schedule_activation_phase", 0.0))
        )
        self.pick_place_joint_pid_kp = _resolve_numeric_config_array(
            cfg.get("kp", None),
            count,
            default=base_kp,
            field_name="deploy.pick_place_sequence.close_joint_pid.kp",
        )
        self.pick_place_joint_pid_ki = _resolve_numeric_config_array(
            cfg.get("ki", 0.0),
            count,
            default=0.0,
            field_name="deploy.pick_place_sequence.close_joint_pid.ki",
        )
        self.pick_place_joint_pid_kd = _resolve_numeric_config_array(
            cfg.get("kd", None),
            count,
            default=base_kd,
            field_name="deploy.pick_place_sequence.close_joint_pid.kd",
        )
        self.pick_place_joint_pid_integral_limit = _resolve_numeric_config_array(
            cfg.get("integral_limit", 0.20),
            count,
            default=0.20,
            field_name="deploy.pick_place_sequence.close_joint_pid.integral_limit",
        )
        self.pick_place_joint_pid_target_offset = _resolve_numeric_config_array(
            cfg.get("target_offset", None),
            count,
            default=0.0,
            field_name="deploy.pick_place_sequence.close_joint_pid.target_offset",
        )
        self.pick_place_joint_pid_target_offset_activation_phase = clamp01(
            float(cfg.get("target_offset_activation_phase", 0.0) or 0.0)
        )
        self.pick_place_joint_pid_target_offset_ramp_phase = max(
            0.0,
            float(cfg.get("target_offset_ramp_phase", 0.0) or 0.0),
        )
        self.pick_place_joint_pid_integral = np.zeros(count, dtype=np.float64)
        self.pick_place_joint_pid_last_error = np.zeros(count, dtype=np.float64)
        self.pick_place_joint_pid_last_tau = np.zeros(count, dtype=np.float64)
        self.pick_place_joint_pid_ref_q = self.dof_init_pose[joint_indices_np].astype(np.float64, copy=True)
        self.pick_place_joint_pid_ref_dq = np.zeros(count, dtype=np.float64)
        self.pick_place_joint_pid_enabled = True
        logger.info(
            "Enabled pick-place close joint PID override on joints {} | kp={} ki={} kd={} target_offset={} active_stages={} schedule_activation_phase={:.4f}".format(
                self.pick_place_joint_pid_joint_names,
                np.round(self.pick_place_joint_pid_kp, 3).tolist(),
                np.round(self.pick_place_joint_pid_ki, 3).tolist(),
                np.round(self.pick_place_joint_pid_kd, 3).tolist(),
                np.round(self.pick_place_joint_pid_target_offset, 4).tolist(),
                sorted(self.pick_place_joint_pid_active_stages),
                self.pick_place_joint_pid_schedule_activation_phase,
            )
        )

    def _reset_pick_place_joint_pid_state(self, *, clear_reference: bool = False):
        if not hasattr(self, "pick_place_joint_pid_integral"):
            return
        if self.pick_place_joint_pid_integral.size > 0:
            self.pick_place_joint_pid_integral[:] = 0.0
            self.pick_place_joint_pid_last_error[:] = 0.0
            self.pick_place_joint_pid_last_tau[:] = 0.0
        self.pick_place_joint_pid_logged_active = False
        if clear_reference:
            self.pick_place_joint_pid_has_reference = False
            if self.pick_place_joint_pid_ref_q.size > 0:
                self.pick_place_joint_pid_ref_q[:] = self.dof_init_pose[self.pick_place_joint_pid_joint_indices]
                self.pick_place_joint_pid_ref_dq[:] = 0.0

    def _update_pick_place_joint_pid_targets(self, ref_joint_pos_np: np.ndarray, ref_joint_vel_np: np.ndarray):
        if not getattr(self, "pick_place_joint_pid_enabled", False):
            return
        indices = self.pick_place_joint_pid_joint_indices
        if indices.size == 0:
            return
        self.pick_place_joint_pid_ref_q[:] = ref_joint_pos_np[indices]
        target_offset = getattr(
            self,
            "pick_place_joint_pid_target_offset",
            np.zeros(0, dtype=np.float64),
        )
        if target_offset.size > 0 and np.any(target_offset):
            phase = clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            activation = float(
                getattr(
                    self,
                    "pick_place_joint_pid_target_offset_activation_phase",
                    0.0,
                )
            )
            ramp = float(
                getattr(
                    self,
                    "pick_place_joint_pid_target_offset_ramp_phase",
                    0.0,
                )
            )
            if phase >= activation:
                alpha = 1.0 if ramp <= 0.0 else clamp01((phase - activation) / ramp)
                self.pick_place_joint_pid_ref_q += alpha * target_offset
        self.pick_place_joint_pid_ref_dq[:] = ref_joint_vel_np[indices]
        self.pick_place_joint_pid_has_reference = True

    def _pick_place_joint_pid_alpha(self) -> float:
        active_stages = getattr(
            self, "pick_place_joint_pid_active_stages", {"close_gripper"}
        )
        if "gripper_schedule" in active_stages:
            schedule_cfg = OmegaConf.select(
                self.cfg, "deploy.gripper_schedule", default=None
            )
            if schedule_cfg is not None and config_bool(
                schedule_cfg.get("enabled", False)
            ):
                phase = clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
                activation_phase = float(
                    getattr(
                        self,
                        "pick_place_joint_pid_schedule_activation_phase",
                        0.0,
                    )
                )
                if phase < activation_phase:
                    self.pick_place_joint_pid_schedule_activation_step = None
                    if getattr(
                        self, "pick_place_joint_pid_integral", np.zeros(0)
                    ).size > 0:
                        self.pick_place_joint_pid_integral[:] = 0.0
                        self.pick_place_joint_pid_last_error[:] = 0.0
                    self.pick_place_joint_pid_logged_active = False
                    return 0.0
                current_step = int(getattr(self, "_motion_tracking_timer", 0))
                if self.pick_place_joint_pid_schedule_activation_step is None:
                    self.pick_place_joint_pid_schedule_activation_step = current_step
                elapsed = max(
                    0,
                    current_step
                    - int(self.pick_place_joint_pid_schedule_activation_step),
                )
                return clamp01(
                    elapsed
                    / max(
                        1,
                        int(getattr(self, "pick_place_joint_pid_ramp_steps", 1)),
                    )
                )
        state = getattr(self, "_pick_place_sequence", None)
        if state is None:
            return 0.0
        stage = str(state.get("stage", ""))
        if stage not in active_stages:
            if getattr(self, "pick_place_joint_pid_integral", np.zeros(0)).size > 0:
                self.pick_place_joint_pid_integral[:] = 0.0
                self.pick_place_joint_pid_last_error[:] = 0.0
            self.pick_place_joint_pid_logged_active = False
            return 0.0
        start_step = state.get("gripper_close_start_step")
        if start_step is None:
            return 1.0
        elapsed = max(0, int(getattr(self, "_motion_tracking_timer", 0)) - int(start_step))
        return clamp01(elapsed / max(1, int(getattr(self, "pick_place_joint_pid_ramp_steps", 1))))

    def compute_pick_place_joint_pid_tau(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        step_dt: float,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if not getattr(self, "pick_place_joint_pid_enabled", False):
            return None
        if not getattr(self, "pick_place_joint_pid_has_reference", False):
            return None
        indices = self.pick_place_joint_pid_joint_indices
        if indices.size == 0:
            return None
        alpha = self._pick_place_joint_pid_alpha()
        if alpha <= 0.0:
            return None

        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        pos_err = wrap_to_pi_float(self.pick_place_joint_pid_ref_q - q[indices])
        vel_err = self.pick_place_joint_pid_ref_dq - dq[indices]
        self.pick_place_joint_pid_integral += pos_err * float(step_dt) * alpha
        np.clip(
            self.pick_place_joint_pid_integral,
            -self.pick_place_joint_pid_integral_limit,
            self.pick_place_joint_pid_integral_limit,
            out=self.pick_place_joint_pid_integral,
        )
        self.pick_place_joint_pid_last_error[:] = pos_err
        tau = alpha * (
            self.pick_place_joint_pid_kp * pos_err
            + self.pick_place_joint_pid_ki * self.pick_place_joint_pid_integral
            + self.pick_place_joint_pid_kd * vel_err
        )
        self.pick_place_joint_pid_last_tau[:] = tau
        if not self.pick_place_joint_pid_logged_active:
            state = getattr(self, "_pick_place_sequence", None)
            logger.info(
                "Pick-place close joint PID active: "
                f"stage={None if state is None else state.get('stage', None)}, "
                f"joints={self.pick_place_joint_pid_joint_names}, alpha={alpha:.3f}"
            )
            self.pick_place_joint_pid_logged_active = True
        return indices, tau

    def _clip_extra_control_targets(self, target_q: np.ndarray) -> np.ndarray:
        if not getattr(self, "extra_control_enabled", False):
            return target_q
        return np.clip(target_q, self.extra_control_lower_limits, self.extra_control_upper_limits)

    def _reset_extra_control_targets(self):
        if not getattr(self, "extra_control_enabled", False):
            return
        self._gripper_schedule_last_state = None
        self._gripper_schedule_constraint_active = False
        self._gripper_schedule_constraint_rejection_logged = False
        self._task18_lever_compensation_attempted = False
        self._task18_lever_compensation_record = None
        self._gripper_schedule_completion_stable_steps = 0
        self._gripper_schedule_completion_finished = False
        self._gripper_schedule_completion_succeeded = False
        self._gripper_schedule_completion_last_result = None
        self._gripper_schedule_completion_max_door_angle_rad = -np.inf
        self._gripper_schedule_completion_max_handle_angle_rad = -np.inf
        self._gripper_schedule_completion_door_causal_handle_phase = None
        self._gripper_schedule_completion_door_open_onset_phase = None
        self._gripper_schedule_completion_door_causal_handle_state = None
        self._gripper_schedule_completion_door_open_onset_state = None
        self._gripper_schedule_completion_door_causal_fist_door_contact_phase = None
        self._gripper_schedule_completion_door_causal_fist_door_contact_state = None
        self._gripper_schedule_completion_door_last_fist_door_contact_before_open_state = None
        self._gripper_schedule_completion_door_first_non_fist_robot_door_contact_phase = None
        self._gripper_schedule_completion_door_first_non_fist_robot_door_contact_state = None
        self._gripper_schedule_completion_max_pre_handle_door_angle_rad = -np.inf
        self._gripper_schedule_completion_max_pre_handle_door_leaf_normal_force_n = 0.0
        self._gripper_schedule_completion_max_pre_handle_door_leaf_force_state = None
        self._gripper_schedule_completion_min_door_hand_error_m = np.inf
        self._gripper_schedule_completion_closest_door_hand_state = {}
        self._gripper_schedule_completion_max_door_hand_contacts = 0
        self._gripper_schedule_completion_max_door_leaf_contacts = 0
        self._gripper_schedule_completion_door_hand_snapshots = {}
        self._gripper_schedule_completion_door_object_snapshots = {}
        self._gripper_schedule_completion_door_object_initial_z_m = None
        self._gripper_schedule_completion_door_object_max_z_m = -np.inf
        self._gripper_schedule_completion_door_object_max_x_m = -np.inf
        self._gripper_schedule_completion_max_object_z_m = -np.inf
        self._gripper_schedule_completion_max_object_z_state = {}
        self._gripper_schedule_completion_min_left_grasp_error_m = np.inf
        self._gripper_schedule_completion_min_right_grasp_error_m = np.inf
        self._gripper_schedule_completion_closest_grasp = {}
        self._gripper_schedule_completion_close_alignment = None
        self._gripper_schedule_completion_max_hand_contacts = {
            "left": 0,
            "right": 0,
        }
        self._gripper_schedule_completion_max_hand_contact_state = {
            "left": {},
            "right": {},
        }
        self._gripper_schedule_completion_last_hand_contact_phase = {
            "left": None,
            "right": None,
        }
        self._gripper_schedule_completion_last_hand_contact_state = {
            "left": {},
            "right": {},
        }
        state = str(OmegaConf.select(self.cfg, "deploy.gripper_state", default="open")).lower()
        if state in {"close", "closed"}:
            target_q = self.extra_control_closed_q.copy()
            self.extra_control_mode = "closed"
        else:
            target_q = self.extra_control_open_q.copy()
            self.extra_control_mode = "open"
        shared_target = OmegaConf.select(self.cfg, "deploy.gripper_target", default=None)
        left_target = OmegaConf.select(self.cfg, "deploy.left_gripper_target", default=None)
        right_target = OmegaConf.select(self.cfg, "deploy.right_gripper_target", default=None)

        if shared_target is not None:
            gripper_indices = self._extra_control_gripper_indices()
            if gripper_indices.size == 0:
                gripper_indices = np.arange(self.extra_control_num, dtype=np.int32)
            target_q[gripper_indices] = float(shared_target)
            self.extra_control_mode = "target"
        if self.extra_control_num >= 1 and left_target is not None:
            left_indices = self._extra_control_gripper_indices("left")
            if left_indices.size == 0:
                left_indices = np.asarray([0], dtype=np.int32)
            target_q[left_indices] = float(left_target)
            self.extra_control_mode = "target"
        if self.extra_control_num >= 2 and right_target is not None:
            right_indices = self._extra_control_gripper_indices("right")
            if right_indices.size == 0:
                right_indices = np.asarray([1], dtype=np.int32)
            target_q[right_indices] = float(right_target)
            self.extra_control_mode = "target"
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._groot_spatial_gripper_closed = np.asarray(
            [float(state in {"close", "closed"}), float(state in {"close", "closed"})],
            dtype=np.float32,
        )
        if getattr(self, "_gripper_hold_force", None) is not None:
            self._gripper_hold_force.reset()
        self._sync_extra_wrist_control_targets_to_reference()
        logger.info(
            "Reset gripper targets: "
            f"mode={self.extra_control_mode}, "
            f"target_q={np.round(self.extra_control_target_q, 4).tolist()}, "
            f"open_q={np.round(self.extra_control_open_q, 4).tolist()}, "
            f"closed_q={np.round(self.extra_control_closed_q, 4).tolist()}"
        )

    def adjust_extra_control_target(self, index: Optional[int] = None, delta: float = 0.0):
        if not getattr(self, "extra_control_enabled", False):
            return
        self.extra_control_mode = "target"
        if index is None:
            self.extra_control_target_q[:] = self.extra_control_target_q + delta
        else:
            self.extra_control_target_q[index] = self.extra_control_target_q[index] + delta
        self.extra_control_target_q = self._clip_extra_control_targets(self.extra_control_target_q)

    def set_gripper_state(self, state: str):
        if not getattr(self, "extra_control_enabled", False):
            return
        state = state.lower()
        gripper_indices = self._extra_control_gripper_indices()
        if gripper_indices.size == 0:
            gripper_indices = np.arange(self.extra_control_num, dtype=np.int32)
        target_q = self.extra_control_target_q.copy()
        if state in {"open", "opened"}:
            target_q[gripper_indices] = self.extra_control_open_q[gripper_indices]
            self.extra_control_target_q = self._clip_extra_control_targets(target_q)
            self._sync_extra_wrist_control_targets_to_reference()
            self.extra_control_mode = "open"
            return
        if state in {"close", "closed"}:
            target_q[gripper_indices] = self.extra_control_closed_q[gripper_indices]
            self.extra_control_target_q = self._clip_extra_control_targets(target_q)
            self._sync_extra_wrist_control_targets_to_reference()
            self.extra_control_mode = "closed"
            return
        raise ValueError(f"Unknown gripper state '{state}'. Expected 'open' or 'closed'.")

    def _set_named_gripper_targets(self, left_state: str, right_state: str):
        if not getattr(self, "extra_control_enabled", False):
            return
        named_targets = self.extra_control_target_q.copy()
        requested_states: list[str] = []
        for side, state in (("left", left_state), ("right", right_state)):
            indices = self._extra_control_gripper_indices(side)
            if indices.size == 0:
                continue
            normalized_state = str(state).lower()
            if normalized_state in {"open", "opened"}:
                named_targets[indices] = self.extra_control_open_q[indices]
                requested_states.append("open")
            elif normalized_state in {"close", "closed"}:
                named_targets[indices] = self.extra_control_closed_q[indices]
                requested_states.append("closed")
            else:
                raise ValueError(
                    f"Unknown gripper state '{state}' in gripper schedule. Expected 'open' or 'closed'."
                )
        self.extra_control_target_q = self._clip_extra_control_targets(named_targets)
        self._groot_spatial_gripper_closed = np.asarray(
            [
                float(str(left_state).lower() in {"close", "closed"}),
                float(str(right_state).lower() in {"close", "closed"}),
            ],
            dtype=np.float32,
        )
        self._sync_extra_wrist_control_targets_to_reference()
        if requested_states and all(state == "open" for state in requested_states):
            self.extra_control_mode = "open"
        elif requested_states and any(state == "closed" for state in requested_states):
            self.extra_control_mode = "closed"
        else:
            self.extra_control_mode = "target"

    def _apply_named_gripper_close_ramp(
        self,
        left_state: str,
        right_state: str,
        *,
        phase: float,
        left_close_phase: float,
        right_close_phase: float,
        ramp_phase: float,
        close_fraction: float,
        thumb_close_fraction: float,
        thumb_close_delay_fraction: float,
        start_fraction: float = 0.0,
        proximal_start_fraction: float | None = None,
        distal_start_fraction: float | None = None,
        thumb_start_fraction: float = 0.0,
        left_close_fraction: float | None = None,
        right_close_fraction: float | None = None,
        left_proximal_close_fraction: float | None = None,
        right_proximal_close_fraction: float | None = None,
        left_distal_close_fraction: float | None = None,
        right_distal_close_fraction: float | None = None,
        left_thumb_close_fraction: float | None = None,
        right_thumb_close_fraction: float | None = None,
        thumb_0_close_fraction: float | None = None,
        thumb_1_close_fraction: float | None = None,
        thumb_2_close_fraction: float | None = None,
        thumb_0_start_fraction: float | None = None,
        thumb_1_start_fraction: float | None = None,
        thumb_2_start_fraction: float | None = None,
    ) -> None:
        """Interpolate scheduled finger closure to avoid impulsively moving props."""
        ramp_phase = max(0.0, float(ramp_phase))
        if ramp_phase <= 0.0:
            return
        # Values above one deliberately curl the non-thumb fingers beyond the
        # generic closed pose, while the final joint targets remain clipped to
        # their physical limits.  This is useful for wrapping a narrow handle.
        close_fraction = float(np.clip(float(close_fraction), 0.0, 1.5))
        side_close_fractions = {
            "left": close_fraction
            if left_close_fraction is None
            else float(np.clip(float(left_close_fraction), 0.0, 1.5)),
            "right": close_fraction
            if right_close_fraction is None
            else float(np.clip(float(right_close_fraction), 0.0, 1.5)),
        }
        side_proximal_close_fractions = {
            "left": side_close_fractions["left"]
            if left_proximal_close_fraction is None
            else float(np.clip(float(left_proximal_close_fraction), 0.0, 1.5)),
            "right": side_close_fractions["right"]
            if right_proximal_close_fraction is None
            else float(np.clip(float(right_proximal_close_fraction), 0.0, 1.5)),
        }
        side_distal_close_fractions = {
            "left": side_close_fractions["left"]
            if left_distal_close_fraction is None
            else float(np.clip(float(left_distal_close_fraction), 0.0, 1.5)),
            "right": side_close_fractions["right"]
            if right_distal_close_fraction is None
            else float(np.clip(float(right_distal_close_fraction), 0.0, 1.5)),
        }
        thumb_close_fraction = clamp01(float(thumb_close_fraction))
        side_thumb_close_fractions = {
            "left": thumb_close_fraction
            if left_thumb_close_fraction is None
            else clamp01(float(left_thumb_close_fraction)),
            "right": thumb_close_fraction
            if right_thumb_close_fraction is None
            else clamp01(float(right_thumb_close_fraction)),
        }
        start_fraction = float(np.clip(float(start_fraction), 0.0, 1.5))
        proximal_start_fraction = float(
            np.clip(
                start_fraction
                if proximal_start_fraction is None
                else float(proximal_start_fraction),
                0.0,
                1.5,
            )
        )
        distal_start_fraction = float(
            np.clip(
                start_fraction
                if distal_start_fraction is None
                else float(distal_start_fraction),
                0.0,
                1.5,
            )
        )
        thumb_start_fraction = clamp01(float(thumb_start_fraction))
        thumb_joint_close_fractions = {
            0: thumb_0_close_fraction,
            1: thumb_1_close_fraction,
            2: thumb_2_close_fraction,
        }
        thumb_joint_start_fractions = {
            0: thumb_0_start_fraction,
            1: thumb_1_start_fraction,
            2: thumb_2_start_fraction,
        }
        thumb_delay = clamp01(float(thumb_close_delay_fraction))
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        for side, state, start_phase in (
            ("left", left_state, left_close_phase),
            ("right", right_state, right_close_phase),
        ):
            if str(state).lower() not in {"close", "closed"}:
                continue
            side_close_fraction = side_close_fractions[side]
            side_thumb_close_fraction = side_thumb_close_fractions[side]
            side_thumb_start_fraction = min(
                thumb_start_fraction, side_thumb_close_fraction
            )
            indices = self._extra_control_gripper_indices(side)
            if indices.size == 0:
                continue
            progress = clamp01(
                (float(phase) - float(start_phase)) / ramp_phase
            )
            finger_progress = (
                progress if thumb_delay <= 0.0 else clamp01(progress / thumb_delay)
            )
            thumb_progress = (
                progress
                if thumb_delay <= 0.0
                else clamp01(
                    (progress - thumb_delay) / max(1.0e-6, 1.0 - thumb_delay)
                )
            )
            joint_alphas = np.empty(indices.shape, dtype=np.float64)
            for local_index, control_index in enumerate(indices):
                joint_name = str(self.extra_control_dof_names[int(control_index)])
                if "_hand_thumb_" in joint_name:
                    thumb_joint_index = next(
                        (
                            index
                            for index in (0, 1, 2)
                            if f"_hand_thumb_{index}_" in joint_name
                        ),
                        None,
                    )
                    start_override = thumb_joint_start_fractions.get(
                        thumb_joint_index
                    )
                    close_override = thumb_joint_close_fractions.get(
                        thumb_joint_index
                    )
                    start_alpha = (
                        side_thumb_start_fraction
                        if start_override is None
                        else clamp01(float(start_override))
                    )
                    end_alpha = (
                        side_thumb_close_fraction
                        if close_override is None
                        else clamp01(float(close_override))
                    )
                    joint_progress = thumb_progress
                elif (
                    "_hand_index_0_" in joint_name
                    or "_hand_middle_0_" in joint_name
                ):
                    start_alpha = proximal_start_fraction
                    end_alpha = side_proximal_close_fractions[side]
                    joint_progress = finger_progress
                else:
                    start_alpha = distal_start_fraction
                    end_alpha = side_distal_close_fractions[side]
                    joint_progress = finger_progress
                joint_alphas[local_index] = start_alpha + (
                    end_alpha - start_alpha
                ) * joint_progress
            target_q[indices] = (
                (1.0 - joint_alphas) * self.extra_control_open_q[indices]
                + joint_alphas * self.extra_control_closed_q[indices]
            )
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._sync_extra_wrist_control_targets_to_reference()

    def _apply_named_gripper_preclose(
        self,
        *,
        phase: float,
        preclose_phase: float | None,
        left_close_phase: float,
        right_close_phase: float,
        active_side: str = "both",
        ramp_phase: float,
        fraction: float,
        thumb_fraction: float,
        proximal_fraction: float | None = None,
        distal_fraction: float | None = None,
        thumb_preclose_phase: float | None = None,
        thumb_ramp_phase: float | None = None,
        thumb_0_fraction: float | None = None,
        thumb_1_fraction: float | None = None,
        thumb_2_fraction: float | None = None,
    ) -> None:
        """Partially curl selected fingers during an authored motion phase."""
        normalized_side = str(active_side).strip().lower()
        if normalized_side not in {"left", "right", "both"}:
            raise ValueError(
                f"Unsupported gripper preclose active_side={active_side!r}"
            )
        finger_active = bool(
            preclose_phase is not None and float(phase) >= float(preclose_phase)
        )
        effective_thumb_phase = (
            preclose_phase if thumb_preclose_phase is None else thumb_preclose_phase
        )
        thumb_active = bool(
            effective_thumb_phase is not None
            and float(phase) >= float(effective_thumb_phase)
        )
        if not finger_active and not thumb_active:
            return
        fraction = float(np.clip(float(fraction), 0.0, 1.5))
        proximal_fraction = float(
            np.clip(
                fraction if proximal_fraction is None else float(proximal_fraction),
                0.0,
                1.5,
            )
        )
        distal_fraction = float(
            np.clip(
                fraction if distal_fraction is None else float(distal_fraction),
                0.0,
                1.5,
            )
        )
        thumb_fraction = float(np.clip(float(thumb_fraction), 0.0, 1.0))
        ramp_phase = max(0.0, float(ramp_phase))
        finger_progress = (
            1.0
            if ramp_phase <= 0.0
            else clamp01((float(phase) - float(preclose_phase)) / ramp_phase)
        ) if finger_active else 0.0
        effective_thumb_ramp = (
            ramp_phase if thumb_ramp_phase is None else max(0.0, float(thumb_ramp_phase))
        )
        thumb_progress = (
            1.0
            if effective_thumb_ramp <= 0.0
            else clamp01(
                (float(phase) - float(effective_thumb_phase))
                / effective_thumb_ramp
            )
        ) if thumb_active else 0.0
        thumb_joint_fractions = {
            0: thumb_0_fraction,
            1: thumb_1_fraction,
            2: thumb_2_fraction,
        }
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        for side, close_phase in (
            ("left", left_close_phase),
            ("right", right_close_phase),
        ):
            if normalized_side != "both" and side != normalized_side:
                continue
            if float(phase) >= float(close_phase):
                continue
            indices = self._extra_control_gripper_indices(side)
            if indices.size == 0:
                continue
            joint_alphas = np.full(
                indices.shape, distal_fraction * finger_progress
            )
            for local_index, control_index in enumerate(indices):
                joint_name = str(self.extra_control_dof_names[int(control_index)])
                if "_hand_thumb_" in joint_name:
                    thumb_joint_index = next(
                        (
                            index
                            for index in (0, 1, 2)
                            if f"_hand_thumb_{index}_" in joint_name
                        ),
                        None,
                    )
                    joint_fraction = thumb_joint_fractions.get(thumb_joint_index)
                    joint_alphas[local_index] = (
                        thumb_fraction
                        if joint_fraction is None
                        else clamp01(float(joint_fraction))
                    ) * thumb_progress
                elif (
                    "_hand_index_0_" in joint_name
                    or "_hand_middle_0_" in joint_name
                ):
                    joint_alphas[local_index] = (
                        proximal_fraction * finger_progress
                    )
            target_q[indices] = (
                (1.0 - joint_alphas) * self.extra_control_open_q[indices]
                + joint_alphas * self.extra_control_closed_q[indices]
            )
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._sync_extra_wrist_control_targets_to_reference()

    def _apply_named_gripper_release_ramp(
        self,
        *,
        phase: float,
        release_phase: float | None,
        ramp_phase: float,
    ) -> None:
        """Open both scheduled grippers gradually after load support."""

        if release_phase is None or float(phase) < float(release_phase):
            return
        ramp_phase = max(0.0, float(ramp_phase))
        if ramp_phase <= 0.0:
            return
        progress = clamp01(
            (float(phase) - float(release_phase)) / ramp_phase
        )
        closed_fraction = 1.0 - progress
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        for side in ("left", "right"):
            indices = self._extra_control_gripper_indices(side)
            if indices.size == 0:
                continue
            target_q[indices] = (
                (1.0 - closed_fraction) * self.extra_control_open_q[indices]
                + closed_fraction * self.extra_control_closed_q[indices]
            )
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._sync_extra_wrist_control_targets_to_reference()

    def _set_task10_left_index_retracted(self, fraction: float) -> None:
        """Curl only the left index so it clears a closed drawer handle."""

        if not getattr(self, "extra_control_enabled", False):
            return
        fraction = clamp01(float(fraction))
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        for joint_name in (
            "left_hand_index_0_joint",
            "left_hand_index_1_joint",
        ):
            try:
                index = list(self.extra_control_dof_names).index(joint_name)
            except ValueError:
                continue
            target_q[index] = (
                (1.0 - fraction) * self.extra_control_open_q[index]
                + fraction * self.extra_control_closed_q[index]
            )
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._sync_extra_wrist_control_targets_to_reference()

    def _parse_optional_phase_config_value(self, value: Any, default: float) -> float:
        if value is None:
            return float(default)
        return float(value)
