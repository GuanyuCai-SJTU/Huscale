"""AuxiliaryControl behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)
from humanoidverse.deploy_gripper.g1_hand_kinematics import (
    enforce_g1_inward_hand_close_targets,
)


class AuxiliaryControlMixin:
    def _initialize_extra_control(self):
        extra_cfg = OmegaConf.select(self.cfg, "robot.extra_control", default=None)
        self.extra_control_enabled = bool(extra_cfg is not None and extra_cfg.get("enabled", False))
        self.extra_control_dof_names: list[str] = []
        self.extra_control_num = 0
        self.extra_control_default_q = np.zeros(0, dtype=np.float64)
        self.extra_control_target_q = np.zeros(0, dtype=np.float64)
        self.extra_control_lower_limits = np.zeros(0, dtype=np.float64)
        self.extra_control_upper_limits = np.zeros(0, dtype=np.float64)
        self.extra_control_kp = np.zeros(0, dtype=np.float64)
        self.extra_control_kd = np.zeros(0, dtype=np.float64)
        self.extra_control_effort_limit = np.zeros(0, dtype=np.float64)
        self.extra_control_max_torque_speed = np.zeros(0, dtype=np.float64)
        self.extra_control_no_load_speed = np.zeros(0, dtype=np.float64)
        self.extra_control_open_q = np.zeros(0, dtype=np.float64)
        self.extra_control_contact_q = np.zeros(0, dtype=np.float64)
        self.extra_control_closed_q = np.zeros(0, dtype=np.float64)
        self.extra_control_open_effort_limit = np.zeros(0, dtype=np.float64)
        self.extra_control_closed_effort_limit = np.zeros(0, dtype=np.float64)
        self.extra_control_gripper_indices_by_side: dict[str, np.ndarray] = {
            "left": np.zeros(0, dtype=np.int32),
            "right": np.zeros(0, dtype=np.int32),
        }
        self.extra_control_mode = "target"

        if not self.extra_control_enabled:
            return

        self.extra_control_dof_names = list(extra_cfg.dof_names)
        self.extra_control_num = len(self.extra_control_dof_names)
        if self.extra_control_num == 0:
            self.extra_control_enabled = False
            return

        default_joint_angles = extra_cfg.default_joint_angles
        self.extra_control_default_q = np.array(
            [default_joint_angles[name] for name in self.extra_control_dof_names],
            dtype=np.float64,
        )
        self.extra_control_target_q = self.extra_control_default_q.copy()

        self.extra_control_lower_limits = np.array(extra_cfg.lower_limits, dtype=np.float64)
        self.extra_control_upper_limits = np.array(extra_cfg.upper_limits, dtype=np.float64)
        self.extra_control_kp, self.extra_control_kd = resolve_control_gains_from_config(
            self.extra_control_dof_names,
            extra_cfg.stiffness,
            extra_cfg.damping,
        )
        self.extra_control_effort_limit = np.array(extra_cfg.effort_limit_list, dtype=np.float64)
        self.extra_control_max_torque_speed = np.array(
            OmegaConf.select(extra_cfg, "max_torque_speed_list", default=[np.inf] * self.extra_control_num),
            dtype=np.float64,
        )
        self.extra_control_no_load_speed = np.array(
            OmegaConf.select(extra_cfg, "no_load_speed_list", default=[np.inf] * self.extra_control_num),
            dtype=np.float64,
        )
        self.extra_control_open_q = np.array(
            [OmegaConf.select(extra_cfg, f"open_joint_angles.{name}", default=default_joint_angles[name]) for name in self.extra_control_dof_names],
            dtype=np.float64,
        )
        self.extra_control_closed_q = np.array(
            [OmegaConf.select(extra_cfg, f"closed_joint_angles.{name}", default=default_joint_angles[name]) for name in self.extra_control_dof_names],
            dtype=np.float64,
        )
        self.extra_control_contact_q = np.array(
            [
                OmegaConf.select(
                    extra_cfg,
                    f"contact_joint_angles.{name}",
                    default=self.extra_control_closed_q[index],
                )
                for index, name in enumerate(self.extra_control_dof_names)
            ],
            dtype=np.float64,
        )
        (
            self.extra_control_contact_q,
            self.extra_control_closed_q,
        ) = enforce_g1_inward_hand_close_targets(
            self.extra_control_dof_names,
            self.extra_control_open_q,
            self.extra_control_contact_q,
            self.extra_control_closed_q,
            self.extra_control_lower_limits,
            self.extra_control_upper_limits,
        )
        self.extra_control_open_effort_limit = np.array(
            OmegaConf.select(extra_cfg, "open_effort_limit_list", default=self.extra_control_effort_limit.tolist()),
            dtype=np.float64,
        )
        self.extra_control_closed_effort_limit = np.array(
            OmegaConf.select(extra_cfg, "closed_effort_limit_list", default=self.extra_control_effort_limit.tolist()),
            dtype=np.float64,
        )
        native_sides = tuple(filter(None, (s.strip() for s in os.environ.get(
            "G1_NATIVE_INTERACTION_HAND_SIDES", ""
        ).split(","))))
        if native_sides:
            from humanoidverse.deploy_gripper.native_interaction_hand import restore_native_hand_control
            self._native_interaction_hand_control = restore_native_hand_control(self, native_sides)
            logger.info("Calibration native interaction hand control: {}", self._native_interaction_hand_control)
        self.extra_control_target_q = self._clip_extra_control_targets(self.extra_control_target_q)
        self.extra_control_gripper_indices_by_side = self._infer_extra_control_gripper_indices_by_side()
        from humanoidverse.deploy_gripper.gripper_hold_force import GripperHoldForce

        self._gripper_hold_force = GripperHoldForce(
            self.extra_control_dof_names, self.extra_control_open_q,
            self.extra_control_closed_q,
            scale=float(os.environ.get("G1_GRIPPER_HOLD_EFFORT_SCALE", "1")),
            ramp_s=float(os.environ.get("G1_GRIPPER_HOLD_RAMP_S", "0.4")),
            release_s=float(os.environ.get("G1_GRIPPER_HOLD_RELEASE_S", "0.6")),
            opening_effort_limit_nm=float(os.environ.get("G1_GRIPPER_OPEN_EFFORT_LIMIT_NM", "0")),
        )
        logger.info(
            "Physical post-close holding effort: scale={}, ramp_s={}, release_s={}; "
            "release follows applied reference opening progress; flexion only, "
            "unchanged reference/gains/wrists/thumb_0; opening-direction cap={} Nm (0=disabled).",
            self._gripper_hold_force.scale, self._gripper_hold_force.ramp_s,
            self._gripper_hold_force.release_s,
            self._gripper_hold_force.opening_effort_limit_nm,
        )
        logger.info(
            "Extra control gripper groups: left={} right={}".format(
                self.extra_control_gripper_indices_by_side["left"].tolist(),
                self.extra_control_gripper_indices_by_side["right"].tolist(),
            )
        )

    def _infer_extra_control_gripper_indices_by_side(self) -> dict[str, np.ndarray]:
        groups: dict[str, list[int]] = {"left": [], "right": []}
        for index, name in enumerate(getattr(self, "extra_control_dof_names", [])):
            normalized = str(name).strip().lower()
            is_gripper_joint = "gripper" in normalized or ("hand" in normalized and "wrist" not in normalized)
            if not is_gripper_joint:
                continue
            if normalized.startswith("left_") or normalized.endswith("_left") or normalized.startswith("l_"):
                groups["left"].append(index)
            elif normalized.startswith("right_") or normalized.endswith("_right") or normalized.startswith("r_"):
                groups["right"].append(index)

        if not groups["left"] and not groups["right"] and self.extra_control_num >= 2:
            groups["left"].append(0)
            groups["right"].append(1)

        return {
            side: np.asarray(indices, dtype=np.int32)
            for side, indices in groups.items()
        }

    def _extra_control_gripper_indices(self, side: str | None = None) -> np.ndarray:
        groups = getattr(self, "extra_control_gripper_indices_by_side", None)
        if groups is None:
            return np.zeros(0, dtype=np.int32)
        if side is None:
            indices = [
                *groups.get("left", np.zeros(0, dtype=np.int32)).tolist(),
                *groups.get("right", np.zeros(0, dtype=np.int32)).tolist(),
            ]
            return np.asarray(indices, dtype=np.int32)
        normalized = str(side).strip().lower()
        return groups.get(normalized, np.zeros(0, dtype=np.int32))

    @staticmethod
    def _wrist_pid_side_axis(joint_name: str) -> tuple[str | None, str | None]:
        normalized = str(joint_name).strip().lower()
        side = None
        if "left" in normalized or normalized.endswith("_left"):
            side = "left"
        elif "right" in normalized or normalized.endswith("_right"):
            side = "right"

        axis = None
        if "roll" in normalized:
            axis = "roll"
        elif "pitch" in normalized:
            axis = "pitch"
        elif "yaw" in normalized:
            axis = "yaw"
        return side, axis

    def _initialize_wrist_reference_pid(self):
        cfg = OmegaConf.select(self.cfg, "deploy.wrist_reference_pid", default=None)
        default_joint_names = [
            "wristYaw_Left",
            "wristPitch_Left",
            "wristRoll_Left",
            "wristYaw_Right",
            "wristPitch_Right",
            "wristRoll_Right",
        ]
        joint_name_aliases = {
            "wristYaw_Left": ["left_wrist_yaw_joint"],
            "wristPitch_Left": ["left_wrist_pitch_joint"],
            "wristRoll_Left": ["left_wrist_roll_joint"],
            "wristYaw_Right": ["right_wrist_yaw_joint"],
            "wristPitch_Right": ["right_wrist_pitch_joint"],
            "wristRoll_Right": ["right_wrist_roll_joint"],
        }
        self.current_ref_joint_pos = self.dof_init_pose.copy()
        self.current_ref_joint_vel = np.zeros(self.num_dofs, dtype=np.float64)
        self.wrist_reference_pid_enabled = False
        self.wrist_reference_pid_has_reference = False
        self.wrist_reference_pid_joint_names: list[str] = []
        self.wrist_reference_pid_joint_indices = np.zeros(0, dtype=np.int32)
        self.wrist_reference_pid_policy_entry_indices = np.zeros(0, dtype=np.int32)
        self.wrist_reference_pid_policy_joint_indices = np.zeros(0, dtype=np.int32)
        self.wrist_reference_pid_extra_entry_indices = np.zeros(0, dtype=np.int32)
        self.wrist_reference_pid_extra_joint_indices = np.zeros(0, dtype=np.int32)
        self.wrist_reference_pid_entry_control_spaces: list[str] = []
        self.wrist_reference_pid_extra_entries_by_side_axis: dict[str, dict[str, int]] = {
            "left": {},
            "right": {},
        }
        self.wrist_reference_pid_kp = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_ki = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_kd = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_integral_limit = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_integral = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_last_error = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_last_tau = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_ref_q = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_ref_dq = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_default_q = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_active_stages = {"always"}
        self.wrist_reference_pid_ramp_steps = 1
        self.wrist_reference_pid_world_frame_tracking_enabled = False
        self.wrist_reference_pid_site_tracking_enabled = False
        self.wrist_reference_pid_site_tracking_position_weight = 1.0
        self.wrist_reference_pid_site_tracking_rotation_length_m = 0.12
        self.wrist_reference_pid_site_tracking_iterations = 8
        self.wrist_reference_pid_site_tracking_damping = 2.5e-4
        self.wrist_reference_pid_site_tracking_max_solver_step_rad = 0.06
        self.wrist_reference_pid_site_tracking_max_target_speed_rad_s = 0.75
        self.wrist_reference_pid_site_tracking_pick_activation_phase = 0.0
        self._wrist_site_tracking_reference_data = None
        self._wrist_site_tracking_live_data = None
        self._wrist_site_tracking_last_target_q = np.zeros(0, dtype=np.float64)
        self._wrist_site_tracking_update_count = 0
        self._wrist_site_tracking_warned_sides: set[str] = set()
        self.wrist_site_tracking_diagnostics: dict[str, dict[str, float]] = {}
        self.wrist_reference_pid_target_offset = np.zeros(0, dtype=np.float64)
        self.wrist_reference_pid_target_offset_activation_phase = 0.0
        self.wrist_reference_pid_target_offset_ramp_phase = 0.0
        self.wrist_reference_pid_logged_active = False

        if cfg is None or not config_bool(cfg.get("enabled", False)):
            return

        joint_names = list(cfg.get("joint_names", default_joint_names))
        policy_entry_indices: list[int] = []
        policy_joint_indices: list[int] = []
        extra_entry_indices: list[int] = []
        extra_joint_indices: list[int] = []
        default_targets: list[float] = []
        base_kp_values: list[float] = []
        base_kd_values: list[float] = []
        missing_names = []
        resolved_joint_names = []
        entry_control_spaces: list[str] = []
        extra_entries_by_side_axis: dict[str, dict[str, int]] = {"left": {}, "right": {}}
        extra_names = list(getattr(self, "extra_control_dof_names", []))
        for joint_name in joint_names:
            resolved_name = joint_name
            candidates = [joint_name, *joint_name_aliases.get(joint_name, [])]
            for candidate in candidates:
                if candidate in self.dof_names or candidate in extra_names:
                    resolved_name = candidate
                    break
            entry_index = len(resolved_joint_names)
            if resolved_name in self.dof_names:
                joint_index = self.dof_names.index(resolved_name)
                policy_entry_indices.append(entry_index)
                policy_joint_indices.append(joint_index)
                default_targets.append(float(self.dof_init_pose[joint_index]))
                base_kp_values.append(float(self.actuator_kp[joint_index]))
                base_kd_values.append(float(self.actuator_kd[joint_index]))
                entry_control_spaces.append("policy")
            elif resolved_name in extra_names:
                joint_index = extra_names.index(resolved_name)
                extra_entry_indices.append(entry_index)
                extra_joint_indices.append(joint_index)
                default_targets.append(float(self.extra_control_target_q[joint_index]))
                base_kp_values.append(float(self.extra_control_kp[joint_index]))
                base_kd_values.append(float(self.extra_control_kd[joint_index]))
                entry_control_spaces.append("extra")
                side, axis = self._wrist_pid_side_axis(resolved_name)
                if side in extra_entries_by_side_axis and axis is not None:
                    extra_entries_by_side_axis[side][axis] = entry_index
            else:
                missing_names.append(joint_name)
                continue
            resolved_joint_names.append(resolved_name)
        if missing_names:
            raise ValueError(
                "Wrist reference PID joints are missing from policy dof_names and extra_control.dof_names: "
                f"{missing_names}"
            )
        if not resolved_joint_names:
            logger.warning("Wrist reference PID was enabled but no valid wrist joints were resolved; disabling it.")
            return

        count = len(resolved_joint_names)
        base_kp = np.asarray(base_kp_values, dtype=np.float64)
        base_kd = np.asarray(base_kd_values, dtype=np.float64)

        self.wrist_reference_pid_joint_names = resolved_joint_names
        self.wrist_reference_pid_joint_indices = np.asarray(policy_joint_indices, dtype=np.int32)
        self.wrist_reference_pid_policy_entry_indices = np.asarray(policy_entry_indices, dtype=np.int32)
        self.wrist_reference_pid_policy_joint_indices = np.asarray(policy_joint_indices, dtype=np.int32)
        self.wrist_reference_pid_extra_entry_indices = np.asarray(extra_entry_indices, dtype=np.int32)
        self.wrist_reference_pid_extra_joint_indices = np.asarray(extra_joint_indices, dtype=np.int32)
        self.wrist_reference_pid_entry_control_spaces = entry_control_spaces
        self.wrist_reference_pid_extra_entries_by_side_axis = extra_entries_by_side_axis
        self.wrist_reference_pid_active_stages = {
            str(stage) for stage in cfg.get("active_stages", ["always"])
        }
        if not self.wrist_reference_pid_active_stages:
            self.wrist_reference_pid_active_stages = {"always"}
        self.wrist_reference_pid_ramp_steps = max(1, int(cfg.get("ramp_steps", 1)))
        self.wrist_reference_pid_world_frame_tracking_enabled = config_bool(
            cfg.get("world_frame_tracking_enabled", False)
        )
        self.wrist_reference_pid_site_tracking_enabled = config_bool(
            cfg.get("site_tracking_enabled", False)
        )
        self.wrist_reference_pid_site_tracking_position_weight = max(
            0.0, float(cfg.get("site_tracking_position_weight", 1.0) or 0.0)
        )
        self.wrist_reference_pid_site_tracking_rotation_length_m = max(
            0.0, float(cfg.get("site_tracking_rotation_length_m", 0.12) or 0.0)
        )
        self.wrist_reference_pid_site_tracking_iterations = max(
            1, int(cfg.get("site_tracking_iterations", 8) or 8)
        )
        self.wrist_reference_pid_site_tracking_damping = max(
            1e-9, float(cfg.get("site_tracking_damping", 2.5e-4) or 2.5e-4)
        )
        self.wrist_reference_pid_site_tracking_max_solver_step_rad = max(
            1e-6,
            float(cfg.get("site_tracking_max_solver_step_rad", 0.06) or 0.06),
        )
        self.wrist_reference_pid_site_tracking_max_target_speed_rad_s = max(
            1e-6,
            float(cfg.get("site_tracking_max_target_speed_rad_s", 0.75) or 0.75),
        )
        self.wrist_reference_pid_site_tracking_pick_activation_phase = clamp01(
            float(cfg.get("site_tracking_pick_activation_phase", 0.0) or 0.0)
        )
        self.wrist_reference_pid_kp = _resolve_numeric_config_array(
            cfg.get("kp", None),
            count,
            default=base_kp,
            field_name="deploy.wrist_reference_pid.kp",
        )
        self.wrist_reference_pid_ki = _resolve_numeric_config_array(
            cfg.get("ki", 0.0),
            count,
            default=0.0,
            field_name="deploy.wrist_reference_pid.ki",
        )
        self.wrist_reference_pid_kd = _resolve_numeric_config_array(
            cfg.get("kd", None),
            count,
            default=base_kd,
            field_name="deploy.wrist_reference_pid.kd",
        )
        self.wrist_reference_pid_integral_limit = _resolve_numeric_config_array(
            cfg.get("integral_limit", 0.25),
            count,
            default=0.25,
            field_name="deploy.wrist_reference_pid.integral_limit",
        )
        self.wrist_reference_pid_target_offset = _resolve_numeric_config_array(
            cfg.get("target_offset", None),
            count,
            default=0.0,
            field_name="deploy.wrist_reference_pid.target_offset",
        )
        self.wrist_reference_pid_target_offset_activation_phase = clamp01(
            float(cfg.get("target_offset_activation_phase", 0.0) or 0.0)
        )
        self.wrist_reference_pid_target_offset_ramp_phase = max(
            0.0, float(cfg.get("target_offset_ramp_phase", 0.0) or 0.0)
        )
        self.wrist_reference_pid_integral = np.zeros(count, dtype=np.float64)
        self.wrist_reference_pid_last_error = np.zeros(count, dtype=np.float64)
        self.wrist_reference_pid_last_tau = np.zeros(count, dtype=np.float64)
        self.wrist_reference_pid_default_q = np.asarray(default_targets, dtype=np.float64)
        self.wrist_reference_pid_ref_q = self.wrist_reference_pid_default_q.copy()
        self.wrist_reference_pid_ref_dq = np.zeros(count, dtype=np.float64)
        self._wrist_site_tracking_last_target_q = np.full(count, np.nan, dtype=np.float64)
        self.wrist_reference_pid_enabled = True
        logger.info(
            "Enabled wrist reference PID on joints {} | spaces={} kp={} ki={} kd={} active_stages={} world_frame_tracking={} site_tracking={}".format(
                self.wrist_reference_pid_joint_names,
                self.wrist_reference_pid_entry_control_spaces,
                np.round(self.wrist_reference_pid_kp, 3).tolist(),
                np.round(self.wrist_reference_pid_ki, 3).tolist(),
                np.round(self.wrist_reference_pid_kd, 3).tolist(),
                sorted(self.wrist_reference_pid_active_stages),
                self.wrist_reference_pid_world_frame_tracking_enabled,
                self.wrist_reference_pid_site_tracking_enabled,
            )
        )

    def _apply_wrist_reference_pid_target_offset(self):
        """Apply a smooth, task-configurable calibration after retargeting."""

        offset = getattr(
            self,
            "wrist_reference_pid_target_offset",
            np.zeros(0, dtype=np.float64),
        )
        if offset.size == 0 or not np.any(offset):
            return
        phase = clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
        activation = float(
            getattr(
                self,
                "wrist_reference_pid_target_offset_activation_phase",
                0.0,
            )
        )
        ramp = float(
            getattr(self, "wrist_reference_pid_target_offset_ramp_phase", 0.0)
        )
        if phase < activation:
            return
        alpha = 1.0 if ramp <= 0.0 else clamp01((phase - activation) / ramp)
        self.wrist_reference_pid_ref_q += alpha * offset
        if getattr(self, "extra_control_enabled", False):
            entry_indices = self.wrist_reference_pid_extra_entry_indices
            joint_indices = self.wrist_reference_pid_extra_joint_indices
            self.wrist_reference_pid_ref_q[entry_indices] = np.clip(
                self.wrist_reference_pid_ref_q[entry_indices],
                self.extra_control_lower_limits[joint_indices],
                self.extra_control_upper_limits[joint_indices],
            )

    def _reset_wrist_reference_pid_state(self, *, clear_reference: bool = False):
        if not hasattr(self, "wrist_reference_pid_integral"):
            return
        if self.wrist_reference_pid_integral.size > 0:
            self.wrist_reference_pid_integral[:] = 0.0
            self.wrist_reference_pid_last_error[:] = 0.0
            self.wrist_reference_pid_last_tau[:] = 0.0
        self.wrist_reference_pid_logged_active = False
        if clear_reference:
            self.wrist_reference_pid_has_reference = False
            if self.wrist_reference_pid_ref_q.size > 0:
                self.wrist_reference_pid_ref_q[:] = self.wrist_reference_pid_default_q
                self.wrist_reference_pid_ref_dq[:] = 0.0

    def _load_active_motion_extra_dof_reference(self, motion_file: str | Path) -> None:
        """Load wrist references omitted from the policy MotionLib DoF vector."""
        self._active_motion_extra_dof_reference = None
        self._active_motion_gripper_reference = None
        embedded_gripper_enabled = config_bool(
            os.environ.get("G1_MOTION_EMBEDDED_GRIPPER_REFERENCE_ENABLED", False)
        )
        if not getattr(self, "wrist_reference_pid_enabled", False) and not (
            embedded_gripper_enabled
            and getattr(self, "extra_control_enabled", False)
        ):
            return
        try:
            payload = joblib.load(self._resolve_runtime_path(motion_file))
            _motion_key, motion = self._motion_dict_from_joblib_payload(payload)
        except Exception as exc:
            logger.warning("Could not inspect motion extra-DoF references from {}: {}", motion_file, exc)
            return

        fps = float(motion.get("fps", 0.0) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            logger.warning(
                "Ignoring active-motion auxiliary references with invalid fps={} in {}",
                fps,
                motion_file,
            )
            return
        if embedded_gripper_enabled and getattr(
            self, "extra_control_enabled", False
        ):
            gripper_target = np.asarray(
                motion.get("gripper_target", np.zeros((0, 2))),
                dtype=np.float64,
            )
            motion_frames = int(
                np.asarray(motion.get("root_trans_offset", np.zeros((0, 3)))).shape[0]
            )
            if gripper_target.shape != (motion_frames, 2):
                raise ValueError(
                    "Embedded MotionLib gripper_target must have shape "
                    f"({motion_frames}, 2), got {gripper_target.shape} in {motion_file}"
                )
            if not np.isfinite(gripper_target).all() or np.any(
                (gripper_target < 0.0) | (gripper_target > 1.0)
            ):
                raise ValueError(
                    "Embedded MotionLib gripper_target must be finite and in [0, 1]"
                )
            self._active_motion_gripper_reference = {
                "values": gripper_target.copy(),
                "fps": fps,
                "task_id": str(motion.get("task_id", "")),
                "motion_file": str(self._resolve_runtime_path(motion_file)),
            }
            logger.info(
                "Loaded embedded physical gripper reference: task={} frames={} fps={:.3f}",
                str(motion.get("task_id", "")),
                motion_frames,
                fps,
            )

        if not getattr(self, "wrist_reference_pid_enabled", False):
            return

        raw_names = motion.get("extra_dof_names", [])
        if raw_names is None:
            raw_names = []
        names = [str(name) for name in list(raw_names)]
        values = np.asarray(motion.get("extra_dof", np.zeros((0, 0))), dtype=np.float64)
        if not names or values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(names):
            return
        if not np.isfinite(values).all():
            logger.warning("Ignoring non-finite motion extra-DoF references in {}", motion_file)
            return

        name_to_col = {name: idx for idx, name in enumerate(names)}
        entry_indices: list[int] = []
        value_columns: list[int] = []
        resolved_names: list[str] = []
        for entry_index, joint_name in enumerate(getattr(self, "wrist_reference_pid_joint_names", [])):
            column = name_to_col.get(str(joint_name))
            if column is None:
                continue
            entry_indices.append(int(entry_index))
            value_columns.append(int(column))
            resolved_names.append(str(joint_name))
        if not entry_indices:
            return

        self._active_motion_extra_dof_reference = {
            "values": values[:, value_columns].copy(),
            "entry_indices": np.asarray(entry_indices, dtype=np.int32),
            "fps": fps,
            "joint_names": resolved_names,
            "motion_file": str(self._resolve_runtime_path(motion_file)),
        }
        logger.info(
            "Loaded direct extra-DoF motion references for wrist PID: joints={} frames={} fps={:.3f}",
            resolved_names,
            int(values.shape[0]),
            fps,
        )

    def _update_active_motion_gripper_reference(self) -> bool:
        """Sample the immutable two-hand closure reference on motion time."""

        reference = getattr(self, "_active_motion_gripper_reference", None)
        if not isinstance(reference, dict) or not getattr(
            self, "extra_control_enabled", False
        ):
            return False
        values = np.asarray(reference.get("values"), dtype=np.float64)
        fps = float(reference.get("fps", 0.0) or 0.0)
        if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] < 1 or fps <= 0.0:
            return False

        frame_pos = float(
            np.clip(
                self._current_motion_reference_time_s() * fps,
                0.0,
                float(values.shape[0] - 1),
            )
        )
        frame0 = int(np.floor(frame_pos))
        frame1 = min(frame0 + 1, values.shape[0] - 1)
        alpha = frame_pos - float(frame0)
        closure = np.clip(
            (1.0 - alpha) * values[frame0] + alpha * values[frame1],
            0.0,
            1.0,
        )
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        for side_index, side in enumerate(("left", "right")):
            indices = self._extra_control_gripper_indices(side)
            if indices.size == 0:
                continue
            target_q[indices] = (
                (1.0 - closure[side_index]) * self.extra_control_open_q[indices]
                + closure[side_index] * self.extra_control_closed_q[indices]
            )
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._groot_spatial_gripper_closed = closure.astype(np.float32, copy=True)
        self.extra_control_mode = "motion_reference"
        return True

    def _update_wrist_reference_pid_targets_from_extra_dof(self) -> bool:
        reference = getattr(self, "_active_motion_extra_dof_reference", None)
        if not isinstance(reference, dict):
            return False
        values = np.asarray(reference.get("values"), dtype=np.float64)
        entry_indices = np.asarray(reference.get("entry_indices"), dtype=np.int32)
        fps = float(reference.get("fps", 0.0) or 0.0)
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != entry_indices.size or fps <= 0.0:
            return False

        time_s = self._current_motion_reference_time_s()
        frame_pos = float(np.clip(time_s * fps, 0.0, float(values.shape[0] - 1)))
        frame0 = int(np.floor(frame_pos))
        frame1 = min(frame0 + 1, values.shape[0] - 1)
        alpha = frame_pos - float(frame0)
        ref_q = (1.0 - alpha) * values[frame0] + alpha * values[frame1]
        ref_dq = (values[frame1] - values[frame0]) * fps if frame1 > frame0 else np.zeros_like(ref_q)
        self.wrist_reference_pid_ref_q[entry_indices] = ref_q
        self.wrist_reference_pid_ref_dq[entry_indices] = ref_dq
        return True

    def _retarget_extra_wrist_reference_to_live_parent(
        self,
        ref_body_rot_extend: torch.Tensor | None,
    ) -> bool:
        """Re-express an authored world wrist pose from the live elbow frame."""
        if (
            not getattr(
                self,
                "wrist_reference_pid_world_frame_tracking_enabled",
                False,
            )
            or ref_body_rot_extend is None
            or not hasattr(self, "rigid_body_name_to_extend_index")
        ):
            return False
        get_body_state = getattr(self, "get_body_world_state", None)
        if not callable(get_body_state):
            return False
        ref_rot_np = ref_body_rot_extend.detach().cpu().numpy()
        if ref_rot_np.ndim == 3:
            ref_rot_np = ref_rot_np[0]
        if ref_rot_np.ndim != 2 or ref_rot_np.shape[-1] != 4:
            return False

        updated = False
        entries_by_side = getattr(
            self,
            "wrist_reference_pid_extra_entries_by_side_axis",
            {},
        )
        for side in ("left", "right"):
            entries = entries_by_side.get(side, {})
            if not all(axis in entries for axis in ("roll", "pitch", "yaw")):
                continue
            parent_index = self.rigid_body_name_to_extend_index.get(
                f"{side}_elbow_link"
            )
            if parent_index is None or int(parent_index) >= ref_rot_np.shape[0]:
                continue
            reference_parent_quat_xyzw = np.asarray(
                ref_rot_np[int(parent_index)], dtype=np.float64
            )
            live_parent_state = get_body_state(f"{side}_elbow_link")
            if not isinstance(live_parent_state, dict):
                continue
            live_parent_quat_wxyz = np.asarray(
                live_parent_state.get("quaternion_wxyz"), dtype=np.float64
            )
            if (
                reference_parent_quat_xyzw.shape != (4,)
                or live_parent_quat_wxyz.shape != (4,)
                or not np.isfinite(reference_parent_quat_xyzw).all()
                or not np.isfinite(live_parent_quat_wxyz).all()
                or np.linalg.norm(reference_parent_quat_xyzw) <= 1e-8
                or np.linalg.norm(live_parent_quat_wxyz) <= 1e-8
            ):
                continue

            authored_angles = np.asarray(
                [
                    self.wrist_reference_pid_ref_q[int(entries[axis])]
                    for axis in ("roll", "pitch", "yaw")
                ],
                dtype=np.float64,
            )
            reference_parent_rotation = sRot.from_quat(
                reference_parent_quat_xyzw
                / np.linalg.norm(reference_parent_quat_xyzw)
            )
            authored_relative_rotation = sRot.from_euler(
                "XYZ", authored_angles, degrees=False
            )
            desired_world_rotation = (
                reference_parent_rotation * authored_relative_rotation
            )
            live_parent_quat_xyzw = (
                live_parent_quat_wxyz[[1, 2, 3, 0]]
                / np.linalg.norm(live_parent_quat_wxyz)
            )
            live_parent_rotation = sRot.from_quat(live_parent_quat_xyzw)
            live_relative_rotation = (
                live_parent_rotation.inv() * desired_world_rotation
            )
            live_angles = live_relative_rotation.as_euler("XYZ", degrees=False)
            for axis, value in zip(
                ("roll", "pitch", "yaw"), live_angles, strict=True
            ):
                entry_index = int(entries[axis])
                self.wrist_reference_pid_ref_q[entry_index] = float(value)
                self.wrist_reference_pid_ref_dq[entry_index] = 0.0
            updated = True

        if updated and getattr(self, "extra_control_enabled", False):
            entry_indices = self.wrist_reference_pid_extra_entry_indices
            joint_indices = self.wrist_reference_pid_extra_joint_indices
            self.wrist_reference_pid_ref_q[entry_indices] = np.clip(
                self.wrist_reference_pid_ref_q[entry_indices],
                self.extra_control_lower_limits[joint_indices],
                self.extra_control_upper_limits[joint_indices],
            )
        return updated

    def _retarget_extra_wrist_reference_to_live_gripper_sites(
        self,
        ref_joint_pos_np: np.ndarray,
    ) -> bool:
        """Solve wrist targets using the physical MJCF kinematic chain.

        FK with the reference policy joints and authored wrist angles produces
        the desired gripper-center pose. A second FK state starts from the live
        tracked robot and changes only its three wrist joints. This avoids any
        assumption that the motion-source and physical shoulder axes match.
        """
        if not getattr(self, "wrist_reference_pid_site_tracking_enabled", False):
            return False
        state = getattr(self, "_pick_place_sequence", None)
        stage = str(state.get("stage", "")) if isinstance(state, dict) else ""
        if (
            stage in {"warmup_to_pick", "stabilize_pick_motion"}
            or (
                stage == "track_pick_motion"
                and float(getattr(self, "ref_motion_phase", 0.0))
                < self.wrist_reference_pid_site_tracking_pick_activation_phase
            )
        ):
            return False
        if not getattr(self, "extra_control_enabled", False):
            return False
        if not hasattr(self, "model") or not hasattr(self, "data"):
            return False

        entries_by_side = getattr(
            self, "wrist_reference_pid_extra_entries_by_side_axis", {}
        )
        if not any(entries_by_side.get(side) for side in ("left", "right")):
            return False

        if self._wrist_site_tracking_reference_data is None:
            self._wrist_site_tracking_reference_data = mujoco.MjData(self.model)
        if self._wrist_site_tracking_live_data is None:
            self._wrist_site_tracking_live_data = mujoco.MjData(self.model)
        reference_data = self._wrist_site_tracking_reference_data
        live_data = self._wrist_site_tracking_live_data

        reference_data.qpos[:] = self.data.qpos
        reference_data.qvel[:] = 0.0
        reference_data.qpos[np.asarray(self.control_qpos_indices, dtype=np.int32)] = (
            ref_joint_pos_np
        )
        entry_to_extra_joint = {
            int(entry_index): int(joint_index)
            for entry_index, joint_index in zip(
                self.wrist_reference_pid_extra_entry_indices,
                self.wrist_reference_pid_extra_joint_indices,
            )
        }
        for entry_index, extra_joint_index in entry_to_extra_joint.items():
            reference_data.qpos[
                int(self.extra_control_qpos_indices[extra_joint_index])
            ] = self.wrist_reference_pid_ref_q[entry_index]
        mujoco.mj_forward(self.model, reference_data)

        live_data.qpos[:] = self.data.qpos
        live_data.qvel[:] = 0.0
        position_weight = self.wrist_reference_pid_site_tracking_position_weight
        rotation_length = self.wrist_reference_pid_site_tracking_rotation_length_m
        damping = self.wrist_reference_pid_site_tracking_damping
        max_step = self.wrist_reference_pid_site_tracking_max_solver_step_rad
        max_target_speed = (
            self.wrist_reference_pid_site_tracking_max_target_speed_rad_s
        )
        dt = max(1e-6, float(getattr(self, "dt", 0.02)))
        updated = False
        diagnostics: dict[str, dict[str, float]] = {}

        for side in ("left", "right"):
            entries = entries_by_side.get(side, {})
            if not all(axis in entries for axis in ("roll", "pitch", "yaw")):
                continue
            site_name = f"{side}_gripper_center"
            site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, site_name
            )
            if site_id < 0:
                if side not in self._wrist_site_tracking_warned_sides:
                    logger.warning(
                        "Wrist site tracking disabled for {}: site '{}' is missing",
                        side,
                        site_name,
                    )
                    self._wrist_site_tracking_warned_sides.add(side)
                continue

            ordered_entries = np.asarray(
                [int(entries[axis]) for axis in ("roll", "pitch", "yaw")],
                dtype=np.int32,
            )
            extra_joint_indices = np.asarray(
                [entry_to_extra_joint[int(entry)] for entry in ordered_entries],
                dtype=np.int32,
            )
            qpos_indices = np.asarray(self.extra_control_qpos_indices, dtype=np.int32)[
                extra_joint_indices
            ]
            qvel_indices = np.asarray(self.extra_control_qvel_indices, dtype=np.int32)[
                extra_joint_indices
            ]
            target_position = np.asarray(
                reference_data.site_xpos[site_id], dtype=np.float64
            ).copy()
            target_rotation = np.asarray(
                reference_data.site_xmat[site_id], dtype=np.float64
            ).reshape(3, 3).copy()

            jac_pos = np.zeros((3, self.model.nv), dtype=np.float64)
            jac_rot = np.zeros((3, self.model.nv), dtype=np.float64)
            for _ in range(self.wrist_reference_pid_site_tracking_iterations):
                mujoco.mj_forward(self.model, live_data)
                current_position = np.asarray(
                    live_data.site_xpos[site_id], dtype=np.float64
                )
                current_rotation = np.asarray(
                    live_data.site_xmat[site_id], dtype=np.float64
                ).reshape(3, 3)
                position_error = target_position - current_position
                rotation_error = sRot.from_matrix(
                    target_rotation @ current_rotation.T
                ).as_rotvec()
                error = np.concatenate(
                    (position_weight * position_error, rotation_length * rotation_error)
                )
                jac_pos.fill(0.0)
                jac_rot.fill(0.0)
                mujoco.mj_jacSite(
                    self.model, live_data, jac_pos, jac_rot, site_id
                )
                jacobian = np.vstack(
                    (
                        position_weight * jac_pos[:, qvel_indices],
                        rotation_length * jac_rot[:, qvel_indices],
                    )
                )
                normal = jacobian @ jacobian.T + damping * np.eye(6)
                try:
                    delta = jacobian.T @ np.linalg.solve(normal, error)
                except np.linalg.LinAlgError:
                    delta = jacobian.T @ np.linalg.lstsq(
                        normal, error, rcond=None
                    )[0]
                delta_norm = float(np.linalg.norm(delta))
                if delta_norm > max_step:
                    delta *= max_step / delta_norm
                live_data.qpos[qpos_indices] += delta
                live_data.qpos[qpos_indices] = np.clip(
                    live_data.qpos[qpos_indices],
                    self.extra_control_lower_limits[extra_joint_indices],
                    self.extra_control_upper_limits[extra_joint_indices],
                )

            mujoco.mj_forward(self.model, live_data)
            solved_q = np.asarray(live_data.qpos[qpos_indices], dtype=np.float64)
            previous_q = self._wrist_site_tracking_last_target_q[ordered_entries]
            unset = ~np.isfinite(previous_q)
            if np.any(unset):
                current_q = np.asarray(self.data.qpos[qpos_indices], dtype=np.float64)
                previous_q = np.where(unset, current_q, previous_q)
            max_change = max_target_speed * dt
            commanded_q = previous_q + np.clip(
                solved_q - previous_q, -max_change, max_change
            )
            commanded_q = np.clip(
                commanded_q,
                self.extra_control_lower_limits[extra_joint_indices],
                self.extra_control_upper_limits[extra_joint_indices],
            )
            self.wrist_reference_pid_ref_q[ordered_entries] = commanded_q
            self.wrist_reference_pid_ref_dq[ordered_entries] = (
                commanded_q - previous_q
            ) / dt
            self._wrist_site_tracking_last_target_q[ordered_entries] = commanded_q

            achieved_position = np.asarray(
                live_data.site_xpos[site_id], dtype=np.float64
            )
            achieved_rotation = np.asarray(
                live_data.site_xmat[site_id], dtype=np.float64
            ).reshape(3, 3)
            diagnostics[side] = {
                "position_error_m": float(
                    np.linalg.norm(target_position - achieved_position)
                ),
                "orientation_error_deg": float(
                    np.degrees(
                        np.linalg.norm(
                            sRot.from_matrix(
                                target_rotation @ achieved_rotation.T
                            ).as_rotvec()
                        )
                    )
                ),
            }
            updated = True

        self.wrist_site_tracking_diagnostics = diagnostics
        self._wrist_site_tracking_update_count += 1
        if updated and self._wrist_site_tracking_update_count % 250 == 1:
            logger.info("MJCF wrist-site tracking residuals: {}", diagnostics)
        return updated

    def _update_extra_wrist_reference_pid_targets_from_body_rotations(
        self,
        ref_body_rot_extend: torch.Tensor | None,
    ) -> bool:
        if ref_body_rot_extend is None:
            return False
        extra_entries_by_side_axis = getattr(self, "wrist_reference_pid_extra_entries_by_side_axis", {})
        if not any(extra_entries_by_side_axis.get(side) for side in ("left", "right")):
            return False
        if not getattr(self, "_is_g1_hand", False):
            return False
        if not hasattr(self, "rigid_body_name_to_extend_index"):
            return False

        ref_rot_np = ref_body_rot_extend.detach().cpu().numpy()
        if ref_rot_np.ndim == 3:
            ref_rot_np = ref_rot_np[0]
        if ref_rot_np.ndim != 2 or ref_rot_np.shape[-1] != 4:
            return False

        updated = False
        for side in ("left", "right"):
            entries = extra_entries_by_side_axis.get(side, {})
            if not entries:
                continue
            hand_index = self.rigid_body_name_to_extend_index.get(f"{side}_hand_link")
            parent_index = self.rigid_body_name_to_extend_index.get(f"{side}_elbow_link")
            if hand_index is None or parent_index is None:
                continue
            if hand_index >= ref_rot_np.shape[0] or parent_index >= ref_rot_np.shape[0]:
                continue

            target_center_quat_xyzw = np.asarray(ref_rot_np[int(hand_index)], dtype=np.float64)
            parent_quat_xyzw = np.asarray(ref_rot_np[int(parent_index)], dtype=np.float64)
            if (
                not np.isfinite(target_center_quat_xyzw).all()
                or not np.isfinite(parent_quat_xyzw).all()
                or np.linalg.norm(target_center_quat_xyzw) < 1e-8
                or np.linalg.norm(parent_quat_xyzw) < 1e-8
            ):
                continue

            # G1 motion refs store the Kimodo hand/wrist target frame directly
            # in the virtual hand-link rotation.  Treating that frame as a
            # gripper-center frame adds an extra fixed gripper transform and
            # twists the default wrist sideways.
            target_wrist_quat_wxyz = quat_xyzw_to_wxyz(target_center_quat_xyzw)
            target_wrist_quat_xyzw = np.asarray(quat_wxyz_to_xyzw(target_wrist_quat_wxyz), dtype=np.float64)
            parent_rot = sRot.from_quat(parent_quat_xyzw / np.linalg.norm(parent_quat_xyzw))
            wrist_rot = sRot.from_quat(target_wrist_quat_xyzw / np.linalg.norm(target_wrist_quat_xyzw))
            rel_rot = parent_rot.inv() * wrist_rot
            roll, pitch, yaw = rel_rot.as_euler("XYZ", degrees=False)
            angle_by_axis = {
                "roll": float(roll),
                "pitch": float(pitch),
                "yaw": float(yaw),
            }
            for axis, entry_index in entries.items():
                self.wrist_reference_pid_ref_q[int(entry_index)] = angle_by_axis[axis]
                self.wrist_reference_pid_ref_dq[int(entry_index)] = 0.0
                updated = True
        if updated and getattr(self, "extra_control_enabled", False):
            entry_indices = self.wrist_reference_pid_extra_entry_indices
            joint_indices = self.wrist_reference_pid_extra_joint_indices
            self.wrist_reference_pid_ref_q[entry_indices] = np.clip(
                self.wrist_reference_pid_ref_q[entry_indices],
                self.extra_control_lower_limits[joint_indices],
                self.extra_control_upper_limits[joint_indices],
            )
        return updated

    def _sync_extra_wrist_control_targets_to_reference(self) -> None:
        if not getattr(self, "extra_control_enabled", False):
            return
        if not getattr(self, "wrist_reference_pid_has_reference", False):
            return
        entry_indices = getattr(self, "wrist_reference_pid_extra_entry_indices", np.zeros(0, dtype=np.int32))
        joint_indices = getattr(self, "wrist_reference_pid_extra_joint_indices", np.zeros(0, dtype=np.int32))
        if entry_indices.size == 0 or joint_indices.size == 0:
            return
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        target_q[joint_indices] = self.wrist_reference_pid_ref_q[entry_indices]
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._extra_control_rate_limited_target_q = (
            self.extra_control_target_q.copy()
        )

    def extra_control_reference_qpos_for_visualization(self) -> np.ndarray:
        if not getattr(self, "extra_control_enabled", False):
            return np.zeros(0, dtype=np.float64)
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        if getattr(self, "wrist_reference_pid_has_reference", False):
            entry_indices = getattr(self, "wrist_reference_pid_extra_entry_indices", np.zeros(0, dtype=np.int32))
            joint_indices = getattr(self, "wrist_reference_pid_extra_joint_indices", np.zeros(0, dtype=np.int32))
            if entry_indices.size > 0 and joint_indices.size > 0:
                target_q[joint_indices] = self.wrist_reference_pid_ref_q[entry_indices]
        return self._clip_extra_control_targets(target_q)

    def extra_control_reference_qpos_at_motion_time_for_visualization(
        self,
        motion_time_s: float,
        ref_body_rot_extend: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Build the complete auxiliary reference at an explicit motion time.

        The 23-DoF MotionLib skeleton represents each virtual hand marker as a
        fixed extension of its elbow.  Its marker rotation therefore cannot be
        used as the wrist reference when the source motion contains the six
        physical ``extra_dof`` wrist joints.  Replay capture samples MotionLib
        at the end of the just-executed interval, so it needs to sample those
        omitted joints on the same clock as well.

        Once Spatial VLA control is active, the VLA trajectory is the sole
        owner of wrist and hand targets.  In that case the command currently
        applied by the controller is authoritative and must not be replaced by
        the bootstrap MotionLib auxiliary trajectory.
        """

        if not getattr(self, "extra_control_enabled", False):
            return np.zeros(0, dtype=np.float64)

        target_q = self.extra_control_reference_qpos_for_visualization()
        if bool(getattr(self, "_groot_spatial_vla_control_active", False)):
            return self._clip_extra_control_targets(target_q)

        direct_updated = False
        reference = getattr(self, "_active_motion_extra_dof_reference", None)
        if isinstance(reference, dict):
            values = np.asarray(reference.get("values"), dtype=np.float64)
            entry_indices = np.asarray(
                reference.get("entry_indices", ()), dtype=np.int32
            )
            fps = float(reference.get("fps", 0.0) or 0.0)
            if (
                values.ndim == 2
                and values.shape[0] > 0
                and values.shape[1] == entry_indices.size
                and np.isfinite(values).all()
                and np.isfinite(fps)
                and fps > 0.0
            ):
                frame_pos = float(
                    np.clip(
                        float(motion_time_s) * fps,
                        0.0,
                        float(values.shape[0] - 1),
                    )
                )
                frame0 = int(np.floor(frame_pos))
                frame1 = min(frame0 + 1, values.shape[0] - 1)
                alpha = frame_pos - float(frame0)
                sampled = (1.0 - alpha) * values[frame0] + alpha * values[frame1]
                entry_to_joint = {
                    int(entry): int(joint)
                    for entry, joint in zip(
                        np.asarray(
                            getattr(
                                self,
                                "wrist_reference_pid_extra_entry_indices",
                                np.zeros(0, dtype=np.int32),
                            ),
                            dtype=np.int32,
                        ),
                        np.asarray(
                            getattr(
                                self,
                                "wrist_reference_pid_extra_joint_indices",
                                np.zeros(0, dtype=np.int32),
                            ),
                            dtype=np.int32,
                        ),
                    )
                }
                for entry, value in zip(entry_indices, sampled):
                    joint = entry_to_joint.get(int(entry))
                    if joint is not None:
                        target_q[joint] = float(value)
                        direct_updated = True

        if not direct_updated and ref_body_rot_extend is not None:
            target_q = self.extra_control_reference_qpos_from_body_rotations_for_visualization(
                ref_body_rot_extend
            )

        gripper_reference = getattr(self, "_active_motion_gripper_reference", None)
        if isinstance(gripper_reference, dict):
            values = np.asarray(gripper_reference.get("values"), dtype=np.float64)
            fps = float(gripper_reference.get("fps", 0.0) or 0.0)
            if (
                values.ndim == 2
                and values.shape[0] > 0
                and values.shape[1] == 2
                and np.isfinite(values).all()
                and np.isfinite(fps)
                and fps > 0.0
            ):
                frame_pos = float(
                    np.clip(
                        float(motion_time_s) * fps,
                        0.0,
                        float(values.shape[0] - 1),
                    )
                )
                frame0 = int(np.floor(frame_pos))
                frame1 = min(frame0 + 1, values.shape[0] - 1)
                alpha = frame_pos - float(frame0)
                closure = np.clip(
                    (1.0 - alpha) * values[frame0] + alpha * values[frame1],
                    0.0,
                    1.0,
                )
                for side_index, side in enumerate(("left", "right")):
                    indices = self._extra_control_gripper_indices(side)
                    target_q[indices] = (
                        (1.0 - closure[side_index])
                        * self.extra_control_open_q[indices]
                        + closure[side_index]
                        * self.extra_control_closed_q[indices]
                    )

        return self._clip_extra_control_targets(target_q)

    def extra_control_reference_qpos_from_body_rotations_for_visualization(
        self,
        ref_body_rot_extend: torch.Tensor | None,
    ) -> np.ndarray:
        if not getattr(self, "extra_control_enabled", False):
            return np.zeros(0, dtype=np.float64)
        target_q = np.asarray(self.extra_control_target_q, dtype=np.float64).copy()
        if (
            ref_body_rot_extend is None
            or not getattr(self, "wrist_reference_pid_enabled", False)
            or not getattr(self, "_is_g1_hand", False)
            or not hasattr(self, "rigid_body_name_to_extend_index")
        ):
            return self._clip_extra_control_targets(target_q)

        extra_entries_by_side_axis = getattr(self, "wrist_reference_pid_extra_entries_by_side_axis", {})
        if not any(extra_entries_by_side_axis.get(side) for side in ("left", "right")):
            return self._clip_extra_control_targets(target_q)

        ref_rot_np = ref_body_rot_extend.detach().cpu().numpy() if torch.is_tensor(ref_body_rot_extend) else np.asarray(ref_body_rot_extend)
        if ref_rot_np.ndim == 3:
            ref_rot_np = ref_rot_np[0]
        if ref_rot_np.ndim != 2 or ref_rot_np.shape[-1] != 4:
            return self._clip_extra_control_targets(target_q)

        entry_to_extra_joint = {
            int(entry_index): int(joint_index)
            for entry_index, joint_index in zip(
                getattr(self, "wrist_reference_pid_extra_entry_indices", np.zeros(0, dtype=np.int32)),
                getattr(self, "wrist_reference_pid_extra_joint_indices", np.zeros(0, dtype=np.int32)),
            )
        }
        for side in ("left", "right"):
            entries = extra_entries_by_side_axis.get(side, {})
            if not entries:
                continue
            hand_index = self.rigid_body_name_to_extend_index.get(f"{side}_hand_link")
            parent_index = self.rigid_body_name_to_extend_index.get(f"{side}_elbow_link")
            if hand_index is None or parent_index is None:
                continue
            if int(hand_index) >= ref_rot_np.shape[0] or int(parent_index) >= ref_rot_np.shape[0]:
                continue

            target_center_quat_xyzw = np.asarray(ref_rot_np[int(hand_index)], dtype=np.float64)
            parent_quat_xyzw = np.asarray(ref_rot_np[int(parent_index)], dtype=np.float64)
            if (
                not np.isfinite(target_center_quat_xyzw).all()
                or not np.isfinite(parent_quat_xyzw).all()
                or np.linalg.norm(target_center_quat_xyzw) < 1e-8
                or np.linalg.norm(parent_quat_xyzw) < 1e-8
            ):
                continue

            target_wrist_quat_wxyz = quat_xyzw_to_wxyz(target_center_quat_xyzw)
            target_wrist_quat_xyzw = np.asarray(quat_wxyz_to_xyzw(target_wrist_quat_wxyz), dtype=np.float64)
            parent_rot = sRot.from_quat(parent_quat_xyzw / np.linalg.norm(parent_quat_xyzw))
            wrist_rot = sRot.from_quat(target_wrist_quat_xyzw / np.linalg.norm(target_wrist_quat_xyzw))
            roll, pitch, yaw = (parent_rot.inv() * wrist_rot).as_euler("XYZ", degrees=False)
            angle_by_axis = {"roll": float(roll), "pitch": float(pitch), "yaw": float(yaw)}
            for axis, entry_index in entries.items():
                extra_joint_index = entry_to_extra_joint.get(int(entry_index))
                if extra_joint_index is not None:
                    target_q[extra_joint_index] = angle_by_axis[axis]
        return self._clip_extra_control_targets(target_q)

    def _update_wrist_reference_pid_targets(
        self,
        ref_joint_pos: torch.Tensor,
        ref_joint_vel: torch.Tensor,
        ref_body_rot_extend: torch.Tensor | None = None,
    ):
        ref_joint_pos_np = ref_joint_pos.detach().cpu().numpy().reshape(-1).astype(np.float64, copy=True)
        ref_joint_vel_np = ref_joint_vel.detach().cpu().numpy().reshape(-1).astype(np.float64, copy=True)
        if ref_joint_pos_np.shape != (self.num_dofs,):
            raise ValueError(
                f"Expected current reference joint positions to have shape {(self.num_dofs,)}, got {ref_joint_pos_np.shape}"
            )
        if ref_joint_vel_np.shape != (self.num_dofs,):
            raise ValueError(
                f"Expected current reference joint velocities to have shape {(self.num_dofs,)}, got {ref_joint_vel_np.shape}"
            )
        self.current_ref_joint_pos = ref_joint_pos_np
        self.current_ref_joint_vel = ref_joint_vel_np
        if not getattr(self, "wrist_reference_pid_enabled", False):
            pass
        else:
            if self.wrist_reference_pid_policy_entry_indices.size > 0:
                entry_indices = self.wrist_reference_pid_policy_entry_indices
                joint_indices = self.wrist_reference_pid_policy_joint_indices
                self.wrist_reference_pid_ref_q[entry_indices] = ref_joint_pos_np[joint_indices]
                self.wrist_reference_pid_ref_dq[entry_indices] = ref_joint_vel_np[joint_indices]
                self.wrist_reference_pid_has_reference = True
            # Direct 29-DoF wrist trajectories are authoritative.  In optional
            # world-frame mode, combine those authored local angles with the
            # reference elbow rotation, then re-express the result from the
            # live elbow frame before the same physical wrist PD is applied.
            direct_extra_updated = (
                self._update_wrist_reference_pid_targets_from_extra_dof()
            )
            if direct_extra_updated:
                if not self._retarget_extra_wrist_reference_to_live_gripper_sites(
                    ref_joint_pos_np
                ):
                    self._retarget_extra_wrist_reference_to_live_parent(
                        ref_body_rot_extend
                    )
                self.wrist_reference_pid_has_reference = True
            elif self._update_extra_wrist_reference_pid_targets_from_body_rotations(
                ref_body_rot_extend
            ):
                self.wrist_reference_pid_has_reference = True
            if self.wrist_reference_pid_has_reference:
                self._apply_wrist_reference_pid_target_offset()
                self._sync_extra_wrist_control_targets_to_reference()
        self._update_active_motion_gripper_reference()
        self._update_pick_place_joint_pid_targets(ref_joint_pos_np, ref_joint_vel_np)

    def _wrist_reference_pid_tracks_extra_wrist_only(self) -> bool:
        return (
            getattr(self, "wrist_reference_pid_extra_entry_indices", np.zeros(0, dtype=np.int32)).size > 0
            and getattr(self, "wrist_reference_pid_policy_entry_indices", np.zeros(0, dtype=np.int32)).size == 0
        )

    def _wrist_reference_pid_alpha(self) -> float:
        if self._wrist_reference_pid_tracks_extra_wrist_only():
            return 1.0
        stages = getattr(self, "wrist_reference_pid_active_stages", {"always"})
        active_all = any(str(stage).strip().lower() in {"*", "all", "always"} for stage in stages)
        if active_all:
            return 1.0
        state = getattr(self, "_pick_place_sequence", None)
        stage = str(state.get("stage", "")) if state is not None else ""
        if not active_all and (state is None or stage not in stages):
            if getattr(self, "wrist_reference_pid_integral", np.zeros(0)).size > 0:
                self.wrist_reference_pid_integral[:] = 0.0
                self.wrist_reference_pid_last_error[:] = 0.0
            self.wrist_reference_pid_logged_active = False
            return 0.0
        if state is None:
            return 1.0 if active_all else 0.0
        start_step = state.get("gripper_close_start_step")
        if stage == "close_gripper" and start_step is not None:
            elapsed = max(0, int(getattr(self, "_motion_tracking_timer", 0)) - int(start_step))
            return clamp01(elapsed / max(1, int(getattr(self, "wrist_reference_pid_ramp_steps", 1))))
        return 1.0

    def _compute_wrist_reference_pid_tau_for_indices(
        self,
        entry_indices: np.ndarray,
        control_indices: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        step_dt: float,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if not getattr(self, "wrist_reference_pid_enabled", False):
            return None
        if not getattr(self, "wrist_reference_pid_has_reference", False):
            return None
        entry_indices = np.asarray(entry_indices, dtype=np.int32)
        control_indices = np.asarray(control_indices, dtype=np.int32)
        if entry_indices.size == 0 or control_indices.size == 0:
            return None
        alpha = self._wrist_reference_pid_alpha()
        if alpha <= 0.0:
            return None

        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        pos_err = wrap_to_pi_float(self.wrist_reference_pid_ref_q[entry_indices] - q[control_indices])
        vel_err = self.wrist_reference_pid_ref_dq[entry_indices] - dq[control_indices]

        integral = self.wrist_reference_pid_integral[entry_indices] + pos_err * float(step_dt) * alpha
        integral = np.clip(
            integral,
            -self.wrist_reference_pid_integral_limit[entry_indices],
            self.wrist_reference_pid_integral_limit[entry_indices],
        )
        self.wrist_reference_pid_integral[entry_indices] = integral
        self.wrist_reference_pid_last_error[entry_indices] = pos_err
        tau = alpha * (
            self.wrist_reference_pid_kp[entry_indices] * pos_err
            + self.wrist_reference_pid_ki[entry_indices] * integral
            + self.wrist_reference_pid_kd[entry_indices] * vel_err
        )
        self.wrist_reference_pid_last_tau[entry_indices] = tau
        if not self.wrist_reference_pid_logged_active:
            if self._wrist_reference_pid_tracks_extra_wrist_only():
                logger.info(
                    "Wrist reference PID active: mode=extra_ref_tracking_always, "
                    f"joints={self.wrist_reference_pid_joint_names}, alpha={alpha:.3f}"
                )
            else:
                state = getattr(self, "_pick_place_sequence", None)
                logger.info(
                    "Wrist reference PID active: "
                    f"stage={None if state is None else state.get('stage', None)}, "
                    f"joints={self.wrist_reference_pid_joint_names}, alpha={alpha:.3f}"
                )
            self.wrist_reference_pid_logged_active = True
        return control_indices, tau

    def compute_wrist_reference_pid_tau(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        step_dt: float,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        return self._compute_wrist_reference_pid_tau_for_indices(
            self.wrist_reference_pid_policy_entry_indices,
            self.wrist_reference_pid_policy_joint_indices,
            q,
            dq,
            step_dt=step_dt,
        )

    def compute_wrist_reference_pid_extra_tau(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        step_dt: float,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        return self._compute_wrist_reference_pid_tau_for_indices(
            self.wrist_reference_pid_extra_entry_indices,
            self.wrist_reference_pid_extra_joint_indices,
            q,
            dq,
            step_dt=step_dt,
        )
