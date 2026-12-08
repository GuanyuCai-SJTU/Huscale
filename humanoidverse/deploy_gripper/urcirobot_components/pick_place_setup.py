"""PickPlaceSetup behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class PickPlaceSetupMixin:
    def _initialize_pick_place_sequence(self):
        seq_cfg = OmegaConf.select(self.cfg, "deploy.pick_place_sequence", default=None)
        self._pick_place_sequence_cfg = seq_cfg
        self._pick_place_sequence_enabled = bool(
            self.is_motion_tracking and seq_cfg is not None and seq_cfg.get("enabled", False)
        )
        self._pick_place_sequence = None
        if not self._pick_place_sequence_enabled:
            return

        keypoint_name = str(seq_cfg.get("keypoint_name", "right_hand")).strip()
        rigid_body_index = self.rigid_body_name_to_extend_index.get(keypoint_name)
        if rigid_body_index is None:
            logger.warning(f"Pick-place keypoint '{keypoint_name}' missing in rigid_body_names_extend; disabling.")
            self._pick_place_sequence_enabled = False
            return

        self._pick_place_keypoint_name = keypoint_name
        self._pick_place_rigid_body_index = rigid_body_index
        self._reset_pick_place_sequence()

    def _reset_pick_place_sequence(self):
        if not getattr(self, "_pick_place_sequence_enabled", False):
            self._pick_place_sequence = None
            self._force_stand_reference = False
            self._latest_reference_motion_snapshot = None
            self._frozen_reference_motion = None
            self._pick_place_first_frame_motion = None
            return

        cfg = self._pick_place_sequence_cfg
        previous_state = getattr(self, "_pick_place_sequence", None)
        previous_attempt_index = int(getattr(self, "_pick_place_attempt_index", -1))
        previous_attempt_started = bool(
            isinstance(previous_state, dict)
            and (
                previous_state.get("pick_motion_started", False)
                or previous_state.get("place_motion_started", False)
                or previous_state.get("has_object", False)
            )
        )
        # A request that has merely been launched but not yet consumed by the
        # simulator should still count as the current attempt. Only advance the
        # counter after we have actually started tracking a real motion.
        if previous_attempt_index < 0:
            self._pick_place_attempt_index = 0
        elif previous_attempt_started:
            self._pick_place_attempt_index = previous_attempt_index + 1
        else:
            self._pick_place_attempt_index = previous_attempt_index
        force_fresh_web_replay = bool(getattr(self, "_pick_place_force_fresh_web_replay", False))
        reuse_pending_approach_request = bool(
            not force_fresh_web_replay
            and isinstance(previous_state, dict)
            and not previous_attempt_started
            and previous_attempt_index == int(self._pick_place_attempt_index)
            and (
                previous_state.get("approach_ready", False)
                or previous_state.get("approach_motion_file")
                or (
                    previous_state.get("approach_thread") is not None
                    and previous_state["approach_thread"].is_alive()
                )
            )
        )
        pick_right_hand_final_pose_mode = str(
            cfg.get(
                "pick_right_hand_final_pose_mode",
                cfg.get("right_hand_final_pose_mode", os.environ.get("RIGHT_HAND_FINAL_POSE_MODE", "grasp")),
            )
        )
        place_right_hand_final_pose_mode = str(
            cfg.get(
                "place_right_hand_final_pose_mode",
                os.environ.get("PLACE_RIGHT_HAND_FINAL_POSE_MODE", "pregrasp"),
            )
        )
        roundtrip_env_value = os.environ.get("PICK_PLACE_ROUNDTRIP_ENABLED")
        roundtrip_enabled = (
            config_bool(roundtrip_env_value)
            if roundtrip_env_value is not None
            else config_bool(cfg.get("roundtrip_enabled", False))
        )
        roundtrip_return_target_env = os.environ.get(
            "PICK_PLACE_ROUNDTRIP_RETURN_TARGET_NAME"
        )
        roundtrip_return_object_env = os.environ.get(
            "PICK_PLACE_ROUNDTRIP_RETURN_OBJECT_NAME"
        )
        motion_start_stabilization_cfg = cfg.get("motion_start_stabilization", {})
        if motion_start_stabilization_cfg is None:
            motion_start_stabilization_cfg = {}
        previous_bootstrap_motion_file = ""
        if isinstance(previous_state, dict):
            previous_bootstrap_motion_file = str(previous_state.get("bootstrap_motion_file", "") or "").strip()
        configured_bootstrap_motion_file = str(
            OmegaConf.select(self.cfg, "robot.motion.motion_file", default="") or ""
        ).strip()
        bootstrap_motion_file = previous_bootstrap_motion_file or configured_bootstrap_motion_file
        drawer_handle_bias = np.fromstring(
            os.environ.get("TASK10_DRAWER_LEFT_FLICK_TARGET_BIAS_XYZ", "0,0,0"),
            dtype=np.float64,
            sep=",",
        )
        if drawer_handle_bias.shape != (3,) or not np.isfinite(
            drawer_handle_bias
        ).all():
            raise ValueError(
                "TASK10_DRAWER_LEFT_FLICK_TARGET_BIAS_XYZ must contain three "
                "finite comma-separated values"
            )
        phase_keypoint_plan_value = str(
            os.environ.get("G1_PHASE_KEYPOINT_PLAN_FILE", "") or ""
        ).strip()
        phase_keypoint_runtime_enabled = bool(phase_keypoint_plan_value)
        phase_keypoint_grasp_steps = max(1, int(cfg.get("grasp_steps", 500)))
        phase_keypoint_place_steps = max(1, int(cfg.get("place_steps", 500)))
        phase_keypoint_place_phase_indices = []
        phase_keypoint_close_phase_index = None
        phase_keypoint_open_phase_index = None
        if phase_keypoint_runtime_enabled:
            from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
                load_phase_keypoint_plan,
            )

            phase_keypoint_plan_path = self._resolve_runtime_path(
                phase_keypoint_plan_value
            )
            phase_keypoint_payload = load_phase_keypoint_plan(
                phase_keypoint_plan_path
            )
            phase_keypoint_phases = phase_keypoint_payload.get("phases", [])
            if len(phase_keypoint_phases) < 3:
                raise ValueError(
                    "G1 phase-keypoint runtime requires at least spatial/close/spatial phases"
                )
            close_indices = [
                index
                for index, phase in enumerate(phase_keypoint_phases)
                if str(phase.get("phase_type")) == "close_hand"
            ]
            open_indices = [
                index
                for index, phase in enumerate(phase_keypoint_phases)
                if str(phase.get("phase_type")) == "open_hand"
            ]
            pick_test_plan = config_bool(
                cfg.get(
                    "pick_test_only",
                    os.environ.get("PICK_PLACE_PICK_TEST_ONLY", False),
                )
            )
            if len(close_indices) != 1 or (
                len(open_indices) != 1 and not (pick_test_plan and not open_indices)
            ):
                raise ValueError(
                    "G1 phase-keypoint runtime requires exactly one close_hand "
                    "and, except for pick-only plans, one later open_hand phase"
                )
            phase_keypoint_close_phase_index = int(close_indices[0])
            phase_keypoint_open_phase_index = (
                None if not open_indices else int(open_indices[0])
            )
            post_close_end = (
                len(phase_keypoint_phases)
                if phase_keypoint_open_phase_index is None
                else phase_keypoint_open_phase_index
            )
            if (
                phase_keypoint_open_phase_index is not None
                and phase_keypoint_close_phase_index
                >= phase_keypoint_open_phase_index
            ):
                raise ValueError("close_hand phase must precede open_hand phase")
            phase_keypoint_place_phase_indices = [
                index
                for index in range(
                    phase_keypoint_close_phase_index + 1,
                    post_close_end,
                )
                if str(phase_keypoint_phases[index].get("phase_type"))
                == "spatial_motion"
            ]
            if not phase_keypoint_place_phase_indices:
                raise ValueError(
                    "G1 phase-keypoint runtime requires at least one spatial "
                    "motion between close_hand and open_hand"
                )
            phase_keypoint_grasp_steps = max(
                1,
                int(
                    round(
                        float(
                            phase_keypoint_phases[
                                phase_keypoint_close_phase_index
                            ]["duration_s"]
                        )
                        * 50.0
                    )
                ),
            )
            duration_phase_index = (
                phase_keypoint_open_phase_index
                if phase_keypoint_open_phase_index is not None
                else phase_keypoint_place_phase_indices[-1]
            )
            phase_keypoint_place_steps = max(
                1,
                int(
                    round(
                        float(
                            phase_keypoint_phases[
                                duration_phase_index
                            ]["duration_s"]
                        )
                        * 50.0
                    )
                ),
            )
        new_state = {
            "stage": "warmup_to_pick",
            "stage_logged": None,
            "phase_anchor": None,
            "phase_runtime_start": None,
            "phase_duration_steps": 1,
            "phase_start_pos": None,
            "phase_start_quat_wxyz": None,
            "phase_target_pos": None,
            "phase_target_quat_wxyz": None,
            "gripper_close_latched": False,
            "gripper_close_start_step": None,
            "pickup_contact_consecutive_steps": 0,
            "pickup_last_contact_summary": None,
            "pickup_close_diagnostic_logged": False,
            "pickup_palm_replan_count": 0,
            "pickup_palm_replan_total_wall_s": 0.0,
            "pickup_palm_replan_target": None,
            "pickup_palm_replan_summary": None,
            "transport_contact_loss_consecutive_steps": 0,
            "transport_last_contact_summary": None,
            "pick_test_lift_start_object_z": None,
            "pick_test_lift_hold_start_step": None,
            "pick_test_lift_achieved_m": 0.0,
            "pick_test_lift_start_hand_z": None,
            "pick_test_hand_lift_achieved_m": 0.0,
            "pick_test_lift_start_dof_pos": None,
            "pick_test_lift_target_dof_pos": None,
            "pick_test_lift_ik": None,
            "pick_test_grasp_constraint": None,
            "transport_grasp_constraint": None,
            "physical_transport_transform": None,
            "physical_transport_grasp": False,
            "has_object": False,
            "attempt_index": int(self._pick_place_attempt_index),
            "approach_motion_file": None,
            "place_motion_file": None,
            "post_grasp_reverse_motion_file": None,
            "post_grasp_reverse_summary": None,
            "post_grasp_reverse_settle_start_timer": None,
            "post_grasp_reverse_settle_stable_steps": 0,
            "post_grasp_reverse_settle_last_log_timer": None,
            "post_grasp_reverse_settle_last_evaluated_timer": None,
            "stop_after_post_grasp_recovery": config_bool(
                os.environ.get("PICK_PLACE_STOP_AFTER_POST_GRASP_RECOVERY", False)
            ),
            "post_grasp_continuation_motion_file": config_optional_path(
                os.environ.get("PICK_PLACE_POST_GRASP_CONTINUATION_MOTION_FILE")
            ),
            "post_grasp_continuation_release_phase": clamp01(
                float(
                    os.environ.get(
                        "PICK_PLACE_POST_GRASP_CONTINUATION_RELEASE_PHASE", 1.0
                    )
                )
            ),
            "post_grasp_continuation_release_ramp_phase": max(
                0.0,
                float(
                    os.environ.get(
                        "PICK_PLACE_POST_GRASP_CONTINUATION_RELEASE_RAMP_PHASE",
                        0.0,
                    )
                ),
            ),
            "post_grasp_continuation_left_fist_close_phase": clamp01(
                float(
                    os.environ.get(
                        "PICK_PLACE_POST_GRASP_CONTINUATION_LEFT_FIST_CLOSE_PHASE",
                        1.0,
                    )
                )
            ),
            "post_grasp_continuation_left_fist_open_phase": clamp01(
                float(
                    os.environ.get(
                        "PICK_PLACE_POST_GRASP_CONTINUATION_LEFT_FIST_OPEN_PHASE",
                        1.0,
                    )
                )
            ),
            "post_grasp_continuation_initial_object_z_m": None,
            "post_grasp_continuation_release_started": False,
            "post_grasp_continuation_release_finished": False,
            "post_grasp_continuation_last_evaluated_timer": None,
            "post_grasp_continuation_abort_on_contact_loss": config_bool(
                os.environ.get(
                    "PICK_PLACE_POST_GRASP_CONTINUATION_ABORT_ON_CONTACT_LOSS",
                    True,
                )
            ),
            "post_grasp_continuation_contact_loss_logged": False,
            "post_grasp_continuation_live_place_enabled": config_bool(
                os.environ.get(
                    "PICK_PLACE_POST_GRASP_CONTINUATION_LIVE_PLACE_ENABLED",
                    False,
                )
            ),
            "post_grasp_continuation_live_place_phase": clamp01(
                float(
                    os.environ.get(
                        "PICK_PLACE_POST_GRASP_CONTINUATION_LIVE_PLACE_PHASE",
                        1.0,
                    )
                )
            ),
            "post_grasp_continuation_live_place_started": False,
            "post_drop_reverse_motion_file": None,
            "post_drop_reverse_summary": None,
            "post_release_default_recovery_motion_file": None,
            "post_release_default_recovery_summary": None,
            "roundtrip_post_place_reverse_motion_file": None,
            "roundtrip_post_place_reverse_summary": None,
            "roundtrip_post_place_settle_start_timer": None,
            "roundtrip_post_place_settle_stable_steps": 0,
            "roundtrip_post_place_settle_last_evaluated_timer": None,
            "roundtrip_route_tail_retreat_motion_file": None,
            "roundtrip_route_tail_retreat_summary": None,
            "roundtrip_route_tail_retreat_goal_pose": None,
            "roundtrip_route_tail_retreat_settle_start_timer": None,
            "roundtrip_route_tail_retreat_settle_stable_steps": 0,
            "roundtrip_route_tail_retreat_settle_last_evaluated_timer": None,
            "roundtrip_route_tail_retreat_distance_m": max(
                0.05,
                float(os.environ.get("ROUNDTRIP_ROUTE_TAIL_RETREAT_DISTANCE_M", 0.8)),
            ),
            "roundtrip_route_tail_retreat_hold_frames": max(
                0,
                int(os.environ.get("ROUNDTRIP_ROUTE_TAIL_RETREAT_HOLD_FRAMES", 45)),
            ),
            "roundtrip_post_place_lateral_clearance_distance_m": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_POST_PLACE_LATERAL_CLEARANCE_DISTANCE_M", 0.05
                    )
                ),
            ),
            "roundtrip_post_place_lateral_clearance_frames": max(
                2,
                int(
                    os.environ.get(
                        "ROUNDTRIP_POST_PLACE_LATERAL_CLEARANCE_FRAMES", 60
                    )
                ),
            ),
            "roundtrip_post_place_lateral_clearance_hold_frames": max(
                61,
                int(
                    os.environ.get(
                        "ROUNDTRIP_POST_PLACE_LATERAL_CLEARANCE_HOLD_FRAMES", 75
                    )
                ),
            ),
            "roundtrip_post_place_retreat_distance_m": max(
                0.04,
                float(os.environ.get("ROUNDTRIP_POST_PLACE_RETREAT_DISTANCE_M", 0.12)),
            ),
            "roundtrip_post_place_retreat_lift_m": max(
                0.0,
                float(os.environ.get("ROUNDTRIP_POST_PLACE_RETREAT_LIFT_M", 0.03)),
            ),
            "roundtrip_post_place_retreat_frames": max(
                2,
                int(os.environ.get("ROUNDTRIP_POST_PLACE_RETREAT_FRAMES", 120)),
            ),
            "roundtrip_post_place_retreat_hold_frames": max(
                61,
                int(os.environ.get("ROUNDTRIP_POST_PLACE_RETREAT_HOLD_FRAMES", 75)),
            ),
            "roundtrip_post_place_recovery_frames": max(
                2,
                int(os.environ.get("ROUNDTRIP_POST_PLACE_RECOVERY_FRAMES", 90)),
            ),
            "roundtrip_post_place_retreat_max_position_error_m": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_POST_PLACE_RETREAT_MAX_POSITION_ERROR_M", 0.025
                    )
                ),
            ),
            "roundtrip_post_place_retreat_max_rotation_error_deg": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_POST_PLACE_RETREAT_MAX_ROTATION_ERROR_DEG", 12.0
                    )
                ),
            ),
            "roundtrip_post_place_retreat_max_waist_roll_rad": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_POST_PLACE_RETREAT_MAX_WAIST_ROLL_RAD", 0.12
                    )
                ),
            ),
            "roundtrip_post_place_retreat_max_waist_pitch_rad": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_POST_PLACE_RETREAT_MAX_WAIST_PITCH_RAD", 0.45
                    )
                ),
            ),
            "approach_kimodo_npz": None,
            "approach_request_generation": 0,
            "place_request_generation": 0,
            "approach_thread": None,
            "approach_ready": False,
            "approach_error": None,
            "approach_request_started_wall_time": None,
            "approach_request_finished_wall_time": None,
            "place_thread": None,
            "place_ready": False,
            "place_error": None,
            "place_request_started_wall_time": None,
            "place_request_finished_wall_time": None,
            "pick_grasp_target": None,
            "active_pick_target_locked": None,
            "place_grasp_target": None,
            "pick_object_target_name": str(cfg.get("target_object_name", "pantene_bottle")),
            "roundtrip_outbound_object_name": str(
                cfg.get("target_object_name", "pantene_bottle")
            ),
            "roundtrip_return_object_name": str(
                roundtrip_return_object_env
                if roundtrip_return_object_env is not None
                else cfg.get("roundtrip_return_object_name", "red_bottle")
            ),
            "place_object_target_name": str(cfg.get("place_target_name", "place_target")),
            "roundtrip_return_target_name": str(
                roundtrip_return_target_env
                if roundtrip_return_target_env is not None
                else cfg.get("roundtrip_return_target_name", "return_target")
            ),
            "keypoint_name": str(getattr(self, "_pick_place_keypoint_name", cfg.get("keypoint_name", "right_hand"))),
            "pick_table_name": str(cfg.get("pick_table_name", "pick_table")),
            "place_table_name": str(cfg.get("place_table_name", "place_table")),
            "roundtrip_enabled": roundtrip_enabled,
            "roundtrip_one_way_enabled": config_bool(
                os.environ.get("PICK_PLACE_ROUNDTRIP_ONE_WAY_ENABLED", False)
            ),
            "roundtrip_pure_physics": config_bool(
                os.environ.get("ROUNDTRIP_PURE_PHYSICS_ENABLED", False)
            ),
            "roundtrip_leg": "outbound",
            "roundtrip_first_place_verified": False,
            "roundtrip_success": False,
            "roundtrip_first_place_result": None,
            "roundtrip_return_place_result": None,
            "roundtrip_continuous_pick_transition": False,
            "roundtrip_place_correction_count": 0,
            "roundtrip_place_final_hold_start_step": None,
            "roundtrip_place_terminal_root_position": None,
            "roundtrip_place_table_facing_yaw_rad": None,
            "roundtrip_place_route_root_end_frame": None,
            "roundtrip_sequential_arrival_stable_steps": 0,
            "roundtrip_sequential_arrival_hold_steps": 0,
            "roundtrip_place_route_summary_path": None,
            "roundtrip_manual_place_frames": max(
                240,
                int(os.environ.get("ROUNDTRIP_MANUAL_PLACE_FRAMES", "300")),
            ),
            "roundtrip_place_ik_hold_frames": max(
                30,
                int(
                    cfg.get(
                        "roundtrip_place_ik_hold_frames",
                        os.environ.get("ROUNDTRIP_PLACE_IK_HOLD_FRAMES", "90"),
                    )
                ),
            ),
            "roundtrip_match_pickup_root_pose": config_bool(
                cfg.get(
                    "roundtrip_match_pickup_root_pose",
                    os.environ.get("ROUNDTRIP_MATCH_PICKUP_ROOT_POSE", True),
                )
            ),
            "roundtrip_table_support_xy_margin_m": max(
                0.0,
                float(os.environ.get("ROUNDTRIP_TABLE_SUPPORT_XY_MARGIN_M", 0.01)),
            ),
            "roundtrip_table_support_max_center_below_top_m": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_TABLE_SUPPORT_MAX_CENTER_BELOW_TOP_M", 0.03
                    )
                ),
            ),
            "roundtrip_table_support_max_center_above_top_m": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_TABLE_SUPPORT_MAX_CENTER_ABOVE_TOP_M", 0.22
                    )
                ),
            ),
            "roundtrip_return_require_upright_support": config_bool(
                cfg.get(
                    "roundtrip_return_require_upright_support",
                    os.environ.get(
                        "ROUNDTRIP_RETURN_REQUIRE_UPRIGHT_SUPPORT",
                        False,
                    ),
                )
            ),
            "roundtrip_allow_supported_pose_release": config_bool(
                cfg.get(
                    "roundtrip_allow_supported_pose_release",
                    os.environ.get(
                        "ROUNDTRIP_ALLOW_SUPPORTED_POSE_RELEASE",
                        False,
                    ),
                )
            ),
            "roundtrip_left_post_grasp_max_upright_error_deg": max(
                0.0,
                float(
                    cfg.get(
                        "roundtrip_left_post_grasp_max_upright_error_deg",
                        os.environ.get(
                            "ROUNDTRIP_LEFT_POST_GRASP_MAX_UPRIGHT_ERROR_DEG",
                            12.0,
                        ),
                    )
                ),
            ),
            "roundtrip_allow_early_destination_support_contact_loss": config_bool(
                os.environ.get(
                    "ROUNDTRIP_ALLOW_EARLY_DESTINATION_SUPPORT_CONTACT_LOSS",
                    False,
                )
            ),
            "roundtrip_early_support_max_vertical_error_m": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_EARLY_SUPPORT_MAX_VERTICAL_ERROR_M", "0.05"
                    )
                ),
            ),
            "roundtrip_early_support_max_upright_error_deg": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_EARLY_SUPPORT_MAX_UPRIGHT_ERROR_DEG", "25.0"
                    )
                ),
            ),
            "roundtrip_early_support_max_linear_speed_m_s": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_EARLY_SUPPORT_MAX_LINEAR_SPEED_M_S", "0.12"
                    )
                ),
            ),
            "roundtrip_early_support_max_angular_speed_rad_s": max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_EARLY_SUPPORT_MAX_ANGULAR_SPEED_RAD_S", "1.5"
                    )
                ),
            ),
            "roundtrip_early_support_logged": False,
            "roundtrip_pre_release_facing_hold_start_timer": None,
            "roundtrip_pre_release_facing_stable_steps": 0,
            "roundtrip_pre_release_facing_last_evaluated_timer": None,
            "roundtrip_pre_release_max_facing_error_deg": max(
                0.0,
                float(
                    cfg.get(
                        "roundtrip_pre_release_max_facing_error_deg",
                        os.environ.get(
                            "ROUNDTRIP_PRE_RELEASE_MAX_FACING_ERROR_DEG", "25.0"
                        ),
                    )
                ),
            ),
            "roundtrip_pre_release_facing_required_stable_steps": max(
                1,
                int(
                    cfg.get(
                        "roundtrip_pre_release_facing_required_stable_steps",
                        os.environ.get(
                            "ROUNDTRIP_PRE_RELEASE_FACING_STABLE_STEPS", "30"
                        ),
                    )
                ),
            ),
            "roundtrip_pre_release_facing_max_steps": max(
                1,
                int(
                    cfg.get(
                        "roundtrip_pre_release_facing_max_steps",
                        os.environ.get(
                            "ROUNDTRIP_PRE_RELEASE_FACING_MAX_STEPS", "600"
                        ),
                    )
                ),
            ),
            "roundtrip_place_max_corrections": max(
                0,
                int(
                    cfg.get(
                        "roundtrip_place_max_corrections",
                        os.environ.get("ROUNDTRIP_PLACE_MAX_CORRECTIONS", 6),
                    )
                ),
            ),
            "gripper_side": str(cfg.get("gripper_side", "right")).strip().lower(),
            "current_site_name": str(cfg.get("current_site_name", "right_gripper_ee")).strip(),
            "close_error_threshold_m": float(cfg.get("close_error_threshold_m", 0.03)),
            "place_error_threshold_m": float(cfg.get("place_error_threshold_m", 0.05)),
            "place_verification_mode": str(
                cfg.get(
                    "place_verification_mode",
                    os.environ.get("PICK_PLACE_VERIFICATION_MODE", "pose"),
                )
            ).strip().lower(),
            "lift_height_m": float(cfg.get("lift_height_m", 0.10)),
            "pick_test_lift_steps": max(
                1,
                int(cfg.get("pick_test_lift_steps", os.environ.get("PICK_TEST_LIFT_STEPS", 100))),
            ),
            "pick_test_lift_hold_steps": max(
                1,
                int(cfg.get("pick_test_lift_hold_steps", os.environ.get("PICK_TEST_LIFT_HOLD_STEPS", 30))),
            ),
            "pick_test_min_object_lift_m": max(
                0.0,
                float(
                    cfg.get(
                        "pick_test_min_object_lift_m",
                        os.environ.get("PICK_TEST_MIN_OBJECT_LIFT_M", 0.025),
                    )
                ),
            ),
            "pick_test_gripper_squeeze_fraction": max(
                0.0,
                float(
                    cfg.get(
                        "pick_test_gripper_squeeze_fraction",
                        os.environ.get("PICK_TEST_GRIPPER_SQUEEZE_FRACTION", 0.15),
                    )
                ),
            ),
            "grasp_steps": phase_keypoint_grasp_steps,
            "place_steps": phase_keypoint_place_steps,
            "phase_keypoint_runtime_enabled": phase_keypoint_runtime_enabled,
            "phase_keypoint_plan_file": phase_keypoint_plan_value,
            "phase_keypoint_plan": (
                phase_keypoint_payload
                if phase_keypoint_runtime_enabled
                else None
            ),
            "phase_keypoint_runtime_state": None,
            "phase_keypoint_runtime_summaries": [],
            "phase_keypoint_pick_started": False,
            "phase_keypoint_place_started": False,
            "phase_keypoint_close_phase_index": phase_keypoint_close_phase_index,
            "phase_keypoint_open_phase_index": phase_keypoint_open_phase_index,
            "phase_keypoint_place_phase_indices": phase_keypoint_place_phase_indices,
            "phase_keypoint_current_place_phase_index": None,
            "pre_grasp_align_steps": max(
                0,
                int(cfg.get("pre_grasp_align_steps", os.environ.get("PICK_PLACE_PRE_GRASP_ALIGN_STEPS", 0))),
            ),
            "pickup_verify_steps": max(
                1,
                int(
                    cfg.get(
                        "pickup_verify_steps",
                        os.environ.get("PICK_PLACE_PICKUP_VERIFY_STEPS", 40),
                    )
                ),
            ),
            "gripper_close_ramp_steps": max(
                1,
                int(
                    cfg.get(
                        "gripper_close_ramp_steps",
                        os.environ.get("PICK_PLACE_GRIPPER_CLOSE_RAMP_STEPS", 1),
                    )
                ),
            ),
            "pickup_min_close_steps": max(
                0,
                int(
                    cfg.get(
                        "pickup_min_close_steps",
                        os.environ.get("PICK_PLACE_PICKUP_MIN_CLOSE_STEPS", 0),
                    )
                ),
            ),
            "gripper_close_contact_fraction": float(
                np.clip(
                    float(
                        cfg.get(
                            "gripper_close_contact_fraction",
                            os.environ.get(
                                "PICK_PLACE_GRIPPER_CLOSE_CONTACT_FRACTION", 1.0
                            ),
                        )
                    ),
                    0.0,
                    1.0,
                )
            ),
            "gripper_close_contact_ramp_steps": max(
                1,
                int(
                    cfg.get(
                        "gripper_close_contact_ramp_steps",
                        os.environ.get(
                            "PICK_PLACE_GRIPPER_CLOSE_CONTACT_RAMP_STEPS",
                            os.environ.get("PICK_PLACE_GRIPPER_CLOSE_RAMP_STEPS", 1),
                        ),
                    )
                ),
            ),
            "gripper_close_contact_hold_steps": max(
                0,
                int(
                    cfg.get(
                        "gripper_close_contact_hold_steps",
                        os.environ.get(
                            "PICK_PLACE_GRIPPER_CLOSE_CONTACT_HOLD_STEPS", 0
                        ),
                    )
                ),
            ),
            "gripper_close_thumb_preclose_fraction": float(
                np.clip(
                    float(
                        cfg.get(
                            "gripper_close_thumb_preclose_fraction",
                            os.environ.get(
                                "PICK_PLACE_GRIPPER_CLOSE_THUMB_PRECLOSE_FRACTION",
                                0.0,
                            ),
                        )
                    ),
                    0.0,
                    1.0,
                )
            ),
            "gripper_close_thumb_preclose_steps": max(
                0,
                int(
                    cfg.get(
                        "gripper_close_thumb_preclose_steps",
                        os.environ.get(
                            "PICK_PLACE_GRIPPER_CLOSE_THUMB_PRECLOSE_STEPS", 0
                        ),
                    )
                ),
            ),
            "gripper_close_thumb_tighten_delay_fraction": float(
                np.clip(
                    float(
                        cfg.get(
                            "gripper_close_thumb_tighten_delay_fraction",
                            os.environ.get(
                                "PICK_PLACE_GRIPPER_CLOSE_THUMB_TIGHTEN_DELAY_FRACTION",
                                0.0,
                            ),
                        )
                    ),
                    0.0,
                    0.95,
                )
            ),
            "physical_grasp_max_linear_speed_mps": max(
                0.0,
                float(
                    cfg.get(
                        "physical_grasp_max_linear_speed_mps",
                        os.environ.get(
                            "PICK_PLACE_PHYSICAL_GRASP_MAX_LINEAR_SPEED_MPS",
                            0.25,
                        ),
                    )
                ),
            ),
            "physical_grasp_max_angular_speed_radps": max(
                0.0,
                float(
                    cfg.get(
                        "physical_grasp_max_angular_speed_radps",
                        os.environ.get(
                            "PICK_PLACE_PHYSICAL_GRASP_MAX_ANGULAR_SPEED_RADPS",
                            4.0,
                        ),
                    )
                ),
            ),
            "grasp_constraint_enabled": config_bool(
                cfg.get(
                    "grasp_constraint_enabled",
                    os.environ.get("PICK_PLACE_GRASP_CONSTRAINT_ENABLED", True),
                )
            ),
            "transport_loss_verify_steps": max(
                1,
                int(
                    cfg.get(
                        "transport_loss_verify_steps",
                        os.environ.get(
                            "PICK_PLACE_TRANSPORT_LOSS_VERIFY_STEPS",
                            15,
                        ),
                    )
                ),
            ),
            "release_verify_steps": max(
                1,
                int(
                    cfg.get(
                        "release_verify_steps",
                        os.environ.get("PICK_PLACE_RELEASE_VERIFY_STEPS", 40),
                    )
                ),
            ),
            "post_release_default_recovery_enabled": config_bool(
                cfg.get(
                    "post_release_default_recovery_enabled",
                    os.environ.get(
                        "PICK_PLACE_POST_RELEASE_DEFAULT_RECOVERY_ENABLED",
                        False,
                    ),
                )
            ),
            "post_release_default_hold_frames": max(
                50,
                min(
                    100,
                    int(
                        cfg.get(
                            "post_release_default_hold_frames",
                            os.environ.get(
                                "PICK_PLACE_POST_RELEASE_DEFAULT_HOLD_FRAMES",
                                75,
                            ),
                        )
                    ),
                ),
            ),
            "release_settle_start_step": None,
            "release_constraint_deactivated": False,
            "release_pre_settle_start_step": None,
            "release_pre_settle_stable_steps": 0,
            "release_pre_settle_min_steps": max(
                1,
                int(os.environ.get("ROUNDTRIP_RELEASE_PRE_SETTLE_MIN_STEPS", 30)),
            ),
            "release_pre_settle_required_stable_steps": max(
                1,
                int(os.environ.get("ROUNDTRIP_RELEASE_PRE_SETTLE_STABLE_STEPS", 25)),
            ),
            "release_pre_settle_max_steps": max(
                1,
                int(os.environ.get("ROUNDTRIP_RELEASE_PRE_SETTLE_MAX_STEPS", 360)),
            ),
            "place_max_upright_error_deg": max(
                0.0,
                float(
                    cfg.get(
                        "place_max_upright_error_deg",
                        os.environ.get("PICK_PLACE_MAX_UPRIGHT_ERROR_DEG", 12.0),
                    )
                ),
            ),
            "roundtrip_pre_release_max_upright_error_deg": max(
                0.0,
                float(
                    cfg.get(
                        "roundtrip_pre_release_max_upright_error_deg",
                        os.environ.get(
                            "ROUNDTRIP_PRE_RELEASE_MAX_UPRIGHT_ERROR_DEG",
                            20.0,
                        ),
                    )
                ),
            ),
            "roundtrip_outbound_pre_release_max_upright_error_deg": max(
                0.0,
                float(
                    cfg.get(
                        "roundtrip_outbound_pre_release_max_upright_error_deg",
                        os.environ.get(
                            "ROUNDTRIP_OUTBOUND_PRE_RELEASE_MAX_UPRIGHT_ERROR_DEG",
                            25.0,
                        ),
                    )
                ),
            ),
            "roundtrip_pre_release_max_xy_error_m": max(
                0.0,
                float(
                    cfg.get(
                        "roundtrip_pre_release_max_xy_error_m",
                        os.environ.get("ROUNDTRIP_PRE_RELEASE_MAX_XY_ERROR_M", 0.12),
                    )
                ),
            ),
            "roundtrip_pre_release_max_vertical_error_m": max(
                0.0,
                float(
                    cfg.get(
                        "roundtrip_pre_release_max_vertical_error_m",
                        os.environ.get("ROUNDTRIP_PRE_RELEASE_MAX_VERTICAL_ERROR_M", 0.10),
                    )
                ),
            ),
            "place_max_vertical_error_m": max(
                0.0,
                float(
                    cfg.get(
                        "place_max_vertical_error_m",
                        os.environ.get("PICK_PLACE_MAX_VERTICAL_ERROR_M", 0.04),
                    )
                ),
            ),
            "use_live_pick_place_target": config_bool(
                cfg.get(
                    "use_live_pick_place_target",
                    os.environ.get("PICK_PLACE_USE_LIVE_TARGET", False),
                )
            ),
            "scene_metadata_path": str(cfg.get("scene_metadata_path", "")),
            "server_url": str(cfg.get("motion_server_url", os.environ.get("MOTION_SERVER_URL", "http://127.0.0.1:18765/generate"))),
            "kimodo_motion_dir": str(cfg.get("kimodo_motion_dir", os.environ.get("KIMODO_MOTION_DIR", ""))),
            "num_transition_frames": int(cfg.get("num_transition_frames", 5)),
            "approach_idle_frames": int(cfg.get("approach_idle_frames", 45)),
            "approach_walk_frames": int(cfg.get("approach_walk_frames", 120)),
            "approach_frames": int(cfg.get("approach_frames", 60)),
            "place_idle_frames": int(cfg.get("place_idle_frames", 20)),
            "place_walk_frames": int(
                os.environ.get("PLACE_WALK_FRAMES", cfg.get("place_walk_frames", 120))
            ),
            "place_frames": int(cfg.get("place_frames", 60)),
            "approach_prompt": str(cfg.get("approach_motion_prompt", "a person walk forward")),
            "place_prompt": str(cfg.get("place_motion_prompt", "keep holding the bottle, walk to the second table, and stop at a right-hand preplace pose above the table")),
            "approach_prompt_texts": config_optional_str_list(
                cfg.get("approach_prompt_texts", os.environ.get("APPROACH_PROMPT_TEXTS_JSON"))
            ),
            "place_prompt_texts": config_optional_str_list(
                cfg.get("place_prompt_texts", os.environ.get("PLACE_PROMPT_TEXTS_JSON"))
            ),
            "approach_prompt_num_frames": config_optional_int_list(
                cfg.get("approach_prompt_num_frames", os.environ.get("APPROACH_PROMPT_NUM_FRAMES_JSON"))
            ),
            "place_prompt_num_frames": config_optional_int_list(
                cfg.get("place_prompt_num_frames", os.environ.get("PLACE_PROMPT_NUM_FRAMES_JSON"))
            ),
            "pick_motion_started": False,
            "place_motion_started": False,
            "retry_count": 0,
            "bootstrap_motion_file": bootstrap_motion_file,
            "manual_motion_approval": config_bool(cfg.get("manual_motion_approval", False)),
            "defer_initial_request": config_bool(cfg.get("defer_initial_request", False)),
            "defer_place_request": config_bool(cfg.get("defer_place_request", False)),
            "use_initial_motion_file": config_bool(cfg.get("use_initial_motion_file", False)),
            "initial_motion_file": str(cfg.get("initial_motion_file", "")),
            "reset_to_motion_start_before_pick_tracking": config_bool(
                cfg.get(
                    "reset_to_motion_start_before_pick_tracking",
                    os.environ.get("PICK_PLACE_RESET_TO_MOTION_START_BEFORE_PICK_TRACKING", "true"),
                )
            ),
            "approach_user_approved": (not config_bool(cfg.get("manual_motion_approval", False))),
            "place_user_approved": (not config_bool(cfg.get("manual_motion_approval", False))),
            "approach_auto_execute_when_ready": False,
            "place_auto_execute_when_ready": False,
            "web_ui_attached": False,
            "web_execution_enabled": config_bool(cfg.get("web_execution_enabled", True)),
            "pick_test_only": config_bool(
                cfg.get("pick_test_only", os.environ.get("PICK_PLACE_PICK_TEST_ONLY", False))
            ),
            "stop_on_pick_test_success": config_bool(
                cfg.get(
                    "stop_on_pick_test_success",
                    os.environ.get("PICK_PLACE_STOP_ON_PICK_TEST_SUCCESS", False),
                )
            ),
            "stop_on_auto_reset": config_bool(
                cfg.get(
                    "stop_on_auto_reset",
                    os.environ.get("PICK_PLACE_STOP_ON_AUTO_RESET", False),
                )
            ),
            "motion_start_stabilization_enabled": config_bool(
                motion_start_stabilization_cfg.get(
                    "enabled",
                    os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_ENABLED", "true"),
                )
            ),
            "motion_start_stabilization_active": False,
            "motion_start_stabilization_next_stage": None,
            "motion_start_stabilization_label": None,
            "motion_start_stabilization_start_timer": None,
            "motion_start_stabilization_stable_steps": 0,
            "stand_pre_switch_stabilization_enabled": config_bool(
                cfg.get(
                    "stand_pre_switch_stabilization_enabled",
                    os.environ.get("PICK_PLACE_STAND_PRE_SWITCH_STABILIZATION_ENABLED", "true"),
                )
            ),
            "stand_pre_switch_stabilization_done": False,
            "stand_pre_switch_stabilization_start_timer": None,
            "stand_pre_switch_stabilization_stable_steps": 0,
            "stand_pre_switch_stabilization_last_log_timer": None,
            "stand_pre_switch_aligned_motion_file": None,
            "stand_pre_switch_aligned_for_motion_file": None,
            "stand_pre_switch_stabilization_release_on_body_stable": config_bool(
                cfg.get(
                    "stand_pre_switch_stabilization_release_on_body_stable",
                    os.environ.get("PICK_PLACE_STAND_PRE_SWITCH_RELEASE_ON_BODY_STABLE", "true"),
                )
            ),
            "motion_start_stabilization_min_steps": max(
                0,
                int(
                    motion_start_stabilization_cfg.get(
                        "min_steps",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_MIN_STEPS", 60),
                    )
                ),
            ),
            "motion_start_stabilization_required_stable_steps": max(
                1,
                int(
                    motion_start_stabilization_cfg.get(
                        "stable_steps",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_STABLE_STEPS", 30),
                    )
                ),
            ),
            "motion_start_stabilization_max_steps": max(
                1,
                int(
                    motion_start_stabilization_cfg.get(
                        "max_steps",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_MAX_STEPS", 500),
                    )
                ),
            ),
            "motion_start_stabilization_max_base_lin_vel": max(
                0.0,
                float(
                    motion_start_stabilization_cfg.get(
                        "max_base_lin_vel",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_MAX_BASE_LIN_VEL", 0.08),
                    )
                ),
            ),
            "motion_start_stabilization_max_base_ang_vel": max(
                0.0,
                float(
                    motion_start_stabilization_cfg.get(
                        "max_base_ang_vel",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_MAX_BASE_ANG_VEL", 0.20),
                    )
                ),
            ),
            "motion_start_stabilization_max_dof_vel": max(
                0.0,
                float(
                    motion_start_stabilization_cfg.get(
                        "max_dof_vel",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_MAX_DOF_VEL", 0.70),
                    )
                ),
            ),
            "motion_start_stabilization_max_roll_pitch": max(
                0.0,
                float(
                    motion_start_stabilization_cfg.get(
                        "max_roll_pitch",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_MAX_ROLL_PITCH", 0.25),
                    )
                ),
            ),
            "motion_start_stabilization_min_height": max(
                0.0,
                float(
                    motion_start_stabilization_cfg.get(
                        "min_height",
                        os.environ.get(
                            "PICK_PLACE_MOTION_START_STABILIZATION_MIN_HEIGHT",
                            OmegaConf.select(self.cfg, "deploy.fall_reset_min_height", default=0.25),
                        ),
                    )
                ),
            ),
            "motion_start_stabilization_max_dof_error": max(
                0.0,
                float(
                    motion_start_stabilization_cfg.get(
                        "max_dof_error",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_MAX_DOF_ERROR", 0.22),
                    )
                ),
            ),
            "motion_start_stabilization_release_on_body_stable": config_bool(
                motion_start_stabilization_cfg.get(
                    "release_on_body_stable",
                    os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_RELEASE_ON_BODY_STABLE", "false"),
                )
            ),
            "motion_start_stabilization_timeout_action": str(
                motion_start_stabilization_cfg.get(
                    "timeout_action",
                    os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_TIMEOUT_ACTION", "continue"),
                )
            ).strip().lower(),
            "motion_start_stabilization_log_interval_steps": max(
                1,
                int(
                    motion_start_stabilization_cfg.get(
                        "log_interval_steps",
                        os.environ.get("PICK_PLACE_MOTION_START_STABILIZATION_LOG_INTERVAL_STEPS", 50),
                    )
                ),
            ),
            "approach_constraints_override_path": config_optional_path(
                cfg.get(
                    "approach_constraints_override_path",
                    os.environ.get("APPROACH_CONSTRAINTS_OVERRIDE_PATH"),
                )
            ),
            "place_constraints_override_path": config_optional_path(
                cfg.get(
                    "place_constraints_override_path",
                    os.environ.get("PLACE_CONSTRAINTS_OVERRIDE_PATH"),
                )
            ),
            "approach_root_waypoints_scene_xy": config_waypoints_scene_xy(
                cfg.get(
                    "approach_root_waypoints_scene_xy",
                    os.environ.get("APPROACH_ROOT_WAYPOINTS_SCENE_XY"),
                )
            ),
            "place_root_waypoints_scene_xy": config_waypoints_scene_xy(
                cfg.get(
                    "place_root_waypoints_scene_xy",
                    os.environ.get("PLACE_ROOT_WAYPOINTS_SCENE_XY"),
                )
            ),
            "post_grasp_reverse_enabled": config_bool(
                cfg.get(
                    "post_grasp_reverse_enabled",
                    os.environ.get("PICK_PLACE_POST_GRASP_REVERSE_ENABLED", False),
                )
            ),
            "place_preserve_carry_upper_body": config_bool(
                cfg.get(
                    "place_preserve_carry_upper_body",
                    os.environ.get(
                        "PICK_PLACE_PRESERVE_CARRY_UPPER_BODY", False
                    ),
                )
            ),
            "task10_continue_after_grasp_failure": config_bool(
                cfg.get(
                    "task10_continue_after_grasp_failure",
                    os.environ.get("TASK10_CONTINUE_AFTER_GRASP_FAILURE", False),
                )
            ),
            "task10_grasp_failed_but_continuing": False,
            "post_grasp_reverse_interpolation_frames": max(
                1,
                int(
                    cfg.get(
                        "post_grasp_reverse_interpolation_frames",
                        os.environ.get(
                            "PICK_PLACE_POST_GRASP_REVERSE_INTERPOLATION_FRAMES",
                            cfg.get("ik_grasp_interpolation_frames", os.environ.get("IK_GRASP_INTERPOLATION_FRAMES", 90)),
                        ),
                    )
                ),
            ),
            "post_grasp_reverse_terminal_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "post_grasp_reverse_terminal_hold_frames",
                        os.environ.get(
                            "PICK_PLACE_POST_GRASP_REVERSE_TERMINAL_HOLD_FRAMES",
                            cfg.get("ik_grasp_hold_frames", os.environ.get("IK_GRASP_HOLD_FRAMES", 30)),
                        ),
                    )
                ),
            ),
            "post_grasp_reverse_end_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "post_grasp_reverse_end_hold_frames",
                        os.environ.get("PICK_PLACE_POST_GRASP_REVERSE_END_HOLD_FRAMES", 20),
                    )
                ),
            ),
            "post_grasp_reverse_start_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "post_grasp_reverse_start_hold_frames",
                        os.environ.get(
                            "PICK_PLACE_POST_GRASP_REVERSE_START_HOLD_FRAMES", 0
                        ),
                    )
                ),
            ),
            "post_grasp_reverse_settle_min_steps": max(
                0,
                int(
                    cfg.get(
                        "post_grasp_reverse_settle_min_steps",
                        os.environ.get(
                            "PICK_PLACE_POST_GRASP_REVERSE_SETTLE_MIN_STEPS", 90
                        ),
                    )
                ),
            ),
            "post_grasp_reverse_settle_required_stable_steps": max(
                1,
                int(
                    cfg.get(
                        "post_grasp_reverse_settle_required_stable_steps",
                        os.environ.get(
                            "PICK_PLACE_POST_GRASP_REVERSE_SETTLE_REQUIRED_STABLE_STEPS",
                            15,
                        ),
                    )
                ),
            ),
            "post_grasp_reverse_settle_max_steps": max(
                1,
                int(
                    cfg.get(
                        "post_grasp_reverse_settle_max_steps",
                        os.environ.get(
                            "PICK_PLACE_POST_GRASP_REVERSE_SETTLE_MAX_STEPS", 300
                        ),
                    )
                ),
            ),
            "post_grasp_reverse_settle_max_arm_error_rad": max(
                0.0,
                float(
                    cfg.get(
                        "post_grasp_reverse_settle_max_arm_error_rad",
                        os.environ.get(
                            "PICK_PLACE_POST_GRASP_REVERSE_SETTLE_MAX_ARM_ERROR_RAD",
                            0.32,
                        ),
                    )
                ),
            ),
            "task10_pedal_drop_ik_enabled": config_bool(
                cfg.get(
                    "task10_pedal_drop_ik_enabled",
                    os.environ.get("TASK10_PEDAL_DROP_IK_ENABLED", False),
                )
            ),
            "task10_pedal_drop_ik_append_enabled": config_bool(
                cfg.get(
                    "task10_pedal_drop_ik_append_enabled",
                    os.environ.get(
                        "TASK10_PEDAL_DROP_IK_APPEND_ENABLED", True
                    ),
                )
            ),
            "task10_drawer_ik_enabled": config_bool(
                cfg.get(
                    "task10_drawer_ik_enabled",
                    os.environ.get("TASK10_DRAWER_IK_ENABLED", False),
                )
            ),
            "task10_drawer_sequential_manipulation_enabled": config_bool(
                cfg.get(
                    "task10_drawer_sequential_manipulation_enabled",
                    os.environ.get(
                        "TASK10_DRAWER_SEQUENTIAL_MANIPULATION_ENABLED", True
                    ),
                )
            ),
            "task10_drawer_sequential_manipulation_started": False,
            "task10_drawer_navigation_motion_prepared": False,
            "task10_drawer_cached_manipulation_motion_file": None,
            "task10_drawer_manipulation_cache_hit": False,
            "task10_drawer_runtime_replan_cache_dir": None,
            "task10_drawer_left_flick_target_bias_xyz": (
                drawer_handle_bias.tolist()
            ),
            "task10_drawer_handle_replan_count": 0,
            "task10_drawer_handle_gate_passed": False,
            "task10_drawer_handle_gate": None,
            "task10_drawer_place_route_root_end_frame": None,
            "task10_drawer_place_route_summary_path": None,
            "task10_drawer_place_terminal_root_xy": None,
            "task10_drawer_place_terminal_root_yaw_rad": None,
            "task10_drawer_sequential_arrival_stable_steps": 0,
            "task10_drawer_sequential_arrival_last_log_timer": -100000,
            "task10_drawer_navigation_terminal_hold_frames": max(
                1,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_NAVIGATION_TERMINAL_HOLD_FRAMES", 90
                    )
                ),
            ),
            "task10_drawer_navigation_terminal_blend_frames": max(
                0,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_NAVIGATION_TERMINAL_BLEND_FRAMES", 60
                    )
                ),
            ),
            "task10_drawer_finger_flick_enabled": config_bool(
                cfg.get(
                    "task10_drawer_finger_flick_enabled",
                    os.environ.get("TASK10_DRAWER_FINGER_FLICK_ENABLED", False),
                )
            ),
            "task10_drawer_post_release_reverse_enabled": config_bool(
                cfg.get(
                    "task10_drawer_post_release_reverse_enabled",
                    os.environ.get(
                        "TASK10_DRAWER_POST_RELEASE_REVERSE_ENABLED", True
                    ),
                )
            ),
            "task10_drawer_reference_open_angle_rad": float(
                cfg.get(
                    "task10_drawer_reference_open_angle_rad",
                    os.environ.get(
                        "TASK10_DRAWER_REFERENCE_OPEN_ANGLE_RAD", 1.48
                    ),
                )
            ),
            "task10_drawer_close_overshoot_fraction": float(
                cfg.get(
                    "task10_drawer_close_overshoot_fraction",
                    os.environ.get(
                        "TASK10_DRAWER_CLOSE_OVERSHOOT_FRACTION", 0.35
                    ),
                )
            ),
            "task10_drawer_min_open_angle_rad": max(
                0.0,
                float(
                    cfg.get(
                        "task10_drawer_min_open_angle_rad",
                        os.environ.get("TASK10_DRAWER_MIN_OPEN_ANGLE_RAD", 1.30),
                    )
                ),
            ),
            "task10_drawer_left_open_pull_down_offset_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_OPEN_PULL_DOWN_OFFSET_M", 0.005
                    )
                ),
            ),
            "task10_drawer_left_flick_contact_height_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_CONTACT_HEIGHT_M", 0.055
                    )
                ),
            ),
            "task10_drawer_left_flick_press_depth_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_PRESS_DEPTH_M", 0.030
                    )
                ),
            ),
            "task10_drawer_left_flick_contact_inset_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_CONTACT_INSET_M", 0.025
                    )
                ),
            ),
            "task10_drawer_left_flick_follow_inset_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_FOLLOW_INSET_M", 0.025
                    )
                ),
            ),
            "task10_drawer_left_flick_pre_backoff_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_PRE_BACKOFF_M", 0.140
                    )
                ),
            ),
            "task10_drawer_left_flick_open_hold_inset_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_OPEN_HOLD_INSET_M", 0.0
                    )
                ),
            ),
            "task10_drawer_left_flick_open_hold_lift_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_OPEN_HOLD_LIFT_M", 0.040
                    )
                ),
            ),
            "task10_drawer_left_flick_open_hold_lateral_release_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_OPEN_HOLD_LATERAL_RELEASE_M",
                        0.100,
                    )
                ),
            ),
            "task10_drawer_left_flick_lateral_offset_m": float(
                os.environ.get(
                    "TASK10_DRAWER_LEFT_FLICK_LATERAL_OFFSET_M", 0.0
                )
            ),
            "task10_drawer_handle_crouch_m": max(
                0.0,
                float(os.environ.get("TASK10_DRAWER_HANDLE_CROUCH_M", 0.04)),
            ),
            "task10_drawer_left_flick_safe_withdraw_inset_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_SAFE_WITHDRAW_INSET_M", 0.030
                    )
                ),
            ),
            "task10_drawer_left_flick_safe_withdraw_height_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_SAFE_WITHDRAW_HEIGHT_M", 0.080
                    )
                ),
            ),
            "task10_drawer_left_flick_safe_lift_height_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_SAFE_LIFT_HEIGHT_M", 0.200
                    )
                ),
            ),
            "task10_drawer_left_flick_clearance_backoff_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_CLEARANCE_BACKOFF_M", 0.11
                    )
                ),
            ),
            "task10_drawer_left_flick_clearance_height_m": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_CLEARANCE_HEIGHT_M", 0.10
                    )
                ),
            ),
            "task10_drawer_max_closed_angle_rad": max(
                0.0,
                float(
                    cfg.get(
                        "task10_drawer_max_closed_angle_rad",
                        os.environ.get(
                            "TASK10_DRAWER_MAX_CLOSED_ANGLE_RAD", 0.12
                        ),
                    )
                ),
            ),
            "task10_drawer_left_prehandle_frames": max(
                1, int(os.environ.get("TASK10_DRAWER_LEFT_PREHANDLE_FRAMES", 45))
            ),
            "task10_drawer_pre_manipulation_hold_frames": max(
                0,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_PRE_MANIPULATION_HOLD_FRAMES", 0
                    )
                ),
            ),
            "task10_drawer_left_flick_safe_lift_frames": max(
                1,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_SAFE_LIFT_FRAMES", 60
                    )
                ),
            ),
            "task10_drawer_left_flick_safe_lift_hold_frames": max(
                1,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_SAFE_LIFT_HOLD_FRAMES", 60
                    )
                ),
            ),
            "task10_drawer_left_handle_frames": max(
                1, int(os.environ.get("TASK10_DRAWER_LEFT_HANDLE_FRAMES", 30))
            ),
            "task10_drawer_left_grasp_hold_frames": max(
                1,
                int(os.environ.get("TASK10_DRAWER_LEFT_GRASP_HOLD_FRAMES", 60)),
            ),
            "task10_drawer_left_flick_feedback_hold_frames": max(
                1,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_FLICK_FEEDBACK_HOLD_FRAMES", 120
                    )
                ),
            ),
            "task10_drawer_left_pull_mid_frames": max(
                1, int(os.environ.get("TASK10_DRAWER_LEFT_PULL_MID_FRAMES", 45))
            ),
            "task10_drawer_left_pull_open_frames": max(
                1,
                int(os.environ.get("TASK10_DRAWER_LEFT_PULL_OPEN_FRAMES", 45)),
            ),
            "task10_drawer_open_hold_frames": max(
                1, int(os.environ.get("TASK10_DRAWER_OPEN_HOLD_FRAMES", 60))
            ),
            "task10_drawer_open_contact_hold_frames": max(
                1,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_OPEN_CONTACT_HOLD_FRAMES", 60
                    )
                ),
            ),
            "task10_drawer_left_clear_after_open_frames": max(
                1,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_CLEAR_AFTER_OPEN_FRAMES", 45
                    )
                ),
            ),
            "task10_drawer_left_clear_stable_hold_frames": max(
                1,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_CLEAR_STABLE_HOLD_FRAMES", 60
                    )
                ),
            ),
            "task10_drawer_right_preplace_frames": max(
                1, int(os.environ.get("TASK10_DRAWER_RIGHT_PREPLACE_FRAMES", 45))
            ),
            "task10_drawer_right_place_frames": max(
                1, int(os.environ.get("TASK10_DRAWER_RIGHT_PLACE_FRAMES", 60))
            ),
            "task10_drawer_right_release_hold_frames": max(
                1,
                int(
                    os.environ.get("TASK10_DRAWER_RIGHT_RELEASE_HOLD_FRAMES", 45)
                ),
            ),
            "task10_drawer_terminal_hold_frames": max(
                0, int(os.environ.get("TASK10_DRAWER_TERMINAL_HOLD_FRAMES", 30))
            ),
            "task10_drawer_right_place_interaction_offset_m": float(
                os.environ.get(
                    "TASK10_DRAWER_RIGHT_PLACE_INTERACTION_OFFSET_M", -0.11
                )
            ),
            "task10_drawer_right_place_lateral_offset_m": float(
                os.environ.get(
                    "TASK10_DRAWER_RIGHT_PLACE_LATERAL_OFFSET_M", 0.12
                )
            ),
            "task10_drawer_right_place_height_offset_m": float(
                os.environ.get(
                    "TASK10_DRAWER_RIGHT_PLACE_HEIGHT_OFFSET_M", 0.12
                )
            ),
            "task10_drawer_right_place_world_x_rotation_deg": float(
                os.environ.get(
                    "TASK10_DRAWER_RIGHT_PLACE_WORLD_X_ROTATION_DEG", -90.0
                )
            ),
            "task10_drawer_right_place_rotation_weight": max(
                0.0,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_RIGHT_PLACE_ROTATION_WEIGHT", 6.0
                    )
                ),
            ),
            "task10_drawer_reverse_end_hold_frames": max(
                0,
                int(os.environ.get("TASK10_DRAWER_REVERSE_END_HOLD_FRAMES", 30)),
            ),
            "task10_drawer_post_release_stable_hold_frames": max(
                0,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_POST_RELEASE_STABLE_HOLD_FRAMES", 75
                    )
                ),
            ),
            "task10_drawer_closed_handle_hold_frames": max(
                0,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_CLOSED_HANDLE_HOLD_FRAMES",
                        60,
                    )
                ),
            ),
            "task10_drawer_left_index_retract_hold_frames": max(
                0,
                int(
                    os.environ.get(
                        "TASK10_DRAWER_LEFT_INDEX_RETRACT_HOLD_FRAMES", 30
                    )
                ),
            ),
            "task10_drawer_left_index_retract_fraction": float(
                np.clip(
                    float(
                        os.environ.get(
                            "TASK10_DRAWER_LEFT_INDEX_RETRACT_FRACTION", 0.65
                        )
                    ),
                    0.0,
                    1.0,
                )
            ),
            "task10_drawer_ik_max_root_translation_m": max(
                0.001,
                float(
                    os.environ.get(
                        "TASK10_DRAWER_IK_MAX_ROOT_TRANSLATION_M", 0.08
                    )
                ),
            ),
            "task10_drawer_ik_max_root_yaw_rad": max(
                0.001,
                float(os.environ.get("TASK10_DRAWER_IK_MAX_ROOT_YAW_RAD", 0.04)),
            ),
            "task10_drawer_ik_max_nfev": max(
                1, int(os.environ.get("TASK10_DRAWER_IK_MAX_NFEV", 360))
            ),
            "task10_drawer_ik_summary": None,
            "task10_drawer_release_gate": None,
            "task10_drawer_final_result": None,
            "task10_drawer_left_gripper_released": False,
            "task10_post_drop_reverse_enabled": config_bool(
                cfg.get(
                    "task10_post_drop_reverse_enabled",
                    os.environ.get("TASK10_POST_DROP_REVERSE_ENABLED", False),
                )
            ),
            "task10_post_drop_synchronized_recovery_enabled": config_bool(
                cfg.get(
                    "task10_post_drop_synchronized_recovery_enabled",
                    os.environ.get(
                        "TASK10_POST_DROP_SYNCHRONIZED_RECOVERY_ENABLED", True
                    ),
                )
            ),
            "task10_post_drop_reverse_end_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_post_drop_reverse_end_hold_frames",
                        os.environ.get("TASK10_POST_DROP_REVERSE_END_HOLD_FRAMES", 30),
                    )
                ),
            ),
            "pause_simulation_during_place_planning": config_bool(
                cfg.get(
                    "pause_simulation_during_place_planning",
                    os.environ.get(
                        "PICK_PLACE_PAUSE_SIMULATION_DURING_PLACE_PLANNING",
                        True,
                    ),
                )
            ),
            "place_planning_pause_started_wall_time": None,
            "place_planning_pause_finished_wall_time": None,
            "place_planning_pause_sim_time": None,
            "place_planning_pause_timer": None,
            "place_planning_pause_motion_timer": None,
            "place_planning_pause_logged": False,
            "task10_place_start_continuity_enabled": config_bool(
                cfg.get(
                    "task10_place_start_continuity_enabled",
                    os.environ.get("TASK10_PLACE_START_CONTINUITY_ENABLED", True),
                )
            ),
            "task10_place_start_continuity_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_place_start_continuity_frames",
                        os.environ.get("TASK10_PLACE_START_CONTINUITY_FRAMES", 45),
                    )
                ),
            ),
            "task10_place_start_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_place_start_hold_frames",
                        os.environ.get("TASK10_PLACE_START_HOLD_FRAMES", 0),
                    )
                ),
            ),
            "task10_place_motion_start_stabilization_max_steps": max(
                1,
                int(
                    cfg.get(
                        "task10_place_motion_start_stabilization_max_steps",
                        os.environ.get(
                            "TASK10_PLACE_MOTION_START_STABILIZATION_MAX_STEPS",
                            500,
                        ),
                    )
                ),
            ),
            "task10_drop_hand_target_world": config_vec3(
                cfg.get(
                    "task10_drop_hand_target_world",
                    os.environ.get("TASK10_DROP_HAND_TARGET_WORLD"),
                ),
                [0.90, -0.62, 0.93],
            ),
            "task10_pedal_foot_target_world": config_vec3(
                cfg.get(
                    "task10_pedal_foot_target_world",
                    os.environ.get("TASK10_PEDAL_FOOT_TARGET_WORLD"),
                ),
                [1.13, -0.62, 0.041],
            ),
            "task10_left_prestep_target_world": config_vec3(
                cfg.get(
                    "task10_left_prestep_target_world",
                    os.environ.get("TASK10_LEFT_PRESTEP_TARGET_WORLD"),
                ),
                [1.2675, -0.86125, -0.01],
            ),
            "task10_left_prestep_interpolation_frames": max(
                12,
                int(
                    cfg.get(
                        "task10_left_prestep_interpolation_frames",
                        os.environ.get(
                            "TASK10_LEFT_PRESTEP_INTERPOLATION_FRAMES", 36
                        ),
                    )
                ),
            ),
            "task10_left_prestep_load_transfer_frames": max(
                1,
                int(
                    cfg.get(
                        "task10_left_prestep_load_transfer_frames",
                        os.environ.get(
                            "TASK10_LEFT_PRESTEP_LOAD_TRANSFER_FRAMES", 24
                        ),
                    )
                ),
            ),
            "task10_left_prestep_stabilization_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_left_prestep_stabilization_frames",
                        os.environ.get(
                            "TASK10_LEFT_PRESTEP_STABILIZATION_FRAMES", 24
                        ),
                    )
                ),
            ),
            "task10_left_prestep_lift_clearance_m": max(
                0.04,
                float(
                    cfg.get(
                        "task10_left_prestep_lift_clearance_m",
                        os.environ.get(
                            "TASK10_LEFT_PRESTEP_LIFT_CLEARANCE_M", 0.12
                        ),
                    )
                ),
            ),
            "task10_left_prestep_root_shift_m": max(
                0.0,
                float(
                    cfg.get(
                        "task10_left_prestep_root_shift_m",
                        os.environ.get("TASK10_LEFT_PRESTEP_ROOT_SHIFT_M", 0.06),
                    )
                ),
            ),
            "task10_pedal_drop_ik_interpolation_frames": max(
                1,
                int(
                    cfg.get(
                        "task10_pedal_drop_ik_interpolation_frames",
                        os.environ.get("TASK10_PEDAL_DROP_IK_INTERPOLATION_FRAMES", 15),
                    )
                ),
            ),
            "task10_post_press_stabilization_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_post_press_stabilization_frames",
                        os.environ.get(
                            "TASK10_POST_PRESS_STABILIZATION_FRAMES", 30
                        ),
                    )
                ),
            ),
            "task10_pedal_high_lift_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_pedal_high_lift_hold_frames",
                        os.environ.get("TASK10_PEDAL_HIGH_LIFT_HOLD_FRAMES", 0),
                    )
                ),
            ),
            "task10_pedal_descent_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_pedal_descent_frames",
                        os.environ.get("TASK10_PEDAL_DESCENT_FRAMES", 0),
                    )
                ),
            ),
            "task10_pedal_pre_press_tracking_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_pedal_pre_press_tracking_hold_frames",
                        os.environ.get(
                            "TASK10_PEDAL_PRE_PRESS_TRACKING_HOLD_FRAMES", 0
                        ),
                    )
                ),
            ),
            "task10_pedal_pre_lift_load_transfer_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_pedal_pre_lift_load_transfer_frames",
                        os.environ.get(
                            "TASK10_PEDAL_PRE_LIFT_LOAD_TRANSFER_FRAMES", 30
                        ),
                    )
                ),
            ),
            "task10_pedal_pre_lift_load_fraction": min(
                1.0,
                max(
                    0.0,
                    float(
                        cfg.get(
                            "task10_pedal_pre_lift_load_fraction",
                            os.environ.get(
                                "TASK10_PEDAL_PRE_LIFT_LOAD_FRACTION", 0.075
                            ),
                        )
                    ),
                ),
            ),
            "task10_pedal_press_frames": max(
                1,
                int(
                    cfg.get(
                        "task10_pedal_press_frames",
                        os.environ.get("TASK10_PEDAL_PRESS_FRAMES", 9),
                    )
                ),
            ),
            "task10_pedal_press_load_fraction": min(
                1.0,
                max(
                    0.0,
                    float(
                        cfg.get(
                            "task10_pedal_press_load_fraction",
                            os.environ.get(
                                "TASK10_PEDAL_PRESS_LOAD_FRACTION", 1.0
                            ),
                        )
                    ),
                ),
            ),
            "task10_pedal_drop_ik_hold_frames": max(
                1,
                int(
                    cfg.get(
                        "task10_pedal_drop_ik_hold_frames",
                        os.environ.get("TASK10_PEDAL_DROP_IK_HOLD_FRAMES", 45),
                    )
                ),
            ),
            "task10_pedal_load_transfer_frames": max(
                1,
                int(
                    cfg.get(
                        "task10_pedal_load_transfer_frames",
                        os.environ.get("TASK10_PEDAL_LOAD_TRANSFER_FRAMES", 30),
                    )
                ),
            ),
            "task10_pedal_stabilization_frames": max(
                0,
                int(
                    cfg.get(
                        "task10_pedal_stabilization_frames",
                        os.environ.get("TASK10_PEDAL_STABILIZATION_FRAMES", 30),
                    )
                ),
            ),
            "task10_drop_hand_reach_frames": max(
                1,
                int(
                    cfg.get(
                        "task10_drop_hand_reach_frames",
                        os.environ.get("TASK10_DROP_HAND_REACH_FRAMES", 60),
                    )
                ),
            ),
            "task10_pedal_drop_ik_max_nfev": max(
                1,
                int(
                    cfg.get(
                        "task10_pedal_drop_ik_max_nfev",
                        os.environ.get("TASK10_PEDAL_DROP_IK_MAX_NFEV", 240),
                    )
                ),
            ),
            "task10_pedal_lift_clearance_m": max(
                0.04,
                float(
                    cfg.get(
                        "task10_pedal_lift_clearance_m",
                        os.environ.get("TASK10_PEDAL_LIFT_CLEARANCE_M", 0.1475),
                    )
                ),
            ),
            "task10_pedal_ik_max_root_translation_m": max(
                0.001,
                float(
                    cfg.get(
                        "task10_pedal_ik_max_root_translation_m",
                        os.environ.get(
                                "TASK10_PEDAL_IK_MAX_ROOT_TRANSLATION_M", 0.12
                            ),
                    )
                ),
            ),
            "task10_pedal_com_shift_toward_foot_m": max(
                0.0,
                float(
                    cfg.get(
                        "task10_pedal_com_shift_toward_foot_m",
                        os.environ.get(
                            "TASK10_PEDAL_COM_SHIFT_TOWARD_FOOT_M", 0.10
                        ),
                    )
                ),
            ),
            "task10_pedal_ik_max_root_yaw_rad": max(
                0.001,
                float(
                    cfg.get(
                        "task10_pedal_ik_max_root_yaw_rad",
                        os.environ.get("TASK10_PEDAL_IK_MAX_ROOT_YAW_RAD", 0.02),
                    )
                ),
            ),
            "task10_min_pedal_press_m": max(
                0.0,
                float(
                    cfg.get(
                        "task10_min_pedal_press_m",
                        os.environ.get("TASK10_MIN_PEDAL_PRESS_M", 0.035),
                    )
                ),
            ),
            "task10_min_lid_open_rad": max(
                0.0,
                float(
                    cfg.get(
                        "task10_min_lid_open_rad",
                        os.environ.get("TASK10_MIN_LID_OPEN_RAD", 1.20),
                    )
                ),
            ),
            "task10_pedal_joint_name": str(
                cfg.get(
                    "task10_pedal_joint_name",
                    os.environ.get("TASK10_PEDAL_JOINT_NAME", "task10_trash_pedal_slide"),
                )
            ),
            "task10_pedal_press_sign": float(
                cfg.get(
                    "task10_pedal_press_sign",
                    os.environ.get("TASK10_PEDAL_PRESS_SIGN", -1.0),
                )
            ),
            "task10_pedal_press_scale_m_per_qpos": float(
                cfg.get(
                    "task10_pedal_press_scale_m_per_qpos",
                    os.environ.get("TASK10_PEDAL_PRESS_SCALE_M_PER_QPOS", 1.0),
                )
            ),
            "task10_lid_joint_name": str(
                cfg.get(
                    "task10_lid_joint_name",
                    os.environ.get("TASK10_LID_JOINT_NAME", "step_trash_can_lid_hinge"),
                )
            ),
            "task10_lid_open_sign": float(
                cfg.get(
                    "task10_lid_open_sign",
                    os.environ.get("TASK10_LID_OPEN_SIGN", 1.0),
                )
            ),
            "approach_num_frames_override": config_optional_int(
                cfg.get("approach_num_frames_override", os.environ.get("APPROACH_NUM_FRAMES_OVERRIDE"))
            ),
            "place_num_frames_override": config_optional_int(
                cfg.get("place_num_frames_override", os.environ.get("PLACE_NUM_FRAMES_OVERRIDE"))
            ),
            "hand_backoff": float(cfg.get("hand_backoff", 0.30)),
            "approach_backoff": float(cfg.get("approach_backoff", 0.00)),
            "hand_left_offset": float(cfg.get("hand_left_offset", 0.12)),
            "hand_height_offset": float(cfg.get("hand_height_offset", 0.00)),
            "robot_standoff": float(cfg.get("robot_standoff", 0.32)),
            "place_robot_standoff": float(
                cfg.get(
                    "place_robot_standoff",
                    os.environ.get("PLACE_ROBOT_STANDOFF", cfg.get("robot_standoff", 0.32)),
                )
            ),
            "approach_root_lowering": float(cfg.get("approach_root_lowering", 0.00)),
            "place_approach_root_lowering": float(
                cfg.get(
                    "place_approach_root_lowering",
                    os.environ.get("PLACE_APPROACH_ROOT_LOWERING", cfg.get("approach_root_lowering", 0.00)),
                )
            ),
            "approach_anchor_stride_frames": int(cfg.get("approach_anchor_stride_frames", 30)),
            "ee_hold_anchor_count": int(cfg.get("ee_hold_anchor_count", 3)),
            "root_mid_anchor_count": int(cfg.get("root_mid_anchor_count", os.environ.get("ROOT_MID_ANCHOR_COUNT", 2))),
            "approach_final_hold_frames": int(cfg.get("approach_final_hold_frames", 20)),
            "right_hand_root_left_bias_m": float(cfg.get("right_hand_root_left_bias_m", 0.12)),
            "right_hand_object_pregrasp": config_bool(cfg.get("right_hand_object_pregrasp", True)),
            "right_hand_table_clearance_m": float(cfg.get("right_hand_table_clearance_m", 0.08)),
            "right_hand_root_object_backoff_m": float(cfg.get("right_hand_root_object_backoff_m", 0.55)),
            "place_right_hand_root_object_backoff_m": float(
                cfg.get(
                    "place_right_hand_root_object_backoff_m",
                    os.environ.get(
                        "PLACE_RIGHT_HAND_ROOT_OBJECT_BACKOFF_M",
                        cfg.get("right_hand_root_object_backoff_m", 0.55),
                    ),
                )
            ),
            "right_hand_root_solve_from_grasp": config_bool(cfg.get("right_hand_root_solve_from_grasp", True)),
            "place_right_hand_root_solve_from_grasp": config_bool(
                cfg.get(
                    "place_right_hand_root_solve_from_grasp",
                    os.environ.get(
                        "PLACE_RIGHT_HAND_ROOT_SOLVE_FROM_GRASP",
                        cfg.get("right_hand_root_solve_from_grasp", True),
                    ),
                )
            ),
            "right_hand_comfort_reach_offset": list(cfg.get("right_hand_comfort_reach_offset", [0.46, -0.16, 0.0])),
            "place_right_hand_comfort_reach_offset": config_vec3(
                cfg.get(
                    "place_right_hand_comfort_reach_offset",
                    os.environ.get("PLACE_RIGHT_HAND_COMFORT_REACH_OFFSET"),
                ),
                cfg.get("right_hand_comfort_reach_offset", [0.46, -0.16, 0.0]),
            ),
            "right_hand_final_pose_mode": pick_right_hand_final_pose_mode,
            "pick_right_hand_final_pose_mode": pick_right_hand_final_pose_mode,
            "place_right_hand_final_pose_mode": place_right_hand_final_pose_mode,
            "right_hand_rotation_mode": str(cfg.get("right_hand_rotation_mode", os.environ.get("RIGHT_HAND_ROTATION_MODE", "natural"))),
            "kimodo_walk_hand_pose": str(cfg.get("kimodo_walk_hand_pose", os.environ.get("KIMODO_WALK_HAND_POSE", "rest"))),
            "kimodo_walk_hand_template": str(
                cfg.get(
                    "kimodo_walk_hand_template",
                    os.environ.get(
                        "KIMODO_WALK_HAND_TEMPLATE",
                        "data/kimodo_motions/codex_mainchain_walk_hand_template_v1_constraints.json",
                    ),
                )
            ),
            "ik_grasp_root_enabled": config_bool(cfg.get("ik_grasp_root_enabled", os.environ.get("IK_GRASP_ROOT_ENABLED", True))),
            "place_ik_grasp_root_enabled": config_bool(
                cfg.get(
                    "place_ik_grasp_root_enabled",
                    os.environ.get(
                        "PLACE_IK_GRASP_ROOT_ENABLED",
                        cfg.get(
                            "ik_grasp_root_enabled",
                            os.environ.get("IK_GRASP_ROOT_ENABLED", True),
                        ),
                    ),
                )
            ),
            "ik_grasp_append_enabled": config_bool(cfg.get("ik_grasp_append_enabled", os.environ.get("IK_GRASP_APPEND_ENABLED", False))),
            "local_approach_grasp_ik_append_enabled": config_bool(
                cfg.get(
                    "local_approach_grasp_ik_append_enabled",
                    os.environ.get("LOCAL_APPROACH_GRASP_IK_APPEND_ENABLED", False),
                )
            ),
            "place_ik_grasp_append_enabled": config_bool(
                cfg.get(
                    "place_ik_grasp_append_enabled",
                    os.environ.get("PLACE_IK_GRASP_APPEND_ENABLED", False),
                )
            ),
            "fixed_root_place_from_post_grasp_enabled": config_bool(
                cfg.get(
                    "fixed_root_place_from_post_grasp_enabled",
                    os.environ.get(
                        "PICK_PLACE_FIXED_ROOT_PLACE_FROM_POST_GRASP_ENABLED",
                        False,
                    ),
                )
            ),
            "fixed_root_place_seed_hold_frames": max(
                1,
                int(
                    cfg.get(
                        "fixed_root_place_seed_hold_frames",
                        os.environ.get(
                            "PICK_PLACE_FIXED_ROOT_PLACE_SEED_HOLD_FRAMES", 50
                        ),
                    )
                ),
            ),
            "place_palm_down_waypoint_enabled": config_bool(
                cfg.get(
                    "place_palm_down_waypoint_enabled",
                    os.environ.get("PLACE_PALM_DOWN_WAYPOINT_ENABLED", False),
                )
            ),
            "place_palm_down_waypoint_backoff_m": float(
                cfg.get(
                    "place_palm_down_waypoint_backoff_m",
                    os.environ.get("PLACE_PALM_DOWN_WAYPOINT_BACKOFF_M", 0.12),
                )
            ),
            "place_palm_down_waypoint_lift_m": float(
                cfg.get(
                    "place_palm_down_waypoint_lift_m",
                    os.environ.get("PLACE_PALM_DOWN_WAYPOINT_LIFT_M", 0.14),
                )
            ),
            "place_palm_down_rim_z_m": float(
                cfg.get(
                    "place_palm_down_rim_z_m",
                    os.environ.get("PLACE_PALM_DOWN_RIM_Z_M", "-inf"),
                )
            ),
            "place_palm_down_rim_entry_clearance_m": float(
                cfg.get(
                    "place_palm_down_rim_entry_clearance_m",
                    os.environ.get(
                        "PLACE_PALM_DOWN_RIM_ENTRY_CLEARANCE_M", 0.0
                    ),
                )
            ),
            "place_palm_down_carried_object_below_center_m": max(
                0.0,
                float(
                    cfg.get(
                        "place_palm_down_carried_object_below_center_m",
                        os.environ.get(
                            "PLACE_PALM_DOWN_CARRIED_OBJECT_BELOW_CENTER_M", 0.0
                        ),
                    )
                ),
            ),
            "place_palm_down_waypoint_interpolation_frames": int(
                cfg.get(
                    "place_palm_down_waypoint_interpolation_frames",
                    os.environ.get(
                        "PLACE_PALM_DOWN_WAYPOINT_INTERPOLATION_FRAMES", 180
                    ),
                )
            ),
            "place_palm_down_waypoint_hold_frames": int(
                cfg.get(
                    "place_palm_down_waypoint_hold_frames",
                    os.environ.get("PLACE_PALM_DOWN_WAYPOINT_HOLD_FRAMES", 30),
                )
            ),
            "place_ik_grasp_interpolation_frames": int(
                cfg.get(
                    "place_ik_grasp_interpolation_frames",
                    os.environ.get(
                        "PLACE_IK_GRASP_INTERPOLATION_FRAMES",
                        cfg.get(
                            "ik_grasp_interpolation_frames",
                            os.environ.get("IK_GRASP_INTERPOLATION_FRAMES", 90),
                        ),
                    ),
                )
            ),
            "ik_grasp_kimodo_reach_hand": str(cfg.get("ik_grasp_kimodo_reach_hand", os.environ.get("IK_GRASP_KIMODO_REACH_HAND", "right"))),
            "ik_grasp_interpolation_frames": int(cfg.get("ik_grasp_interpolation_frames", os.environ.get("IK_GRASP_INTERPOLATION_FRAMES", 90))),
            "ik_grasp_hold_frames": int(cfg.get("ik_grasp_hold_frames", os.environ.get("IK_GRASP_HOLD_FRAMES", 30))),
            "roundtrip_left_pick_ik_hold_frames": int(
                cfg.get(
                    "roundtrip_left_pick_ik_hold_frames",
                    os.environ.get("ROUNDTRIP_LEFT_PICK_IK_HOLD_FRAMES", 30),
                )
            ),
            "roundtrip_left_pick_manual_route_frames": max(
                1,
                int(
                    cfg.get(
                        "roundtrip_left_pick_manual_route_frames",
                        os.environ.get("ROUNDTRIP_LEFT_PICK_MANUAL_ROUTE_FRAMES", 240),
                    )
                ),
            ),
            "roundtrip_direct_left_pick_enabled": config_bool(
                cfg.get(
                    "roundtrip_direct_left_pick_enabled",
                    os.environ.get("ROUNDTRIP_DIRECT_LEFT_PICK_ENABLED", False),
                )
            ),
            "roundtrip_left_direct_ik_interpolation_frames": max(
                1,
                int(
                    cfg.get(
                        "roundtrip_left_direct_ik_interpolation_frames",
                        os.environ.get(
                            "ROUNDTRIP_LEFT_DIRECT_IK_INTERPOLATION_FRAMES", 90
                        ),
                    )
                ),
            ),
            "roundtrip_left_direct_insertion_frames": max(
                1,
                int(
                    cfg.get(
                        "roundtrip_left_direct_insertion_frames",
                        os.environ.get("ROUNDTRIP_LEFT_DIRECT_INSERTION_FRAMES", 90),
                    )
                ),
            ),
            "roundtrip_left_direct_terminal_hold_frames": max(
                0,
                int(
                    cfg.get(
                        "roundtrip_left_direct_terminal_hold_frames",
                        os.environ.get(
                            "ROUNDTRIP_LEFT_DIRECT_TERMINAL_HOLD_FRAMES", 60
                        ),
                    )
                ),
            ),
            "ik_grasp_max_position_error_m": float(cfg.get("ik_grasp_max_position_error_m", os.environ.get("IK_GRASP_MAX_POSITION_ERROR_M", 0.020))),
            "ik_grasp_max_rotation_error_deg": float(cfg.get("ik_grasp_max_rotation_error_deg", os.environ.get("IK_GRASP_MAX_ROTATION_ERROR_DEG", 5.0))),
            "ik_grasp_min_joint_margin_rad": float(cfg.get("ik_grasp_min_joint_margin_rad", os.environ.get("IK_GRASP_MIN_JOINT_MARGIN_RAD", 0.0))),
            "ik_root_table_clearance_m": float(cfg.get("ik_root_table_clearance_m", os.environ.get("IK_ROOT_TABLE_CLEARANCE_M", 0.40))),
            "ik_min_root_table_clearance_m": float(cfg.get("ik_min_root_table_clearance_m", os.environ.get("IK_MIN_ROOT_TABLE_CLEARANCE_M", cfg.get("ik_root_table_clearance_m", 0.40)))),
            "ik_max_yaw_facing_error_deg": float(cfg.get("ik_max_yaw_facing_error_deg", os.environ.get("IK_MAX_YAW_FACING_ERROR_DEG", 25.0))),
            "ik_max_waist_roll_rad": float(cfg.get("ik_max_waist_roll_rad", os.environ.get("IK_MAX_WAIST_ROLL_RAD", 0.005))),
            "ik_max_waist_pitch_rad": float(cfg.get("ik_max_waist_pitch_rad", os.environ.get("IK_MAX_WAIST_PITCH_RAD", 0.45))),
            "ik_max_root_lowering_m": float(cfg.get("ik_max_root_lowering_m", os.environ.get("IK_MAX_ROOT_LOWERING_M", 0.16))),
            "constraint_style": str(cfg.get("constraint_style", os.environ.get("CONSTRAINT_STYLE", "demo-sparse"))),
            "kimodo_seed": int(cfg.get("kimodo_seed", 42)),
            "kimodo_cfg_enabled": config_bool(cfg.get("kimodo_cfg_enabled", True)),
            "kimodo_text_cfg_weight": float(cfg.get("kimodo_text_cfg_weight", 2.0)),
            "kimodo_constraint_cfg_weight": float(cfg.get("kimodo_constraint_cfg_weight", 2.0)),
            "kimodo_diffusion_steps": int(cfg.get("kimodo_diffusion_steps", 100)),
        }
        if isinstance(previous_state, dict):
            previous_reason = str(previous_state.get("last_reset_reason", "") or "")
            if previous_reason:
                new_state["last_reset_reason"] = previous_reason
            if previous_attempt_started:
                new_state["retry_count"] = int(previous_state.get("retry_count", 0)) + 1
            else:
                new_state["retry_count"] = int(previous_state.get("retry_count", 0))
        if reuse_pending_approach_request:
            for key in (
                "approach_motion_file",
                "approach_request_generation",
                "approach_thread",
                "approach_ready",
                "approach_request_started_wall_time",
                "approach_request_finished_wall_time",
                "approach_request_attempt_index",
                "approach_request_motion_name",
            ):
                new_state[key] = previous_state.get(key)
            logger.info(
                "Reusing pending approach request for pick-place attempt "
                f"{int(self._pick_place_attempt_index) + 1} after reset."
            )
        if isinstance(previous_state, dict) and not previous_attempt_started and not force_fresh_web_replay:
            previous_state.clear()
            previous_state.update(new_state)
            self._pick_place_sequence = previous_state
        else:
            self._pick_place_sequence = new_state
        logger.info(
            "Pick-place round-trip effective config: enabled={}, leg={}, return_target={}, "
            "env_value={!r}, cfg_value={!r}.",
            bool(self._pick_place_sequence["roundtrip_enabled"]),
            self._pick_place_sequence["roundtrip_leg"],
            self._pick_place_sequence["roundtrip_return_target_name"],
            roundtrip_env_value,
            cfg.get("roundtrip_enabled"),
        )
        self._force_stand_reference = True
        self._latest_reference_motion_snapshot = None
        self._frozen_reference_motion = None
        self._pick_place_first_frame_motion = None
        self._pick_place_sequence["approach_request_kwargs"] = self._build_pick_motion_request_kwargs(
            self._pick_place_sequence
        )
        self._pick_place_sequence["place_request_kwargs"] = None
        self._maybe_seed_initial_pick_place_approach_motion()

    def _maybe_seed_initial_pick_place_approach_motion(self):
        state = getattr(self, "_pick_place_sequence", None)
        if state is None or not config_bool(state.get("use_initial_motion_file", False)):
            return
        if state.get("approach_ready") or state.get("approach_motion_file"):
            return
        motion_file = str(state.get("initial_motion_file", "") or "").strip()
        if not motion_file and hasattr(self.cfg.robot, "motion"):
            motion_file = str(getattr(self.cfg.robot.motion, "motion_file", "") or "").strip()
        if not motion_file:
            logger.warning("Pick-place use_initial_motion_file is enabled, but no initial motion file is configured.")
            return
        motion_path = self._resolve_runtime_path(motion_file)
        if not motion_path.is_file():
            logger.warning(f"Pick-place initial motion file not found: {motion_path}")
            return
        state["approach_motion_file"] = str(motion_path)
        state["approach_result"] = {"motion_file": str(motion_path), "source": "initial_motion_file"}
        state["approach_ready"] = True
        state["approach_error"] = None
        state["approach_request_started_wall_time"] = None
        state["approach_request_finished_wall_time"] = time.time()
        state["approach_user_approved"] = not config_bool(state.get("manual_motion_approval", False))
        logger.info(f"Using initial motion file as pick-place approach motion: {motion_path}")

    def _log_pick_place_stage(self, stage_name: str):
        state = self._pick_place_sequence
        if state is None:
            return
        if state["stage_logged"] == stage_name:
            return
        self._flush_terminal_status_line()
        logger.info(f"Pick-place stage -> {stage_name}")
        state["stage_logged"] = stage_name
        checkpoint_recorder = getattr(
            self, "_record_physical_segment_checkpoint", None
        )
        if callable(checkpoint_recorder):
            checkpoint_recorder(stage_name)

    def _current_pick_place_stage_label(self) -> Optional[str]:
        if not getattr(self, "_pick_place_sequence_enabled", False):
            return None
        state = self._pick_place_sequence
        if state is None:
            return None
        mapping = {
            "warmup_to_pick": "WARMUP",
            "stabilize_pick_motion": "STABILIZE_PICK",
            "track_pick_motion": "APPROACH_PICK",
            "close_gripper": "GRASP",
            "track_post_grasp_reverse": "RECOVER_WITH_OBJECT",
            "track_post_grasp_continuation": "DOOR_TRANSFER",
            "track_roundtrip_post_place_reverse": "RECOVER_AFTER_PLACE",
            "track_post_release_default": "RECOVER_DEFAULT",
            "track_roundtrip_route_tail_retreat": "BACK_AWAY_AFTER_PLACE",
            "track_post_drop_reverse": "RECOVER_AFTER_DROP",
            "pick_test_lift": "LIFT",
            "pick_test_lift_hold": "LIFT_HOLD",
            "pick_test_done": "PICK_DONE",
            "warmup_to_place": "PLAN_PLACE",
            "stabilize_place_motion": "STABILIZE_PLACE",
            "track_place_motion": "APPROACH_PLACE",
            "open_gripper": "PLACE",
            "release_settle": "VERIFY_DROP",
            "done": "DONE",
        }
        return mapping.get(state["stage"])

    def _format_pick_place_request_status(self, request_key: str, label: str) -> str:
        state = self._pick_place_sequence
        if state is None:
            return f"{label}=idle"
        error = state.get(f"{request_key}_error")
        if error:
            return f"{label}=error"
        if state.get(f"{request_key}_ready") and state.get(f"{request_key}_motion_file"):
            return f"{label}=ready"
        thread = state.get(f"{request_key}_thread")
        started_at = state.get(f"{request_key}_request_started_wall_time")
        if thread is not None and thread.is_alive():
            if started_at is None:
                return f"{label}=requesting"
            wait_seconds = max(0.0, time.time() - float(started_at))
            return f"{label}=requesting {wait_seconds:.1f}s"
        if started_at is not None:
            return f"{label}=pending"
        return f"{label}=idle"

    def _format_pick_place_phase_progress(self, label: str) -> str:
        state = self._pick_place_sequence
        if state is None:
            return f"{label}=0/0"
        total_steps = max(1, int(state.get("phase_duration_steps", 1)))
        start_step = state.get("phase_runtime_start")
        if start_step is None:
            elapsed_steps = 0
        else:
            elapsed_steps = max(0, int(self._motion_tracking_timer) - int(start_step))
        current_step = min(total_steps, elapsed_steps)
        alpha = 100.0 * self._pick_place_phase_alpha()
        return f"{label}={current_step}/{total_steps} ({alpha:.1f}%)"

    def _format_pick_place_status_line(self) -> str:
        if not getattr(self, "_pick_place_sequence_enabled", False):
            return ""
        state = self._pick_place_sequence
        if state is None:
            return ""

        stage = str(state.get("stage", "unknown"))
        stage_mapping = {
            "warmup_to_pick": ("1/6", "warmup_to_pick"),
            "stabilize_pick_motion": ("2/6", "stabilize_pick_motion"),
            "track_pick_motion": ("2/6", "track_pick_motion"),
            "close_gripper": ("3/6", "close_gripper"),
            "track_post_grasp_reverse": ("3/6", "recover_with_object"),
            "track_post_grasp_continuation": ("4/6", "door_transfer"),
            "track_roundtrip_post_place_reverse": ("6/7", "recover_after_place"),
            "track_post_release_default": ("7/7", "recover_default"),
            "track_roundtrip_route_tail_retreat": ("7/8", "reverse_route_tail"),
            "pick_test_lift": ("pick-test", "lift"),
            "pick_test_lift_hold": ("pick-test", "lift_hold"),
            "pick_test_done": ("pick-test", "pick_test_done"),
            "warmup_to_place": ("4/6", "warmup_to_place"),
            "stabilize_place_motion": ("5/6", "stabilize_place_motion"),
            "track_place_motion": ("5/6", "track_place_motion"),
            "open_gripper": ("6/6", "open_gripper"),
            "release_settle": ("6/7", "release_settle"),
            "track_post_drop_reverse": ("7/7", "recover_after_drop"),
            "track_post_drawer_reverse": ("7/7", "close_drawer_and_recover"),
            "done": ("done", "done"),
        }
        stage_index, stage_name = stage_mapping.get(stage, ("?", stage))
        parts = [
            f"attempt={int(state.get('attempt_index', 0)) + 1}",
            f"stage={stage_index}:{stage_name}",
        ]

        if stage == "warmup_to_pick":
            parts.append(self._format_pick_place_request_status("approach", "pick_plan"))
            if config_bool(state.get("stand_pre_switch_stabilization_enabled", True)) and not bool(
                state.get("stand_pre_switch_stabilization_done", False)
            ):
                stable_count = int(state.get("stand_pre_switch_stabilization_stable_steps", 0))
                required_count = int(state.get("motion_start_stabilization_required_stable_steps", 1))
                start_timer = state.get("stand_pre_switch_stabilization_start_timer")
                elapsed = 0 if start_timer is None else max(0, int(self.timer) - int(start_timer))
                parts.append(f"default_stand={stable_count}/{required_count}")
                parts.append(f"stand_hold={elapsed}step")
                if state.get("stand_pre_switch_aligned_motion_file"):
                    parts.append("stand=aligned")
        elif stage in {"stabilize_pick_motion", "stabilize_place_motion"}:
            stable_count = int(state.get("motion_start_stabilization_stable_steps", 0))
            required_count = int(state.get("motion_start_stabilization_required_stable_steps", 1))
            start_timer = state.get("motion_start_stabilization_start_timer")
            elapsed = 0 if start_timer is None else max(0, int(self.timer) - int(start_timer))
            parts.append(f"frame0_stable={stable_count}/{required_count}")
            parts.append(f"hold={elapsed}step")
        elif stage == "track_pick_motion":
            motion_phase = 100.0 * clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            parts.append(f"motion={motion_phase:.1f}%")
        elif stage == "close_gripper":
            parts.append(self._format_pick_place_phase_progress("grasp"))
        elif stage == "track_post_grasp_reverse":
            motion_phase = 100.0 * clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            parts.append(f"reverse_ik={motion_phase:.1f}%")
        elif stage == "track_roundtrip_route_tail_retreat":
            motion_phase = 100.0 * clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            parts.append(f"reverse_tail={motion_phase:.1f}%")
        elif stage in {"track_post_drop_reverse", "track_post_drawer_reverse"}:
            motion_phase = 100.0 * clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            parts.append(f"reverse_ik={motion_phase:.1f}%")
        elif stage == "pick_test_lift":
            parts.append(self._format_pick_place_phase_progress("lift"))
        elif stage == "pick_test_lift_hold":
            parts.append(f"object_lift={float(state.get('pick_test_lift_achieved_m', 0.0)):.3f}m")
        elif stage == "pick_test_done":
            parts.append(f"object_lift={float(state.get('pick_test_lift_achieved_m', 0.0)):.3f}m")
        elif stage == "warmup_to_place":
            parts.append(self._format_pick_place_request_status("place", "place_plan"))
        elif stage == "track_place_motion":
            motion_phase = 100.0 * clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            parts.append(f"motion={motion_phase:.1f}%")
        elif stage == "open_gripper":
            parts.append(self._format_pick_place_phase_progress("place"))

        if getattr(self, "_pending_auto_reset_reason", None):
            parts.append("reset=pending")
        parts.append(f"has_object={'yes' if state.get('has_object', False) else 'no'}")
        return " | ".join(parts)

    def get_runtime_status_line(self) -> str:
        pick_place_status = self._format_pick_place_status_line()
        if pick_place_status:
            return pick_place_status

        stage_label = self._current_post_motion_hand_stage_label()
        if stage_label:
            motion_phase = 100.0 * clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            return f"stage={stage_label} | motion={motion_phase:.1f}%"

        if getattr(self, "is_motion_tracking", False):
            motion_phase = 100.0 * clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            return f"motion={motion_phase:.1f}%"
        return ""
