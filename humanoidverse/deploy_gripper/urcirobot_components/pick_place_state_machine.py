"""PickPlaceStateMachine behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class PickPlaceStateMachineMixin:
    def _update_pick_place_sequence(self):
        state = self._pick_place_sequence
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return

        if state["approach_error"]:
            if self._retry_failed_motion_segment("approach"):
                return
            self.request_auto_reset(f"approach motion generation failed: {state['approach_error']}")
            return
        if state["place_error"]:
            if self._retry_failed_motion_segment("place"):
                return
            self.request_auto_reset(f"place motion generation failed: {state['place_error']}")
            return

        pick_target = self._resolve_pick_place_target(state["pick_object_target_name"])
        place_target = self._resolve_pick_place_target(state["place_object_target_name"])
        if (
            state.get("post_grasp_continuation_motion_file")
            and state.get("post_grasp_continuation_initial_object_z_m") is None
        ):
            initial_object_position = self._get_pick_place_live_object_position(
                state["pick_object_target_name"], pick_target
            )
            if initial_object_position is not None:
                state["post_grasp_continuation_initial_object_z_m"] = float(
                    initial_object_position[2]
                )
        selected_place_target = state.get("roundtrip_sequential_selected_target")
        if isinstance(place_target, dict) and isinstance(selected_place_target, dict):
            place_target = copy.deepcopy(place_target)
            place_target["object_world_position"] = list(
                selected_place_target["object_world_position"]
            )
        palm_replan_target = state.get("pickup_palm_replan_target")
        if (
            state.get("stage") in {"track_pick_motion", "close_gripper"}
            and isinstance(palm_replan_target, dict)
        ):
            pick_target = palm_replan_target
        elif state.get("stage") == "close_gripper" and isinstance(state.get("active_pick_target_locked"), dict):
            pick_target = state["active_pick_target_locked"]
        state["pick_grasp_target"] = pick_target
        state["place_grasp_target"] = place_target
        pick_test_only = config_bool(state.get("pick_test_only", False))
        if pick_target is None or (place_target is None and not pick_test_only):
            return

        current_control_pos_np, current_quat_wxyz = self._get_pick_place_current_control_pose()
        current_center_pos_np = self._get_pick_place_current_center_position()
        if current_control_pos_np is None:
            return

        stage = state["stage"]
        if stage == "warmup_to_pick":
            self._force_stand_reference = True
            self._log_pick_place_stage(stage)
            approach_ready_for_execution = (
                state["approach_ready"]
                and state["approach_motion_file"]
                and state.get("approach_user_approved", True)
                and bool(state.get("web_execution_enabled", True))
            )
            if (
                approach_ready_for_execution
                and config_bool(state.get("roundtrip_continuous_pick_transition", False))
            ):
                # The previous local IK recovery has already settled at this
                # Auto Route frame-0 pose. Switch references in-place: no
                # bootstrap stand, no MuJoCo qpos write, and no hidden reset.
                self.replace_active_motion(state["approach_motion_file"])
                self._force_stand_reference = False
                state["roundtrip_continuous_pick_transition"] = False
                state["pick_motion_started"] = True
                state["approach_auto_execute_when_ready"] = False
                state["motion_start_stabilization_active"] = False
                state["stage"] = "track_pick_motion"
                self._motion_tracking_timer = 0
                self.motion_time = 0.0
                self.ref_motion_phase = 0.0
                self._reset_motion_advance_state()
                self._invalidate_motion_reference_cache()
                if "ref_motion_phase" in self.history_handler.history.keys():
                    self.history_handler.history["ref_motion_phase"] *= 0
                logger.info(
                    "Starting round-trip left-pick motion directly from the live "
                    "post-place pose; MuJoCo state was not reset."
                )
                return
            if approach_ready_for_execution and getattr(self, "_is_g1_hand", False):
                self._ensure_pick_place_aligned_stand_pre_switch_reference(
                    target_motion_file=state["approach_motion_file"],
                    label="pick",
                )
            stand_stable = self._update_pick_place_stand_pre_switch_stabilization(label="pick")
            if approach_ready_for_execution:
                if not stand_stable:
                    return
                aligned_stand_ready = False
                if getattr(self, "_is_g1_hand", False):
                    try:
                        approach_motion_path = self._resolve_runtime_path(state["approach_motion_file"])
                        aligned_for = str(state.get("stand_pre_switch_aligned_for_motion_file", "") or "").strip()
                        aligned_motion_file = str(state.get("stand_pre_switch_aligned_motion_file", "") or "").strip()
                        aligned_stand_ready = bool(
                            aligned_motion_file
                            and aligned_for
                            and self._resolve_runtime_path(aligned_for) == approach_motion_path
                            and bool(state.get("stand_pre_switch_stabilization_done", False))
                        )
                    except Exception:
                        aligned_stand_ready = False
                self.replace_active_motion(state["approach_motion_file"])
                self._force_stand_reference = False
                if config_bool(state.get("reset_to_motion_start_before_pick_tracking", True)) and not aligned_stand_ready:
                    self._reset_mujoco_to_active_motion_start_for_pick_place("pick")
                state["pick_motion_started"] = True
                state["approach_auto_execute_when_ready"] = False
                if aligned_stand_ready:
                    state["motion_start_stabilization_active"] = False
                    state["motion_start_stabilization_next_stage"] = None
                    state["motion_start_stabilization_label"] = None
                    state["motion_start_stabilization_start_timer"] = None
                    state["motion_start_stabilization_stable_steps"] = 0
                    state["stage"] = "track_pick_motion"
                    self._motion_tracking_timer = 0
                    self.motion_time = 0.0
                    self.ref_motion_phase = 0.0
                    self._reset_motion_advance_state()
                    self._invalidate_motion_reference_cache()
                    if "ref_motion_phase" in self.history_handler.history.keys():
                        self.history_handler.history["ref_motion_phase"] *= 0
                    logger.info(
                        "Starting generated pick motion directly after aligned default stand stabilization; "
                        "preserving current MuJoCo state instead of resetting to generated frame 0."
                    )
                    self._maybe_start_task10_full_sequence_recording(state)
                elif not self._begin_pick_place_motion_start_stabilization(
                    stage_name="stabilize_pick_motion",
                    next_stage="track_pick_motion",
                    label="pick",
                ):
                    state["stage"] = "track_pick_motion"
            return

        if stage == "stabilize_pick_motion":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            self._update_pick_place_motion_start_stabilization()
            return

        if stage == "track_pick_motion":
            self._log_pick_place_stage(stage)
            outbound_precontact_phase_text = os.environ.get(
                "ROUNDTRIP_OUTBOUND_PRECONTACT_REPLAN_PHASE", ""
            ).strip()
            if (
                outbound_precontact_phase_text
                and state.get("roundtrip_leg") == "outbound"
                and state.get("gripper_side") == "right"
                and int(state.get("pickup_palm_replan_count", 0)) == 0
                and not state.get("pickup_precontact_settle_completed", False)
            ):
                outbound_precontact_phase = float(
                    outbound_precontact_phase_text
                )
                if not 0.0 <= outbound_precontact_phase < 1.0:
                    raise ValueError(
                        "ROUNDTRIP_OUTBOUND_PRECONTACT_REPLAN_PHASE must be "
                        f"in [0, 1), got {outbound_precontact_phase}"
                    )
                if float(self.ref_motion_phase) >= outbound_precontact_phase:
                    if self._start_pick_place_precontact_reference_hold(
                        state,
                        trigger_phase=float(self.ref_motion_phase),
                    ):
                        return
                    self.request_auto_reset(
                        "outbound pre-contact reference hold failed"
                    )
                    return
            if (
                config_bool(
                    os.environ.get(
                        "ROUNDTRIP_OUTBOUND_REPLAN_PRECLOSE_ENABLED", False
                    )
                )
                and int(state.get("pickup_palm_replan_count", 0)) > 0
                and state.get("roundtrip_leg") == "outbound"
                and state.get("gripper_side") == "right"
                and not state.get("gripper_terminal_preclose_started", False)
            ):
                palm_target = state.get("pickup_palm_replan_authored_target")
                if not isinstance(palm_target, dict):
                    palm_target = pick_target
                live_capture = self._get_pick_place_live_grasp_capture_position(
                    state["pick_object_target_name"], palm_target
                )
                site_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    str(state.get("current_site_name", "right_gripper_center")),
                )
                if live_capture is not None and site_id >= 0:
                    site_rotation = np.asarray(
                        self.data.site_xmat[site_id], dtype=np.float64
                    ).reshape(3, 3)
                    palm_local = site_rotation.T @ (
                        np.asarray(live_capture, dtype=np.float64)
                        - np.asarray(current_center_pos_np, dtype=np.float64)
                    )
                    palm_local_target = np.asarray(
                        [
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_X_M",
                                    "0.020",
                                )
                            ),
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Y_M",
                                    "-0.012",
                                )
                            ),
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Z_M",
                                    "0.005",
                                )
                            ),
                        ],
                        dtype=np.float64,
                    )
                    palm_residual = palm_local - palm_local_target
                    preclose_max_distance = float(
                        os.environ.get(
                            "ROUNDTRIP_OUTBOUND_REPLAN_PRECLOSE_MAX_DISTANCE_M",
                            "0.050",
                        )
                    )
                    preclose_max_abs = np.asarray(
                        [
                            float(
                                os.environ.get(
                                    "ROUNDTRIP_OUTBOUND_REPLAN_PRECLOSE_MAX_LOCAL_X_M",
                                    "0.030",
                                )
                            ),
                            float(
                                os.environ.get(
                                    "ROUNDTRIP_OUTBOUND_REPLAN_PRECLOSE_MAX_LOCAL_Y_M",
                                    "0.025",
                                )
                            ),
                            float(
                                os.environ.get(
                                    "ROUNDTRIP_OUTBOUND_REPLAN_PRECLOSE_MAX_LOCAL_Z_M",
                                    "0.045",
                                )
                            ),
                        ],
                        dtype=np.float64,
                    )
                    preclose_valid = bool(
                        np.linalg.norm(palm_residual) <= preclose_max_distance
                        and np.all(np.abs(palm_residual) <= preclose_max_abs)
                    )
                    stable_steps = (
                        int(state.get("pickup_replan_preclose_stable_steps", 0))
                        + 1
                        if preclose_valid
                        else 0
                    )
                    state["pickup_replan_preclose_stable_steps"] = stable_steps
                    required_steps = max(
                        1,
                        int(
                            os.environ.get(
                                "ROUNDTRIP_OUTBOUND_REPLAN_PRECLOSE_STABLE_STEPS",
                                "2",
                            )
                        ),
                    )
                    if stable_steps >= required_steps:
                        if not self._start_pick_place_precontact_reference_hold(
                            state,
                            trigger_phase=float(self.ref_motion_phase),
                            output_name="replan_close_reference_hold.pkl",
                            hold_frames_env=(
                                "ROUNDTRIP_OUTBOUND_REPLAN_CLOSE_HOLD_FRAMES"
                            ),
                            mark_precontact_complete=False,
                        ):
                            self.request_auto_reset(
                                "failed to freeze the measured outbound close ref"
                            )
                            return
                        state["gripper_terminal_preclose_started"] = True
                        state["gripper_close_latched"] = True
                        state["gripper_close_start_step"] = int(
                            self._motion_tracking_timer
                        )
                        logger.info(
                            "Starting measured outbound staged closure inside "
                            "the replan trajectory: palm residual={}, "
                            "distance={:.4f}m, gate={:.4f}m, stable={}/{}.",
                            np.round(palm_residual, 4).tolist(),
                            float(np.linalg.norm(palm_residual)),
                            preclose_max_distance,
                            stable_steps,
                            required_steps,
                        )
            terminal_preclose_phase_text = os.environ.get(
                "ROUNDTRIP_TERMINAL_PRECLOSE_PHASE", ""
            ).strip()
            if (
                terminal_preclose_phase_text
                and config_bool(state.get("roundtrip_enabled", False))
                and not state.get("gripper_terminal_preclose_started", False)
            ):
                terminal_preclose_phase = float(terminal_preclose_phase_text)
                if not 0.0 <= terminal_preclose_phase < 1.0:
                    raise ValueError(
                        "ROUNDTRIP_TERMINAL_PRECLOSE_PHASE must be in [0, 1), "
                        f"got {terminal_preclose_phase}"
                    )
                if float(self.ref_motion_phase) >= terminal_preclose_phase:
                    state["gripper_terminal_preclose_started"] = True
                    state["gripper_close_latched"] = True
                    state["gripper_close_start_step"] = int(
                        self._motion_tracking_timer
                    )
                    logger.info(
                        "Starting {}-hand staged physical closure during the "
                        "terminal approach at ref phase {:.3f} (configured {:.3f}).",
                        str(state.get("gripper_side", "right")),
                        float(self.ref_motion_phase),
                        terminal_preclose_phase,
                    )
            if self.ref_motion_phase >= 0.999:
                if (
                    config_bool(state.get("phase_keypoint_runtime_enabled", False))
                    and not config_bool(
                        state.get("phase_keypoint_pick_started", False)
                    )
                ):
                    try:
                        summary = self._plan_phase_keypoint_runtime_motion(
                            state,
                            phase_index=0,
                            source_motion_file=state["approach_motion_file"],
                        )
                        state["phase_keypoint_pick_started"] = True
                        state["approach_motion_file"] = summary["motion_file"]
                        self.replace_active_motion(summary["motion_file"])
                        self._force_stand_reference = False
                        self._motion_tracking_timer = 0
                        self.motion_time = 0.0
                        self.ref_motion_phase = 0.0
                        self._reset_motion_advance_state()
                        self._invalidate_motion_reference_cache()
                        if "ref_motion_phase" in self.history_handler.history.keys():
                            self.history_handler.history["ref_motion_phase"] *= 0
                        logger.info(
                            "SONIC navigation finished; tracking JIT full-body "
                            "Phase 0 from the exact navigation reference endpoint."
                        )
                    except Exception as exc:
                        logger.exception(
                            "Could not plan Task2 full-body Phase 0: {}", exc
                        )
                        self.request_auto_reset(
                            f"Task2 full-body Phase 0 planning failed: {exc}"
                        )
                    return
                align_steps = self._pick_place_pre_grasp_align_steps(state)
                if align_steps > 0:
                    target_center_pos = resolve_target_world_position(
                        pick_target,
                        position_source="grasp",
                        point_role="center",
                    )
                    if target_center_pos is None:
                        target_center_pos = np.asarray(pick_target["grasp_world_position"], dtype=np.float64)
                    target_center_pos = np.asarray(target_center_pos, dtype=np.float64)
                    target_quat_wxyz = resolve_target_world_quaternion_wxyz(
                        pick_target,
                        position_source="grasp",
                        point_role="center",
                    )
                    if target_quat_wxyz is None:
                        target_quat_wxyz = current_quat_wxyz
                    if config_bool(
                        state.get("g1_live_pose_hand_alignment_enabled", False)
                    ):
                        target_pos = np.asarray(
                            gripper_center_pose_to_gripper_ee_pose_wxyz(
                                target_center_pos,
                                target_quat_wxyz,
                                hand=str(state.get("gripper_side", "left")),
                                reference_profile="g1",
                            ),
                            dtype=np.float64,
                        )
                        target_quat_wxyz = (
                            gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
                                target_quat_wxyz,
                                hand=str(state.get("gripper_side", "left")),
                                reference_profile="g1",
                            )
                        )
                    else:
                        target_pos = target_center_pos
                    if (
                        not config_bool(
                            state.get("g1_live_pose_hand_alignment_enabled", False)
                        )
                        and current_center_pos_np is not None
                        and current_control_pos_np is not None
                    ):
                        target_pos = target_center_pos + (current_control_pos_np - current_center_pos_np)
                    self._begin_pick_place_hand_phase(target_pos, target_quat_wxyz, align_steps, "close_gripper")
                    state["gripper_close_latched"] = False
                    state["gripper_close_start_step"] = None
                    logger.info(
                        "Pick motion reached final grasp reference; aligning gripper target "
                        f"for {align_steps} control steps before closing "
                        f"(center target={target_center_pos.tolist()})."
                    )
                else:
                    self._clear_pick_place_hand_phase()
                    return_left_distance_gate = (
                        state.get("roundtrip_leg") == "return"
                        and state.get("gripper_side") == "left"
                    )
                    failure_triggered_phase_plan = (
                        self._phase_keypoint_replans_remaining(
                            state, phase_index=0
                        )
                        is not None
                    )
                    outbound_distance_gate = (
                        not failure_triggered_phase_plan
                        and
                        config_bool(
                            os.environ.get(
                                "ROUNDTRIP_OUTBOUND_CLOSE_DISTANCE_GATE_ENABLED",
                                False,
                            )
                        )
                        and state.get("roundtrip_leg") == "outbound"
                        and (
                            state.get("gripper_side") == "right"
                            or config_bool(
                                state.get("phase_keypoint_runtime_enabled", False)
                            )
                        )
                    )
                    measured_close_distance_gate = (
                        return_left_distance_gate or outbound_distance_gate
                    )
                    if measured_close_distance_gate:
                        # Keep the generated terminal motion untouched, but
                        # start the existing measured-distance gate timer.
                        # phase_start_pos remains None, so no Cartesian
                        # reference override is activated.
                        state["phase_runtime_start"] = int(
                            self._motion_tracking_timer
                        )
                        state["phase_duration_steps"] = 1
                    terminal_preclose_started = bool(
                        state.get("gripper_terminal_preclose_started", False)
                    )
                    state["gripper_close_latched"] = (
                        terminal_preclose_started or not measured_close_distance_gate
                    )
                    if not terminal_preclose_started:
                        state["gripper_close_start_step"] = (
                            None
                            if measured_close_distance_gate
                            else int(self._motion_tracking_timer)
                        )
                    wrist_error = None
                    if (
                        hasattr(self, "data")
                        and getattr(self, "extra_control_enabled", False)
                        and len(getattr(self, "extra_control_qpos_indices", ())) >= 6
                    ):
                        wrist_actual = np.asarray(
                            self.data.qpos[np.asarray(self.extra_control_qpos_indices[:6], dtype=np.int32)],
                            dtype=np.float64,
                        )
                        wrist_target = np.asarray(self.extra_control_target_q[:6], dtype=np.float64)
                        wrist_error = np.abs(wrist_actual - wrist_target)
                    logger.info(
                        "Pick motion reached final grasp reference; {} "
                        "current_center={} target_center={} wrist_max_error_rad={}",
                        (
                            "holding the generated terminal IK until the measured "
                            "gripper center passes the close-distance gate."
                            if measured_close_distance_gate
                            else "closing gripper immediately and waiting for "
                            "dual-side inner-finger contact."
                        ),
                        None if current_center_pos_np is None else current_center_pos_np.tolist(),
                        None
                        if pick_target is None
                        else np.asarray(
                            resolve_target_world_position(
                                pick_target,
                                position_source="grasp",
                                point_role="center",
                            ),
                            dtype=np.float64,
                        ).tolist(),
                        None if wrist_error is None else float(np.max(wrist_error)),
                    )
                state["pickup_contact_consecutive_steps"] = 0
                state["pickup_last_contact_summary"] = None
                state["pickup_object_contact_trace"] = {}
                state["active_pick_target_locked"] = copy.deepcopy(pick_target)
                state["active_pick_object_pose_locked"] = None
                if (
                    state.get("roundtrip_leg") == "return"
                    and state.get("gripper_side") == "left"
                ):
                    if isinstance(state.get("roundtrip_return_pick_object_pose"), dict):
                        state["active_pick_object_pose_locked"] = copy.deepcopy(
                            state["roundtrip_return_pick_object_pose"]
                        )
                    live_pose_getter = getattr(self, "get_pick_place_live_object_pose", None)
                    if state["active_pick_object_pose_locked"] is None and callable(live_pose_getter):
                        live_object_pose = live_pose_getter(state["pick_object_target_name"])
                        if isinstance(live_object_pose, dict):
                            state["active_pick_object_pose_locked"] = {
                                "position": np.asarray(
                                    live_object_pose["position"], dtype=np.float64
                                ).tolist(),
                                "quaternion_wxyz": np.asarray(
                                    live_object_pose["quaternion_wxyz"], dtype=np.float64
                                ).tolist(),
                            }
                state["stage"] = "close_gripper"
            return

        if stage == "close_gripper":
            self._log_pick_place_stage(stage)
            grasp_pos = resolve_target_world_position(pick_target, position_source="grasp", point_role="center")
            if grasp_pos is None:
                grasp_pos = np.asarray(pick_target["grasp_world_position"], dtype=np.float64)
            current_center = current_center_pos_np if current_center_pos_np is not None else current_control_pos_np
            ee_to_grasp = float(np.linalg.norm(current_center - grasp_pos))
            if (
                not state.get("gripper_close_latched", False)
                and state.get("phase_start_pos") is not None
                and state.get("phase_target_pos") is not None
                and self._pick_place_phase_alpha() < 1.0
            ):
                return
            failure_triggered_phase_plan = (
                self._phase_keypoint_replans_remaining(
                    state, phase_index=0
                )
                is not None
            )
            outbound_distance_gate = (
                not failure_triggered_phase_plan
                and
                config_bool(
                    os.environ.get(
                        "ROUNDTRIP_OUTBOUND_CLOSE_DISTANCE_GATE_ENABLED",
                        False,
                    )
                )
                and state.get("roundtrip_leg") == "outbound"
                and (
                    state.get("gripper_side") == "right"
                    or config_bool(
                        state.get("phase_keypoint_runtime_enabled", False)
                    )
                )
            )
            # v2 phase-keypoint plans use an independent physical grasp
            # result to decide whether a retry is needed.  They never hold at
            # the terminal IK pose merely to consume the authored budget.
            attempt_only_compensation = False
            fixed_replans_remaining = None
            return_left_distance_gate = (
                state.get("roundtrip_leg") == "return"
                and state.get("gripper_side") == "left"
            )
            measured_close_distance_gate = (
                return_left_distance_gate or outbound_distance_gate
            )
            if not state.get("gripper_close_latched", False) and measured_close_distance_gate:
                if outbound_distance_gate:
                    close_error_m = float(
                        os.environ.get(
                            "ROUNDTRIP_OUTBOUND_CLOSE_ERROR_M", "0.075"
                        )
                    )
                    max_hold_steps = max(
                        0,
                        int(
                            os.environ.get(
                                "ROUNDTRIP_OUTBOUND_CLOSE_MAX_HOLD_STEPS", "180"
                            )
                        ),
                    )
                    gate_label = (
                        "phase-keypoint grasp"
                        if config_bool(
                            state.get("phase_keypoint_runtime_enabled", False)
                        )
                        else "outbound right"
                    )
                    min_settle_steps = max(
                        0,
                        int(
                            os.environ.get(
                                "ROUNDTRIP_OUTBOUND_PRE_CLOSE_SETTLE_STEPS", "0"
                            )
                        ),
                    )
                else:
                    close_error_m = float(
                        os.environ.get(
                            "ROUNDTRIP_LEFT_ALIGN_CLOSE_ERROR_M", "0.04"
                        )
                    )
                    max_hold_steps = max(
                        0,
                        int(
                            os.environ.get(
                                "ROUNDTRIP_LEFT_ALIGN_MAX_HOLD_STEPS", "300"
                            )
                        ),
                    )
                    gate_label = "return left"
                    min_settle_steps = max(
                        0,
                        int(
                            os.environ.get(
                                "ROUNDTRIP_LEFT_PRE_CLOSE_SETTLE_STEPS", "0"
                            )
                        ),
                    )
                local_center_error = None
                lateral_error_m = 0.0
                max_lateral_error_m = float("inf")
                palm_capture_local_error = None
                palm_capture_local_target = np.zeros(3, dtype=np.float64)
                palm_capture_local_residual = None
                palm_capture_distance_m = 0.0
                palm_capture_max_distance_m = float("inf")
                palm_capture_max_abs_local_m = np.full(
                    3, float("inf"), dtype=np.float64
                )
                palm_capture_valid = True
                if outbound_distance_gate and (
                    config_bool(
                        os.environ.get(
                            "PICK_PLACE_PALM_CAPTURE_GATE_ENABLED", False
                        )
                    )
                ):
                    if config_bool(
                        state.get("phase_keypoint_runtime_enabled", False)
                    ):
                        try:
                            bound_feedback = (
                                self._phase_keypoint_bound_hand_feedback(
                                    state,
                                    phase_index=0,
                                    keypoint=self._phase_keypoint_grasp_keypoint(
                                        state
                                    ),
                                )
                            )
                            palm_capture_local_error = np.asarray(
                                bound_feedback["position_error_world"],
                                dtype=np.float64,
                            )
                            palm_capture_local_target = np.zeros(
                                3, dtype=np.float64
                            )
                            palm_capture_local_residual = (
                                palm_capture_local_error.copy()
                            )
                            palm_capture_distance_m = float(
                                bound_feedback["position_error_m"]
                            )
                            if attempt_only_compensation:
                                # v2 has no geometric acceptance threshold.
                                # The measured error is used only to construct
                                # the next frozen-time IK target.  Closure is
                                # released after the authored number of
                                # replans has completed.
                                palm_capture_max_distance_m = float("inf")
                                palm_capture_max_abs_local_m = np.full(
                                    3, float("inf"), dtype=np.float64
                                )
                                palm_capture_valid = bool(
                                    int(fixed_replans_remaining or 0) == 0
                                )
                            else:
                                palm_capture_max_distance_m = float(
                                    bound_feedback["position_gate_m"]
                                )
                                palm_capture_max_abs_local_m = np.full(
                                    3,
                                    palm_capture_max_distance_m,
                                    dtype=np.float64,
                                )
                                palm_capture_valid = bool(
                                    bound_feedback["within_gate"]
                                )
                        except Exception as exc:
                            logger.warning(
                                "Failed to evaluate live object-bound Phase-0 "
                                "hand gate: {}",
                                exc,
                            )
                            palm_capture_valid = False
                            palm_capture_distance_m = float("inf")
                    else:
                        palm_capture_target = state.get(
                            "pickup_palm_replan_authored_target"
                        )
                        if not isinstance(palm_capture_target, dict):
                            palm_capture_target = pick_target
                        live_object_position = (
                            self._get_pick_place_live_grasp_capture_position(
                                state["pick_object_target_name"],
                                palm_capture_target,
                            )
                        )
                        site_id = mujoco.mj_name2id(
                            self.model,
                            mujoco.mjtObj.mjOBJ_SITE,
                            str(
                                state.get(
                                    "current_site_name", "right_gripper_center"
                                )
                            ),
                        )
                        if live_object_position is None or site_id < 0:
                            palm_capture_valid = False
                            palm_capture_distance_m = float("inf")
                        else:
                            site_rotation = np.asarray(
                                self.data.site_xmat[site_id], dtype=np.float64
                            ).reshape(3, 3)
                            palm_capture_local_error = site_rotation.T @ (
                                np.asarray(
                                    live_object_position, dtype=np.float64
                                )
                                - np.asarray(current_center, dtype=np.float64)
                            )
                            palm_capture_local_target = np.asarray(
                                [
                                    float(
                                        os.environ.get(
                                            "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_X_M",
                                            "0.020",
                                        )
                                    ),
                                    float(
                                        os.environ.get(
                                            "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Y_M",
                                            "-0.012",
                                        )
                                    ),
                                    float(
                                        os.environ.get(
                                            "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Z_M",
                                            "0.005",
                                        )
                                    ),
                                ],
                                dtype=np.float64,
                            )
                            palm_capture_local_residual = (
                                palm_capture_local_error
                                - palm_capture_local_target
                            )
                            palm_capture_distance_m = float(
                                np.linalg.norm(palm_capture_local_residual)
                            )
                            palm_capture_max_distance_m = float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_MAX_DISTANCE_M",
                                    "0.050",
                                )
                            )
                            palm_capture_max_abs_local_m = np.asarray(
                                [
                                    float(
                                        os.environ.get(
                                            "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_X_M",
                                            "0.045",
                                        )
                                    ),
                                    float(
                                        os.environ.get(
                                            "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_Y_M",
                                            "0.040",
                                        )
                                    ),
                                    float(
                                        os.environ.get(
                                            "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_Z_M",
                                            "0.045",
                                        )
                                    ),
                                ],
                                dtype=np.float64,
                            )
                            palm_capture_valid = bool(
                                palm_capture_distance_m
                                <= palm_capture_max_distance_m
                                and np.all(
                                    np.abs(palm_capture_local_residual)
                                    <= palm_capture_max_abs_local_m
                                )
                            )
                if return_left_distance_gate:
                    grasp_quaternion_wxyz = (
                        resolve_target_world_quaternion_wxyz(
                            pick_target,
                            position_source="grasp",
                            point_role="center",
                        )
                    )
                    if grasp_quaternion_wxyz is not None:
                        target_rotation = quat_wxyz_to_matrix(
                            grasp_quaternion_wxyz
                        )
                        local_center_error = target_rotation.T @ (
                            np.asarray(current_center, dtype=np.float64)
                            - np.asarray(grasp_pos, dtype=np.float64)
                        )
                        lateral_error_m = abs(float(local_center_error[1]))
                        max_lateral_error_m = float(
                            os.environ.get(
                                "ROUNDTRIP_LEFT_ALIGN_MAX_LATERAL_ERROR_M",
                                "0.035",
                            )
                        )
                align_elapsed = max(
                    0,
                    int(self._motion_tracking_timer)
                    - int(state.get("phase_runtime_start") or self._motion_tracking_timer),
                )
                max_align_elapsed = int(state.get("phase_duration_steps", 1)) + max_hold_steps
                palm_capture_gate_active = bool(
                    attempt_only_compensation
                    or (
                        outbound_distance_gate
                        and config_bool(
                            os.environ.get(
                                "PICK_PLACE_PALM_CAPTURE_GATE_ENABLED", False
                            )
                        )
                    )
                )
                close_alignment_invalid = bool(
                    align_elapsed < min_settle_steps
                    # Once a calibrated palm-pocket gate is available it is
                    # the more precise geometric contract.  The legacy
                    # gripper-centre target uses a different virtual point and
                    # can be several centimetres away even when the bottle is
                    # correctly centred in the palm.
                    or (
                        not palm_capture_gate_active
                        and ee_to_grasp > close_error_m
                    )
                    or lateral_error_m > max_lateral_error_m
                    or (palm_capture_gate_active and not palm_capture_valid)
                )
                if close_alignment_invalid:
                    bias_replan_trigger_steps = max(
                        0,
                        int(
                            os.environ.get(
                                "PICK_PLACE_PALM_REPLAN_TRIGGER_SETTLE_STEPS",
                                "30",
                            )
                        ),
                    )
                    bias_replan_trigger_error_m = max(
                        0.0,
                        float(
                            os.environ.get(
                                "PICK_PLACE_PALM_REPLAN_TRIGGER_ERROR_M",
                                "0.040",
                            )
                        ),
                    )
                    legacy_replan_enabled = bool(
                        not attempt_only_compensation
                        and config_bool(
                            os.environ.get(
                                "PICK_PLACE_PALM_REPLAN_ENABLED", False
                            )
                        )
                        and int(state.get("pickup_palm_replan_count", 0))
                        < max(
                            0,
                            int(
                                os.environ.get(
                                    "PICK_PLACE_PALM_REPLAN_MAX_ATTEMPTS", "1"
                                )
                            ),
                        )
                    )
                    fixed_replan_due = bool(
                        attempt_only_compensation
                        and int(fixed_replans_remaining or 0) > 0
                    )
                    legacy_error_exceeded = bool(
                        (
                            not palm_capture_gate_active
                            and ee_to_grasp > bias_replan_trigger_error_m
                        )
                        or (
                            palm_capture_gate_active
                            and not palm_capture_valid
                        )
                    )
                    if (
                        outbound_distance_gate
                        and (fixed_replan_due or legacy_replan_enabled)
                        and align_elapsed >= bias_replan_trigger_steps
                        and (
                            fixed_replan_due or legacy_error_exceeded
                        )
                    ):
                        if fixed_replan_due:
                            failure_reason = (
                                "authored fixed-count Phase-0 compensation pass: "
                                f"remaining={int(fixed_replans_remaining or 0)} "
                                f"measured_bound_keypoint_error="
                                f"{palm_capture_distance_m:.4f}m after "
                                f"{align_elapsed} settled steps"
                            )
                        else:
                            failure_reason = (
                                "fixed-root terminal hand tracking bias exceeded "
                                "the legacy pre-close replan gate: "
                                f"measured_target_error={ee_to_grasp:.4f}m "
                                f"(trigger {bias_replan_trigger_error_m:.4f}m) "
                                f"palm_capture_valid={palm_capture_valid} "
                                f"palm_capture_distance={palm_capture_distance_m:.4f}m "
                                f"after {align_elapsed} settled steps"
                            )
                        if self._start_pick_place_palm_capture_replan(
                            state, pick_target, failure_reason=failure_reason
                        ):
                            return
                    if align_elapsed < max_align_elapsed:
                        last_log_timer = int(
                            state.get(
                                "roundtrip_left_align_last_log_timer",
                                -10**9,
                            )
                        )
                        if int(self._motion_tracking_timer) - last_log_timer >= 50:
                            state["roundtrip_left_align_last_log_timer"] = int(
                                self._motion_tracking_timer
                            )
                            logger.info(
                                "Holding the generated terminal grasp reference before "
                                "{} closure: center_error={:.4f}m (max {:.4f}m), "
                                "lateral_error={:.4f}m (max {:.4f}m), local_error={}, "
                                "palm_capture_distance={:.4f}m (max {:.4f}m), "
                                "palm_capture_local={} target={} residual={} "
                                "(max_abs={}), "
                                "elapsed={}/{} steps, current_center={}, target_center={}, "
                                "root_xy={}, root_yaw_deg={:.2f}.",
                                gate_label,
                                ee_to_grasp,
                                close_error_m,
                                lateral_error_m,
                                max_lateral_error_m,
                                None
                                if local_center_error is None
                                else np.round(local_center_error, 4).tolist(),
                                palm_capture_distance_m,
                                palm_capture_max_distance_m,
                                None
                                if palm_capture_local_error is None
                                else np.round(palm_capture_local_error, 4).tolist(),
                                np.round(palm_capture_local_target, 4).tolist(),
                                None
                                if palm_capture_local_residual is None
                                else np.round(palm_capture_local_residual, 4).tolist(),
                                np.round(
                                    palm_capture_max_abs_local_m, 4
                                ).tolist(),
                                align_elapsed,
                                max_align_elapsed,
                                np.round(current_center, 4).tolist(),
                                np.round(grasp_pos, 4).tolist(),
                                np.round(
                                    np.asarray(
                                        getattr(self, "pos", [0.0, 0.0, 0.0]),
                                        dtype=np.float64,
                                    )[:2],
                                    4,
                                ).tolist(),
                                float(
                                    np.degrees(
                                        np.asarray(
                                            getattr(self, "rpy", [0.0, 0.0, 0.0]),
                                            dtype=np.float64,
                                        )[2]
                                    )
                                ),
                            )
                        return
                    failure_reason = (
                        f"{gate_label} alignment failed before closure: "
                        f"center_error={ee_to_grasp:.4f}m (max {close_error_m:.4f}m), "
                        f"lateral_error={lateral_error_m:.4f}m "
                        f"(max {max_lateral_error_m:.4f}m) "
                        f"palm_capture_distance={palm_capture_distance_m:.4f}m "
                        f"(max {palm_capture_max_distance_m:.4f}m), "
                        f"palm_capture_local="
                        f"{None if palm_capture_local_error is None else np.round(palm_capture_local_error, 4).tolist()} "
                        f"target={np.round(palm_capture_local_target, 4).tolist()} "
                        f"residual={None if palm_capture_local_residual is None else np.round(palm_capture_local_residual, 4).tolist()} "
                        f"after {align_elapsed} steps"
                    )
                    if self._start_pick_place_palm_capture_replan(
                        state, pick_target, failure_reason=failure_reason
                    ):
                        return
                    self.request_auto_reset(failure_reason)
                    return
            if not state.get("gripper_close_latched", False):
                state["gripper_close_latched"] = True
                state["gripper_close_start_step"] = int(self._motion_tracking_timer)
            close_hold_steps = max(1, int(state.get("pickup_verify_steps", 40)))
            close_elapsed = max(
                0,
                int(self._motion_tracking_timer) - int(state.get("gripper_close_start_step") or self._motion_tracking_timer),
            )
            contact_summary = self._get_gripper_object_contact_summary(
                state["pick_object_target_name"],
                state.get("gripper_side", "right"),
            )
            velocity_getter = getattr(
                self, "get_pick_place_live_object_velocity", None
            )
            object_velocity = (
                velocity_getter(state["pick_object_target_name"])
                if callable(velocity_getter)
                else None
            )
            object_linear_speed = float("inf")
            object_angular_speed = float("inf")
            if isinstance(object_velocity, dict):
                object_linear_speed = float(
                    np.linalg.norm(
                        np.asarray(object_velocity.get("linear"), dtype=np.float64)
                    )
                )
                object_angular_speed = float(
                    np.linalg.norm(
                        np.asarray(object_velocity.get("angular"), dtype=np.float64)
                    )
                )
            state["pickup_object_linear_speed_mps"] = object_linear_speed
            state["pickup_object_angular_speed_radps"] = object_angular_speed
            contact_trace = state.setdefault("pickup_object_contact_trace", {})
            for contact_detail in contact_summary.get("all_object_contacts", []):
                body_name = str(contact_detail.get("robot_body_name", "unknown_body"))
                geom_name = str(contact_detail.get("other_geom_name", "unknown_geom"))
                trace_key = f"{body_name}:{geom_name}"
                trace_entry = contact_trace.setdefault(
                    trace_key,
                    {
                        "body": body_name,
                        "geom": geom_name,
                        "samples": 0,
                        "first_close_step": int(close_elapsed),
                        "last_close_step": int(close_elapsed),
                        "max_normal_force_n": 0.0,
                        "min_distance_m": float("inf"),
                        "groups": [],
                    },
                )
                trace_entry["samples"] = int(trace_entry["samples"]) + 1
                trace_entry["last_close_step"] = int(close_elapsed)
                trace_entry["max_normal_force_n"] = max(
                    float(trace_entry["max_normal_force_n"]),
                    float(contact_detail.get("normal_force_n", 0.0)),
                )
                trace_entry["min_distance_m"] = min(
                    float(trace_entry["min_distance_m"]),
                    float(contact_detail.get("distance_m", 0.0)),
                )
                trace_entry["groups"] = sorted(
                    set(trace_entry.get("groups", ()))
                    | set(contact_detail.get("groups", ()))
                )
            virtual_capture_distance = float(
                os.environ.get("ROUNDTRIP_LEFT_VIRTUAL_CAPTURE_DISTANCE_M", 0.08)
            )
            virtual_capture_active = (
                not config_bool(state.get("roundtrip_pure_physics", False))
                and virtual_capture_distance > 0.0
                and state.get("roundtrip_leg") == "return"
                and state.get("gripper_side") == "left"
                and (
                    state.get("virtual_center_capture_logged", False)
                    or (close_elapsed >= 30 and ee_to_grasp <= virtual_capture_distance)
                )
            )
            if not contact_summary.get("both_sides", False) and virtual_capture_active:
                contact_summary = dict(contact_summary)
                contact_summary.update(
                    {
                        "narrow": True,
                        "wide": True,
                        "both_sides": True,
                        "virtual_center_capture": True,
                        "virtual_center_distance_m": ee_to_grasp,
                    }
                )
                if not state.get("virtual_center_capture_logged", False):
                    locked_object_pose = state.get("active_pick_object_pose_locked")
                    pose_stabilizer = getattr(
                        self, "stabilize_pick_place_released_object_pose", None
                    )
                    if isinstance(locked_object_pose, dict) and callable(pose_stabilizer):
                        pose_stabilizer(
                            state["pick_object_target_name"],
                            locked_object_pose["position"],
                            locked_object_pose["quaternion_wxyz"],
                        )
                    logger.info(
                        "Captured return left grasp through the calibrated virtual center: "
                        "distance={:.4f}m threshold={:.4f}m.",
                        ee_to_grasp,
                        virtual_capture_distance,
                    )
                    state["virtual_center_capture_logged"] = True
                    # The virtual center is the grasp contract for the return
                    # hand. Activate the weld on this same control step before
                    # closing fingers can kick the unsupported bottle away.
                    state["pickup_contact_consecutive_steps"] = max(
                        0, int(state.get("pickup_verify_steps", 40)) - 1
                    )
            state["pickup_last_contact_summary"] = contact_summary
            close_ready_steps = max(
                int(state.get("gripper_close_ramp_steps", 1)),
                int(state.get("pickup_min_close_steps", 0)),
            )
            close_ramp_complete = close_elapsed >= close_ready_steps
            palm_capture_stable = True
            palm_capture_local_after_close = None
            palm_capture_local_residual_after_close = None
            palm_capture_distance_after_close_m = 0.0
            if (
                config_bool(
                    os.environ.get(
                        "PICK_PLACE_PALM_CAPTURE_GATE_ENABLED", False
                    )
                )
                and not config_bool(
                    state.get("phase_keypoint_runtime_enabled", False)
                )
            ):
                # Use exactly the same physical point and local-pocket target
                # as the pre-close gate.  The object's free-joint origin is at
                # the bottle base in Task3, so comparing that origin directly
                # to the palm falsely rejects an otherwise centred grasp.
                palm_capture_target = state.get(
                    "pickup_palm_replan_authored_target"
                )
                if not isinstance(palm_capture_target, dict):
                    palm_capture_target = pick_target
                live_grasp_capture_position = (
                    self._get_pick_place_live_grasp_capture_position(
                        state["pick_object_target_name"],
                        palm_capture_target,
                    )
                )
                site_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    str(state.get("current_site_name", "right_gripper_center")),
                )
                if live_grasp_capture_position is None or site_id < 0:
                    palm_capture_stable = False
                    palm_capture_distance_after_close_m = float("inf")
                else:
                    site_rotation = np.asarray(
                        self.data.site_xmat[site_id], dtype=np.float64
                    ).reshape(3, 3)
                    palm_capture_local_after_close = site_rotation.T @ (
                        np.asarray(
                            live_grasp_capture_position, dtype=np.float64
                        )
                        - np.asarray(current_center, dtype=np.float64)
                    )
                    palm_capture_local_target = np.asarray(
                        [
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_CLOSED_TARGET_LOCAL_X_M",
                                    os.environ.get(
                                        "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_X_M",
                                        "0.020",
                                    ),
                                )
                            ),
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_CLOSED_TARGET_LOCAL_Y_M",
                                    os.environ.get(
                                        "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Y_M",
                                        "-0.012",
                                    ),
                                )
                            ),
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_CLOSED_TARGET_LOCAL_Z_M",
                                    os.environ.get(
                                        "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Z_M",
                                        "0.005",
                                    ),
                                )
                            ),
                        ],
                        dtype=np.float64,
                    )
                    palm_capture_local_residual_after_close = (
                        palm_capture_local_after_close
                        - palm_capture_local_target
                    )
                    palm_capture_distance_after_close_m = float(
                        np.linalg.norm(
                            palm_capture_local_residual_after_close
                        )
                    )
                    max_abs_local = np.asarray(
                        [
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_CLOSED_MAX_LOCAL_X_M",
                                    os.environ.get(
                                        "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_X_M",
                                        "0.045",
                                    ),
                                )
                            ),
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_CLOSED_MAX_LOCAL_Y_M",
                                    os.environ.get(
                                        "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_Y_M",
                                        "0.040",
                                    ),
                                )
                            ),
                            float(
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_CLOSED_MAX_LOCAL_Z_M",
                                    os.environ.get(
                                        "PICK_PLACE_PALM_CAPTURE_MAX_LOCAL_Z_M",
                                        "0.045",
                                    ),
                                )
                            ),
                        ],
                        dtype=np.float64,
                    )
                    palm_capture_stable = bool(
                        palm_capture_distance_after_close_m
                        <= float(
                            os.environ.get(
                                "PICK_PLACE_PALM_CAPTURE_CLOSED_MAX_DISTANCE_M",
                                os.environ.get(
                                    "PICK_PLACE_PALM_CAPTURE_MAX_DISTANCE_M",
                                    "0.050",
                                ),
                            )
                        )
                        and np.all(
                            np.abs(palm_capture_local_residual_after_close)
                            <= max_abs_local
                        )
                    )
            state["pickup_palm_capture_distance_m"] = (
                palm_capture_distance_after_close_m
            )
            state["pickup_palm_capture_local_error_m"] = (
                None
                if palm_capture_local_residual_after_close is None
                else palm_capture_local_residual_after_close.tolist()
            )
            physical_grasp_stable = (
                config_bool(state.get("grasp_constraint_enabled", True))
                or (
                    object_linear_speed
                    <= float(state.get("physical_grasp_max_linear_speed_mps", 0.25))
                    and object_angular_speed
                    <= float(state.get("physical_grasp_max_angular_speed_radps", 4.0))
                )
            ) and palm_capture_stable
            if (
                contact_summary.get("both_sides", False)
                and close_ramp_complete
                and physical_grasp_stable
            ):
                state["pickup_contact_consecutive_steps"] = int(state.get("pickup_contact_consecutive_steps", 0)) + 1
            else:
                state["pickup_contact_consecutive_steps"] = 0
            if int(state.get("pickup_contact_consecutive_steps", 0)) < close_hold_steps:
                close_timeout_steps = max(
                    close_ready_steps + close_hold_steps + 30,
                    120,
                )
                if close_elapsed >= close_timeout_steps:
                    if not state.get("pickup_close_diagnostic_logged", False):
                        root_position = None
                        if hasattr(self, "data") and hasattr(self.data, "qpos") and len(self.data.qpos) >= 3:
                            root_position = np.asarray(self.data.qpos[:3], dtype=np.float64)
                        elif hasattr(self, "pos"):
                            root_position = np.asarray(self.pos, dtype=np.float64)
                        wrist_actual = None
                        wrist_target = None
                        arm_actual = None
                        arm_target = None
                        if (
                            hasattr(self, "data")
                            and getattr(self, "extra_control_enabled", False)
                            and len(getattr(self, "extra_control_qpos_indices", ())) >= 6
                        ):
                            wrist_actual = np.asarray(
                                self.data.qpos[np.asarray(self.extra_control_qpos_indices[:6], dtype=np.int32)],
                                dtype=np.float64,
                            )
                            wrist_target = np.asarray(self.extra_control_target_q[:6], dtype=np.float64)
                        grasp_side = str(state.get("gripper_side", "right")).lower()
                        arm_names = [
                            f"{grasp_side}_shoulder_pitch_joint",
                            f"{grasp_side}_shoulder_roll_joint",
                            f"{grasp_side}_shoulder_yaw_joint",
                            f"{grasp_side}_elbow_joint",
                        ]
                        if hasattr(self, "q") and hasattr(self, "current_ref_joint_pos"):
                            arm_indices = [self.dof_names.index(name) for name in arm_names if name in self.dof_names]
                            if len(arm_indices) == len(arm_names):
                                arm_actual = np.asarray(self.q, dtype=np.float64)[arm_indices]
                                arm_target = np.asarray(self.current_ref_joint_pos, dtype=np.float64)[arm_indices]
                        logger.warning(
                            "Grasp close diagnostic: "
                            f"current_center={np.asarray(current_center, dtype=np.float64).tolist()}, "
                            f"current_control={np.asarray(current_control_pos_np, dtype=np.float64).tolist()}, "
                            f"target_center={np.asarray(grasp_pos, dtype=np.float64).tolist()}, "
                            f"root={None if root_position is None else root_position.tolist()}, "
                            f"wrist_actual={None if wrist_actual is None else wrist_actual.tolist()}, "
                            f"wrist_target={None if wrist_target is None else wrist_target.tolist()}, "
                            f"arm_actual={None if arm_actual is None else arm_actual.tolist()}, "
                            f"arm_target={None if arm_target is None else arm_target.tolist()}, "
                            f"ee_grasp_distance={ee_to_grasp:.4f}, "
                            f"close_elapsed={close_elapsed}, "
                            f"object_linear_speed={object_linear_speed:.4f}m/s, "
                            f"object_angular_speed={object_angular_speed:.4f}rad/s, "
                            f"palm_capture_distance={palm_capture_distance_after_close_m:.4f}m, "
                            f"palm_capture_local="
                            f"{None if palm_capture_local_after_close is None else np.round(palm_capture_local_after_close, 4).tolist()}, "
                            f"palm_capture_residual="
                            f"{None if palm_capture_local_residual_after_close is None else np.round(palm_capture_local_residual_after_close, 4).tolist()}, "
                            f"contact_summary={contact_summary}, "
                            f"contact_trace={contact_trace}"
                        )
                        state["pickup_close_diagnostic_logged"] = True
                    if config_bool(
                        state.get("task10_continue_after_grasp_failure", False)
                    ):
                        state["task10_grasp_failed_but_continuing"] = True
                        state["has_object"] = False
                        approach_result = state.get("approach_result")
                        state["approach_constraints_file"] = (
                            None
                            if not isinstance(approach_result, dict)
                            else approach_result.get("constraints")
                        )
                        state["approach_kimodo_npz"] = (
                            None
                            if not isinstance(approach_result, dict)
                            else approach_result.get("kimodo_npz")
                        )
                        logger.warning(
                            "Task 10 grasp failed physically, but full-chain validation is enabled; "
                            "continuing without an object weld through reverse IK and motion 2 "
                            "(ee-grasp distance={:.4f}m, contacts={}).",
                            ee_to_grasp,
                            contact_summary.get("contact_count", 0),
                        )
                        if config_bool(state.get("post_grasp_reverse_enabled", False)):
                            if not self._start_pick_place_post_grasp_reverse(state):
                                self.request_auto_reset(
                                    "grasp-failure continuation could not start reverse IK"
                                )
                        else:
                            self._begin_pick_place_place_planning(state)
                        return
                    if contact_summary.get("available", False):
                        failure_reason = (
                            "grasp failed: missing dual-side inner-finger contact "
                            f"(narrow={contact_summary.get('narrow', False)}, "
                            f"wide={contact_summary.get('wide', False)}, "
                            f"contacts={contact_summary.get('contact_count', 0)}, "
                            f"ee-grasp distance={ee_to_grasp:.4f}m, "
                            f"palm-capture distance={palm_capture_distance_after_close_m:.4f}m)"
                        )
                    else:
                        failure_reason = (
                            "grasp failed: gripper-object contact summary unavailable "
                            f"(ee-grasp distance={ee_to_grasp:.4f}m)"
                        )
                    if self._start_pick_place_palm_capture_replan(
                            state, pick_target, failure_reason=failure_reason
                        ):
                        return
                    self.request_auto_reset(failure_reason)
                return
            state["has_object"] = True
            state["transport_contact_loss_consecutive_steps"] = 0
            state["transport_last_contact_summary"] = None
            state["retry_count"] = 0
            state["last_reset_reason"] = ""
            grasp_constraint = None
            if config_bool(state.get("grasp_constraint_enabled", True)):
                constraint_activator = getattr(
                    self, "activate_pick_place_grasp_constraint", None
                )
                grasp_constraint = (
                    constraint_activator(
                        state["pick_object_target_name"],
                        state.get("gripper_side", "right"),
                    )
                    if callable(constraint_activator)
                    else None
                )
                if not isinstance(grasp_constraint, dict):
                    self.request_auto_reset(
                        "grasp failed: post-contact grasp constraint is unavailable"
                    )
                    return
                state["transport_grasp_constraint"] = grasp_constraint
            else:
                state["physical_transport_grasp"] = True
                transform_getter = getattr(
                    self, "measure_pick_place_grasp_transform", None
                )
                physical_transform = (
                    transform_getter(
                        state["pick_object_target_name"],
                        state.get("gripper_side", "right"),
                    )
                    if callable(transform_getter)
                    else None
                )
                if config_bool(state.get("roundtrip_enabled", False)):
                    if not isinstance(physical_transform, dict):
                        self.request_auto_reset(
                            "physical grasp transform is unavailable for round-trip place planning"
                        )
                        return
                    state["physical_transport_transform"] = physical_transform
                    logger.info(
                        "Measured weld-free physical grasp transform for {} hand: {}",
                        state.get("gripper_side", "right"),
                        physical_transform,
                    )
                logger.info(
                    "Physical bilateral grasp accepted with grasp weld disabled; "
                    "transport will use finger contact and friction only "
                    "(linear_speed={:.4f}m/s, angular_speed={:.4f}rad/s).",
                    float(state.get("pickup_object_linear_speed_mps", float("nan"))),
                    float(state.get("pickup_object_angular_speed_radps", float("nan"))),
                )
            if (
                config_bool(state.get("roundtrip_enabled", False))
                and str(state.get("roundtrip_leg", "outbound")) == "return"
                and str(state.get("gripper_side", "right")) == "left"
            ):
                live_grasp_pose = self._get_pick_place_live_object_pose(
                    state["pick_object_target_name"]
                )
                if live_grasp_pose is None:
                    self.request_auto_reset(
                        "left grasp quality gate failed: live red-bottle pose unavailable"
                    )
                    return
                post_grasp_upright_error_deg = (
                    upright_error_deg_from_quaternion_wxyz(
                        live_grasp_pose["quaternion_wxyz"]
                    )
                )
                state["roundtrip_left_post_grasp_upright_error_deg"] = float(
                    post_grasp_upright_error_deg
                )
                max_post_grasp_upright_error_deg = float(
                    state.get(
                        "roundtrip_left_post_grasp_max_upright_error_deg",
                        12.0,
                    )
                )
                if post_grasp_upright_error_deg > max_post_grasp_upright_error_deg:
                    state["has_object"] = False
                    self.request_auto_reset(
                        "left grasp quality gate failed: red bottle was already tilted "
                        f"{post_grasp_upright_error_deg:.2f}deg immediately after close "
                        f"(limit={max_post_grasp_upright_error_deg:.2f}deg, "
                        "no placement bias or runtime correction applied)"
                    )
                    return
                logger.info(
                    "Left grasp upright quality gate passed before return transport: "
                    "error={:.2f}deg <= {:.2f}deg.",
                    post_grasp_upright_error_deg,
                    max_post_grasp_upright_error_deg,
                )
            approach_result = state.get("approach_result")
            state["approach_constraints_file"] = None if not isinstance(approach_result, dict) else approach_result.get("constraints")
            state["approach_kimodo_npz"] = None if not isinstance(approach_result, dict) else approach_result.get("kimodo_npz")
            if pick_test_only:
                state["place_auto_execute_when_ready"] = False
                state["place_user_approved"] = False
                self._force_stand_reference = False
                # Keep sampling the generated pick motion at its saturated final
                # frame so the current/future keypoint lift override remains on
                # the normal motion-tracking policy path.
                self._clear_frozen_reference_motion()
                object_position = self._get_pick_place_live_object_position(
                    state["pick_object_target_name"],
                    pick_target,
                )
                if object_position is None:
                    self.request_auto_reset("grasp failed: live object pose unavailable before post-grasp lift")
                    return
                state["pick_test_grasp_constraint"] = grasp_constraint
                authored_lift_indices = [
                    int(index)
                    for index in state.get(
                        "phase_keypoint_place_phase_indices", []
                    )
                ]
                if (
                    config_bool(
                        state.get("phase_keypoint_runtime_enabled", False)
                    )
                    and authored_lift_indices
                ):
                    lift_phase_index = authored_lift_indices[0]
                    try:
                        lift_summary = self._plan_phase_keypoint_runtime_motion(
                            state,
                            phase_index=lift_phase_index,
                            source_motion_file=state["approach_motion_file"],
                        )
                    except Exception as exc:
                        logger.exception(
                            "Authored post-grasp lift Phase {} failed: {}",
                            lift_phase_index,
                            exc,
                        )
                        self.request_auto_reset(
                            "grasp succeeded but authored lift planning failed: "
                            f"{exc}"
                        )
                        return
                    state["phase_keypoint_current_place_phase_index"] = (
                        lift_phase_index
                    )
                    state["place_motion_file"] = lift_summary["motion_file"]
                    state["place_result"] = lift_summary
                    state["pick_test_lift_mode"] = "phase_keypoint_motion"
                    self.replace_active_motion(lift_summary["motion_file"])
                    self._force_stand_reference = False
                    self._motion_tracking_timer = 0
                    self.motion_time = 0.0
                    self.ref_motion_phase = 0.0
                    self._reset_motion_advance_state()
                    self._invalidate_motion_reference_cache()
                    if "ref_motion_phase" in self.history_handler.history.keys():
                        self.history_handler.history["ref_motion_phase"] *= 0
                    state["pick_test_lift_start_object_z"] = float(
                        object_position[2]
                    )
                    state["pick_test_lift_start_hand_z"] = float(
                        current_control_pos_np[2]
                    )
                    state["pick_test_lift_hold_start_step"] = None
                    state["pick_test_lift_achieved_m"] = 0.0
                    state["transport_contact_loss_consecutive_steps"] = 0
                    state["stage"] = "pick_test_lift"
                    logger.info(
                        "Pick grasp verified; tracking authored full-body lift "
                        "Phase {} from a C2-seamed current-reference endpoint.",
                        lift_phase_index,
                    )
                    return
                lift_target = np.asarray(current_control_pos_np, dtype=np.float64).copy()
                lift_target[2] += max(0.0, float(state.get("lift_height_m", 0.10)))
                lift_ik_solver = getattr(self, "solve_pick_place_lift_joint_target", None)
                lift_ik = (
                    lift_ik_solver(
                        str(state.get("current_site_name", "right_gripper_center")),
                        float(state.get("lift_height_m", 0.10)),
                    )
                    if callable(lift_ik_solver)
                    else None
                )
                if not isinstance(lift_ik, dict) or not bool(lift_ik.get("success", False)):
                    residual = None if not isinstance(lift_ik, dict) else lift_ik.get("residual_m")
                    self.request_auto_reset(
                        "grasp failed: post-grasp lift IK did not converge "
                        f"(residual={residual})"
                    )
                    return
                state["pick_test_lift_start_dof_pos"] = np.asarray(
                    lift_ik["start_policy_dof_pos"], dtype=np.float64
                )
                state["pick_test_lift_target_dof_pos"] = np.asarray(
                    lift_ik["target_policy_dof_pos"], dtype=np.float64
                )
                state["pick_test_lift_ik"] = {
                    "iterations": int(lift_ik["iterations"]),
                    "residual_m": float(lift_ik["residual_m"]),
                    "start_site_world": np.asarray(lift_ik["start_site_world"]).tolist(),
                    "target_site_world": np.asarray(lift_ik["target_site_world"]).tolist(),
                    "achieved_site_world": np.asarray(lift_ik["achieved_site_world"]).tolist(),
                    "controlled_policy_indices": np.asarray(lift_ik["controlled_policy_indices"]).tolist(),
                }
                self._begin_pick_place_hand_phase(
                    lift_target,
                    current_quat_wxyz,
                    int(state.get("pick_test_lift_steps", 100)),
                    "pick_test_done",
                )
                state["pick_test_lift_start_object_z"] = float(object_position[2])
                state["pick_test_lift_start_hand_z"] = float(current_control_pos_np[2])
                state["pick_test_lift_hold_start_step"] = None
                state["pick_test_lift_achieved_m"] = 0.0
                state["transport_contact_loss_consecutive_steps"] = 0
                state["stage"] = "pick_test_lift"
                logger.info(
                    "Pick grasp verified; lifting the closed gripper by {:.3f}m over {} control steps "
                    "with Jacobian IK residual {:.4f}m.",
                    float(state.get("lift_height_m", 0.10)),
                    int(state.get("pick_test_lift_steps", 100)),
                    float(lift_ik["residual_m"]),
                )
                return
            if config_bool(state.get("post_grasp_reverse_enabled", False)):
                if not self._start_pick_place_post_grasp_reverse(state):
                    self.request_auto_reset("grasp succeeded but post-grasp reverse IK could not start")
                return
            self._begin_pick_place_place_planning(state)
            return

        if stage == "track_post_grasp_reverse":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            if config_bool(state.get("grasp_constraint_enabled", True)):
                if (
                    not state.get("transport_grasp_constraint")
                    and not config_bool(
                        state.get("task10_grasp_failed_but_continuing", False)
                    )
                ):
                    self.request_auto_reset(
                        "object weld was lost during post-grasp reverse IK"
                    )
                    return
            elif not config_bool(
                state.get("task10_grasp_failed_but_continuing", False)
            ):
                contact_summary = self._get_gripper_object_contact_summary(
                    state["pick_object_target_name"],
                    state.get("gripper_side", "right"),
                )
                state["transport_last_contact_summary"] = contact_summary
                has_transport_contact = bool(
                    contact_summary.get("both_sides", False)
                    or int(contact_summary.get("contact_count", 0)) > 0
                )
                state["transport_contact_loss_consecutive_steps"] = (
                    0
                    if has_transport_contact
                    else int(state.get("transport_contact_loss_consecutive_steps", 0)) + 1
                )
                if int(state["transport_contact_loss_consecutive_steps"]) >= int(
                    state.get("transport_loss_verify_steps", 15)
                ):
                    if config_bool(
                        state.get("task10_continue_after_grasp_failure", False)
                    ):
                        logger.warning(
                            "Object contact was lost during physical post-grasp reverse, "
                            "but Task 10 full-chain diagnostics are enabled; continuing "
                            "without the bottle through motion 2."
                        )
                        state["task10_grasp_failed_but_continuing"] = True
                        state["has_object"] = False
                        state["transport_contact_loss_consecutive_steps"] = 0
                    else:
                        self.request_auto_reset(
                            "object lost during physical post-grasp reverse: missing "
                            "finger contact"
                        )
                        return
            if self.ref_motion_phase >= 0.999:
                current_timer = int(self._motion_tracking_timer)
                settle_start = state.get("post_grasp_reverse_settle_start_timer")
                if settle_start is None:
                    settle_start = current_timer
                    state["post_grasp_reverse_settle_start_timer"] = settle_start
                    state["post_grasp_reverse_settle_stable_steps"] = 0
                    state["post_grasp_reverse_settle_last_log_timer"] = current_timer
                    state["post_grasp_reverse_settle_last_evaluated_timer"] = None
                    logger.info(
                        "Post-grasp reverse reference reached the elevated default; "
                        "holding its terminal frame until the closed-loop arms converge."
                    )
                settle_elapsed = max(0, current_timer - int(settle_start))
                settle_status = self._pick_place_post_grasp_reverse_default_status()
                # Reference construction may call this state-machine method more
                # than once for one controller tick. Count temporal stability in
                # distinct control steps, not in Python call count.
                if state.get("post_grasp_reverse_settle_last_evaluated_timer") != current_timer:
                    if bool(settle_status["stable"]):
                        state["post_grasp_reverse_settle_stable_steps"] = int(
                            state.get("post_grasp_reverse_settle_stable_steps", 0)
                        ) + 1
                    else:
                        state["post_grasp_reverse_settle_stable_steps"] = 0
                    state["post_grasp_reverse_settle_last_evaluated_timer"] = current_timer
                stable_steps = int(state["post_grasp_reverse_settle_stable_steps"])
                last_log = int(
                    state.get("post_grasp_reverse_settle_last_log_timer")
                    or int(settle_start)
                )
                if current_timer - last_log >= 50:
                    logger.info(
                        "Waiting at post-grasp default: elapsed={} steps, stable={}/{}, "
                        "max_arm_error={:.4f}rad ({})",
                        settle_elapsed,
                        stable_steps,
                        int(state.get("post_grasp_reverse_settle_required_stable_steps", 1)),
                        float(settle_status["max_arm_error_rad"]),
                        settle_status["max_arm_error_joint"],
                    )
                    state["post_grasp_reverse_settle_last_log_timer"] = current_timer
                min_steps = int(state.get("post_grasp_reverse_settle_min_steps", 0))
                required_steps = int(
                    state.get("post_grasp_reverse_settle_required_stable_steps", 1)
                )
                if settle_elapsed >= min_steps and stable_steps >= required_steps:
                    if not state.get("post_grasp_recovery_success", False):
                        logger.info(
                            "Closed-loop post-grasp default recovered after {} steps: "
                            "stable={}/{}, max_arm_error={:.4f}rad ({}), has_object={}",
                            settle_elapsed,
                            stable_steps,
                            required_steps,
                            float(settle_status["max_arm_error_rad"]),
                            settle_status["max_arm_error_joint"],
                            bool(state.get("has_object")),
                        )
                    continuation_motion = state.get(
                        "post_grasp_continuation_motion_file"
                    )
                    if continuation_motion:
                        state["post_grasp_recovery_success"] = True
                        self.replace_active_motion(continuation_motion)
                        state["stage"] = "track_post_grasp_continuation"
                        state["stage_logged"] = None
                        state["transport_contact_loss_consecutive_steps"] = 0
                        initial_object_z = state.get(
                            "post_grasp_continuation_initial_object_z_m"
                        )
                        if initial_object_z is not None:
                            self._gripper_schedule_completion_door_object_initial_z_m = float(
                                initial_object_z
                            )
                        logger.info(
                            "Continuing Task19 from the validated physical pickup "
                            "into the serial door/transport/place motion: {}",
                            continuation_motion,
                        )
                        return
                    if config_bool(
                        state.get("stop_after_post_grasp_recovery", False)
                    ):
                        if state.get("post_grasp_recovery_success", False):
                            return
                        state["post_grasp_recovery_success"] = True
                        state["success"] = True
                        logger.info(
                            "Validated physical pickup completed: the object remains "
                            "held after the exact post-grasp recovery segment."
                        )
                        self._stop_requested = True
                        return
                    self._begin_pick_place_place_planning(state)
                elif settle_elapsed >= int(
                    state.get("post_grasp_reverse_settle_max_steps", 300)
                ):
                    self.request_auto_reset(
                        "post-grasp reverse did not converge to the default pose: "
                        f"max_arm_error={float(settle_status['max_arm_error_rad']):.4f}rad "
                        f"({settle_status['max_arm_error_joint']})"
                    )
            return

        if stage == "track_post_grasp_continuation":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            phase = clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            live_place_enabled = config_bool(
                state.get("post_grasp_continuation_live_place_enabled", False)
            )
            live_place_phase = float(
                state.get("post_grasp_continuation_live_place_phase", 1.0)
            )
            if (
                live_place_enabled
                and phase >= live_place_phase
                and not state.get(
                    "post_grasp_continuation_live_place_started", False
                )
            ):
                # The serial door/Auto Route reference has reached the
                # destination table. Reuse the validated dual-bottle physical
                # placement closure from the achieved live root: measured
                # hand/object transform, fixed-root CUDA IK, and a live bottle
                # pose gate before opening. This does not write object state,
                # add a constraint, or alter policy gains/actuators.
                state["post_grasp_continuation_live_place_started"] = True
                continuation_path = state.get(
                    "post_grasp_continuation_motion_file"
                )
                state["place_motion_file"] = continuation_path
                state["place_result"] = {"motion_file": continuation_path}
                state["roundtrip_sequential_place_enabled"] = True
                state["roundtrip_sequential_local_place_started"] = False
                # This is Task19's final placement. Reusing the final-leg
                # branch retains its physical release/support verification
                # without scheduling another transport leg.
                state["roundtrip_leg"] = "return"
                state["roundtrip_return_require_upright_support"] = True
                state["roundtrip_place_table_facing_yaw_rad"] = 0.0
                state["roundtrip_place_terminal_root_position"] = np.asarray(
                    self.pos, dtype=np.float64
                ).tolist()
                state["stage"] = "track_place_motion"
                if not self._start_roundtrip_sequential_local_place(state):
                    logger.warning(
                        "Task19 live state at placement boundary: root={}, yaw={:.2f}deg, "
                        "max_handle={:.4f}rad, max_door={:.4f}rad, causal_handle_phase={}, "
                        "door_open_phase={}.",
                        np.round(np.asarray(self.pos, dtype=np.float64), 4).tolist(),
                        float(np.degrees(float(np.asarray(self.rpy, dtype=np.float64)[2]))),
                        float(getattr(self, "_gripper_schedule_completion_max_handle_angle_rad", np.nan)),
                        float(getattr(self, "_gripper_schedule_completion_max_door_angle_rad", np.nan)),
                        getattr(self, "_gripper_schedule_completion_door_causal_handle_phase", None),
                        getattr(self, "_gripper_schedule_completion_door_open_onset_phase", None),
                    )
                    self.request_auto_reset(
                        "Task19 reached the destination table but SciPy/CPU live "
                        "placement IK could not find a physical upright target"
                    )
                return
            release_phase = float(
                state.get("post_grasp_continuation_release_phase", 1.0)
            )
            release_ramp_phase = float(
                state.get("post_grasp_continuation_release_ramp_phase", 0.0)
            )

            if phase < release_phase:
                contact_summary = self._get_gripper_object_contact_summary(
                    state["pick_object_target_name"],
                    state.get("gripper_side", "right"),
                )
                state["transport_last_contact_summary"] = contact_summary
                has_transport_contact = bool(
                    contact_summary.get("both_sides", False)
                    or int(contact_summary.get("contact_count", 0)) > 0
                )
                state["transport_contact_loss_consecutive_steps"] = (
                    0
                    if has_transport_contact
                    else int(
                        state.get("transport_contact_loss_consecutive_steps", 0)
                    )
                    + 1
                )
                if int(state["transport_contact_loss_consecutive_steps"]) >= int(
                    state.get("transport_loss_verify_steps", 15)
                ):
                    if config_bool(
                        state.get(
                            "post_grasp_continuation_abort_on_contact_loss", True
                        )
                    ):
                        self.request_auto_reset(
                            "object lost during Task19 door transfer: missing native "
                            "finger contact"
                        )
                        return
                    if not state.get(
                        "post_grasp_continuation_contact_loss_logged", False
                    ):
                        logger.warning(
                            "Task19 native-finger contact was absent for {} steps "
                            "during transport; continuing the physical door/place "
                            "rollout and deferring success to the final object-state "
                            "evaluator.",
                            int(state["transport_contact_loss_consecutive_steps"]),
                        )
                        state[
                            "post_grasp_continuation_contact_loss_logged"
                        ] = True
            elif not state.get("post_grasp_continuation_release_started", False):
                state["post_grasp_continuation_release_started"] = True
                state["has_object"] = False
                logger.info(
                    "Task19 destination release started at continuation phase {:.4f}.",
                    phase,
                )

            if (
                state.get("post_grasp_continuation_release_started", False)
                and not state.get("post_grasp_continuation_release_finished", False)
                and (
                    release_ramp_phase <= 0.0
                    or phase >= release_phase + release_ramp_phase
                )
            ):
                state["post_grasp_continuation_release_finished"] = True
                logger.info(
                    "Task19 destination release ramp completed at continuation "
                    "phase {:.4f}.",
                    phase,
                )

            current_timer = int(self._motion_tracking_timer)
            if (
                state.get("post_grasp_continuation_last_evaluated_timer")
                != current_timer
            ):
                schedule_cfg = OmegaConf.select(
                    self.cfg, "deploy.gripper_schedule", default=None
                )
                if schedule_cfg is not None:
                    self._update_gripper_schedule_completion(schedule_cfg, phase)
                state["post_grasp_continuation_last_evaluated_timer"] = current_timer
            return

        if stage in {"pick_test_lift", "pick_test_lift_hold"}:
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            contact_summary = self._get_gripper_object_contact_summary(
                state["pick_object_target_name"],
                state.get("gripper_side", "right"),
            )
            state["transport_last_contact_summary"] = contact_summary
            has_contact = bool(
                contact_summary.get("both_sides", False)
                or int(contact_summary.get("contact_count", 0)) > 0
            )
            if contact_summary.get("available", False) and not has_contact:
                state["transport_contact_loss_consecutive_steps"] = (
                    int(state.get("transport_contact_loss_consecutive_steps", 0)) + 1
                )
            else:
                state["transport_contact_loss_consecutive_steps"] = 0

            object_position = self._get_pick_place_live_object_position(
                state["pick_object_target_name"],
                pick_target,
            )
            start_object_z = state.get("pick_test_lift_start_object_z")
            if object_position is not None and start_object_z is not None:
                state["pick_test_lift_achieved_m"] = float(object_position[2] - float(start_object_z))
            start_hand_z = state.get("pick_test_lift_start_hand_z")
            if start_hand_z is not None:
                state["pick_test_hand_lift_achieved_m"] = float(current_control_pos_np[2] - float(start_hand_z))

            if int(state.get("transport_contact_loss_consecutive_steps", 0)) >= int(
                state.get("transport_loss_verify_steps", 15)
            ):
                self.request_auto_reset(
                    "grasp failed: object contact lost during post-grasp lift "
                    f"(object lift={float(state.get('pick_test_lift_achieved_m', 0.0)):.4f}m, "
                    f"contacts={contact_summary.get('contact_count', 0)})"
                )
                return

            if stage == "pick_test_lift":
                phase_keypoint_lift = (
                    state.get("pick_test_lift_mode")
                    == "phase_keypoint_motion"
                )
                if phase_keypoint_lift and self.ref_motion_phase < 0.999:
                    return
                if not phase_keypoint_lift and self._pick_place_phase_alpha() < 1.0:
                    return
                if phase_keypoint_lift and self._advance_phase_keypoint_place_motion(
                    state
                ):
                    return
                state["stage"] = "pick_test_lift_hold"
                state["pick_test_lift_hold_start_step"] = int(self._motion_tracking_timer)
                logger.info(
                    "Post-grasp lift command completed; holding for {} steps before success verification.",
                    int(state.get("pick_test_lift_hold_steps", 30)),
                )
                return

            hold_elapsed = int(self._motion_tracking_timer) - int(
                state.get("pick_test_lift_hold_start_step") or self._motion_tracking_timer
            )
            if hold_elapsed < int(state.get("pick_test_lift_hold_steps", 30)):
                return
            achieved_lift = float(state.get("pick_test_lift_achieved_m", 0.0))
            minimum_lift = float(state.get("pick_test_min_object_lift_m", 0.025))
            if achieved_lift < minimum_lift:
                self.request_auto_reset(
                    "grasp failed: bottle did not rise enough during post-grasp lift "
                    f"(object lift={achieved_lift:.4f}m, required={minimum_lift:.4f}m, "
                    f"hand lift={float(state.get('pick_test_hand_lift_achieved_m', 0.0)):.4f}m, "
                    f"contacts={contact_summary.get('contact_count', 0)}, "
                    f"normal_force={float(contact_summary.get('total_normal_force_n', 0.0)):.2f}N)"
                )
                return
            state["stage"] = "pick_test_done"
            state["phase_runtime_start"] = int(self._motion_tracking_timer)
            logger.info(
                "Pick test completed after verified bottle lift: object_lift={:.4f}m.",
                achieved_lift,
            )
            if config_bool(state.get("stop_on_pick_test_success", False)):
                logger.info("Pick test success requested process stop; exiting after the lifted success frame is recorded.")
                self._stop_requested = True
            return

        if stage == "pick_test_done":
            self._log_pick_place_stage(stage)
            if getattr(self, "_frozen_reference_motion", None) is None:
                self._force_stand_reference = True
            else:
                self._force_stand_reference = False
            return

        if stage == "warmup_to_place":
            self._log_pick_place_stage(stage)
            if (
                state["place_ready"]
                and state["place_motion_file"]
                and state.get("place_user_approved", True)
                and bool(state.get("web_execution_enabled", True))
            ):
                place_result = state.get("place_result")
                if (
                    isinstance(place_result, dict)
                    and int(place_result.get("navigation_frames", 0)) > 0
                ):
                    self._clear_phase_keypoint_compensation_for_sonic(
                        state,
                        reason="place_reference_contains_sonic_navigation",
                    )
                self.replace_active_motion(state["place_motion_file"])
                self._force_stand_reference = False
                self._clear_frozen_reference_motion()
                state["place_motion_started"] = True
                state["place_auto_execute_when_ready"] = False
                direct_continuity_start = config_bool(
                    state.get("roundtrip_enabled", False)
                )
                if direct_continuity_start:
                    state["motion_start_stabilization_active"] = False
                    state["stage"] = "track_place_motion"
                    self._motion_tracking_timer = 0
                    self.motion_time = 0.0
                    self.ref_motion_phase = 0.0
                    self._reset_motion_advance_state()
                    self._invalidate_motion_reference_cache()
                    if "ref_motion_phase" in self.history_handler.history.keys():
                        self.history_handler.history["ref_motion_phase"] *= 0
                    logger.info(
                        "Starting round-trip place motion directly from its "
                        "NPZ-locked continuity frame."
                    )
                elif not self._begin_pick_place_motion_start_stabilization(
                    stage_name="stabilize_place_motion",
                    next_stage="track_place_motion",
                    label="place",
                ):
                    state["stage"] = "track_place_motion"
            elif getattr(self, "_frozen_reference_motion", None) is None:
                # Keep the arm frozen only after we have captured a real motion snapshot.
                self._force_stand_reference = True
            return

        if stage == "stabilize_place_motion":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            self._update_pick_place_motion_start_stabilization()
            return

        if stage == "track_place_motion":
            self._log_pick_place_stage(stage)
            current_center = current_center_pos_np if current_center_pos_np is not None else current_control_pos_np
            contact_summary = self._get_gripper_object_contact_summary(
                state["pick_object_target_name"],
                state.get("gripper_side", "right"),
            )
            state["transport_last_contact_summary"] = contact_summary
            if config_bool(state.get("task10_grasp_failed_but_continuing", False)):
                state["transport_contact_loss_consecutive_steps"] = 0
            elif (
                config_bool(state.get("grasp_constraint_enabled", True))
                and state.get("transport_grasp_constraint")
            ):
                state["transport_contact_loss_consecutive_steps"] = 0
            elif contact_summary.get("available", False):
                has_transport_contact = bool(
                    contact_summary.get("both_sides", False)
                    or int(contact_summary.get("contact_count", 0)) > 0
                )
                if has_transport_contact:
                    state["transport_contact_loss_consecutive_steps"] = 0
                else:
                    state["transport_contact_loss_consecutive_steps"] = (
                        int(state.get("transport_contact_loss_consecutive_steps", 0)) + 1
                    )
                if int(state["transport_contact_loss_consecutive_steps"]) >= int(
                    state.get("transport_loss_verify_steps", 15)
                ):
                    early_support_result = None
                    if config_bool(
                        state.get(
                            "roundtrip_allow_early_destination_support_contact_loss",
                            False,
                        )
                    ):
                        early_support_result = (
                            self._pick_place_safe_early_destination_support(
                                state,
                                place_target,
                            )
                        )
                    if bool(
                        isinstance(early_support_result, dict)
                        and early_support_result.get(
                            "safe_early_destination_support", False
                        )
                    ):
                        state["transport_contact_loss_consecutive_steps"] = 0
                        if not config_bool(
                            state.get("roundtrip_early_support_logged", False)
                        ):
                            logger.info(
                                "Finger contact ended after safe destination-table support; "
                                "continuing to the unchanged release/stability gates "
                                "(vertical_error={:.4f}m, upright_error={:.2f}deg, "
                                "linear_speed={:.4f}m/s, angular_speed={:.4f}rad/s).",
                                float(early_support_result["vertical_error_m"]),
                                float(early_support_result["upright_error_deg"]),
                                float(early_support_result["linear_speed_m_s"]),
                                float(early_support_result["angular_speed_rad_s"]),
                            )
                            state["roundtrip_early_support_logged"] = True
                    elif config_bool(
                        state.get("task10_continue_after_grasp_failure", False)
                    ):
                        logger.warning(
                            "Object contact was lost during Auto Route transport, but "
                            "Task 10 full-chain diagnostics are enabled; continuing "
                            "without the bottle to the pedal stage "
                            "(narrow={}, wide={}, contacts={}).",
                            contact_summary.get("narrow", False),
                            contact_summary.get("wide", False),
                            contact_summary.get("contact_count", 0),
                        )
                        state["task10_grasp_failed_but_continuing"] = True
                        state["has_object"] = False
                        state["transport_contact_loss_consecutive_steps"] = 0
                    else:
                        self.request_auto_reset(
                            "object lost during transport: missing inner-finger contact "
                            f"(narrow={contact_summary.get('narrow', False)}, "
                            f"wide={contact_summary.get('wide', False)}, "
                            f"contacts={contact_summary.get('contact_count', 0)})"
                        )
                        return
            else:
                object_pos = np.asarray(pick_target["object_world_position"], dtype=np.float64)
                ee_to_object = float(np.linalg.norm(current_center - object_pos))
                if ee_to_object > max(state["close_error_threshold_m"] * 2.5, 0.10):
                    self.request_auto_reset(
                        "object lost during transport: gripper-object distance="
                        f"{ee_to_object:.4f}m (contact summary unavailable)"
                    )
                    return
            task10_drawer_manipulation_pending = bool(
                config_bool(state.get("task10_drawer_ik_enabled", False))
                and config_bool(
                    state.get(
                        "task10_drawer_sequential_manipulation_enabled", True
                    )
                )
                and not config_bool(
                    state.get(
                        "task10_drawer_sequential_manipulation_started", False
                    )
                )
            )
            if task10_drawer_manipulation_pending:
                # Execute the complete navigation motion, including its fixed
                # terminal hold, before switching.  The local manipulation was
                # authored once from that same nominal endpoint/default pose;
                # the closed-loop tracker absorbs measured arrival error.
                if self.ref_motion_phase < 0.999:
                    return
                if not self._start_task10_drawer_sequential_manipulation(state):
                    self.request_auto_reset(
                        "drawer-side Auto Route completed but cached nominal "
                        "drawer manipulation could not start"
                    )
                return

            sequential_place_pending = bool(
                config_bool(
                    state.get("roundtrip_sequential_place_enabled", False)
                )
                and not config_bool(
                    state.get("roundtrip_sequential_local_place_started", False)
                )
            )
            if sequential_place_pending:
                # The navigation/manipulation boundary is the Auto Route root
                # endpoint, not the normalized end of the padded motion.  The
                # latter includes terminal hold frames and has historically
                # depended on the launcher's maximum motion horizon.  Use the
                # route's authored frame timestamp, then require the measured
                # root to remain at the planned table-front pose before solving
                # the local placement from live state.
                route_end_frame = int(
                    state.get("roundtrip_place_route_root_end_frame") or 0
                )
                motion_frame_dt = 1.0 / 30.0
                active_motion_dt = getattr(self, "motion_dt", None)
                try:
                    if torch.is_tensor(active_motion_dt):
                        motion_frame_dt = float(active_motion_dt.reshape(-1)[0].item())
                    elif active_motion_dt is not None:
                        motion_frame_dt = float(
                            np.asarray(active_motion_dt, dtype=np.float64).reshape(-1)[0]
                        )
                except Exception:
                    motion_frame_dt = 1.0 / 30.0
                route_end_time_s = max(0.0, float(route_end_frame) * motion_frame_dt)
                if float(self.motion_time) + 1e-6 < route_end_time_s:
                    return

                target_root = np.asarray(
                    state["roundtrip_place_terminal_root_position"],
                    dtype=np.float64,
                )
                actual_root = np.asarray(self.pos, dtype=np.float64)
                root_xy_error_m = float(
                    np.linalg.norm(actual_root[:2] - target_root[:2])
                )
                target_yaw = float(
                    state["roundtrip_place_table_facing_yaw_rad"]
                )
                actual_yaw = float(np.asarray(self.rpy, dtype=np.float64)[2])
                facing_error_deg = float(
                    np.degrees(abs(wrap_to_pi_float(actual_yaw - target_yaw)))
                )
                root_linear_speed_m_s = float(
                    np.linalg.norm(
                        np.asarray(self.data.qvel[:3], dtype=np.float64)
                    )
                )
                arrival_position_tolerance_m = float(
                    os.environ.get(
                        "ROUNDTRIP_SEQUENTIAL_ARRIVAL_POSITION_TOLERANCE_M", "0.12"
                    )
                )
                arrival_facing_tolerance_deg = float(
                    os.environ.get(
                        "ROUNDTRIP_SEQUENTIAL_ARRIVAL_FACING_TOLERANCE_DEG", "5.5"
                    )
                )
                arrival_speed_tolerance_m_s = float(
                    os.environ.get(
                        "ROUNDTRIP_SEQUENTIAL_ARRIVAL_MAX_ROOT_SPEED_M_S", "inf"
                    )
                )
                if (
                    root_xy_error_m <= arrival_position_tolerance_m
                    and facing_error_deg <= arrival_facing_tolerance_deg
                    and root_linear_speed_m_s <= arrival_speed_tolerance_m_s
                ):
                    state["roundtrip_sequential_arrival_stable_steps"] = int(
                        state.get("roundtrip_sequential_arrival_stable_steps", 0)
                    ) + 1
                else:
                    state["roundtrip_sequential_arrival_stable_steps"] = 0
                stable_steps = int(
                    state.get("roundtrip_sequential_arrival_stable_steps", 0)
                )
                hold_steps = int(
                    state.get("roundtrip_sequential_arrival_hold_steps", 0)
                ) + 1
                state["roundtrip_sequential_arrival_hold_steps"] = hold_steps
                required_steps = int(
                    os.environ.get(
                        "ROUNDTRIP_SEQUENTIAL_ARRIVAL_STABLE_STEPS", "20"
                    )
                )
                max_hold_steps = max(
                    required_steps,
                    int(
                        os.environ.get(
                            "ROUNDTRIP_SEQUENTIAL_ARRIVAL_MAX_HOLD_STEPS", "3000"
                        )
                    ),
                )
                current_timer = int(getattr(self, "_motion_tracking_timer", 0))
                last_log_timer = int(
                    state.get("roundtrip_sequential_arrival_last_log_timer", -100000)
                )
                if current_timer - last_log_timer >= 100:
                    state["roundtrip_sequential_arrival_last_log_timer"] = current_timer
                    logger.info(
                        "Waiting at sequential table-front Auto Route endpoint: "
                        "motion_time={:.3f}s route_end_time={:.3f}s, "
                        "root_xy_error={:.4f}m/{:.4f}m, facing_error={:.2f}deg/"
                        "{:.2f}deg, root_speed={:.4f}m/s/{:.4f}m/s, "
                        "stable={}/{}.",
                        float(self.motion_time),
                        route_end_time_s,
                        root_xy_error_m,
                        arrival_position_tolerance_m,
                        facing_error_deg,
                        arrival_facing_tolerance_deg,
                        root_linear_speed_m_s,
                        arrival_speed_tolerance_m_s,
                        stable_steps,
                        required_steps,
                    )
                if stable_steps < required_steps:
                    if hold_steps >= max_hold_steps:
                        self.request_auto_reset(
                            "table-front navigation arrival did not converge within "
                            f"{max_hold_steps} control steps: "
                            f"root_xy_error={root_xy_error_m:.4f}m/"
                            f"{arrival_position_tolerance_m:.4f}m, "
                            f"facing_error={facing_error_deg:.2f}deg/"
                            f"{arrival_facing_tolerance_deg:.2f}deg, "
                            f"root_speed={root_linear_speed_m_s:.4f}m/s/"
                            f"{arrival_speed_tolerance_m_s:.4f}m/s"
                        )
                    return
                if not self._start_roundtrip_sequential_local_place(state):
                    self.request_auto_reset(
                        "table-front navigation succeeded but no fixed-root "
                        "upright placement was reachable"
                    )
                return

            if (
                config_bool(state.get("task10_drawer_ik_enabled", False))
                and config_bool(
                    state.get("task10_drawer_sequential_manipulation_started", False)
                )
            ):
                drawer_feedback = self._task10_drawer_handle_feedback_checkpoint(
                    state
                )
                if drawer_feedback in {"pending", "replanned"}:
                    return
                if drawer_feedback == "failed":
                    self.request_auto_reset(
                        "Task 10 drawer handle feedback exhausted before contact: "
                        f"{state.get('task10_drawer_handle_gate', {})}"
                    )
                    return

            if self.ref_motion_phase >= 0.999:
                if (
                    config_bool(
                        state.get("phase_keypoint_runtime_enabled", False)
                    )
                    and self._advance_phase_keypoint_place_motion(state)
                ):
                    return
                if config_bool(
                    os.environ.get(
                        "PICK_PLACE_PRE_RELEASE_PALM_TARGET_GATE_ENABLED", False
                    )
                ):
                    target_center = (
                        self._get_pick_place_pre_release_palm_target_position(
                            state, place_target
                        )
                    )
                    if target_center is None:
                        self.request_auto_reset(
                            "place failed before release: active IK palm target "
                            "is unavailable"
                        )
                        return
                    target_center = np.asarray(target_center, dtype=np.float64)
                    palm_target_error_m = float(
                        np.linalg.norm(
                            np.asarray(current_center, dtype=np.float64)
                            - target_center
                        )
                    )
                    max_palm_target_error_m = float(
                        os.environ.get(
                            "PICK_PLACE_PRE_RELEASE_MAX_PALM_TARGET_ERROR_M",
                            "0.055",
                        )
                    )
                    required_stable_steps = max(
                        1,
                        int(
                            os.environ.get(
                                "PICK_PLACE_PRE_RELEASE_PALM_TARGET_STABLE_STEPS",
                                "20",
                            )
                        ),
                    )
                    current_timer = int(self._motion_tracking_timer)
                    footprint_result = None
                    footprint_gate_enabled = config_bool(
                        os.environ.get(
                            "PICK_PLACE_PRE_RELEASE_CONTAINMENT_XY_GATE_ENABLED",
                            False,
                        )
                    )
                    if footprint_gate_enabled:
                        footprint_result = (
                            self._pick_place_pre_release_containment_xy_result(
                                state, place_target
                            )
                        )
                        state["pre_release_containment_xy_result"] = (
                            footprint_result
                        )
                    palm_sample_pass = (
                        palm_target_error_m <= max_palm_target_error_m
                    )
                    footprint_sample_pass = bool(
                        not footprint_gate_enabled
                        or (
                            isinstance(footprint_result, dict)
                            and footprint_result.get("success", False)
                        )
                    )
                    palm_required_with_containment = config_bool(
                        os.environ.get(
                            "PICK_PLACE_PRE_RELEASE_PALM_TARGET_REQUIRED_WITH_CONTAINMENT",
                            True,
                        )
                    )
                    gate_sample_pass = bool(
                        footprint_sample_pass
                        and (
                            palm_sample_pass
                            or (
                                footprint_gate_enabled
                                and not palm_required_with_containment
                            )
                        )
                    )
                    if state.get("pre_release_palm_gate_start_timer") is None:
                        state["pre_release_palm_gate_start_timer"] = current_timer
                        state["pre_release_palm_gate_stable_steps"] = 0
                    if state.get("pre_release_palm_gate_last_timer") != current_timer:
                        state["pre_release_palm_gate_last_timer"] = current_timer
                        state["pre_release_palm_gate_stable_steps"] = (
                            int(state.get("pre_release_palm_gate_stable_steps", 0)) + 1
                            if gate_sample_pass
                            else 0
                        )
                    stable_steps = int(
                        state.get("pre_release_palm_gate_stable_steps", 0)
                    )
                    elapsed = current_timer - int(
                        state["pre_release_palm_gate_start_timer"]
                    )
                    if stable_steps < required_stable_steps:
                        max_hold_steps = max(
                            required_stable_steps,
                            int(
                                os.environ.get(
                                    "PICK_PLACE_PRE_RELEASE_PALM_TARGET_MAX_HOLD_STEPS",
                                    "300",
                                )
                            ),
                        )
                        if elapsed >= max_hold_steps:
                            failure_reason = (
                                "pre-release physical gate did not remain stable "
                                f"(palm_error={palm_target_error_m:.4f}m, "
                                f"palm_limit={max_palm_target_error_m:.4f}m, "
                                f"palm_pass={palm_sample_pass}, "
                                f"footprint_pass={footprint_sample_pass}, "
                                "palm_required_with_containment="
                                f"{palm_required_with_containment}, "
                                f"stable={stable_steps}/{required_stable_steps}, "
                                f"elapsed={elapsed} steps)"
                            )
                            if self._start_pick_place_pre_release_palm_replan(
                                state,
                                place_target,
                                failure_reason=failure_reason,
                            ):
                                return
                            self.request_auto_reset(
                                "place failed before release: " + failure_reason
                            )
                            return
                        if elapsed == 0 or elapsed % 50 == 0:
                            logger.info(
                                "Holding the final palm-down reference before opening: "
                                "measured_center={}, target_center={}, error={:.4f}/"
                                "{:.4f}m, stable={}/{}.",
                                np.round(current_center, 4).tolist(),
                                np.round(target_center, 4).tolist(),
                                palm_target_error_m,
                                max_palm_target_error_m,
                                stable_steps,
                                required_stable_steps,
                            )
                            if footprint_gate_enabled:
                                logger.info(
                                    "Pre-release held-object containment gate: {}",
                                    footprint_result,
                                )
                        return
                    if not state.get("pre_release_palm_gate_pass_logged", False):
                        state["pre_release_palm_gate_pass_logged"] = True
                        logger.info(
                            "Measured palm reached the in-box target before release: "
                            "center={}, target={}, error={:.4f}m, stable={}/{}, "
                            "footprint={}.",
                            np.round(current_center, 4).tolist(),
                            np.round(target_center, 4).tolist(),
                            palm_target_error_m,
                            stable_steps,
                            required_stable_steps,
                            footprint_result,
                        )
                if config_bool(state.get("task10_pedal_drop_ik_enabled", False)):
                    pedal_joint = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        str(state.get("task10_pedal_joint_name", "task10_trash_pedal_slide")),
                    )
                    lid_joint = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        str(state.get("task10_lid_joint_name", "step_trash_can_lid_hinge")),
                    )
                    if min(pedal_joint, lid_joint) < 0:
                        self.request_auto_reset(
                            "Task 10 release gate failed: pedal or lid joint is missing"
                        )
                        return
                    pedal_position = float(
                        self.data.qpos[int(self.model.jnt_qposadr[pedal_joint])]
                    )
                    lid_qpos = float(self.data.qpos[int(self.model.jnt_qposadr[lid_joint])])
                    pedal_press = max(
                        0.0,
                        float(state.get("task10_pedal_press_sign", -1.0))
                        * pedal_position
                        * float(state.get("task10_pedal_press_scale_m_per_qpos", 1.0)),
                    )
                    lid_angle = max(
                        0.0,
                        float(state.get("task10_lid_open_sign", 1.0)) * lid_qpos,
                    )
                    right_foot_body = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        "right_ankle_roll_link",
                    )
                    pedal_target_site = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_SITE,
                        "task10_trash_pedal_target",
                    )
                    hand_site = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_SITE,
                        "right_gripper_center",
                    )
                    right_sole_world = None
                    if right_foot_body >= 0:
                        right_foot_rotation = np.asarray(
                            self.data.xmat[right_foot_body], dtype=np.float64
                        ).reshape(3, 3)
                        right_sole_world = (
                            np.asarray(self.data.xpos[right_foot_body], dtype=np.float64)
                            + right_foot_rotation
                            @ np.asarray([0.035, 0.0, -0.03], dtype=np.float64)
                        )
                    pedal_target_world = (
                        np.asarray(self.data.site_xpos[pedal_target_site], dtype=np.float64)
                        if pedal_target_site >= 0
                        else None
                    )
                    hand_world = (
                        np.asarray(self.data.site_xpos[hand_site], dtype=np.float64)
                        if hand_site >= 0
                        else None
                    )
                    state["task10_release_gate"] = {
                        "pedal_joint_qpos": pedal_position,
                        "pedal_press_m": pedal_press,
                        "lid_angle_rad": lid_angle,
                        "right_sole_world": (
                            None if right_sole_world is None else right_sole_world.tolist()
                        ),
                        "right_sole_target_world": list(
                            state.get("task10_pedal_foot_target_world", [])
                        ),
                        "pedal_target_site_world": (
                            None
                            if pedal_target_world is None
                            else pedal_target_world.tolist()
                        ),
                        "right_hand_world": (
                            None if hand_world is None else hand_world.tolist()
                        ),
                        "right_hand_target_world": list(
                            state.get("task10_drop_hand_target_world", [])
                        ),
                    }
                    if not state.get("task10_terminal_physical_state_logged", False):
                        logger.info(
                            "Task 10 terminal physical state: right_sole={} sole_target={} "
                            "pedal_site={} right_hand={} hand_target={}.",
                            None
                            if right_sole_world is None
                            else right_sole_world.tolist(),
                            state.get("task10_pedal_foot_target_world"),
                            None
                            if pedal_target_world is None
                            else pedal_target_world.tolist(),
                            None if hand_world is None else hand_world.tolist(),
                            state.get("task10_drop_hand_target_world"),
                        )
                        state["task10_terminal_physical_state_logged"] = True
                    if (
                        pedal_press < float(state.get("task10_min_pedal_press_m", 0.035))
                        or lid_angle < float(state.get("task10_min_lid_open_rad", 1.20))
                    ):
                        self.request_auto_reset(
                            "Task 10 release gate failed: foot did not open the bin "
                            f"(pedal_press={pedal_press:.4f}m, lid={lid_angle:.4f}rad)"
                        )
                        return
                    logger.info(
                        "Task 10 release gate passed: pedal_press={:.4f}m, lid={:.4f}rad.",
                        pedal_press,
                        lid_angle,
                    )
                if config_bool(state.get("task10_drawer_ik_enabled", False)):
                    drawer_joint = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        "task10_trash_drawer_hinge",
                    )
                    if drawer_joint < 0:
                        self.request_auto_reset(
                            "Task 10 drawer release gate failed: drawer joint is missing"
                        )
                        return
                    drawer_angle = float(
                        self.data.qpos[int(self.model.jnt_qposadr[drawer_joint])]
                    )
                    handle_site = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_SITE,
                        "task10_trash_drawer_handle_site",
                    )
                    place_site = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_SITE,
                        "task10_trash_drawer_place_site",
                    )
                    state["task10_drawer_release_gate"] = {
                        "drawer_angle_rad": drawer_angle,
                        "minimum_open_angle_rad": float(
                            state.get("task10_drawer_min_open_angle_rad", 1.30)
                        ),
                        "handle_world": (
                            None
                            if handle_site < 0
                            else np.asarray(
                                self.data.site_xpos[handle_site], dtype=np.float64
                            ).tolist()
                        ),
                        "place_site_world": (
                            None
                            if place_site < 0
                            else np.asarray(
                                self.data.site_xpos[place_site], dtype=np.float64
                            ).tolist()
                        ),
                    }
                    if drawer_angle < float(
                        state.get("task10_drawer_min_open_angle_rad", 1.30)
                    ):
                        self.request_auto_reset(
                            "Task 10 drawer release gate failed: left hand did not "
                            f"open drawer (angle={drawer_angle:.4f}rad)"
                        )
                        return
                    logger.info(
                        "Task 10 drawer release gate passed: angle={:.4f}rad.",
                        drawer_angle,
                    )
                if config_bool(state.get("roundtrip_enabled", False)):
                    pre_release_state = dict(state)
                    # Container tasks must first reach the authored hover pose;
                    # containment can only become true after the physical hand
                    # opens and gravity carries the object below the rim.  A
                    # drop pose checks position but preserves the achieved
                    # physical grasp orientation instead of forcing uprightness.
                    if (
                        str(state.get("place_verification_mode", "pose"))
                        .strip()
                        .lower()
                        == "containment"
                    ):
                        pre_release_state["place_verification_mode"] = "drop_pose"
                    roundtrip_leg = str(state.get("roundtrip_leg", "outbound"))
                    upright_limit_key = (
                        "roundtrip_outbound_pre_release_max_upright_error_deg"
                        if roundtrip_leg == "outbound"
                        else "roundtrip_pre_release_max_upright_error_deg"
                    )
                    pre_release_state["place_max_upright_error_deg"] = float(
                        state.get(
                            upright_limit_key,
                            state.get(
                                "roundtrip_pre_release_max_upright_error_deg",
                                state["place_max_upright_error_deg"],
                            ),
                        )
                    )
                    pre_release_state["place_error_threshold_m"] = float(
                        state.get(
                            "roundtrip_pre_release_max_xy_error_m",
                            state["place_error_threshold_m"],
                        )
                    )
                    pre_release_state["place_max_vertical_error_m"] = float(
                        state.get(
                            "roundtrip_pre_release_max_vertical_error_m",
                            state["place_max_vertical_error_m"],
                        )
                    )
                    placement_result = self._pick_place_release_result(
                        pre_release_state,
                        place_target,
                    )
                    if not bool(placement_result.get("success", False)):
                        correction_count = int(state.get("roundtrip_place_correction_count", 0))
                        max_corrections = int(state.get("roundtrip_place_max_corrections", 6))
                        if correction_count < max_corrections and self._apply_roundtrip_place_correction(
                            state,
                            placement_result,
                        ):
                            return
                        final_hold_start = state.get("roundtrip_place_final_hold_start_step")
                        if final_hold_start is None:
                            state["roundtrip_place_final_hold_start_step"] = int(
                                self._motion_tracking_timer
                            )
                            logger.info(
                                "Holding the final authored place reference for stable "
                                "threshold evaluation: {}; object_quaternion_wxyz={}",
                                placement_result.get("reason"),
                                placement_result.get("object_quaternion_wxyz"),
                            )
                            return
                        final_hold_elapsed = int(self._motion_tracking_timer) - int(final_hold_start)
                        if final_hold_elapsed < int(
                            state.get("roundtrip_place_final_hold_steps", 120)
                        ):
                            return
                        self.request_auto_reset(
                            "place failed before release after closed-loop corrections: "
                            + str(placement_result.get("reason", "unknown"))
                        )
                        return
                    target_facing_yaw = state.get(
                        "roundtrip_place_table_facing_yaw_rad"
                    )
                    if target_facing_yaw is not None:
                        current_timer = int(self._motion_tracking_timer)
                        hold_start = state.get(
                            "roundtrip_pre_release_facing_hold_start_timer"
                        )
                        if hold_start is None:
                            hold_start = current_timer
                            state[
                                "roundtrip_pre_release_facing_hold_start_timer"
                            ] = hold_start
                            state["roundtrip_pre_release_facing_stable_steps"] = 0
                            state[
                                "roundtrip_pre_release_facing_last_evaluated_timer"
                            ] = None
                        actual_root_yaw = float(
                            np.asarray(self.rpy, dtype=np.float64)[2]
                        )
                        facing_error_deg = float(
                            np.degrees(
                                abs(
                                    wrap_to_pi_float(
                                        actual_root_yaw - float(target_facing_yaw)
                                    )
                                )
                            )
                        )
                        max_facing_error_deg = float(
                            state.get(
                                "roundtrip_pre_release_max_facing_error_deg", 5.0
                            )
                        )
                        if state.get(
                            "roundtrip_pre_release_facing_last_evaluated_timer"
                        ) != current_timer:
                            if facing_error_deg <= max_facing_error_deg:
                                state[
                                    "roundtrip_pre_release_facing_stable_steps"
                                ] = int(
                                    state.get(
                                        "roundtrip_pre_release_facing_stable_steps", 0
                                    )
                                ) + 1
                            else:
                                state[
                                    "roundtrip_pre_release_facing_stable_steps"
                                ] = 0
                            state[
                                "roundtrip_pre_release_facing_last_evaluated_timer"
                            ] = current_timer
                        stable_steps = int(
                            state.get(
                                "roundtrip_pre_release_facing_stable_steps", 0
                            )
                        )
                        required_steps = int(
                            state.get(
                                "roundtrip_pre_release_facing_required_stable_steps",
                                20,
                            )
                        )
                        hold_elapsed = max(0, current_timer - int(hold_start))
                        if stable_steps < required_steps:
                            max_hold_steps = int(
                                state.get(
                                    "roundtrip_pre_release_facing_max_steps", 300
                                )
                            )
                            if hold_elapsed >= max_hold_steps:
                                self.request_auto_reset(
                                    "place failed before release: measured root did not "
                                    "face the destination table "
                                    f"(error={facing_error_deg:.2f}deg > "
                                    f"{max_facing_error_deg:.2f}deg after "
                                    f"{hold_elapsed} steps)"
                                )
                                return
                            if hold_elapsed == 0 or hold_elapsed % 50 == 0:
                                logger.info(
                                    "Holding terminal place reference before release: "
                                    "actual_yaw={:.2f}deg, table_yaw={:.2f}deg, "
                                    "error={:.2f}deg, stable={}/{} steps.",
                                    float(np.degrees(actual_root_yaw)),
                                    float(np.degrees(float(target_facing_yaw))),
                                    facing_error_deg,
                                    stable_steps,
                                    required_steps,
                                )
                            return
                        if not config_bool(
                            state.get(
                                "roundtrip_pre_release_facing_pass_logged", False
                            )
                        ):
                            state["roundtrip_pre_release_facing_pass_logged"] = True
                            logger.info(
                                "Measured root faces the destination table before release: "
                                "actual_yaw={:.2f}deg, table_yaw={:.2f}deg, "
                                "error={:.2f}deg, stable={}/{} steps.",
                                float(np.degrees(actual_root_yaw)),
                                float(np.degrees(float(target_facing_yaw))),
                                facing_error_deg,
                                stable_steps,
                                required_steps,
                            )
                    # Contact-rich carries can arrive geometrically upright
                    # while the bottle is still oscillating inside the closed
                    # fingers.  Optionally require measured object velocities
                    # to remain low before opening; this is a reusable physical
                    # release gate and never edits object state.
                    object_stable_required = max(
                        0,
                        int(
                            os.environ.get(
                                "ROUNDTRIP_PRE_RELEASE_OBJECT_STABLE_STEPS", "0"
                            )
                        ),
                    )
                    if object_stable_required > 0:
                        velocity_getter = getattr(
                            self, "get_pick_place_live_object_velocity", None
                        )
                        velocity = (
                            velocity_getter(state["pick_object_target_name"])
                            if callable(velocity_getter)
                            else None
                        )
                        linear_speed = float("inf")
                        angular_speed = float("inf")
                        if isinstance(velocity, dict):
                            linear_speed = float(
                                np.linalg.norm(
                                    np.asarray(velocity.get("linear"), dtype=np.float64)
                                )
                            )
                            angular_speed = float(
                                np.linalg.norm(
                                    np.asarray(velocity.get("angular"), dtype=np.float64)
                                )
                            )
                        max_linear_speed = float(
                            os.environ.get(
                                "ROUNDTRIP_PRE_RELEASE_MAX_LINEAR_SPEED_M_S", "0.05"
                            )
                        )
                        max_angular_speed = float(
                            os.environ.get(
                                "ROUNDTRIP_PRE_RELEASE_MAX_ANGULAR_SPEED_RAD_S", "0.75"
                            )
                        )
                        stable_now = bool(
                            linear_speed <= max_linear_speed
                            and angular_speed <= max_angular_speed
                        )
                        current_timer = int(
                            getattr(self, "_motion_tracking_timer", 0)
                        )
                        if state.get("roundtrip_pre_release_object_stable_start_step") is None:
                            state["roundtrip_pre_release_object_stable_start_step"] = current_timer
                        if state.get("roundtrip_pre_release_object_last_timer") != current_timer:
                            state["roundtrip_pre_release_object_last_timer"] = current_timer
                            state["roundtrip_pre_release_object_stable_steps"] = (
                                int(
                                    state.get(
                                        "roundtrip_pre_release_object_stable_steps", 0
                                    )
                                )
                                + 1
                                if stable_now
                                else 0
                            )
                        object_stable_steps = int(
                            state.get("roundtrip_pre_release_object_stable_steps", 0)
                        )
                        object_stable_elapsed = current_timer - int(
                            state["roundtrip_pre_release_object_stable_start_step"]
                        )
                        if object_stable_steps < object_stable_required:
                            max_object_hold_steps = int(
                                os.environ.get(
                                    "ROUNDTRIP_PRE_RELEASE_OBJECT_MAX_HOLD_STEPS", "300"
                                )
                            )
                            if object_stable_elapsed >= max_object_hold_steps:
                                self.request_auto_reset(
                                    "place failed before release: bottle did not settle "
                                    f"inside the closed-hand hold (linear={linear_speed:.4f}m/s, "
                                    f"angular={angular_speed:.4f}rad/s)"
                                )
                                return
                            last_object_log_timer = state.get(
                                "roundtrip_pre_release_object_last_log_timer"
                            )
                            should_log_object_hold = bool(
                                object_stable_elapsed == 0
                                or (
                                    object_stable_elapsed % 50 == 0
                                    and last_object_log_timer != current_timer
                                )
                            )
                            if should_log_object_hold:
                                state[
                                    "roundtrip_pre_release_object_last_log_timer"
                                ] = current_timer
                                logger.info(
                                    "Holding the closed hand until the physically supported "
                                    "bottle settles: linear={:.4f}/{:.4f}m/s, angular={:.4f}/"
                                    "{:.4f}rad/s, stable={}/{} steps.",
                                    linear_speed,
                                    max_linear_speed,
                                    angular_speed,
                                    max_angular_speed,
                                    object_stable_steps,
                                    object_stable_required,
                                )
                            return
                        logger.info(
                            "Bottle velocity settled before physical release: linear={:.4f}m/s, "
                            "angular={:.4f}rad/s, stable={}/{} steps.",
                            linear_speed,
                            angular_speed,
                            object_stable_steps,
                            object_stable_required,
                        )
                    logger.info(
                        "Pre-release bottle pose verified: xy_error={:.4f}m, "
                        "vertical_error={:.4f}m, upright_error={:.2f}deg.",
                        float(placement_result["xy_error_m"]),
                        float(placement_result["vertical_error_m"]),
                        float(placement_result["upright_error_deg"]),
                    )
                target_pos, target_quat_wxyz = self._pick_place_target_pose(
                    place_target,
                    position_source="grasp",
                    current_quat_wxyz=current_quat_wxyz,
                )
                self._begin_pick_place_hand_phase(target_pos, target_quat_wxyz, state["place_steps"], "open_gripper")
                state["stage"] = "open_gripper"
            return

        if stage == "open_gripper":
            self._log_pick_place_stage(stage)
            alpha = self._pick_place_phase_alpha()
            if alpha < 1.0:
                return
            if (
                config_bool(state.get("roundtrip_enabled", False))
                and not config_bool(state.get("roundtrip_pure_physics", False))
            ):
                if state.get("release_pre_settle_start_step") is None:
                    state["release_pre_settle_start_step"] = int(self._motion_tracking_timer)
                    state["release_pre_settle_stable_steps"] = 0
                    logger.info(
                        "Gripper fully open; holding briefly before zero-velocity constraint release."
                    )
                    return
                velocity_getter = getattr(self, "get_pick_place_live_object_velocity", None)
                velocity = (
                    velocity_getter(state["pick_object_target_name"])
                    if callable(velocity_getter)
                    else None
                )
                linear_speed = float("inf")
                angular_speed = float("inf")
                if isinstance(velocity, dict):
                    linear_speed = float(np.linalg.norm(np.asarray(velocity.get("linear"), dtype=np.float64)))
                    angular_speed = float(np.linalg.norm(np.asarray(velocity.get("angular"), dtype=np.float64)))
                pre_settle_elapsed = int(self._motion_tracking_timer) - int(
                    state["release_pre_settle_start_step"]
                )
                min_steps = int(state.get("release_pre_settle_min_steps", 30))
                if pre_settle_elapsed < min_steps:
                    return
                logger.info(
                    "Releasing hovered bottle after {} open-hand hold steps: linear_speed={:.4f}m/s, "
                    "angular_speed={:.4f}rad/s.",
                    pre_settle_elapsed,
                    linear_speed,
                    angular_speed,
                )
                if not config_bool(state.get("roundtrip_pure_physics", False)):
                    collision_disabler = getattr(
                        self,
                        "disable_pick_place_gripper_collisions",
                        None,
                    )
                    if callable(collision_disabler):
                        state["release_disabled_gripper_collisions"] = collision_disabler(
                            state.get("gripper_side", "right"),
                            state["pick_object_target_name"],
                        )
            elif config_bool(state.get("roundtrip_enabled", False)):
                logger.info(
                    "Round-trip hand is fully open; the bottle remains collision-enabled "
                    "and is settling under contact-only MuJoCo dynamics."
                )
            if config_bool(state.get("grasp_constraint_enabled", True)):
                constraint_deactivator = getattr(
                    self, "deactivate_pick_place_grasp_constraint", None
                )
                release_result = (
                    constraint_deactivator(
                        state["pick_object_target_name"],
                        state.get("gripper_side", "right"),
                        preserve_object_velocity=(
                            config_bool(
                                state.get("task10_pedal_drop_ik_enabled", False)
                            )
                            or config_bool(
                                state.get("task10_drawer_ik_enabled", False)
                            )
                        ),
                    )
                    if callable(constraint_deactivator)
                    else None
                )
                if not isinstance(release_result, dict) or bool(
                    release_result.get("active", True)
                ):
                    self.request_auto_reset(
                        "place failed: grasp constraint could not be released"
                    )
                    return
            else:
                logger.info(
                    "Hand is fully open; bottle is already unconstrained "
                    "and falling under contact-only MuJoCo dynamics."
                )
            if (
                config_bool(state.get("roundtrip_enabled", False))
                and not config_bool(state.get("roundtrip_pure_physics", False))
            ):
                release_target = state.get("roundtrip_place_current_gripper_target")
                pose_stabilizer = getattr(
                    self,
                    "stabilize_pick_place_released_object_pose",
                    None,
                )
                if isinstance(release_target, dict) and callable(pose_stabilizer):
                    state["release_stabilized_object_pose"] = pose_stabilizer(
                        state["pick_object_target_name"],
                        release_target["object_position"],
                        release_target["object_quaternion_wxyz"],
                    )
            state["release_constraint_deactivated"] = True
            state["has_object"] = False
            state["release_settle_start_step"] = int(self._motion_tracking_timer)
            if config_bool(
                state.get("post_release_default_recovery_enabled", False)
            ):
                logger.info(
                    "Gripper opened and bottle released; withdrawing immediately "
                    "through the fixed-root place path instead of inserting a "
                    "separate release-settle pause."
                )
                if not self._start_pick_place_post_release_default_recovery(state):
                    self.request_auto_reset(
                        "place released but default-posture recovery could not start"
                    )
                return
            if (
                config_bool(state.get("task10_pedal_drop_ik_enabled", False))
                and config_bool(state.get("task10_post_drop_reverse_enabled", False))
            ):
                logger.info(
                    "Task 10 gripper opened and physical grasp released; starting "
                    "post-drop reverse IK immediately and deferring containment verification."
                )
                if not self._start_pick_place_post_drop_reverse(state):
                    self.request_auto_reset(
                        "place released but post-drop reverse IK recovery could not start"
                    )
                return
            if (
                config_bool(state.get("task10_drawer_ik_enabled", False))
                and config_bool(
                    state.get("task10_drawer_post_release_reverse_enabled", True)
                )
            ):
                logger.info(
                    "Task 10 right gripper opened and bottle released physically; "
                    "starting drawer-close reverse before containment verification."
                )
                if not self._start_pick_place_post_drawer_reverse(state):
                    self.request_auto_reset(
                        "place released but drawer-close recovery could not start"
                    )
                return
            state["stage"] = "release_settle"
            logger.info(
                "Gripper opened and grasp constraint released; waiting {} control steps before pose verification.",
                int(state["release_verify_steps"]),
            )
            return

        if stage == "track_post_release_default":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            if self.ref_motion_phase < 0.999:
                return
            placement_result = self._pick_place_release_result(
                state,
                place_target,
            )
            if not bool(placement_result.get("success", False)):
                self.request_auto_reset(
                    "place failed after default-posture recovery: "
                    + str(placement_result.get("reason", "unknown"))
                    + "; object_quaternion_wxyz="
                    + str(placement_result.get("object_quaternion_wxyz"))
                )
                return
            logger.info(
                "Verified released bottle after continuous default recovery: "
                "xy_error={:.4f}m, vertical_error={:.4f}m, "
                "upright_error={:.2f}deg; final static tail={} frames.",
                float(placement_result["xy_error_m"]),
                float(placement_result["vertical_error_m"]),
                float(placement_result["upright_error_deg"]),
                int(state.get("post_release_default_hold_frames", 75)),
            )
            state["final_place_result"] = placement_result
            state["stage"] = "done"
            self._stop_requested = True
            return

        if stage == "release_settle":
            self._log_pick_place_stage(stage)
            settle_elapsed = int(self._motion_tracking_timer) - int(
                state.get("release_settle_start_step") or self._motion_tracking_timer
            )
            if settle_elapsed < int(state["release_verify_steps"]):
                return
            require_upright_support = bool(
                config_bool(
                    state.get("roundtrip_return_require_upright_support", False)
                )
                and str(state.get("roundtrip_leg", "outbound")) == "return"
            )
            placement_result = self._pick_place_release_result(
                state,
                place_target,
                # Table support is useful to distinguish a safe early handoff
                # from an airborne drop, but it must not silently replace the
                # task's pose/upright release criteria. Legacy callers can opt
                # in explicitly; formal collection defaults to strict pose.
                allow_roundtrip_supported_pose=bool(
                    not require_upright_support
                    and config_bool(
                        state.get("roundtrip_allow_supported_pose_release", False)
                    )
                ),
                require_roundtrip_upright_support=require_upright_support,
            )
            if config_bool(state.get("task10_pedal_drop_ik_enabled", False)):
                state["task10_final_place_result"] = placement_result
                if config_bool(state.get("task10_post_drop_reverse_enabled", False)):
                    if bool(placement_result.get("success", False)):
                        logger.info(
                            "Verified released bottle placement: xy_error={:.4f}m, "
                            "vertical_error={:.4f}m, upright_error={:.2f}deg; "
                            "starting post-drop recovery.",
                            float(placement_result["xy_error_m"]),
                            float(placement_result["vertical_error_m"]),
                            float(placement_result["upright_error_deg"]),
                        )
                    else:
                        logger.warning(
                            "Task 10 placement verification failed ({}); recovering the robot "
                            "to default posture before reset.",
                            placement_result.get("reason", "unknown"),
                        )
                    if not self._start_pick_place_post_drop_reverse(state):
                        self.request_auto_reset(
                            "place finished but post-drop reverse IK recovery could not start"
                        )
                    return
            if not bool(placement_result.get("success", False)):
                self.request_auto_reset(
                    "place failed after release settle: "
                    + str(placement_result.get("reason", "unknown"))
                    + "; object_quaternion_wxyz="
                    + str(placement_result.get("object_quaternion_wxyz"))
                )
                return
            logger.info(
                "Verified released bottle placement: xy_error={:.4f}m, vertical_error={:.4f}m, "
                "upright_error={:.2f}deg.",
                float(placement_result["xy_error_m"]),
                float(placement_result["vertical_error_m"]),
                float(placement_result["upright_error_deg"]),
            )
            state["final_place_result"] = placement_result
            task19_finalize_at_release = bool(
                config_bool(
                    os.environ.get(
                        "TASK19_FINALIZE_AT_VERIFIED_RELEASE",
                        False,
                    )
                )
                and state.get("post_grasp_continuation_motion_file")
                and str(state.get("roundtrip_leg", "outbound")) == "return"
            )
            if task19_finalize_at_release:
                # Task19 ends after its configured released-object verifier
                # (table pose or containment) passes the physical settle window.
                # Unlike the dual-bottle task, there is no subsequent pickup
                # leg that requires clearing and recovering the active hand.
                # Keep the terminal reference and open gripper stationary while
                # the existing door/object completion evaluator accumulates its
                # consecutive stability samples.  This avoids re-contacting an
                # already valid placement without writing object state or adding
                # another controller.
                state["roundtrip_return_place_result"] = placement_result
                state["task19_final_release_hold_start_timer"] = int(
                    self._motion_tracking_timer
                )
                state["stage"] = "task19_final_release_hold"
                logger.info(
                    "Task19 released bottle passed the configured placement gate; "
                    "holding the open-hand terminal reference for the final "
                    "door/object stability gate."
                )
                return
            if config_bool(state.get("roundtrip_enabled", False)) and state.get("roundtrip_leg") == "outbound":
                state["roundtrip_first_place_verified"] = True
                state["roundtrip_first_place_result"] = placement_result
                if not self._start_roundtrip_post_place_reverse(state):
                    self.request_auto_reset(
                        "outbound place succeeded but local hand recovery could not start"
                    )
                return
            if config_bool(state.get("roundtrip_enabled", False)) and state.get("roundtrip_leg") == "return":
                state["roundtrip_return_place_result"] = placement_result
                if not self._start_roundtrip_post_place_reverse(state):
                    self.request_auto_reset(
                        "return place succeeded but local hand recovery could not start"
                    )
                return
            else:
                state["stage"] = "done"
            self._stop_requested = True
            return

        if stage == "task19_final_release_hold":
            self._log_pick_place_stage(stage)
            require_upright_support = config_bool(
                state.get("roundtrip_return_require_upright_support", True)
            )
            final_placement_result = self._pick_place_release_result(
                state,
                place_target,
                allow_roundtrip_supported_pose=not require_upright_support,
                require_roundtrip_upright_support=require_upright_support,
            )
            state["roundtrip_return_place_result"] = final_placement_result
            if not bool(final_placement_result.get("success", False)):
                self.request_auto_reset(
                    "Task19 bottle left upright table support during final "
                    "open-hand hold: "
                    + str(final_placement_result.get("reason", "unknown"))
                )
                return
            schedule_cfg = OmegaConf.select(
                self.cfg, "deploy.gripper_schedule", default=None
            )
            if schedule_cfg is not None:
                self._update_gripper_schedule_completion(schedule_cfg, 1.0)
            if bool(
                getattr(
                    self,
                    "_gripper_schedule_completion_succeeded",
                    False,
                )
            ):
                state["roundtrip_success"] = True
                state["stage"] = "roundtrip_done"
                logger.info(
                    "Task19 bottle-through-door chain completed at the verified "
                    "upright tabletop release; the open hand remained stationary."
                )
                self._stop_requested = True
                return
            hold_start = int(
                state.get(
                    "task19_final_release_hold_start_timer",
                    self._motion_tracking_timer,
                )
            )
            hold_elapsed = int(self._motion_tracking_timer) - hold_start
            if hold_elapsed >= int(
                state.get("post_grasp_reverse_settle_max_steps", 300)
            ):
                self.request_auto_reset(
                    "Task19 final pure-physical completion did not stabilize at "
                    "the verified open-hand release: "
                    + str(
                        getattr(
                            self,
                            "_gripper_schedule_completion_last_result",
                            {},
                        )
                    )
                )
            return

        if stage == "track_roundtrip_post_place_reverse":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            if self.ref_motion_phase < 0.999:
                return
            current_timer = int(self._motion_tracking_timer)
            settle_start = state.get("roundtrip_post_place_settle_start_timer")
            if settle_start is None:
                settle_start = current_timer
                state["roundtrip_post_place_settle_start_timer"] = settle_start
                state["roundtrip_post_place_settle_stable_steps"] = 0
                state["roundtrip_post_place_settle_last_evaluated_timer"] = None
                logger.info(
                    "Round-trip local post-place IK reached the Auto Route default; "
                    "holding the current table-side root until closed-loop arms settle."
                )
            settle_elapsed = max(0, current_timer - int(settle_start))
            settle_status = self._pick_place_post_grasp_reverse_default_status()
            if state.get("roundtrip_post_place_settle_last_evaluated_timer") != current_timer:
                if bool(settle_status["stable"]):
                    state["roundtrip_post_place_settle_stable_steps"] = int(
                        state.get("roundtrip_post_place_settle_stable_steps", 0)
                    ) + 1
                else:
                    state["roundtrip_post_place_settle_stable_steps"] = 0
                state["roundtrip_post_place_settle_last_evaluated_timer"] = current_timer
            min_steps = int(state.get("post_grasp_reverse_settle_min_steps", 90))
            required_steps = int(
                state.get("post_grasp_reverse_settle_required_stable_steps", 15)
            )
            stable_steps = int(state.get("roundtrip_post_place_settle_stable_steps", 0))
            if settle_elapsed >= min_steps and stable_steps >= required_steps:
                leg = str(state.get("roundtrip_leg", "outbound"))
                logger.info(
                    "Round-trip {} post-place default recovered locally after {} steps: "
                    "root remains live, stable={}/{}, max_arm_error={:.4f}rad ({})",
                    leg,
                    settle_elapsed,
                    stable_steps,
                    required_steps,
                    float(settle_status["max_arm_error_rad"]),
                    settle_status["max_arm_error_joint"],
                )
                if leg == "outbound":
                    if config_bool(
                        state.get("roundtrip_one_way_enabled", False)
                    ):
                        final_placement_result = self._pick_place_release_result(
                            state,
                            place_target,
                            allow_roundtrip_supported_pose=True,
                            require_roundtrip_upright_support=False,
                        )
                        state["roundtrip_first_place_result"] = (
                            final_placement_result
                        )
                        if not bool(final_placement_result.get("success", False)):
                            self.request_auto_reset(
                                "Task6 one-way blue bottle left physical table "
                                "support during final default-pose recovery: "
                                + str(
                                    final_placement_result.get("reason", "unknown")
                                )
                            )
                            return
                        state["roundtrip_success"] = True
                        state["stage"] = "roundtrip_done"
                        logger.info(
                            "Task6 one-way dual-table transfer completed after "
                            "the blue bottle remained physically supported and "
                            "the robot recovered its local default posture."
                        )
                        self._stop_requested = True
                        return
                    if not self._start_roundtrip_route_tail_retreat(state):
                        self.request_auto_reset(
                            "outbound place recovered but ordinary route-tail "
                            "reverse playback could not start"
                        )
                else:
                    require_upright_support = config_bool(
                        state.get(
                            "roundtrip_return_require_upright_support",
                            False,
                        )
                    )
                    final_placement_result = self._pick_place_release_result(
                        state,
                        place_target,
                        allow_roundtrip_supported_pose=not require_upright_support,
                        require_roundtrip_upright_support=require_upright_support,
                    )
                    state["roundtrip_return_place_result"] = final_placement_result
                    if not bool(final_placement_result.get("success", False)):
                        self.request_auto_reset(
                            "red bottle left table support during final default-pose "
                            "recovery: "
                            + str(final_placement_result.get("reason", "unknown"))
                        )
                        return

                    # Task19 switches from its serial door/transport motion to
                    # a live CUDA place motion and then to this local recovery.
                    # The door evaluator has already observed handle-before-door
                    # causality during the serial motion, but it must see the
                    # final released, supported bottle and settled robot before
                    # this state machine is allowed to stop the rollout.
                    task19_completion = bool(
                        state.get("post_grasp_continuation_motion_file")
                    )
                    if task19_completion:
                        schedule_cfg = OmegaConf.select(
                            self.cfg, "deploy.gripper_schedule", default=None
                        )
                        if schedule_cfg is not None:
                            self._update_gripper_schedule_completion(
                                schedule_cfg, 1.0
                            )
                        if not bool(
                            getattr(
                                self,
                                "_gripper_schedule_completion_succeeded",
                                False,
                            )
                        ):
                            if not state.get(
                                "task19_final_completion_wait_logged", False
                            ):
                                logger.info(
                                    "Task19 local default recovered; holding it "
                                    "until the pure-physical door/object evaluator "
                                    "passes its consecutive-stability window."
                                )
                                state["task19_final_completion_wait_logged"] = True
                            if settle_elapsed >= int(
                                state.get(
                                    "post_grasp_reverse_settle_max_steps", 300
                                )
                            ):
                                self.request_auto_reset(
                                    "Task19 final pure-physical completion did not "
                                    "stabilize: "
                                    + str(
                                        getattr(
                                            self,
                                            "_gripper_schedule_completion_last_result",
                                            {},
                                        )
                                    )
                                )
                            return
                    state["roundtrip_success"] = True
                    state["stage"] = "roundtrip_done"
                    if task19_completion:
                        logger.info(
                            "Task19 bottle-through-door chain completed after the "
                            "destination placement recovered to its local default "
                            "posture."
                        )
                    else:
                        logger.info(
                            "Dual-bottle exchange completed successfully after the "
                            "return placement recovered to its local default posture; "
                            "red remains supported on the destination table."
                        )
                    self._stop_requested = True
                return
            if settle_elapsed >= int(state.get("post_grasp_reverse_settle_max_steps", 300)):
                self.request_auto_reset(
                    "round-trip post-place local recovery did not settle: "
                    f"max_arm_error={float(settle_status['max_arm_error_rad']):.4f}rad "
                    f"({settle_status['max_arm_error_joint']})"
                )
            return

        if stage == "track_roundtrip_route_tail_retreat":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            if self.ref_motion_phase < 0.999:
                return
            current_timer = int(self._motion_tracking_timer)
            settle_start = state.get("roundtrip_route_tail_retreat_settle_start_timer")
            if settle_start is None:
                settle_start = current_timer
                state["roundtrip_route_tail_retreat_settle_start_timer"] = settle_start
                state["roundtrip_route_tail_retreat_settle_stable_steps"] = 0
                state["roundtrip_route_tail_retreat_settle_last_evaluated_timer"] = None
                logger.info(
                    "Reversed ordinary route tail reached its 0.8 m endpoint; "
                    "holding that known route frame before the next normal Auto Route."
                )
            settle_elapsed = max(0, current_timer - int(settle_start))
            settle_status = self._pick_place_post_grasp_reverse_default_status()
            if (
                state.get("roundtrip_route_tail_retreat_settle_last_evaluated_timer")
                != current_timer
            ):
                if bool(settle_status["stable"]):
                    state["roundtrip_route_tail_retreat_settle_stable_steps"] = int(
                        state.get("roundtrip_route_tail_retreat_settle_stable_steps", 0)
                    ) + 1
                else:
                    state["roundtrip_route_tail_retreat_settle_stable_steps"] = 0
                state["roundtrip_route_tail_retreat_settle_last_evaluated_timer"] = (
                    current_timer
                )
            min_steps = int(state.get("post_grasp_reverse_settle_min_steps", 90))
            required_steps = int(
                state.get("post_grasp_reverse_settle_required_stable_steps", 15)
            )
            stable_steps = int(
                state.get("roundtrip_route_tail_retreat_settle_stable_steps", 0)
            )
            if settle_elapsed >= min_steps and stable_steps >= required_steps:
                leg = str(state.get("roundtrip_leg", "outbound"))
                actual_xy = np.asarray(
                    getattr(self, "pos", [0.0, 0.0, 0.0]), dtype=np.float64
                )[:2]
                goal_pose = state.get("roundtrip_route_tail_retreat_goal_pose") or {}
                goal_xy = np.asarray(
                    goal_pose.get("position", [*actual_xy, 0.0]), dtype=np.float64
                )[:2]
                logger.info(
                    "Round-trip {} reversed ordinary-route tail settled: actual_xy={}, "
                    "requested_xy={}, endpoint_error={:.3f}m, stable={}/{}.",
                    leg,
                    np.round(actual_xy, 4).tolist(),
                    np.round(goal_xy, 4).tolist(),
                    float(np.linalg.norm(actual_xy - goal_xy)),
                    stable_steps,
                    required_steps,
                )
                if leg != "outbound":
                    self.request_auto_reset(
                        "route-tail retreat is only valid between the two exchange legs"
                    )
                    return
                self._begin_pick_place_roundtrip_return(state)
                return
            if settle_elapsed >= int(state.get("post_grasp_reverse_settle_max_steps", 300)):
                self.request_auto_reset(
                    "round-trip ordinary route-tail retreat did not settle: "
                    f"max_arm_error={float(settle_status['max_arm_error_rad']):.4f}rad "
                    f"({settle_status['max_arm_error_joint']})"
                )
            return

        if stage == "track_post_drop_reverse":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            if self.ref_motion_phase < 0.999:
                return
            logger.info("Post-drop reverse IK completed; recovered the default posture.")
            placement_result = self._pick_place_release_result(state, place_target)
            state["task10_final_place_result"] = placement_result
            if not bool(placement_result.get("success", False)):
                self.request_auto_reset(
                    "place failed after post-drop recovery: "
                    + str(placement_result.get("reason", "unknown"))
                )
                return
            logger.info(
                "Verified released bottle after default-posture recovery: "
                "xy_error={:.4f}m, vertical_error={:.4f}m, upright_error={:.2f}deg.",
                float(placement_result["xy_error_m"]),
                float(placement_result["vertical_error_m"]),
                float(placement_result["upright_error_deg"]),
            )
            state["stage"] = "done"
            self._stop_requested = True
            return

        if stage == "track_post_drawer_reverse":
            self._force_stand_reference = False
            self._log_pick_place_stage(stage)
            if self.ref_motion_phase < 0.999:
                return
            drawer_joint = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                "task10_trash_drawer_hinge",
            )
            if drawer_joint < 0:
                self.request_auto_reset(
                    "Task 10 drawer final gate failed: drawer joint is missing"
                )
                return
            drawer_angle = float(
                self.data.qpos[int(self.model.jnt_qposadr[drawer_joint])]
            )
            max_closed = float(
                state.get("task10_drawer_max_closed_angle_rad", 0.12)
            )
            placement_result = self._pick_place_release_result(state, place_target)
            combined_result = {
                **placement_result,
                "drawer_angle_rad": drawer_angle,
                "maximum_closed_angle_rad": max_closed,
                "drawer_closed": bool(drawer_angle <= max_closed),
                "left_gripper_released": bool(
                    state.get("task10_drawer_left_gripper_released", False)
                ),
            }
            combined_result["success"] = bool(
                placement_result.get("success", False)
                and combined_result["drawer_closed"]
                and combined_result["left_gripper_released"]
            )
            state["task10_drawer_final_result"] = combined_result
            if not combined_result["drawer_closed"]:
                self.request_auto_reset(
                    "Task 10 drawer final gate failed: drawer remained open "
                    f"(angle={drawer_angle:.4f}rad, max={max_closed:.4f}rad)"
                )
                return
            if not combined_result["left_gripper_released"]:
                self.request_auto_reset(
                    "Task 10 drawer recovery finished before the left hand released"
                )
                return
            logger.info(
                "Task 10 drawer recovery gate passed: drawer={:.4f}rad, "
                "left_gripper_released=true.",
                drawer_angle,
            )
            if not bool(placement_result.get("success", False)):
                self.request_auto_reset(
                    "Task 10 drawer containment failed after closing: "
                    + str(placement_result.get("reason", "unknown"))
                )
                return
            logger.info(
                "Task 10 drawer sequence completed: drawer={:.4f}rad, bottle "
                "contained, both hands recovered to default posture.",
                drawer_angle,
            )
            state["stage"] = "done"
            self._stop_requested = True
            return

        if stage in {"done", "roundtrip_done"}:
            self._log_pick_place_stage(stage)
