"""PickPlaceReference behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class PickPlaceReferenceMixin:
    def _resolve_pick_place_target(self, target_object_name: str):
        if not hasattr(self, "get_reference_override_target"):
            return None
        state = getattr(self, "_pick_place_sequence", None)
        use_live_object_pose = False
        if isinstance(state, dict):
            use_live_object_pose = bool(state.get("use_live_pick_place_target", False))
        target = self.get_reference_override_target(
            {
                "target_object_name": target_object_name,
                "gripper_side": str(state.get("gripper_side", "right")) if isinstance(state, dict) else "right",
                "use_live_object_pose": use_live_object_pose,
            }
        )
        if (
            isinstance(target, dict)
            and isinstance(state, dict)
            and state.get("roundtrip_leg") == "return"
            and state.get("gripper_side") == "left"
            and str(target_object_name) == str(state.get("pick_object_target_name"))
            and isinstance(state.get("roundtrip_return_left_pick_runtime_target"), dict)
        ):
            runtime_target = state["roundtrip_return_left_pick_runtime_target"]
            center_position = list(runtime_target["position"])
            center_quaternion = list(runtime_target["quaternion_wxyz"])
            live_pose_mode = str(runtime_target.get("pose_mode", ""))
            if live_pose_mode in {
                "live-object-equivariant",
                "fallen-topdown-long-axis",
            }:
                if live_pose_mode == "fallen-topdown-long-axis":
                    live_pose_getter = getattr(
                        self, "get_pick_place_live_object_pose", None
                    )
                    current_object_pose = (
                        live_pose_getter(target_object_name)
                        if callable(live_pose_getter)
                        else None
                    )
                    if isinstance(current_object_pose, dict):
                        live_center_position, live_center_quaternion = (
                            fallen_bottle_topdown_grasp_center_pose(
                                current_object_pose["position"],
                                current_object_pose["quaternion_wxyz"],
                                center_height_offset_m=float(
                                    runtime_target.get(
                                        "fallen_center_height_offset_m", 0.03
                                    )
                                ),
                                long_axis_yaw_offset_deg=float(
                                    runtime_target.get(
                                        "fallen_long_axis_yaw_offset_deg", 0.0
                                    )
                                ),
                            )
                        )
                    else:
                        live_center_position = None
                        live_center_quaternion = None
                else:
                    live_center_position = resolve_target_world_position(
                        target,
                        position_source="grasp",
                        point_role="center",
                    )
                    live_center_quaternion = resolve_target_world_quaternion_wxyz(
                        target,
                        position_source="grasp",
                        point_role="center",
                    )
                if live_center_position is not None:
                    center_position = np.asarray(
                        live_center_position, dtype=np.float64
                    ).tolist()
                if live_center_quaternion is not None:
                    live_center_position_np = np.asarray(
                        center_position, dtype=np.float64
                    )
                    planned_center_position_np = np.asarray(
                        runtime_target["position"], dtype=np.float64
                    )
                    live_translation_drift_m = float(
                        np.linalg.norm(
                            live_center_position_np - planned_center_position_np
                        )
                    )
                    live_vertical_drift_m = float(
                        abs(
                            live_center_position_np[2]
                            - planned_center_position_np[2]
                        )
                    )
                    max_translation_drift_m = float(
                        os.environ.get(
                            "ROUNDTRIP_LEFT_LIVE_TARGET_MAX_DRIFT_M", "0.15"
                        )
                    )
                    max_vertical_drift_m = float(
                        os.environ.get(
                            "ROUNDTRIP_LEFT_LIVE_TARGET_MAX_VERTICAL_DRIFT_M",
                            "0.12",
                        )
                    )
                    live_target_valid = (
                        np.isfinite(live_center_position_np).all()
                        and live_translation_drift_m <= max_translation_drift_m
                        and live_vertical_drift_m <= max_vertical_drift_m
                    )
                    if live_target_valid:
                        # The measured object target is hand-independent.  The
                        # left/right endpoint difference belongs exclusively to
                        # each hand's fixed center-to-wrist frame mapping.
                        center_quaternion = quat_normalize_wxyz(
                            live_center_quaternion
                        )
                        state["roundtrip_left_live_target_last_valid"] = {
                            "position": center_position,
                            "quaternion_wxyz": center_quaternion,
                            "translation_drift_m": live_translation_drift_m,
                            "vertical_drift_m": live_vertical_drift_m,
                        }
                    else:
                        last_valid_target = state.get(
                            "roundtrip_left_live_target_last_valid"
                        )
                        if isinstance(last_valid_target, dict):
                            center_position = list(last_valid_target["position"])
                            center_quaternion = list(
                                last_valid_target["quaternion_wxyz"]
                            )
                        else:
                            center_position = list(runtime_target["position"])
                            center_quaternion = list(
                                runtime_target["quaternion_wxyz"]
                            )
                        if not state.get(
                            "roundtrip_left_live_target_rejection_logged", False
                        ):
                            state[
                                "roundtrip_left_live_target_rejection_logged"
                            ] = True
                            logger.warning(
                                "Rejected off-support round-trip left live target: "
                                "translation_drift={:.3f}m, vertical_drift={:.3f}m; "
                                "holding the last valid on-table target.",
                                live_translation_drift_m,
                                live_vertical_drift_m,
                            )
            target.update(
                {
                    "grasp_world_position": center_position,
                    "grasp_center_world_position": center_position,
                    "grasp_center_world_quaternion_wxyz": center_quaternion,
                }
            )
        return target

    def _pick_place_keypoint_target_role(self) -> str:
        if getattr(self, "_pick_place_sequence", None) is None:
            return _keypoint_target_point_role(getattr(self, "_pick_place_keypoint_name", ""))
        keypoint_name = str(self._pick_place_sequence.get("keypoint_name", self._pick_place_keypoint_name))
        return _keypoint_target_point_role(keypoint_name)

    def _pick_place_target_pose(
        self,
        target: dict[str, Any],
        *,
        position_source: str,
        current_quat_wxyz: list[float],
    ) -> tuple[np.ndarray, list[float]]:
        role = self._pick_place_keypoint_target_role()
        target_pos = resolve_target_world_position(target, position_source=position_source, point_role=role)
        if target_pos is None:
            if role == "wrist":
                center_pos = resolve_target_world_position(target, position_source=position_source, point_role="center")
                center_quat = resolve_target_world_quaternion_wxyz(
                    target,
                    position_source=position_source,
                    point_role="center",
                )
                if center_pos is not None and center_quat is not None:
                    target_pos = gripper_center_pose_to_wrist_pose_wxyz(
                        center_pos,
                        center_quat,
                        hand="right" if "right" in self._pick_place_keypoint_name.lower() else "left",
                        reference_profile="g1" if getattr(self, "_is_g1_hand", False) else "adam",
                    )
            if target_pos is None:
                fallback_role = "ee" if role == "wrist" else "center"
                target_pos = resolve_target_world_position(target, position_source=position_source, point_role=fallback_role)
        if target_pos is None:
            target_pos = np.asarray(target.get("grasp_world_position"), dtype=np.float64)
        else:
            target_pos = np.asarray(target_pos, dtype=np.float64)

        target_quat_wxyz = resolve_target_world_quaternion_wxyz(
            target,
            position_source=position_source,
            point_role=role,
        )
        if target_quat_wxyz is None:
            if role == "wrist":
                target_quat_wxyz = resolve_target_world_quaternion_wxyz(
                    target,
                    position_source=position_source,
                    point_role="center",
                )
            elif role == "ee":
                target_quat_wxyz = resolve_target_world_quaternion_wxyz(
                    target,
                    position_source=position_source,
                    point_role="center",
                )
            if target_quat_wxyz is None:
                target_quat_wxyz = target.get("grasp_world_quaternion_wxyz", current_quat_wxyz)
        return target_pos, quat_normalize_wxyz(target_quat_wxyz)

    def _get_pick_place_current_control_pose(self) -> tuple[np.ndarray, list[float]] | tuple[None, None]:
        if getattr(self, "_pick_place_sequence", None) is None:
            return None, None
        current_pos = None
        if hasattr(self, "rigid_body_pos_extend"):
            current_pos = self.rigid_body_pos_extend[0, self._pick_place_rigid_body_index].detach().cpu().numpy().astype(np.float64)
        current_quat_wxyz = [1.0, 0.0, 0.0, 0.0]
        if hasattr(self, "rigid_body_rot_extend"):
            current_quat_xyzw = self.rigid_body_rot_extend[0, self._pick_place_rigid_body_index].detach().cpu().numpy()
            current_quat_wxyz = quat_normalize_wxyz(quat_xyzw_to_wxyz(current_quat_xyzw))
        return current_pos, current_quat_wxyz

    def _get_pick_place_current_center_position(self) -> np.ndarray | None:
        state = self._pick_place_sequence
        if state is None:
            return None
        site_name = state["current_site_name"]
        current_quat_wxyz = [1.0, 0.0, 0.0, 0.0]
        if hasattr(self, "rigid_body_rot_extend"):
            current_quat_xyzw = self.rigid_body_rot_extend[0, self._pick_place_rigid_body_index].detach().cpu().numpy()
            current_quat_wxyz = quat_normalize_wxyz(quat_xyzw_to_wxyz(current_quat_xyzw))
        if site_name and hasattr(self, "get_site_world_position"):
            site_position = self.get_site_world_position(site_name)
            if site_position is not None:
                site_position_np = site_position.detach().cpu().numpy().astype(np.float64)
                if site_name in {"right_gripper_ee", "left_gripper_ee"}:
                    gripper_side = "left" if site_name.startswith("left_") else "right"
                    return np.asarray(
                        gripper_ee_pose_to_gripper_center_pose_wxyz(
                            site_position_np,
                            current_quat_wxyz,
                            hand=gripper_side,
                            reference_profile="g1" if getattr(self, "_is_g1_hand", False) else "adam",
                        ),
                        dtype=np.float64,
                    )
                return site_position_np
        if hasattr(self, "rigid_body_pos_extend"):
            return self.rigid_body_pos_extend[0, self._pick_place_rigid_body_index].detach().cpu().numpy().astype(np.float64)
        return None

    def _reset_pick_place_stand_pre_switch_stabilization_state(self):
        state = getattr(self, "_pick_place_sequence", None)
        if not isinstance(state, dict):
            return
        state["stand_pre_switch_stabilization_done"] = False
        state["stand_pre_switch_stabilization_start_timer"] = None
        state["stand_pre_switch_stabilization_stable_steps"] = 0
        state["stand_pre_switch_stabilization_last_log_timer"] = None
        state.pop("stand_pre_switch_stabilization_release_status", None)

    @staticmethod
    def _motion_dict_from_joblib_payload(payload: Any) -> tuple[str, dict[str, Any]]:
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, dict) and "root_trans_offset" in value and "root_rot" in value:
                    return str(key), value
        raise ValueError("motion payload does not contain a MotionLib motion dict")

    def _build_pick_place_aligned_default_stand_motion(
        self,
        *,
        target_motion_file: str | Path,
        label: str,
    ) -> Path:
        state = self._pick_place_sequence
        if state is None:
            raise RuntimeError("pick-place state is not initialized")
        bootstrap_file = str(state.get("bootstrap_motion_file", "") or "").strip()
        if not bootstrap_file:
            bootstrap_file = str(OmegaConf.select(self.cfg, "robot.motion.motion_file", default=""))
        bootstrap_path = self._resolve_runtime_path(bootstrap_file)
        target_path = self._resolve_runtime_path(target_motion_file)
        if not bootstrap_path.is_file():
            raise FileNotFoundError(f"pick-place default stand bootstrap motion not found: {bootstrap_path}")
        if not target_path.is_file():
            raise FileNotFoundError(f"pick-place generated {label} motion not found: {target_path}")

        bootstrap_payload = joblib.load(bootstrap_path)
        target_payload = joblib.load(target_path)
        bootstrap_key, bootstrap_motion = self._motion_dict_from_joblib_payload(bootstrap_payload)
        _target_key, target_motion = self._motion_dict_from_joblib_payload(target_payload)

        target_root = np.asarray(target_motion["root_trans_offset"], dtype=np.float32)
        target_rot = np.asarray(target_motion["root_rot"], dtype=np.float32)
        if target_root.ndim != 2 or target_root.shape[0] < 1 or target_root.shape[1] != 3:
            raise ValueError(f"invalid target root_trans_offset shape in {target_path}: {target_root.shape}")
        if target_rot.ndim != 2 or target_rot.shape[0] < 1 or target_rot.shape[1] != 4:
            raise ValueError(f"invalid target root_rot shape in {target_path}: {target_rot.shape}")
        target_frame0_root = target_root[0].astype(np.float32, copy=True)
        target_frame0_rot = target_rot[0].astype(np.float32, copy=True)
        quat_norm = float(np.linalg.norm(target_frame0_rot))
        if not np.isfinite(quat_norm) or quat_norm <= 1e-8:
            raise ValueError(f"invalid target frame-0 root quaternion in {target_path}: {target_frame0_rot.tolist()}")
        target_frame0_rot = (target_frame0_rot / quat_norm).astype(np.float32)
        target_yaw = float(sRot.from_quat(target_frame0_rot).as_euler("xyz")[2])
        aligned_frame0_rot = sRot.from_euler("z", target_yaw).as_quat().astype(np.float32)

        aligned_payload = copy.deepcopy(bootstrap_payload)
        aligned_motion = aligned_payload[bootstrap_key]
        stand_root = np.asarray(aligned_motion["root_trans_offset"], dtype=np.float32)
        stand_rot = np.asarray(aligned_motion["root_rot"], dtype=np.float32)
        if stand_root.ndim != 2 or stand_root.shape[1] != 3:
            raise ValueError(f"invalid bootstrap root_trans_offset shape in {bootstrap_path}: {stand_root.shape}")
        if stand_rot.ndim != 2 or stand_rot.shape[1] != 4:
            raise ValueError(f"invalid bootstrap root_rot shape in {bootstrap_path}: {stand_rot.shape}")
        aligned_frame0_root = stand_root[0].astype(np.float32, copy=True)
        aligned_frame0_root[:2] = target_frame0_root[:2]
        if config_bool(os.environ.get("PICK_PLACE_ALIGNED_STAND_USE_TARGET_ROOT_Z", "false")):
            aligned_frame0_root[2] = target_frame0_root[2]
        aligned_motion["root_trans_offset"] = np.repeat(
            aligned_frame0_root[None, :], stand_root.shape[0], axis=0
        ).astype(np.float32)
        aligned_motion["root_rot"] = np.repeat(
            aligned_frame0_rot[None, :], stand_rot.shape[0], axis=0
        ).astype(np.float32)
        source = dict(aligned_motion.get("source", {}) or {})
        source.update(
            {
                "type": "g1_default_stand_aligned_to_generated_motion",
                "bootstrap_motion_file": str(bootstrap_path),
                "target_motion_file": str(target_path),
                "target_frame0_root_trans_offset": target_frame0_root.astype(float).tolist(),
                "target_frame0_root_rot_xyzw": target_frame0_rot.astype(float).tolist(),
                "aligned_frame0_root_trans_offset": aligned_frame0_root.astype(float).tolist(),
                "aligned_frame0_root_rot_xyzw": aligned_frame0_rot.astype(float).tolist(),
                "root_rotation_mode": "target_yaw_only",
                "root_z_mode": (
                    "target_frame0"
                    if config_bool(os.environ.get("PICK_PLACE_ALIGNED_STAND_USE_TARGET_ROOT_Z", "false"))
                    else "bootstrap_default"
                ),
            }
        )
        aligned_motion["source"] = source

        output_path = target_path.with_name(f"{target_path.stem}_aligned_default_stand.pkl")
        joblib.dump(aligned_payload, output_path, compress=3)
        logger.info(
            "Built aligned default stand motion for generated {} motion: {} -> {} "
            "(aligned_root_pos={}, target_root_pos={}, root_yaw={:.4f})",
            label,
            bootstrap_path,
            output_path,
            np.round(aligned_frame0_root, 4).tolist(),
            np.round(target_frame0_root, 4).tolist(),
            target_yaw,
        )
        return output_path

    def _ensure_pick_place_aligned_stand_pre_switch_reference(
        self,
        *,
        target_motion_file: str | Path,
        label: str,
    ) -> bool:
        state = self._pick_place_sequence
        if state is None:
            return False
        target_path = self._resolve_runtime_path(target_motion_file)
        aligned_for = str(target_path)
        existing_aligned_motion_file = str(state.get("stand_pre_switch_aligned_motion_file", "") or "").strip()
        if state.get("stand_pre_switch_aligned_for_motion_file") == aligned_for and existing_aligned_motion_file:
            aligned_motion_path = self._resolve_runtime_path(existing_aligned_motion_file)
            if aligned_motion_path.is_file():
                current_motion_file = str(OmegaConf.select(self.cfg, "robot.motion.motion_file", default="") or "").strip()
                current_motion_path = self._resolve_runtime_path(current_motion_file) if current_motion_file else None
                if current_motion_path is not None and current_motion_path == aligned_motion_path:
                    return True
                logger.info(
                    "Re-arming aligned default stand before generated {} motion switch: active_motion={} aligned_motion={}",
                    label,
                    current_motion_path,
                    aligned_motion_path,
                )
                self.replace_active_motion(aligned_motion_path)
                self._force_stand_reference = True
                if config_bool(state.get("reset_to_motion_start_before_pick_tracking", True)):
                    self._reset_mujoco_to_active_motion_start_for_pick_place(f"aligned {label} stand")
                self._reset_pick_place_stand_pre_switch_stabilization_state()
                return True
        try:
            aligned_motion_path = self._build_pick_place_aligned_default_stand_motion(
                target_motion_file=target_path,
                label=label,
            )
        except Exception as exc:
            logger.warning(
                "Could not build aligned default stand before generated {} motion switch; "
                "falling back to current stand reference: {}",
                label,
                exc,
            )
            state["stand_pre_switch_aligned_for_motion_file"] = aligned_for
            state["stand_pre_switch_aligned_motion_file"] = None
            self._reset_pick_place_stand_pre_switch_stabilization_state()
            return False

        state["stand_pre_switch_aligned_for_motion_file"] = aligned_for
        state["stand_pre_switch_aligned_motion_file"] = str(aligned_motion_path)
        self.replace_active_motion(aligned_motion_path)
        self._force_stand_reference = True
        if config_bool(state.get("reset_to_motion_start_before_pick_tracking", True)):
            self._reset_mujoco_to_active_motion_start_for_pick_place(f"aligned {label} stand")
        self._reset_pick_place_stand_pre_switch_stabilization_state()
        return True

    def _update_pick_place_stand_pre_switch_stabilization(self, *, label: str) -> bool:
        state = self._pick_place_sequence
        if state is None:
            return True
        if not config_bool(state.get("stand_pre_switch_stabilization_enabled", True)):
            state["stand_pre_switch_stabilization_done"] = True
            return True
        if bool(state.get("stand_pre_switch_stabilization_done", False)):
            return True

        self._force_stand_reference = True
        start_timer = state.get("stand_pre_switch_stabilization_start_timer")
        if start_timer is None:
            state["stand_pre_switch_stabilization_start_timer"] = int(self.timer)
            state["stand_pre_switch_stabilization_last_log_timer"] = int(self.timer)
            state["stand_pre_switch_stabilization_stable_steps"] = 0
            start_timer = int(self.timer)
            logger.info(
                "Waiting for default stand stabilization before switching to generated {} motion: "
                "min_steps={}, stable_steps={}, max_steps={}",
                label,
                int(state.get("motion_start_stabilization_min_steps", 0)),
                int(state.get("motion_start_stabilization_required_stable_steps", 1)),
                int(state.get("motion_start_stabilization_max_steps", 1)),
            )
        else:
            try:
                start_timer = int(start_timer)
            except (TypeError, ValueError):
                start_timer = int(self.timer)
                state["stand_pre_switch_stabilization_start_timer"] = start_timer
                state["stand_pre_switch_stabilization_last_log_timer"] = start_timer
                state["stand_pre_switch_stabilization_stable_steps"] = 0

        elapsed_steps = max(0, int(self.timer) - int(start_timer))
        min_steps = int(state.get("motion_start_stabilization_min_steps", 0))
        required_stable_steps = int(state.get("motion_start_stabilization_required_stable_steps", 1))
        max_steps = int(state.get("motion_start_stabilization_max_steps", 1))
        status = self._pick_place_motion_start_stability_status()
        if config_bool(state.get("stand_pre_switch_stabilization_release_on_body_stable", True)):
            release_stable = bool(status["body_upright"]) and bool(status["body_stable"])
        else:
            release_stable = bool(status["release_stable"])
        stable_now = release_stable and elapsed_steps >= min_steps
        if stable_now:
            state["stand_pre_switch_stabilization_stable_steps"] = (
                int(state.get("stand_pre_switch_stabilization_stable_steps", 0)) + 1
            )
        else:
            state["stand_pre_switch_stabilization_stable_steps"] = 0

        stable_count = int(state.get("stand_pre_switch_stabilization_stable_steps", 0))
        if stable_count >= required_stable_steps:
            state["stand_pre_switch_stabilization_done"] = True
            state["stand_pre_switch_stabilization_release_status"] = dict(status)
            logger.info(
                "Default stand stabilization complete before generated {} motion switch after {} "
                "consecutive stable samples.",
                label,
                stable_count,
            )
            return True

        if elapsed_steps >= max_steps:
            timeout_action = str(state.get("motion_start_stabilization_timeout_action", "reset")).lower()
            if timeout_action in {"continue", "start", "play", "track"}:
                state["stand_pre_switch_stabilization_done"] = True
                state["stand_pre_switch_stabilization_release_status"] = dict(status)
                logger.warning(
                    "Default stand stabilization before generated {} motion timed out after {} control steps; "
                    "switching anyway because timeout_action={}.",
                    label,
                    elapsed_steps,
                    timeout_action,
                )
                return True
            self.request_auto_reset(
                "default stand stabilization before generated {} motion timed out after {} control steps "
                "without meeting stable thresholds".format(label, elapsed_steps)
            )
            return False

        log_interval = int(state.get("motion_start_stabilization_log_interval_steps", 50))
        last_log_raw = state.get("stand_pre_switch_stabilization_last_log_timer")
        try:
            last_log = int(last_log_raw)
        except (TypeError, ValueError):
            last_log = int(self.timer)
            state["stand_pre_switch_stabilization_last_log_timer"] = last_log
        if int(self.timer) - last_log >= log_interval:
            state["stand_pre_switch_stabilization_last_log_timer"] = int(self.timer)
            logger.info(
                "Waiting for default stand stabilization before generated {} motion switch: "
                "elapsed={} step, stable_count={}/{}, "
                "body_upright={}, body_stable={}, full_stable={}, height={:.3f}, roll_pitch={:.3f}, "
                "lin_vel={:.3f}, ang_vel={:.3f}, dof_vel={:.3f}, dof_err={:.3f}({}), "
                "wrist_pid_active={}, wrist_pid_alpha={:.2f}",
                label,
                elapsed_steps,
                stable_count,
                required_stable_steps,
                bool(status["body_upright"]),
                bool(status["body_stable"]),
                bool(status["stable"]),
                float(status["root_height"]),
                float(status["max_roll_pitch"]),
                float(status["base_lin_vel"]),
                float(status["base_ang_vel"]),
                float(status["max_dof_vel"]),
                float(status["max_dof_error"]),
                str(status.get("max_dof_error_joint", "")),
                bool(status.get("wrist_pid_active", False)),
                float(status.get("wrist_pid_alpha", 0.0)),
            )
        return False

    def _begin_pick_place_motion_start_stabilization(
        self,
        *,
        stage_name: str,
        next_stage: str,
        label: str,
    ) -> bool:
        state = self._pick_place_sequence
        if state is None or not config_bool(state.get("motion_start_stabilization_enabled", True)):
            return False
        state["stage"] = stage_name
        state["motion_start_stabilization_active"] = True
        state["motion_start_stabilization_next_stage"] = next_stage
        state["motion_start_stabilization_label"] = label
        active_max_steps = int(state.get("motion_start_stabilization_max_steps", 1))
        if (
            label == "place"
            and (
                config_bool(state.get("task10_pedal_drop_ik_enabled", False))
                or config_bool(state.get("task10_drawer_ik_enabled", False))
            )
        ):
            active_max_steps = int(
                state.get(
                    "task10_place_motion_start_stabilization_max_steps",
                    active_max_steps,
                )
            )
        state["motion_start_stabilization_active_max_steps"] = max(
            1, active_max_steps
        )
        state["motion_start_stabilization_start_timer"] = int(self.timer)
        state["motion_start_stabilization_stable_steps"] = 0
        state["motion_start_stabilization_last_log_timer"] = int(self.timer)
        self._force_stand_reference = False
        self._motion_tracking_timer = 0
        self.motion_time = 0.0
        self.ref_motion_phase = 0.0
        self._latest_reference_motion_snapshot = None
        self._pick_place_first_frame_motion = None
        self._reset_motion_advance_state()
        self._invalidate_motion_reference_cache()
        if "ref_motion_phase" in self.history_handler.history.keys():
            self.history_handler.history["ref_motion_phase"] *= 0
        logger.info(
            "Holding generated {} motion frame 0 until the MuJoCo robot stabilizes: "
            "min_steps={}, stable_steps={}, max_steps={}",
            label,
            int(state.get("motion_start_stabilization_min_steps", 0)),
            int(state.get("motion_start_stabilization_required_stable_steps", 1)),
            int(state.get("motion_start_stabilization_active_max_steps", 1)),
        )
        return True

    def _pick_place_motion_start_stability_status(self) -> Dict[str, Any]:
        state = self._pick_place_sequence or {}
        pos = np.asarray(getattr(self, "pos", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
        rpy = np.asarray(getattr(self, "rpy", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
        vel = np.asarray(getattr(self, "vel", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
        omega = np.asarray(getattr(self, "omega", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
        dq = np.asarray(getattr(self, "dq", np.zeros(getattr(self, "num_dofs", 0))), dtype=np.float64).reshape(-1)
        q = np.asarray(getattr(self, "q", np.zeros(getattr(self, "num_dofs", 0))), dtype=np.float64).reshape(-1)

        frame0 = self._get_pick_place_first_frame_motion()
        target_dof = frame0["dof_pos"].detach().cpu().numpy().reshape(-1)
        dof_count = min(q.shape[0], target_dof.shape[0])
        max_dof_error_joint = ""
        if dof_count > 0:
            dof_delta = q[:dof_count] - target_dof[:dof_count]
            dof_delta = (dof_delta + np.pi) % (2.0 * np.pi) - np.pi
            abs_dof_delta = np.abs(dof_delta)
            max_dof_error_index = int(np.argmax(abs_dof_delta))
            max_dof_error = float(abs_dof_delta[max_dof_error_index])
            if 0 <= max_dof_error_index < len(getattr(self, "dof_names", [])):
                max_dof_error_joint = str(self.dof_names[max_dof_error_index])
            else:
                max_dof_error_joint = f"dof_{max_dof_error_index}"
        else:
            max_dof_error = 0.0

        root_height = float(pos[2]) if pos.shape[0] >= 3 else 0.0
        max_roll_pitch = float(np.max(np.abs(rpy[:2]))) if rpy.shape[0] >= 2 else 0.0
        base_lin_vel = float(np.linalg.norm(vel[:3])) if vel.shape[0] >= 3 else 0.0
        base_ang_vel = float(np.linalg.norm(omega[:3])) if omega.shape[0] >= 3 else 0.0
        max_dof_vel = float(np.max(np.abs(dq))) if dq.size > 0 else 0.0

        body_upright = (
            root_height >= float(state.get("motion_start_stabilization_min_height", 0.0))
            and max_roll_pitch <= float(state.get("motion_start_stabilization_max_roll_pitch", float("inf")))
        )
        body_stable = (
            body_upright
            and base_lin_vel <= float(state.get("motion_start_stabilization_max_base_lin_vel", float("inf")))
            and base_ang_vel <= float(state.get("motion_start_stabilization_max_base_ang_vel", float("inf")))
        )
        dof_stable = (
            max_dof_vel <= float(state.get("motion_start_stabilization_max_dof_vel", float("inf")))
            and max_dof_error <= float(state.get("motion_start_stabilization_max_dof_error", float("inf")))
        )
        stable = body_stable and dof_stable
        release_on_body_stable = config_bool(state.get("motion_start_stabilization_release_on_body_stable", True))
        release_stable = bool(stable or (release_on_body_stable and body_upright))
        wrist_pid_alpha = (
            float(self._wrist_reference_pid_alpha())
            if getattr(self, "wrist_reference_pid_enabled", False)
            else 0.0
        )
        return {
            "stable": stable,
            "release_stable": release_stable,
            "body_upright": body_upright,
            "body_stable": body_stable,
            "dof_stable": dof_stable,
            "root_height": root_height,
            "max_roll_pitch": max_roll_pitch,
            "base_lin_vel": base_lin_vel,
            "base_ang_vel": base_ang_vel,
            "max_dof_vel": max_dof_vel,
            "max_dof_error": max_dof_error,
            "max_dof_error_joint": max_dof_error_joint,
            "wrist_pid_active": bool(wrist_pid_alpha > 0.0),
            "wrist_pid_alpha": wrist_pid_alpha,
        }

    def _pick_place_post_grasp_reverse_default_status(self) -> Dict[str, Any]:
        """Measure whether both arms have actually reached the reverse endpoint."""
        arm_names = (
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
        )
        dof_names = list(getattr(self, "dof_names", ()))
        arm_indices = [dof_names.index(name) for name in arm_names if name in dof_names]
        q_value = getattr(self, "q", np.zeros(len(dof_names), dtype=np.float64))
        if torch.is_tensor(q_value):
            q = q_value.detach().cpu().numpy().reshape(-1).astype(np.float64, copy=False)
        else:
            q = np.asarray(q_value, dtype=np.float64).reshape(-1)
        ref = np.asarray(
            getattr(self, "current_ref_joint_pos", np.zeros(len(dof_names))),
            dtype=np.float64,
        ).reshape(-1)
        valid_indices = [
            index for index in arm_indices if index < q.shape[0] and index < ref.shape[0]
        ]
        if not valid_indices:
            return {
                "stable": False,
                "max_arm_error_rad": float("inf"),
                "max_arm_error_joint": "unavailable",
            }
        error = q[valid_indices] - ref[valid_indices]
        error = (error + np.pi) % (2.0 * np.pi) - np.pi
        abs_error = np.abs(error)
        max_local_index = int(np.argmax(abs_error))
        max_dof_index = valid_indices[max_local_index]
        threshold = float(
            (self._pick_place_sequence or {}).get(
                "post_grasp_reverse_settle_max_arm_error_rad", 0.32
            )
        )
        return {
            "stable": bool(float(abs_error[max_local_index]) <= threshold),
            "max_arm_error_rad": float(abs_error[max_local_index]),
            "max_arm_error_joint": str(dof_names[max_dof_index]),
        }

    def _maybe_start_task10_full_sequence_recording(self, state: dict[str, Any]):
        if (
            not config_bool(os.environ.get("TASK10_RECORD_FULL_SEQUENCE_ENABLED", False))
            or config_bool(state.get("task10_full_sequence_recording_started", False))
        ):
            return
        recorder = getattr(self, "start_web_video_recording", None)
        if not callable(recorder):
            return
        repo_root = REPO_ROOT
        output_path = Path(
            os.environ.get(
                "TASK10_FULL_SEQUENCE_RECORDING_OUTPUT_PATH",
                str(
                    repo_root
                    / "scene/visualizations/task10_full_closed_loop_dual_view.mp4"
                ),
            )
        )
        try:
            recording_info = recorder(
                steps=max(
                    1,
                    int(os.environ.get("TASK10_FULL_SEQUENCE_RECORDING_STEPS", "4200")),
                ),
                fps=max(
                    1,
                    int(os.environ.get("TASK10_FULL_SEQUENCE_RECORDING_FPS", "25")),
                ),
                width=max(
                    16,
                    int(os.environ.get("TASK10_FULL_SEQUENCE_RECORDING_WIDTH", "1280")),
                ),
                height=max(
                    16,
                    int(os.environ.get("TASK10_FULL_SEQUENCE_RECORDING_HEIGHT", "720")),
                ),
                suffix="task10_full_closed_loop",
                output_path=output_path,
                stop_on_pick_grasp=False,
                post_grasp_hold_steps=0,
                web_pick_visuals=config_bool(
                    os.environ.get("TASK10_FULL_SEQUENCE_WEB_PICK_VISUALS", True)
                ),
            )
            state["task10_full_sequence_recording_started"] = True
            state["task10_full_sequence_recording_info"] = recording_info
            logger.info(
                "Started Task 10 full-sequence closed-loop recording: {}",
                recording_info,
            )
        except Exception as exc:
            state["task10_full_sequence_recording_error"] = str(exc)
            logger.exception(
                "Could not start Task 10 full-sequence recording: {}",
                exc,
            )

    def _finish_pick_place_motion_start_stabilization(self, next_stage: str, *, timed_out: bool = False):
        state = self._pick_place_sequence
        if state is None:
            return
        label = str(state.get("motion_start_stabilization_label", "generated"))
        stable_count = int(state.get("motion_start_stabilization_stable_steps", 0))
        release_status = state.pop("motion_start_stabilization_release_status", None)
        state["motion_start_stabilization_active"] = False
        state["motion_start_stabilization_next_stage"] = None
        state["motion_start_stabilization_start_timer"] = None
        state["motion_start_stabilization_active_max_steps"] = None
        state["stage"] = next_stage
        self.timer = 0
        self._motion_tracking_timer = 0
        self.motion_time = 0.0
        self.ref_motion_phase = 0.0
        self._reset_motion_advance_state()
        self._invalidate_motion_reference_cache()
        if "ref_motion_phase" in self.history_handler.history.keys():
            self.history_handler.history["ref_motion_phase"] *= 0
        if next_stage == "track_pick_motion":
            self._maybe_start_task10_full_sequence_recording(state)
        if (
            next_stage == "track_place_motion"
            and config_bool(os.environ.get("TASK10_RECORD_PLACE_MOTION_ENABLED", False))
            and not config_bool(state.get("task10_place_recording_started", False))
        ):
            recorder = getattr(self, "start_web_video_recording", None)
            if callable(recorder):
                repo_root = REPO_ROOT
                output_path = Path(
                    os.environ.get(
                        "TASK10_PLACE_RECORDING_OUTPUT_PATH",
                        str(
                            repo_root
                            / "scene/visualizations/task10_closed_loop_phase2_dual_view.mp4"
                        ),
                    )
                )
                try:
                    recording_info = recorder(
                        steps=max(
                            1,
                            int(os.environ.get("TASK10_PLACE_RECORDING_STEPS", "1000")),
                        ),
                        fps=max(
                            1,
                            int(os.environ.get("TASK10_PLACE_RECORDING_FPS", "25")),
                        ),
                        width=max(
                            16,
                            int(os.environ.get("TASK10_PLACE_RECORDING_WIDTH", "1280")),
                        ),
                        height=max(
                            16,
                            int(os.environ.get("TASK10_PLACE_RECORDING_HEIGHT", "480")),
                        ),
                        suffix="task10_closed_loop_phase2",
                        output_path=output_path,
                        stop_on_pick_grasp=False,
                        post_grasp_hold_steps=0,
                        web_pick_visuals=False,
                    )
                    state["task10_place_recording_started"] = True
                    state["task10_place_recording_info"] = recording_info
                    logger.info(
                        "Started Task 10 phase-2-only closed-loop recording: {}",
                        recording_info,
                    )
                except Exception as exc:
                    state["task10_place_recording_error"] = str(exc)
                    logger.exception(
                        "Could not start Task 10 phase-2-only recording: {}",
                        exc,
                    )
        if timed_out:
            logger.warning(
                "Generated {} motion frame-0 stabilization timed out after {} stable samples; "
                "starting motion tracking from frame 0 anyway.",
                label,
                stable_count,
            )
        else:
            if isinstance(release_status, dict) and not bool(release_status.get("stable", True)):
                logger.warning(
                    "Generated {} motion frame-0 stabilization released after {} consecutive body-stable samples "
                    "before full DOF convergence: dof_vel={:.3f}, dof_err={:.3f}({}). "
                    "Starting motion tracking from frame 0.",
                    label,
                    stable_count,
                    float(release_status.get("max_dof_vel", 0.0)),
                    float(release_status.get("max_dof_error", 0.0)),
                    str(release_status.get("max_dof_error_joint", "")),
                )
            else:
                logger.info(
                    "Generated {} motion frame-0 stabilization complete after {} consecutive stable samples. "
                    "Starting motion tracking from frame 0.",
                    label,
                    stable_count,
                )

    def _update_pick_place_motion_start_stabilization(self) -> bool:
        state = self._pick_place_sequence
        if state is None or not self._pick_place_motion_start_stabilization_active():
            return False
        start_timer = state.get("motion_start_stabilization_start_timer")
        if start_timer is None:
            state["motion_start_stabilization_start_timer"] = int(self.timer)
            start_timer = int(self.timer)
        elapsed_steps = max(0, int(self.timer) - int(start_timer))
        min_steps = int(state.get("motion_start_stabilization_min_steps", 0))
        required_stable_steps = int(state.get("motion_start_stabilization_required_stable_steps", 1))
        max_steps = int(
            state.get("motion_start_stabilization_active_max_steps")
            or state.get("motion_start_stabilization_max_steps", 1)
        )
        status = self._pick_place_motion_start_stability_status()
        stable_now = bool(status["release_stable"]) and elapsed_steps >= min_steps
        if stable_now:
            state["motion_start_stabilization_stable_steps"] = (
                int(state.get("motion_start_stabilization_stable_steps", 0)) + 1
            )
        else:
            state["motion_start_stabilization_stable_steps"] = 0

        stable_count = int(state.get("motion_start_stabilization_stable_steps", 0))
        next_stage = str(state.get("motion_start_stabilization_next_stage") or "")
        if next_stage and stable_count >= required_stable_steps:
            state["motion_start_stabilization_release_status"] = dict(status)
            self._finish_pick_place_motion_start_stabilization(next_stage)
            return True
        if elapsed_steps >= max_steps:
            if next_stage:
                timeout_action = str(state.get("motion_start_stabilization_timeout_action", "reset")).lower()
                if timeout_action in {"continue", "start", "play", "track"}:
                    self._finish_pick_place_motion_start_stabilization(next_stage, timed_out=True)
                else:
                    self.request_auto_reset(
                        "generated {} motion frame-0 stabilization timed out after {} control steps "
                        "without meeting stable thresholds".format(
                            state.get("motion_start_stabilization_label", "generated"),
                            elapsed_steps,
                        )
                    )
            return True

        log_interval = int(state.get("motion_start_stabilization_log_interval_steps", 50))
        last_log = int(state.get("motion_start_stabilization_last_log_timer", int(self.timer)))
        if int(self.timer) - last_log >= log_interval:
            state["motion_start_stabilization_last_log_timer"] = int(self.timer)
            logger.info(
                "Waiting for generated {} motion frame-0 stabilization: "
                "elapsed={} step, stable_count={}/{}, "
                    "body_upright={}, body_stable={}, full_stable={}, height={:.3f}, roll_pitch={:.3f}, lin_vel={:.3f}, ang_vel={:.3f}, "
                    "dof_vel={:.3f}, dof_err={:.3f}({}), wrist_pid_active={}, wrist_pid_alpha={:.2f}",
                state.get("motion_start_stabilization_label", "generated"),
                elapsed_steps,
                stable_count,
                required_stable_steps,
                bool(status["body_upright"]),
                bool(status["body_stable"]),
                bool(status["stable"]),
                float(status["root_height"]),
                float(status["max_roll_pitch"]),
                float(status["base_lin_vel"]),
                float(status["base_ang_vel"]),
                float(status["max_dof_vel"]),
                float(status["max_dof_error"]),
                str(status.get("max_dof_error_joint", "")),
                bool(status.get("wrist_pid_active", False)),
                float(status.get("wrist_pid_alpha", 0.0)),
            )
        return False

    def _begin_pick_place_hand_phase(self, target_pos, target_quat_wxyz, duration_steps: int, next_stage: str):
        state = self._pick_place_sequence
        if state is None:
            return
        start_pos, start_quat_wxyz = self._get_pick_place_current_control_pose()
        if start_pos is None:
            return
        state["phase_anchor"] = next_stage
        state["phase_runtime_start"] = int(self._motion_tracking_timer)
        state["phase_duration_steps"] = max(1, int(duration_steps))
        state["phase_start_pos"] = np.asarray(start_pos, dtype=np.float64)
        state["phase_start_quat_wxyz"] = quat_normalize_wxyz(start_quat_wxyz)
        state["phase_target_pos"] = np.asarray(target_pos, dtype=np.float64)
        state["phase_target_quat_wxyz"] = quat_normalize_wxyz(target_quat_wxyz)

    def _clear_pick_place_hand_phase(self):
        state = self._pick_place_sequence
        if state is None:
            return
        state["phase_anchor"] = None
        state["phase_runtime_start"] = None
        state["phase_duration_steps"] = 1
        state["phase_start_pos"] = None
        state["phase_start_quat_wxyz"] = None
        state["phase_target_pos"] = None
        state["phase_target_quat_wxyz"] = None

    def _get_gripper_object_contact_summary(self, object_name: str, gripper_side: str) -> dict[str, Any]:
        return {
            "available": False,
            "object_name": str(object_name),
            "gripper_side": str(gripper_side).strip().lower(),
            "narrow": False,
            "wide": False,
            "both_sides": False,
            "contact_count": 0,
            "details": [],
        }

    def _pick_place_phase_alpha(self) -> float:
        state = self._pick_place_sequence
        if state is None or state["phase_runtime_start"] is None:
            return 0.0
        elapsed = int(self._motion_tracking_timer) - int(state["phase_runtime_start"])
        return clamp01(elapsed / max(1, int(state["phase_duration_steps"])))

    def _keep_generated_motion_hand_reference_for_extra_wrist(self) -> bool:
        # G1 uses a 23-DoF policy motion plus extra wrist/hand control.  During
        # grasp/release we should close fingers only; rewriting the hand ref here
        # creates a second wrist target that fights the generated motion.
        return bool(getattr(self, "_is_g1_hand", False))

    def _pick_place_pre_grasp_align_steps(self, state: dict[str, Any]) -> int:
        # G1's authored terminal segment already contains the arm IK trajectory,
        # while the six wrist joints follow the motion's direct references.  A
        # separate Cartesian settle phase after the motion ends both duplicates
        # that command and delays finger closure while the terminal policy pose
        # can drift.
        if (
            config_bool(state.get("roundtrip_direct_left_pick_enabled", False))
            and state.get("roundtrip_leg") == "return"
            and state.get("gripper_side") == "left"
        ):
            # The direct motion already contains pregrasp -> exact live-pose
            # insertion and its terminal hold. Do not layer a Cartesian phase
            # on top of the generated whole-body reference.
            return 0
        if (
            self._keep_generated_motion_hand_reference_for_extra_wrist()
            and not config_bool(state.get("g1_live_pose_hand_alignment_enabled", False))
        ):
            return 0
        return max(0, int(state.get("pre_grasp_align_steps", 0)))

    def _apply_pick_place_sequence_to_current_refs(
        self,
        ref_body_pos_extend: torch.Tensor,
        ref_body_rot_extend: torch.Tensor,
        ref_body_pos_extend_advance: torch.Tensor,
    ):
        state = self._pick_place_sequence
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance
        phase_stages = {"close_gripper", "open_gripper", "pick_test_lift", "pick_test_lift_hold"}
        if state["stage"] not in phase_stages:
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance
        allow_live_pose_alignment = config_bool(
            state.get("g1_live_pose_hand_alignment_enabled", False)
        ) and state["stage"] == "close_gripper"
        if (
            self._keep_generated_motion_hand_reference_for_extra_wrist()
            and state["stage"] in {"close_gripper", "open_gripper"}
            and not allow_live_pose_alignment
        ):
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance
        if state["phase_start_pos"] is None or state["phase_target_pos"] is None:
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance

        alpha = self._pick_place_phase_alpha()
        target_pos = (1.0 - alpha) * state["phase_start_pos"] + alpha * state["phase_target_pos"]
        target_quat_wxyz = quat_slerp_wxyz(state["phase_start_quat_wxyz"], state["phase_target_quat_wxyz"], alpha)
        rigid_body_index = int(self._pick_place_rigid_body_index)
        target_pos_t = torch.tensor(target_pos, dtype=ref_body_pos_extend.dtype, device=ref_body_pos_extend.device)
        target_quat_xyzw = torch.tensor(
            quat_wxyz_to_xyzw(target_quat_wxyz),
            dtype=ref_body_rot_extend.dtype,
            device=ref_body_rot_extend.device,
        )
        ref_body_pos_extend[0, rigid_body_index] = target_pos_t
        ref_body_pos_extend_advance[0, rigid_body_index] = target_pos_t
        ref_body_rot_extend[0, rigid_body_index] = target_quat_xyzw
        return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance

    def _apply_pick_place_sequence_to_future_refs(
        self,
        future_ref_body_pos_extend: torch.Tensor,
        future_ref_body_pos_extend_advance: torch.Tensor,
        future_global_key_rot: torch.Tensor,
    ):
        state = self._pick_place_sequence
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot
        phase_stages = {"close_gripper", "open_gripper", "pick_test_lift", "pick_test_lift_hold"}
        if state["stage"] not in phase_stages:
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot
        allow_live_pose_alignment = config_bool(
            state.get("g1_live_pose_hand_alignment_enabled", False)
        ) and state["stage"] == "close_gripper"
        if (
            self._keep_generated_motion_hand_reference_for_extra_wrist()
            and state["stage"] in {"close_gripper", "open_gripper"}
            and not allow_live_pose_alignment
        ):
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot
        if state["phase_runtime_start"] is None or state["phase_start_pos"] is None or state["phase_target_pos"] is None:
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot

        rigid_body_index = int(self._pick_place_rigid_body_index)
        future_steps = int(future_ref_body_pos_extend.shape[1])
        for future_step in range(future_steps):
            virtual_timer = int(self._motion_tracking_timer) + (future_step + 1) * int(
                getattr(self, "_reference_override_future_stride_steps", 5)
            )
            alpha = clamp01((virtual_timer - int(state["phase_runtime_start"])) / max(1, int(state["phase_duration_steps"])))
            target_pos = (1.0 - alpha) * state["phase_start_pos"] + alpha * state["phase_target_pos"]
            target_quat_wxyz = quat_slerp_wxyz(state["phase_start_quat_wxyz"], state["phase_target_quat_wxyz"], alpha)
            target_pos_t = torch.tensor(target_pos, dtype=future_ref_body_pos_extend.dtype, device=future_ref_body_pos_extend.device)
            target_quat_xyzw = torch.tensor(
                quat_wxyz_to_xyzw(target_quat_wxyz),
                dtype=future_global_key_rot.dtype,
                device=future_global_key_rot.device,
            )
            future_ref_body_pos_extend[0, future_step, rigid_body_index] = target_pos_t
            future_ref_body_pos_extend_advance[0, future_step, rigid_body_index] = target_pos_t
            future_global_key_rot[0, future_step, rigid_body_index] = target_quat_xyzw
        return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot

    def _set_pick_place_gripper_interp(
        self,
        alpha: float,
        closing: bool,
        *,
        thumb_alpha: float | None = None,
    ):
        if not getattr(self, "extra_control_enabled", False):
            return
        alpha = quintic_reference_alpha(alpha)
        state = self._pick_place_sequence
        if state is None:
            return
        side = str(state["gripper_side"]).lower()
        indices = self._extra_control_gripper_indices(side)
        if indices.size == 0:
            return
        target_q = self.extra_control_target_q.copy()
        if closing:
            joint_alphas = np.full(indices.shape, alpha, dtype=np.float64)
            if thumb_alpha is not None:
                thumb_alpha = quintic_reference_alpha(float(thumb_alpha))
                for local_index, control_index in enumerate(indices):
                    joint_name = str(self.extra_control_dof_names[int(control_index)])
                    if "_hand_thumb_" in joint_name:
                        joint_alphas[local_index] = thumb_alpha
            contact_fraction = clamp01(
                float(state.get("gripper_close_contact_fraction", 1.0))
            )
            if contact_fraction < 1.0 - 1.0e-9:
                contact_progress = np.clip(
                    joint_alphas / max(contact_fraction, 1.0e-9), 0.0, 1.0
                )
                tighten_progress = np.clip(
                    (joint_alphas - contact_fraction)
                    / max(1.0 - contact_fraction, 1.0e-9),
                    0.0,
                    1.0,
                )
                contact_targets = self.extra_control_contact_q[indices]
                interp_to_contact = (
                    (1.0 - contact_progress) * self.extra_control_open_q[indices]
                    + contact_progress * contact_targets
                )
                interp_to_closed = (
                    (1.0 - tighten_progress) * contact_targets
                    + tighten_progress * self.extra_control_closed_q[indices]
                )
                interp = np.where(
                    joint_alphas <= contact_fraction,
                    interp_to_contact,
                    interp_to_closed,
                )
            else:
                interp = (
                    (1.0 - joint_alphas) * self.extra_control_open_q[indices]
                    + joint_alphas * self.extra_control_closed_q[indices]
                )
        else:
            joint_alphas = np.full(indices.shape, alpha, dtype=np.float64)
            if thumb_alpha is not None:
                thumb_alpha = quintic_reference_alpha(float(thumb_alpha))
                for local_index, control_index in enumerate(indices):
                    joint_name = str(self.extra_control_dof_names[int(control_index)])
                    if "_hand_thumb_" in joint_name:
                        joint_alphas[local_index] = thumb_alpha
            interp = (
                (1.0 - joint_alphas) * self.extra_control_closed_q[indices]
                + joint_alphas * self.extra_control_open_q[indices]
            )
        target_q[indices] = interp
        self.extra_control_target_q = self._clip_extra_control_targets(target_q)
        self._sync_extra_wrist_control_targets_to_reference()
        self.extra_control_mode = "target"

    def _set_pick_place_staged_close_target(
        self,
        state: dict[str, Any],
        close_elapsed: int,
    ) -> None:
        close_alpha, thumb_close_alpha = staged_gripper_joint_close_alphas(
            close_elapsed,
            int(state.get("gripper_close_ramp_steps", 1)),
            contact_fraction=float(
                state.get("gripper_close_contact_fraction", 1.0)
            ),
            contact_ramp_steps=int(
                state.get("gripper_close_contact_ramp_steps", 1)
            ),
            contact_hold_steps=int(
                state.get("gripper_close_contact_hold_steps", 0)
            ),
            thumb_preclose_fraction=float(
                state.get("gripper_close_thumb_preclose_fraction", 0.0)
            ),
            thumb_preclose_steps=int(
                state.get("gripper_close_thumb_preclose_steps", 0)
            ),
            thumb_tighten_delay_fraction=float(
                state.get("gripper_close_thumb_tighten_delay_fraction", 0.0)
            ),
        )
        self._set_pick_place_gripper_interp(
            close_alpha,
            closing=True,
            thumb_alpha=thumb_close_alpha,
        )

    def _apply_pick_place_lift_to_current_joint_refs(
        self,
        ref_joint_pos: torch.Tensor,
        ref_joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self._pick_place_sequence
        if not isinstance(state, dict) or state.get("stage") not in {"pick_test_lift", "pick_test_lift_hold"}:
            return ref_joint_pos, ref_joint_vel
        start = state.get("pick_test_lift_start_dof_pos")
        target = state.get("pick_test_lift_target_dof_pos")
        if start is None or target is None:
            return ref_joint_pos, ref_joint_vel
        alpha = self._pick_place_phase_alpha()
        start_t = torch.as_tensor(start, dtype=ref_joint_pos.dtype, device=ref_joint_pos.device)
        target_t = torch.as_tensor(target, dtype=ref_joint_pos.dtype, device=ref_joint_pos.device)
        ref_joint_pos = ref_joint_pos.clone()
        ref_joint_vel = ref_joint_vel.clone()
        ref_joint_pos[0] = (1.0 - alpha) * start_t + alpha * target_t
        if state.get("stage") == "pick_test_lift" and alpha < 1.0:
            duration_s = max(float(getattr(self, "dt", 0.02)), float(state["phase_duration_steps"]) * float(self.dt))
            ref_joint_vel[0] = (target_t - start_t) / duration_s
        else:
            ref_joint_vel[0] = 0.0
        return ref_joint_pos, ref_joint_vel

    def _apply_pick_place_lift_to_future_joint_refs(
        self,
        future_ref_joint_pos: torch.Tensor,
        future_ref_joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self._pick_place_sequence
        if not isinstance(state, dict) or state.get("stage") not in {"pick_test_lift", "pick_test_lift_hold"}:
            return future_ref_joint_pos, future_ref_joint_vel
        start = state.get("pick_test_lift_start_dof_pos")
        target = state.get("pick_test_lift_target_dof_pos")
        if start is None or target is None or state.get("phase_runtime_start") is None:
            return future_ref_joint_pos, future_ref_joint_vel
        start_t = torch.as_tensor(start, dtype=future_ref_joint_pos.dtype, device=future_ref_joint_pos.device)
        target_t = torch.as_tensor(target, dtype=future_ref_joint_pos.dtype, device=future_ref_joint_pos.device)
        future_ref_joint_pos = future_ref_joint_pos.clone()
        future_ref_joint_vel = future_ref_joint_vel.clone()
        duration_steps = max(1, int(state["phase_duration_steps"]))
        duration_s = max(float(getattr(self, "dt", 0.02)), duration_steps * float(self.dt))
        stride = int(getattr(self, "_reference_override_future_stride_steps", 5))
        for future_step in range(int(future_ref_joint_pos.shape[1])):
            virtual_timer = int(self._motion_tracking_timer) + (future_step + 1) * stride
            alpha = clamp01((virtual_timer - int(state["phase_runtime_start"])) / duration_steps)
            future_ref_joint_pos[0, future_step] = (1.0 - alpha) * start_t + alpha * target_t
            if state.get("stage") == "pick_test_lift" and alpha < 1.0:
                future_ref_joint_vel[0, future_step] = (target_t - start_t) / duration_s
            else:
                future_ref_joint_vel[0, future_step] = 0.0
        return future_ref_joint_pos, future_ref_joint_vel

    def _task10_drawer_reference_frame(
        self,
        state: dict[str, Any],
        *,
        summary_key: str,
    ) -> float:
        summary = state.get(summary_key)
        if not isinstance(summary, dict):
            return 0.0
        total_frames = max(1, int(summary.get("total_frames", 1)))
        return clamp01(float(getattr(self, "ref_motion_phase", 0.0))) * float(
            total_frames - 1
        )

    def _update_pick_place_gripper_targets(self) -> bool:
        state = self._pick_place_sequence
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return False

        stage = state["stage"]
        if config_bool(state.get("task10_drawer_ik_enabled", False)):
            if stage == "track_place_motion":
                summary = state.get("task10_drawer_ik_summary")
                if isinstance(summary, dict):
                    if summary.get("left_hand_mode") == "open_index_finger_flick":
                        self._set_named_gripper_targets("open", "closed")
                        return True
                    frame = self._task10_drawer_reference_frame(
                        state, summary_key="task10_drawer_ik_summary"
                    )
                    left_close_frame = float(
                        summary.get("left_gripper_close_frame", float("inf"))
                    )
                    self._set_named_gripper_targets(
                        "closed" if frame >= left_close_frame else "open",
                        "closed",
                    )
                    return True
            if stage == "track_post_drawer_reverse":
                summary = state.get("post_drawer_reverse_summary")
                if isinstance(summary, dict):
                    if summary.get("left_hand_mode") == "open_index_finger_flick":
                        state["task10_drawer_left_gripper_released"] = True
                        self._set_named_gripper_targets("open", "open")
                        frame = self._task10_drawer_reference_frame(
                            state, summary_key="post_drawer_reverse_summary"
                        )
                        if frame >= float(
                            summary.get("left_index_retract_frame", float("inf"))
                        ) and frame < float(
                            summary.get("left_index_restore_frame", float("inf"))
                        ):
                            self._set_task10_left_index_retracted(
                                float(
                                    summary.get(
                                        "left_index_retract_fraction", 0.65
                                    )
                                )
                            )
                        return True
                    frame = self._task10_drawer_reference_frame(
                        state, summary_key="post_drawer_reverse_summary"
                    )
                    left_release_frame = float(
                        summary.get("left_gripper_release_frame", float("inf"))
                    )
                    left_closed = frame < left_release_frame
                    if not left_closed:
                        state["task10_drawer_left_gripper_released"] = True
                    self._set_named_gripper_targets(
                        "closed" if left_closed else "open",
                        "open",
                    )
                    return True
        if stage == "track_pick_motion" and state.get(
            "gripper_terminal_preclose_started", False
        ):
            close_start_step = state.get("gripper_close_start_step")
            close_elapsed = (
                0
                if close_start_step is None
                else max(
                    0,
                    int(self._motion_tracking_timer) - int(close_start_step),
                )
            )
            self._set_pick_place_staged_close_target(state, close_elapsed)
            return True
        if stage == "close_gripper":
            side = str(state["gripper_side"]).lower()
            if state.get("gripper_close_latched", False):
                close_start_step = state.get("gripper_close_start_step")
                close_elapsed = (
                    0
                    if close_start_step is None
                    else max(
                        0,
                        int(self._motion_tracking_timer) - int(close_start_step),
                    )
                )
                self._set_pick_place_staged_close_target(state, close_elapsed)
            else:
                if side == "left":
                    self._set_named_gripper_targets("open", "open")
                else:
                    self._set_named_gripper_targets("open", "open")
            return True
        if stage in {
            "pick_test_lift",
            "pick_test_lift_hold",
            "pick_test_done",
            "warmup_to_place",
            "stabilize_place_motion",
            "track_place_motion",
        } and state["has_object"]:
            side = str(state["gripper_side"]).lower()
            if side == "left":
                self._set_named_gripper_targets("closed", "open")
            else:
                self._set_named_gripper_targets("open", "closed")
            if stage in {"pick_test_lift", "pick_test_lift_hold"}:
                indices = self._extra_control_gripper_indices(side)
                squeeze = float(state.get("pick_test_gripper_squeeze_fraction", 0.0))
                if indices.size > 0 and squeeze > 0.0:
                    target_q = self.extra_control_target_q.copy()
                    target_q[indices] = self.extra_control_closed_q[indices] + squeeze * (
                        self.extra_control_closed_q[indices] - self.extra_control_open_q[indices]
                    )
                    self.extra_control_target_q = self._clip_extra_control_targets(target_q)
                    self._sync_extra_wrist_control_targets_to_reference()
            return True
        if stage == "track_post_grasp_continuation":
            phase = clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
            release_phase = float(
                state.get("post_grasp_continuation_release_phase", 1.0)
            )
            release_ramp_phase = float(
                state.get("post_grasp_continuation_release_ramp_phase", 0.0)
            )
            if phase < release_phase:
                left_fist_close_phase = float(
                    state.get(
                        "post_grasp_continuation_left_fist_close_phase", 1.0
                    )
                )
                left_fist_open_phase = float(
                    state.get(
                        "post_grasp_continuation_left_fist_open_phase", 1.0
                    )
                )
                left_fist_closed = (
                    left_fist_close_phase
                    <= phase
                    < left_fist_open_phase
                )
                self._set_named_gripper_targets(
                    "closed" if left_fist_closed else "open",
                    "closed",
                )
            else:
                release_alpha = (
                    1.0
                    if release_ramp_phase <= 0.0
                    else clamp01((phase - release_phase) / release_ramp_phase)
                )
                self._set_pick_place_gripper_interp(
                    release_alpha,
                    closing=False,
                )
            return True
        if stage == "open_gripper":
            alpha = self._pick_place_phase_alpha()
            thumb_lead_fraction = (
                float(
                    os.environ.get(
                        "ROUNDTRIP_RELEASE_THUMB_LEAD_FRACTION", "0.0"
                    )
                )
                if config_bool(state.get("roundtrip_enabled", False))
                else 0.0
            )
            thumb_lead_fraction = float(
                np.clip(thumb_lead_fraction, 0.0, 0.90)
            )
            if thumb_lead_fraction > 0.0:
                active_fraction = max(1.0e-6, 1.0 - thumb_lead_fraction)
                finger_alpha = clamp01(
                    (alpha - thumb_lead_fraction) / active_fraction
                )
                thumb_alpha = clamp01(alpha / active_fraction)
                self._set_pick_place_gripper_interp(
                    finger_alpha,
                    closing=False,
                    thumb_alpha=thumb_alpha,
                )
            else:
                self._set_pick_place_gripper_interp(alpha, closing=False)
            return True
        return False
