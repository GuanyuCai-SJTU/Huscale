"""GripperSchedule behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class GripperScheduleMixin:
    def _resolve_gripper_reference_override_entry(self, reference_override_name: str, keypoint_name: str):
        if reference_override_name:
            return self.reference_override_entries_by_name.get(reference_override_name)
        for entry in self.reference_override_entries:
            if entry["keypoint_name"] == keypoint_name:
                return entry
        return None

    def _initialize_post_motion_hand_sequence(self):
        seq_cfg = OmegaConf.select(self.cfg, "deploy.post_motion_hand_sequence", default=None)
        self._post_motion_hand_sequence_cfg = seq_cfg
        self._post_motion_hand_sequence_enabled = bool(
            self.is_motion_tracking
            and seq_cfg is not None
            and seq_cfg.get("enabled", False)
        )
        self._post_motion_hand_sequence = None
        self._post_motion_hand_stage = "idle"
        self._post_motion_hand_stage_logged = None
        self._post_motion_hand_close_latched = False
        self._post_motion_hand_finished = False
        self._post_motion_hand_frozen_active = False

        if not self._post_motion_hand_sequence_enabled:
            return

        keypoint_name = str(seq_cfg.get("keypoint_name", "right_hand")).strip()
        rigid_body_index = self.rigid_body_name_to_extend_index.get(keypoint_name)
        if rigid_body_index is None:
            logger.warning(
                f"Post-motion hand sequence keypoint '{keypoint_name}' is not in rigid_body_names_extend; disabling."
            )
            self._post_motion_hand_sequence_enabled = False
            return

        self._post_motion_hand_keypoint_name = keypoint_name
        self._post_motion_hand_rigid_body_index = rigid_body_index
        self._post_motion_hand_stage = "approach"
        self._post_motion_hand_stage_logged = None
        self._post_motion_hand_close_latched = False
        self._post_motion_hand_finished = False
        self._post_motion_hand_frozen_active = False

    def _reset_post_motion_hand_sequence(self):
        if not getattr(self, "_post_motion_hand_sequence_enabled", False):
            self._post_motion_hand_sequence = None
            self._post_motion_hand_stage = "idle"
            self._post_motion_hand_stage_logged = None
            self._post_motion_hand_close_latched = False
            self._post_motion_hand_finished = False
            self._post_motion_hand_frozen_active = False
            return
        self._post_motion_hand_sequence = None
        self._post_motion_hand_stage = "approach"
        self._post_motion_hand_stage_logged = None
        self._post_motion_hand_close_latched = False
        self._post_motion_hand_finished = False
        self._post_motion_hand_frozen_active = False

    def _capture_post_motion_hand_anchor(self):
        if not getattr(self, "_post_motion_hand_sequence_enabled", False):
            return
        if self._post_motion_hand_sequence is not None:
            return
        if not hasattr(self, "ref_motion"):
            return

        target = None
        if hasattr(self, "get_reference_override_target"):
            target = self.get_reference_override_target(
                {
                    "target_object_name": str(
                        self._post_motion_hand_sequence_cfg.get("target_object_name", "")
                    ).strip(),
                    "gripper_side": str(
                        self._post_motion_hand_sequence_cfg.get("gripper_side", "right")
                    ).strip(),
                    "use_live_object_pose": bool(
                        self._post_motion_hand_sequence_cfg.get("use_live_object_pose", True)
                    ),
                }
            )
        if target is None:
            return

        start_pos = self.ref_motion[0, self._post_motion_hand_rigid_body_index].detach().cpu().numpy().astype(np.float64)
        if hasattr(self, "rigid_body_rot_extend"):
            start_quat_xyzw = self.rigid_body_rot_extend[0, self._post_motion_hand_rigid_body_index].detach().cpu().numpy()
            start_quat_wxyz = quat_normalize_wxyz(quat_xyzw_to_wxyz(start_quat_xyzw))
        else:
            start_quat_wxyz = [1.0, 0.0, 0.0, 0.0]
        if hasattr(self, "ref_body_rot_extend"):
            start_ref_quat_xyzw = self.ref_body_rot_extend[0, self._post_motion_hand_rigid_body_index].detach().cpu().numpy()
            start_quat_wxyz = quat_normalize_wxyz(quat_xyzw_to_wxyz(start_ref_quat_xyzw))

        close_timeout_steps = max(1, int(self._post_motion_hand_sequence_cfg.get("close_timeout_steps", 180)))
        grasp_pos = resolve_target_world_position(target, position_source="grasp", point_role="ee")
        if grasp_pos is None:
            grasp_pos = np.asarray(
                target.get("grasp_ee_world_position", target["grasp_world_position"]),
                dtype=np.float64,
            )
        grasp_quat_wxyz = quat_normalize_wxyz(target.get("grasp_world_quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]))

        grasp_steps = max(1, int(self._post_motion_hand_sequence_cfg.get("grasp_steps", 500)))
        lift_steps = max(1, int(self._post_motion_hand_sequence_cfg.get("lift_steps", 120)))
        lift_height = float(self._post_motion_hand_sequence_cfg.get("lift_height_m", 0.10))

        lift_pos = grasp_pos.copy()
        lift_pos[2] += lift_height

        object_quat_wxyz = quat_normalize_wxyz(target.get("object_world_quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]))
        object_pos = np.asarray(target.get("object_world_position", grasp_pos.tolist()), dtype=np.float64)
        local_approach = grasp_pos.copy()
        approach_ee = resolve_target_world_position(target, position_source="approach", point_role="ee")
        if approach_ee is not None:
            local_approach = np.asarray(approach_ee, dtype=np.float64)
        grasp_center_pos = resolve_target_world_position(target, position_source="grasp", point_role="center")
        if grasp_center_pos is None:
            grasp_center_pos = np.asarray(target.get("grasp_world_position", grasp_pos.tolist()), dtype=np.float64)
        approach_center_pos = resolve_target_world_position(target, position_source="approach", point_role="center")

        self._post_motion_hand_sequence = {
            "keypoint_name": self._post_motion_hand_keypoint_name,
            "rigid_body_index": self._post_motion_hand_rigid_body_index,
            "gripper_side": str(self._post_motion_hand_sequence_cfg.get("gripper_side", "right")).strip().lower(),
            "current_site_name": str(self._post_motion_hand_sequence_cfg.get("current_site_name", "right_gripper_ee")).strip(),
            "start_pos": start_pos,
            "start_quat_wxyz": start_quat_wxyz,
            "approach_pos": np.asarray(local_approach, dtype=np.float64),
            "approach_quat_wxyz": grasp_quat_wxyz,
            "grasp_pos": grasp_pos,
            "grasp_center_pos": np.asarray(grasp_center_pos, dtype=np.float64),
            "grasp_quat_wxyz": grasp_quat_wxyz,
            "lift_pos": lift_pos,
            "lift_quat_wxyz": grasp_quat_wxyz,
            "approach_center_world_position": None if approach_center_pos is None else np.asarray(approach_center_pos, dtype=np.float64),
            "grasp_steps": grasp_steps,
            "lift_steps": lift_steps,
            "close_timeout_steps": close_timeout_steps,
            "close_error_threshold_m": max(
                0.0,
                float(self._post_motion_hand_sequence_cfg.get("close_error_threshold_m", 0.02)),
            ),
            "target_position_local_offset": np.asarray(
                self._post_motion_hand_sequence_cfg.get("target_position_local_offset", [0.0, 0.0, 0.0]),
                dtype=np.float64,
            ),
            "target_position_offset_quaternion_source": str(
                self._post_motion_hand_sequence_cfg.get("target_position_offset_quaternion_source", "target")
            ),
            "object_world_position": object_pos,
            "object_world_quaternion_wxyz": object_quat_wxyz,
            "approach_world_position": None if local_approach is None else local_approach,
            "walk_end_phase": float(self._post_motion_hand_sequence_cfg.get("walk_end_phase", 0.0)),
            "grasp_start_timer": None,
            "close_start_timer": None,
            "lift_start_timer": None,
        }
        logger.info(
            "Post-motion hand sequence armed: "
            f"keypoint={self._post_motion_hand_keypoint_name}, "
            f"grasp_steps={grasp_steps}, lift_steps={lift_steps}, "
            f"close_timeout_steps={close_timeout_steps}"
        )

    def _current_post_motion_hand_stage_label(self) -> Optional[str]:
        pick_place_label = self._current_pick_place_stage_label()
        if pick_place_label:
            return pick_place_label
        if not getattr(self, "_post_motion_hand_sequence_enabled", False):
            return None
        mapping = {
            "approach": "APPROACH",
            "grasp": "GRASP",
            "close": "CLOSE",
            "lift": "LIFT",
            "done": "LIFT",
        }
        return mapping.get(getattr(self, "_post_motion_hand_stage", "idle"))

    def _log_post_motion_hand_stage(self, stage_name: str):
        if self._post_motion_hand_stage_logged == stage_name:
            return
        logger.info(f"Post-motion hand stage -> {stage_name}")
        self._post_motion_hand_stage_logged = stage_name

    def _resolve_post_motion_hand_grasp_target(self):
        sequence = self._post_motion_hand_sequence
        if sequence is None:
            return None, None

        grasp_pos = np.asarray(sequence["grasp_pos"], dtype=np.float64).copy()
        grasp_quat_wxyz = quat_normalize_wxyz(sequence["grasp_quat_wxyz"])
        local_offset = np.asarray(sequence["target_position_local_offset"], dtype=np.float64)
        if np.linalg.norm(local_offset) > 1e-12:
            offset_quat = rotation_source_quaternion(
                grasp_quat_wxyz,
                sequence["target_position_offset_quaternion_source"],
            )
            grasp_pos = grasp_pos + np.asarray(rotate_vector_wxyz(offset_quat, local_offset), dtype=np.float64)
        return grasp_pos, grasp_quat_wxyz

    def _resolve_post_motion_hand_approach_target(self, grasp_pos, grasp_quat_wxyz):
        sequence = self._post_motion_hand_sequence
        if sequence is None:
            return None, None

        if sequence.get("approach_world_position") is not None:
            approach_pos = np.asarray(sequence["approach_world_position"], dtype=np.float64).copy()
        else:
            approach_pos = np.asarray(grasp_pos, dtype=np.float64).copy()
        return approach_pos, quat_normalize_wxyz(grasp_quat_wxyz)

    def _update_post_motion_hand_sequence(self):
        if not getattr(self, "_post_motion_hand_sequence_enabled", False):
            return
        if self._post_motion_hand_finished:
            self._post_motion_hand_stage = "done"
            return

        walk_end_phase = float(self._post_motion_hand_sequence_cfg.get("walk_end_phase", 0.0))
        phase = float(getattr(self, "ref_motion_phase", 0.0))
        if phase < walk_end_phase - 1e-9:
            self._post_motion_hand_stage = "approach"
            self._log_post_motion_hand_stage("approach")
            return

        self._capture_post_motion_hand_anchor()
        sequence = self._post_motion_hand_sequence
        if sequence is None:
            return

        grasp_pos, grasp_quat_wxyz = self._resolve_post_motion_hand_grasp_target()
        if grasp_pos is None or grasp_quat_wxyz is None:
            return
        sequence["grasp_pos"] = np.asarray(grasp_pos, dtype=np.float64)
        sequence["grasp_quat_wxyz"] = quat_normalize_wxyz(grasp_quat_wxyz)
        approach_pos, approach_quat_wxyz = self._resolve_post_motion_hand_approach_target(
            sequence["grasp_pos"],
            sequence["grasp_quat_wxyz"],
        )
        if approach_pos is None or approach_quat_wxyz is None:
            return
        if sequence["grasp_start_timer"] is None:
            sequence["approach_pos"] = np.asarray(sequence["start_pos"], dtype=np.float64)
            sequence["approach_quat_wxyz"] = quat_normalize_wxyz(sequence["start_quat_wxyz"])
        else:
            sequence["approach_pos"] = np.asarray(approach_pos, dtype=np.float64)
            sequence["approach_quat_wxyz"] = quat_normalize_wxyz(approach_quat_wxyz)
        sequence["lift_pos"] = sequence["grasp_pos"].copy()
        sequence["lift_pos"][2] += float(self._post_motion_hand_sequence_cfg.get("lift_height_m", 0.10))
        sequence["lift_quat_wxyz"] = sequence["grasp_quat_wxyz"]

        if not self._post_motion_hand_close_latched:
            if sequence["grasp_start_timer"] is None:
                sequence["grasp_start_timer"] = int(self._motion_tracking_timer)
                sequence["close_start_timer"] = None
                self._post_motion_hand_stage = "grasp"
                self._log_post_motion_hand_stage("grasp")

            grasp_elapsed = int(self._motion_tracking_timer) - int(sequence["grasp_start_timer"])
            if grasp_elapsed < int(sequence["grasp_steps"]):
                self._post_motion_hand_stage = "grasp"
                return

            if sequence["close_start_timer"] is None:
                sequence["close_start_timer"] = int(self._motion_tracking_timer)
                self._post_motion_hand_stage = "close"
                self._log_post_motion_hand_stage("close")

            current_pos = None
            current_site_name = str(sequence.get("current_site_name", "")).strip()
            if current_site_name and hasattr(self, "get_site_world_position"):
                current_pos = self.get_site_world_position(current_site_name)
            if current_pos is None and hasattr(self, "rigid_body_pos_extend"):
                current_pos = torch.as_tensor(
                    self.rigid_body_pos_extend[0, sequence["rigid_body_index"]],
                    dtype=torch.float32,
                )
            if current_pos is None:
                return
            current_compare_pos = current_pos
            if current_site_name in {"right_gripper_ee", "left_gripper_ee"}:
                gripper_side = "left" if current_site_name.startswith("left_") else "right"
                current_compare_pos = torch.as_tensor(
                    gripper_ee_pose_to_gripper_center_pose_wxyz(
                        current_pos.detach().cpu().numpy(),
                        sequence["grasp_quat_wxyz"],
                        hand=gripper_side,
                        reference_profile="g1" if getattr(self, "_is_g1_hand", False) else "adam",
                    ),
                    dtype=current_pos.dtype,
                    device=current_pos.device,
                )
                target_pos = torch.as_tensor(
                    resolve_target_world_position(
                        {
                            "grasp_center_world_position": sequence.get("grasp_center_pos"),
                            "grasp_world_position": sequence.get("grasp_center_pos"),
                        },
                        position_source="grasp",
                        point_role="center",
                    ),
                    dtype=current_pos.dtype,
                    device=current_pos.device,
                )
            else:
                target_pos = torch.as_tensor(sequence["grasp_pos"], dtype=current_pos.dtype, device=current_pos.device)
            error_m = float(torch.linalg.vector_norm(current_compare_pos - target_pos).item())
            self._post_motion_hand_stage = "close"
            close_elapsed = int(self._motion_tracking_timer) - int(sequence["close_start_timer"])
            if error_m <= float(sequence["close_error_threshold_m"]):
                self._post_motion_hand_close_latched = True
                sequence["lift_start_timer"] = int(self._motion_tracking_timer)
                self._post_motion_hand_stage = "lift"
                self._log_post_motion_hand_stage("lift")
            elif close_elapsed >= int(sequence["close_timeout_steps"]):
                self._post_motion_hand_close_latched = True
                sequence["lift_start_timer"] = int(self._motion_tracking_timer)
                self._post_motion_hand_stage = "lift"
                logger.warning(
                    "Post-motion hand sequence timed out waiting for close threshold; "
                    f"forcing lift with error={error_m:.4f}m"
                )
                self._log_post_motion_hand_stage("lift")
            return

        lift_elapsed = int(self._motion_tracking_timer) - int(sequence["lift_start_timer"])
        if lift_elapsed < int(sequence["lift_steps"]):
            self._post_motion_hand_stage = "lift"
            return

        self._post_motion_hand_stage = "done"
        self._post_motion_hand_finished = True
        self._log_post_motion_hand_stage("done")

    def _apply_post_motion_hand_sequence_to_current_refs(
        self,
        ref_body_pos_extend: torch.Tensor,
        ref_body_rot_extend: torch.Tensor,
        ref_body_pos_extend_advance: torch.Tensor,
    ):
        if not getattr(self, "_post_motion_hand_sequence_enabled", False):
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance
        if self._keep_generated_motion_hand_reference_for_extra_wrist():
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance
        sequence = self._post_motion_hand_sequence
        if sequence is None or self._post_motion_hand_stage == "approach":
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance

        stage = self._post_motion_hand_stage
        if stage in {"grasp", "close"}:
            start_timer = int(sequence["grasp_start_timer"]) if sequence["grasp_start_timer"] is not None else int(self._motion_tracking_timer)
            steps = max(1, int(sequence["grasp_steps"]))
            alpha = clamp01((int(self._motion_tracking_timer) - start_timer) / steps)
            target_pos = (1.0 - alpha) * sequence["approach_pos"] + alpha * sequence["grasp_pos"]
            target_quat_wxyz = quat_slerp_wxyz(sequence["approach_quat_wxyz"], sequence["grasp_quat_wxyz"], alpha)
        else:
            lift_start = int(sequence["lift_start_timer"]) if sequence["lift_start_timer"] is not None else int(self._motion_tracking_timer)
            steps = max(1, int(sequence["lift_steps"]))
            alpha = 1.0 if stage == "done" else clamp01((int(self._motion_tracking_timer) - lift_start) / steps)
            target_pos = (1.0 - alpha) * sequence["grasp_pos"] + alpha * sequence["lift_pos"]
            target_quat_wxyz = quat_slerp_wxyz(sequence["grasp_quat_wxyz"], sequence["lift_quat_wxyz"], alpha)

        rigid_body_index = int(sequence["rigid_body_index"])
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

    def _apply_post_motion_hand_sequence_to_future_refs(
        self,
        future_ref_body_pos_extend: torch.Tensor,
        future_ref_body_pos_extend_advance: torch.Tensor,
        future_global_key_rot: torch.Tensor,
    ):
        if not getattr(self, "_post_motion_hand_sequence_enabled", False):
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot
        if self._keep_generated_motion_hand_reference_for_extra_wrist():
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot
        sequence = self._post_motion_hand_sequence
        if sequence is None or self._post_motion_hand_stage == "approach":
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot

        rigid_body_index = int(sequence["rigid_body_index"])
        future_steps = int(future_ref_body_pos_extend.shape[1])
        for future_step in range(future_steps):
            virtual_timer = int(self._motion_tracking_timer) + (future_step + 1) * int(
                getattr(self, "_reference_override_future_stride_steps", 5)
            )
            if self._post_motion_hand_stage in {"grasp", "close"}:
                start_timer = int(sequence["grasp_start_timer"]) if sequence["grasp_start_timer"] is not None else int(self._motion_tracking_timer)
                steps = max(1, int(sequence["grasp_steps"]))
                alpha = clamp01((virtual_timer - start_timer) / steps)
                target_pos = (1.0 - alpha) * sequence["approach_pos"] + alpha * sequence["grasp_pos"]
                target_quat_wxyz = quat_slerp_wxyz(sequence["approach_quat_wxyz"], sequence["grasp_quat_wxyz"], alpha)
            else:
                lift_start = int(sequence["lift_start_timer"]) if sequence["lift_start_timer"] is not None else int(self._motion_tracking_timer)
                steps = max(1, int(sequence["lift_steps"]))
                alpha = 1.0 if self._post_motion_hand_stage == "done" else clamp01((virtual_timer - lift_start) / steps)
                target_pos = (1.0 - alpha) * sequence["grasp_pos"] + alpha * sequence["lift_pos"]
                target_quat_wxyz = quat_slerp_wxyz(sequence["grasp_quat_wxyz"], sequence["lift_quat_wxyz"], alpha)

            target_pos_t = torch.tensor(
                target_pos,
                dtype=future_ref_body_pos_extend.dtype,
                device=future_ref_body_pos_extend.device,
            )
            target_quat_xyzw = torch.tensor(
                quat_wxyz_to_xyzw(target_quat_wxyz),
                dtype=future_global_key_rot.dtype,
                device=future_global_key_rot.device,
            )
            future_ref_body_pos_extend[0, future_step, rigid_body_index] = target_pos_t
            future_ref_body_pos_extend_advance[0, future_step, rigid_body_index] = target_pos_t
            future_global_key_rot[0, future_step, rigid_body_index] = target_quat_xyzw
        return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot

    def _initialize_gripper_state_machine(self):
        self.gripper_state_machine_entries = []
        self._gripper_state_machine_default_states = ("open", "open")
        self._gripper_state_machine_last_command = None

        if not getattr(self, "extra_control_enabled", False):
            return

        state_machine_cfg = OmegaConf.select(self.cfg, "deploy.gripper_state_machine", default=None)
        if state_machine_cfg is None or not state_machine_cfg.get("enabled", False):
            return

        self._gripper_state_machine_default_states = (
            str(state_machine_cfg.get("default_left_state", "open")),
            str(state_machine_cfg.get("default_right_state", "open")),
        )

        for entry_index, entry_cfg in enumerate(state_machine_cfg.get("entries", [])):
            if not bool(entry_cfg.get("enabled", True)):
                continue

            keypoint_name = str(entry_cfg.get("keypoint_name", "") or "").strip()
            if not keypoint_name:
                continue

            rigid_body_index = self.rigid_body_name_to_extend_index.get(keypoint_name)
            if rigid_body_index is None:
                logger.warning(
                    f"Gripper state machine keypoint '{keypoint_name}' is not in rigid_body_names_extend; skipping."
                )
                continue

            gripper_side = str(entry_cfg.get("gripper_side", "right") or "right").strip().lower()
            if gripper_side not in {"left", "right"}:
                logger.warning(
                    f"Unsupported gripper side '{gripper_side}' for keypoint '{keypoint_name}'; skipping."
                )
                continue

            reference_override_name = str(entry_cfg.get("reference_override_name", "") or "").strip()
            reference_entry = self._resolve_gripper_reference_override_entry(reference_override_name, keypoint_name)
            if reference_entry is None:
                logger.warning(
                    f"Gripper state machine entry for keypoint '{keypoint_name}' could not find a matching "
                    "reference override entry; skipping."
                )
                continue

            active_phase_start = self._parse_optional_phase_config_value(
                entry_cfg.get("active_phase_start", None),
                reference_entry["active_phase_start"],
            )
            active_phase_end = self._parse_optional_phase_config_value(
                entry_cfg.get("active_phase_end", None),
                reference_entry["active_phase_end"],
            )
            active_phase_end = max(active_phase_start, active_phase_end)
            release_phase = self._parse_optional_phase_config_value(
                entry_cfg.get("release_phase", None),
                1.0,
            )
            release_phase = max(active_phase_end, release_phase)

            entry_name = str(entry_cfg.get("name", "") or "").strip() or f"{gripper_side}_{keypoint_name}#{entry_index}"
            entry = {
                "name": entry_name,
                "keypoint_name": keypoint_name,
                "rigid_body_index": rigid_body_index,
                "gripper_side": gripper_side,
                "reference_override_name": reference_entry["name"],
                "reference_override_entry": reference_entry,
                "current_site_name": str(entry_cfg.get("current_site_name", "") or "").strip(),
                "target_position_source": entry_cfg.get("target_position_source", None),
                "target_position_local_offset": entry_cfg.get("target_position_local_offset", None),
                "target_position_offset_quaternion_source": entry_cfg.get("target_position_offset_quaternion_source", None),
                "close_error_threshold_m": max(0.0, float(entry_cfg.get("close_error_threshold_m", 0.02))),
                "active_phase_start": active_phase_start,
                "active_phase_end": active_phase_end,
                "release_phase": release_phase,
                "open_state": str(entry_cfg.get("open_state", "open")),
                "closed_state": str(entry_cfg.get("closed_state", "closed")),
                "latched_closed": False,
                "released": False,
                "last_error_m": None,
                "best_error_m": None,
            }
            self.gripper_state_machine_entries.append(entry)

        if self.gripper_state_machine_entries:
            logger.info(
                "Gripper state machine enabled for entries: "
                + ", ".join(
                    f"{entry['name']}->{entry['gripper_side']}:{entry['reference_override_name']}"
                    for entry in self.gripper_state_machine_entries
                )
            )

    def _reset_gripper_state_machine(self):
        self._gripper_state_machine_last_command = None
        for entry in getattr(self, "gripper_state_machine_entries", []):
            entry["latched_closed"] = False
            entry["released"] = False
            entry["last_error_m"] = None
            entry["best_error_m"] = None

    def _resolve_gripper_state_machine_target(self, entry):
        reference_entry = entry.get("reference_override_entry")
        if reference_entry is None:
            return None

        target_entry = dict(reference_entry)
        target_position_source = entry.get("target_position_source", None)
        if target_position_source is not None:
            target_entry["position_source"] = str(target_position_source)

        target_position_local_offset = entry.get("target_position_local_offset", None)
        if target_position_local_offset is not None:
            target_entry["position_local_offset"] = [float(v) for v in target_position_local_offset]

        target_position_offset_quaternion_source = entry.get("target_position_offset_quaternion_source", None)
        if target_position_offset_quaternion_source is not None:
            target_entry["position_offset_quaternion_source"] = str(target_position_offset_quaternion_source)

        override_pose = self._resolve_reference_override_pose(target_entry)
        if override_pose is None:
            return None
        target_pos, _ = override_pose
        return target_pos

    def _get_gripper_state_machine_current_position(self, entry, target_pos: torch.Tensor):
        current_site_name = str(entry.get("current_site_name", "") or "").strip()
        if current_site_name and hasattr(self, "get_site_world_position"):
            site_position = self.get_site_world_position(current_site_name)
            if site_position is not None:
                return site_position.to(dtype=target_pos.dtype, device=target_pos.device)

        if hasattr(self, "rigid_body_pos_extend"):
            return torch.as_tensor(
                self.rigid_body_pos_extend[0, entry["rigid_body_index"]],
                dtype=target_pos.dtype,
                device=target_pos.device,
            )
        return None

    def _update_gripper_state_machine(self) -> bool:
        if not getattr(self, "extra_control_enabled", False):
            return False
        if not getattr(self, "gripper_state_machine_entries", None):
            return False
        if not hasattr(self, "rigid_body_pos_extend"):
            return False

        phase = clamp01(float(getattr(self, "ref_motion_phase", 0.0)))
        left_state, right_state = self._gripper_state_machine_default_states
        left_closed = str(left_state).lower() in {"close", "closed"}
        right_closed = str(right_state).lower() in {"close", "closed"}

        for entry in self.gripper_state_machine_entries:
            desired_state = entry["open_state"]

            if not entry["released"] and entry["latched_closed"] and phase >= entry["release_phase"]:
                entry["latched_closed"] = False
                entry["released"] = True
                logger.info(
                    "Gripper state machine release: "
                    f"entry={entry['name']}, phase={phase:.4f}, release_phase={entry['release_phase']:.4f}"
                )

            if not entry["latched_closed"] and not entry["released"]:
                within_phase_window = entry["active_phase_start"] <= phase <= entry["active_phase_end"]
                if phase >= entry["release_phase"]:
                    entry["released"] = True
                elif within_phase_window:
                    target_pos = self._resolve_gripper_state_machine_target(entry)
                    if target_pos is not None:
                        current_pos = self._get_gripper_state_machine_current_position(entry, target_pos)
                        if current_pos is None:
                            continue
                        error_m = float(torch.linalg.vector_norm(current_pos - target_pos).item())
                        entry["last_error_m"] = error_m
                        best_error_m = entry.get("best_error_m")
                        if best_error_m is None or error_m + 1e-6 < float(best_error_m):
                            entry["best_error_m"] = error_m
                            if best_error_m is None or error_m <= 0.05 or (float(best_error_m) - error_m) >= 0.01:
                                logger.info(
                                    "Gripper state machine tracking: "
                                    f"entry={entry['name']}, phase={phase:.4f}, error={error_m:.4f}m, "
                                    f"threshold={entry['close_error_threshold_m']:.4f}m"
                                )
                        if error_m <= entry["close_error_threshold_m"]:
                            entry["latched_closed"] = True
                            logger.info(
                                "Gripper state machine close: "
                                f"entry={entry['name']}, phase={phase:.4f}, "
                                f"error={error_m:.4f}m, threshold={entry['close_error_threshold_m']:.4f}m"
                            )

            if entry["latched_closed"] and not entry["released"]:
                desired_state = entry["closed_state"]

            desired_state_normalized = str(desired_state).lower()
            if entry["gripper_side"] == "left":
                if desired_state_normalized in {"close", "closed"}:
                    left_state = desired_state
                    left_closed = True
                elif not left_closed:
                    left_state = desired_state
            else:
                if desired_state_normalized in {"close", "closed"}:
                    right_state = desired_state
                    right_closed = True
                elif not right_closed:
                    right_state = desired_state

        command = (str(left_state).lower(), str(right_state).lower())
        if self._gripper_state_machine_last_command != command:
            logger.info(
                "Gripper state machine command: "
                f"phase={phase:.4f}, left={command[0]}, right={command[1]}"
            )
            self._gripper_state_machine_last_command = command
        self._set_named_gripper_targets(left_state, right_state)
        return True

    def _update_gripper_control_targets(self):
        controller = getattr(self, "_groot_spatial_vla_controller", None)
        if controller is not None and bool(
            getattr(controller, "direct_hand_joint_control", False)
        ):
            # Spatial VLA owns all fourteen hand-joint targets. Running a
            # legacy binary gripper schedule first would briefly rewrite the
            # target/mode on every 50 Hz tick before the direct trajectory is
            # applied, which is especially visible on the thumb axes.
            return
        if self._update_pick_place_gripper_targets():
            return
        if self._update_post_motion_hand_gripper_targets():
            return
        if self._update_gripper_state_machine():
            return
        self._apply_gripper_schedule()

    def _update_post_motion_hand_gripper_targets(self) -> bool:
        if not getattr(self, "_post_motion_hand_sequence_enabled", False):
            return False
        if not getattr(self, "extra_control_enabled", False):
            return False
        if self._post_motion_hand_stage in {"idle", "approach", "grasp"}:
            return False

        gripper_side = "right"
        if self._post_motion_hand_sequence is not None:
            gripper_side = str(self._post_motion_hand_sequence.get("gripper_side", "right")).lower()

        left_state = "open"
        right_state = "open"
        if self._post_motion_hand_stage in {"close", "lift", "done"}:
            if gripper_side == "left":
                left_state = "closed"
            else:
                right_state = "closed"

        command = (left_state, right_state)
        if self._gripper_state_machine_last_command != command:
            logger.info(
                "Post-motion hand gripper command: "
                f"stage={self._post_motion_hand_stage}, left={left_state}, right={right_state}"
            )
            self._gripper_state_machine_last_command = command
        self._set_named_gripper_targets(left_state, right_state)
        return True

    def _maybe_apply_task18_lever_compensation(self, phase: float) -> None:
        """Apply Task18's single frozen-time Cartesian lever correction."""
        if str(os.environ.get("G1_PHASE_KEYPOINT_PLAN_FILE", "")).strip() or config_bool(
            os.environ.get("G1_INTERACTIVE_BINDING_COMPENSATION_ONLY", False)
        ):
            # Task-specific reference surgery has no authority in an
            # interactive-plan rollout. A lever phase must export an explicit
            # object-relative binding for the shared runtime instead.
            return
        enabled = config_bool(
            os.environ.get("TASK18_LEVER_COMPENSATION_ENABLED", False)
        )
        if not enabled or bool(
            getattr(self, "_task18_lever_compensation_attempted", False)
        ):
            return
        trigger_phase = float(
            os.environ.get("TASK18_LEVER_COMPENSATION_PHASE", "1.0")
        )
        if float(phase) < trigger_phase:
            return

        # One attempt only. A planning/IK failure is a hard task failure rather
        # than permission to peck repeatedly at the passive lever.
        self._task18_lever_compensation_attempted = True
        site_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SITE,
            "task18_left_fist_contact_site",
        )
        if site_id < 0:
            raise ValueError(
                "Task18 runtime compensation requires "
                "task18_left_fist_contact_site"
            )
        live_fist_position = np.asarray(
            self.data.site_xpos[site_id], dtype=np.float64
        ).copy()
        source_motion = Path(str(self.cfg.robot.motion.motion_file)).resolve()
        output_dir = Path(
            os.environ.get(
                "TASK18_LEVER_COMPENSATION_OUTPUT_DIR",
                str(REPO_ROOT / "logs" / "task18_runtime_compensation"),
            )
        ).expanduser().resolve()
        output_path = output_dir / "task18_lever_runtime_compensated.pkl"
        maximum_compensation_m = float(
            os.environ.get("TASK18_LEVER_COMPENSATION_MAX_M", "0.080")
        )

        repo_root_text = str(REPO_ROOT)
        if repo_root_text not in sys.path:
            sys.path.insert(0, repo_root_text)
        from scripts.refine_g1_task18_door_contact_reference import (
            refine_runtime_lever_suffix,
        )

        simulation_time_before = float(self.data.time)
        timeline_before = (
            int(getattr(self, "_motion_tracking_timer", 0)),
            int(getattr(self, "timer", 0)),
            float(getattr(self, "motion_time", 0.0)),
            float(getattr(self, "ref_motion_phase", 0.0)),
        )
        wall_start = time.perf_counter()
        record = refine_runtime_lever_suffix(
            source_path=source_motion,
            scene_path=Path(str(getattr(self, "_loaded_xml_path", ""))),
            output_path=output_path,
            live_fist_position_world_m=live_fist_position,
            maximum_compensation_m=maximum_compensation_m,
        )
        self.replace_active_motion_preserving_timeline(output_path)
        simulation_time_after = float(self.data.time)
        timeline_after = (
            int(getattr(self, "_motion_tracking_timer", 0)),
            int(getattr(self, "timer", 0)),
            float(getattr(self, "motion_time", 0.0)),
            float(getattr(self, "ref_motion_phase", 0.0)),
        )
        if (
            abs(simulation_time_after - simulation_time_before) > 1.0e-12
            or timeline_after != timeline_before
        ):
            raise RuntimeError(
                "Task18 lever planning advanced the active simulation/reference "
                f"timeline: sim_dt={simulation_time_after - simulation_time_before:.12f}, "
                f"before={timeline_before}, after={timeline_after}"
            )
        record["simulation_time_before_s"] = simulation_time_before
        record["simulation_time_after_s"] = simulation_time_after
        record["wall_planning_time_s"] = float(time.perf_counter() - wall_start)
        self._task18_lever_compensation_record = record
        logger.info(
            "Task18 one-shot lever compensation ready in {:.3f}s wall time "
            "with MuJoCo dt={:.9f}s: raw={} applied={}",
            record["wall_planning_time_s"],
            simulation_time_after - simulation_time_before,
            record["raw_current_reference_compensation_world_m"],
            record["applied_compensation_world_m"],
        )

    def _apply_gripper_schedule(self):
        if not getattr(self, "extra_control_enabled", False):
            return
        schedule_cfg = OmegaConf.select(self.cfg, "deploy.gripper_schedule", default=None)
        if schedule_cfg is None or not schedule_cfg.get("enabled", False):
            return
        phase = float(getattr(self, "ref_motion_phase", 0.0))
        self._maybe_apply_task18_lever_compensation(phase)
        close_phase = float(schedule_cfg.get("close_phase", 0.88))
        left_close_phase = float(
            schedule_cfg.get("left_close_phase", close_phase)
        )
        right_close_phase = float(
            schedule_cfg.get("right_close_phase", close_phase)
        )
        preclose_phase_value = schedule_cfg.get("preclose_phase", None)
        preclose_phase = (
            None
            if preclose_phase_value is None
            else float(preclose_phase_value)
        )
        preclose_release_phase_value = schedule_cfg.get(
            "preclose_release_phase", None
        )
        preclose_release_phase = (
            None
            if preclose_release_phase_value is None
            else float(preclose_release_phase_value)
        )
        preclose_side = str(schedule_cfg.get("preclose_side", "both")).strip().lower()
        if preclose_side not in {"left", "right", "both"}:
            raise ValueError(
                f"Unsupported gripper preclose_side={preclose_side!r}"
            )
        release_phase_value = schedule_cfg.get("release_phase", None)
        release_phase = (
            None if release_phase_value is None else float(release_phase_value)
        )
        if release_phase is not None and phase >= release_phase:
            left_state = str(schedule_cfg.get("left_after_release", "open"))
            right_state = str(schedule_cfg.get("right_after_release", "open"))
        else:
            left_state = str(
                schedule_cfg.get(
                    "left_after" if phase >= left_close_phase else "left_before",
                    "open",
                )
            )
            right_state = str(
                schedule_cfg.get(
                    "right_after" if phase >= right_close_phase else "right_before",
                    "closed" if phase >= right_close_phase else "open",
                )
            )
        scheduled_state = (left_state.lower(), right_state.lower())
        previous_state = getattr(self, "_gripper_schedule_last_state", None)
        if previous_state != scheduled_state:
            logger.info(
                "Gripper schedule switch: "
                f"phase={phase:.4f}, close_phase={close_phase:.4f}, "
                f"left_close_phase={left_close_phase:.4f}, "
                f"right_close_phase={right_close_phase:.4f}, "
                f"preclose_release_phase={preclose_release_phase}, "
                f"release_phase={release_phase}, "
                f"left={scheduled_state[0]}, right={scheduled_state[1]}"
            )
            self._gripper_schedule_last_state = scheduled_state
        selected_preclose_close_phase = (
            left_close_phase
            if preclose_side == "left"
            else right_close_phase
            if preclose_side == "right"
            else min(left_close_phase, right_close_phase)
        )
        preclose_end_phase = selected_preclose_close_phase
        if preclose_release_phase is not None:
            preclose_end_phase = min(
                preclose_end_phase,
                preclose_release_phase,
            )
        preclose_active = bool(
            preclose_phase is not None
            and phase >= preclose_phase
            and phase < preclose_end_phase
        )
        previous_preclose_active = getattr(
            self, "_gripper_schedule_preclose_active", False
        )
        if preclose_active and not previous_preclose_active:
            logger.info(
                "Gripper schedule preshape: "
                f"phase={phase:.4f}, preclose_phase={preclose_phase:.4f}, "
                f"release_phase={preclose_release_phase}, side={preclose_side}, "
                f"ramp_phase={float(schedule_cfg.get('preclose_ramp_phase', 0.0)):.4f}, "
                f"proximal_fraction={float(schedule_cfg.get('preclose_proximal_fraction', schedule_cfg.get('preclose_fraction', 0.0))):.3f}, "
                f"distal_fraction={float(schedule_cfg.get('preclose_distal_fraction', schedule_cfg.get('preclose_fraction', 0.0))):.3f}, "
                f"thumb_fraction={float(schedule_cfg.get('preclose_thumb_fraction', 0.0)):.3f}"
            )
        self._gripper_schedule_preclose_active = preclose_active

        constraint_enabled = config_bool(
            schedule_cfg.get("grasp_constraint_enabled", False)
        )
        object_name = str(
            schedule_cfg.get("grasp_constraint_object_name", "")
        ).strip()
        constraint_side = str(
            schedule_cfg.get("grasp_constraint_side", "right")
        ).strip().lower()
        closed_values = {"close", "closed"}
        side_index = 0 if constraint_side == "left" else 1
        is_closed = scheduled_state[side_index] in closed_values
        constraint_active = bool(
            getattr(self, "_gripper_schedule_constraint_active", False)
        )
        if constraint_enabled and object_name and is_closed and not constraint_active:
            current_site_name = str(
                schedule_cfg.get("grasp_constraint_current_site", "")
            ).strip()
            target_site_name = str(
                schedule_cfg.get("grasp_constraint_target_site", "")
            ).strip()
            max_error_m = max(
                0.0,
                float(schedule_cfg.get("grasp_constraint_max_error_m", 0.04)),
            )
            grasp_error_m = None
            get_site = getattr(self, "get_site_world_position", None)
            if current_site_name and target_site_name and callable(get_site):
                current_position = get_site(current_site_name)
                target_position = get_site(target_site_name)
                if current_position is not None and target_position is not None:
                    grasp_error_m = float(
                        torch.linalg.vector_norm(
                            torch.as_tensor(current_position)
                            - torch.as_tensor(target_position)
                        ).item()
                    )
            within_gate = (
                not current_site_name
                and not target_site_name
                or grasp_error_m is not None and grasp_error_m <= max_error_m
            )
            if within_gate:
                activate = getattr(
                    self, "activate_pick_place_grasp_constraint", None
                )
                if callable(activate):
                    result = activate(object_name, constraint_side)
                    self._gripper_schedule_constraint_active = bool(
                        isinstance(result, dict) and result.get("active", False)
                    )
                    if self._gripper_schedule_constraint_active:
                        logger.info(
                            "Gripper schedule grasp gate accepted: "
                            f"object={object_name}, side={constraint_side}, "
                            f"error_m={grasp_error_m}, threshold_m={max_error_m:.4f}"
                        )
            elif not getattr(
                self, "_gripper_schedule_constraint_rejection_logged", False
            ):
                logger.warning(
                    "Gripper schedule grasp gate rejected constraint activation: "
                    f"object={object_name}, side={constraint_side}, "
                    f"current_site={current_site_name}, target_site={target_site_name}, "
                    f"error_m={grasp_error_m}, threshold_m={max_error_m:.4f}"
                )
                self._gripper_schedule_constraint_rejection_logged = True
        elif constraint_active and not is_closed:
            deactivate = getattr(
                self, "deactivate_pick_place_grasp_constraint", None
            )
            if callable(deactivate):
                result = deactivate(object_name, constraint_side)
                if result is None:
                    logger.warning(
                        "Gripper schedule could not deactivate grasp constraint: "
                        f"object={object_name}, side={constraint_side}"
                    )
            self._gripper_schedule_constraint_active = False
            self._gripper_schedule_constraint_rejection_logged = False
        self._set_named_gripper_targets(left_state, right_state)
        preclose_fraction = float(schedule_cfg.get("preclose_fraction", 0.0))
        preclose_thumb_fraction = float(
            schedule_cfg.get("preclose_thumb_fraction", 0.0)
        )
        preclose_proximal_fraction = float(
            schedule_cfg.get("preclose_proximal_fraction", preclose_fraction)
        )
        preclose_distal_fraction = float(
            schedule_cfg.get("preclose_distal_fraction", preclose_fraction)
        )
        preclose_thumb_joint_fractions = {
            index: schedule_cfg.get(f"preclose_thumb_{index}_fraction", None)
            for index in (0, 1, 2)
        }
        thumb_joint_close_fractions = {
            index: schedule_cfg.get(f"thumb_{index}_close_fraction", None)
            for index in (0, 1, 2)
        }
        preclose_left_end_phase = left_close_phase
        preclose_right_end_phase = right_close_phase
        if preclose_release_phase is not None:
            preclose_left_end_phase = min(
                preclose_left_end_phase,
                preclose_release_phase,
            )
            preclose_right_end_phase = min(
                preclose_right_end_phase,
                preclose_release_phase,
            )
        self._apply_named_gripper_preclose(
            phase=phase,
            preclose_phase=preclose_phase,
            left_close_phase=preclose_left_end_phase,
            right_close_phase=preclose_right_end_phase,
            active_side=preclose_side,
            ramp_phase=float(schedule_cfg.get("preclose_ramp_phase", 0.0)),
            fraction=preclose_fraction,
            thumb_fraction=preclose_thumb_fraction,
            proximal_fraction=preclose_proximal_fraction,
            distal_fraction=preclose_distal_fraction,
            thumb_preclose_phase=schedule_cfg.get(
                "preclose_thumb_phase", preclose_phase
            ),
            thumb_ramp_phase=schedule_cfg.get(
                "preclose_thumb_ramp_phase",
                schedule_cfg.get("preclose_ramp_phase", 0.0),
            ),
            thumb_0_fraction=preclose_thumb_joint_fractions[0],
            thumb_1_fraction=preclose_thumb_joint_fractions[1],
            thumb_2_fraction=preclose_thumb_joint_fractions[2],
        )
        preclose_carries_into_main_close = bool(
            preclose_release_phase is None
            or preclose_release_phase >= selected_preclose_close_phase
        )
        main_close_start_fraction = (
            preclose_fraction if preclose_carries_into_main_close else 0.0
        )
        main_close_proximal_start_fraction = (
            preclose_proximal_fraction
            if preclose_carries_into_main_close
            else 0.0
        )
        main_close_distal_start_fraction = (
            preclose_distal_fraction
            if preclose_carries_into_main_close
            else 0.0
        )
        main_close_thumb_start_fraction = (
            preclose_thumb_fraction
            if preclose_carries_into_main_close
            else 0.0
        )
        self._apply_named_gripper_close_ramp(
            left_state,
            right_state,
            phase=phase,
            left_close_phase=left_close_phase,
            right_close_phase=right_close_phase,
            ramp_phase=float(schedule_cfg.get("close_ramp_phase", 0.0)),
            close_fraction=float(schedule_cfg.get("close_fraction", 1.0)),
            thumb_close_fraction=float(
                schedule_cfg.get("thumb_close_fraction", 1.0)
            ),
            thumb_close_delay_fraction=float(
                schedule_cfg.get("thumb_close_delay_fraction", 0.0)
            ),
            start_fraction=main_close_start_fraction,
            proximal_start_fraction=main_close_proximal_start_fraction,
            distal_start_fraction=main_close_distal_start_fraction,
            thumb_start_fraction=main_close_thumb_start_fraction,
            left_close_fraction=float(
                schedule_cfg.get(
                    "left_close_fraction", schedule_cfg.get("close_fraction", 1.0)
                )
            ),
            right_close_fraction=float(
                schedule_cfg.get(
                    "right_close_fraction", schedule_cfg.get("close_fraction", 1.0)
                )
            ),
            left_proximal_close_fraction=float(
                schedule_cfg.get(
                    "left_proximal_close_fraction",
                    schedule_cfg.get("left_close_fraction", 1.0),
                )
            ),
            right_proximal_close_fraction=float(
                schedule_cfg.get(
                    "right_proximal_close_fraction",
                    schedule_cfg.get("right_close_fraction", 1.0),
                )
            ),
            left_distal_close_fraction=float(
                schedule_cfg.get(
                    "left_distal_close_fraction",
                    schedule_cfg.get("left_close_fraction", 1.0),
                )
            ),
            right_distal_close_fraction=float(
                schedule_cfg.get(
                    "right_distal_close_fraction",
                    schedule_cfg.get("right_close_fraction", 1.0),
                )
            ),
            left_thumb_close_fraction=float(
                schedule_cfg.get(
                    "left_thumb_close_fraction",
                    schedule_cfg.get("thumb_close_fraction", 1.0),
                )
            ),
            right_thumb_close_fraction=float(
                schedule_cfg.get(
                    "right_thumb_close_fraction",
                    schedule_cfg.get("thumb_close_fraction", 1.0),
                )
            ),
            thumb_0_close_fraction=thumb_joint_close_fractions[0],
            thumb_1_close_fraction=thumb_joint_close_fractions[1],
            thumb_2_close_fraction=thumb_joint_close_fractions[2],
            thumb_0_start_fraction=(
                preclose_thumb_joint_fractions[0]
                if preclose_carries_into_main_close
                else 0.0
            ),
            thumb_1_start_fraction=(
                preclose_thumb_joint_fractions[1]
                if preclose_carries_into_main_close
                else 0.0
            ),
            thumb_2_start_fraction=(
                preclose_thumb_joint_fractions[2]
                if preclose_carries_into_main_close
                else 0.0
            ),
        )
        self._apply_named_gripper_release_ramp(
            phase=phase,
            release_phase=release_phase,
            ramp_phase=float(schedule_cfg.get("release_ramp_phase", 0.0)),
        )
        tighten_phase_raw = schedule_cfg.get("tighten_phase", None)
        tighten_phase = (
            None
            if tighten_phase_raw is None
            or str(tighten_phase_raw).strip().lower() in {"", "none", "null"}
            else float(tighten_phase_raw)
        )
        if tighten_phase is not None and phase >= tighten_phase:
            self._apply_named_gripper_close_ramp(
                left_state,
                right_state,
                phase=phase,
                left_close_phase=tighten_phase,
                right_close_phase=tighten_phase,
                ramp_phase=float(schedule_cfg.get("tighten_ramp_phase", 0.0)),
                close_fraction=float(schedule_cfg.get("close_fraction", 1.0)),
                left_close_fraction=float(
                    schedule_cfg.get(
                        "left_tighten_fraction",
                        schedule_cfg.get("left_close_fraction", 1.0),
                    )
                ),
                right_close_fraction=float(
                    schedule_cfg.get(
                        "right_tighten_fraction",
                        schedule_cfg.get("right_close_fraction", 1.0),
                    )
                ),
                thumb_close_fraction=float(
                    schedule_cfg.get("thumb_close_fraction", 1.0)
                ),
                left_thumb_close_fraction=float(
                    schedule_cfg.get(
                        "left_thumb_close_fraction",
                        schedule_cfg.get("thumb_close_fraction", 1.0),
                    )
                ),
                right_thumb_close_fraction=float(
                    schedule_cfg.get(
                        "right_thumb_close_fraction",
                        schedule_cfg.get("thumb_close_fraction", 1.0),
                    )
                ),
                thumb_close_delay_fraction=0.0,
                start_fraction=float(
                    schedule_cfg.get("tighten_start_fraction", 1.0)
                ),
                thumb_start_fraction=float(
                    schedule_cfg.get("preclose_thumb_fraction", 0.0)
                ),
            )
        self._update_gripper_schedule_completion(schedule_cfg, phase)

    def _update_gripper_schedule_completion(
        self,
        schedule_cfg: Any,
        phase: float,
    ) -> None:
        completion_cfg = schedule_cfg.get("completion", None)
        if (
            completion_cfg is None
            or not config_bool(completion_cfg.get("enabled", False))
            or getattr(self, "_gripper_schedule_completion_finished", False)
        ):
            return
        completion_mode = str(
            completion_cfg.get("mode", "table_place")
        ).strip().lower()
        if completion_mode == "door":
            self._update_door_gripper_schedule_completion(
                completion_cfg=completion_cfg,
                phase=phase,
            )
            return
        get_body_state = getattr(self, "get_body_world_state", None)
        get_site = getattr(self, "get_site_world_position", None)
        get_equality_count = getattr(self, "get_model_equality_count", None)
        if not callable(get_body_state) or not callable(get_site):
            return

        def finger_gap_alignment_snapshot(side: str) -> dict[str, Any] | None:
            finger_geometry: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            proximal_origins: dict[str, np.ndarray] = {}
            for finger in ("index", "middle"):
                proximal_state = get_body_state(
                    f"{side}_hand_{finger}_0_link"
                )
                distal_state = get_body_state(
                    f"{side}_hand_{finger}_1_link"
                )
                if not isinstance(proximal_state, dict) or not isinstance(
                    distal_state, dict
                ):
                    return None
                proximal_position = np.asarray(
                    proximal_state.get("position"), dtype=np.float64
                )
                distal_position = np.asarray(
                    distal_state.get("position"), dtype=np.float64
                )
                distal_quaternion = np.asarray(
                    distal_state.get("quaternion_wxyz"), dtype=np.float64
                )
                if (
                    proximal_position.shape != (3,)
                    or distal_position.shape != (3,)
                    or distal_quaternion.shape != (4,)
                    or not np.isfinite(proximal_position).all()
                    or not np.isfinite(distal_position).all()
                    or not np.isfinite(distal_quaternion).all()
                ):
                    return None
                distal_rotation = sRot.from_quat(
                    np.asarray(
                        quat_normalize_wxyz(distal_quaternion), dtype=np.float64
                    )[[1, 2, 3, 0]]
                )
                fingertip = distal_position + distal_rotation.apply(
                    np.asarray([0.0656, 0.0, 0.0], dtype=np.float64)
                )
                direction = fingertip - proximal_position
                direction_norm = float(np.linalg.norm(direction))
                if direction_norm <= 1e-9:
                    return None
                finger_geometry[finger] = (
                    direction / direction_norm,
                    fingertip,
                )
                proximal_origins[finger] = proximal_position
            insertion_axis = (
                finger_geometry["index"][0]
                + finger_geometry["middle"][0]
            )
            insertion_axis /= max(float(np.linalg.norm(insertion_axis)), 1e-12)
            spread_axis = (
                proximal_origins["index"] - proximal_origins["middle"]
            )
            spread_axis /= max(float(np.linalg.norm(spread_axis)), 1e-12)
            # Task17's simplified centre handle is a horizontal capsule along
            # world Y.  Both open hands descend along -Z and their mirrored
            # index/middle spread axes run along the bar.  Keep the diagnostic
            # signed per side so a correct mirrored grasp reports near zero
            # instead of the stale 90-degree front-wall values.
            target_normal = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
            handle_bar_axis = np.asarray(
                [0.0, -1.0 if side == "left" else 1.0, 0.0],
                dtype=np.float64,
            )

            def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
                return float(
                    np.degrees(
                        np.arccos(
                            np.clip(float(np.dot(first, second)), -1.0, 1.0)
                        )
                    )
                )

            return {
                "insertion_axis_world": insertion_axis.tolist(),
                "target_gap_normal_world": target_normal.tolist(),
                "gap_normal_error_deg": angle_deg(insertion_axis, target_normal),
                "finger_spread_axis_world": spread_axis.tolist(),
                "handle_bar_axis_world": handle_bar_axis.tolist(),
                "finger_spread_error_deg": angle_deg(
                    spread_axis, handle_bar_axis
                ),
                "index_fingertip_world": finger_geometry["index"][1].tolist(),
                "middle_fingertip_world": finger_geometry["middle"][1].tolist(),
            }

        object_body_name = str(completion_cfg.get("object_body_name", "")).strip()
        table_site_name = str(completion_cfg.get("table_center_site", "")).strip()
        body_state = get_body_state(object_body_name)
        table_position_raw = get_site(table_site_name)
        if not isinstance(body_state, dict) or table_position_raw is None:
            return

        position = np.asarray(body_state.get("position"), dtype=np.float64)
        quaternion = np.asarray(body_state.get("quaternion_wxyz"), dtype=np.float64)
        linear_velocity = np.asarray(
            body_state.get("linear_velocity", [np.inf, np.inf, np.inf]),
            dtype=np.float64,
        )
        angular_velocity = np.asarray(
            body_state.get("angular_velocity", [np.inf, np.inf, np.inf]),
            dtype=np.float64,
        )
        table_position = np.asarray(
            torch.as_tensor(table_position_raw).detach().cpu(), dtype=np.float64
        )
        if not all(
            value.shape == shape and np.isfinite(value).all()
            for value, shape in (
                (position, (3,)),
                (quaternion, (4,)),
                (linear_velocity, (3,)),
                (angular_velocity, (3,)),
                (table_position, (3,)),
            )
        ):
            return

        close_phase = float(schedule_cfg.get("close_phase", 0.88))
        grasp_errors: dict[str, float] = {}
        grasp_states: dict[str, dict[str, Any]] = {}
        if phase >= close_phase:
            if not isinstance(
                getattr(
                    self,
                    "_gripper_schedule_completion_close_alignment",
                    None,
                ),
                dict,
            ):
                close_alignment: dict[str, Any] = {
                    side: finger_gap_alignment_snapshot(side)
                    for side in ("left", "right")
                }
                close_alignment["phase"] = float(phase)
                for side in ("left", "right"):
                    hand_site_name = str(
                        completion_cfg.get(f"{side}_hand_site", "")
                    ).strip()
                    handle_site_name = str(
                        completion_cfg.get(f"{side}_handle_site", "")
                    ).strip()
                    hand_position_raw = get_site(hand_site_name)
                    handle_position_raw = get_site(handle_site_name)
                    if hand_position_raw is None or handle_position_raw is None:
                        continue
                    hand_position = np.asarray(
                        torch.as_tensor(hand_position_raw).detach().cpu(),
                        dtype=np.float64,
                    )
                    handle_position = np.asarray(
                        torch.as_tensor(handle_position_raw).detach().cpu(),
                        dtype=np.float64,
                    )
                    if hand_position.shape != (3,) or handle_position.shape != (3,):
                        continue
                    side_alignment = close_alignment.get(side)
                    if not isinstance(side_alignment, dict):
                        side_alignment = {}
                        close_alignment[side] = side_alignment
                    side_alignment.update(
                        {
                            "hand_position": hand_position.tolist(),
                            "handle_position": handle_position.tolist(),
                            "hand_minus_handle": (
                                hand_position - handle_position
                            ).tolist(),
                        }
                    )
                wrist_names = [
                    f"{side}_wrist_{axis}_joint"
                    for side in ("left", "right")
                    for axis in ("roll", "pitch", "yaw")
                ]
                get_joint_positions = getattr(
                    self, "get_named_joint_positions", None
                )
                if callable(get_joint_positions):
                    close_alignment["wrist_joint_positions"] = (
                        get_joint_positions(wrist_names)
                    )
                    arm_names = [
                        f"{side}_{joint}_joint"
                        for side in ("left", "right")
                        for joint in (
                            "shoulder_pitch",
                            "shoulder_roll",
                            "shoulder_yaw",
                            "elbow",
                        )
                    ]
                    close_alignment["arm_joint_positions"] = get_joint_positions(
                        arm_names
                    )
                    for side in ("left", "right"):
                        side_alignment = close_alignment.get(side)
                        if isinstance(side_alignment, dict):
                            side_alignment["finger_joint_positions"] = (
                                get_joint_positions(
                                    [
                                        f"{side}_hand_thumb_0_joint",
                                        f"{side}_hand_thumb_1_joint",
                                        f"{side}_hand_thumb_2_joint",
                                        f"{side}_hand_middle_0_joint",
                                        f"{side}_hand_middle_1_joint",
                                        f"{side}_hand_index_0_joint",
                                        f"{side}_hand_index_1_joint",
                                    ]
                                )
                            )
                    pid_names = list(
                        getattr(self, "pick_place_joint_pid_joint_names", [])
                    )
                    pid_ref = np.asarray(
                        getattr(
                            self,
                            "pick_place_joint_pid_ref_q",
                            np.zeros(0),
                        ),
                        dtype=np.float64,
                    )
                    if len(pid_names) == int(pid_ref.size):
                        close_alignment["arm_joint_reference_positions"] = {
                            name: float(value)
                            for name, value in zip(pid_names, pid_ref, strict=True)
                        }
                    pid_error = np.asarray(
                        getattr(
                            self,
                            "pick_place_joint_pid_last_error",
                            np.zeros(0),
                        ),
                        dtype=np.float64,
                    )
                    if len(pid_names) == int(pid_error.size):
                        close_alignment["arm_joint_reference_errors"] = {
                            name: float(value)
                            for name, value in zip(pid_names, pid_error, strict=True)
                        }
                    pid_tau = np.asarray(
                        getattr(
                            self,
                            "pick_place_joint_pid_last_tau",
                            np.zeros(0),
                        ),
                        dtype=np.float64,
                    )
                    if len(pid_names) == int(pid_tau.size):
                        close_alignment["arm_joint_reference_pid_tau"] = {
                            name: float(value)
                            for name, value in zip(pid_names, pid_tau, strict=True)
                        }
                pelvis_state = get_body_state("pelvis")
                if isinstance(pelvis_state, dict):
                    close_alignment["pelvis_state"] = {
                        key: (
                            np.asarray(value).tolist()
                            if isinstance(value, (np.ndarray, torch.Tensor))
                            else value
                        )
                        for key, value in pelvis_state.items()
                    }
                target_names = list(
                    getattr(self, "wrist_reference_pid_joint_names", [])
                )
                target_values = np.asarray(
                    getattr(
                        self,
                        "wrist_reference_pid_ref_q",
                        np.zeros(0),
                    ),
                    dtype=np.float64,
                )
                if len(target_names) == int(target_values.size):
                    close_alignment["wrist_pid_target_positions"] = {
                        name: float(value)
                        for name, value in zip(
                            target_names, target_values, strict=True
                        )
                    }
                self._gripper_schedule_completion_close_alignment = close_alignment
            if float(position[2]) > float(
                self._gripper_schedule_completion_max_object_z_m
            ):
                self._gripper_schedule_completion_max_object_z_m = float(
                    position[2]
                )
                self._gripper_schedule_completion_max_object_z_state = {
                    "phase": float(phase),
                    "position": position.tolist(),
                    "quaternion_wxyz": quaternion.tolist(),
                }
            for side in ("left", "right"):
                hand_site_name = str(
                    completion_cfg.get(f"{side}_hand_site", "")
                ).strip()
                handle_site_name = str(
                    completion_cfg.get(f"{side}_handle_site", "")
                ).strip()
                hand_position_raw = get_site(hand_site_name)
                handle_position_raw = get_site(handle_site_name)
                if hand_position_raw is None or handle_position_raw is None:
                    continue
                hand_position = np.asarray(
                    torch.as_tensor(hand_position_raw).detach().cpu(),
                    dtype=np.float64,
                )
                handle_position = np.asarray(
                    torch.as_tensor(handle_position_raw).detach().cpu(),
                    dtype=np.float64,
                )
                error_m = float(np.linalg.norm(hand_position - handle_position))
                grasp_errors[side] = error_m
                grasp_states[side] = {
                    "phase": float(phase),
                    "hand_position": hand_position.tolist(),
                    "handle_position": handle_position.tolist(),
                    "hand_minus_handle": (hand_position - handle_position).tolist(),
                    "error_m": error_m,
                }
                attr_name = (
                    f"_gripper_schedule_completion_min_{side}_grasp_error_m"
                )
                if error_m < float(getattr(self, attr_name)):
                    setattr(self, attr_name, error_m)
                    closest = {
                        "phase": float(phase),
                        "hand_position": hand_position.tolist(),
                        "handle_position": handle_position.tolist(),
                        "hand_minus_handle": (hand_position - handle_position).tolist(),
                        "error_m": error_m,
                    }
                    get_joint_positions = getattr(
                        self, "get_named_joint_positions", None
                    )
                    if callable(get_joint_positions):
                        closest["finger_joint_positions"] = get_joint_positions(
                            [
                                f"{side}_hand_thumb_0_joint",
                                f"{side}_hand_thumb_1_joint",
                                f"{side}_hand_thumb_2_joint",
                                f"{side}_hand_middle_0_joint",
                                f"{side}_hand_middle_1_joint",
                                f"{side}_hand_index_0_joint",
                                f"{side}_hand_index_1_joint",
                            ]
                        )
                    alignment = finger_gap_alignment_snapshot(side)
                    if alignment is not None:
                        closest["finger_gap_alignment"] = alignment
                    self._gripper_schedule_completion_closest_grasp[side] = closest
            contact_summary_fn = getattr(
                self, "get_object_hand_contact_summary", None
            )
            if callable(contact_summary_fn):
                contact_summary = contact_summary_fn(object_body_name)
                if isinstance(contact_summary, dict):
                    for side in ("left", "right"):
                        contact_count = int(contact_summary.get(side, 0))
                        if contact_count > 0:
                            self._gripper_schedule_completion_last_hand_contact_phase[
                                side
                            ] = float(phase)
                            contact_state = dict(grasp_states.get(side, {}))
                            contact_state["contact_count"] = contact_count
                            contact_details = contact_summary.get("details", {})
                            if isinstance(contact_details, dict):
                                contact_state["contact_details"] = list(
                                    contact_details.get(side, [])
                                )
                            get_joint_positions = getattr(
                                self, "get_named_joint_positions", None
                            )
                            if callable(get_joint_positions):
                                contact_state["finger_joint_positions"] = (
                                    get_joint_positions(
                                        [
                                            f"{side}_hand_thumb_0_joint",
                                            f"{side}_hand_thumb_1_joint",
                                            f"{side}_hand_thumb_2_joint",
                                            f"{side}_hand_middle_0_joint",
                                            f"{side}_hand_middle_1_joint",
                                            f"{side}_hand_index_0_joint",
                                            f"{side}_hand_index_1_joint",
                                        ]
                                    )
                                )
                            self._gripper_schedule_completion_last_hand_contact_state[
                                side
                            ] = contact_state
                            if contact_count > int(
                                self._gripper_schedule_completion_max_hand_contacts[side]
                            ):
                                self._gripper_schedule_completion_max_hand_contacts[
                                    side
                                ] = contact_count
                                self._gripper_schedule_completion_max_hand_contact_state[
                                    side
                                ] = dict(contact_state)

        if phase < float(completion_cfg.get("check_phase", 0.95)):
            return

        half_extents_xy = np.asarray(
            completion_cfg.get("support_half_extents_xy_m", [0.0, 0.0]),
            dtype=np.float64,
        )
        if half_extents_xy.shape != (2,) or np.any(half_extents_xy <= 0.0):
            return
        normalized_quaternion = np.asarray(
            quat_normalize_wxyz(quaternion), dtype=np.float64
        )
        rotation = sRot.from_quat(normalized_quaternion[[1, 2, 3, 0]])
        local_corners = np.asarray(
            [
                [sx * half_extents_xy[0], sy * half_extents_xy[1], 0.0]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )
        corners_world = position[None, :] + rotation.apply(local_corners)
        corner_radii = np.linalg.norm(
            corners_world[:, :2] - table_position[None, :2], axis=1
        )
        usable_radius = float(completion_cfg.get("table_radius_m", 0.0)) - float(
            completion_cfg.get("table_radial_margin_m", 0.0)
        )
        max_corner_radius = float(corner_radii.max())
        bottom_height_error = float(abs(position[2] - table_position[2]))
        upright_error_deg = upright_error_deg_from_quaternion_wxyz(quaternion)
        linear_speed = float(np.linalg.norm(linear_velocity))
        angular_speed = float(np.linalg.norm(angular_velocity))
        equality_count = (
            int(get_equality_count()) if callable(get_equality_count) else -1
        )
        checks = {
            "pure_physical": equality_count == 0,
            "table_containment": max_corner_radius <= usable_radius,
            "bottom_height": bottom_height_error
            <= float(completion_cfg.get("max_bottom_height_error_m", 0.035)),
            "upright": upright_error_deg
            <= float(completion_cfg.get("max_upright_error_deg", 8.0)),
            "linear_speed": linear_speed
            <= float(completion_cfg.get("max_linear_speed_m_s", 0.06)),
            "angular_speed": angular_speed
            <= float(completion_cfg.get("max_angular_speed_rad_s", 0.35)),
        }
        stable_now = bool(all(checks.values()))
        if stable_now:
            self._gripper_schedule_completion_stable_steps += 1
        else:
            self._gripper_schedule_completion_stable_steps = 0
        required_steps = max(
            1, int(completion_cfg.get("required_stable_steps", 15))
        )
        result = {
            "phase": float(phase),
            "object_position": position.tolist(),
            "object_quaternion_wxyz": quaternion.tolist(),
            "max_corner_radius_m": max_corner_radius,
            "usable_table_radius_m": usable_radius,
            "bottom_height_error_m": bottom_height_error,
            "upright_error_deg": upright_error_deg,
            "linear_speed_m_s": linear_speed,
            "angular_speed_rad_s": angular_speed,
            "equality_constraint_count": equality_count,
            "checks": checks,
            "stable_steps": int(self._gripper_schedule_completion_stable_steps),
            "required_stable_steps": required_steps,
            "max_object_bottom_z_m": float(
                self._gripper_schedule_completion_max_object_z_m
            ),
            "max_object_bottom_z_state": (
                self._gripper_schedule_completion_max_object_z_state
            ),
            "current_grasp_error_m": grasp_errors,
            "min_left_grasp_error_m": float(
                self._gripper_schedule_completion_min_left_grasp_error_m
            ),
            "min_right_grasp_error_m": float(
                self._gripper_schedule_completion_min_right_grasp_error_m
            ),
            "closest_grasp": self._gripper_schedule_completion_closest_grasp,
            "close_start_finger_gap_alignment": getattr(
                self,
                "_gripper_schedule_completion_close_alignment",
                {},
            ),
            "max_hand_contact_count": self._gripper_schedule_completion_max_hand_contacts,
            "max_hand_contact_state": (
                self._gripper_schedule_completion_max_hand_contact_state
            ),
            "last_hand_contact_phase": (
                self._gripper_schedule_completion_last_hand_contact_phase
            ),
            "last_hand_contact_state": (
                self._gripper_schedule_completion_last_hand_contact_state
            ),
        }
        self._gripper_schedule_completion_last_result = result
        if self._gripper_schedule_completion_stable_steps >= required_steps:
            self._gripper_schedule_completion_finished = True
            self._gripper_schedule_completion_succeeded = True
            logger.info(
                "Task 17 pure-physical completion passed: {}",
                json.dumps(result, ensure_ascii=False, sort_keys=True),
            )
            if config_bool(completion_cfg.get("stop_on_success", True)):
                self._stop_requested = True
            return

        failure_phase = float(completion_cfg.get("failure_phase", 0.999))
        if phase >= failure_phase:
            self._gripper_schedule_completion_finished = True
            self._gripper_schedule_completion_succeeded = False
            logger.error(
                "Task 17 pure-physical completion failed: {}",
                json.dumps(result, ensure_ascii=False, sort_keys=True),
            )
            if config_bool(completion_cfg.get("stop_on_failure", True)):
                self._stop_requested = True

    def _update_door_gripper_schedule_completion(
        self,
        completion_cfg: Any,
        phase: float,
    ) -> None:
        """Evaluate Task18/19 using only passive MuJoCo state."""
        hinge_name = str(
            completion_cfg.get("door_hinge_joint_name", "")
        ).strip()
        handle_name = str(
            completion_cfg.get("door_handle_joint_name", "")
        ).strip()
        if not hinge_name or not handle_name:
            return
        hinge_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, hinge_name
        )
        handle_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, handle_name
        )
        if hinge_joint_id < 0 or handle_joint_id < 0:
            return

        hinge_angle = float(
            self.data.qpos[int(self.model.jnt_qposadr[hinge_joint_id])]
        )
        handle_angle = float(
            self.data.qpos[int(self.model.jnt_qposadr[handle_joint_id])]
        )
        object_body_name = str(
            completion_cfg.get("object_body_name", "")
        ).strip()
        table_center_site_name = str(
            completion_cfg.get("table_center_site", "")
        ).strip()
        object_transfer_enabled = bool(
            object_body_name and table_center_site_name
        )
        object_placement_mode = str(
            completion_cfg.get("object_placement_mode", "table_upright")
        ).strip().lower()
        if object_placement_mode not in {"table_upright", "containment"}:
            raise ValueError(
                "door completion object_placement_mode must be "
                f"'table_upright' or 'containment', got {object_placement_mode!r}"
            )
        object_state = None
        object_body_id = -1
        table_center_site_id = -1
        if object_transfer_enabled:
            object_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, object_body_name
            )
            table_center_site_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_SITE,
                table_center_site_name,
            )
            if object_body_id < 0 or table_center_site_id < 0:
                return
            object_position = np.asarray(
                self.data.xpos[object_body_id], dtype=np.float64
            ).copy()
            object_rotation = np.asarray(
                self.data.xmat[object_body_id], dtype=np.float64
            ).reshape(3, 3)
            table_center = np.asarray(
                self.data.site_xpos[table_center_site_id], dtype=np.float64
            ).copy()
            object_bottom_z = np.inf
            first_geom = int(self.model.body_geomadr[object_body_id])
            geom_count = int(self.model.body_geomnum[object_body_id])
            for geom_id in range(first_geom, first_geom + geom_count):
                if int(self.model.geom_contype[geom_id]) == 0:
                    continue
                geom_type = int(self.model.geom_type[geom_id])
                geom_rotation = np.asarray(
                    self.data.geom_xmat[geom_id], dtype=np.float64
                ).reshape(3, 3)
                geom_size = np.asarray(
                    self.model.geom_size[geom_id], dtype=np.float64
                )
                if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    vertical_half_extent = (
                        abs(float(geom_rotation[2, 0])) * float(geom_size[0])
                        + abs(float(geom_rotation[2, 1])) * float(geom_size[0])
                        + abs(float(geom_rotation[2, 2])) * float(geom_size[1])
                    )
                elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
                    vertical_half_extent = float(
                        np.sum(np.abs(geom_rotation[2]) * geom_size[:3])
                    )
                else:
                    vertical_half_extent = float(np.max(geom_size))
                object_bottom_z = min(
                    object_bottom_z,
                    float(self.data.geom_xpos[geom_id, 2])
                    - vertical_half_extent,
                )
            if not np.isfinite(object_bottom_z):
                object_bottom_z = float(object_position[2])
            object_cvel = np.asarray(
                self.data.cvel[object_body_id], dtype=np.float64
            )
            object_angular_speed = float(np.linalg.norm(object_cvel[:3]))
            object_linear_speed = float(np.linalg.norm(object_cvel[3:]))
            object_upright_error_deg = float(
                np.degrees(
                    np.arccos(np.clip(object_rotation[2, 2], -1.0, 1.0))
                )
            )
            initial_z = getattr(
                self,
                "_gripper_schedule_completion_door_object_initial_z_m",
                None,
            )
            if initial_z is None:
                initial_z = float(object_position[2])
                self._gripper_schedule_completion_door_object_initial_z_m = initial_z
            self._gripper_schedule_completion_door_object_max_z_m = max(
                float(self._gripper_schedule_completion_door_object_max_z_m),
                float(object_position[2]),
            )
            self._gripper_schedule_completion_door_object_max_x_m = max(
                float(self._gripper_schedule_completion_door_object_max_x_m),
                float(object_position[0]),
            )
            support_half_extents = np.asarray(
                completion_cfg.get("support_half_extents_xy_m", [0.0, 0.0]),
                dtype=np.float64,
            ).reshape(2)
            table_xy_error = np.abs(object_position[:2] - table_center[:2])
            object_state = {
                "position": object_position.tolist(),
                "bottom_z_m": float(object_bottom_z),
                "table_center": table_center.tolist(),
                "table_xy_error_m": table_xy_error.tolist(),
                "table_bottom_height_error_m": abs(
                    float(object_bottom_z) - float(table_center[2])
                ),
                "linear_speed_m_s": object_linear_speed,
                "angular_speed_rad_s": object_angular_speed,
                "upright_error_deg": object_upright_error_deg,
                "initial_center_z_m": float(initial_z),
                "max_center_z_m": float(
                    self._gripper_schedule_completion_door_object_max_z_m
                ),
                "max_center_x_m": float(
                    self._gripper_schedule_completion_door_object_max_x_m
                ),
                "support_half_extents_xy_m": support_half_extents.tolist(),
            }
            # Task19 grasp debugging is kept inside the passive completion
            # audit: it samples MuJoCo state only and never changes control or
            # object state. Fractions correspond to the current 2356-frame
            # composite's preshape/tighten/lift landmarks.
            object_diagnostic_phases = {
                "right_pick_close_start": 180.0 / 2355.0,
                "right_pick_close_mid": 234.0 / 2355.0,
                "right_pick_close_end": 282.0 / 2355.0,
                "right_pick_lift_end": 405.0 / 2355.0,
            }
            object_snapshots = (
                self._gripper_schedule_completion_door_object_snapshots
            )
            right_site_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_SITE,
                "right_gripper_center",
            )
            for label, target_phase in object_diagnostic_phases.items():
                if label in object_snapshots or phase < target_phase:
                    continue
                right_hand_position = (
                    None
                    if right_site_id < 0
                    else np.asarray(
                        self.data.site_xpos[right_site_id], dtype=np.float64
                    ).copy()
                )
                right_hand_rotation = (
                    None
                    if right_site_id < 0
                    else np.asarray(
                        self.data.site_xmat[right_site_id], dtype=np.float64
                    ).reshape(3, 3).copy()
                )
                native_right_collision_centers = []
                native_right_geom_ids = []
                for geom_id in range(int(self.model.ngeom)):
                    if int(self.model.geom_group[geom_id]) != 0:
                        continue
                    body_id = int(self.model.geom_bodyid[geom_id])
                    body_name = mujoco.mj_id2name(
                        self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
                    )
                    if not str(body_name or "").startswith("right_hand_"):
                        continue
                    native_right_geom_ids.append(int(geom_id))
                    native_right_collision_centers.append(
                        {
                            "body": str(body_name),
                            "geom_id": int(geom_id),
                            "contype": int(self.model.geom_contype[geom_id]),
                            "conaffinity": int(
                                self.model.geom_conaffinity[geom_id]
                            ),
                            "position": np.asarray(
                                self.data.geom_xpos[geom_id], dtype=np.float64
                            ).tolist(),
                        }
                    )
                object_geom_ids = [
                    int(geom_id)
                    for geom_id in range(int(self.model.ngeom))
                    if int(self.model.geom_bodyid[geom_id]) == object_body_id
                    and (
                        int(self.model.geom_contype[geom_id]) != 0
                        or int(self.model.geom_conaffinity[geom_id]) != 0
                    )
                ]
                closest_native_pair = None
                closest_native_distance_m = None
                closest_segment = np.zeros(6, dtype=np.float64)
                for hand_geom_id in native_right_geom_ids:
                    for object_geom_id in object_geom_ids:
                        segment = np.zeros(6, dtype=np.float64)
                        distance_m = float(
                            mujoco.mj_geomDistance(
                                self.model,
                                self.data,
                                hand_geom_id,
                                object_geom_id,
                                1.0,
                                segment,
                            )
                        )
                        if (
                            closest_native_distance_m is None
                            or distance_m < closest_native_distance_m
                        ):
                            closest_native_distance_m = distance_m
                            closest_segment = segment.copy()
                            closest_native_pair = {
                                "hand_geom_id": int(hand_geom_id),
                                "object_geom_id": int(object_geom_id),
                                "hand_contype": int(
                                    self.model.geom_contype[hand_geom_id]
                                ),
                                "hand_conaffinity": int(
                                    self.model.geom_conaffinity[hand_geom_id]
                                ),
                                "object_contype": int(
                                    self.model.geom_contype[object_geom_id]
                                ),
                                "object_conaffinity": int(
                                    self.model.geom_conaffinity[object_geom_id]
                                ),
                            }
                contact_summary_fn = getattr(
                    self, "get_object_hand_contact_summary", None
                )
                contact_summary = (
                    contact_summary_fn(object_body_name)
                    if callable(contact_summary_fn)
                    else {}
                )
                object_snapshots[label] = {
                    "phase": float(phase),
                    "object_position": object_position.tolist(),
                    "right_hand_position": (
                        None
                        if right_hand_position is None
                        else right_hand_position.tolist()
                    ),
                    "right_hand_minus_object": (
                        None
                        if right_hand_position is None
                        else (right_hand_position - object_position).tolist()
                    ),
                    "right_hand_rotation": (
                        None
                        if right_hand_rotation is None
                        else right_hand_rotation.tolist()
                    ),
                    "right_hand_contact_count": int(
                        contact_summary.get("right", 0)
                    ) if isinstance(contact_summary, dict) else 0,
                    "closest_native_signed_distance_m": (
                        closest_native_distance_m
                    ),
                    "closest_native_pair": closest_native_pair,
                    "closest_native_segment": closest_segment.tolist(),
                    "native_right_hand_collision_centers": (
                        native_right_collision_centers
                    ),
                    "qpos": np.asarray(self.data.qpos, dtype=np.float64).tolist(),
                }
        causal_handle_threshold = float(
            completion_cfg.get("causal_handle_angle_rad", 0.0)
        )
        causal_door_threshold = float(
            completion_cfg.get("causal_door_open_angle_rad", 0.0)
        )
        causal_check_enabled = (
            causal_handle_threshold > 0.0 and causal_door_threshold > 0.0
        )
        require_causal_fist_door_contact = bool(
            completion_cfg.get("require_causal_left_fist_door_contact", False)
        )
        minimum_causal_fist_door_force_n = float(
            completion_cfg.get("minimum_causal_fist_door_normal_force_n", 0.0)
        )
        maximum_causal_fist_door_contact_phase = float(
            completion_cfg.get(
                "maximum_causal_fist_door_contact_phase", 1000000.0
            )
        )
        maximum_causal_fist_contact_to_door_open_time_s = float(
            completion_cfg.get(
                "maximum_causal_fist_contact_to_door_open_time_s", 1000000.0
            )
        )
        reject_non_fist_robot_door_contact = bool(
            completion_cfg.get(
                "reject_non_fist_robot_door_contact_before_door_open", False
            )
        )
        causal_handle_phase = getattr(
            self,
            "_gripper_schedule_completion_door_causal_handle_phase",
            None,
        )
        causal_handle_seen_before_step = causal_handle_phase is not None
        if causal_check_enabled and causal_handle_phase is None:
            if handle_angle < causal_handle_threshold:
                self._gripper_schedule_completion_max_pre_handle_door_angle_rad = max(
                    float(
                        getattr(
                            self,
                            "_gripper_schedule_completion_max_pre_handle_door_angle_rad",
                            -np.inf,
                        )
                    ),
                    hinge_angle,
                )
            else:
                causal_handle_phase = float(phase)
                self._gripper_schedule_completion_door_causal_handle_phase = (
                    causal_handle_phase
                )
                self._gripper_schedule_completion_door_causal_handle_state = {
                    "phase": causal_handle_phase,
                    "simulation_time_s": float(self.data.time),
                    "door_handle_angle_rad": handle_angle,
                    "door_hinge_angle_rad": hinge_angle,
                }
        door_open_onset_phase = getattr(
            self,
            "_gripper_schedule_completion_door_open_onset_phase",
            None,
        )
        if (
            causal_check_enabled
            and door_open_onset_phase is None
            and hinge_angle >= causal_door_threshold
        ):
            door_open_onset_phase = float(phase)
            self._gripper_schedule_completion_door_open_onset_phase = (
                door_open_onset_phase
            )
            self._gripper_schedule_completion_door_open_onset_state = {
                "phase": door_open_onset_phase,
                "simulation_time_s": float(self.data.time),
                "door_handle_angle_rad": handle_angle,
                "door_hinge_angle_rad": hinge_angle,
            }
        self._gripper_schedule_completion_max_door_angle_rad = max(
            float(
                getattr(
                    self,
                    "_gripper_schedule_completion_max_door_angle_rad",
                    -np.inf,
                )
            ),
            hinge_angle,
        )
        previous_max_handle_angle = float(
            getattr(
                self,
                "_gripper_schedule_completion_max_handle_angle_rad",
                -np.inf,
            )
        )
        new_max_handle_angle = handle_angle > previous_max_handle_angle
        self._gripper_schedule_completion_max_handle_angle_rad = max(
            previous_max_handle_angle, handle_angle
        )
        hand_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "left_gripper_center"
        )
        handle_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "task18_handle_grasp_site"
        )
        palm_site_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SITE,
            "task18_left_palm_contact_site",
        )
        palm_position = None
        native_left_hand_collision_centers = []
        for geom_id in range(int(self.model.ngeom)):
            if int(self.model.geom_group[geom_id]) != 0:
                continue
            body_id = int(self.model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
            )
            if not str(body_name or "").startswith("left_hand_"):
                continue
            native_left_hand_collision_centers.append(
                np.asarray(
                    self.data.geom_xpos[geom_id], dtype=np.float64
                ).tolist()
            )
        if palm_site_id >= 0:
            palm_position = np.asarray(
                self.data.site_xpos[palm_site_id], dtype=np.float64
            ).copy()
            max_palm_x = float(
                getattr(
                    self,
                    "_gripper_schedule_completion_max_door_palm_x_m",
                    -np.inf,
                )
            )
            if float(palm_position[0]) > max_palm_x:
                self._gripper_schedule_completion_max_door_palm_x_m = float(
                    palm_position[0]
                )
                self._gripper_schedule_completion_max_door_palm_x_state = {
                    "phase": float(phase),
                    "palm_position": palm_position.tolist(),
                    "door_hinge_angle_rad": hinge_angle,
                    "door_handle_angle_rad": handle_angle,
                }
        current_hand_error_m = np.inf
        hand_position = None
        handle_position = None
        if hand_site_id >= 0 and handle_site_id >= 0:
            hand_position = np.asarray(
                self.data.site_xpos[hand_site_id], dtype=np.float64
            ).copy()
            handle_position = np.asarray(
                self.data.site_xpos[handle_site_id], dtype=np.float64
            ).copy()
            current_hand_error_m = float(
                np.linalg.norm(hand_position - handle_position)
            )
            if new_max_handle_angle:
                self._gripper_schedule_completion_max_handle_angle_state = {
                    "phase": float(phase),
                    "door_handle_angle_rad": handle_angle,
                    "door_hinge_angle_rad": hinge_angle,
                    "hand_position": hand_position.tolist(),
                    "handle_position": handle_position.tolist(),
                    "palm_position": (
                        None
                        if palm_position is None
                        else palm_position.tolist()
                    ),
                    "native_hand_collision_centers": (
                        native_left_hand_collision_centers
                    ),
                    "qpos": np.asarray(
                        self.data.qpos, dtype=np.float64
                    ).tolist(),
                }
            if current_hand_error_m < float(
                self._gripper_schedule_completion_min_door_hand_error_m
            ):
                self._gripper_schedule_completion_min_door_hand_error_m = (
                    current_hand_error_m
                )
                self._gripper_schedule_completion_closest_door_hand_state = {
                    "phase": float(phase),
                    "hand_position": hand_position.tolist(),
                    "handle_position": handle_position.tolist(),
                    "hand_minus_handle": (
                        hand_position - handle_position
                    ).tolist(),
                    "error_m": current_hand_error_m,
                }
            diagnostic_phases = {
                "handle_press_contact": 510.0 / 1139.0,
                "handle_press_down_start": 555.0 / 1139.0,
                "handle_press_down_end": 645.0 / 1139.0,
                "light_push_prep": 675.0 / 1139.0,
                "light_push_forward": 735.0 / 1139.0,
                "auto_route_passage": 840.0 / 1139.0,
                "release": 1020.0 / 1139.0,
            }
            snapshots = self._gripper_schedule_completion_door_hand_snapshots
            for label, target_phase in diagnostic_phases.items():
                if label in snapshots or phase < target_phase:
                    continue
                snapshots[label] = {
                    "phase": float(phase),
                    "hand_position": hand_position.tolist(),
                    "handle_position": handle_position.tolist(),
                    "hand_minus_handle": (
                        hand_position - handle_position
                    ).tolist(),
                    "error_m": current_hand_error_m,
                    "door_hinge_angle_rad": hinge_angle,
                    "door_handle_angle_rad": handle_angle,
                    "palm_position": (
                        None
                        if palm_position is None
                        else palm_position.tolist()
                    ),
                    "native_hand_collision_centers": (
                        native_left_hand_collision_centers
                    ),
                    "qpos": np.asarray(
                        self.data.qpos, dtype=np.float64
                    ).tolist(),
                }
        contact_summary_fn = getattr(
            self, "get_object_hand_contact_summary", None
        )
        if callable(contact_summary_fn):
            handle_body_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                int(self.model.jnt_bodyid[handle_joint_id]),
            )
            hinge_body_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                int(self.model.jnt_bodyid[hinge_joint_id]),
            )
            robot_body_names = getattr(
                self,
                "_gripper_schedule_completion_robot_body_names",
                None,
            )
            if robot_body_names is None:
                robot_body_names = set()
                robot_root_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
                )
                if robot_root_id >= 0:
                    for candidate_id in range(int(self.model.nbody)):
                        ancestor_id = int(candidate_id)
                        while ancestor_id > 0:
                            if ancestor_id == int(robot_root_id):
                                candidate_name = mujoco.mj_id2name(
                                    self.model,
                                    mujoco.mjtObj.mjOBJ_BODY,
                                    candidate_id,
                                )
                                if candidate_name:
                                    robot_body_names.add(str(candidate_name))
                                break
                            ancestor_id = int(
                                self.model.body_parentid[ancestor_id]
                            )
                self._gripper_schedule_completion_robot_body_names = (
                    robot_body_names
                )

            def _split_door_contacts(summary, component):
                details = (
                    summary.get("details", {})
                    if isinstance(summary, dict)
                    else {}
                )
                tagged = {}
                for side in ("left", "right", "other"):
                    source = (
                        list(details.get(side, []))
                        if isinstance(details, dict)
                        else []
                    )
                    tagged[side] = [
                        {**item, "door_component": str(component)}
                        for item in source
                    ]
                tagged["other_robot"] = [
                    item
                    for item in tagged["other"]
                    if str(item.get("robot_body_name", ""))
                    in robot_body_names
                ]
                return tagged

            handle_contact_summary = contact_summary_fn(handle_body_name or "")
            handle_contacts = _split_door_contacts(
                handle_contact_summary, "handle"
            )
            left_handle_details = handle_contacts["left"]
            left_handle_count = len(left_handle_details)
            if left_handle_count > int(
                self._gripper_schedule_completion_max_door_hand_contacts
            ):
                self._gripper_schedule_completion_max_door_hand_contacts = (
                    left_handle_count
                )
                self._gripper_schedule_completion_max_door_hand_contact_state = {
                    "phase": float(phase),
                    "door_handle_angle_rad": handle_angle,
                    "door_hinge_angle_rad": hinge_angle,
                    "contacts": left_handle_details,
                }

            leaf_contact_summary = contact_summary_fn(hinge_body_name or "")
            leaf_contacts = _split_door_contacts(
                leaf_contact_summary, "leaf"
            )
            left_leaf_details = leaf_contacts["left"]
            non_fist_robot_leaf_details = (
                leaf_contacts["right"] + leaf_contacts["other_robot"]
            )
            all_robot_leaf_details = (
                left_leaf_details + non_fist_robot_leaf_details
            )
            pre_handle_leaf_force_n = float(
                sum(
                    abs(float(item.get("normal_force_n", 0.0)))
                    for item in all_robot_leaf_details
                )
            )
            if not causal_handle_seen_before_step and pre_handle_leaf_force_n > float(
                getattr(
                    self,
                    "_gripper_schedule_completion_max_pre_handle_door_leaf_normal_force_n",
                    0.0,
                )
            ):
                self._gripper_schedule_completion_max_pre_handle_door_leaf_normal_force_n = (
                    pre_handle_leaf_force_n
                )
                self._gripper_schedule_completion_max_pre_handle_door_leaf_force_state = {
                    "phase": float(phase),
                    "normal_force_n": pre_handle_leaf_force_n,
                    "door_handle_angle_rad": handle_angle,
                    "door_hinge_angle_rad": hinge_angle,
                    "contacts": all_robot_leaf_details,
                }
            self._gripper_schedule_completion_max_door_leaf_contacts = max(
                int(
                    getattr(
                        self,
                        "_gripper_schedule_completion_max_door_leaf_contacts",
                        0,
                    )
                ),
                len(left_leaf_details),
            )

            left_fist_door_details = (
                left_handle_details + left_leaf_details
            )
            left_fist_door_force_n = float(
                sum(
                    abs(float(item.get("normal_force_n", 0.0)))
                    for item in left_fist_door_details
                )
            )
            if (
                require_causal_fist_door_contact
                and left_fist_door_details
                and left_fist_door_force_n
                >= minimum_causal_fist_door_force_n
            ):
                fist_contact_state = {
                    "phase": float(phase),
                    "simulation_time_s": float(self.data.time),
                    "normal_force_n": left_fist_door_force_n,
                    "door_handle_angle_rad": handle_angle,
                    "door_hinge_angle_rad": hinge_angle,
                    "contacts": left_fist_door_details,
                }
                # Preserve contact that physically depresses the handle even
                # though it necessarily begins before the handle crosses its
                # causal angle threshold.  The previous ordering discarded
                # exactly that contact and could report no cause for a purely
                # physical door onset.  The separate phase-2 marker below is
                # still armed only after the handle threshold is observed.
                if (
                    door_open_onset_phase is None
                    or float(phase) <= float(door_open_onset_phase)
                ):
                    self._gripper_schedule_completion_door_last_fist_door_contact_before_open_state = (
                        fist_contact_state
                    )
                if (
                    causal_handle_phase is not None
                    and getattr(
                        self,
                        "_gripper_schedule_completion_door_causal_fist_door_contact_phase",
                        None,
                    )
                    is None
                ):
                    self._gripper_schedule_completion_door_causal_fist_door_contact_phase = float(
                        phase
                    )
                    self._gripper_schedule_completion_door_causal_fist_door_contact_state = (
                        fist_contact_state
                    )

            non_fist_robot_door_details = (
                handle_contacts["right"]
                + handle_contacts["other_robot"]
                + non_fist_robot_leaf_details
            )
            if (
                reject_non_fist_robot_door_contact
                and getattr(
                    self,
                    "_gripper_schedule_completion_door_first_non_fist_robot_door_contact_phase",
                    None,
                )
                is None
                and non_fist_robot_door_details
            ):
                non_fist_force_n = float(
                    sum(
                        abs(float(item.get("normal_force_n", 0.0)))
                        for item in non_fist_robot_door_details
                    )
                )
                self._gripper_schedule_completion_door_first_non_fist_robot_door_contact_phase = float(
                    phase
                )
                self._gripper_schedule_completion_door_first_non_fist_robot_door_contact_state = {
                    "phase": float(phase),
                    "simulation_time_s": float(self.data.time),
                    "normal_force_n": non_fist_force_n,
                    "door_handle_angle_rad": handle_angle,
                    "door_hinge_angle_rad": hinge_angle,
                    "contacts": non_fist_robot_door_details,
                }
        if phase < float(completion_cfg.get("check_phase", 0.95)):
            return

        root_position = np.asarray(self.data.qpos[:3], dtype=np.float64)
        root_linear_speed = float(
            np.linalg.norm(np.asarray(self.data.qvel[:3], dtype=np.float64))
        )
        pelvis_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )
        if pelvis_body_id < 0:
            return
        pelvis_rotation = np.asarray(
            self.data.xmat[pelvis_body_id], dtype=np.float64
        ).reshape(3, 3)
        upright_error_deg = float(
            np.degrees(
                np.arccos(np.clip(pelvis_rotation[2, 2], -1.0, 1.0))
            )
        )
        equality_count = int(self.model.neq)
        driven_joint_ids = set(
            np.asarray(self.model.actuator_trnid[:, 0], dtype=np.int32).tolist()
        )
        door_actuator_count = int(hinge_joint_id in driven_joint_ids) + int(
            handle_joint_id in driven_joint_ids
        )
        object_actuator_count = 0
        if object_transfer_enabled:
            object_joint_ids = set()
            joint_adr = int(self.model.body_jntadr[object_body_id])
            joint_num = int(self.model.body_jntnum[object_body_id])
            object_joint_ids.update(range(joint_adr, joint_adr + joint_num))
            object_actuator_count = len(object_joint_ids & driven_joint_ids)
        max_door_angle = float(
            self._gripper_schedule_completion_max_door_angle_rad
        )
        max_handle_angle = float(
            self._gripper_schedule_completion_max_handle_angle_rad
        )
        causal_handle_phase = getattr(
            self,
            "_gripper_schedule_completion_door_causal_handle_phase",
            None,
        )
        door_open_onset_phase = getattr(
            self,
            "_gripper_schedule_completion_door_open_onset_phase",
            None,
        )
        causal_fist_door_contact_phase = getattr(
            self,
            "_gripper_schedule_completion_door_causal_fist_door_contact_phase",
            None,
        )
        last_fist_door_contact_before_open_state = getattr(
            self,
            "_gripper_schedule_completion_door_last_fist_door_contact_before_open_state",
            None,
        )
        first_non_fist_robot_door_contact_phase = getattr(
            self,
            "_gripper_schedule_completion_door_first_non_fist_robot_door_contact_phase",
            None,
        )
        max_pre_handle_door_angle = float(
            getattr(
                self,
                "_gripper_schedule_completion_max_pre_handle_door_angle_rad",
                -np.inf,
            )
        )
        handle_caused_door_open = bool(
            not causal_check_enabled
            or (
                causal_handle_phase is not None
                and door_open_onset_phase is not None
                and float(causal_handle_phase) <= float(door_open_onset_phase)
                and max_pre_handle_door_angle
                <= float(
                    completion_cfg.get(
                        "maximum_pre_handle_door_angle_rad", 1000000.0
                    )
                )
            )
        )
        maximum_causal_handle_phase = float(
            completion_cfg.get("maximum_causal_handle_phase", 1000000.0)
        )
        handle_depressed_in_phase_1 = bool(
            not causal_check_enabled
            or (
                causal_handle_phase is not None
                and float(causal_handle_phase) <= maximum_causal_handle_phase
            )
        )
        maximum_causal_door_open_phase = float(
            completion_cfg.get("maximum_causal_door_open_phase", 1000000.0)
        )
        door_opened_in_phase_2 = bool(
            not causal_check_enabled
            or (
                door_open_onset_phase is not None
                and float(door_open_onset_phase)
                <= maximum_causal_door_open_phase
            )
        )
        fist_contacted_door_in_phase_2 = bool(
            not require_causal_fist_door_contact
            or (
                causal_handle_phase is not None
                and causal_fist_door_contact_phase is not None
                and float(causal_handle_phase)
                <= float(causal_fist_door_contact_phase)
                <= maximum_causal_fist_door_contact_phase
            )
        )
        door_open_onset_state = getattr(
            self,
            "_gripper_schedule_completion_door_open_onset_state",
            None,
        )
        causal_fist_contact_to_door_open_time_s = np.inf
        if (
            isinstance(last_fist_door_contact_before_open_state, dict)
            and isinstance(door_open_onset_state, dict)
        ):
            causal_fist_contact_to_door_open_time_s = float(
                door_open_onset_state["simulation_time_s"]
            ) - float(
                last_fist_door_contact_before_open_state["simulation_time_s"]
            )
        fist_contact_caused_door_open = bool(
            not require_causal_fist_door_contact
            or (
                door_open_onset_phase is not None
                and isinstance(last_fist_door_contact_before_open_state, dict)
                and float(last_fist_door_contact_before_open_state["phase"])
                <= float(door_open_onset_phase)
                and 0.0 <= causal_fist_contact_to_door_open_time_s
                <= maximum_causal_fist_contact_to_door_open_time_s
            )
        )
        no_non_fist_robot_door_contact_before_door_open = bool(
            not reject_non_fist_robot_door_contact
            or (
                door_open_onset_phase is not None
                and (
                    first_non_fist_robot_door_contact_phase is None
                    or float(first_non_fist_robot_door_contact_phase)
                    > float(door_open_onset_phase)
                )
            )
        )
        maximum_pre_handle_leaf_force_n = float(
            completion_cfg.get(
                "maximum_pre_handle_door_leaf_normal_force_n", 1000000.0
            )
        )
        max_pre_handle_leaf_force_n = float(
            getattr(
                self,
                "_gripper_schedule_completion_max_pre_handle_door_leaf_normal_force_n",
                0.0,
            )
        )
        checks = {
            "pure_physical": (
                equality_count == 0
                and door_actuator_count == 0
                and object_actuator_count == 0
            ),
            "handle_caused_door_open": handle_caused_door_open,
            "handle_depressed_in_phase_1": handle_depressed_in_phase_1,
            "fist_contacted_door_in_phase_2": fist_contacted_door_in_phase_2,
            "fist_contact_caused_door_open": fist_contact_caused_door_open,
            "door_opened_in_phase_2": door_opened_in_phase_2,
            "no_non_fist_robot_door_contact_before_door_open": (
                no_non_fist_robot_door_contact_before_door_open
            ),
            "no_heavy_leaf_contact_before_handle_depressed": (
                max_pre_handle_leaf_force_n <= maximum_pre_handle_leaf_force_n
            ),
            "handle_turned": max_handle_angle
            >= float(completion_cfg.get("minimum_handle_angle_rad", 0.0)),
            "door_opened": max_door_angle
            >= float(completion_cfg.get("minimum_door_angle_rad", 0.0)),
            "crossed_doorway": float(root_position[0])
            >= float(
                completion_cfg.get("minimum_final_root_x_m", -1000000.0)
            ),
            "passage_lateral_bound": abs(float(root_position[1]))
            <= float(
                completion_cfg.get("maximum_final_abs_root_y_m", 1000000.0)
            ),
            "upright": upright_error_deg
            <= float(completion_cfg.get("max_upright_error_deg", 8.0)),
            "root_speed": root_linear_speed
            <= float(completion_cfg.get("max_linear_speed_m_s", 0.06)),
        }
        if object_transfer_enabled and object_state is not None:
            support_half_extents = np.asarray(
                object_state["support_half_extents_xy_m"], dtype=np.float64
            )
            table_xy_error = np.asarray(
                object_state["table_xy_error_m"], dtype=np.float64
            )
            object_checks = {
                "object_lifted": (
                    float(object_state["max_center_z_m"])
                    - float(object_state["initial_center_z_m"])
                )
                >= 0.06,
                "object_crossed_door": float(object_state["max_center_x_m"])
                >= 1.30,
                (
                    "object_in_destination_container"
                    if object_placement_mode == "containment"
                    else "object_on_destination_table"
                ): bool(np.all(table_xy_error <= support_half_extents)),
                "object_bottom_supported": float(
                    object_state["table_bottom_height_error_m"]
                )
                <= float(completion_cfg.get("max_bottom_height_error_m", 0.035)),
                "object_linear_speed": float(object_state["linear_speed_m_s"])
                <= float(completion_cfg.get("max_linear_speed_m_s", 0.06)),
                "object_angular_speed": float(object_state["angular_speed_rad_s"])
                <= float(completion_cfg.get("max_angular_speed_rad_s", 0.35)),
            }
            if object_placement_mode == "table_upright":
                object_checks["object_upright"] = float(
                    object_state["upright_error_deg"]
                ) <= float(completion_cfg.get("max_upright_error_deg", 8.0))
            checks.update(object_checks)
        stable_now = bool(all(checks.values()))
        if stable_now:
            self._gripper_schedule_completion_stable_steps += 1
        else:
            self._gripper_schedule_completion_stable_steps = 0
        required_steps = max(
            1, int(completion_cfg.get("required_stable_steps", 15))
        )
        result = {
            "task": (
                "task19_bottle_through_passive_door"
                if object_transfer_enabled
                else "task18_standing_door_open"
            ),
            "phase": float(phase),
            "door_hinge_angle_rad": hinge_angle,
            "door_handle_angle_rad": handle_angle,
            "max_door_hinge_angle_rad": max_door_angle,
            "max_door_handle_angle_rad": max_handle_angle,
            "causal_handle_threshold_rad": causal_handle_threshold,
            "maximum_causal_handle_phase": maximum_causal_handle_phase,
            "maximum_causal_door_open_phase": (
                maximum_causal_door_open_phase
            ),
            "maximum_causal_fist_door_contact_phase": (
                maximum_causal_fist_door_contact_phase
            ),
            "minimum_causal_fist_door_normal_force_n": (
                minimum_causal_fist_door_force_n
            ),
            "maximum_causal_fist_contact_to_door_open_time_s": (
                maximum_causal_fist_contact_to_door_open_time_s
            ),
            "causal_fist_contact_to_door_open_time_s": (
                causal_fist_contact_to_door_open_time_s
            ),
            "door_open_onset_threshold_rad": causal_door_threshold,
            "causal_handle_event": getattr(
                self,
                "_gripper_schedule_completion_door_causal_handle_state",
                None,
            ),
            "door_open_onset_event": getattr(
                self,
                "_gripper_schedule_completion_door_open_onset_state",
                None,
            ),
            "causal_fist_door_contact_event": getattr(
                self,
                "_gripper_schedule_completion_door_causal_fist_door_contact_state",
                None,
            ),
            "last_fist_door_contact_before_open_event": (
                last_fist_door_contact_before_open_state
            ),
            "first_non_fist_robot_door_contact_event": getattr(
                self,
                "_gripper_schedule_completion_door_first_non_fist_robot_door_contact_state",
                None,
            ),
            "max_pre_handle_door_angle_rad": max_pre_handle_door_angle,
            "max_pre_handle_door_leaf_normal_force_n": (
                max_pre_handle_leaf_force_n
            ),
            "maximum_pre_handle_door_leaf_normal_force_n": (
                maximum_pre_handle_leaf_force_n
            ),
            "max_pre_handle_door_leaf_force_state": getattr(
                self,
                "_gripper_schedule_completion_max_pre_handle_door_leaf_force_state",
                None,
            ),
            "max_door_handle_angle_state": getattr(
                self,
                "_gripper_schedule_completion_max_handle_angle_state",
                None,
            ),
            "root_position": root_position.tolist(),
            "root_linear_speed_m_s": root_linear_speed,
            "upright_error_deg": upright_error_deg,
            "equality_constraint_count": equality_count,
            "door_actuator_count": door_actuator_count,
            "object_actuator_count": object_actuator_count,
            "object_state": object_state,
            "object_placement_mode": object_placement_mode,
            "object_phase_snapshots": (
                self._gripper_schedule_completion_door_object_snapshots
            ),
            "current_left_hand_error_m": current_hand_error_m,
            "left_hand_position": (
                None if hand_position is None else hand_position.tolist()
            ),
            "left_palm_position": (
                None if palm_position is None else palm_position.tolist()
            ),
            "max_left_palm_x_m": float(
                getattr(
                    self,
                    "_gripper_schedule_completion_max_door_palm_x_m",
                    -np.inf,
                )
            ),
            "max_left_palm_x_state": getattr(
                self,
                "_gripper_schedule_completion_max_door_palm_x_state",
                None,
            ),
            "handle_position": (
                None if handle_position is None else handle_position.tolist()
            ),
            "min_left_hand_error_m": float(
                self._gripper_schedule_completion_min_door_hand_error_m
            ),
            "closest_left_hand_state": (
                self._gripper_schedule_completion_closest_door_hand_state
            ),
            "max_left_hand_contact_count": int(
                self._gripper_schedule_completion_max_door_hand_contacts
            ),
            "max_left_hand_contact_state": getattr(
                self,
                "_gripper_schedule_completion_max_door_hand_contact_state",
                None,
            ),
            "max_left_hand_door_leaf_contact_count": int(
                getattr(
                    self,
                    "_gripper_schedule_completion_max_door_leaf_contacts",
                    0,
                )
            ),
            "left_hand_phase_snapshots": (
                self._gripper_schedule_completion_door_hand_snapshots
            ),
            "checks": checks,
            "stable_steps": int(
                self._gripper_schedule_completion_stable_steps
            ),
            "required_stable_steps": required_steps,
        }
        self._gripper_schedule_completion_last_result = result
        if self._gripper_schedule_completion_stable_steps >= required_steps:
            self._gripper_schedule_completion_finished = True
            self._gripper_schedule_completion_succeeded = True
            logger.info(
                "Task {} pure-physical door completion passed: {}",
                19 if object_transfer_enabled else 18,
                json.dumps(result, ensure_ascii=False, sort_keys=True),
            )
            if config_bool(completion_cfg.get("stop_on_success", True)):
                self._stop_requested = True
            return

        failure_phase = float(completion_cfg.get("failure_phase", 0.999))
        if phase >= failure_phase:
            self._gripper_schedule_completion_finished = True
            self._gripper_schedule_completion_succeeded = False
            logger.error(
                "Task {} pure-physical door completion failed: {}",
                19 if object_transfer_enabled else 18,
                json.dumps(result, ensure_ascii=False, sort_keys=True),
            )
            if config_bool(completion_cfg.get("stop_on_failure", True)):
                self._stop_requested = True
