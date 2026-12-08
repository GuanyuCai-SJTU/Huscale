"""RolloutRecorder behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class RolloutRecorderMixin:
    @staticmethod
    def _parse_env_bool(value: Any, default: bool = False) -> bool:
        if value is None:
            return bool(default)
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}

    def _groot_spatial_rollout_config_value(self, key: str, env_name: str, default: Any) -> Any:
        env_value = os.environ.get(env_name)
        if env_value is not None:
            return env_value
        return OmegaConf.select(
            self.cfg,
            f"deploy.groot_spatial_rollout_record.{key}",
            default=default,
        )

    def _initialize_groot_spatial_rollout_recorder(self):
        enabled = self._parse_env_bool(
            self._groot_spatial_rollout_config_value(
                "enabled",
                "GROOT_SPATIAL_ROLLOUT_RECORD",
                False,
            ),
            default=False,
        )
        self._groot_spatial_rollout_enabled = bool(enabled)
        self._groot_spatial_rollout_frames: list[dict[str, Any]] = []
        self._groot_spatial_rollout_closed = False
        self._groot_spatial_rollout_total_steps = 0
        self._groot_spatial_rollout_start_stage = str(
            self._groot_spatial_rollout_config_value(
                "start_stage",
                "GROOT_SPATIAL_ROLLOUT_START_STAGE",
                "",
            )
        ).strip()
        self._groot_spatial_rollout_started = not bool(
            self._groot_spatial_rollout_start_stage
        )

        self._groot_spatial_rollout_success_only = self._parse_env_bool(
            self._groot_spatial_rollout_config_value(
                "success_only",
                "GROOT_SPATIAL_ROLLOUT_SUCCESS_ONLY",
                True,
            ),
            default=True,
        )
        self._groot_spatial_rollout_flush_on_success = self._parse_env_bool(
            self._groot_spatial_rollout_config_value(
                "flush_on_success",
                "GROOT_SPATIAL_ROLLOUT_FLUSH_ON_SUCCESS",
                True,
            ),
            default=True,
        )
        self._groot_spatial_require_ego_image = self._parse_env_bool(
            self._groot_spatial_rollout_config_value(
                "require_ego_image",
                "GROOT_SPATIAL_REQUIRE_EGO_IMAGE",
                False,
            ),
            default=False,
        )
        self._groot_spatial_inline_ego_render_enabled = self._parse_env_bool(
            self._groot_spatial_rollout_config_value(
                "inline_ego_render_enabled",
                "GROOT_SPATIAL_INLINE_EGO_RENDER_ENABLED",
                False,
            ),
            default=False,
        )
        self._groot_spatial_require_scene_object_state = self._parse_env_bool(
            self._groot_spatial_rollout_config_value(
                "require_scene_object_state",
                "GROOT_SPATIAL_REQUIRE_SCENE_OBJECT_STATE",
                False,
            ),
            default=False,
        )
        self._groot_spatial_rollout_every_n_steps = max(
            1,
            int(
                self._groot_spatial_rollout_config_value(
                    "every_n_steps",
                    "GROOT_SPATIAL_ROLLOUT_EVERY_N_STEPS",
                    1,
                )
            ),
        )
        self._groot_spatial_rollout_min_steps = max(
            1,
            int(
                self._groot_spatial_rollout_config_value(
                    "min_steps",
                    "GROOT_SPATIAL_ROLLOUT_MIN_STEPS",
                    8,
                )
            ),
        )
        self._groot_spatial_rollout_max_steps = max(
            0,
            int(
                self._groot_spatial_rollout_config_value(
                    "max_steps",
                    "GROOT_SPATIAL_ROLLOUT_MAX_STEPS",
                    0,
                )
            ),
        )
        record_dir = self._groot_spatial_rollout_config_value(
            "dir",
            "GROOT_SPATIAL_ROLLOUT_DIR",
            "data/groot_spatial_rollouts/g1",
        )
        self._groot_spatial_rollout_dir = Path(str(record_dir)).expanduser()
        self._groot_spatial_rollout_task = str(
            self._groot_spatial_rollout_config_value(
                "task",
                "GROOT_SPATIAL_ROLLOUT_TASK",
                "pick up the bottle",
            )
        )

        if self._groot_spatial_rollout_enabled:
            self._groot_spatial_rollout_dir.mkdir(parents=True, exist_ok=True)
            keypoint_names = [
                self.rigid_body_names_extend[idx]
                for idx in getattr(self, "key_points_index", [])
                if 0 <= int(idx) < len(getattr(self, "rigid_body_names_extend", []))
            ]
            logger.info(
                "GR00T spatial rollout recorder enabled: "
                f"dir={self._groot_spatial_rollout_dir}, every_n_steps={self._groot_spatial_rollout_every_n_steps}, "
                f"success_only={self._groot_spatial_rollout_success_only}, "
                f"key_points={keypoint_names}"
            )

    def _reset_groot_spatial_rollout_recording(self):
        if not getattr(self, "_groot_spatial_rollout_enabled", False):
            return
        self._groot_spatial_rollout_frames = []
        self._groot_spatial_rollout_closed = False
        self._groot_spatial_rollout_total_steps = 0
        self._groot_spatial_rollout_started = not bool(
            getattr(self, "_groot_spatial_rollout_start_stage", "")
        )

    def _groot_spatial_np(self, value: Any, *, dtype=np.float32, flatten: bool = True) -> np.ndarray:
        if value is None:
            arr = np.zeros(0, dtype=dtype)
        elif isinstance(value, torch.Tensor):
            arr = value.detach().cpu().numpy()
        else:
            arr = np.asarray(value)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if flatten:
            arr = arr.reshape(-1)
        return np.array(arr, copy=True)

    def _groot_spatial_measured_extra_control_q(self) -> np.ndarray:
        """Read wrist/hand proprioception from MuJoCo, not from its command target."""
        if not bool(getattr(self, "extra_control_enabled", False)):
            return np.zeros(0, dtype=np.float32)

        indices = np.asarray(
            getattr(self, "extra_control_qpos_indices", ()), dtype=np.int64
        ).reshape(-1)
        data = getattr(self, "data", None)
        qpos = getattr(data, "qpos", None)
        if qpos is None or indices.size == 0:
            raise RuntimeError(
                "GR00T spatial rollout requires measured extra-control state, "
                "but MuJoCo extra_control_qpos_indices are unavailable"
            )
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= qpos.size):
            raise RuntimeError(
                "GR00T spatial rollout extra-control qpos indices are outside "
                f"the MuJoCo state: indices={indices.tolist()}, nq={qpos.size}"
            )
        measured = qpos[indices]
        if not np.isfinite(measured).all():
            raise RuntimeError(
                "GR00T spatial rollout measured non-finite wrist/hand joint state"
            )
        return np.asarray(measured, dtype=np.float32).copy()

    def _groot_spatial_success_signal(self) -> bool:
        # Task17 uses the standalone pure-physics gripper schedule rather than
        # the pick/place state machine. Its completion gate verifies that the
        # box is on the table, upright, settled, and uses no equality weld.
        if bool(getattr(self, "_gripper_schedule_completion_succeeded", False)):
            return True
        state = getattr(self, "_pick_place_sequence", None)
        if not isinstance(state, dict):
            return False
        if config_bool(state.get("task10_drawer_ik_enabled", False)):
            final_result = state.get("task10_drawer_final_result")
            return (
                str(state.get("stage", "")) == "done"
                and isinstance(final_result, dict)
                and bool(final_result.get("success", False))
            )
        if config_bool(state.get("task10_pedal_drop_ik_enabled", False)):
            final_place_result = state.get("task10_final_place_result")
            return (
                str(state.get("stage", "")) == "done"
                and isinstance(final_place_result, dict)
                and bool(final_place_result.get("success", False))
            )
        if config_bool(state.get("roundtrip_enabled", False)):
            return bool(state.get("roundtrip_success", False)) and str(state.get("stage", "")) == "roundtrip_done"
        stage = str(state.get("stage", ""))
        if not config_bool(state.get("pick_test_only", False)):
            final_place_result = state.get("final_place_result")
            return (
                stage == "done"
                and isinstance(final_place_result, dict)
                and bool(final_place_result.get("success", False))
            )
        success_stages = {
            "pick_test_done",
        }
        return bool(state.get("has_object", False)) and stage in success_stages

    def _groot_spatial_stage(self) -> tuple[str, bool]:
        state = getattr(self, "_pick_place_sequence", None)
        if not isinstance(state, dict):
            return "", False
        return str(state.get("stage", "")), bool(state.get("has_object", False))

    def _record_groot_spatial_rollout_step(self):
        if not getattr(self, "_groot_spatial_rollout_enabled", False):
            return
        if getattr(self, "_groot_spatial_rollout_closed", False):
            return

        self._groot_spatial_rollout_total_steps += 1
        if self._groot_spatial_rollout_total_steps % self._groot_spatial_rollout_every_n_steps != 0:
            return
        if (
            self._groot_spatial_rollout_max_steps > 0
            and len(self._groot_spatial_rollout_frames) >= self._groot_spatial_rollout_max_steps
        ):
            self._finalize_groot_spatial_rollout_recording(success=False, reason="max_steps")
            if self._parse_env_bool(os.environ.get("GROOT_SPATIAL_ROLLOUT_STOP_ON_MAX_STEPS"), False):
                self._stop_requested = True
            return

        stage, has_object = self._groot_spatial_stage()
        if not getattr(self, "_groot_spatial_rollout_started", True):
            if stage != getattr(self, "_groot_spatial_rollout_start_stage", ""):
                return
            self._groot_spatial_rollout_started = True
            logger.info(
                "GR00T spatial rollout reached configured start stage {}; recording begins now.",
                stage,
            )
        success_signal = self._groot_spatial_success_signal()
        frame: dict[str, Any] = {
            "timestamp_wall": np.asarray(time.time(), dtype=np.float64),
            "timer": np.asarray(getattr(self, "timer", 0), dtype=np.int64),
            "motion_tracking_timer": np.asarray(getattr(self, "_motion_tracking_timer", 0), dtype=np.int64),
            "motion_time_s": np.asarray(float(getattr(self, "motion_time", 0.0)), dtype=np.float32),
            "ref_motion_phase": np.asarray(float(getattr(self, "ref_motion_phase", 0.0)), dtype=np.float32),
            "dt": np.asarray(float(getattr(self, "dt", 0.0)), dtype=np.float32),
            "control_counter": self._groot_spatial_np(getattr(self, "control_counter", None)),
            "reasoning_time": self._groot_spatial_np(getattr(self, "reasoning_time", None)),
            "vla_submit_count": np.asarray(
                int(getattr(self, "_groot_spatial_vla_submit_count", 0)), dtype=np.int64
            ),
            "vla_receive_count": np.asarray(
                int(getattr(self, "_groot_spatial_vla_receive_count", 0)), dtype=np.int64
            ),
            "vla_control_latency_steps": np.asarray(
                int(getattr(self, "_groot_spatial_v2_latency_steps", -1)), dtype=np.int64
            ),
            "vla_wall_latency_s": np.asarray(
                float(getattr(self, "_groot_spatial_v2_wall_latency_s", float("nan"))),
                dtype=np.float64,
            ),
            "stage": stage,
            "has_object": np.asarray(has_object, dtype=np.bool_),
            "success_signal": np.asarray(success_signal, dtype=np.bool_),
            "root_pos": self._groot_spatial_np(getattr(self, "pos", None)),
            "root_quat_xyzw": self._groot_spatial_np(getattr(self, "quat", None)),
            "base_ang_vel": self._groot_spatial_np(getattr(self, "omega", None)),
            "projected_gravity": self._groot_spatial_np(getattr(self, "gvec", None)),
            "dof_pos": self._groot_spatial_np(getattr(self, "q", None)),
            "dof_vel": self._groot_spatial_np(getattr(self, "dq", None)),
            # Persist the exact current reference after all stand/freeze/task
            # overrides.  Task10 swaps MotionLib clips and resets/freezes its
            # timer between stages, so one metadata motion_file cannot
            # reconstruct the reference consumed by the controller.
            "ref_root_pos": self._groot_spatial_np(
                getattr(self, "ref_root_pos", None)
            ),
            "ref_root_quat_xyzw": self._groot_spatial_np(
                getattr(self, "ref_root_rot", None)
            ),
            "ref_dof_pos": self._groot_spatial_np(
                getattr(self, "ref_joint_pos", None)
            ),
            "policy_action_prev": self._groot_spatial_np(getattr(self, "act", None)),
            "local_key_rot": self._groot_spatial_np(self._get_obs_local_key_rot()),
            "future_dif_local_key_pos": self._groot_spatial_np(getattr(self, "_obs_future_dif_local_key_pos", None)),
            "future_local_key_pos": self._groot_spatial_np(getattr(self, "_obs_future_local_key_pos", None)),
            "future_local_key_rot": self._groot_spatial_np(getattr(self, "_obs_future_local_key_rot", None)),
            "future_ref_dof_pos": self._groot_spatial_np(getattr(self, "_obs_future_ref_dof_pos", None)),
            "future_ref_dof_vel": self._groot_spatial_np(getattr(self, "_obs_future_ref_dof_vel", None)),
            "body_pos_extend": self._groot_spatial_np(getattr(self, "rigid_body_pos_extend", None)),
            # This is observation-side proprioception.  Keep it separate from
            # extra_control_target_q, which is the reference/action label.
            "extra_control_q": self._groot_spatial_measured_extra_control_q(),
            "extra_control_target_q": self._groot_spatial_np(getattr(self, "extra_control_target_q", None)),
            "vla_raw_wrist_target_q": self._groot_spatial_np(
                getattr(self, "_groot_spatial_v2_raw_wrist_target", None)
            ),
            "vla_active_chunk_wrist_span_deg": self._groot_spatial_np(
                getattr(self, "_groot_spatial_v2_active_chunk_wrist_span_deg", None)
            ),
            "vla_active_chunk_wrist_max_velocity_rad_s": np.asarray(
                float(
                    getattr(
                        self,
                        "_groot_spatial_v2_active_chunk_wrist_max_velocity_rad_s",
                        float("nan"),
                    )
                ),
                dtype=np.float32,
            ),
            "gripper_closed": self._groot_spatial_np(
                getattr(self, "_groot_spatial_gripper_closed", np.zeros(2, dtype=np.float32))
            ),
            "extra_control_default_q": self._groot_spatial_np(getattr(self, "extra_control_default_q", None)),
            "extra_control_open_q": self._groot_spatial_np(getattr(self, "extra_control_open_q", None)),
            "extra_control_closed_q": self._groot_spatial_np(getattr(self, "extra_control_closed_q", None)),
        }

        object_state_getter = getattr(self, "get_groot_spatial_scene_object_state", None)
        object_state = object_state_getter() if callable(object_state_getter) else {}
        if object_state:
            for key, value in object_state.items():
                frame[str(key)] = self._groot_spatial_np(value, dtype=np.float64, flatten=False)
        elif getattr(self, "_groot_spatial_require_scene_object_state", False):
            raise RuntimeError(
                "GR00T rollout requires dynamic scene-object state, but no free-joint object was resolved."
            )

        obs_dict = getattr(self, "obs_buf_dict", {})
        for obs_key in ("actor_obs", "actor_obs_current", "actor_obs_past", "actor_obs_future"):
            obs_value = obs_dict.get(obs_key) if isinstance(obs_dict, dict) else None
            if obs_value is not None:
                frame[f"policy_{obs_key}"] = self._groot_spatial_np(obs_value)

        # Capture at every recorded timestep.  The spatial VLA controller only
        # refreshes its camera when it submits a new high-level request, and it
        # may be disabled entirely during scripted batch collection.  Reusing
        # that cache here therefore produced an episode-long frozen RGB stream.
        # The third-person renderer has a separate buffer and is never used as
        # the policy/rollout observation.
        image = None
        if getattr(self, "_groot_spatial_inline_ego_render_enabled", False):
            image_getter = getattr(self, "get_groot_spatial_latest_image", None)
            image = image_getter() if callable(image_getter) else None
        if image is not None:
            image_np = np.asarray(image)
            if image_np.ndim == 3 and image_np.shape[-1] == 3:
                frame["image_ego_view"] = np.array(image_np, dtype=np.uint8, copy=True)
        if "image_ego_view" not in frame and getattr(self, "_groot_spatial_require_ego_image", False):
            raise RuntimeError(
                "GR00T rollout requires ego RGB, but inline rendering is disabled. "
                "Render RGB offline from the shared MuJoCo replay instead."
            )

        self._groot_spatial_rollout_frames.append(frame)
        if success_signal and self._groot_spatial_rollout_flush_on_success:
            self._finalize_groot_spatial_rollout_recording(success=True, reason="grasp_success")

    def _finalize_groot_spatial_rollout_recording(self, success: Optional[bool], reason: str):
        if not getattr(self, "_groot_spatial_rollout_enabled", False):
            return
        if getattr(self, "_groot_spatial_rollout_closed", False):
            return

        frames = getattr(self, "_groot_spatial_rollout_frames", [])
        if not frames:
            self._groot_spatial_rollout_closed = True
            return
        if success is None:
            success = self._groot_spatial_success_signal()

        should_save = bool(success) or not getattr(self, "_groot_spatial_rollout_success_only", True)
        if len(frames) < self._groot_spatial_rollout_min_steps:
            should_save = False

        if not should_save:
            logger.info(
                "Discarding GR00T spatial rollout: "
                f"success={bool(success)}, reason={reason}, steps={len(frames)}"
            )
            self._groot_spatial_rollout_frames = []
            self._groot_spatial_rollout_closed = True
            return

        safe_reason = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(reason))[:80]
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename_stem = f"g1_spatial_rollout_{timestamp}_{safe_reason}_steps{len(frames):05d}"
        npz_path = self._groot_spatial_rollout_dir / f"{filename_stem}.npz"
        meta_path = self._groot_spatial_rollout_dir / f"{filename_stem}.json"

        save_arrays: dict[str, np.ndarray] = {}
        numeric_keys = sorted(
            key
            for frame in frames
            for key, value in frame.items()
            if key != "stage" and isinstance(value, np.ndarray)
        )
        numeric_keys = sorted(set(numeric_keys))
        for key in numeric_keys:
            template = next(np.asarray(frame[key]) for frame in frames if key in frame)
            fill_value = np.zeros_like(template)
            values: list[np.ndarray] = []
            mismatched_shapes: set[tuple[int, ...]] = set()
            for frame in frames:
                value = np.asarray(frame.get(key, fill_value))
                if value.shape != template.shape:
                    # Runtime fields can appear after the first VLA response
                    # (or change rank while a scene is being initialized).
                    # Keep the diagnostic episode serializable instead of
                    # losing the actual reset reason to np.stack().
                    if value.size == template.size:
                        value = value.reshape(template.shape)
                    else:
                        mismatched_shapes.add(tuple(value.shape))
                        value = fill_value
                values.append(value)
            if mismatched_shapes:
                logger.warning(
                    "GR00T rollout field %s had shape changes %s; "
                    "replaced incompatible frames with zeros using template %s",
                    key,
                    sorted(mismatched_shapes),
                    tuple(template.shape),
                )
            save_arrays[key] = np.stack(
                values,
                axis=0,
            )
        save_arrays["stage"] = np.asarray([str(frame["stage"]) for frame in frames], dtype="U64")

        keypoint_names = [
            self.rigid_body_names_extend[idx]
            for idx in getattr(self, "key_points_index", [])
            if 0 <= int(idx) < len(getattr(self, "rigid_body_names_extend", []))
        ]
        object_metadata_getter = getattr(self, "get_groot_spatial_scene_object_metadata", None)
        object_metadata = object_metadata_getter() if callable(object_metadata_getter) else {}
        pick_place_state = getattr(self, "_pick_place_sequence", None)
        if not isinstance(pick_place_state, dict):
            pick_place_state = {}
        metadata = {
            "schema": "g1_groot_spatial_rollout_ref_v2",
            "success": bool(success),
            "finalize_reason": str(reason),
            "num_steps": int(len(frames)),
            "vla_submit_count": int(getattr(self, "_groot_spatial_vla_submit_count", 0)),
            "vla_receive_count": int(getattr(self, "_groot_spatial_vla_receive_count", 0)),
            "dt": float(getattr(self, "dt", 0.0)),
            "record_every_n_steps": int(getattr(self, "_groot_spatial_rollout_every_n_steps", 1)),
            "record_start_stage": str(
                getattr(self, "_groot_spatial_rollout_start_stage", "")
            ),
            "task": self._groot_spatial_rollout_task,
            # Keep an explicit per-episode language field in addition to the
            # legacy task key.  The collector rejects an episode if this is
            # empty, and the exporter maps it to human.task_description.
            "language_prompt": self._groot_spatial_rollout_task,
            "scene_metadata_path": str(os.environ.get("SCENE_METADATA_PATH", "")),
            "runtime_model_xml_path": str(getattr(self, "_loaded_xml_path", "")),
            "robot_type": str(OmegaConf.select(self.cfg, "robot.asset.robot_type", default="")),
            "motion_file": str(OmegaConf.select(self.cfg, "robot.motion.motion_file", default="")),
            "future_ref_steps": int(OmegaConf.select(self.cfg, "obs.future_ref_steps", default=0)),
            "key_point_names": keypoint_names,
            "key_point_indices": [int(idx) for idx in getattr(self, "key_points_index", [])],
            "dof_names": list(getattr(self, "dof_names", [])),
            "extra_control_dof_names": list(getattr(self, "extra_control_dof_names", [])),
            "gripper_holding_effort": (
                self._gripper_hold_force.metadata()
                if getattr(self, "_gripper_hold_force", None) is not None else None
            ),
            "scene_object_names": list(object_metadata.get("scene_object_names", [])),
            "scene_object_joint_names": list(object_metadata.get("scene_object_joint_names", [])),
            "scene_articulated_joint_names": list(
                object_metadata.get("scene_articulated_joint_names", [])
            ),
            "scene_articulated_joint_body_names": list(
                object_metadata.get("scene_articulated_joint_body_names", [])
            ),
            "scene_articulated_joint_types": list(
                object_metadata.get("scene_articulated_joint_types", [])
            ),
            "ego_camera_name": "groot_ego_view",
            "contains_real_ego_rgb": "image_ego_view" in save_arrays,
            "recording_mode": (
                "inline_ego_rgb"
                if "image_ego_view" in save_arrays
                else "renderer_free_state_offline_render"
            ),
            "inline_ego_render_enabled": bool(
                getattr(self, "_groot_spatial_inline_ego_render_enabled", False)
            ),
            "offline_render_required": "image_ego_view" not in save_arrays,
            "contains_dynamic_scene_object_state": "scene_object_qpos" in save_arrays,
            "contains_dynamic_scene_object_pose": (
                "scene_object_xpos" in save_arrays
                and "scene_object_xquat_wxyz" in save_arrays
            ),
            "contains_dynamic_scene_articulated_state": (
                "scene_articulated_joint_qpos" in save_arrays
            ),
            "contains_dynamic_scene_articulated_pose": (
                "scene_articulated_body_xpos" in save_arrays
                and "scene_articulated_body_xquat_wxyz" in save_arrays
            ),
            "contains_synchronized_reference_state": all(
                key in save_arrays
                for key in (
                    "ref_root_pos",
                    "ref_root_quat_xyzw",
                    "ref_dof_pos",
                    "extra_control_target_q",
                )
            ),
            "pick_test_object_lift_m": float(pick_place_state.get("pick_test_lift_achieved_m", 0.0)),
            "pick_test_min_object_lift_m": float(pick_place_state.get("pick_test_min_object_lift_m", 0.0)),
            "pick_test_commanded_lift_m": float(pick_place_state.get("lift_height_m", 0.0)),
            "pick_test_lift_ik": pick_place_state.get("pick_test_lift_ik"),
            "pick_test_hand_lift_m": float(pick_place_state.get("pick_test_hand_lift_achieved_m", 0.0)),
            "pick_test_grasp_constraint": pick_place_state.get("pick_test_grasp_constraint"),
            "roundtrip_enabled": config_bool(pick_place_state.get("roundtrip_enabled", False)),
            "roundtrip_one_way_enabled": config_bool(
                pick_place_state.get("roundtrip_one_way_enabled", False)
            ),
            "roundtrip_pure_physics": config_bool(
                pick_place_state.get("roundtrip_pure_physics", False)
            ),
            "roundtrip_used_grasp_constraint": bool(
                pick_place_state.get("transport_grasp_constraint")
                or pick_place_state.get("pick_test_grasp_constraint")
            ),
            "roundtrip_physical_transport_transform": pick_place_state.get(
                "physical_transport_transform"
            ),
            "roundtrip_success": bool(pick_place_state.get("roundtrip_success", False)),
            "roundtrip_first_place_result": pick_place_state.get("roundtrip_first_place_result"),
            "roundtrip_return_place_result": pick_place_state.get("roundtrip_return_place_result"),
            "task10_full_sequence": (
                config_bool(
                    pick_place_state.get("task10_pedal_drop_ik_enabled", False)
                )
                or config_bool(
                    pick_place_state.get("task10_drawer_ik_enabled", False)
                )
            ),
            "task10_sequence_variant": (
                "handle_drawer"
                if config_bool(
                    pick_place_state.get("task10_drawer_ik_enabled", False)
                )
                else "pedal_lid"
            ),
            "task10_release_gate": pick_place_state.get("task10_release_gate"),
            "task10_final_place_result": pick_place_state.get("task10_final_place_result"),
            "task10_drawer_release_gate": pick_place_state.get(
                "task10_drawer_release_gate"
            ),
            "task10_drawer_final_result": pick_place_state.get(
                "task10_drawer_final_result"
            ),
            "task10_full_sequence_success": bool(
                str(pick_place_state.get("stage", "")) == "done"
                and (
                    (
                        isinstance(
                            pick_place_state.get("task10_drawer_final_result"), dict
                        )
                        and pick_place_state["task10_drawer_final_result"].get(
                            "success", False
                        )
                    )
                    or (
                        isinstance(
                            pick_place_state.get("task10_final_place_result"), dict
                        )
                        and pick_place_state["task10_final_place_result"].get(
                            "success", False
                        )
                    )
                )
            ),
            "gripper_schedule_completion_success": bool(
                getattr(self, "_gripper_schedule_completion_succeeded", False)
            ),
            "gripper_schedule_completion_result": getattr(
                self,
                "_gripper_schedule_completion_last_result",
                None,
            ),
            "action_label_source": (
                "Recorded after UpdateObs() and before policy_fn(), from the actual "
                "future reference fields consumed by the low-level policy."
            ),
            "reasoning_time_semantics": (
                "Training-aligned sampled interval between the previous command receive event and "
                "the command currently consumed by the low-level policy."
            ),
            "fields": {key: list(value.shape) for key, value in save_arrays.items()},
        }

        np.savez_compressed(npz_path, **save_arrays)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
            f.write("\n")

        logger.info(
            "Saved GR00T spatial rollout: "
            f"{npz_path} success={bool(success)} reason={reason} steps={len(frames)}"
        )
        self._groot_spatial_rollout_frames = []
        self._groot_spatial_rollout_closed = True
