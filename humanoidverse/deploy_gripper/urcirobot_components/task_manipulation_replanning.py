"""Focused task-manipulation mixin extracted from the public facade."""

from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation_common import *  # noqa: F401,F403

class TaskManipulationReplanningMixin:
    def _prepare_task10_drawer_nominal_manipulation(
        self,
        state: dict[str, Any],
        route_motion_file: str | Path,
        route_end_frame: int,
    ) -> bool:
        """Build/reuse drawer IK from Auto Route's fixed nominal endpoint."""

        planning_wall_start = time.time()
        try:
            from scripts.append_task10_drawer_ik_segment import (
                append_task10_drawer_ik_segment,
            )

            runtime_mjcf = Path(
                str(getattr(self, "_loaded_xml_path", ""))
            ).resolve()
            if not runtime_mjcf.is_file():
                raise FileNotFoundError(
                    "loaded runtime MJCF is unavailable for Task 10 drawer IK: "
                    f"{runtime_mjcf}"
                )

            route_motion_path = self._resolve_runtime_path(route_motion_file)
            route_bundle = joblib.load(route_motion_path)
            route_motion = route_bundle.get("constrained_motion")
            if not isinstance(route_motion, dict):
                raise ValueError(
                    f"invalid Task 10 route motion bundle: {route_motion_path}"
                )
            route_frames = int(np.asarray(route_motion["dof"]).shape[0])
            terminal_index = int(route_end_frame)
            if not 0 <= terminal_index < route_frames:
                raise ValueError(
                    "Task 10 nominal route endpoint is outside the generated motion: "
                    f"frame={terminal_index}, frames={route_frames}"
                )
            nominal_root_position = np.asarray(
                route_motion["root_trans_offset"][terminal_index], dtype=np.float64
            )
            nominal_root_quaternion_xyzw = np.asarray(
                route_motion["root_rot"][terminal_index], dtype=np.float64
            )
            nominal_policy_dof = np.asarray(
                route_motion["dof"][terminal_index], dtype=np.float64
            )
            extra_names = [
                str(name) for name in route_motion.get("extra_dof_names", [])
            ]
            nominal_extra = np.asarray(
                route_motion.get(
                    "extra_dof",
                    np.empty((route_frames, 0), dtype=np.float64),
                )[terminal_index],
                dtype=np.float64,
            )
            if nominal_extra.shape != (len(extra_names),):
                raise ValueError(
                    "Task 10 nominal route extra-DoF mapping is inconsistent: "
                    f"values={nominal_extra.shape}, names={len(extra_names)}"
                )
            extra_dof_by_name = {
                name: float(value)
                for name, value in zip(extra_names, nominal_extra, strict=True)
            }

            runtime_replan_cache_dir = state.get(
                "task10_drawer_runtime_replan_cache_dir"
            )
            cache_dir = self._resolve_runtime_path(
                runtime_replan_cache_dir
                or os.environ.get(
                    "TASK10_DRAWER_MANIPULATION_CACHE_DIR",
                    "data/kimodo_motions/g1/task10_drawer/cache",
                )
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            seed_path = cache_dir / "task10_drawer_nominal_endpoint_seed.pkl"
            motion_path = cache_dir / "task10_drawer_nominal_manipulation_scipy.pkl"
            manifest_path = cache_dir / "task10_drawer_nominal_manipulation_scipy.json"

            runtime_xml = runtime_mjcf.read_text(encoding="utf-8")
            normalized_runtime_xml = re.sub(
                r'file="[^"]*/runtime/metadata/task10_coke_bottle_upright\.obj"',
                'file="$TASK10_RUNTIME_BOTTLE"',
                runtime_xml,
            )
            config_keys = (
                "task10_drawer_finger_flick_enabled",
                "task10_drawer_reference_open_angle_rad",
                "task10_drawer_close_overshoot_fraction",
                "task10_drawer_left_open_pull_down_offset_m",
                "task10_drawer_left_flick_contact_height_m",
                "task10_drawer_left_flick_press_depth_m",
                "task10_drawer_left_flick_contact_inset_m",
                "task10_drawer_left_flick_follow_inset_m",
                "task10_drawer_left_flick_pre_backoff_m",
                "task10_drawer_left_flick_open_hold_inset_m",
                "task10_drawer_left_flick_open_hold_lift_m",
                "task10_drawer_left_flick_open_hold_lateral_release_m",
                "task10_drawer_left_flick_lateral_offset_m",
                "task10_drawer_left_flick_target_bias_xyz",
                "task10_drawer_handle_crouch_m",
                "task10_drawer_left_flick_safe_withdraw_inset_m",
                "task10_drawer_left_flick_safe_withdraw_height_m",
                "task10_drawer_left_flick_safe_lift_height_m",
                "task10_drawer_left_flick_clearance_backoff_m",
                "task10_drawer_left_flick_clearance_height_m",
                "task10_drawer_left_prehandle_frames",
                "task10_drawer_left_flick_safe_lift_frames",
                "task10_drawer_left_flick_safe_lift_hold_frames",
                "task10_drawer_left_handle_frames",
                "task10_drawer_left_grasp_hold_frames",
                "task10_drawer_left_flick_feedback_hold_frames",
                "task10_drawer_left_pull_mid_frames",
                "task10_drawer_left_pull_open_frames",
                "task10_drawer_open_contact_hold_frames",
                "task10_drawer_open_hold_frames",
                "task10_drawer_left_clear_after_open_frames",
                "task10_drawer_left_clear_stable_hold_frames",
                "task10_drawer_right_preplace_frames",
                "task10_drawer_right_place_frames",
                "task10_drawer_right_release_hold_frames",
                "task10_drawer_terminal_hold_frames",
                "task10_drawer_pre_manipulation_hold_frames",
                "task10_drawer_post_release_stable_hold_frames",
                "task10_drawer_reverse_end_hold_frames",
                "task10_drawer_left_index_retract_fraction",
                "task10_drawer_right_place_interaction_offset_m",
                "task10_drawer_right_place_lateral_offset_m",
                "task10_drawer_right_place_height_offset_m",
                "task10_drawer_right_place_world_x_rotation_deg",
                "task10_drawer_right_place_rotation_weight",
                "task10_drawer_ik_max_root_translation_m",
                "task10_drawer_ik_max_root_yaw_rad",
                "task10_drawer_ik_max_nfev",
            )
            cache_signature = {
                "schema": "task10_drawer_nominal_manipulation_cache_v1",
                "backend": os.environ.get("TASK10_STAGED_IK_BACKEND", "scipy"),
                "runtime_model_sha256": hashlib.sha256(
                    normalized_runtime_xml.encode("utf-8")
                ).hexdigest(),
                "appender_sha256": hashlib.sha256(
                    (REPO_ROOT
                     / "scripts/append_task10_drawer_ik_segment.py").read_bytes()
                ).hexdigest(),
                "nominal_root_position": nominal_root_position.tolist(),
                "nominal_root_quaternion_xyzw": (
                    nominal_root_quaternion_xyzw.tolist()
                ),
                "nominal_policy_dof": nominal_policy_dof.tolist(),
                "nominal_extra_dof_names": extra_names,
                "nominal_extra_dof": nominal_extra.tolist(),
                "drawer_config": {key: state.get(key) for key in config_keys},
                "left_flick_target_rotation_wxyz": os.environ.get(
                    "TASK10_DRAWER_LEFT_FLICK_TARGET_ROTATION_WXYZ", ""
                ),
                "left_flick_rotation_weight": os.environ.get(
                    "TASK10_DRAWER_LEFT_FLICK_ROTATION_WEIGHT", "8.0"
                ),
                "retained_left_posture_path": os.environ.get(
                    "TASK10_DRAWER_RETAINED_LEFT_POSTURE_PATH", ""
                ),
                "retained_left_posture_tolerance_rad": os.environ.get(
                    "TASK10_DRAWER_RETAINED_LEFT_POSTURE_TOLERANCE_RAD", "0.18"
                ),
            }
            scipy_seed_motion_text = os.environ.get(
                "TASK10_DRAWER_SCIPY_STAGE_SEED_MOTION", ""
            ).strip()
            if scipy_seed_motion_text:
                scipy_seed_motion_path = self._resolve_runtime_path(
                    scipy_seed_motion_text
                )
                cache_signature["scipy_stage_seed_motion"] = str(
                    scipy_seed_motion_path
                )
                cache_signature["scipy_stage_seed_motion_sha256"] = (
                    hashlib.sha256(
                        scipy_seed_motion_path.read_bytes()
                    ).hexdigest()
                )
            if manifest_path.is_file() and motion_path.is_file():
                cached_manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
                if cached_manifest.get("signature") == cache_signature:
                    state["task10_drawer_cached_manipulation_motion_file"] = str(
                        motion_path
                    )
                    state["task10_drawer_ik_summary"] = cached_manifest.get(
                        "drawer_ik_summary"
                    )
                    state["task10_drawer_manipulation_cache_hit"] = True
                    logger.info(
                        "Reusing cached Task 10 drawer manipulation from the "
                        "fixed Auto Route endpoint: {}.",
                        motion_path,
                    )
                    return True

            seed_summary = build_live_state_motion_seed(
                route_motion_path,
                seed_path,
                root_position=nominal_root_position,
                root_quaternion_xyzw=nominal_root_quaternion_xyzw,
                policy_dof=nominal_policy_dof,
                extra_dof_by_name=extra_dof_by_name,
                mjcf_path=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
            )
            logger.info(
                "Planning reusable Task 10 drawer manipulation from Auto Route's "
                "fixed nominal endpoint: frame={}, root={}.",
                terminal_index,
                np.round(nominal_root_position, 4).tolist(),
            )
            drawer_summary = append_task10_drawer_ik_segment(
                seed_path,
                runtime_mjcf=runtime_mjcf,
                output_path=motion_path,
                finger_flick_enabled=config_bool(
                    state.get("task10_drawer_finger_flick_enabled", False)
                ),
                drawer_open_angle_rad=float(
                    state.get("task10_drawer_reference_open_angle_rad", 1.48)
                ),
                drawer_close_overshoot_fraction=float(
                    state.get("task10_drawer_close_overshoot_fraction", 0.35)
                ),
                left_open_pull_down_offset_m=float(
                    state.get("task10_drawer_left_open_pull_down_offset_m", 0.005)
                ),
                left_flick_contact_height_m=float(
                    state.get("task10_drawer_left_flick_contact_height_m", 0.055)
                ),
                left_flick_press_depth_m=float(
                    state.get("task10_drawer_left_flick_press_depth_m", 0.030)
                ),
                left_flick_contact_inset_m=float(
                    state.get("task10_drawer_left_flick_contact_inset_m", 0.025)
                ),
                left_flick_follow_inset_m=float(
                    state.get("task10_drawer_left_flick_follow_inset_m", 0.025)
                ),
                left_flick_pre_backoff_m=float(
                    state.get("task10_drawer_left_flick_pre_backoff_m", 0.140)
                ),
                left_flick_open_hold_inset_m=float(
                    state.get("task10_drawer_left_flick_open_hold_inset_m", 0.0)
                ),
                left_flick_open_hold_lift_m=float(
                    state.get("task10_drawer_left_flick_open_hold_lift_m", 0.040)
                ),
                left_flick_open_hold_lateral_release_m=float(
                    state.get(
                        "task10_drawer_left_flick_open_hold_lateral_release_m",
                        0.100,
                    )
                ),
                left_flick_lateral_offset_m=float(
                    state.get("task10_drawer_left_flick_lateral_offset_m", 0.0)
                ),
                left_flick_target_bias_xyz=np.asarray(
                    state.get(
                        "task10_drawer_left_flick_target_bias_xyz",
                        [0.0, 0.0, 0.0],
                    ),
                    dtype=np.float64,
                ),
                handle_crouch_m=float(
                    state.get("task10_drawer_handle_crouch_m", 0.04)
                ),
                left_flick_safe_withdraw_inset_m=float(
                    state.get(
                        "task10_drawer_left_flick_safe_withdraw_inset_m", 0.030
                    )
                ),
                left_flick_safe_withdraw_height_m=float(
                    state.get(
                        "task10_drawer_left_flick_safe_withdraw_height_m", 0.080
                    )
                ),
                left_flick_safe_lift_height_m=float(
                    state.get("task10_drawer_left_flick_safe_lift_height_m", 0.200)
                ),
                left_flick_clearance_backoff_m=float(
                    state.get(
                        "task10_drawer_left_flick_clearance_backoff_m", 0.11
                    )
                ),
                left_flick_clearance_height_m=float(
                    state.get(
                        "task10_drawer_left_flick_clearance_height_m", 0.10
                    )
                ),
                left_prehandle_frames=int(
                    state.get("task10_drawer_left_prehandle_frames", 45)
                ),
                left_flick_safe_lift_frames=int(
                    state.get("task10_drawer_left_flick_safe_lift_frames", 60)
                ),
                left_flick_safe_lift_hold_frames=int(
                    state.get("task10_drawer_left_flick_safe_lift_hold_frames", 60)
                ),
                left_handle_frames=int(
                    state.get("task10_drawer_left_handle_frames", 30)
                ),
                left_grasp_hold_frames=int(
                    state.get("task10_drawer_left_grasp_hold_frames", 60)
                ),
                left_flick_feedback_hold_frames=int(
                    state.get("task10_drawer_left_flick_feedback_hold_frames", 120)
                ),
                left_pull_mid_frames=int(
                    state.get("task10_drawer_left_pull_mid_frames", 45)
                ),
                left_pull_open_frames=int(
                    state.get("task10_drawer_left_pull_open_frames", 45)
                ),
                drawer_open_contact_hold_frames=int(
                    state.get("task10_drawer_open_contact_hold_frames", 60)
                ),
                drawer_open_hold_frames=int(
                    state.get("task10_drawer_open_hold_frames", 60)
                ),
                left_clear_after_open_frames=int(
                    state.get("task10_drawer_left_clear_after_open_frames", 45)
                ),
                left_clear_stable_hold_frames=int(
                    state.get("task10_drawer_left_clear_stable_hold_frames", 60)
                ),
                right_preplace_frames=int(
                    state.get("task10_drawer_right_preplace_frames", 45)
                ),
                right_place_frames=int(
                    state.get("task10_drawer_right_place_frames", 60)
                ),
                right_release_hold_frames=int(
                    state.get("task10_drawer_right_release_hold_frames", 45)
                ),
                terminal_hold_frames=int(
                    state.get("task10_drawer_terminal_hold_frames", 30)
                ),
                pre_manipulation_hold_frames=int(
                    state.get("task10_drawer_pre_manipulation_hold_frames", 0)
                ),
                post_release_stable_hold_frames=int(
                    state.get(
                        "task10_drawer_post_release_stable_hold_frames", 75
                    )
                ),
                close_end_hold_frames=int(
                    state.get("task10_drawer_reverse_end_hold_frames", 30)
                ),
                left_index_retract_fraction=float(
                    state.get(
                        "task10_drawer_left_index_retract_fraction", 0.65
                    )
                ),
                right_place_interaction_offset_m=float(
                    state.get(
                        "task10_drawer_right_place_interaction_offset_m", -0.11
                    )
                ),
                right_place_lateral_offset_m=float(
                    state.get("task10_drawer_right_place_lateral_offset_m", 0.12)
                ),
                right_place_height_offset_m=float(
                    state.get("task10_drawer_right_place_height_offset_m", 0.12)
                ),
                right_place_world_x_rotation_deg=float(
                    state.get(
                        "task10_drawer_right_place_world_x_rotation_deg", -90.0
                    )
                ),
                right_place_rotation_weight=float(
                    state.get("task10_drawer_right_place_rotation_weight", 6.0)
                ),
                max_root_translation_m=float(
                    state.get("task10_drawer_ik_max_root_translation_m", 0.08)
                ),
                max_root_yaw_rad=float(
                    state.get("task10_drawer_ik_max_root_yaw_rad", 0.04)
                ),
                max_nfev=int(state.get("task10_drawer_ik_max_nfev", 360)),
                continuity_source_motion=None,
                continuity_frames=0,
                start_hold_frames=0,
            )
            manifest_path.write_text(
                json.dumps(
                    {
                        "signature": cache_signature,
                        "seed_summary": seed_summary,
                        "drawer_ik_summary": drawer_summary,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            state["task10_drawer_nominal_seed_summary"] = seed_summary
            state["task10_drawer_ik_summary"] = drawer_summary
            state["task10_drawer_cached_manipulation_motion_file"] = str(
                motion_path
            )
            state["task10_drawer_manipulation_cache_hit"] = False
            elapsed = time.time() - planning_wall_start
            logger.info(
                "Cached reusable Task 10 drawer manipulation from the fixed "
                "Auto Route endpoint: backend={}, source_frames={}, "
                "manipulation_frames={}, wall_time={:.3f}s, motion={}.",
                drawer_summary.get("staged_ik_backend"),
                drawer_summary.get("source_frames"),
                drawer_summary.get("appended_manipulation_frames"),
                elapsed,
                motion_path,
            )
            return True
        except Exception as exc:
            logger.exception(
                "Could not prepare reusable Task 10 drawer manipulation: {}",
                exc,
            )
            return False

    def _start_task10_drawer_sequential_manipulation(
        self,
        state: dict[str, Any],
    ) -> bool:
        """Switch from completed Auto Route to the cached nominal manipulation."""

        if config_bool(
            state.get("task10_drawer_sequential_manipulation_started", False)
        ):
            return True
        try:
            motion_value = state.get(
                "task10_drawer_cached_manipulation_motion_file"
            )
            if not motion_value:
                raise ValueError("cached drawer manipulation motion is unavailable")
            motion_path = self._resolve_runtime_path(motion_value)
            if not motion_path.is_file():
                raise FileNotFoundError(motion_path)
            state["task10_drawer_sequential_manipulation_started"] = True
            state["place_motion_file"] = str(motion_path)
            self.replace_active_motion(motion_path)
            self._force_stand_reference = False
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            if "ref_motion_phase" in self.history_handler.history.keys():
                self.history_handler.history["ref_motion_phase"] *= 0
            logger.info(
                "Started cached Task 10 drawer manipulation after completing "
                "Auto Route: motion={}, nominal_endpoint_seed=True, cache_hit={}.",
                motion_path,
                state.get("task10_drawer_manipulation_cache_hit"),
            )
            return True
        except Exception as exc:
            state["task10_drawer_sequential_manipulation_started"] = False
            logger.exception(
                "Could not start cached Task 10 drawer manipulation: {}", exc
            )
            return False

    def _task10_drawer_handle_feedback_checkpoint(
        self,
        state: dict[str, Any],
    ) -> str:
        """Gate and, when needed, rebuild drawer IK from the current ref.

        The physical fingertip is used only to measure the Cartesian tracking
        residual. A replacement fixed-root MotionLib reference starts from the
        current reference frame and adds that residual to the authored handle
        targets; MuJoCo and object state are never edited.
        """

        if config_bool(state.get("phase_keypoint_runtime_enabled", False)) or config_bool(
            os.environ.get("G1_INTERACTIVE_BINDING_COMPENSATION_ONLY", False)
        ):
            logger.warning(
                "Skipped legacy Task10 drawer-handle compensation: interactive "
                "IK phase bindings are the only rollout compensation authority."
            )
            return "passed"

        if not config_bool(
            os.environ.get("TASK10_DRAWER_HANDLE_REPLAN_ENABLED", True)
        ):
            return "passed"
        if config_bool(state.get("task10_drawer_handle_gate_passed", False)):
            return "passed"
        summary = state.get("task10_drawer_ik_summary")
        ranges = summary.get("stage_ranges") if isinstance(summary, dict) else None
        hold_range = (
            ranges.get("left_flick_feedback_hold")
            if isinstance(ranges, dict)
            else None
        )
        if not isinstance(hold_range, list) or len(hold_range) != 2:
            return "pending"
        checkpoint_offset = max(
            1,
            int(
                os.environ.get(
                    "TASK10_DRAWER_HANDLE_REPLAN_CHECKPOINT_HOLD_FRAMES", "30"
                )
            ),
        )
        checkpoint_frame = min(
            int(hold_range[1]) - 1,
            int(hold_range[0]) + checkpoint_offset,
        )
        motion_file = self._resolve_runtime_path(state["place_motion_file"])
        bundle = joblib.load(motion_file)
        motion = bundle.get("constrained_motion")
        if not isinstance(motion, dict):
            raise ValueError(f"invalid drawer feedback motion: {motion_file}")
        frame_count = int(np.asarray(motion["dof"]).shape[0])
        frame = min(
            frame_count - 1,
            max(0, int(np.floor(float(self.motion_time) * 50.0 + 1.0e-6))),
        )
        if frame < checkpoint_frame:
            return "pending"

        runtime_mjcf = Path(str(getattr(self, "_loaded_xml_path", ""))).resolve()
        probe_model = mujoco.MjModel.from_xml_path(str(runtime_mjcf))
        probe_data = mujoco.MjData(probe_model)
        root_joint = mujoco.mj_name2id(
            probe_model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
        )
        site_name = "task10_left_index_fingertip_site"
        site_id = mujoco.mj_name2id(
            probe_model, mujoco.mjtObj.mjOBJ_SITE, site_name
        )
        live_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, site_name
        )
        if min(root_joint, site_id, live_site_id) < 0:
            raise RuntimeError("drawer handle feedback sites are unavailable")
        root_qadr = int(probe_model.jnt_qposadr[root_joint])
        root_position = np.asarray(
            motion["root_trans_offset"][frame], dtype=np.float64
        )
        root_quat_xyzw = np.asarray(motion["root_rot"][frame], dtype=np.float64)
        root_quat_xyzw /= float(np.linalg.norm(root_quat_xyzw))
        probe_data.qpos[:] = probe_model.qpos0
        probe_data.qpos[root_qadr : root_qadr + 3] = root_position
        probe_data.qpos[root_qadr + 3 : root_qadr + 7] = root_quat_xyzw[[3, 0, 1, 2]]
        policy_q = np.asarray(motion["dof"][frame], dtype=np.float64)
        for name, value in zip(self.dof_names, policy_q, strict=True):
            joint_id = mujoco.mj_name2id(
                probe_model, mujoco.mjtObj.mjOBJ_JOINT, str(name)
            )
            if joint_id >= 0:
                probe_data.qpos[int(probe_model.jnt_qposadr[joint_id])] = float(value)
        extra_names = [str(name) for name in motion.get("extra_dof_names", [])]
        extra_values = np.asarray(
            motion.get("extra_dof", np.empty((frame_count, 0)))[frame],
            dtype=np.float64,
        )
        for name, value in zip(extra_names, extra_values, strict=True):
            joint_id = mujoco.mj_name2id(
                probe_model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            if joint_id >= 0:
                probe_data.qpos[int(probe_model.jnt_qposadr[joint_id])] = float(value)
        mujoco.mj_forward(probe_model, probe_data)
        reference_site = np.asarray(probe_data.site_xpos[site_id], dtype=np.float64)
        actual_site = np.asarray(self.data.site_xpos[live_site_id], dtype=np.float64)
        current_target_bias = np.asarray(
            state.get(
                "task10_drawer_left_flick_target_bias_xyz", [0.0, 0.0, 0.0]
            ),
            dtype=np.float64,
        )
        # The retry delta is always measured in physical task space: desired
        # handle contact minus the current physical fingertip.  Subtract the
        # bias already authored into this iteration before measuring it, so a
        # prior correction is never counted twice.
        physical_handle_target = reference_site - current_target_bias
        residual = physical_handle_target - actual_site
        error_m = float(np.linalg.norm(residual))
        tolerance_m = float(
            os.environ.get("TASK10_DRAWER_HANDLE_REPLAN_TOLERANCE_M", "0.020")
        )
        drawer_joint = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "task10_trash_drawer_hinge",
        )
        drawer_angle = (
            float(self.data.qpos[int(self.model.jnt_qposadr[drawer_joint])])
            if drawer_joint >= 0
            else 0.0
        )
        contact_onset_angle = float(
            os.environ.get(
                "TASK10_DRAWER_HANDLE_CONTACT_MIN_ANGLE_RAD", "0.020"
            )
        )
        physical_contact_onset = drawer_angle >= contact_onset_angle
        if error_m <= tolerance_m or physical_contact_onset:
            state["task10_drawer_handle_gate_passed"] = True
            state["task10_drawer_handle_gate"] = {
                "reference_site_world": reference_site.tolist(),
                "physical_handle_target_world": physical_handle_target.tolist(),
                "actual_site_world": actual_site.tolist(),
                "error_m": error_m,
                "tolerance_m": tolerance_m,
                "attempts": int(state.get("task10_drawer_handle_replan_count", 0)),
                "drawer_angle_rad": drawer_angle,
                "contact_onset_angle_rad": contact_onset_angle,
                "physical_contact_onset": physical_contact_onset,
            }
            logger.info(
                "Task 10 drawer fingertip gate passed: error={:.4f}/{:.4f}m, "
                "drawer={:.4f}/{:.4f}rad, attempts={}.",
                error_m,
                tolerance_m,
                drawer_angle,
                contact_onset_angle,
                state["task10_drawer_handle_gate"]["attempts"],
            )
            return "passed"

        attempt = int(state.get("task10_drawer_handle_replan_count", 0)) + 1
        max_attempts = max(
            0,
            int(os.environ.get("TASK10_DRAWER_HANDLE_REPLAN_MAX_ATTEMPTS", "3")),
        )
        if attempt > max_attempts:
            state["task10_drawer_handle_gate"] = {
                "reference_site_world": reference_site.tolist(),
                "physical_handle_target_world": physical_handle_target.tolist(),
                "actual_site_world": actual_site.tolist(),
                "error_m": error_m,
                "tolerance_m": tolerance_m,
                "attempts": attempt - 1,
            }
            return "failed"

        max_step = float(
            os.environ.get("TASK10_DRAWER_HANDLE_REPLAN_MAX_STEP_M", "0.085")
        )
        # The fixed-root arm tracker can have a task-space response greater
        # than one at this configuration. Apply the profile's scalar
        # correction gain to the measured current-reference residual before
        # clipping it, so repeated full-IK solves converge instead of
        # alternating across the handle. This only changes the next IK
        # target; no joint-space or physical-state correction is applied.
        correction_gain = float(
            os.environ.get("TASK10_DRAWER_HANDLE_REPLAN_GAIN", "1.0")
        )
        if not 0.0 < correction_gain <= 1.0:
            raise ValueError(
                "TASK10_DRAWER_HANDLE_REPLAN_GAIN must be in (0, 1], got "
                f"{correction_gain}"
            )
        step = correction_gain * residual
        residual_norm = float(np.linalg.norm(step))
        if residual_norm > max_step > 0.0:
            step *= max_step / residual_norm
        cumulative = current_target_bias + step
        max_total = float(
            os.environ.get("TASK10_DRAWER_HANDLE_REPLAN_MAX_TOTAL_M", "0.140")
        )
        cumulative_norm = float(np.linalg.norm(cumulative))
        if cumulative_norm > max_total > 0.0:
            cumulative *= max_total / cumulative_norm

        output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
        replan_dir = output_dir / f"drawer_handle_replan_{attempt:02d}"
        replan_dir.mkdir(parents=True, exist_ok=True)
        seed_path = replan_dir / "current_reference_seed.pkl"
        extra_by_name = {
            name: float(value)
            for name, value in zip(extra_names, extra_values, strict=True)
        }
        build_live_state_motion_seed(
            motion_file,
            seed_path,
            root_position=root_position,
            root_quaternion_xyzw=root_quat_xyzw,
            policy_dof=policy_q,
            extra_dof_by_name=extra_by_name,
            policy_dof_names=[str(name) for name in self.dof_names],
            preserve_source_policy_dof_names=(),
            mjcf_path=(
                "humanoidverse/data/robots/g1/"
                "g1_23dof_lock_wrist_fitmotionONLY.xml"
            ),
        )
        simulation_time_before = float(self.data.time)
        state["task10_drawer_left_flick_target_bias_xyz"] = cumulative.tolist()
        state["task10_drawer_handle_replan_count"] = attempt
        state["task10_drawer_runtime_replan_cache_dir"] = str(replan_dir)
        state["task10_drawer_pre_manipulation_hold_frames"] = 0
        state["task10_drawer_sequential_manipulation_started"] = False
        if not self._prepare_task10_drawer_nominal_manipulation(state, seed_path, 0):
            return "failed"
        if abs(float(self.data.time) - simulation_time_before) > 1.0e-12:
            raise RuntimeError("MuJoCo time advanced during drawer IK replanning")
        if not self._start_task10_drawer_sequential_manipulation(state):
            return "failed"
        state["task10_drawer_handle_gate_passed"] = False
        sidecar = {
            "schema": "task10_drawer_current_reference_handle_replan_v1",
            "attempt": attempt,
            "simulation_time_s": simulation_time_before,
            "source_motion": str(motion_file),
            "source_frame": frame,
            "reference_site_world": reference_site.tolist(),
            "physical_handle_target_world": physical_handle_target.tolist(),
            "actual_site_world": actual_site.tolist(),
            "reference_minus_actual_m": residual.tolist(),
            "correction_gain": correction_gain,
            "applied_step_m": step.tolist(),
            "cumulative_target_bias_m": cumulative.tolist(),
            "physical_state_modified": False,
        }
        (replan_dir / "feedback.json").write_text(
            json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "Replanned Task 10 drawer IK from the current reference: attempt={}, "
            "error={:.4f}m, step={}, cumulative={}, sim_time={:.6f}s.",
            attempt,
            error_m,
            np.round(step, 4).tolist(),
            np.round(cumulative, 4).tolist(),
            simulation_time_before,
        )
        return "replanned"

    def _start_pick_place_precontact_reference_hold(
        self,
        state: dict[str, Any],
        *,
        trigger_phase: float,
        output_name: str = "precontact_reference_hold.pkl",
        hold_frames_env: str = "ROUNDTRIP_OUTBOUND_PRECONTACT_HOLD_FRAMES",
        mark_precontact_complete: bool = True,
    ) -> bool:
        """Freeze at the current ref before its authored suffix touches an object.

        This is a reference-only settle segment.  It gives the trained tracker
        time to converge to the already-authored collision-safe frame before
        measuring the remaining fixed-root palm bias.  No simulator state is
        read back into the reference and MuJoCo time cannot advance here.
        """

        if (
            mark_precontact_complete
            and state.get("pickup_precontact_settle_completed", False)
        ):
            return True
        sim_time_before = float(self.data.time)
        try:
            from humanoidverse.deploy_gripper.roundtrip_motion import (
                build_live_state_motion_seed,
            )

            source_motion = state.get("approach_motion_file") or str(
                OmegaConf.select(self.cfg, "robot.motion.motion_file", default="")
            )
            source_motion_path = self._resolve_runtime_path(source_motion)
            source_bundle = joblib.load(source_motion_path)
            source_reference = source_bundle.get("constrained_motion")
            if not isinstance(source_reference, dict):
                raise ValueError(
                    "pre-contact hold source has no constrained_motion: "
                    f"{source_motion_path}"
                )
            source_dof = np.asarray(source_reference["dof"])
            source_frame_count = int(source_dof.shape[0])
            source_frame = int(
                np.clip(
                    round(float(trigger_phase) * max(0, source_frame_count - 1)),
                    0,
                    max(0, source_frame_count - 1),
                )
            )
            source_policy_names = [
                str(name)
                for name in source_reference.get("dof_names", self.dof_names)
            ]
            source_extra_names = [
                str(name)
                for name in source_reference.get("extra_dof_names", [])
            ]
            source_extra = np.asarray(
                source_reference.get(
                    "extra_dof", np.empty((source_frame_count, 0))
                )
            )
            extra_dof_by_name = {
                name: float(value)
                for name, value in zip(
                    source_extra_names,
                    source_extra[source_frame],
                    strict=True,
                )
            }
            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            hold_path = output_dir / str(output_name)
            seed_summary = build_live_state_motion_seed(
                source_motion_path,
                hold_path,
                root_position=np.asarray(
                    source_reference["root_trans_offset"][source_frame],
                    dtype=np.float64,
                ),
                root_quaternion_xyzw=np.asarray(
                    source_reference["root_rot"][source_frame],
                    dtype=np.float64,
                ),
                policy_dof=np.asarray(
                    source_reference["dof"][source_frame], dtype=np.float64
                ),
                extra_dof_by_name=extra_dof_by_name,
                policy_dof_names=source_policy_names,
                preserve_source_policy_dof_names=(),
                mjcf_path=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
            )
            hold_bundle = joblib.load(hold_path)
            hold_motion = hold_bundle["constrained_motion"]
            hold_frames = max(
                1,
                int(
                    os.environ.get(
                        hold_frames_env, "90"
                    )
                ),
            )
            for key, value in list(hold_motion.items()):
                values = np.asarray(value)
                if values.ndim >= 1 and int(values.shape[0]) == 1:
                    hold_motion[key] = np.repeat(
                        values, hold_frames + 1, axis=0
                    )
            joblib.dump(hold_bundle, hold_path, compress=3)
            sim_time_after = float(self.data.time)
            if abs(sim_time_after - sim_time_before) > 1.0e-12:
                raise RuntimeError(
                    "MuJoCo time advanced during pre-contact reference hold: "
                    f"{sim_time_before:.9f} -> {sim_time_after:.9f}"
                )
            if mark_precontact_complete:
                state["pickup_precontact_settle_completed"] = True
            summary_key = (
                "pickup_precontact_settle_summary"
                if mark_precontact_complete
                else "pickup_replan_close_hold_summary"
            )
            state[summary_key] = {
                "source_motion": str(source_motion_path),
                "source_reference_frame": source_frame,
                "trigger_phase": float(trigger_phase),
                "hold_frames": hold_frames,
                "motion_file": str(hold_path),
                "simulation_time_before_s": sim_time_before,
                "simulation_time_after_s": sim_time_after,
                "simulation_time_advanced_s": sim_time_after - sim_time_before,
                "seed": seed_summary,
                "physical_state_modified": False,
            }
            state["approach_motion_file"] = str(hold_path)
            self.set_gripper_state("open")
            self.replace_active_motion(hold_path)
            self._force_stand_reference = False
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            state["stage"] = "track_pick_motion"
            logger.warning(
                "Pre-contact current-reference hold ready at source frame {} "
                "for {} frames; MuJoCo remained frozen at t={:.6f}s.",
                source_frame,
                hold_frames,
                sim_time_after,
            )
            return True
        except Exception as exc:
            logger.exception(
                "Pre-contact current-reference hold failed with MuJoCo time "
                "delta {:.9f}s: {}",
                float(self.data.time) - sim_time_before,
                exc,
            )
            return False

    def _start_pick_place_palm_capture_replan(
        self,
        state: dict[str, Any],
        pick_target: dict[str, Any],
        *,
        failure_reason: str,
    ) -> bool:
        """Build a measured-state grasp correction without advancing MuJoCo.

        This is reference replanning, not an online Cartesian controller.  The
        current robot and object poses seed an independent fixed-root IK solve;
        after the synchronous solve completes, the trained policy tracks the
        replacement MotionLib reference, rechecks the palm-pocket gate, and
        may repeat this bounded process before physical closure.
        """

        if config_bool(state.get("phase_keypoint_runtime_enabled", False)):
            return self._start_phase_keypoint_grasp_compensation(
                state,
                failure_reason=failure_reason,
            )
        if config_bool(
            os.environ.get("G1_INTERACTIVE_BINDING_COMPENSATION_ONLY", False)
        ):
            logger.warning(
                "Rejected legacy palm compensation: the physical rollout "
                "allows only bindings authored in an interactive IK phase."
            )
            return False
        if not config_bool(
            os.environ.get("PICK_PLACE_PALM_REPLAN_ENABLED", False)
        ):
            return False
        max_attempts = max(
            0, int(os.environ.get("PICK_PLACE_PALM_REPLAN_MAX_ATTEMPTS", "1"))
        )
        previous_count = int(state.get("pickup_palm_replan_count", 0))
        if previous_count >= max_attempts:
            return False
        max_total_wall_s = max(
            0.0,
            float(
                os.environ.get(
                    "PICK_PLACE_PALM_REPLAN_MAX_TOTAL_WALL_S", "60.0"
                )
            ),
        )
        previous_wall_s = float(
            state.get("pickup_palm_replan_total_wall_s", 0.0)
        )
        if max_total_wall_s > 0.0 and previous_wall_s >= max_total_wall_s:
            logger.warning(
                "Palm-capture replanning wall-time budget exhausted: "
                "{:.3f}/{:.3f}s after {} attempts.",
                previous_wall_s,
                max_total_wall_s,
                previous_count,
            )
            return False

        replan_index = previous_count + 1
        # Consume the attempt before planning so an IK exception cannot create
        # an unbounded retry loop on the same physical state.
        state["pickup_palm_replan_count"] = replan_index
        sim_time_before = float(self.data.time)
        wall_start = time.monotonic()
        logger.warning(
            "Pausing MuJoCo at t={:.6f}s for palm-capture reference replan "
            "{}/{} after: {}",
            sim_time_before,
            replan_index,
            max_attempts,
            failure_reason,
        )

        try:
            from scripts.append_grasp_ik_motion_segment import (
                append_grasp_ik_motion_segment,
            )
            from scripts.solve_grasp_root_ik_g1 import (
                VLA_PICKER_DOF_NAMES,
                refine_grasp_ik_at_fixed_root,
            )
            from humanoidverse.deploy_gripper.motion_reference_postprocess import (
                G1_LOWER_BODY_JOINTS,
            )

            if not isinstance(pick_target, dict):
                raise ValueError("resolved pick target is unavailable")
            authored_pick_target = state.get("pickup_palm_replan_authored_target")
            if not isinstance(authored_pick_target, dict):
                locked_target = state.get("active_pick_target_locked")
                authored_pick_target = copy.deepcopy(
                    locked_target if isinstance(locked_target, dict) else pick_target
                )
                state["pickup_palm_replan_authored_target"] = copy.deepcopy(
                    authored_pick_target
                )
            live_object_position = self._get_pick_place_live_object_position(
                state["pick_object_target_name"], authored_pick_target
            )
            if live_object_position is None:
                raise ValueError("live object position is unavailable")
            live_object_position = np.asarray(
                live_object_position, dtype=np.float64
            )
            live_grasp_capture_position = (
                self._get_pick_place_live_grasp_capture_position(
                    state["pick_object_target_name"], authored_pick_target
                )
            )
            if live_grasp_capture_position is None:
                raise ValueError("live grasp capture position is unavailable")
            live_grasp_capture_position = np.asarray(
                live_grasp_capture_position, dtype=np.float64
            )

            target_quaternion_wxyz = resolve_target_world_quaternion_wxyz(
                authored_pick_target,
                position_source="grasp",
                point_role="center",
            )
            if target_quaternion_wxyz is None:
                raise ValueError("grasp-center orientation is unavailable")
            target_quaternion_wxyz = np.asarray(
                quat_normalize_wxyz(target_quaternion_wxyz), dtype=np.float64
            )

            authored_grasp_position = resolve_target_world_position(
                authored_pick_target,
                position_source="grasp",
                point_role="center",
            )
            authored_pregrasp_position = resolve_target_world_position(
                authored_pick_target,
                position_source="approach",
                point_role="center",
            )
            authored_object_position = np.asarray(
                authored_pick_target.get(
                    "object_world_position", live_object_position
                ),
                dtype=np.float64,
            )
            if (
                authored_object_position.shape != (3,)
                or not np.isfinite(authored_object_position).all()
            ):
                authored_object_position = live_object_position.copy()
            live_object_delta = live_object_position - authored_object_position
            preclose_bias_replan = bool(
                state.get("stage") == "close_gripper"
                and not state.get("gripper_close_latched", False)
            )
            if float(np.linalg.norm(live_object_delta)) > float(
                os.environ.get(
                    "PICK_PLACE_PALM_REPLAN_MAX_OBJECT_DRIFT_M", "0.020"
                )
            ):
                raise RuntimeError(
                    "bottle moved outside the live palm-replan capture region: "
                    f"drift={float(np.linalg.norm(live_object_delta)):.4f}m"
                )
            target_object_delta = (
                np.zeros(3, dtype=np.float64)
                if preclose_bias_replan
                else live_object_delta
            )
            if authored_grasp_position is None:
                desired_live_site_target = live_object_position.copy()
            else:
                desired_live_site_target = (
                    np.asarray(authored_grasp_position, dtype=np.float64)
                    + target_object_delta
                )
            if (
                authored_grasp_position is not None
                and authored_pregrasp_position is not None
            ):
                pregrasp_offset = np.asarray(
                    authored_pregrasp_position, dtype=np.float64
                ) - np.asarray(authored_grasp_position, dtype=np.float64)
            else:
                root_to_object_xy = live_object_position[:2] - np.asarray(
                    self.pos, dtype=np.float64
                )[:2]
                root_to_object_norm = float(np.linalg.norm(root_to_object_xy))
                if root_to_object_norm < 1.0e-8:
                    root_to_object_xy = np.asarray([1.0, 0.0], dtype=np.float64)
                else:
                    root_to_object_xy /= root_to_object_norm
                pregrasp_offset = np.asarray(
                    [-0.08 * root_to_object_xy[0],
                     -0.08 * root_to_object_xy[1],
                     0.02],
                    dtype=np.float64,
                )
            pregrasp_distance = float(np.linalg.norm(pregrasp_offset))
            if pregrasp_distance < 0.04 or pregrasp_distance > 0.18:
                if pregrasp_distance < 1.0e-8:
                    fallback_axis = np.asarray([-1.0, 0.0, 0.25], dtype=np.float64)
                    fallback_axis /= np.linalg.norm(fallback_axis)
                else:
                    fallback_axis = pregrasp_offset / pregrasp_distance
                pregrasp_offset = 0.08 * fallback_axis
            live_pregrasp_position = desired_live_site_target + pregrasp_offset

            source_motion = state.get("approach_motion_file") or str(
                OmegaConf.select(self.cfg, "robot.motion.motion_file", default="")
            )
            source_motion_path = self._resolve_runtime_path(source_motion)
            source_bundle = joblib.load(source_motion_path)
            source_reference = source_bundle.get("constrained_motion")
            if not isinstance(source_reference, dict):
                raise ValueError(
                    "palm replan source has no constrained_motion reference: "
                    f"{source_motion_path}"
                )
            reference_root_position = np.asarray(
                source_reference["root_trans_offset"][-1], dtype=np.float64
            ).copy()
            reference_root_quaternion_xyzw = np.asarray(
                source_reference["root_rot"][-1], dtype=np.float64
            ).copy()
            reference_root_quaternion_xyzw /= max(
                np.linalg.norm(reference_root_quaternion_xyzw), 1.0e-12
            )
            reference_root_yaw = float(
                sRot.from_quat(reference_root_quaternion_xyzw)
                .as_euler("xyz")[2]
            )
            live_root_position = np.asarray(self.pos, dtype=np.float64).copy()
            live_root_yaw = float(np.asarray(self.rpy, dtype=np.float64)[2])
            live_dof_by_name = {
                str(name): float(value)
                for name, value in zip(self.dof_names, np.asarray(self.q))
            }
            for dof_name in VLA_PICKER_DOF_NAMES:
                if dof_name in live_dof_by_name:
                    continue
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, str(dof_name)
                )
                if joint_id < 0:
                    raise ValueError(
                        f"live palm replan joint {dof_name!r} is unavailable"
                    )
                live_dof_by_name[dof_name] = float(
                    self.data.qpos[int(self.model.jnt_qposadr[joint_id])]
                )
            live_full_dof = np.asarray(
                [live_dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                dtype=np.float64,
            )
            gripper_side = str(state.get("gripper_side", "right")).lower()
            site_name = str(
                state.get("current_site_name", f"{gripper_side}_gripper_center")
            )
            live_site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, site_name
            )
            if live_site_id < 0:
                raise ValueError(f"live palm site {site_name!r} is unavailable")
            live_site_position = np.asarray(
                self.data.site_xpos[live_site_id], dtype=np.float64
            ).copy()
            live_site_xyzw = sRot.from_matrix(
                np.asarray(
                    self.data.site_xmat[live_site_id], dtype=np.float64
                ).reshape(3, 3)
            ).as_quat()
            live_site_quaternion_wxyz = live_site_xyzw[[3, 0, 1, 2]]
            reference_policy_names = [
                str(name)
                for name in source_reference.get("dof_names", self.dof_names)
            ]
            reference_policy_q = np.asarray(
                source_reference["dof"][-1], dtype=np.float64
            )
            reference_dof_by_name = dict(
                zip(reference_policy_names, reference_policy_q, strict=True)
            )
            reference_extra_names = [
                str(name)
                for name in source_reference.get("extra_dof_names", [])
            ]
            reference_extra_q = np.asarray(
                source_reference.get("extra_dof", np.empty((1, 0)))[-1],
                dtype=np.float64,
            )
            reference_dof_by_name.update(
                dict(
                    zip(
                        reference_extra_names,
                        reference_extra_q,
                        strict=True,
                    )
                )
            )
            reference_full_dof = np.asarray(
                [reference_dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                dtype=np.float64,
            )
            reference_fk_data = mujoco.MjData(self.model)
            reference_fk_data.qpos[:] = self.data.qpos
            robot_free_joint_id = next(
                (
                    joint_id
                    for joint_id in range(self.model.njnt)
                    if int(self.model.jnt_type[joint_id])
                    == int(mujoco.mjtJoint.mjJNT_FREE)
                    and int(self.model.jnt_qposadr[joint_id]) == 0
                ),
                None,
            )
            if robot_free_joint_id is None:
                raise ValueError("robot root free joint is unavailable for reference FK")
            root_qpos_adr = int(self.model.jnt_qposadr[robot_free_joint_id])
            reference_fk_data.qpos[
                root_qpos_adr : root_qpos_adr + 3
            ] = reference_root_position
            reference_fk_data.qpos[
                root_qpos_adr + 3 : root_qpos_adr + 7
            ] = reference_root_quaternion_xyzw[[3, 0, 1, 2]]
            for dof_name, dof_value in reference_dof_by_name.items():
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, dof_name
                )
                if joint_id < 0:
                    continue
                reference_fk_data.qpos[
                    int(self.model.jnt_qposadr[joint_id])
                ] = float(dof_value)
            mujoco.mj_forward(self.model, reference_fk_data)
            reference_site_position = np.asarray(
                reference_fk_data.site_xpos[live_site_id], dtype=np.float64
            ).copy()
            live_site_rotation = np.asarray(
                self.data.site_xmat[live_site_id], dtype=np.float64
            ).reshape(3, 3)
            reference_site_rotation = np.asarray(
                reference_fk_data.site_xmat[live_site_id], dtype=np.float64
            ).reshape(3, 3)
            target_site_rotation = quat_wxyz_to_matrix(
                target_quaternion_wxyz
            )
            palm_capture_local_target = np.asarray(
                [
                    float(
                        os.environ.get(
                            "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_X_M", "0.020"
                        )
                    ),
                    float(
                        os.environ.get(
                            "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Y_M", "-0.012"
                        )
                    ),
                    float(
                        os.environ.get(
                            "PICK_PLACE_PALM_CAPTURE_TARGET_LOCAL_Z_M", "0.005"
                        )
                    ),
                ],
                dtype=np.float64,
            )
            # The virtual grasp point lives inside the palm, not at the
            # right_gripper_center site origin. Compare the *physical* virtual
            # point against the live object capture center, then add that error
            # to the current reference virtual point. Convert the corrected
            # virtual target back to a site-origin target before re-solving IK.
            compensation_gain = float(
                os.environ.get("PICK_PLACE_PALM_REPLAN_BIAS_GAIN", "1.0")
            )
            max_compensation_m = max(
                1.0e-9,
                float(
                    os.environ.get(
                        "PICK_PLACE_PALM_REPLAN_MAX_COMPENSATION_M", "0.12"
                    )
                ),
            )
            compensation = current_reference_palm_compensation(
                live_site_position=live_site_position,
                live_site_rotation=live_site_rotation,
                reference_site_position=reference_site_position,
                reference_site_rotation=reference_site_rotation,
                live_object_capture_position=live_grasp_capture_position,
                palm_point_local=palm_capture_local_target,
                target_site_rotation=target_site_rotation,
                gain=compensation_gain,
                max_step_m=max_compensation_m,
            )
            live_virtual_grasp_position = compensation.live_virtual_position
            reference_virtual_grasp_position = (
                compensation.reference_virtual_position
            )
            measured_target_error = compensation.measured_target_error
            desired_physical_site_position = (
                compensation.desired_physical_site_position
            )
            raw_reference_compensation = (
                compensation.raw_reference_compensation
            )
            reference_compensation = compensation.applied_reference_compensation
            compensation_clipped = compensation.clipped
            compensated_pregrasp_position = (
                live_pregrasp_position + reference_compensation
            )
            corrected_reference_virtual_grasp_position = (
                compensation.corrected_reference_virtual_position
            )
            compensated_terminal_position = compensation.compensated_site_target
            ik_kwargs = {
                # Preserve the currently authored terminal root exactly.  The
                # measured pelvis is diagnostic only: changing root ref while
                # estimating a fixed-root hand bias invalidates that estimate.
                "root_position": reference_root_position,
                "root_yaw_rad": reference_root_yaw,
                "root_quaternion_xyzw": reference_root_quaternion_xyzw,
                "target_quaternion_wxyz": target_quaternion_wxyz,
                "target_site_name": site_name,
                "gripper_side": gripper_side,
                "max_waist_roll_rad": 0.05,
                "max_waist_pitch_rad": 0.45,
                "max_waist_yaw_rad": 0.30,
                "position_weight": 14.0,
                "rotation_weight": 2.5,
                "joint_regularization": 0.04,
                "waist_tilt_weight": 0.25,
                "max_nfev": 500,
                "ik_mjcf_path": str(getattr(self, "_loaded_xml_path", "")),
                # The physical root and all leg joints remain fixed.  Waist
                # joints belong to this upper-body IK atom and are needed to
                # preserve the validated palm-facing approach without an
                # abnormal wrist-only solution.
                "lock_waist_to_base": False,
            }
            pregrasp_ik_kwargs = dict(ik_kwargs)
            # The waypoint only opens and backs the hand away. Preserve the
            # measured hand orientation there; rotate toward the authored
            # grasp frame during the long terminal interpolation instead of
            # asking the waypoint solve to perform an abrupt wrist twist.
            pregrasp_ik_kwargs["target_quaternion_wxyz"] = (
                live_site_quaternion_wxyz
            )
            pregrasp_ik = None
            # A pre-close retry must stay on the current reference's redundant
            # IK branch. Seeding from the physical joints can choose a very
            # different elbow solution and sweep through the bottle even when
            # the Cartesian correction itself is small.
            terminal_base_dof = (
                reference_full_dof if preclose_bias_replan else live_full_dof
            )
            # A full retry begins from a collision-safe pregrasp waypoint.  A
            # pre-close bias correction is instead a separately capped local
            # nudge: replay showed that retreating the already-near hand could
            # sweep through and lift the wide Task3 bottle.
            if not preclose_bias_replan:
                pregrasp_ik = refine_grasp_ik_at_fixed_root(
                    base_dof=live_full_dof,
                    target_site_position=compensated_pregrasp_position,
                    **pregrasp_ik_kwargs,
                )
                terminal_base_dof = np.asarray(
                    pregrasp_ik["dof"], dtype=np.float64
                )
            terminal_ik = refine_grasp_ik_at_fixed_root(
                base_dof=terminal_base_dof,
                target_site_position=compensated_terminal_position,
                **ik_kwargs,
            )
            max_position_error_m = float(
                os.environ.get("PICK_PLACE_PALM_REPLAN_MAX_IK_ERROR_M", "0.020")
            )
            max_rotation_error_deg = float(
                os.environ.get(
                    "PICK_PLACE_PALM_REPLAN_MAX_IK_ROTATION_ERROR_DEG", "6.0"
                )
            )
            pregrasp_max_position_error_m = float(
                os.environ.get(
                    "PICK_PLACE_PALM_REPLAN_PREGRASP_MAX_IK_ERROR_M", "0.060"
                )
            )
            pregrasp_max_rotation_error_deg = float(
                os.environ.get(
                    "PICK_PLACE_PALM_REPLAN_PREGRASP_MAX_IK_ROTATION_ERROR_DEG",
                    "12.0",
                )
            )
            ik_gate_entries = [
                (
                    "terminal",
                    terminal_ik,
                    max_position_error_m,
                    max_rotation_error_deg,
                )
            ]
            if pregrasp_ik is not None:
                ik_gate_entries.insert(
                    0,
                    (
                        "pregrasp",
                        pregrasp_ik,
                        pregrasp_max_position_error_m,
                        pregrasp_max_rotation_error_deg,
                    ),
                )
            for label, result, position_gate, rotation_gate in ik_gate_entries:
                if (
                    float(result["position_error_m"]) > position_gate
                    or float(result["rotation_error_deg"])
                    > rotation_gate
                ):
                    raise RuntimeError(
                        f"{label} IK missed gate: "
                        f"position={float(result['position_error_m']):.4f}m, "
                        f"rotation={float(result['rotation_error_deg']):.2f}deg, "
                        f"gates={position_gate:.4f}m/{rotation_gate:.2f}deg"
                    )

            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            seed_path = output_dir / f"palm_capture_replan_{replan_index:02d}_seed.pkl"
            motion_path = output_dir / f"palm_capture_replan_{replan_index:02d}.pkl"
            summary_path = output_dir / f"palm_capture_replan_{replan_index:02d}.json"
            policy_dof_name_set = {str(name) for name in self.dof_names}
            extra_dof_by_name = {
                name: reference_dof_by_name[name]
                for name in VLA_PICKER_DOF_NAMES
                if name not in policy_dof_name_set
            }
            seed_summary = build_live_state_motion_seed(
                source_motion_path,
                seed_path,
                root_position=reference_root_position,
                root_quaternion_xyzw=reference_root_quaternion_xyzw,
                # A compensation motion starts from this iteration's current
                # reference, never from the measured joints.  The physical
                # state is used only to measure the Cartesian palm error.
                policy_dof=reference_policy_q,
                extra_dof_by_name=extra_dof_by_name,
                policy_dof_names=[str(name) for name in self.dof_names],
                preserve_source_policy_dof_names=G1_LOWER_BODY_JOINTS,
                mjcf_path=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
            )
            pregrasp_append = None
            terminal_source_path = seed_path
            if pregrasp_ik is not None:
                pregrasp_append = append_grasp_ik_motion_segment(
                    seed_path,
                    pregrasp_ik,
                    output_path=motion_path,
                    mjcf_path=(
                        "humanoidverse/data/robots/g1/"
                        "g1_23dof_lock_wrist_fitmotionONLY.xml"
                    ),
                    interp_frames=max(
                        1,
                        int(
                            os.environ.get(
                                "PICK_PLACE_PALM_REPLAN_PREGRASP_FRAMES", "90"
                            )
                        ),
                    ),
                    hold_frames=max(
                        0,
                        int(
                            os.environ.get(
                                "PICK_PLACE_PALM_REPLAN_PREGRASP_HOLD_FRAMES", "15"
                            )
                        ),
                    ),
                    refine_at_fixed_root=False,
                )
                terminal_source_path = motion_path
            terminal_append = append_grasp_ik_motion_segment(
                terminal_source_path,
                terminal_ik,
                output_path=motion_path,
                mjcf_path=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
                interp_frames=max(
                    1,
                    int(
                        os.environ.get(
                            (
                                "PICK_PLACE_PALM_REPLAN_PRECLOSE_FINAL_FRAMES"
                                if preclose_bias_replan
                                else "PICK_PLACE_PALM_REPLAN_FINAL_FRAMES"
                            ),
                            "60" if preclose_bias_replan else "120",
                        )
                    ),
                ),
                hold_frames=max(
                    0,
                    int(
                        os.environ.get(
                            (
                                "PICK_PLACE_PALM_REPLAN_PRECLOSE_FINAL_HOLD_FRAMES"
                                if preclose_bias_replan
                                else "PICK_PLACE_PALM_REPLAN_FINAL_HOLD_FRAMES"
                            ),
                            "20" if preclose_bias_replan else "30",
                        )
                    ),
                ),
                refine_at_fixed_root=False,
            )

            adjusted_target = copy.deepcopy(authored_pick_target)
            adjusted_target["grasp_world_position"] = (
                desired_live_site_target.tolist()
            )
            adjusted_target["grasp_center_world_position"] = (
                desired_live_site_target.tolist()
            )
            adjusted_target["approach_world_position"] = (
                live_pregrasp_position.tolist()
            )
            adjusted_target["approach_center_world_position"] = (
                live_pregrasp_position.tolist()
            )
            adjusted_target["pregrasp_world_position"] = (
                live_pregrasp_position.tolist()
            )
            adjusted_target["pregrasp_center_world_position"] = (
                live_pregrasp_position.tolist()
            )

            sim_time_after_planning = float(self.data.time)
            if abs(sim_time_after_planning - sim_time_before) > 1.0e-12:
                raise RuntimeError(
                    "MuJoCo time advanced during palm replan: "
                    f"{sim_time_before:.9f} -> {sim_time_after_planning:.9f}"
                )
            summary = {
                "status": "ready",
                "attempt": replan_index,
                "trigger": failure_reason,
                "simulation_time_before_s": sim_time_before,
                "simulation_time_after_s": sim_time_after_planning,
                "simulation_time_advanced_s": (
                    sim_time_after_planning - sim_time_before
                ),
                "wall_planning_time_s": time.monotonic() - wall_start,
                "total_wall_budget_s": max_total_wall_s,
                "live_root_position": live_root_position.tolist(),
                "live_root_yaw_rad": live_root_yaw,
                "preserved_reference_root_position": (
                    reference_root_position.tolist()
                ),
                "preserved_reference_root_yaw_rad": reference_root_yaw,
                "live_object_position": live_object_position.tolist(),
                "live_grasp_capture_position": (
                    live_grasp_capture_position.tolist()
                ),
                "palm_capture_local_target": palm_capture_local_target.tolist(),
                "desired_physical_site_position": (
                    desired_physical_site_position.tolist()
                ),
                "live_virtual_grasp_position": (
                    live_virtual_grasp_position.tolist()
                ),
                "reference_virtual_grasp_position": (
                    reference_virtual_grasp_position.tolist()
                ),
                "corrected_reference_virtual_grasp_position": (
                    corrected_reference_virtual_grasp_position.tolist()
                ),
                "authored_object_position": authored_object_position.tolist(),
                "live_object_delta_from_authored_m": live_object_delta.tolist(),
                "target_object_delta_applied_m": target_object_delta.tolist(),
                "preclose_bias_replan": preclose_bias_replan,
                "terminal_ik_seed_source": (
                    "source_reference_terminal"
                    if preclose_bias_replan
                    else "live_physical_state"
                ),
                "desired_live_site_target": desired_live_site_target.tolist(),
                "live_site_position": live_site_position.tolist(),
                "reference_site_position": reference_site_position.tolist(),
                "measured_site_tracking_bias_m": (
                    live_site_position - reference_site_position
                ).tolist(),
                "live_site_quaternion_wxyz": (
                    live_site_quaternion_wxyz.tolist()
                ),
                "live_pregrasp_position": live_pregrasp_position.tolist(),
                "measured_object_minus_virtual_grasp_error_m": (
                    measured_target_error.tolist()
                ),
                "measured_target_error_norm_m": float(
                    np.linalg.norm(measured_target_error)
                ),
                "reference_bias_compensation_gain": compensation_gain,
                "raw_reference_compensation_m": (
                    raw_reference_compensation.tolist()
                ),
                "applied_reference_compensation_m": (
                    reference_compensation.tolist()
                ),
                "reference_compensation_clipped": compensation_clipped,
                "reference_compensation_limit_m": max_compensation_m,
                "compensated_pregrasp_reference_position": (
                    compensated_pregrasp_position.tolist()
                ),
                "compensated_terminal_reference_position": (
                    compensated_terminal_position.tolist()
                ),
                "predicted_actual_terminal_position_under_constant_bias": (
                    desired_physical_site_position
                ).tolist(),
                "predicted_actual_terminal_error_m": (
                    np.zeros(3, dtype=np.float64)
                ).tolist(),
                "target_site_name": site_name,
                "root_locked": True,
                "waist_locked": False,
                "lower_body_reference_source": "original_motion_terminal_frame",
                "compensation_motion_seed_source": (
                    "current_source_reference_terminal"
                ),
                "simulation_state_modified": False,
                "seed": seed_summary,
                "pregrasp_ik": pregrasp_ik,
                "terminal_ik": terminal_ik,
                "pregrasp_append": pregrasp_append,
                "terminal_append": terminal_append,
                "motion_file": str(motion_path),
            }
            summary_path.write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            state["pickup_palm_replan_summary"] = summary
            state["pickup_palm_replan_total_wall_s"] = (
                previous_wall_s + float(summary["wall_planning_time_s"])
            )
            state["pickup_palm_replan_target"] = adjusted_target
            state["approach_motion_file"] = str(motion_path)
            state["active_pick_target_locked"] = None
            state["active_pick_object_pose_locked"] = None
            state["pickup_contact_consecutive_steps"] = 0
            state["pickup_last_contact_summary"] = None
            state["pickup_object_contact_trace"] = {}
            state["pickup_close_diagnostic_logged"] = False
            state["gripper_close_latched"] = False
            state["gripper_close_start_step"] = None
            state["gripper_terminal_preclose_started"] = False
            self._clear_pick_place_hand_phase()
            self.set_gripper_state("open")
            self.replace_active_motion(motion_path)
            self._force_stand_reference = False
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            state["stage"] = "track_pick_motion"
            logger.warning(
                "Palm-capture reference replan {} ready after {:.3f}s wall time; "
                "MuJoCo remained frozen at t={:.6f}s. Tracking {} before the "
                "second physical close.",
                replan_index,
                float(summary["wall_planning_time_s"]),
                sim_time_after_planning,
                motion_path,
            )
            return True
        except Exception as exc:
            sim_time_after_failure = float(self.data.time)
            failed_wall_s = time.monotonic() - wall_start
            state["pickup_palm_replan_total_wall_s"] = (
                previous_wall_s + failed_wall_s
            )
            state["pickup_palm_replan_summary"] = {
                "status": "failed",
                "attempt": replan_index,
                "trigger": failure_reason,
                "error": str(exc),
                "simulation_time_before_s": sim_time_before,
                "simulation_time_after_s": sim_time_after_failure,
                "simulation_time_advanced_s": (
                    sim_time_after_failure - sim_time_before
                ),
                "wall_planning_time_s": failed_wall_s,
                "total_wall_budget_s": max_total_wall_s,
            }
            logger.exception(
                "Palm-capture reference replan {} failed; MuJoCo time delta "
                "during planning was {:.9f}s: {}",
                replan_index,
                sim_time_after_failure - sim_time_before,
                exc,
            )
            return False
