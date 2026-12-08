"""RouteTransition behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class RouteTransitionMixin:
    def _begin_pick_place_place_planning(self, state: dict[str, Any]) -> None:
        """Freeze the carried posture and start building the second motion."""

        state["stage"] = "warmup_to_place"
        state["phase_runtime_start"] = int(self._motion_tracking_timer)
        state["place_planning_pause_started_wall_time"] = None
        state["place_planning_pause_finished_wall_time"] = None
        state["place_planning_pause_sim_time"] = None
        state["place_planning_pause_timer"] = None
        state["place_planning_pause_motion_timer"] = None
        state["place_planning_pause_logged"] = False
        self._force_stand_reference = False
        if config_bool(state.get("phase_keypoint_runtime_enabled", False)):
            try:
                place_indices = [
                    int(index)
                    for index in state.get(
                        "phase_keypoint_place_phase_indices", []
                    )
                ]
                if not place_indices:
                    raise ValueError(
                        "phase-keypoint plan has no post-grasp spatial phase"
                    )
                phase_index = place_indices[0]
                summary = self._plan_phase_keypoint_runtime_motion(
                    state,
                    phase_index=phase_index,
                    source_motion_file=state["approach_motion_file"],
                )
                state["phase_keypoint_place_started"] = True
                state["phase_keypoint_current_place_phase_index"] = phase_index
                state["place_motion_file"] = summary["motion_file"]
                state["place_result"] = summary
                state["place_ready"] = True
                state["place_error"] = None
                state["place_user_approved"] = True
                logger.info(
                    "Task2 JIT full-body Phase {} is ready; the next update "
                    "will switch continuously from the closed-hand Phase-0 endpoint.",
                    phase_index,
                )
            except Exception as exc:
                logger.exception(
                    "Could not plan Task2 full-body Phase {}: {}",
                    phase_index if "phase_index" in locals() else "place",
                    exc,
                )
                state["place_error"] = str(exc)
            return
        if config_bool(state.get("task10_pedal_drop_ik_enabled", False)) or config_bool(
            state.get("task10_drawer_ik_enabled", False)
        ):
            live_dof = np.asarray(getattr(self, "q", []), dtype=np.float64)
            if live_dof.shape == (len(getattr(self, "dof_names", [])),):
                state["task10_place_start_continuity_live_dof"] = live_dof.copy()
            if (
                hasattr(self, "data")
                and len(getattr(self, "extra_control_qpos_indices", ())) >= 6
            ):
                state["task10_place_start_continuity_live_extra_dof"] = np.asarray(
                    self.data.qpos[
                        np.asarray(self.extra_control_qpos_indices[:6], dtype=np.int32)
                    ],
                    dtype=np.float64,
                ).copy()
            logger.info(
                "Captured live closed-loop joint state for the Task 10 place Auto Route seam."
            )
        if not self._freeze_latest_reference_motion():
            logger.warning(
                "No latest motion snapshot available when entering warmup_to_place; "
                "falling back to standing reference."
            )
            self._force_stand_reference = True
        runtime_scene_metadata = self._write_runtime_scene_metadata(
            state["scene_metadata_path"],
            output_tag=f"pick_place_place_attempt_{state['attempt_index']:03d}",
        )
        if config_bool(state.get("task10_pedal_drop_ik_enabled", False)) or config_bool(
            state.get("task10_drawer_ik_enabled", False)
        ):
            self._rebuild_task10_place_auto_route_from_live_endpoint(state)
        place_request_kwargs = self._build_place_motion_request_kwargs(
            state,
            runtime_scene_metadata,
        )
        state["place_request_kwargs"] = place_request_kwargs
        if not config_bool(state.get("defer_place_request", False)):
            self._start_motion_request_thread("place", place_request_kwargs)

    def _rebuild_task10_place_auto_route_from_live_endpoint(
        self,
        state: dict[str, Any],
    ) -> None:
        """Plan motion 2 from motion 1's real closed-loop terminal root pose."""

        constraints_value = state.get("place_constraints_override_path")
        if not constraints_value:
            raise RuntimeError(
                "Task 10 live place Auto Route requires place_constraints_override_path"
            )
        constraints_path = self._resolve_runtime_path(constraints_value)
        summary_path = constraints_path.with_suffix(".summary.json")
        metadata_path = self._resolve_runtime_path(state["scene_metadata_path"])
        live_position = np.asarray(getattr(self, "pos", []), dtype=np.float64)
        live_rpy = np.asarray(getattr(self, "rpy", []), dtype=np.float64)
        if live_position.shape[0] < 2 or live_rpy.shape[0] < 3:
            raise RuntimeError(
                f"Task 10 live root pose unavailable: pos={live_position}, rpy={live_rpy}"
            )
        goal = config_vec3(
            os.environ.get("TASK10_PLACE_AUTO_ROUTE_GOAL"),
            [1.45, -0.875, 2.70],
        )
        frame_count = int(state.get("place_num_frames_override") or 300)
        repo_root = REPO_ROOT
        python_executable = str(
            os.environ.get("TASK10_PREPARE_PYTHON")
            or os.environ.get("MOTION_REQUEST_PYTHON")
            or sys.executable
        )
        default_pose_path = str(
            os.environ.get(
                "MANUAL_ROUTE_DEFAULT_POSE_PATH",
                "data/g1_interactive_ik_projects/shared/manual_route_default_pose_g1.json",
            )
        )
        command = [
            python_executable,
            str(repo_root / "scripts/build_auto_route_constraints.py"),
            "--scene-metadata",
            str(metadata_path),
            "--start",
            str(float(live_position[0])),
            str(float(live_position[1])),
            str(float(live_rpy[2])),
            "--goal",
            str(float(goal[0])),
            str(float(goal[1])),
            str(float(goal[2])),
            "--output",
            str(constraints_path),
            "--summary-output",
            str(summary_path),
            "--frames",
            str(frame_count),
            "--default-pose-path",
            default_pose_path,
            "--target-object-name",
            str(state["place_object_target_name"]),
            "--gripper-side",
            str(state.get("gripper_side", "right")),
            "--carry-only",
            "--preserve-start-pose",
            "--terminal-body-facing-yaw-offset-rad",
            str(
                float(
                    os.environ.get(
                        "TASK10_PLACE_ROUTE_TERMINAL_BODY_FACING_YAW_OFFSET_RAD",
                        "0.0",
                    )
                )
            ),
            "--terminal-body-facing-hold-frames",
            str(
                int(
                    os.environ.get(
                        "TASK10_PLACE_ROUTE_TERMINAL_BODY_FACING_HOLD_FRAMES",
                        "0",
                    )
                )
            ),
            "--anchor-min-distance-m",
            "0.01",
        ]
        completed = subprocess.run(
            command,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=float(os.environ.get("TASK10_LIVE_AUTO_ROUTE_TIMEOUT_S", "180")),
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "Task 10 live place Auto Route failed: "
                f"returncode={completed.returncode}, stdout={completed.stdout!r}, "
                f"stderr={completed.stderr!r}"
            )
        route_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        manual_route_summary = route_summary.get(
            "manual_route_constraints", route_summary
        )
        route_root_end_frame = manual_route_summary.get(
            "manual_route_root_end_frame"
        )
        if route_root_end_frame is None:
            raise RuntimeError(
                "Task 10 live place Auto Route summary has no root-end frame"
            )
        state["place_constraints_override_path"] = str(constraints_path)
        state["task10_place_live_auto_route_start"] = [
            float(live_position[0]),
            float(live_position[1]),
            float(live_rpy[2]),
        ]
        state["task10_drawer_place_route_root_end_frame"] = int(
            route_root_end_frame
        )
        state["task10_drawer_place_route_summary_path"] = str(summary_path)
        state["task10_drawer_place_terminal_root_xy"] = [
            float(goal[0]),
            float(goal[1]),
        ]
        state["task10_drawer_place_terminal_root_yaw_rad"] = float(goal[2])
        logger.info(
            "Rebuilt Task 10 place Auto Route from motion-1 live endpoint: "
            "start=({:.4f},{:.4f},{:.4f}) goal=({:.4f},{:.4f},{:.4f}) "
            "frames={} route_end_frame={}.",
            float(live_position[0]),
            float(live_position[1]),
            float(live_rpy[2]),
            float(goal[0]),
            float(goal[1]),
            float(goal[2]),
            frame_count,
            int(route_root_end_frame),
        )

    def _roundtrip_grasp_reverse_boundary(
        self,
        state: dict[str, Any],
    ) -> tuple[int, int, str]:
        """Return the local IK start frame without including Auto Route walking."""
        approach_result = state.get("approach_result")
        if isinstance(approach_result, dict):
            append_summary = approach_result.get("post_walk_left_pick_ik_append")
            if not isinstance(append_summary, dict):
                append_summary = approach_result.get("local_approach_grasp_ik_append")
            if isinstance(append_summary, dict):
                retained_frames = int(append_summary.get("retained_generated_frames", 0))
                terminal_hold_frames = int(append_summary.get("appended_hold_frames", 0))
                if retained_frames < 1:
                    raise ValueError(
                        "round-trip grasp append summary has no retained route frames"
                    )
                return (
                    retained_frames - 1,
                    max(0, terminal_hold_frames),
                    "local_approach_ik_append",
                )

        source_motion_value = state.get("approach_motion_file")
        if source_motion_value:
            source_path = self._resolve_runtime_path(source_motion_value)
            if source_path.is_file():
                payload = joblib.load(source_path)
                motion = payload.get("constrained_motion", {})
                source = motion.get("source", {})
                if isinstance(source, dict) and bool(
                    source.get("sonic_navigation_offline", False)
                ):
                    navigation_frames = int(source.get("navigation_frames", 0))
                    if navigation_frames > 0:
                        return (
                            navigation_frames - 1,
                            max(
                                0,
                                int(state.get("approach_final_hold_frames", 20)),
                            ),
                            "sonic_navigation_source_metadata",
                        )

        constraints_candidates = (
            state.get("approach_constraints_file"),
            state.get("approach_constraints_override_path"),
            approach_result.get("constraints")
            if isinstance(approach_result, dict)
            else None,
        )
        for constraints_value in constraints_candidates:
            if not constraints_value:
                continue
            constraints_path = self._resolve_runtime_path(constraints_value)
            summary_path = constraints_path.with_suffix(".summary.json")
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            manual_summary = summary.get("manual_route_constraints", summary)
            route_end_frame = manual_summary.get("manual_route_root_end_frame")
            if route_end_frame is None:
                continue
            return (
                int(route_end_frame),
                max(0, int(state.get("approach_final_hold_frames", 20))),
                str(summary_path),
            )
        raise ValueError(
            "round-trip grasp recovery cannot locate the Auto Route terminal frame"
        )

    def _start_pick_place_post_grasp_reverse(self, state: dict[str, Any]) -> bool:
        """Reverse only terminal grasp IK while keeping the current table-side root."""

        source_motion = state.get("approach_motion_file")
        if not source_motion:
            logger.error("Post-grasp reverse requested without an approach motion file.")
            return False
        try:
            # Hydra changes the runtime working directory to the eval-log
            # directory. Resolve task scripts from this module's repository
            # root so the Task 10 reverse segment is importable there too.
            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.build_reversed_motion_segment import build_reversed_motion_segment

            source_path = self._resolve_runtime_path(source_motion)
            output_dir_value = state.get("kimodo_motion_dir")
            output_dir = (
                self._resolve_runtime_path(output_dir_value)
                if output_dir_value
                else source_path.parent
            )
            output_path = output_dir / (
                f"pick_place_pick_{int(state.get('attempt_index', 0)):03d}_post_grasp_reverse.pkl"
            )
            pre_ik_source_index = None
            terminal_hold_frames = int(
                state.get("post_grasp_reverse_terminal_hold_frames", 30)
            )
            recovery_boundary_source = "configured_interpolation"
            if config_bool(state.get("roundtrip_enabled", False)):
                (
                    pre_ik_source_index,
                    terminal_hold_frames,
                    recovery_boundary_source,
                ) = self._roundtrip_grasp_reverse_boundary(state)
            summary = build_reversed_motion_segment(
                source_path,
                output_path,
                interpolation_frames=int(state.get("post_grasp_reverse_interpolation_frames", 90)),
                terminal_hold_frames=terminal_hold_frames,
                pre_ik_source_index=pre_ik_source_index,
                end_hold_frames=int(state.get("post_grasp_reverse_end_hold_frames", 20)),
                start_hold_frames=int(
                    state.get("post_grasp_reverse_start_hold_frames", 0)
                ),
                # This segment retracts the grasping arm; it must not undo the
                # approach walk.  Keeping the source terminal root transform
                # also makes the following carry route start at the exact same
                # authored boundary, so the policy never sees a root-position
                # jump between two tracked references.
                lock_root_transform=True,
            )
            state["post_grasp_reverse_motion_file"] = str(output_path)
            summary["roundtrip_recovery_boundary_source"] = recovery_boundary_source
            state["post_grasp_reverse_summary"] = summary
            state["post_grasp_reverse_settle_start_timer"] = None
            state["post_grasp_reverse_settle_stable_steps"] = 0
            state["post_grasp_reverse_settle_last_log_timer"] = None
            state["post_grasp_reverse_settle_last_evaluated_timer"] = None
            self.replace_active_motion(output_path)
            self._force_stand_reference = False
            state["stage"] = "track_post_grasp_reverse"
            logger.info(
                "Starting post-grasp reverse IK segment (object_attached={}): {}",
                bool(state.get("transport_grasp_constraint")),
                summary,
            )
            return True
        except Exception as exc:
            logger.exception("Could not build/start post-grasp reverse IK: {}", exc)
            return False

    def _start_pick_place_post_release_default_recovery(
        self, state: dict[str, Any]
    ) -> bool:
        """Withdraw through the fixed-root place path and finish at default."""

        source_motion = state.get("place_motion_file")
        if not source_motion:
            logger.error(
                "Post-release default recovery requires the executed place motion."
            )
            return False
        try:
            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.build_reversed_motion_segment import (
                build_reversed_motion_segment,
            )

            source_path = self._resolve_runtime_path(source_motion)
            output_dir_value = state.get("kimodo_motion_dir")
            output_dir = (
                self._resolve_runtime_path(output_dir_value)
                if output_dir_value
                else source_path.parent
            )
            output_path = output_dir / "task2_post_release_default_recovery.pkl"
            summary = build_reversed_motion_segment(
                source_path,
                output_path,
                interpolation_frames=1,
                terminal_hold_frames=0,
                pre_ik_source_index=0,
                end_hold_frames=int(
                    state.get("post_release_default_hold_frames", 75)
                ),
                start_hold_frames=0,
                lock_root_transform=True,
            )
            state["post_release_default_recovery_motion_file"] = str(output_path)
            state["post_release_default_recovery_summary"] = summary
            self.replace_active_motion(output_path)
            self._force_stand_reference = False
            state["stage"] = "track_post_release_default"
            state["stage_logged"] = None
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            if "ref_motion_phase" in self.history_handler.history.keys():
                self.history_handler.history["ref_motion_phase"] *= 0
            logger.info(
                "Starting continuous fixed-root post-release recovery through "
                "the raised place waypoint; final default hold={} frames: {}",
                int(state.get("post_release_default_hold_frames", 75)),
                summary,
            )
            return True
        except Exception as exc:
            logger.exception(
                "Could not build/start post-release default recovery: {}", exc
            )
            return False

    def _start_roundtrip_post_place_reverse(self, state: dict[str, Any]) -> bool:
        """Withdraw only the just-completed placement IK at the current table."""
        source_motion = state.get("place_motion_file")
        place_result = state.get("place_result")
        append_summary = (
            place_result.get("post_walk_ik_append")
            if isinstance(place_result, dict)
            else None
        )
        if not source_motion or not isinstance(append_summary, dict):
            logger.error(
                "Round-trip post-place recovery requires the local place-IK append summary."
            )
            return False
        try:
            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.build_reversed_motion_segment import (
                build_roundtrip_clearance_recovery_segment,
            )
            from scripts.solve_grasp_root_ik_g1 import (
                VLA_PICKER_DOF_NAMES,
                refine_grasp_ik_at_fixed_root,
            )

            source_path = self._resolve_runtime_path(source_motion)
            output_dir_value = state.get("kimodo_motion_dir")
            output_dir = (
                self._resolve_runtime_path(output_dir_value)
                if output_dir_value
                else source_path.parent
            )
            leg = str(state.get("roundtrip_leg", "outbound"))
            output_path = output_dir / (
                f"roundtrip_{leg}_post_place_local_ik_reverse.pkl"
            )
            retained_frames = int(append_summary.get("retained_generated_frames", 0))
            if retained_frames < 1:
                raise ValueError("place-IK append summary has no retained route frames")
            measured_root_position = np.asarray(self.pos, dtype=np.float64)
            measured_root_yaw = float(np.asarray(self.rpy, dtype=np.float64)[2])
            canonical_root_position_value = state.get(
                "roundtrip_sequential_local_root_position",
                state.get("roundtrip_place_terminal_root_position"),
            )
            canonical_root_yaw_value = state.get(
                "roundtrip_sequential_local_root_yaw_rad",
                state.get("roundtrip_place_table_facing_yaw_rad"),
            )
            live_root_position = (
                np.asarray(canonical_root_position_value, dtype=np.float64)
                if canonical_root_position_value is not None
                else measured_root_position.copy()
            )
            live_root_yaw = (
                float(canonical_root_yaw_value)
                if canonical_root_yaw_value is not None
                else measured_root_yaw
            )
            if live_root_position.shape != (3,) or not np.isfinite(
                live_root_position
            ).all():
                raise ValueError(
                    "round-trip canonical place root position is not a finite XYZ vector"
                )
            if not np.isfinite(live_root_yaw):
                raise ValueError("round-trip canonical place root yaw is not finite")
            live_root_quaternion_xyzw = np.asarray(
                [
                    0.0,
                    0.0,
                    np.sin(0.5 * live_root_yaw),
                    np.cos(0.5 * live_root_yaw),
                ],
                dtype=np.float64,
            )
            gripper_side = str(state.get("gripper_side", "right")).strip().lower()
            gripper_site_name = f"{gripper_side}_gripper_center"
            gripper_site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, gripper_site_name
            )
            if gripper_site_id < 0:
                raise ValueError(
                    f"post-place clearance site {gripper_site_name!r} is unavailable"
                )
            live_gripper_position = np.asarray(
                self.data.site_xpos[gripper_site_id], dtype=np.float64
            ).copy()
            live_gripper_rotation = np.asarray(
                self.data.site_xmat[gripper_site_id], dtype=np.float64
            ).reshape(3, 3)
            live_gripper_quaternion_xyzw = sRot.from_matrix(
                live_gripper_rotation
            ).as_quat()
            live_gripper_quaternion_wxyz = live_gripper_quaternion_xyzw[
                [3, 0, 1, 2]
            ]
            live_object_pose = self._get_pick_place_live_object_pose(
                str(state["pick_object_target_name"])
            )
            if live_object_pose is None:
                raise ValueError("live bottle pose is unavailable for clearance retreat")
            live_object_position = np.asarray(
                live_object_pose["position"], dtype=np.float64
            )
            lateral_clearance_distance_m = float(
                state.get("roundtrip_post_place_lateral_clearance_distance_m", 0.05)
            )
            # Withdraw along the measured bottle-to-hand direction.  A fixed
            # robot-side direction is unsafe after live placement because the
            # hand can finish on either side of the bottle; in Task 19 that
            # heuristic moved the right hand into the just-released bottle.
            # This construction makes both clearance waypoints strictly
            # increase their horizontal distance from the live object.
            horizontal_outward = (
                live_gripper_position[:2] - live_object_position[:2]
            )
            initial_horizontal_distance_m = float(
                np.linalg.norm(horizontal_outward)
            )
            if initial_horizontal_distance_m < 1e-4:
                raise ValueError(
                    "gripper and bottle centers are horizontally coincident; "
                    "cannot determine a safe clearance direction"
                )
            horizontal_outward /= initial_horizontal_distance_m
            lateral_clearance_target_position = live_gripper_position.copy()
            lateral_clearance_target_position[:2] += (
                horizontal_outward * lateral_clearance_distance_m
            )
            lateral_horizontal_distance_m = float(
                np.linalg.norm(
                    lateral_clearance_target_position[:2]
                    - live_object_position[:2]
                )
            )
            minimum_lateral_distance_m = (
                initial_horizontal_distance_m
                + 0.95 * lateral_clearance_distance_m
            )
            if lateral_horizontal_distance_m < minimum_lateral_distance_m:
                raise ValueError(
                    "post-place lateral clearance does not move away from bottle: "
                    f"initial={initial_horizontal_distance_m:.4f}m, "
                    f"target={lateral_horizontal_distance_m:.4f}m"
                )
            retreat_distance_m = float(
                state.get("roundtrip_post_place_retreat_distance_m", 0.12)
            )
            retreat_lift_m = float(
                state.get("roundtrip_post_place_retreat_lift_m", 0.03)
            )
            retreat_target_position = lateral_clearance_target_position.copy()
            retreat_target_position[:2] += horizontal_outward * retreat_distance_m
            retreat_target_position[2] += retreat_lift_m
            retreat_horizontal_distance_m = float(
                np.linalg.norm(
                    retreat_target_position[:2] - live_object_position[:2]
                )
            )
            minimum_retreat_distance_m = (
                lateral_horizontal_distance_m + 0.95 * retreat_distance_m
            )
            if retreat_horizontal_distance_m < minimum_retreat_distance_m:
                raise ValueError(
                    "post-place retreat does not move away from bottle: "
                    f"lateral={lateral_horizontal_distance_m:.4f}m, "
                    f"retreat={retreat_horizontal_distance_m:.4f}m"
                )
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
                        f"live retreat IK joint {dof_name!r} is unavailable"
                    )
                live_dof_by_name[dof_name] = float(
                    self.data.qpos[int(self.model.jnt_qposadr[joint_id])]
                )
            live_full_dof = np.asarray(
                [live_dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                dtype=np.float64,
            )
            lateral_clearance_ik = refine_grasp_ik_at_fixed_root(
                root_position=live_root_position,
                root_yaw_rad=live_root_yaw,
                base_dof=live_full_dof,
                target_site_position=lateral_clearance_target_position,
                target_quaternion_wxyz=live_gripper_quaternion_wxyz,
                target_site_name=gripper_site_name,
                gripper_side=gripper_side,
                max_waist_roll_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_roll_rad", 0.12)
                ),
                max_waist_pitch_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_pitch_rad", 0.45)
                ),
                ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
            )
            lateral_position_error_m = float(
                lateral_clearance_ik["position_error_m"]
            )
            lateral_rotation_error_deg = float(
                lateral_clearance_ik["rotation_error_deg"]
            )
            max_position_error_m = float(
                state.get("roundtrip_post_place_retreat_max_position_error_m", 0.025)
            )
            max_rotation_error_deg = float(
                state.get("roundtrip_post_place_retreat_max_rotation_error_deg", 12.0)
            )
            if (
                lateral_position_error_m > max_position_error_m
                or lateral_rotation_error_deg > max_rotation_error_deg
            ):
                raise ValueError(
                    "post-place lateral-clearance IK did not converge: "
                    f"position={lateral_position_error_m:.4f}m, "
                    f"rotation={lateral_rotation_error_deg:.2f}deg"
                )
            retreat_ik = refine_grasp_ik_at_fixed_root(
                root_position=live_root_position,
                root_yaw_rad=live_root_yaw,
                base_dof=np.asarray(lateral_clearance_ik["dof"], dtype=np.float64),
                target_site_position=retreat_target_position,
                target_quaternion_wxyz=live_gripper_quaternion_wxyz,
                target_site_name=gripper_site_name,
                gripper_side=gripper_side,
                max_waist_roll_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_roll_rad", 0.12)
                ),
                max_waist_pitch_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_pitch_rad", 0.45)
                ),
                ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
            )
            retreat_position_error_m = float(retreat_ik["position_error_m"])
            retreat_rotation_error_deg = float(retreat_ik["rotation_error_deg"])
            if (
                retreat_position_error_m > max_position_error_m
                or retreat_rotation_error_deg > max_rotation_error_deg
            ):
                raise ValueError(
                    "post-place clearance IK did not converge: "
                    f"position={retreat_position_error_m:.4f}m, "
                    f"rotation={retreat_rotation_error_deg:.2f}deg"
                )
            opposite_arm_side = "left" if gripper_side == "right" else "right"
            preserved_opposite_arm_joints = [
                f"{opposite_arm_side}_shoulder_pitch_joint",
                f"{opposite_arm_side}_shoulder_roll_joint",
                f"{opposite_arm_side}_shoulder_yaw_joint",
                f"{opposite_arm_side}_elbow_joint",
                f"{opposite_arm_side}_wrist_roll_joint",
                f"{opposite_arm_side}_wrist_pitch_joint",
                f"{opposite_arm_side}_wrist_yaw_joint",
            ]
            source_bundle = joblib.load(source_path)
            source_motion = source_bundle.get("constrained_motion")
            if not isinstance(source_motion, dict):
                if len(source_bundle) != 1:
                    raise KeyError(
                        "round-trip place motion has no unambiguous motion entry"
                    )
                source_motion = next(iter(source_bundle.values()))
            source_policy_dof = np.asarray(source_motion["dof"], dtype=np.float64)
            source_extra_dof = np.asarray(
                source_motion.get(
                    "extra_dof", np.empty((len(source_policy_dof), 0))
                ),
                dtype=np.float64,
            )
            source_policy_names = [str(name) for name in self.dof_names]
            source_extra_names = [
                str(name) for name in source_motion.get("extra_dof_names", [])
            ]
            if source_policy_dof.shape[1] != len(source_policy_names):
                raise ValueError(
                    "place-motion policy DOF names do not match its width: "
                    f"names={len(source_policy_names)}, shape={source_policy_dof.shape}"
                )
            if source_extra_dof.shape[1] != len(source_extra_names):
                raise ValueError(
                    "place-motion extra DOF names do not match its width: "
                    f"names={len(source_extra_names)}, shape={source_extra_dof.shape}"
                )

            def source_full_dof(frame_index: int) -> np.ndarray:
                values_by_name = {
                    name: float(source_policy_dof[frame_index, index])
                    for index, name in enumerate(source_policy_names)
                }
                values_by_name.update(
                    {
                        name: float(source_extra_dof[frame_index, index])
                        for index, name in enumerate(source_extra_names)
                    }
                )
                missing_names = [
                    name for name in VLA_PICKER_DOF_NAMES if name not in values_by_name
                ]
                if missing_names:
                    raise ValueError(
                        "place motion cannot assemble full opposite-arm IK seed: "
                        f"{missing_names}"
                    )
                return np.asarray(
                    [values_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                    dtype=np.float64,
                )

            source_terminal_full_dof = source_full_dof(-1)
            source_default_full_dof = source_full_dof(retained_frames - 1)
            opposite_site_name = f"{opposite_arm_side}_gripper_center"
            opposite_site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, opposite_site_name
            )
            if opposite_site_id < 0:
                raise ValueError(
                    f"opposite-arm hold site {opposite_site_name!r} is unavailable"
                )
            scratch_data = mujoco.MjData(self.model)
            scratch_data.qpos[:] = self.data.qpos
            scratch_data.qvel[:] = 0.0
            scratch_data.qpos[0:3] = live_root_position
            scratch_data.qpos[3:7] = live_root_quaternion_xyzw[[3, 0, 1, 2]]
            for dof_name, dof_value in zip(
                VLA_PICKER_DOF_NAMES, source_terminal_full_dof
            ):
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, str(dof_name)
                )
                if joint_id < 0:
                    raise ValueError(
                        f"opposite-arm hold joint {dof_name!r} is unavailable"
                    )
                scratch_data.qpos[int(self.model.jnt_qposadr[joint_id])] = dof_value
            mujoco.mj_forward(self.model, scratch_data)
            opposite_hold_position = np.asarray(
                scratch_data.site_xpos[opposite_site_id], dtype=np.float64
            ).copy()
            opposite_hold_quaternion_xyzw = sRot.from_matrix(
                np.asarray(
                    scratch_data.site_xmat[opposite_site_id], dtype=np.float64
                ).reshape(3, 3)
            ).as_quat()
            opposite_hold_quaternion_wxyz = opposite_hold_quaternion_xyzw[
                [3, 0, 1, 2]
            ]
            opposite_recovery_ik = refine_grasp_ik_at_fixed_root(
                root_position=live_root_position,
                root_yaw_rad=live_root_yaw,
                base_dof=source_default_full_dof,
                target_site_position=opposite_hold_position,
                target_quaternion_wxyz=opposite_hold_quaternion_wxyz,
                target_site_name=opposite_site_name,
                gripper_side=opposite_arm_side,
                max_waist_roll_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_roll_rad", 0.12)
                ),
                max_waist_pitch_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_pitch_rad", 0.45)
                ),
                ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                lock_waist_to_base=True,
            )
            opposite_position_error_m = float(
                opposite_recovery_ik["position_error_m"]
            )
            opposite_rotation_error_deg = float(
                opposite_recovery_ik["rotation_error_deg"]
            )
            if (
                opposite_position_error_m > max_position_error_m
                or opposite_rotation_error_deg > max_rotation_error_deg
            ):
                raise ValueError(
                    "opposite-arm height-hold IK did not converge: "
                    f"position={opposite_position_error_m:.4f}m, "
                    f"rotation={opposite_rotation_error_deg:.2f}deg"
                )
            # Keep the just-released hand at the already collision-free outward
            # retreat pose while the opposite arm retains its table-clearance
            # hold.  Solving this second arm with the waist locked to the local
            # Auto Route default gives one combined, physically continuous
            # endpoint for the following return route.  Without this step the
            # active hand falls back beside the bottle and sweeps it off the
            # table as the root starts turning.
            active_recovery_ik = refine_grasp_ik_at_fixed_root(
                root_position=live_root_position,
                root_yaw_rad=live_root_yaw,
                base_dof=np.asarray(opposite_recovery_ik["dof"], dtype=np.float64),
                target_site_position=retreat_target_position,
                target_quaternion_wxyz=live_gripper_quaternion_wxyz,
                target_site_name=gripper_site_name,
                gripper_side=gripper_side,
                max_waist_roll_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_roll_rad", 0.12)
                ),
                max_waist_pitch_rad=float(
                    state.get("roundtrip_post_place_retreat_max_waist_pitch_rad", 0.45)
                ),
                ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                lock_waist_to_base=True,
            )
            active_recovery_position_error_m = float(
                active_recovery_ik["position_error_m"]
            )
            active_recovery_rotation_error_deg = float(
                active_recovery_ik["rotation_error_deg"]
            )
            if (
                active_recovery_position_error_m > max_position_error_m
                or active_recovery_rotation_error_deg > max_rotation_error_deg
            ):
                raise ValueError(
                    "active-arm route-clearance hold IK did not converge: "
                    f"position={active_recovery_position_error_m:.4f}m, "
                    f"rotation={active_recovery_rotation_error_deg:.2f}deg"
                )
            combined_recovery_ik = copy.deepcopy(active_recovery_ik)
            combined_recovery_ik["controlled_ik_joints"] = list(
                dict.fromkeys(
                    [
                        *opposite_recovery_ik.get("controlled_ik_joints", []),
                        *active_recovery_ik.get("controlled_ik_joints", []),
                    ]
                )
            )
            combined_recovery_ik["opposite_arm_hold"] = copy.deepcopy(
                opposite_recovery_ik
            )
            combined_recovery_ik["active_arm_hold"] = copy.deepcopy(
                active_recovery_ik
            )
            summary = build_roundtrip_clearance_recovery_segment(
                source_path,
                output_path,
                lateral_clearance_ik_result=lateral_clearance_ik,
                retreat_ik_result=retreat_ik,
                motion_mjcf=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
                motion_dof_names=list(self.dof_names),
                live_start_dof=live_full_dof,
                live_start_dof_names=VLA_PICKER_DOF_NAMES,
                # The next stage literally starts from the preceding ordinary
                # Auto Route's root-end frame.  Finish this local withdrawal at
                # that exact full-body default so switching references has no
                # arm/wrist jump.  The released hand has already moved laterally
                # and outward before this blend, so it does not sweep the bottle.
                preserve_source_joint_names=(),
                recovery_ik_result=None,
                terminal_hold_frames=int(append_summary.get("appended_hold_frames", 30)),
                pre_ik_source_index=retained_frames - 1,
                lateral_clearance_frames=int(
                    state.get("roundtrip_post_place_lateral_clearance_frames", 60)
                ),
                lateral_clearance_hold_frames=int(
                    state.get(
                        "roundtrip_post_place_lateral_clearance_hold_frames", 75
                    )
                ),
                retreat_frames=int(
                    state.get("roundtrip_post_place_retreat_frames", 120)
                ),
                retreat_hold_frames=int(
                    state.get("roundtrip_post_place_retreat_hold_frames", 75)
                ),
                recovery_frames=int(
                    state.get("roundtrip_post_place_recovery_frames", 90)
                ),
                end_hold_frames=int(state.get("post_grasp_reverse_end_hold_frames", 20)),
                locked_root_translation=live_root_position,
                locked_root_rotation_xyzw=live_root_quaternion_xyzw,
            )
            summary["live_gripper_position_before_retreat"] = (
                live_gripper_position.tolist()
            )
            summary["live_object_position_before_retreat"] = live_object_position.tolist()
            summary["lateral_clearance_distance_m"] = lateral_clearance_distance_m
            summary["lateral_clearance_direction_scene_xy"] = (
                horizontal_outward.tolist()
            )
            summary["initial_gripper_object_horizontal_distance_m"] = (
                initial_horizontal_distance_m
            )
            summary["lateral_gripper_object_horizontal_distance_m"] = (
                lateral_horizontal_distance_m
            )
            summary["retreat_gripper_object_horizontal_distance_m"] = (
                retreat_horizontal_distance_m
            )
            summary["retreat_distance_m"] = retreat_distance_m
            summary["retreat_lift_m"] = retreat_lift_m
            summary["initial_gripper_object_distance_m"] = float(
                np.linalg.norm(live_gripper_position - live_object_position)
            )
            summary["opposite_arm_hold_site"] = opposite_site_name
            summary["opposite_arm_hold_position"] = opposite_hold_position.tolist()
            summary["active_arm_route_hold_site"] = gripper_site_name
            summary["active_arm_route_hold_position"] = (
                retreat_target_position.tolist()
            )
            summary["active_arm_route_hold_ik_position_error_m"] = (
                active_recovery_position_error_m
            )
            summary["active_arm_route_hold_ik_rotation_error_deg"] = (
                active_recovery_rotation_error_deg
            )
            summary["roundtrip_leg"] = leg
            summary["roundtrip_recovery_boundary_source"] = "local_place_ik_append"
            summary["measured_root_position_before_recovery"] = (
                measured_root_position.tolist()
            )
            summary["measured_root_yaw_before_recovery_rad"] = measured_root_yaw
            summary["canonical_place_root_position"] = live_root_position.tolist()
            summary["canonical_place_root_yaw_rad"] = live_root_yaw
            summary["root_position_correction_m"] = float(
                np.linalg.norm(live_root_position - measured_root_position)
            )
            summary["root_yaw_correction_deg"] = float(
                np.degrees(abs(wrap_to_pi_float(live_root_yaw - measured_root_yaw)))
            )
            state["roundtrip_post_place_reverse_motion_file"] = str(output_path)
            state["roundtrip_post_place_reverse_summary"] = summary
            state["roundtrip_post_place_settle_start_timer"] = None
            state["roundtrip_post_place_settle_stable_steps"] = 0
            state["roundtrip_post_place_settle_last_evaluated_timer"] = None
            self.replace_active_motion(output_path)
            self._force_stand_reference = False
            state["stage"] = "track_roundtrip_post_place_reverse"
            logger.info(
                "Starting round-trip {} post-place hand-side clearance, outward "
                "retreat, and default recovery at the canonical table-facing "
                "root pose: {}",
                leg,
                summary,
            )
            return True
        except Exception as exc:
            logger.exception("Could not build/start round-trip post-place recovery: {}", exc)
            return False

    def _start_pick_place_post_drop_reverse(self, state: dict[str, Any]) -> bool:
        """Reverse only Task 10's appended pedal/drop IK back to route-end stand."""

        source_motion = state.get("place_motion_file")
        append_summary = state.get("task10_pedal_drop_ik_summary")
        if not isinstance(append_summary, dict):
            place_result = state.get("place_result")
            if isinstance(place_result, dict):
                append_summary = place_result.get("task10_pedal_drop_ik")
        if not source_motion or not isinstance(append_summary, dict):
            logger.error(
                "Post-drop reverse requested without manipulation IK skill metadata."
            )
            return False
        try:
            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.build_reversed_motion_segment import (
                build_reversed_motion_segment,
                build_task10_synchronized_recovery_segment,
            )

            source_path = self._resolve_runtime_path(source_motion)
            output_dir_value = state.get("kimodo_motion_dir")
            output_dir = (
                self._resolve_runtime_path(output_dir_value)
                if output_dir_value
                else source_path.parent
            )
            source_frames = int(append_summary.get("source_frames", 0))
            total_frames = int(append_summary.get("total_frames", 0))
            terminal_hold_frames = int(
                append_summary.get(
                    "appended_hold_frames",
                    state.get("task10_pedal_drop_ik_hold_frames", 0),
                )
            )
            reverse_interpolation_frames = total_frames - source_frames - terminal_hold_frames
            if source_frames < 1 or reverse_interpolation_frames < 1:
                raise ValueError(
                    "invalid Task 10 append summary for reverse recovery: "
                    f"source={source_frames}, total={total_frames}, hold={terminal_hold_frames}"
                )
            output_path = output_dir / (
                f"pick_place_place_{int(state.get('attempt_index', 0)):03d}_post_drop_reverse.pkl"
            )
            if config_bool(
                state.get("task10_post_drop_synchronized_recovery_enabled", True)
            ):
                hand_reach_frames = int(
                    append_summary.get(
                        "appended_hand_reach_frames",
                        state.get("task10_drop_hand_reach_frames", 60),
                    )
                )
                summary = build_task10_synchronized_recovery_segment(
                    source_path,
                    output_path,
                    source_frames=source_frames,
                    reach_frames=hand_reach_frames,
                    terminal_hold_frames=terminal_hold_frames,
                    policy_dof_names=list(self.dof_names),
                    end_hold_frames=int(
                        state.get("task10_post_drop_reverse_end_hold_frames", 30)
                    ),
                )
            else:
                summary = build_reversed_motion_segment(
                    source_path,
                    output_path,
                    interpolation_frames=reverse_interpolation_frames,
                    terminal_hold_frames=terminal_hold_frames,
                    end_hold_frames=int(
                        state.get("task10_post_drop_reverse_end_hold_frames", 30)
                    ),
                )
            state["post_drop_reverse_motion_file"] = str(output_path)
            state["post_drop_reverse_summary"] = summary
            self.replace_active_motion(output_path)
            self._force_stand_reference = False
            state["stage"] = "track_post_drop_reverse"
            logger.info(
                "Starting post-drop reverse IK recovery to the default posture: {}",
                summary,
            )
            return True
        except Exception as exc:
            logger.exception("Could not build/start post-drop reverse IK recovery: {}", exc)
            return False

    def _start_pick_place_post_drawer_reverse(self, state: dict[str, Any]) -> bool:
        """Retract the right hand, close the drawer, then retract the left hand."""

        source_motion = state.get("place_motion_file")
        append_summary = state.get("task10_drawer_ik_summary")
        if not source_motion or not isinstance(append_summary, dict):
            logger.error("Post-release drawer reverse requested without IK metadata.")
            return False
        try:
            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.build_reversed_motion_segment import (
                build_reversed_motion_segment,
            )

            source_path = self._resolve_runtime_path(source_motion)
            output_dir_value = state.get("kimodo_motion_dir")
            output_dir = (
                self._resolve_runtime_path(output_dir_value)
                if output_dir_value
                else source_path.parent
            )
            source_frames = int(append_summary.get("source_frames", 0))
            manipulation_frames = int(
                append_summary.get("appended_manipulation_frames", 0)
            )
            terminal_hold_frames = int(
                append_summary.get("appended_hold_frames", 0)
            )
            left_hand_mode = str(
                append_summary.get("left_hand_mode", "closed_handle_grasp")
            )
            finger_flick_mode = left_hand_mode == "open_index_finger_flick"
            if finger_flick_mode:
                close_motion_value = append_summary.get(
                    "post_drawer_close_motion"
                )
                close_summary = append_summary.get(
                    "post_drawer_close_summary"
                )
                if not close_motion_value or not isinstance(close_summary, dict):
                    raise ValueError(
                        "finger-flick drawer recovery requires the authored "
                        "CPU-SciPy close sidecar"
                    )
                close_path = self._resolve_runtime_path(close_motion_value)
                if not close_path.is_file():
                    raise FileNotFoundError(
                        f"authored drawer-close motion is missing: {close_path}"
                    )
                if (
                    close_summary.get("schema")
                    != "task10_handle_drawer_authored_close_v1"
                    or close_summary.get("solver_backend")
                    != "scipy_least_squares_mujoco_fk"
                    or close_summary.get("evaluation_device") != "cpu"
                    or not config_bool(
                        close_summary.get("pure_motion_tracking", False)
                    )
                    or config_bool(
                        close_summary.get("runtime_compensation_used", True)
                    )
                ):
                    raise ValueError(
                        "authored drawer-close sidecar violates the CPU-SciPy "
                        "pure-motion contract"
                    )
                required_ranges = {
                    "close_right_preplace",
                    "close_right_retract",
                    "close_left_open_above",
                    "close_left_open_contact",
                    "close_left_mid_contact",
                    "close_left_closed_contact",
                    "close_left_closed_hold",
                    "close_left_index_retract",
                    "close_left_lift",
                    "close_left_default",
                }
                close_ranges = close_summary.get("stage_ranges")
                if not isinstance(close_ranges, dict) or not required_ranges.issubset(
                    close_ranges
                ):
                    raise ValueError(
                        "authored drawer-close sidecar is missing arc/retraction stages"
                    )
                state["post_drawer_reverse_motion_file"] = str(close_path)
                state["post_drawer_reverse_summary"] = close_summary
                self.replace_active_motion(close_path)
                self._force_stand_reference = False
                state["stage"] = "track_post_drawer_reverse"
                logger.info(
                    "Starting authored post-release drawer close from the "
                    "precomputed CPU-SciPy reference: {}",
                    close_summary,
                )
                return True
            left_release_boundary = int(
                append_summary.get(
                    "left_closed_contact_forward_boundary_frame",
                    append_summary.get("left_release_forward_boundary_frame", 0),
                )
            )
            left_release_boundary_local = left_release_boundary - source_frames
            if (
                source_frames < 1
                or manipulation_frames < 1
                or not 0 < left_release_boundary_local < manipulation_frames
            ):
                raise ValueError(
                    "invalid Task 10 drawer append summary: "
                    f"source={source_frames}, manipulation={manipulation_frames}, "
                    f"left_release_boundary={left_release_boundary}"
                )
            output_path = output_dir / (
                f"pick_place_place_{int(state.get('attempt_index', 0)):03d}_"
                "post_drawer_reverse.pkl"
            )
            left_release_frame_without_hold = int(
                manipulation_frames - left_release_boundary_local
            )
            post_release_stable_hold_frames = max(
                0,
                int(
                    state.get(
                        "task10_drawer_post_release_stable_hold_frames", 75
                    )
                ),
            )
            closed_handle_hold_frames = max(
                0,
                int(state.get("task10_drawer_closed_handle_hold_frames", 60)),
            )
            left_index_retract_hold_frames = min(
                closed_handle_hold_frames,
                max(
                    0,
                    int(
                        state.get(
                            "task10_drawer_left_index_retract_hold_frames", 30
                        )
                    ),
                ),
            )
            left_index_restore_frame = None
            if finger_flick_mode:
                stage_ranges = append_summary.get("stage_ranges")
                safe_above_hold_range = (
                    stage_ranges.get("left_flick_safe_above_hold")
                    if isinstance(stage_ranges, dict)
                    else None
                )
                if (
                    not isinstance(safe_above_hold_range, (list, tuple))
                    or len(safe_above_hold_range) != 2
                ):
                    raise ValueError(
                        "finger-flick recovery requires the elevated "
                        "left_flick_safe_above_hold stage"
                    )
                safe_above_hold_end_local = (
                    int(safe_above_hold_range[1]) - source_frames
                )
                if not 0 < safe_above_hold_end_local < manipulation_frames:
                    raise ValueError(
                        "invalid elevated finger-restore boundary: "
                        f"range={safe_above_hold_range}, source={source_frames}, "
                        f"manipulation={manipulation_frames}"
                    )
                # In exact reverse, the end of the forward elevated hold is
                # the first frame reached after the whole hand has lifted
                # clear of the closed handle. Account for both earlier holds
                # inserted into the reverse timeline.
                left_index_restore_frame = int(
                    manipulation_frames
                    - safe_above_hold_end_local
                    + post_release_stable_hold_frames
                    + closed_handle_hold_frames
                )
            summary = build_reversed_motion_segment(
                source_path,
                output_path,
                interpolation_frames=manipulation_frames,
                terminal_hold_frames=terminal_hold_frames,
                end_hold_frames=int(
                    state.get("task10_drawer_reverse_end_hold_frames", 30)
                ),
                start_hold_frames=post_release_stable_hold_frames,
                internal_hold_frame=left_release_frame_without_hold,
                internal_hold_frames=closed_handle_hold_frames,
            )
            summary.update(
                {
                    "schema": "task10_handle_drawer_post_release_reverse_v2",
                    "total_frames": int(summary["reverse_frames"]),
                    "left_hand_mode": left_hand_mode,
                    "left_gripper_release_frame": (
                        0
                        if finger_flick_mode
                        else int(
                            left_release_frame_without_hold
                            + post_release_stable_hold_frames
                            + closed_handle_hold_frames
                        )
                    ),
                    "post_release_stable_hold_frames": (
                        post_release_stable_hold_frames
                    ),
                    "closed_handle_hold_frames": closed_handle_hold_frames,
                    "left_index_retract_frame": (
                        int(
                            left_release_frame_without_hold
                            + post_release_stable_hold_frames
                            + 1
                            + closed_handle_hold_frames
                            - left_index_retract_hold_frames
                        )
                        if finger_flick_mode
                        else None
                    ),
                    "left_index_retract_hold_frames": (
                        left_index_retract_hold_frames
                        if finger_flick_mode
                        else 0
                    ),
                    "left_index_retract_fraction": float(
                        state.get(
                            "task10_drawer_left_index_retract_fraction", 0.65
                        )
                    ),
                    "left_index_restore_frame": left_index_restore_frame,
                    "recovery_order": (
                        [
                            "post_release_stable_reference_hold",
                            "right_hand_withdrawal",
                            "left_index_return_to_open_handle",
                            "left_index_flick_drawer_closed",
                            "closed_fingertip_tracking_hold",
                            "left_index_retraction",
                            "left_hand_vertical_clearance",
                            "left_index_reopen_at_safe_above_hold",
                            "left_hand_withdrawal",
                        ]
                        if finger_flick_mode
                        else [
                            "post_release_stable_reference_hold",
                            "right_hand_withdrawal",
                            "left_hand_drawer_close",
                            "closed_handle_tracking_hold",
                            "left_gripper_release",
                            "left_hand_withdrawal",
                        ]
                    ),
                }
            )
            output_path.with_suffix(".json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            state["post_drawer_reverse_motion_file"] = str(output_path)
            state["post_drawer_reverse_summary"] = summary
            self.replace_active_motion(output_path)
            self._force_stand_reference = False
            state["stage"] = "track_post_drawer_reverse"
            logger.info(
                "Starting post-release drawer reverse: right hand retracts, "
                "left hand closes/releases the drawer, then returns to stand: {}",
                summary,
            )
            return True
        except Exception as exc:
            logger.exception("Could not build/start drawer reverse recovery: {}", exc)
            return False

    def _resolve_roundtrip_initial_motion_npz(self, state: dict[str, Any]) -> Path | None:
        """Resolve the executed approach's canonical Kimodo NPZ for carry continuity."""
        candidates: list[str | Path] = []
        if state.get("approach_kimodo_npz"):
            candidates.append(state["approach_kimodo_npz"])
        approach_result = state.get("approach_result")
        if isinstance(approach_result, dict):
            for key in ("kimodo_npz", "motion_file"):
                if approach_result.get(key):
                    candidates.append(approach_result[key])
        if state.get("approach_motion_file"):
            candidates.append(state["approach_motion_file"])
            if state.get("kimodo_motion_dir"):
                candidates.append(
                    self._resolve_runtime_path(state["kimodo_motion_dir"])
                    / Path(state["approach_motion_file"]).with_suffix(".npz").name
                )

        checked: set[Path] = set()
        for candidate in candidates:
            resolved = self._resolve_runtime_path(candidate)
            npz_candidate = resolved if resolved.suffix.lower() == ".npz" else resolved.with_suffix(".npz")
            if npz_candidate in checked:
                continue
            checked.add(npz_candidate)
            if npz_candidate.is_file():
                if not state.get("approach_kimodo_npz"):
                    logger.info(
                        "Recovered round-trip continuity NPZ from executed approach motion sibling: {}",
                        npz_candidate,
                    )
                state["approach_kimodo_npz"] = str(npz_candidate)
                return npz_candidate
        return None

    def _build_roundtrip_sequential_place_navigation_constraints(
        self,
        state: dict[str, Any],
        runtime_scene_metadata_path: str | Path,
    ) -> dict[str, Any] | None:
        """Build only table-front navigation; placement is solved after arrival."""

        initial_motion_path = self._resolve_roundtrip_initial_motion_npz(state)
        sonic_template_default_frame: int | None = None
        if initial_motion_path is None:
            approach_motion_value = state.get("approach_motion_file")
            if approach_motion_value:
                approach_motion_path = self._resolve_runtime_path(
                    approach_motion_value
                )
                if approach_motion_path.is_file():
                    approach_motion = joblib.load(approach_motion_path).get(
                        "constrained_motion", {}
                    )
                    source = approach_motion.get("source", {})
                    if isinstance(source, dict) and bool(
                        source.get("sonic_navigation_offline", False)
                    ):
                        template_path = self._resolve_runtime_path(
                            source["validated_ik_motion_template"]
                        )
                        template_npz = template_path.with_suffix(".npz")
                        if template_npz.is_file():
                            initial_motion_path = template_npz
                            sonic_template_default_frame = int(
                                source["validated_ik_motion_start_frame"]
                            )
                            logger.info(
                                "Using the validated manipulation template "
                                "frame {} as the SONIC carry default pose: {}",
                                sonic_template_default_frame,
                                template_npz,
                            )
            if initial_motion_path is None:
                logger.warning(
                    "Sequential round-trip navigation has no executed approach "
                    "or SONIC template NPZ."
                )
                return None
        try:
            with np.load(initial_motion_path, allow_pickle=False) as initial_motion:
                local_rot_mats = np.asarray(initial_motion["local_rot_mats"])
                root_positions = np.asarray(initial_motion["root_positions"])
            if local_rot_mats.ndim == 5:
                local_rot_mats = local_rot_mats[0]
            if root_positions.ndim == 3:
                root_positions = root_positions[0]
            default_frame_index = (
                int(local_rot_mats.shape[0] - 1)
                if sonic_template_default_frame is None
                else sonic_template_default_frame
            )
            if (
                sonic_template_default_frame is None
                and config_bool(state.get("post_grasp_reverse_enabled", False))
            ):
                reverse_summary = state.get("post_grasp_reverse_summary")
                if not isinstance(reverse_summary, dict):
                    raise ValueError(
                        "sequential placement requires completed post-grasp recovery"
                    )
                default_frame_index = int(reverse_summary["ends_at_source_frame"])
            if not 0 <= default_frame_index < int(local_rot_mats.shape[0]):
                raise ValueError("sequential navigation default frame is invalid")

            metadata_path = self._resolve_runtime_path(runtime_scene_metadata_path)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            approach_constraints_candidates: list[str | Path] = []
            approach_result = state.get("approach_result")
            if isinstance(approach_result, dict) and approach_result.get("constraints"):
                approach_constraints_candidates.append(approach_result["constraints"])
            for key in ("approach_constraints_file", "approach_constraints_override_path"):
                if state.get(key):
                    approach_constraints_candidates.append(state[key])
            source_constraints_path = next(
                (
                    self._resolve_runtime_path(candidate)
                    for candidate in approach_constraints_candidates
                    if self._resolve_runtime_path(candidate).is_file()
                ),
                None,
            )
            if source_constraints_path is None:
                # SONIC initial navigation is pre-generated directly from the
                # route plan and therefore has no executed Kimodo constraints
                # sibling.  The live post-recovery root is the successful
                # pickup stance; fixed task endpoints below remain unchanged.
                source_root_position = np.asarray(self.pos, dtype=np.float64).copy()
                source_root_yaw = float(np.asarray(self.rpy, dtype=np.float64)[2])
                logger.info(
                    "Using live SONIC pickup stance for sequential place route: "
                    "root={} yaw={:.4f}.",
                    np.round(source_root_position, 4).tolist(),
                    source_root_yaw,
                )
            else:
                source_constraints = json.loads(
                    source_constraints_path.read_text(encoding="utf-8")
                )
                source_root_position, source_root_yaw = (
                    planned_auto_route_terminal_root_pose(source_constraints)
                )
            leg = str(state.get("roundtrip_leg", "outbound"))
            goal_position, _ = map_root_pose_between_tables(
                metadata,
                str(state["pick_table_name"]),
                str(state["place_table_name"]),
                source_root_position,
                source_root_yaw,
            )
            goal_position[2] = float(root_positions[default_frame_index, 1])
            fixed_goal_env_name = (
                "ROUNDTRIP_RETURN_PLACE_AUTO_ROUTE_GOAL_SCENE_XY"
                if leg == "return"
                else "ROUNDTRIP_OUTBOUND_PLACE_AUTO_ROUTE_GOAL_SCENE_XY"
            )
            fixed_goal_text = os.environ.get(fixed_goal_env_name, "").strip()
            fixed_goal_enabled = bool(fixed_goal_text)
            if fixed_goal_enabled:
                fixed_goal_xy = np.fromstring(fixed_goal_text, sep=",")
                if (
                    fixed_goal_xy.shape != (2,)
                    or not np.isfinite(fixed_goal_xy).all()
                ):
                    raise ValueError(
                        f"{fixed_goal_env_name} must contain two finite "
                        "comma-separated scene coordinates"
                    )
                goal_position[:2] = fixed_goal_xy
            unoffset_goal_position = goal_position.copy()
            toward_table_unit: np.ndarray | None = None
            table_front_forward_offset_m = (
                0.0
                if fixed_goal_enabled
                else max(
                    0.0,
                    float(
                        os.environ.get(
                            "ROUNDTRIP_SEQUENTIAL_TABLE_FRONT_FORWARD_OFFSET_M",
                            "0.0",
                        )
                    ),
                )
            )
            if table_front_forward_offset_m > 0.0:
                destination_table = next(
                    (
                        item
                        for item in metadata.get("tables", [])
                        if str(item.get("name")) == str(state["place_table_name"])
                    ),
                    None,
                )
                if not isinstance(destination_table, dict):
                    raise ValueError(
                        "sequential table-front offset requires destination table geometry"
                    )
                table_xy = np.asarray(
                    destination_table.get("position"), dtype=np.float64
                )[:2]
                toward_table = table_xy - goal_position[:2]
                toward_table_norm = float(np.linalg.norm(toward_table))
                if toward_table_norm <= 1.0e-9:
                    raise ValueError(
                        "sequential table-front goal coincides with the table center"
                    )
                toward_table_unit = toward_table / toward_table_norm
                goal_position[:2] += table_front_forward_offset_m * toward_table_unit
            goal_yaw = exact_table_normal_facing_yaw_rad(
                metadata, str(state["place_table_name"]), goal_position
            )

            frames = int(
                os.environ.get("ROUNDTRIP_RETURN_MANUAL_PLACE_FRAMES", "305")
                if leg == "return"
                else state.get("roundtrip_manual_place_frames", 305)
            )
            default_pose = json.loads(
                self._resolve_runtime_path(
                    os.environ.get(
                        "MANUAL_ROUTE_DEFAULT_POSE_PATH",
                        "data/g1_interactive_ik_projects/shared/manual_route_default_pose_g1.json",
                    )
                ).read_text(encoding="utf-8")
            )
            default_pose.update(
                {
                    "terminal_hand": (
                        "LeftHand" if str(state["gripper_side"]) == "left" else "RightHand"
                    ),
                    "root_y": float(root_positions[default_frame_index, 1]),
                    "root_2d": [0.0, 0.0],
                    "local_joints_rot": local_rot_mats[default_frame_index]
                    .astype(float)
                    .tolist(),
                    "source": {
                        "type": "roundtrip_sequential_table_navigation",
                        "motion": str(initial_motion_path),
                        "source_frame": default_frame_index,
                    },
                }
            )
            shoulder_roll_lift_rad = float(
                os.environ.get("ROUNDTRIP_DEFAULT_SHOULDER_ROLL_LIFT_RAD", "0.0")
            )
            if abs(shoulder_roll_lift_rad) > 1e-12:
                default_pose["roundtrip_default_pose_adjustment"] = {
                    "applied": True,
                    "shoulder_roll_lift_rad": shoulder_roll_lift_rad,
                    "left_shoulder_roll_delta_rad": shoulder_roll_lift_rad,
                    "right_shoulder_roll_delta_rad": -shoulder_roll_lift_rad,
                    "scope": "g1_bottle_roundtrip",
                }

            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            default_pose_path = output_dir / f"roundtrip_{leg}_navigation_default_pose.json"
            constraints_path = output_dir / f"roundtrip_{leg}_navigation_constraints.json"
            summary_path = output_dir / f"roundtrip_{leg}_navigation_constraints.summary.json"
            default_pose_path.write_text(
                json.dumps(default_pose, indent=2) + "\n", encoding="utf-8"
            )

            start_position = np.asarray(self.pos, dtype=np.float64)
            start_yaw = float(np.asarray(self.rpy, dtype=np.float64)[2])
            state["roundtrip_place_continuity_root_xy"] = start_position[:2].tolist()
            state["roundtrip_place_continuity_root_yaw_rad"] = start_yaw
            route_start_xy, route_start_projection = (
                project_root_xy_outside_inflated_tables(
                    metadata,
                    start_position[:2],
                    inflation_m=float(
                        os.environ.get(
                            "ROUNDTRIP_ROUTE_START_TABLE_INFLATION_M",
                            "0.21",
                        )
                    ),
                    padding_m=float(
                        os.environ.get(
                            "ROUNDTRIP_ROUTE_START_ESCAPE_PADDING_M",
                            "0.005",
                        )
                    ),
                )
            )
            state["roundtrip_route_start_projection"] = route_start_projection
            if route_start_projection["applied"]:
                logger.info(
                    "Authoring the next Auto Route from the nearest conservative "
                    "table exterior; live root is unchanged and the motion seam "
                    "tracks the {:.3f}m outward escape: {}",
                    route_start_projection["distance_m"],
                    route_start_projection,
                )
            state["roundtrip_sequential_place_enabled"] = True
            state["roundtrip_sequential_local_place_started"] = False
            state["roundtrip_sequential_selected_target"] = None
            state["roundtrip_place_ik_result_path"] = None
            state["roundtrip_place_current_gripper_target"] = None
            state["roundtrip_place_auto_route_goal_source"] = (
                fixed_goal_env_name if fixed_goal_enabled else "mapped_pickup_stance"
            )

            # A mapped pickup-equivalent stance can sit within centimetres of
            # the inflated table boundary.  For a particular live start pose,
            # the normal 0.25 m-radius route may then fail only its final
            # post-smoothing collision audit.  Keep Auto Route itself exactly
            # unchanged and retry progressively safer table-front endpoints.
            # This is the same task-local freedom used by local placement IK:
            # choose a reachable spot on the table, never accept a colliding
            # route or fall back to generic motion generation.
            # A configured fixed endpoint is deliberately planned exactly once:
            # only the live route start changes between physical rollouts.  Do
            # not silently move that endpoint when a particular route fails.
            candidate_offsets = [table_front_forward_offset_m]
            if not fixed_goal_enabled and table_front_forward_offset_m > 0.0:
                candidate_offsets.extend(
                    table_front_forward_offset_m * scale
                    for scale in (0.75, 0.5, 0.25, 0.0)
                )
            unique_offsets: list[float] = []
            for offset in candidate_offsets:
                if not any(abs(offset - prior) <= 1.0e-9 for prior in unique_offsets):
                    unique_offsets.append(float(offset))

            completed = None
            planning_errors: list[str] = []
            selected_offset = table_front_forward_offset_m
            route_grid_resolutions = [
                float(value)
                for value in os.environ.get(
                    "ROUNDTRIP_ROUTE_GRID_RESOLUTIONS_M",
                    "0.08,0.06,0.04",
                ).split(",")
                if value.strip()
            ]
            if not route_grid_resolutions or any(
                not np.isfinite(value) or value <= 0.0
                for value in route_grid_resolutions
            ):
                raise ValueError(
                    "ROUNDTRIP_ROUTE_GRID_RESOLUTIONS_M must contain positive values"
                )
            selected_grid_resolution_m = route_grid_resolutions[0]
            route_found = False
            for candidate_offset in unique_offsets:
                candidate_goal = unoffset_goal_position.copy()
                if toward_table_unit is not None:
                    candidate_goal[:2] += candidate_offset * toward_table_unit
                candidate_yaw = exact_table_normal_facing_yaw_rad(
                    metadata, str(state["place_table_name"]), candidate_goal
                )
                for grid_resolution_m in route_grid_resolutions:
                    command = [
                        sys.executable,
                        "scripts/build_auto_route_constraints.py",
                        "--scene-metadata", str(metadata_path),
                        "--start", str(float(route_start_xy[0])), str(float(route_start_xy[1])), str(start_yaw),
                        "--goal", str(float(candidate_goal[0])), str(float(candidate_goal[1])), str(candidate_yaw),
                        "--output", str(constraints_path),
                        "--summary-output", str(summary_path),
                        "--frames", str(frames),
                        "--default-pose-path", str(default_pose_path),
                        "--target-object-name", str(state["place_object_target_name"]),
                        "--gripper-side", str(state["gripper_side"]),
                        "--grid-resolution-m", str(grid_resolution_m),
                        "--safety-margin-m",
                        str(
                            float(
                                os.environ.get(
                                    "ROUNDTRIP_CARRY_ROUTE_SAFETY_MARGIN_M",
                                    "0.06",
                                )
                            )
                        ),
                        "--carry-only",
                        "--preserve-start-pose",
                        "--anchor-min-distance-m", "0.01",
                    ]
                    completed = subprocess.run(
                        command,
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=float(os.environ.get("ROUNDTRIP_MANUAL_ROUTE_TIMEOUT_S", "180")),
                    )
                    if completed.returncode == 0:
                        goal_position = candidate_goal
                        goal_yaw = candidate_yaw
                        selected_offset = candidate_offset
                        selected_grid_resolution_m = grid_resolution_m
                        route_found = True
                        break
                    planning_errors.append(
                        f"offset={candidate_offset:.3f}m, "
                        f"grid={grid_resolution_m:.3f}m: "
                        f"{(completed.stderr or completed.stdout).strip()}"
                    )
                if route_found:
                    break
            if completed is None or completed.returncode != 0:
                raise RuntimeError("\n".join(planning_errors))
            state["roundtrip_place_terminal_root_position"] = goal_position.tolist()
            state["roundtrip_place_table_facing_yaw_rad"] = goal_yaw
            state["roundtrip_place_route_grid_resolution_m"] = float(
                selected_grid_resolution_m
            )
            state["roundtrip_sequential_arrival_stable_steps"] = 0
            state["roundtrip_sequential_arrival_hold_steps"] = 0
            route_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            manual_summary = route_summary.get("manual_route_constraints", route_summary)
            route_root_end_frame = manual_summary.get("manual_route_root_end_frame")
            if route_root_end_frame is None:
                raise ValueError("sequential Auto Route has no root-end frame")
            state["roundtrip_place_route_root_end_frame"] = int(route_root_end_frame)
            state["roundtrip_place_route_summary_path"] = str(summary_path)
            logger.info(
                "Built sequential {} navigation only: source_pick_stance={}, "
                "table_front_goal={} yaw={:.2f}deg, forward_offset={:.3f}m, "
                "grid_resolution={:.3f}m, "
                "goal_source={}. "
                "Bottle placement remains unset.",
                leg,
                source_constraints_path,
                np.round(goal_position, 4).tolist(),
                float(np.degrees(goal_yaw)),
                selected_offset,
                selected_grid_resolution_m,
                state["roundtrip_place_auto_route_goal_source"],
            )
            return {"constraints_path": str(constraints_path), "num_frames": frames}
        except Exception as exc:
            logger.warning("Could not build sequential table-front navigation: {}", exc)
            return None

    def _build_roundtrip_manual_place_constraints(
        self,
        state: dict[str, Any],
        runtime_scene_metadata_path: str | Path,
        *,
        root_waypoints: list[list[float]],
    ) -> dict[str, Any] | None:
        """Build the carry walk with the same dense Manual Route path as pick."""

        if config_bool(
            os.environ.get("ROUNDTRIP_SEQUENTIAL_TABLE_PLACE_ENABLED", False)
        ):
            return self._build_roundtrip_sequential_place_navigation_constraints(
                state, runtime_scene_metadata_path
            )

        initial_motion_path = self._resolve_roundtrip_initial_motion_npz(state)
        if initial_motion_path is None:
            logger.warning(
                "Round-trip carry cannot start because the executed approach Kimodo NPZ is unavailable."
            )
            return None
        try:
            with np.load(initial_motion_path, allow_pickle=False) as initial_motion:
                local_rot_mats = np.asarray(initial_motion["local_rot_mats"])
                root_positions = np.asarray(initial_motion["root_positions"])
            if local_rot_mats.ndim == 5:
                local_rot_mats = local_rot_mats[0]
            if root_positions.ndim == 3:
                root_positions = root_positions[0]
            default_frame_index = int(local_rot_mats.shape[0] - 1)
            default_pose_source = {
                "type": "roundtrip_previous_motion_terminal_pose",
                "motion": str(initial_motion_path),
            }
            if config_bool(state.get("post_grasp_reverse_enabled", False)):
                reverse_summary = state.get("post_grasp_reverse_summary")
                if not isinstance(reverse_summary, dict):
                    raise ValueError(
                        "round-trip Auto Route requires a completed post-grasp reverse summary"
                    )
                default_frame_index = int(reverse_summary["ends_at_source_frame"])
                if not 0 <= default_frame_index < int(local_rot_mats.shape[0]):
                    raise ValueError(
                        "post-grasp reverse endpoint is outside the approach NPZ: "
                        f"frame={default_frame_index}, frames={local_rot_mats.shape[0]}"
                    )
                default_pose_source = {
                    "type": "roundtrip_post_grasp_reverse_endpoint",
                    "motion": str(initial_motion_path),
                    "reverse_motion": str(
                        state.get("post_grasp_reverse_motion_file") or ""
                    ),
                    "source_frame": default_frame_index,
                }
            route_default_root_height_m = float(
                # Kimodo stores root positions as [scene_y, height, scene_x],
                # matching the `root_y` convention used by Manual Route.
                root_positions[default_frame_index, 1]
            )
            metadata_path = self._resolve_runtime_path(runtime_scene_metadata_path)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            repo_root = REPO_ROOT
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from scripts.solve_grasp_root_ik_g1 import solve_grasp_root_ik

            target_objects = {
                str(obj.get("name")): obj
                for obj in metadata.get("scene_graph", {}).get("objects", [])
            }
            target_object_name = str(state["place_object_target_name"])
            target_object = target_objects.get(target_object_name)
            transport_transform = state.get("transport_grasp_constraint")
            if not isinstance(transport_transform, dict):
                transport_transform = state.get("physical_transport_transform")
            if not isinstance(target_object, dict) or not isinstance(transport_transform, dict):
                raise ValueError(
                    "Round-trip placement requires target object metadata and a measured grasp transform"
                )
            target_pose = target_object.get("pose", {})
            leg = str(state.get("roundtrip_leg", "outbound"))
            manual_place_frames = int(
                os.environ.get("ROUNDTRIP_RETURN_MANUAL_PLACE_FRAMES", "305")
                if leg == "return"
                else state.get("roundtrip_manual_place_frames", 240)
            )
            desired_object_position = np.asarray(target_pose.get("position"), dtype=np.float64)
            desired_object_quaternion_wxyz = quat_normalize_wxyz(
                target_pose.get("quaternion", [1.0, 0.0, 0.0, 0.0])
            )
            return_object_yaw_alignment = None
            force_upright_return = False
            if leg == "return" and str(state.get("gripper_side")) == "left":
                adaptive_return_summary = None
                if config_bool(
                    os.environ.get(
                        "ROUNDTRIP_RETURN_ADAPTIVE_TABLETOP_TARGET_ENABLED", "true"
                    )
                ):
                    desired_object_position, adaptive_return_summary = (
                        select_roundtrip_return_place_position(
                            metadata,
                            table_name=str(state["place_table_name"]),
                            source_table_name=str(state["pick_table_name"]),
                            nominal_position=desired_object_position,
                            robot_position=np.asarray(
                                getattr(self, "pos", [0.0, 0.0, 0.0]),
                                dtype=np.float64,
                            ),
                            object_size=target_object.get("size", [0.08, 0.08, 0.25]),
                            edge_margin_m=float(
                                os.environ.get(
                                    "ROUNDTRIP_RETURN_TABLE_EDGE_MARGIN_M", "0.06"
                                )
                            ),
                            max_tangent_offset_m=float(
                                os.environ.get(
                                    "ROUNDTRIP_RETURN_MAX_TANGENT_OFFSET_M", "0.18"
                                )
                            ),
                        )
                    )
                    logger.info(
                        "Selected adaptive red-bottle return point from the live route: "
                        "nominal={}, selected={}, local_xy={}, edge_margin={:.3f}m. "
                        "No simulation state or physical object pose was changed.",
                        adaptive_return_summary["nominal_position"],
                        adaptive_return_summary["selected_position"],
                        adaptive_return_summary["selected_table_local_xy"],
                        adaptive_return_summary["edge_margin_m"],
                    )
                force_upright_return = config_bool(
                    os.environ.get("ROUNDTRIP_RETURN_UPRIGHT_OBJECT_ENABLED", False)
                )
                if force_upright_return:
                    return_object_yaw_alignment = {
                        "mode": "upright_return_target",
                        "target_quaternion_wxyz": desired_object_quaternion_wxyz,
                        "target_upright_error_deg": upright_error_deg_from_quaternion_wxyz(
                            desired_object_quaternion_wxyz
                        ),
                        "preserves_object_orientation_relative_to_root": False,
                    }
                    logger.info(
                        "Using the explicit upright return-target quaternion for the "
                        "red bottle instead of preserving its live in-hand tilt: {}",
                        desired_object_quaternion_wxyz,
                    )
                else:
                    live_object_pose = self._get_pick_place_live_object_pose(
                        str(state["pick_object_target_name"])
                    )
                    if isinstance(live_object_pose, dict):
                        live_object_quaternion = np.asarray(
                            live_object_pose.get("quaternion_wxyz"), dtype=np.float64
                        )
                    else:
                        live_object_quaternion = np.zeros(0, dtype=np.float64)
                    if (
                        live_object_quaternion.shape == (4,)
                        and np.isfinite(live_object_quaternion).all()
                        and float(np.linalg.norm(live_object_quaternion)) > 1e-12
                    ):
                        near_side_probe = seed_roundtrip_return_place_ik_from_near_table_side(
                            metadata,
                            table_name=str(state["place_table_name"]),
                            source_table_name=str(state["pick_table_name"]),
                            target_position=desired_object_position,
                            robot_standoff=float(
                                state.get(
                                    "place_robot_standoff",
                                    state.get("robot_standoff", 0.28),
                                )
                            ),
                        )
                        probe_root_position = np.asarray(
                            near_side_probe["robot_state"]["root"]["position"],
                            dtype=np.float64,
                        )
                        target_root_yaw = table_facing_yaw_rad(
                            metadata,
                            str(state["place_table_name"]),
                            probe_root_position,
                        )
                        live_root_yaw = float(
                            np.asarray(
                                getattr(self, "rpy", [0.0, 0.0, 0.0]),
                                dtype=np.float64,
                            )[2]
                        )
                        yaw_delta = wrap_to_pi_float(target_root_yaw - live_root_yaw)
                        live_object_rotation = sRot.from_quat(
                            (live_object_quaternion / np.linalg.norm(live_object_quaternion))[
                                [1, 2, 3, 0]
                            ]
                        )
                        desired_object_rotation = (
                            sRot.from_euler("z", yaw_delta) * live_object_rotation
                        )
                        desired_object_quaternion_xyzw = desired_object_rotation.as_quat()
                        desired_object_quaternion_wxyz = quat_normalize_wxyz(
                            desired_object_quaternion_xyzw[[3, 0, 1, 2]]
                        )
                        return_object_yaw_alignment = {
                            "live_root_yaw_rad": live_root_yaw,
                            "target_root_yaw_rad": target_root_yaw,
                            "applied_object_yaw_delta_rad": yaw_delta,
                            "preserves_object_orientation_relative_to_root": True,
                        }
                        logger.info(
                            "Rotating the physically held red bottle by the Auto Route "
                            "terminal yaw delta ({:.2f}deg), preserving its orientation "
                            "relative to the robot while keeping it upright.",
                            float(np.degrees(yaw_delta)),
                        )
            release_clearance_m = float(
                os.environ.get(
                    "ROUNDTRIP_RETURN_RELEASE_CLEARANCE_M",
                    "0.08",
                )
                if leg == "return"
                else state.get(
                    "roundtrip_release_clearance_m",
                    os.environ.get("ROUNDTRIP_RELEASE_CLEARANCE_M", 0.02),
                )
            )
            desired_object_position[2] += release_clearance_m
            gripper_target_position, gripper_target_quaternion_wxyz = (
                transport_gripper_pose_for_object_target(
                    desired_object_position,
                    desired_object_quaternion_wxyz,
                    transport_transform.get("relative_position"),
                    transport_transform.get("relative_quaternion_wxyz"),
                )
            )

            ik_metadata = metadata
            if leg == "return" and str(state.get("gripper_side")) == "left":
                ik_metadata = seed_roundtrip_return_place_ik_from_near_table_side(
                    metadata,
                    table_name=str(state["place_table_name"]),
                    source_table_name=str(state["pick_table_name"]),
                    target_position=gripper_target_position,
                    robot_standoff=float(
                        state.get("place_robot_standoff", state.get("robot_standoff", 0.28))
                    ),
                )
                logger.info(
                    "Solving round-trip return placement on table A's side nearest table B; "
                    "the live robot will reach this closer goal through ordinary Auto Route."
                )
            ik_result = solve_grasp_root_ik(
                ik_metadata,
                target_object_name=target_object_name,
                target_table_name=str(state["place_table_name"]),
                target_frame_mode="gripper-center",
                target_gripper_center_position=gripper_target_position,
                target_gripper_center_quaternion_wxyz=gripper_target_quaternion_wxyz,
                gripper_side=str(state["gripper_side"]),
                robot_standoff=float(state.get("place_robot_standoff", state.get("robot_standoff", 0.28))),
                root_table_clearance_m=float(
                    state.get("place_ik_root_table_clearance_m", state.get("ik_root_table_clearance_m", 0.28))
                ),
                max_waist_roll_rad=float(state.get("ik_max_waist_roll_rad", 0.005)),
                max_waist_pitch_rad=float(state.get("ik_max_waist_pitch_rad", 0.45)),
                yaw_facing_weight=float(
                    os.environ.get("ROUNDTRIP_PLACE_YAW_FACING_WEIGHT", "20.0")
                ),
            )
            if ik_metadata is not metadata:
                ik_result["roundtrip_return_place_approach_side"] = "near_source_table"
                ik_result["roundtrip_return_release_clearance_m"] = release_clearance_m
                ik_result["roundtrip_route_default_root_height_m"] = (
                    route_default_root_height_m
                )
                ik_result["roundtrip_return_object_yaw_alignment"] = (
                    return_object_yaw_alignment
                )
                ik_result["roundtrip_adaptive_return_place_target"] = (
                    adaptive_return_summary
                )
                # Select the reachable arm family at the natural standing
                # height first (the same convention as the blue-bottle IK),
                # then join the exact Auto Route root height with a fixed-root
                # refinement.  Seeding the nonlinear root solve directly at
                # the lower route height can converge to the opposite-table
                # local minimum even though this nearby solution is feasible.
                from scripts.solve_grasp_root_ik_g1 import refine_grasp_ik_at_fixed_root

                allow_upright_return_waist_ik = bool(
                    force_upright_return
                    and config_bool(
                        os.environ.get(
                            "ROUNDTRIP_RETURN_UPRIGHT_ALLOW_WAIST_IK", "true"
                        )
                    )
                )

                natural_root_position = np.asarray(
                    ik_result["root_position"], dtype=np.float64
                )
                route_root_position = natural_root_position.copy()
                route_root_position[2] = route_default_root_height_m
                runtime_ik_mjcf = Path(
                    str(getattr(self, "_loaded_xml_path", ""))
                ).expanduser()
                destination_table = next(
                    item
                    for item in metadata.get("tables", [])
                    if str(item.get("name")) == str(state["place_table_name"])
                )
                table_quaternion_wxyz = quat_normalize_wxyz(
                    destination_table.get("quaternion", [1.0, 0.0, 0.0, 0.0])
                )
                table_rotation = sRot.from_quat(
                    np.asarray(table_quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
                )
                best_route_height_ik = None
                best_route_root_position = None
                best_route_root_yaw = None
                best_route_score = float("inf")
                route_search: list[dict[str, Any]] = []
                # Score the destination from the exact live carry/default
                # posture, not only from the remote whole-body IK branch.  The
                # latter can be Cartesian-perfect yet require a large arm
                # branch switch after Auto Route.  At this point simulation is
                # paused immediately after post-grasp recovery, so these are
                # precisely the joints the route will preserve while walking.
                live_route_dof_by_name = {
                    str(name): float(value)
                    for name, value in zip(self.dof_names, np.asarray(self.q))
                }
                from scripts.solve_grasp_root_ik_g1 import VLA_PICKER_DOF_NAMES

                for dof_name in VLA_PICKER_DOF_NAMES:
                    if dof_name in live_route_dof_by_name:
                        continue
                    joint_id = mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        str(dof_name),
                    )
                    if joint_id < 0:
                        raise ValueError(
                            f"return-place route scoring joint {dof_name!r} is unavailable"
                        )
                    live_route_dof_by_name[dof_name] = float(
                        self.data.qpos[int(self.model.jnt_qposadr[joint_id])]
                    )
                route_search_seed_source = "measured_recovered_carry_pose"
                if config_bool(
                    os.environ.get("ROUNDTRIP_RETURN_LOCK_CARRY_POSE", "true")
                ):
                    carry_pose_targets = load_locked_carry_pose_dof_targets(
                        self._resolve_runtime_path(
                            state["post_grasp_reverse_motion_file"]
                        ),
                        policy_dof_names=[str(name) for name in self.dof_names],
                        policy_dof_start_index=12,
                        carry_pose_frame=-1,
                    )
                    live_route_dof_by_name.update(carry_pose_targets)
                    route_search_seed_source = (
                        "post_grasp_reverse_terminal_reference_used_by_route_lock"
                    )
                live_route_full_dof = np.asarray(
                    [live_route_dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                    dtype=np.float64,
                )
                # The adaptive target is already moved to the table's safe
                # near-side band.  Do not spend that clearance by pulling the
                # route endpoint back toward the tabletop: previous solutions
                # at the exact minimum clearance were valid IK but unreachable
                # by collision-aware Auto Route.  Zero/outward candidates keep
                # the normal planner's terminal corridor intact.
                normal_offsets_m = [0.0, 0.04]
                # Search only within the already selected near table side.
                # The tangent scan removes small cross-body reach errors.  The
                # normal scan keeps or increases the solver's clearance.
                for tangent_offset_m in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15):
                    for outward_offset_m in normal_offsets_m:
                        candidate_root_position = route_root_position + table_rotation.apply(
                            [tangent_offset_m, outward_offset_m, 0.0]
                        )
                        candidate_root_yaw = table_facing_yaw_rad(
                            metadata,
                            str(state["place_table_name"]),
                            candidate_root_position,
                        )
                        try:
                            candidate_ik = refine_grasp_ik_at_fixed_root(
                                root_position=candidate_root_position,
                                root_yaw_rad=candidate_root_yaw,
                                base_dof=ik_result["dof"],
                                target_site_position=gripper_target_position,
                                target_quaternion_wxyz=gripper_target_quaternion_wxyz,
                                target_site_name=str(
                                    ik_result.get("site_name", "left_gripper_center")
                                ),
                                gripper_side=str(state["gripper_side"]),
                                max_waist_roll_rad=float(
                                    state.get("ik_max_waist_roll_rad", 0.005)
                                ),
                                max_waist_pitch_rad=float(
                                    state.get("ik_max_waist_pitch_rad", 0.45)
                                ),
                                ik_mjcf_path=(
                                    runtime_ik_mjcf
                                    if runtime_ik_mjcf.is_file()
                                    else None
                                ),
                            )
                            route_local_candidate_ik = refine_grasp_ik_at_fixed_root(
                                root_position=candidate_root_position,
                                root_yaw_rad=candidate_root_yaw,
                                base_dof=live_route_full_dof,
                                target_site_position=gripper_target_position,
                                target_quaternion_wxyz=gripper_target_quaternion_wxyz,
                                target_site_name=str(
                                    ik_result.get("site_name", "left_gripper_center")
                                ),
                                gripper_side=str(state["gripper_side"]),
                                max_waist_roll_rad=float(
                                    state.get("ik_max_waist_roll_rad", 0.005)
                                ),
                                max_waist_pitch_rad=float(
                                    state.get("ik_max_waist_pitch_rad", 0.45)
                                ),
                                rotation_weight=float(
                                    state.get(
                                        "roundtrip_place_route_terminal_rotation_weight",
                                        1.20,
                                    )
                                ),
                                ik_mjcf_path=(
                                    runtime_ik_mjcf
                                    if runtime_ik_mjcf.is_file()
                                    else None
                                ),
                                lock_waist_to_base=(
                                    not allow_upright_return_waist_ik
                                ),
                            )
                        except Exception as candidate_exc:
                            route_search.append(
                                {
                                    "tangent_offset_m": tangent_offset_m,
                                    "outward_offset_m": outward_offset_m,
                                    "error": str(candidate_exc),
                                }
                            )
                            continue
                        candidate_position_error = float(
                            candidate_ik.get("position_error_m", float("inf"))
                        )
                        candidate_rotation_error = float(
                            candidate_ik.get("rotation_error_deg", float("inf"))
                        )
                        route_local_position_error = float(
                            route_local_candidate_ik.get(
                                "position_error_m", float("inf")
                            )
                        )
                        route_local_rotation_error = float(
                            route_local_candidate_ik.get(
                                "rotation_error_deg", float("inf")
                            )
                        )
                        route_local_joint_delta = float(
                            np.linalg.norm(
                                np.asarray(
                                    route_local_candidate_ik["dof"],
                                    dtype=np.float64,
                                )
                                - live_route_full_dof
                            )
                        )
                        route_local_acceptable = bool(
                            route_local_position_error <= 0.020
                            and route_local_rotation_error <= 5.0
                        )
                        candidate_score = (
                            route_local_position_error / 0.020
                            + route_local_rotation_error / 5.0
                            + 0.10 * route_local_joint_delta
                            + 0.05
                            * (abs(tangent_offset_m) + abs(outward_offset_m))
                        )
                        route_search.append(
                            {
                                "tangent_offset_m": tangent_offset_m,
                                "outward_offset_m": outward_offset_m,
                                "root_position": candidate_root_position.tolist(),
                                "root_yaw_rad": candidate_root_yaw,
                                "position_error_m": candidate_position_error,
                                "rotation_error_deg": candidate_rotation_error,
                                "route_local_position_error_m": (
                                    route_local_position_error
                                ),
                                "route_local_rotation_error_deg": (
                                    route_local_rotation_error
                                ),
                                "route_local_joint_delta_l2": (
                                    route_local_joint_delta
                                ),
                                "route_local_acceptable": route_local_acceptable,
                                "score": candidate_score,
                            }
                        )
                        if route_local_acceptable and candidate_score < best_route_score:
                            best_route_score = candidate_score
                            # Selection is scored against the actual recovered
                            # carry posture, so execute that same IK branch.
                            # Keeping ``candidate_ik`` here mixed the accepted
                            # live-pose solution with the unrelated natural-IK
                            # branch and could fail the final tolerance gate.
                            best_route_height_ik = route_local_candidate_ik
                            best_route_root_position = candidate_root_position
                            best_route_root_yaw = candidate_root_yaw
                if (
                    best_route_height_ik is None
                    or best_route_root_position is None
                    or best_route_root_yaw is None
                ):
                    raise ValueError("near-side return fixed-root IK search produced no result")
                route_height_ik = best_route_height_ik
                route_root_position = best_route_root_position
                natural_root_error = {
                    "root_position": natural_root_position.tolist(),
                    "position_error_m": float(
                        ik_result.get("position_error_m", float("inf"))
                    ),
                    "rotation_error_deg": float(
                        ik_result.get("rotation_error_deg", float("inf"))
                    ),
                }
                for key, value in route_height_ik.items():
                    ik_result[key] = value
                ik_result["root_position"] = route_root_position.tolist()
                ik_result["root_yaw_rad"] = float(best_route_root_yaw)
                ik_result["root_quaternion_xyzw"] = [
                    0.0,
                    0.0,
                    float(np.sin(0.5 * best_route_root_yaw)),
                    float(np.cos(0.5 * best_route_root_yaw)),
                ]
                ik_result["roundtrip_natural_height_ik"] = natural_root_error
                ik_result["roundtrip_near_side_fixed_root_search"] = route_search
                ik_result["roundtrip_route_search_seed_source"] = (
                    route_search_seed_source
                )
                ik_result["roundtrip_return_upright_allow_waist_ik"] = (
                    allow_upright_return_waist_ik
                )
                logger.info(
                    "Round-trip return IK diagnostics: target_center={}, natural={}, "
                    "route_root={}, refined_position_error_m={:.4f}, "
                    "refined_rotation_error_deg={:.2f}",
                    gripper_target_position.tolist(),
                    natural_root_error,
                    route_root_position.tolist(),
                    float(ik_result.get("position_error_m", float("inf"))),
                    float(ik_result.get("rotation_error_deg", float("inf"))),
                )
            goal_position = np.asarray(ik_result["root_position"], dtype=np.float64)
            goal_yaw = float(ik_result["root_yaw_rad"])
            use_near_side_return_root = bool(
                leg == "return" and str(state.get("gripper_side")) == "left"
            )
            if (
                config_bool(state.get("roundtrip_match_pickup_root_pose", True))
                and not use_near_side_return_root
            ):
                approach_result = state.get("approach_result")
                approach_constraints_candidates: list[str | Path] = []
                if isinstance(approach_result, dict) and approach_result.get("constraints"):
                    approach_constraints_candidates.append(approach_result["constraints"])
                for candidate_key in (
                    "approach_constraints_file",
                    "approach_constraints_override_path",
                ):
                    if state.get(candidate_key):
                        approach_constraints_candidates.append(state[candidate_key])

                source_constraints_path = next(
                    (
                        self._resolve_runtime_path(candidate)
                        for candidate in approach_constraints_candidates
                        if self._resolve_runtime_path(candidate).is_file()
                    ),
                    None,
                )
                if source_constraints_path is None:
                    raise FileNotFoundError(
                        "round-trip placement cannot match the pickup root pose because "
                        "the approach Auto Route constraints are unavailable"
                    )
                source_constraints = json.loads(
                    source_constraints_path.read_text(encoding="utf-8")
                )
                source_root_position, source_root_yaw = (
                    planned_auto_route_terminal_root_pose(source_constraints)
                )
                mapped_root_position, mapped_root_yaw = map_root_pose_between_tables(
                    metadata,
                    str(state["pick_table_name"]),
                    str(state["place_table_name"]),
                    source_root_position,
                    source_root_yaw,
                )
                # Preserve the placement solver's root height; table-local pose
                # matching controls only the Auto Route plane and terminal yaw.
                mapped_root_position[2] = goal_position[2]

                from scripts.solve_grasp_root_ik_g1 import (
                    refine_grasp_ik_at_fixed_root,
                )

                runtime_ik_mjcf = Path(
                    str(getattr(self, "_loaded_xml_path", ""))
                ).expanduser()
                fixed_root_ik = refine_grasp_ik_at_fixed_root(
                    root_position=mapped_root_position,
                    root_yaw_rad=mapped_root_yaw,
                    base_dof=ik_result["dof"],
                    target_site_position=gripper_target_position,
                    target_quaternion_wxyz=gripper_target_quaternion_wxyz,
                    target_site_name=str(
                        ik_result.get(
                            "site_name",
                            "left_gripper_center"
                            if str(state["gripper_side"]) == "left"
                            else "right_gripper_center",
                        )
                    ),
                    gripper_side=str(state["gripper_side"]),
                    max_waist_roll_rad=float(
                        state.get("ik_max_waist_roll_rad", 0.005)
                    ),
                    max_waist_pitch_rad=float(
                        state.get("ik_max_waist_pitch_rad", 0.45)
                    ),
                    ik_mjcf_path=(
                        runtime_ik_mjcf if runtime_ik_mjcf.is_file() else None
                    ),
                )
                original_root_position = goal_position.copy()
                original_root_yaw = goal_yaw
                for key, value in fixed_root_ik.items():
                    ik_result[key] = value
                goal_position = mapped_root_position
                goal_yaw = mapped_root_yaw
                ik_result["root_quaternion_xyzw"] = [
                    0.0,
                    0.0,
                    float(np.sin(0.5 * goal_yaw)),
                    float(np.cos(0.5 * goal_yaw)),
                ]
                ik_result["target_gripper_center_position"] = (
                    gripper_target_position.tolist()
                )
                ik_result["target_gripper_center_quaternion_wxyz"] = list(
                    gripper_target_quaternion_wxyz
                )
                ik_result["roundtrip_pickup_root_pose_match"] = {
                    "applied": True,
                    "source_constraints": str(source_constraints_path),
                    "source_table": str(state["pick_table_name"]),
                    "destination_table": str(state["place_table_name"]),
                    "source_root_position": source_root_position.tolist(),
                    "source_root_yaw_rad": float(source_root_yaw),
                    "mapped_root_position": mapped_root_position.tolist(),
                    "mapped_root_yaw_rad": float(mapped_root_yaw),
                    "unmapped_ik_root_position": original_root_position.tolist(),
                    "unmapped_ik_root_yaw_rad": float(original_root_yaw),
                    "fixed_root_position_error_m": float(
                        fixed_root_ik["position_error_m"]
                    ),
                    "fixed_root_rotation_error_deg": float(
                        fixed_root_ik["rotation_error_deg"]
                    ),
                }
            elif use_near_side_return_root:
                # The dual-bottle return deliberately targets table A's side
                # nearest table B.  Reapplying the legacy table-to-table
                # pickup-root mapping here would overwrite that solved root
                # with the old far-side endpoint and make the fixed-root IK
                # miss by roughly the table separation.
                ik_result["roundtrip_pickup_root_pose_match"] = {
                    "applied": False,
                    "reason": "preserve_near_source_table_return_root",
                }
            max_place_position_error_m = float(
                state.get("ik_grasp_max_position_error_m", 0.020)
            )
            max_place_rotation_error_deg = float(
                state.get("ik_grasp_max_rotation_error_deg", 5.0)
            )
            place_position_error_m = float(
                ik_result.get("position_error_m", float("inf"))
            )
            place_rotation_error_deg = float(
                ik_result.get("rotation_error_deg", float("inf"))
            )
            if (
                not np.isfinite(place_position_error_m)
                or not np.isfinite(place_rotation_error_deg)
                or place_position_error_m > max_place_position_error_m
                or place_rotation_error_deg > max_place_rotation_error_deg
            ):
                raise ValueError(
                    "round-trip placement IK is outside the physical execution "
                    "tolerance: "
                    f"position={place_position_error_m:.4f}m > "
                    f"{max_place_position_error_m:.4f}m or "
                    f"rotation={place_rotation_error_deg:.2f}deg > "
                    f"{max_place_rotation_error_deg:.2f}deg"
                )
            desired_table_yaw = table_facing_yaw_rad(
                ik_metadata,
                str(state["place_table_name"]),
                goal_position,
            )
            facing_error_deg = float(
                np.degrees(abs(wrap_to_pi_float(goal_yaw - desired_table_yaw)))
            )
            max_facing_error_deg = float(
                os.environ.get("ROUNDTRIP_PLACE_MAX_FACING_ERROR_DEG", "1.0")
            )
            ik_result["roundtrip_table_facing_yaw_rad"] = desired_table_yaw
            ik_result["roundtrip_table_facing_error_deg"] = facing_error_deg
            ik_result["roundtrip_table_facing_max_error_deg"] = max_facing_error_deg
            if facing_error_deg > max_facing_error_deg:
                raise ValueError(
                    "round-trip placement IK does not face the destination table: "
                    f"error={facing_error_deg:.3f}deg > {max_facing_error_deg:.3f}deg"
                )

            default_template_path = self._resolve_runtime_path(
                os.environ.get(
                    "MANUAL_ROUTE_DEFAULT_POSE_PATH",
                    "data/g1_interactive_ik_projects/shared/manual_route_default_pose_g1.json",
                )
            )
            default_pose = json.loads(default_template_path.read_text(encoding="utf-8"))
            default_pose.update(
                {
                    "terminal_hand": "LeftHand" if state["gripper_side"] == "left" else "RightHand",
                    "root_y": float(root_positions[default_frame_index, 1]),
                    "root_2d": [0.0, 0.0],
                    "local_joints_rot": local_rot_mats[default_frame_index]
                    .astype(float)
                    .tolist(),
                    "source": default_pose_source,
                }
            )
            shoulder_roll_lift_rad = float(
                os.environ.get("ROUNDTRIP_DEFAULT_SHOULDER_ROLL_LIFT_RAD", "0.0")
            )
            if abs(shoulder_roll_lift_rad) > 1e-12:
                default_pose["roundtrip_default_pose_adjustment"] = {
                    "applied": True,
                    "shoulder_roll_lift_rad": shoulder_roll_lift_rad,
                    "left_shoulder_roll_delta_rad": shoulder_roll_lift_rad,
                    "right_shoulder_roll_delta_rad": -shoulder_roll_lift_rad,
                    "scope": "g1_bottle_roundtrip",
                }
            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            default_pose_path = output_dir / f"roundtrip_{leg}_carry_start_pose.json"
            constraints_path = output_dir / f"roundtrip_{leg}_manual_place_constraints.json"
            summary_path = output_dir / f"roundtrip_{leg}_manual_place_constraints.summary.json"
            ik_result_path = output_dir / f"roundtrip_{leg}_place_ik.json"
            default_pose_path.write_text(json.dumps(default_pose, indent=2) + "\n", encoding="utf-8")
            ik_result_path.write_text(json.dumps(ik_result, indent=2) + "\n", encoding="utf-8")
            state["roundtrip_place_ik_result_path"] = str(ik_result_path)
            state["roundtrip_place_terminal_root_position"] = (
                goal_position.tolist()
            )
            state["roundtrip_place_table_facing_yaw_rad"] = goal_yaw
            state["roundtrip_place_gripper_target"] = {
                "position": gripper_target_position.tolist(),
                "quaternion_wxyz": gripper_target_quaternion_wxyz.tolist(),
                "object_position": desired_object_position.tolist(),
                "object_quaternion_wxyz": desired_object_quaternion_wxyz,
            }
            state["roundtrip_place_current_gripper_target"] = copy.deepcopy(
                state["roundtrip_place_gripper_target"]
            )

            start_position = np.asarray(getattr(self, "pos", [0.0, 0.0, 0.0]), dtype=np.float64)
            start_yaw = float(np.asarray(getattr(self, "rpy", [0.0, 0.0, 0.0]), dtype=np.float64)[2])
            # MuJoCo is paused while this request is generated, so this is the
            # exact live root pose that the returned carry motion must join.
            state["roundtrip_place_continuity_root_xy"] = (
                start_position[:2].astype(float).tolist()
            )
            state["roundtrip_place_continuity_root_yaw_rad"] = start_yaw
            command = [
                sys.executable,
                "scripts/build_auto_route_constraints.py",
                "--scene-metadata", str(metadata_path),
                "--start", str(float(start_position[0])), str(float(start_position[1])), str(start_yaw),
                "--goal", str(float(goal_position[0])), str(float(goal_position[1])), str(goal_yaw),
                "--output", str(constraints_path),
                "--summary-output", str(summary_path),
                "--frames", str(manual_place_frames),
                "--default-pose-path", str(default_pose_path),
                "--target-object-name", str(state["place_object_target_name"]),
                "--gripper-side", str(state["gripper_side"]),
                "--safety-margin-m",
                str(
                    float(
                        os.environ.get(
                            "ROUNDTRIP_CARRY_ROUTE_SAFETY_MARGIN_M",
                            "0.06",
                        )
                    )
                ),
                "--carry-only",
                "--preserve-start-pose",
                "--anchor-min-distance-m", "0.01",
            ]
            completed = subprocess.run(
                command,
                cwd=Path.cwd(),
                capture_output=True,
                text=True,
                check=False,
                timeout=float(os.environ.get("ROUNDTRIP_MANUAL_ROUTE_TIMEOUT_S", "180")),
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"builder returncode={completed.returncode}, stdout={completed.stdout!r}, stderr={completed.stderr!r}"
                )
            route_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            manual_summary = route_summary.get(
                "manual_route_constraints", route_summary
            )
            route_root_end_frame = manual_summary.get(
                "manual_route_root_end_frame"
            )
            if route_root_end_frame is None:
                raise ValueError(
                    "round-trip Auto Route summary has no "
                    "manual_route_root_end_frame"
                )
            state["roundtrip_place_route_root_end_frame"] = int(
                route_root_end_frame
            )
            state["roundtrip_place_route_summary_path"] = str(summary_path)
            logger.info(
                "Built round-trip {} Auto Route carry constraints from recovered "
                "default frame {}: {} (frames={}, root_end_frame={})",
                leg,
                default_frame_index,
                constraints_path,
                manual_place_frames,
                int(route_root_end_frame),
            )
            return {
                "constraints_path": str(constraints_path),
                "num_frames": manual_place_frames,
            }
        except Exception as exc:
            logger.warning("Could not build round-trip Manual Route carry constraints; using generic place route: {}", exc)
            return None
