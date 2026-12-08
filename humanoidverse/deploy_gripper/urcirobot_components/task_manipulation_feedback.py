"""Focused task-manipulation mixin extracted from the public facade."""

from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation_common import *  # noqa: F401,F403

class TaskManipulationFeedbackMixin:
    def _phase_keypoint_replans_remaining(
        self,
        state: dict[str, Any],
        *,
        phase_index: int = 0,
    ) -> Optional[int]:
        """Return the remaining v2 failure-triggered replan budget."""

        if not config_bool(state.get("phase_keypoint_runtime_enabled", False)):
            return None
        plan = self._phase_keypoint_runtime_plan(state)
        if str(plan.get("schema")) != "g1_interactive_phase_keypoints_v2":
            return None
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            phase_runtime_compensation_authorization,
        )

        authorization = phase_runtime_compensation_authorization(
            plan, int(phase_index)
        )
        if not bool(authorization["enabled"]):
            return None
        compensation = plan["phases"][int(phase_index)]["runtime_compensation"]
        required = max(1, int(compensation["replan_attempts"]))
        completed = int(state.get("pickup_palm_replan_count", 0))
        return max(0, required - completed)

    def _clear_phase_keypoint_compensation_for_sonic(
        self,
        state: dict[str, Any],
        *,
        reason: str,
    ) -> None:
        """Release IK compensation ownership before a SONIC reference starts."""

        runtime_state = state.get("phase_keypoint_runtime_state")
        if not isinstance(runtime_state, dict):
            return
        from scripts.g1_interactive_ik_planner_core import (
            clear_runtime_keypoint_corrections,
        )

        cleared = clear_runtime_keypoint_corrections(
            runtime_state,
            reason=str(reason),
        )
        state["phase_keypoint_last_sonic_clear"] = cleared
        logger.info(
            "Cleared phase-keypoint IK compensation before SONIC ownership: {}",
            cleared,
        )

    def _phase_keypoint_runtime_plan(self, state: dict[str, Any]) -> dict[str, Any]:
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            load_phase_keypoint_plan,
        )

        plan = state.get("phase_keypoint_plan")
        if not isinstance(plan, dict):
            plan = load_phase_keypoint_plan(state["phase_keypoint_plan_file"])
            state["phase_keypoint_plan"] = plan
        return plan

    def _phase_keypoint_grasp_keypoint(
        self,
        state: dict[str, Any],
        *,
        phase_index: int = 0,
    ) -> str:
        """Return the single object-bound hand authored for a grasp phase."""

        plan = self._phase_keypoint_runtime_plan(state)
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            phase_runtime_compensation_authorization,
        )

        authorization = phase_runtime_compensation_authorization(
            plan, int(phase_index)
        )
        candidates = [
            keypoint
            for keypoint in authorization["authorized_keypoints"]
            if keypoint in {"left_hand", "right_hand"}
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Phase-keypoint grasp feedback requires exactly one active "
                f"object-relative hand, got {candidates}"
            )
        return candidates[0]

    def _phase_keypoint_live_object_poses(
        self,
        plan: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        from scripts.g1_interactive_ik_planner_core import (
            ASSET_BASE_LINK_FRAME_KIND,
        )

        required_bases: set[str] = set()
        for phase in plan.get("phases", []):
            for target in phase.get("keypoints", {}).values():
                if not bool(target.get("active", False)) or str(
                    target.get("representation", "")
                ) != "object_relative":
                    continue
                if str(target.get("binding_frame_kind", "")) != (
                    ASSET_BASE_LINK_FRAME_KIND
                ):
                    raise ValueError(
                        "Runtime object-relative target is not expressed in "
                        "the immutable asset-base frame"
                    )
                required_bases.add(str(target["object_name"]))
        poses: dict[str, dict[str, Any]] = {}
        for authored in plan["objects_at_authoring_time"]:
            name = str(authored["name"])
            if name not in required_bases:
                continue
            live = self._get_pick_place_live_object_pose(name)
            if isinstance(live, dict):
                poses[name] = {
                    "position": np.asarray(
                        live["position"], dtype=np.float64
                    ).tolist(),
                    "quaternion_wxyz": np.asarray(
                        quat_normalize_wxyz(live["quaternion_wxyz"]),
                        dtype=np.float64,
                    ).tolist(),
                }
            else:
                poses[name] = {
                    "position": list(authored["position"]),
                    "quaternion_wxyz": list(authored["quaternion_wxyz"]),
                }
        missing = sorted(required_bases - set(poses))
        if missing:
            raise KeyError(
                f"Missing live immutable asset-base poses for bindings: {missing}"
            )
        return poses

    def _phase_keypoint_bound_hand_feedback(
        self,
        state: dict[str, Any],
        *,
        phase_index: int,
        keypoint: str,
    ) -> dict[str, Any]:
        """Resolve and measure the exact robot keypoint bound in the UI."""

        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            bound_keypoint_feedback_error,
        )
        from scripts.g1_interactive_ik_planner_core import frame_pose

        plan = self._phase_keypoint_runtime_plan(state)
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            phase_runtime_compensation_authorization,
        )

        authorization = phase_runtime_compensation_authorization(
            plan, int(phase_index)
        )
        if str(keypoint) not in authorization["authorized_keypoints"]:
            raise PermissionError(
                f"Phase {int(phase_index)} does not authorize rollout "
                f"compensation for keypoint {keypoint!r}"
            )
        runtime_state = state.get("phase_keypoint_runtime_state")
        if not isinstance(runtime_state, dict):
            raise RuntimeError("Phase-keypoint runtime state is unavailable")
        project = json.loads(
            Path(plan["project_path"]).read_text(encoding="utf-8")
        )
        binding = project["robot"]["keypoint_bindings"][str(keypoint)]
        actual_position, actual_quaternion = frame_pose(
            self.model, self.data, binding
        )
        feedback = bound_keypoint_feedback_error(
            plan=plan,
            runtime_state=runtime_state,
            phase_index=int(phase_index),
            keypoint=str(keypoint),
            live_object_poses=self._phase_keypoint_live_object_poses(plan),
            live_keypoint_position=actual_position,
            live_keypoint_quaternion_wxyz=actual_quaternion,
        )
        compensation = plan["phases"][int(phase_index)][
            "runtime_compensation"
        ]
        attempt_only = str(plan.get("schema")) == (
            "g1_interactive_phase_keypoints_v2"
        )
        feedback["compensation_contract"] = (
            "attempt_only_v2" if attempt_only else "legacy_gate_v1"
        )
        if attempt_only:
            feedback["replan_attempts"] = int(
                compensation["replan_attempts"]
            )
            feedback["within_gate"] = None
            feedback["position_gate_m"] = None
            feedback["rotation_gate_deg"] = None
            feedback["rotation_gate_enforced_for_position_compensation"] = False
            state["phase_keypoint_grasp_gate"] = copy.deepcopy(feedback)
            return feedback
        authored_position_gate_m = float(compensation["position_gate_m"])
        feedback["authored_position_gate_m"] = authored_position_gate_m
        # The interactive artifact explicitly owns its physical phase gate.
        # Legacy task-level palm thresholds describe the old fixed grasp-point
        # pipeline and must not silently tighten a user-authored bound-keypoint
        # contract.
        feedback["task_physical_position_gate_m"] = None
        feedback["position_gate_m"] = authored_position_gate_m
        feedback["rotation_gate_deg"] = float(
            compensation["rotation_gate_deg"]
        )
        feedback["rotation_gate_enforced_for_position_compensation"] = False
        feedback["within_gate"] = bool(
            float(feedback["position_error_m"])
            <= float(feedback["position_gate_m"])
        )
        state["phase_keypoint_grasp_gate"] = copy.deepcopy(feedback)
        return feedback

    def _plan_phase_keypoint_runtime_motion(
        self,
        state: dict[str, Any],
        *,
        phase_index: int,
        source_motion_file: str | Path,
    ) -> dict[str, Any]:
        """Solve one authored phase synchronously while MuJoCo is frozen."""

        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            plan_phase_keypoint_motion,
        )
        from scripts.g1_interactive_ik_planner_core import (
            new_phase_keypoint_runtime_state,
        )

        plan = self._phase_keypoint_runtime_plan(state)
        runtime_state = state.get("phase_keypoint_runtime_state")
        if not isinstance(runtime_state, dict):
            runtime_state = new_phase_keypoint_runtime_state(plan)
            state["phase_keypoint_runtime_state"] = runtime_state
        output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        generation = len(state.get("phase_keypoint_runtime_summaries", [])) + 1
        output_path = output_dir / (
            f"phase_keypoint_{int(phase_index):02d}_"
            f"attempt_{int(state.get('attempt_index', 0)):03d}_"
            f"gen_{generation:03d}.pkl"
        )
        sim_time_before = float(self.data.time)
        wall_start = time.monotonic()
        summary = plan_phase_keypoint_motion(
            plan=plan,
            phase_index=int(phase_index),
            source_motion_file=source_motion_file,
            runtime_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
            output_motion_file=output_path,
            live_object_poses=self._phase_keypoint_live_object_poses(plan),
            runtime_state=runtime_state,
        )
        sim_time_after = float(self.data.time)
        if abs(sim_time_after - sim_time_before) > 1.0e-12:
            raise RuntimeError(
                "MuJoCo time advanced during phase-keypoint planning: "
                f"{sim_time_before:.9f} -> {sim_time_after:.9f}"
            )
        summary["simulation_time_before_s"] = sim_time_before
        summary["simulation_time_after_s"] = sim_time_after
        summary["simulation_time_advanced_s"] = 0.0
        summary["wall_planning_time_s"] = time.monotonic() - wall_start
        output_path.with_suffix(".json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        state.setdefault("phase_keypoint_runtime_summaries", []).append(summary)
        logger.info(
            "Phase-keypoint {} ({}) planned in {:.3f}s with MuJoCo frozen at "
            "t={:.6f}s; active keypoints={}, maximum position error={:.4f}m.",
            int(phase_index),
            summary["phase_name"],
            float(summary["wall_planning_time_s"]),
            sim_time_after,
            summary["runtime_owned_keypoints"],
            float(summary["ik_record"]["position_error_m"]),
        )
        return summary

    def _start_phase_keypoint_grasp_compensation(
        self,
        state: dict[str, Any],
        *,
        failure_reason: str,
    ) -> bool:
        """Re-solve all Phase-0 constraints after a measured hand tracking miss."""

        from scripts.g1_interactive_ik_planner_core import (
            apply_runtime_keypoint_correction,
        )

        plan = self._phase_keypoint_runtime_plan(state)
        phase = plan["phases"][0]
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            phase_runtime_compensation_authorization,
        )

        authorization = phase_runtime_compensation_authorization(plan, 0)
        if not bool(authorization["enabled"]):
            return False
        compensation = phase["runtime_compensation"]
        previous_count = int(state.get("pickup_palm_replan_count", 0))
        attempt_only = str(plan.get("schema")) == (
            "g1_interactive_phase_keypoints_v2"
        )
        max_attempts = int(
            compensation[
                "replan_attempts" if attempt_only else "max_replan_attempts"
            ]
        )
        if previous_count >= max_attempts:
            return False
        previous_wall_s = float(
            state.get("pickup_palm_replan_total_wall_s", 0.0)
        )
        runtime_state = state.get("phase_keypoint_runtime_state")
        if not isinstance(runtime_state, dict):
            return False
        feedback = self._phase_keypoint_bound_hand_feedback(
            state,
            phase_index=0,
            keypoint=self._phase_keypoint_grasp_keypoint(state),
        )
        position_error = np.asarray(
            feedback["position_error_world"], dtype=np.float64
        )
        position_error_norm = float(feedback["position_error_m"])
        rotation_error_deg = float(feedback["rotation_error_deg"])
        if not attempt_only and bool(feedback["within_gate"]):
            logger.info(
                "Phase-0 live bound-keypoint gate passed without replanning: "
                "position={:.4f}/{:.4f}m, rotation={:.2f}/{:.2f}deg "
                "(rotation diagnostic only).",
                position_error_norm,
                float(feedback["position_gate_m"]),
                rotation_error_deg,
                float(feedback["rotation_gate_deg"]),
            )
            return False
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            live_bound_base_single_sample_compensation,
        )

        previous_compensated_target = np.asarray(
            feedback["current_reference_position_world"], dtype=np.float64
        )
        base_target_for_offset = np.asarray(
            feedback["physical_goal_position_world"], dtype=np.float64
        )
        single_sample = live_bound_base_single_sample_compensation(
            base_target_position_world=feedback["physical_goal_position_world"],
            live_keypoint_position_world=feedback["live_keypoint_position_world"],
            current_position_delta_world=(
                previous_compensated_target - base_target_for_offset
            ),
            gain=float(compensation["gain"]),
        )
        correction = np.asarray(
            single_sample["incremental_position_delta_world"], dtype=np.float64
        )
        base_target = np.asarray(
            single_sample["base_target_position_world"], dtype=np.float64
        )
        compensated_target = np.asarray(
            single_sample["compensated_target_position_world"], dtype=np.float64
        )
        runtime_snapshot = copy.deepcopy(runtime_state)
        event = apply_runtime_keypoint_correction(
            plan,
            runtime_state,
            start_phase_index=0,
            keypoint=self._phase_keypoint_grasp_keypoint(state),
            position_delta_world=correction,
            # Tracking-bias compensation translates the current authored
            # palm target. Do not accumulate measured wrist rotations: the
            # manually authored orientation remains the source of truth and
            # repeated rotation deltas can flip the full-body IK branch.
            rotation_delta_wxyz=(1.0, 0.0, 0.0, 0.0),
        )
        if not np.allclose(
            np.asarray(event["position_delta_world"], dtype=np.float64),
            np.asarray(
                single_sample["cumulative_position_delta_world"],
                dtype=np.float64,
            ),
            atol=1.0e-12,
            rtol=0.0,
        ):
            runtime_state.clear()
            runtime_state.update(runtime_snapshot)
            raise RuntimeError(
                "Phase-0 compensation state disagrees with the cumulative "
                "immutable-preset update"
            )
        attempt = previous_count + 1
        state["pickup_palm_replan_count"] = attempt
        wall_start = time.monotonic()
        try:
            summary = self._plan_phase_keypoint_runtime_motion(
                state,
                phase_index=0,
                source_motion_file=state["approach_motion_file"],
            )
            elapsed = time.monotonic() - wall_start
            total_wall_s = previous_wall_s + elapsed
            state["pickup_palm_replan_total_wall_s"] = total_wall_s
            state["pickup_palm_replan_summary"] = summary
            state["phase_keypoint_grasp_gate"] = feedback
            state["approach_motion_file"] = summary["motion_file"]
            self.set_gripper_state("open")
            self.replace_active_motion(summary["motion_file"])
            self._force_stand_reference = False
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            state["stage"] = "track_pick_motion"
            logger.warning(
                "Phase-0 full-body compensation {} ready; measured_error={}m, "
                "live_hand_keypoint={}, gate_base_target={}, "
                "previous_compensated_target={}, new_compensated_target={}, "
                "incremental_delta={}, cumulative_delta={}, "
                "gate_uses_compensated_target=false, "
                "MuJoCo stayed frozen "
                "and all authored keypoints were re-solved.",
                attempt,
                np.round(correction, 5).tolist(),
                np.round(feedback["live_keypoint_position_world"], 5).tolist(),
                np.round(base_target, 5).tolist(),
                np.round(previous_compensated_target, 5).tolist(),
                np.round(compensated_target, 5).tolist(),
                np.round(
                    single_sample["incremental_position_delta_world"], 5
                ).tolist(),
                np.round(event["position_delta_world"], 5).tolist(),
            )
        except Exception as exc:
            runtime_state.clear()
            runtime_state.update(runtime_snapshot)
            # Only a successfully generated and activated cumulative-target
            # reference consumes one bounded retry attempt.
            state["pickup_palm_replan_count"] = previous_count
            state["pickup_palm_replan_total_wall_s"] = (
                previous_wall_s + time.monotonic() - wall_start
            )
            logger.exception("Phase-0 full-body compensation failed: {}", exc)
            return False
        return True

    def _advance_phase_keypoint_place_motion(
        self,
        state: dict[str, Any],
    ) -> bool:
        """Plan and start the next authored post-grasp spatial phase JIT."""

        indices = [
            int(index)
            for index in state.get("phase_keypoint_place_phase_indices", [])
        ]
        current = state.get("phase_keypoint_current_place_phase_index")
        if current is None or int(current) not in indices:
            return False
        current_offset = indices.index(int(current))
        if current_offset + 1 >= len(indices):
            return False
        next_index = indices[current_offset + 1]
        try:
            summary = self._plan_phase_keypoint_runtime_motion(
                state,
                phase_index=next_index,
                source_motion_file=state["place_motion_file"],
            )
        except Exception as exc:
            logger.exception(
                "Could not plan Task2 full-body Phase {}: {}", next_index, exc
            )
            self.request_auto_reset(
                f"Task2 full-body Phase {next_index} planning failed: {exc}"
            )
            return True
        state["phase_keypoint_current_place_phase_index"] = next_index
        state["place_motion_file"] = summary["motion_file"]
        state["place_result"] = summary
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
            "Previous manipulation phase completed; tracking JIT full-body "
            "Phase {} directly from its reference endpoint.",
            next_index,
        )
        return True

    def _get_pick_place_live_object_position(
        self,
        object_name: str,
        resolved_target: Optional[dict] = None,
    ) -> Optional[np.ndarray]:
        getter = getattr(self, "get_pick_place_live_object_position", None)
        if callable(getter):
            position = getter(object_name)
            if position is not None:
                position = np.asarray(position, dtype=np.float64)
                if position.shape == (3,) and np.isfinite(position).all():
                    return position
        if isinstance(resolved_target, dict):
            position = np.asarray(
                resolved_target.get("object_world_position", [np.nan, np.nan, np.nan]),
                dtype=np.float64,
            )
            if position.shape == (3,) and np.isfinite(position).all():
                return position
        return None

    def _get_pick_place_live_object_pose(self, object_name: str) -> Optional[dict[str, np.ndarray]]:
        getter = getattr(self, "get_pick_place_live_object_pose", None)
        pose = getter(object_name) if callable(getter) else None
        if not isinstance(pose, dict):
            return None
        position = np.asarray(pose.get("position"), dtype=np.float64)
        quaternion = np.asarray(pose.get("quaternion_wxyz"), dtype=np.float64)
        if (
            position.shape != (3,)
            or quaternion.shape != (4,)
            or not np.isfinite(position).all()
            or not np.isfinite(quaternion).all()
        ):
            return None
        return {"position": position, "quaternion_wxyz": quaternion}

    def _get_pick_place_live_grasp_capture_position(
        self,
        object_name: str,
        resolved_target: dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Transform the authored object-local grasp center by the live pose.

        A free-joint position is commonly the mesh origin (the Task3 bottle's
        origin is at its base), not the point that belongs in the palm.  Palm
        precision gates must therefore follow the annotated grasp center as
        the object translates or rotates.
        """

        live_pose = self._get_pick_place_live_object_pose(object_name)
        if live_pose is None or not isinstance(resolved_target, dict):
            return self._get_pick_place_live_object_position(
                object_name, resolved_target
            )
        authored_object_position = np.asarray(
            resolved_target.get("object_world_position"), dtype=np.float64
        )
        authored_object_quaternion = np.asarray(
            resolved_target.get(
                "object_world_quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]
            ),
            dtype=np.float64,
        )
        authored_grasp_position = resolve_target_world_position(
            resolved_target,
            position_source="grasp",
            point_role="center",
        )
        if (
            authored_object_position.shape != (3,)
            or authored_object_quaternion.shape != (4,)
            or authored_grasp_position is None
            or not np.isfinite(authored_object_position).all()
            or not np.isfinite(authored_object_quaternion).all()
        ):
            return np.asarray(live_pose["position"], dtype=np.float64)
        authored_rotation = quat_wxyz_to_matrix(
            quat_normalize_wxyz(authored_object_quaternion)
        )
        live_rotation = quat_wxyz_to_matrix(
            quat_normalize_wxyz(live_pose["quaternion_wxyz"])
        )
        local_grasp_offset = authored_rotation.T @ (
            np.asarray(authored_grasp_position, dtype=np.float64)
            - authored_object_position
        )
        return np.asarray(live_pose["position"], dtype=np.float64) + (
            live_rotation @ local_grasp_offset
        )

    def _get_pick_place_pre_release_palm_target_position(
        self,
        state: dict[str, Any],
        place_target: dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Resolve the physical hand target authored by the active place IK.

        Container metadata describes the desired *object* drop point.  Task3's
        staged pedal/drop IK deliberately keeps the palm much higher so the
        bottle clears the rim.  A release gate must compare the measured palm
        against that terminal IK hand target, never against the object centre
        inside the box.
        """

        task10_summary = state.get("task10_pedal_drop_ik_summary")
        if isinstance(task10_summary, dict):
            target = np.asarray(
                task10_summary.get("hand_target_world"), dtype=np.float64
            )
            if target.shape == (3,) and np.isfinite(target).all():
                return target
        if config_bool(state.get("task10_pedal_drop_ik_enabled", False)):
            target = np.asarray(
                state.get("task10_drop_hand_target_world"), dtype=np.float64
            )
            if target.shape == (3,) and np.isfinite(target).all():
                return target
        sequential_target = state.get("roundtrip_place_current_gripper_target")
        if isinstance(sequential_target, dict):
            target = np.asarray(
                sequential_target.get("position"), dtype=np.float64
            )
            if target.shape == (3,) and np.isfinite(target).all():
                return target
        target = resolve_target_world_position(
            place_target,
            position_source="grasp",
            point_role="center",
        )
        if target is None:
            target = place_target.get("grasp_world_position")
        if target is None:
            return None
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            return None
        return target

    def _pick_place_pre_release_containment_xy_result(
        self,
        state: dict[str, Any],
        place_target: dict[str, Any],
    ) -> dict[str, Any]:
        """Check that opening the hand is geometrically safe.

        Z containment is intentionally deferred until after release and gravity;
        before opening the hand, the object must remain above the rim.  Rigid
        insertion keeps the strict full-footprint gate.  Free-drop placement
        instead checks the object's geometric centre with the task-declared
        drop-point clearance, because requiring the held long axis or its
        current cross-section to be inside the opening can deadlock before the
        gripper is allowed to open.  Gravity and the final strict containment
        check own the post-release tumble/settle outcome.

        The final post-release success check remains the strict task-level
        containment test in both modes.
        """
        pose = self._get_pick_place_live_object_pose(
            state["pick_object_target_name"]
        )
        containment = place_target.get("containment")
        local_bounds = place_target.get("local_bounds")
        if pose is None:
            return {"success": False, "reason": "live object pose unavailable"}
        if not isinstance(containment, dict) or not isinstance(local_bounds, dict):
            return {
                "success": False,
                "reason": "containment or local object bounds unavailable",
            }
        lower = np.asarray(containment.get("min"), dtype=np.float64)
        upper = np.asarray(containment.get("max"), dtype=np.float64)
        local_min = np.asarray(local_bounds.get("min"), dtype=np.float64)
        local_max = np.asarray(local_bounds.get("max"), dtype=np.float64)
        margin = np.asarray(
            containment.get("boundary_margin_m", 0.0), dtype=np.float64
        )
        if margin.shape == ():
            margin = np.repeat(float(margin), 3)
        if any(
            values.shape != (3,) or not np.isfinite(values).all()
            for values in (lower, upper, local_min, local_max, margin)
        ):
            return {"success": False, "reason": "invalid containment geometry"}
        effective_lower = lower + margin
        effective_upper = upper - margin
        local_corners = np.asarray(
            [
                [x, y, z]
                for x in (local_min[0], local_max[0])
                for y in (local_min[1], local_max[1])
                for z in (local_min[2], local_max[2])
            ],
            dtype=np.float64,
        )
        rotation = np.asarray(
            quat_wxyz_to_matrix(pose["quaternion_wxyz"]), dtype=np.float64
        )
        world_corners = local_corners @ rotation.T + pose["position"]
        world_min = np.min(world_corners, axis=0)
        world_max = np.max(world_corners, axis=0)
        full_footprint_inside_xy = np.logical_and(
            world_min[:2] >= effective_lower[:2],
            world_max[:2] <= effective_upper[:2],
        )
        container_geometry = place_target.get("placement", {}).get(
            "container_geometry", {}
        )
        rim_z = float(container_geometry.get("rim_z", upper[2]))
        release_rim_clearance_m = max(
            0.0,
            float(
                os.environ.get(
                    "PICK_PLACE_PRE_RELEASE_OBJECT_RIM_CLEARANCE_M",
                    "0.01",
                )
            ),
        )
        above_rim = bool(
            np.isfinite(rim_z)
            and world_min[2] >= rim_z + release_rim_clearance_m
        )
        footprint_span_xy = world_max[:2] - world_min[:2]
        opening_span_xy = effective_upper[:2] - effective_lower[:2]
        footprint_fits_xy = footprint_span_xy <= opening_span_xy
        release_gate_mode = str(
            os.environ.get(
                "PICK_PLACE_PRE_RELEASE_CONTAINMENT_MODE",
                "full_footprint",
            )
        ).strip().lower()
        if release_gate_mode not in {"full_footprint", "gravity_drop"}:
            return {
                "success": False,
                "reason": (
                    "unsupported pre-release containment mode "
                    f"{release_gate_mode!r}"
                ),
            }
        replan_clearance_m = max(
            0.0,
            float(
                os.environ.get(
                    "PICK_PLACE_PRE_RELEASE_CONTAINMENT_REPLAN_CLEARANCE_M",
                    "0.002",
                )
            ),
        )

        local_center = 0.5 * (local_min + local_max)
        world_center = rotation @ local_center + pose["position"]
        drop_center_clearance_m = None
        drop_safe_center_min_xy = None
        drop_safe_center_max_xy = None
        drop_center_inside_xy = None
        if release_gate_mode == "gravity_drop":
            configured_clearance = container_geometry.get(
                "drop_center_clearance_m",
                0.0,
            )
            clearance_override = os.environ.get(
                "PICK_PLACE_PRE_RELEASE_DROP_CENTER_CLEARANCE_M"
            )
            if clearance_override is not None:
                configured_clearance = clearance_override
            drop_center_clearance_m = float(configured_clearance)
            if (
                not np.isfinite(drop_center_clearance_m)
                or drop_center_clearance_m < 0.0
            ):
                return {
                    "success": False,
                    "reason": "invalid gravity-drop centre clearance",
                }
            drop_safe_center_min_xy = (
                effective_lower[:2]
                + drop_center_clearance_m
                + replan_clearance_m
            )
            drop_safe_center_max_xy = (
                effective_upper[:2]
                - drop_center_clearance_m
                - replan_clearance_m
            )
            drop_center_inside_xy = np.logical_and(
                world_center[:2] >= drop_safe_center_min_xy,
                world_center[:2] <= drop_safe_center_max_xy,
            )
            active_inside_xy = drop_center_inside_xy
            active_lower_xy = drop_safe_center_min_xy
            active_upper_xy = drop_safe_center_max_xy
            active_min_xy = world_center[:2]
            active_max_xy = world_center[:2]
            active_geometry_fits_xy = (
                drop_safe_center_min_xy <= drop_safe_center_max_xy
            )
        else:
            active_inside_xy = full_footprint_inside_xy
            active_lower_xy = effective_lower[:2]
            active_upper_xy = effective_upper[:2]
            active_min_xy = world_min[:2]
            active_max_xy = world_max[:2]
            active_geometry_fits_xy = footprint_fits_xy

        recommended_xy_correction = np.zeros(2, dtype=np.float64)
        if np.all(active_geometry_fits_xy):
            for axis in range(2):
                guarded_lower = active_lower_xy[axis]
                guarded_upper = active_upper_xy[axis]
                if release_gate_mode == "full_footprint":
                    guarded_lower = min(
                        guarded_lower + replan_clearance_m,
                        0.5 * (guarded_lower + guarded_upper),
                    )
                    guarded_upper = max(
                        guarded_upper - replan_clearance_m,
                        0.5 * (active_lower_xy[axis] + active_upper_xy[axis]),
                    )
                if active_min_xy[axis] < active_lower_xy[axis]:
                    recommended_xy_correction[axis] = (
                        guarded_lower - active_min_xy[axis]
                    )
                elif active_max_xy[axis] > active_upper_xy[axis]:
                    recommended_xy_correction[axis] = (
                        guarded_upper - active_max_xy[axis]
                    )
                shifted_min = (
                    active_min_xy[axis] + recommended_xy_correction[axis]
                )
                shifted_max = (
                    active_max_xy[axis] + recommended_xy_correction[axis]
                )
                if (
                    shifted_min < active_lower_xy[axis]
                    or shifted_max > active_upper_xy[axis]
                ):
                    recommended_xy_correction[axis] = (
                        0.5 * (active_lower_xy[axis] + active_upper_xy[axis])
                        - 0.5 * (active_min_xy[axis] + active_max_xy[axis])
                    )
        return {
            "success": bool(np.all(active_inside_xy) and above_rim),
            "release_gate_mode": release_gate_mode,
            "inside_xy": active_inside_xy.tolist(),
            "full_footprint_inside_xy": full_footprint_inside_xy.tolist(),
            "above_rim": above_rim,
            "rim_z": rim_z,
            "required_rim_clearance_m": release_rim_clearance_m,
            "actual_lowest_point_clearance_above_rim_m": float(
                world_min[2] - rim_z
            ),
            "footprint_fits_xy": footprint_fits_xy.tolist(),
            "object_position": pose["position"].tolist(),
            "object_geometric_center": world_center.tolist(),
            "object_world_bounds_min": world_min.tolist(),
            "object_world_bounds_max": world_max.tolist(),
            "effective_opening_min_xy": effective_lower[:2].tolist(),
            "effective_opening_max_xy": effective_upper[:2].tolist(),
            "drop_center_clearance_m": drop_center_clearance_m,
            "drop_safe_center_min_xy": (
                None
                if drop_safe_center_min_xy is None
                else drop_safe_center_min_xy.tolist()
            ),
            "drop_safe_center_max_xy": (
                None
                if drop_safe_center_max_xy is None
                else drop_safe_center_max_xy.tolist()
            ),
            "drop_center_inside_xy": (
                None
                if drop_center_inside_xy is None
                else drop_center_inside_xy.tolist()
            ),
            "recommended_xy_correction_m": recommended_xy_correction.tolist(),
            "replan_clearance_m": replan_clearance_m,
        }

    def _pick_place_release_result(
        self,
        state: dict[str, Any],
        place_target: dict[str, Any],
        *,
        allow_roundtrip_supported_pose: bool = False,
        require_roundtrip_upright_support: bool = False,
    ) -> dict[str, Any]:
        pose = self._get_pick_place_live_object_pose(state["pick_object_target_name"])
        if pose is None:
            return {"success": False, "reason": "live object pose unavailable after release"}
        target_position = np.asarray(place_target.get("object_world_position"), dtype=np.float64)
        object_position = pose["position"]
        if target_position.shape != (3,) or not np.isfinite(target_position).all():
            return {"success": False, "reason": "place target position unavailable after release"}
        verification_mode = str(state.get("place_verification_mode", "pose")).strip().lower()
        if verification_mode == "containment":
            containment = place_target.get("containment")
            if not isinstance(containment, dict):
                return {"success": False, "reason": "containment bounds unavailable after release"}
            lower = np.asarray(containment.get("min", [np.nan, np.nan, np.nan]), dtype=np.float64)
            upper = np.asarray(containment.get("max", [np.nan, np.nan, np.nan]), dtype=np.float64)
            if (
                lower.shape != (3,)
                or upper.shape != (3,)
                or not np.isfinite(lower).all()
                or not np.isfinite(upper).all()
                or np.any(upper <= lower)
            ):
                return {"success": False, "reason": "containment bounds are invalid"}
            inside_axes = np.logical_and(object_position >= lower, object_position <= upper)
            open_top = config_bool(containment.get("open_top", False))
            require_below_rim = config_bool(
                containment.get(
                    "require_below_rim",
                    bool(
                        containment.get("pedal_joint")
                        and containment.get("lid_joint")
                    ),
                )
            )
            full_bounds_required = config_bool(
                containment.get("require_full_object_bounds", False)
            )
            world_corner_min = None
            world_corner_max = None
            corner_inside_axes = None
            if full_bounds_required:
                local_bounds = place_target.get("local_bounds")
                if not isinstance(local_bounds, dict):
                    return {
                        "success": False,
                        "reason": "object local bounds unavailable for full containment",
                    }
                local_min = np.asarray(
                    local_bounds.get("min", [np.nan, np.nan, np.nan]),
                    dtype=np.float64,
                )
                local_max = np.asarray(
                    local_bounds.get("max", [np.nan, np.nan, np.nan]),
                    dtype=np.float64,
                )
                if (
                    local_min.shape != (3,)
                    or local_max.shape != (3,)
                    or not np.isfinite(local_min).all()
                    or not np.isfinite(local_max).all()
                    or np.any(local_max <= local_min)
                ):
                    return {"success": False, "reason": "object local bounds are invalid"}
                margin = np.asarray(
                    containment.get("boundary_margin_m", 0.0), dtype=np.float64
                )
                if margin.shape == ():
                    margin = np.repeat(float(margin), 3)
                if margin.shape != (3,) or not np.isfinite(margin).all() or np.any(margin < 0):
                    return {"success": False, "reason": "containment boundary margin is invalid"}
                effective_lower = lower + margin
                effective_upper = upper - margin
                if np.any(effective_upper <= effective_lower):
                    return {"success": False, "reason": "containment margin collapses the valid volume"}
                local_corners = np.asarray(
                    [
                        [x, y, z]
                        for x in (local_min[0], local_max[0])
                        for y in (local_min[1], local_max[1])
                        for z in (local_min[2], local_max[2])
                    ],
                    dtype=np.float64,
                )
                rotation = np.asarray(
                    quat_wxyz_to_matrix(pose["quaternion_wxyz"]), dtype=np.float64
                )
                world_corners = local_corners @ rotation.T + object_position
                world_corner_min = np.min(world_corners, axis=0)
                world_corner_max = np.max(world_corners, axis=0)
                corner_inside_axes = np.logical_and(
                    world_corner_min >= effective_lower,
                    world_corner_max <= effective_upper,
                )
                if open_top and not require_below_rim:
                    # An open box has no ceiling at its rim.  Keep strict full
                    # footprint checks in X/Y.  In Z, use the object centre
                    # between floor and rim: the metadata local AABB is itself
                    # conservative, and rotating its corners a second time can
                    # falsely extend several millimetres through the contact
                    # plane.  Physics and the post-release settle enforce the
                    # actual floor contact.
                    corner_inside_axes[2] = bool(
                        object_position[2] >= effective_lower[2]
                        and object_position[2] <= effective_upper[2]
                    )
                inside_axes = corner_inside_axes
            target_center = 0.5 * (lower + upper)
            xy_error_m = float(np.linalg.norm(object_position[:2] - target_center[:2]))
            vertical_error_m = float(abs(object_position[2] - target_center[2]))
            upright_error_deg = upright_error_deg_from_quaternion_wxyz(pose["quaternion_wxyz"])
            result = {
                "success": bool(np.all(inside_axes)),
                "verification_mode": "containment",
                "object_position": object_position.tolist(),
                "object_quaternion_wxyz": pose["quaternion_wxyz"].tolist(),
                "target_position": target_position.tolist(),
                "containment_min": lower.tolist(),
                "containment_max": upper.tolist(),
                "inside_axes": inside_axes.tolist(),
                "full_object_bounds_required": full_bounds_required,
                "open_top": open_top,
                "require_below_rim": require_below_rim,
                "xy_error_m": xy_error_m,
                "vertical_error_m": vertical_error_m,
                "upright_error_deg": upright_error_deg,
            }
            if full_bounds_required:
                result.update(
                    {
                        "object_world_bounds_min": world_corner_min.tolist(),
                        "object_world_bounds_max": world_corner_max.tolist(),
                        "corner_inside_axes": corner_inside_axes.tolist(),
                    }
                )
            if not result["success"]:
                result["reason"] = (
                    f"object {'bounds' if full_bounds_required else 'center'} "
                    f"at {object_position.tolist()} is outside containment bounds "
                    f"{lower.tolist()}..{upper.tolist()} (inside_axes={inside_axes.tolist()})"
                )
            return result
        xy_error_m = float(np.linalg.norm(object_position[:2] - target_position[:2]))
        vertical_error_m = float(abs(object_position[2] - target_position[2]))
        upright_error_deg = upright_error_deg_from_quaternion_wxyz(pose["quaternion_wxyz"])
        require_upright = verification_mode != "drop_pose"
        result = {
            "success": bool(
                xy_error_m <= float(state["place_error_threshold_m"])
                and vertical_error_m <= float(state["place_max_vertical_error_m"])
                and (
                    not require_upright
                    or upright_error_deg <= float(state["place_max_upright_error_deg"])
                )
            ),
            "verification_mode": verification_mode,
            "object_position": object_position.tolist(),
            "object_quaternion_wxyz": pose["quaternion_wxyz"].tolist(),
            "target_position": target_position.tolist(),
            "xy_error_m": xy_error_m,
            "vertical_error_m": vertical_error_m,
            "upright_error_deg": upright_error_deg,
        }
        if require_roundtrip_upright_support:
            try:
                _, tables = self._load_scene_metadata_tables(
                    state["scene_metadata_path"]
                )
                destination_table = tables.get(str(state["place_table_name"]))
                if not isinstance(destination_table, dict):
                    raise ValueError(
                        f"destination table {state['place_table_name']!r} is unavailable"
                    )
                support_result = object_center_supported_by_table(
                    object_position,
                    destination_table,
                    xy_margin_m=float(
                        state.get("roundtrip_table_support_xy_margin_m", 0.01)
                    ),
                    max_center_below_top_m=float(
                        state.get(
                            "roundtrip_table_support_max_center_below_top_m", 0.03
                        )
                    ),
                    max_center_above_top_m=float(
                        state.get(
                            "roundtrip_table_support_max_center_above_top_m", 0.22
                        )
                    ),
                )
                result["roundtrip_table_support"] = support_result
                result["success"] = bool(
                    result["success"] and support_result.get("success", False)
                )
                if result["success"]:
                    result["verification_mode"] = (
                        "roundtrip_upright_table_support"
                    )
            except Exception as exc:
                result["success"] = False
                result["roundtrip_table_support"] = {
                    "success": False,
                    "reason": str(exc),
                }
        if (
            not result["success"]
            and allow_roundtrip_supported_pose
            and config_bool(state.get("roundtrip_enabled", False))
        ):
            try:
                _, tables = self._load_scene_metadata_tables(
                    state["scene_metadata_path"]
                )
                destination_table = tables.get(str(state["place_table_name"]))
                if not isinstance(destination_table, dict):
                    raise ValueError(
                        f"destination table {state['place_table_name']!r} is unavailable"
                    )
                support_result = object_center_supported_by_table(
                    object_position,
                    destination_table,
                    xy_margin_m=float(
                        state.get("roundtrip_table_support_xy_margin_m", 0.01)
                    ),
                    max_center_below_top_m=float(
                        state.get(
                            "roundtrip_table_support_max_center_below_top_m", 0.03
                        )
                    ),
                    max_center_above_top_m=float(
                        state.get(
                            "roundtrip_table_support_max_center_above_top_m", 0.22
                        )
                    ),
                )
                result["roundtrip_table_support"] = support_result
                if bool(support_result.get("success", False)):
                    result["success"] = True
                    result["verification_mode"] = "roundtrip_table_support"
            except Exception as exc:
                result["roundtrip_table_support"] = {
                    "success": False,
                    "reason": str(exc),
                }
        if not result["success"]:
            result["reason"] = (
                f"xy_error={xy_error_m:.4f}m, vertical_error={vertical_error_m:.4f}m, "
                f"upright_error={upright_error_deg:.2f}deg"
            )
        return result

    def _pick_place_safe_early_destination_support(
        self,
        state: dict[str, Any],
        place_target: dict[str, Any],
    ) -> dict[str, Any]:
        """Accept lost finger contact only after a safe tabletop handoff.

        This is not a placement-success gate. It only prevents the transport
        watchdog from classifying an already supported bottle as an airborne
        drop; the ordinary pre-release and final stability checks still run.
        """

        result = self._pick_place_release_result(
            state,
            place_target,
            allow_roundtrip_supported_pose=True,
            # Populate table-support evidence even when the ordinary pose gate
            # already passes.  This watchdog exception must never rely on pose
            # proximity alone.
            require_roundtrip_upright_support=True,
        )
        support = result.get("roundtrip_table_support")
        velocity_getter = getattr(self, "get_pick_place_live_object_velocity", None)
        velocity = (
            velocity_getter(state["pick_object_target_name"])
            if callable(velocity_getter)
            else None
        )
        if isinstance(velocity, dict):
            linear_speed = float(
                np.linalg.norm(np.asarray(velocity.get("linear"), dtype=np.float64))
            )
            angular_speed = float(
                np.linalg.norm(np.asarray(velocity.get("angular"), dtype=np.float64))
            )
        else:
            linear_speed = float("inf")
            angular_speed = float("inf")
        safe = bool(
            isinstance(support, dict)
            and support.get("success", False)
            and float(result.get("vertical_error_m", float("inf")))
            <= float(state.get("roundtrip_early_support_max_vertical_error_m", 0.05))
            and float(result.get("upright_error_deg", float("inf")))
            <= float(state.get("roundtrip_early_support_max_upright_error_deg", 25.0))
            and linear_speed
            <= float(state.get("roundtrip_early_support_max_linear_speed_m_s", 0.12))
            and angular_speed
            <= float(state.get("roundtrip_early_support_max_angular_speed_rad_s", 1.5))
        )
        result["safe_early_destination_support"] = safe
        result["linear_speed_m_s"] = linear_speed
        result["angular_speed_rad_s"] = angular_speed
        return result
