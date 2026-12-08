"""Generic ordered SONIC/IK executor for interactive task exports."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.phase_hand_state import resolve_phase_hand_targets


# This is a shared physical tracking acceptance, not an authored target or a
# cap on the correction vector.  The correction itself always uses the exact
# object-bound palm target selected in the editor and may have any magnitude.
INTERACTIVE_BOUND_KEYPOINT_READINESS_TOLERANCE_M = 0.02


def _phase_motion_seam_validation(summary: dict) -> dict:
    """Locate the fail-closed seam record emitted by a phase planner."""

    candidates = (
        summary.get("seam_validation"),
        summary.get("append", {}).get("seam_validation"),
        summary.get("reference_switch_contract", {}).get("seam_validation"),
    )
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate:
            return candidate
    return {}


def _motionlib_reference_timing(motion_file: str | Path) -> dict[str, float | int]:
    """Read the authoritative frame clock embedded in one MotionLib file."""

    path = Path(motion_file).expanduser().resolve()
    payload = joblib.load(path)
    motion = payload.get("constrained_motion") if isinstance(payload, dict) else None
    if not isinstance(motion, dict):
        raise ValueError(f"MotionLib has no constrained_motion payload: {path}")
    if "dof" not in motion or "fps" not in motion:
        raise ValueError(f"MotionLib has no dof/fps timing fields: {path}")
    frames = int(np.asarray(motion["dof"]).shape[0])
    fps = float(motion["fps"])
    if frames < 1 or not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(
            f"Invalid MotionLib timing for {path}: frames={frames}, fps={fps}"
        )
    return {
        "frames": frames,
        "fps": fps,
        "duration_s": float(max(0, frames - 1) / fps),
    }


class InteractiveTaskSequenceMixin:
    """Execute task-level authoring targets without task-specific state logic."""

    def _initialize_interactive_task_sequence(self) -> None:
        target = str(os.environ.get("G1_INTERACTIVE_TASK_PLAN_FILE", "") or "").strip()
        self._interactive_task_sequence_enabled = bool(target)
        self._interactive_task_sequence = None
        if not target:
            return
        if getattr(self, "_pick_place_sequence_enabled", False):
            raise RuntimeError(
                "Generic interactive task execution cannot run together with "
                "the legacy pick/place state machine"
            )
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            load_interactive_task_segment_plan,
            new_phase_keypoint_runtime_state,
        )

        target_path = self._resolve_runtime_path(target)
        plan = load_interactive_task_segment_plan(target_path)
        first = plan["segments"][0]
        if str(first["segment_type"]) != "sonic":
            raise ValueError("Interactive physical rollout must start from SONIC")
        current_motion = str(
            OmegaConf.select(self.cfg, "robot.motion.motion_file", default="") or ""
        )
        if not current_motion:
            raise ValueError("Interactive rollout has no initial SONIC MotionLib")
        output_dir = Path(
            os.environ.get(
                "G1_INTERACTIVE_TASK_RUNTIME_DIR",
                str(Path(current_motion).expanduser().resolve().parent / "jit_segments"),
            )
        ).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        self._interactive_task_sequence = {
            "plan": plan,
            "target_path": str(target_path),
            "output_dir": str(output_dir),
            "segment_index": 0,
            "phase_index": None,
            "current_motion_file": str(Path(current_motion).expanduser().resolve()),
            "gripper_closure": [0.0, 0.0],
            "ik_runtime_states": {},
            "ik_replan_counts": {},
            "compensation_events": [],
            "completed": False,
            "finalizing": False,
            "generation": 0,
        }
        hold_force = getattr(self, "_gripper_hold_force", None)
        if hold_force is not None:
            # An explicit open_hand phase owns weak opening for the hand it
            # releases. Start with no owner and clear ownership at IK exit.
            hold_force.set_opening_limit_enabled(False, False)
        self._interactive_task_activate_motion_clock(current_motion)
        logger.info(
            "Initialized generic interactive task timeline from {} with {} segments; "
            "initial reference duration={:.3f}s.",
            target_path,
            len(plan["segments"]),
            float(self._interactive_task_sequence["active_motion_duration_s"]),
        )

    def _interactive_task_activate_motion_clock(
        self, motion_file: str | Path
    ) -> dict[str, float | int]:
        """Make the active segment clock follow its MotionLib, never a stale task clock."""

        state = self._interactive_task_sequence
        if not isinstance(state, dict):
            raise RuntimeError("Interactive task clock activated before task state exists")
        timing = _motionlib_reference_timing(motion_file)
        state["active_motion_frames"] = int(timing["frames"])
        state["active_motion_fps"] = float(timing["fps"])
        state["active_motion_duration_s"] = float(timing["duration_s"])
        state["active_motion_file"] = str(Path(motion_file).expanduser().resolve())
        logger.info(
            "Interactive reference clock: frames={}, fps={:.3f}, duration={:.3f}s, file={}",
            int(timing["frames"]),
            float(timing["fps"]),
            float(timing["duration_s"]),
            state["active_motion_file"],
        )
        return timing

    def _interactive_task_motion_terminal(self) -> bool:
        if not getattr(self, "_interactive_task_sequence_enabled", False):
            return False
        state = getattr(self, "_interactive_task_sequence", None)
        if not isinstance(state, dict) or "active_motion_duration_s" not in state:
            raise RuntimeError("Interactive task has no authoritative active-motion clock")
        elapsed_s = float(getattr(self, "_motion_tracking_timer", 0)) * float(self.dt)
        duration_s = float(state["active_motion_duration_s"])
        return bool(elapsed_s + 1.0e-9 >= duration_s)

    @staticmethod
    def _interactive_task_resolve_hand_state(
        current: float, authored: str
    ) -> float:
        state = str(authored).strip().lower()
        if state == "hold":
            return float(current)
        if state == "open":
            return 0.0
        if state in {"closed", "close"}:
            return 1.0
        raise ValueError(f"Unsupported authored hand state {authored!r}")

    def _interactive_task_start_ik_phase(
        self, segment: dict[str, Any], phase_index: int
    ) -> None:
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            new_phase_keypoint_runtime_state,
            plan_hand_phase_motion,
            plan_phase_keypoint_motion,
            set_motion_gripper_target,
        )

        state = self._interactive_task_sequence
        plan = segment["ik_plan"]
        phase = plan["phases"][int(phase_index)]
        generation = int(state["generation"]) + 1
        state["generation"] = generation
        output_path = Path(state["output_dir"]) / (
            f"segment_{int(state['segment_index']):02d}_phase_{int(phase_index):02d}_"
            f"generation_{generation:03d}.pkl"
        )
        closure = list(state["gripper_closure"])
        target_closure = resolve_phase_hand_targets(phase, closure)
        sim_time_before = float(self.data.time)
        planning_wall_started = time.perf_counter()
        phase_type = str(phase["phase_type"])
        hold_force = getattr(self, "_gripper_hold_force", None)
        if hold_force is not None and phase_type == "open_hand":
            enabled = (
                target_closure[0] < closure[0] - 1.0e-7,
                target_closure[1] < closure[1] - 1.0e-7,
            )
            current_mask = getattr(hold_force, "opening_limit_enabled", None)
            if current_mask is not None:
                enabled = tuple(
                    bool(enabled[side]) or bool(current_mask[side])
                    for side in range(2)
                )
            hold_force.set_opening_limit_enabled(*enabled)
        if phase_type in {"open_hand", "close_hand", "hold"}:
            summary = plan_hand_phase_motion(
                source_motion_file=state["current_motion_file"],
                output_motion_file=output_path,
                duration_s=float(phase["duration_s"]),
                left_target=target_closure[0],
                right_target=target_closure[1],
            )
        elif phase_type == "spatial_motion":
            segment_id = str(segment["segment_id"])
            runtime_state = state["ik_runtime_states"].get(segment_id)
            if not isinstance(runtime_state, dict):
                runtime_state = new_phase_keypoint_runtime_state(plan)
                state["ik_runtime_states"][segment_id] = runtime_state
            summary = plan_phase_keypoint_motion(
                plan=plan,
                phase_index=int(phase_index),
                source_motion_file=state["current_motion_file"],
                runtime_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                output_motion_file=output_path,
                live_object_poses=self._phase_keypoint_live_object_poses(plan),
                runtime_state=runtime_state,
                reference_quality_gates_diagnostics_only=bool(
                    state["plan"].get("execution_context", {}).get(
                        "calibration_contact_preview_only", False
                    )
                ),
            )
            set_motion_gripper_target(
                output_path,
                left_target=target_closure[0],
                right_target=target_closure[1],
                start_left_target=closure[0],
                start_right_target=closure[1],
            )
        else:
            raise ValueError(f"Unsupported interactive IK phase type {phase_type!r}")
        if abs(float(self.data.time) - sim_time_before) > 1.0e-12:
            raise RuntimeError("MuJoCo time advanced while planning an interactive IK phase")
        seam = _phase_motion_seam_validation(summary)
        if seam.get("passed") is not True:
            raise RuntimeError(f"Interactive phase seam validation failed: {seam}")
        previous_future = self._clone_reference_motion_snapshot(
            getattr(self, "_latest_reference_motion_snapshot", None)
        )
        self.replace_active_motion(output_path)
        self._begin_reference_future_handoff(
            previous_future,
            duration_s=float(
                os.environ.get(
                    "G1_INTERACTIVE_FUTURE_REFERENCE_HANDOFF_S", "0.30"
                )
            ),
        )
        self._interactive_task_activate_motion_clock(output_path)
        state["current_motion_file"] = str(output_path)
        state["phase_index"] = int(phase_index)
        state["gripper_closure"] = target_closure
        logger.info(
            "Activated interactive segment {} phase {} ({}) from frozen-time JIT plan; "
            "planning_wall_s={:.3f}, planning_sim_delta_s={:.9f}, activation_sim_time_s={:.3f}.",
            int(state["segment_index"]),
            int(phase_index),
            phase_type,
            time.perf_counter() - planning_wall_started,
            float(self.data.time) - sim_time_before,
            float(self.data.time),
        )

    def _interactive_task_bound_keypoint_feedback(
        self,
        *,
        segment: dict[str, Any],
        phase_index: int,
        keypoint: str,
    ) -> dict[str, Any]:
        """Measure the real robot keypoint against the authored target point.

        The top-level asset-base pose is used only to reconstruct the exact
        editor-authored target keypoint from its immutable transform. A moving
        articulated child, object origin, or center is never the hand target.
        """

        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            bound_keypoint_feedback_error,
        )
        from scripts.g1_interactive_ik_planner_core import frame_pose

        state = self._interactive_task_sequence
        plan = segment["ik_plan"]
        segment_id = str(segment["segment_id"])
        runtime_state = state["ik_runtime_states"].get(segment_id)
        if not isinstance(runtime_state, dict):
            raise RuntimeError(
                f"IK runtime state is unavailable for segment {segment_id!r}"
            )
        project = json.loads(
            Path(plan["project_path"]).expanduser().resolve().read_text(
                encoding="utf-8"
            )
        )
        binding = project.get("robot", {}).get("keypoint_bindings", {}).get(
            str(keypoint)
        )
        if not isinstance(binding, dict):
            raise KeyError(
                f"Project has no physical robot-frame binding for {keypoint!r}"
            )
        actual_position, actual_quaternion = frame_pose(
            self.model, self.data, binding
        )
        return bound_keypoint_feedback_error(
            plan=plan,
            runtime_state=runtime_state,
            phase_index=int(phase_index),
            keypoint=str(keypoint),
            live_object_poses=self._phase_keypoint_live_object_poses(plan),
            live_keypoint_position=actual_position,
            live_keypoint_quaternion_wxyz=actual_quaternion,
        )

    def _interactive_task_maybe_replan_bound_phase(
        self,
        segment: dict[str, Any],
        phase_index: int,
    ) -> bool:
        """Replan a bound spatial phase when its real keypoint did not converge."""

        from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
            phase_runtime_compensation_authorization,
        )
        from scripts.g1_interactive_ik_planner_core import (
            accumulate_runtime_keypoint_corrections,
        )

        state = self._interactive_task_sequence
        plan = segment["ik_plan"]
        index = int(phase_index)
        authorization = phase_runtime_compensation_authorization(plan, index)
        if not bool(authorization["enabled"]):
            return False

        compensation = plan["phases"][index]["runtime_compensation"]
        budget = int(compensation["replan_attempts"])
        count_key = f"{segment['segment_id']}:{index}"
        used = int(state["ik_replan_counts"].get(count_key, 0))
        feedback_by_keypoint = {
            str(keypoint): self._interactive_task_bound_keypoint_feedback(
                segment=segment,
                phase_index=index,
                keypoint=str(keypoint),
            )
            for keypoint in authorization["authorized_keypoints"]
        }
        missed = {
            keypoint: feedback
            for keypoint, feedback in feedback_by_keypoint.items()
            if float(feedback["position_error_m"])
            > INTERACTIVE_BOUND_KEYPOINT_READINESS_TOLERANCE_M
        }
        if not missed:
            logger.info(
                "Interactive bound-keypoint readiness passed for segment {} "
                "phase {}: errors_mm={}; no compensation needed.",
                segment["segment_id"],
                index,
                {
                    keypoint: round(float(item["position_error_m"]) * 1000.0, 3)
                    for keypoint, item in feedback_by_keypoint.items()
                },
            )
            return False
        if used >= budget:
            logger.warning(
                "Interactive bound-keypoint compensation budget exhausted for "
                "segment {} phase {}: used={}/{}, errors_mm={}. Continuing "
                "without changing the authored object-relative targets.",
                segment["segment_id"],
                index,
                used,
                budget,
                {
                    keypoint: round(float(item["position_error_m"]) * 1000.0, 3)
                    for keypoint, item in missed.items()
                },
            )
            return False

        segment_id = str(segment["segment_id"])
        runtime_state = state["ik_runtime_states"][segment_id]
        runtime_snapshot = copy.deepcopy(runtime_state)
        gain = float(compensation["gain"])
        accumulated = accumulate_runtime_keypoint_corrections(
            plan,
            runtime_state,
            start_phase_index=index,
            corrections_by_keypoint={
                keypoint: {
                    # Feedback is always immutable live asset-base preset minus
                    # the physical robot point. This is an incremental update
                    # to each named keypoint's current cumulative offset;
                    # omitted keypoints inherit their existing offset.
                    "position_delta_world": gain
                    * np.asarray(
                        feedback["position_error_world"], dtype=np.float64
                    ),
                    "rotation_delta_wxyz": (1.0, 0.0, 0.0, 0.0),
                }
                for keypoint, feedback in missed.items()
            },
        )
        event_records = []
        for keypoint, feedback in missed.items():
            # The target is the live asset-base reconstruction of the exact point
            # authored in the UI. It is deliberately not the object center.
            error = np.asarray(feedback["position_error_world"], dtype=np.float64)
            event_records.append(
                {
                    "keypoint": keypoint,
                    "object_name": str(feedback["object_name"]),
                    "authored_target_point_world": copy.deepcopy(
                        feedback["physical_goal_position_world"]
                    ),
                    "actual_robot_keypoint_world": copy.deepcopy(
                        feedback["live_keypoint_position_world"]
                    ),
                    "measured_error_world": error.tolist(),
                    "measured_error_m": float(feedback["position_error_m"]),
                    "applied_position_delta_world": (gain * error).tolist(),
                    "incremental_position_delta_world": (
                        gain * error
                    ).tolist(),
                    "previous_position_delta_world": copy.deepcopy(
                        accumulated[keypoint][
                            "previous_position_delta_world"
                        ]
                    ),
                    "cumulative_position_delta_world": copy.deepcopy(
                        accumulated[keypoint]["position_delta_world"]
                    ),
                    "runtime_event": accumulated[keypoint],
                }
            )

        attempt = used + 1
        state["ik_replan_counts"][count_key] = attempt
        sim_time_before = float(self.data.time)
        try:
            self._interactive_task_start_ik_phase(segment, index)
        except Exception as exc:
            runtime_state.clear()
            runtime_state.update(runtime_snapshot)
            if (
                isinstance(exc, RuntimeError)
                and str(exc).startswith("Compensated IK posture stability gate failed")
                and abs(float(self.data.time) - sim_time_before) <= 1.0e-12
            ):
                # Optional refinement was rejected before activation. Keep
                # the last valid reference/correction instead of either
                # activating an unstable pose or aborting the whole task.
                # The failed attempt still consumes its authored budget.
                record = {
                    "segment_id": segment_id, "phase_index": index,
                    "attempt": attempt, "maximum_attempts": budget,
                    "activated": False, "rejected_reason": str(exc),
                    "simulation_time_advanced_s": 0.0,
                    "previous_reference_and_corrections_preserved": True,
                    "physical_success_implied": False, "events": event_records,
                }
                state["compensation_events"].append(record)
                path = Path(state["output_dir"]) / (
                    f"segment_{int(state['segment_index']):02d}_phase_{index:02d}_"
                    f"compensation_{attempt:02d}_rejected.json"
                )
                path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                logger.warning("Optional IK compensation rejected; keeping prior valid ref: {}", exc)
                return False
            state["ik_replan_counts"][count_key] = used
            raise
        if abs(float(self.data.time) - sim_time_before) > 1.0e-12:
            raise RuntimeError(
                "MuJoCo time advanced during bound-keypoint compensation planning"
            )
        record = {
            "segment_id": segment_id,
            "phase_index": index,
            "attempt": attempt,
            "maximum_attempts": budget,
            "gain": gain,
            "readiness_tolerance_m": (
                INTERACTIVE_BOUND_KEYPOINT_READINESS_TOLERANCE_M
            ),
            "simulation_time_s": sim_time_before,
            "simulation_time_advanced_s": 0.0,
            "targets_are_authored_object_relative_points": True,
            "targets_are_immutable_asset_base_relative_points": True,
            "object_center_used_as_target": False,
            "articulated_child_pose_used_as_runtime_base": False,
            "correction_update_mode": (
                "cumulative_offset_from_immutable_preset_error"
            ),
            "error_anchor": "immutable_live_asset_base_preset",
            "updated_keypoints": sorted(accumulated),
            "inherited_keypoints": sorted(
                set(runtime_state.get("latest_keypoint_corrections", {}))
                - set(accumulated)
            ),
            "events": event_records,
        }
        state["compensation_events"].append(record)
        diagnostic_path = Path(state["output_dir"]) / (
            f"segment_{int(state['segment_index']):02d}_phase_{index:02d}_"
            f"compensation_{attempt:02d}.json"
        )
        diagnostic_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.warning(
            "Interactive bound-keypoint compensation {}/{} activated for "
            "segment {} phase {} with MuJoCo frozen: {}",
            attempt,
            budget,
            segment_id,
            index,
            {
                item["keypoint"]: {
                    "object": item["object_name"],
                    "actual_to_authored_target_mm": round(
                        float(item["measured_error_m"]) * 1000.0, 3
                    ),
                    "increment_world_m": np.round(
                        item["incremental_position_delta_world"], 5
                    ).tolist(),
                    "cumulative_offset_world_m": np.round(
                        item["cumulative_position_delta_world"], 5
                    ).tolist(),
                }
                for item in event_records
            },
        )
        return True

    def _interactive_task_start_segment(self, segment_index: int) -> None:
        state = self._interactive_task_sequence
        segments = state["plan"]["segments"]
        index = int(segment_index)
        previous_index = int(state["segment_index"])
        previous_segment = segments[previous_index]
        if str(previous_segment["segment_type"]) == "ik" and index != previous_index:
            hold_force = getattr(self, "_gripper_hold_force", None)
            if hold_force is not None:
                hold_force.set_opening_limit_enabled(False, False)
        if index >= len(segments):
            from humanoidverse.deploy_gripper.phase_keypoint_runtime import (
                plan_default_pose_return_motion,
            )

            output_path = Path(state["output_dir"]) / "final_default_pose_return.pkl"
            context = state["plan"]["execution_context"]
            transition_s = float(
                os.environ.get("G1_INTERACTIVE_FINAL_RETURN_TRANSITION_S", "2.0")
            )
            hold_s = float(
                os.environ.get("G1_INTERACTIVE_FINAL_HOLD_S", "2.0")
            )
            sim_time_before = float(self.data.time)
            summary = plan_default_pose_return_motion(
                source_motion_file=state["current_motion_file"],
                output_motion_file=output_path,
                default_full_dof_mujoco=context[
                    "navigation_default_full_dof_mujoco"
                ],
                runtime_mjcf_path=context["scene_mjcf_path"],
                transition_s=transition_s,
                hold_s=hold_s,
                left_gripper_target=float(state["gripper_closure"][0]),
                right_gripper_target=float(state["gripper_closure"][1]),
                reference_quality_gates_diagnostics_only=bool(
                    context.get("calibration_contact_preview_only", False)
                ),
            )
            if abs(float(self.data.time) - sim_time_before) > 1.0e-12:
                raise RuntimeError("MuJoCo time advanced while planning final default pose")
            if summary.get("seam_validation", {}).get("passed") is not True:
                raise RuntimeError(f"Final default-pose seam failed: {summary}")
            previous_future = self._clone_reference_motion_snapshot(
                getattr(self, "_latest_reference_motion_snapshot", None)
            )
            self.replace_active_motion(output_path)
            self._begin_reference_future_handoff(
                previous_future,
                duration_s=float(
                    os.environ.get(
                        "G1_INTERACTIVE_FUTURE_REFERENCE_HANDOFF_S", "0.30"
                    )
                ),
            )
            self._interactive_task_activate_motion_clock(output_path)
            state["current_motion_file"] = str(output_path)
            state["finalizing"] = True
            logger.info(
                "Interactive timeline completed {} segments; tracking a C2 return "
                "to the shared default pose over {:.2f}s and holding it for {:.2f}s.",
                len(segments),
                transition_s,
                hold_s,
            )
            return
        segment = segments[index]
        state["segment_index"] = index
        state["phase_index"] = None
        segment_type = str(segment["segment_type"])
        if segment_type == "ik":
            self._interactive_task_start_ik_phase(segment, 0)
            return
        if segment_type == "sonic":
            if index == 0:
                raise RuntimeError("Initial SONIC segment is already active")
            from humanoidverse.deploy_gripper.interactive_task_runtime import (
                generate_task_sonic_segment_motion,
            )

            output_path = Path(state["output_dir"]) / f"segment_{index:02d}_sonic.pkl"
            sim_time_before = float(self.data.time)
            summary = generate_task_sonic_segment_motion(
                task_plan=state["plan"],
                segment_index=index,
                source_motion_file=state["current_motion_file"],
                output_motion_file=output_path,
                planner_path=Path(os.environ["G1_SONIC_PLANNER_PATH"]),
                provider=str(os.environ.get("G1_SONIC_PROVIDER", "auto")),
                gripper_closure=state["gripper_closure"],
            )
            if abs(float(self.data.time) - sim_time_before) > 1.0e-12:
                raise RuntimeError("MuJoCo time advanced while planning SONIC")
            if summary.get("seam_validation", {}).get("passed") is not True:
                raise RuntimeError(f"SONIC seam validation failed: {summary}")
            state["ik_runtime_states"].clear()
            previous_future = self._clone_reference_motion_snapshot(
                getattr(self, "_latest_reference_motion_snapshot", None)
            )
            self.replace_active_motion(output_path)
            self._begin_reference_future_handoff(
                previous_future,
                duration_s=float(
                    os.environ.get(
                        "G1_INTERACTIVE_FUTURE_REFERENCE_HANDOFF_S", "0.30"
                    )
                ),
            )
            self._interactive_task_activate_motion_clock(output_path)
            state["current_motion_file"] = str(output_path)
            logger.info("Activated interactive SONIC segment {}.", index)
            return
        raise ValueError(f"Unsupported interactive segment type {segment_type!r}")

    def _update_interactive_task_sequence(self) -> None:
        state = getattr(self, "_interactive_task_sequence", None)
        if not isinstance(state, dict) or state.get("completed", False):
            return
        if not self._interactive_task_motion_terminal():
            return
        if state.get("finalizing", False):
            state["completed"] = True
            self._stop_requested = True
            logger.info("Interactive final default-pose hold completed; stopping rollout.")
            return
        segment = state["plan"]["segments"][int(state["segment_index"])]
        if str(segment["segment_type"]) == "ik":
            current_phase = int(state["phase_index"])
            if self._interactive_task_maybe_replan_bound_phase(
                segment, current_phase
            ):
                return
            next_phase = current_phase + 1
            if next_phase < len(segment["ik_plan"]["phases"]):
                self._interactive_task_start_ik_phase(segment, next_phase)
                return
        self._interactive_task_start_segment(int(state["segment_index"]) + 1)
