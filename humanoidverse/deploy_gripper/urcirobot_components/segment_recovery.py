"""Physical-continuity checkpoints and bounded motion-segment retries.

This module deliberately never restores MuJoCo state.  A segment may be
regenerated only while the live state at its boundary is still physically
valid; falls, dropped objects, and failed mechanism interactions continue to
fail the complete rollout.
"""

from humanoidverse.deploy_gripper.urcirobot_components.common import *


class SegmentRecoveryMixin:
    _SEGMENT_RETRY_STAGE = {
        "approach": "warmup_to_pick",
        "place": "warmup_to_place",
    }
    _DETERMINISTIC_SEGMENT_ERRORS = (
        "local reference IK failed the authored-reference gate",
        "resolved placement target is unavailable",
        "resolved placement target lacks gripper-center pose",
        "invalid motion bundle for local approach IK",
        "motion is missing joints required by local approach IK",
    )

    def _segment_recovery_state(self) -> dict[str, Any] | None:
        state = getattr(self, "_pick_place_sequence", None)
        if not isinstance(state, dict):
            return None
        state.setdefault("segment_checkpoints", [])
        state.setdefault("segment_retry_history", [])
        state.setdefault("segment_retry_counts", {})
        state.setdefault("segment_retry_policies", {})
        state.setdefault("segment_attempt", 0)
        state.setdefault("active_segment_checkpoint_id", -1)
        return state

    def _record_physical_segment_checkpoint(self, stage_name: str) -> None:
        """Record an auditable live boundary without mutating simulation state."""
        state = self._segment_recovery_state()
        if state is None:
            return
        checkpoints = state["segment_checkpoints"]
        if checkpoints and checkpoints[-1].get("stage") == str(stage_name):
            return

        root_position = None
        root_quaternion_wxyz = None
        if hasattr(self, "data") and int(getattr(self.model, "nq", 0)) >= 7:
            root_position = np.asarray(self.data.qpos[:3], dtype=np.float64).tolist()
            root_quaternion_wxyz = np.asarray(
                self.data.qpos[3:7], dtype=np.float64
            ).tolist()
        checkpoint = {
            "id": len(checkpoints),
            "stage": str(stage_name),
            "attempt": int(state.get("segment_attempt", 0)),
            "control_step": int(getattr(self, "timer", 0)),
            "motion_step": int(getattr(self, "_motion_tracking_timer", 0)),
            "simulation_time_s": (
                float(self.data.time) if hasattr(self, "data") else None
            ),
            "root_position": root_position,
            "root_quaternion_wxyz": root_quaternion_wxyz,
            "has_object": bool(state.get("has_object", False)),
            "roundtrip_leg": str(state.get("roundtrip_leg", "")),
            "gripper_side": str(state.get("gripper_side", "")),
        }
        checkpoints.append(checkpoint)
        state["active_segment_checkpoint_id"] = int(checkpoint["id"])

    def _live_segment_boundary_is_valid(
        self,
        request_key: str,
    ) -> tuple[bool, str]:
        state = self._segment_recovery_state()
        if state is None:
            return False, "pick-place state is unavailable"
        expected_stage = self._SEGMENT_RETRY_STAGE.get(request_key)
        if str(state.get("stage", "")) != expected_stage:
            return False, "failed request is no longer at its physical segment boundary"
        if getattr(self, "_pending_auto_reset_reason", None):
            return False, "a physical auto-reset is already pending"

        if hasattr(self, "data") and int(getattr(self.model, "nq", 0)) >= 7:
            quat = np.asarray(self.data.qpos[3:7], dtype=np.float64)
            if quat.shape != (4,) or not np.isfinite(quat).all():
                return False, "root orientation is invalid"
            roll_pitch = np.abs(
                sRot.from_quat(quat[[1, 2, 3, 0]]).as_euler("xyz")[:2]
            )
            max_roll_pitch = float(
                os.environ.get("G1_SEGMENT_RETRY_MAX_ROLL_PITCH_RAD", "0.45")
            )
            if float(np.max(roll_pitch)) > max_roll_pitch:
                return False, "robot is not upright at the segment boundary"

        if request_key == "place":
            if not bool(state.get("has_object", False)):
                return False, "place retry requires the object to remain physically held"
            live_position = self._get_pick_place_live_object_position(
                state["pick_object_target_name"],
                state.get("pick_grasp_target"),
            )
            if live_position is None or not np.isfinite(
                np.asarray(live_position, dtype=np.float64)
            ).all():
                return False, "held-object live pose is unavailable"
        return True, "live physical boundary is valid"

    def _retry_failed_motion_segment(self, request_key: str) -> bool:
        """Regenerate a failed request from the unchanged live boundary.

        Returns true when the failure has been consumed, including while a
        retry was launched.  False means the caller must use the ordinary
        complete-rollout failure path.
        """
        state = self._segment_recovery_state()
        if state is None or request_key not in self._SEGMENT_RETRY_STAGE:
            return False
        if not config_bool(os.environ.get("G1_SEGMENT_RETRY_ENABLED", True)):
            return False
        error = str(state.get(f"{request_key}_error", "") or "").strip()
        if not error:
            return False

        # Re-sampling Kimodo cannot change a fixed-root IK feasibility/config
        # failure.  Escalate immediately to the bounded full-episode path so a
        # deterministic bad authored reference does not waste all four segment
        # attempts on identical work.
        if any(marker in error for marker in self._DETERMINISTIC_SEGMENT_ERRORS):
            state["segment_retry_history"].append(
                {
                    "request_key": request_key,
                    "retry": 0,
                    "launched": False,
                    "error": error,
                    "reason": "deterministic authored-reference failure; regeneration skipped",
                    "fallback_level": 0,
                    "checkpoint_id": int(
                        state.get("active_segment_checkpoint_id", -1)
                    ),
                }
            )
            return False

        counts = state["segment_retry_counts"]
        policies = state["segment_retry_policies"]
        policy = policies.setdefault(
            request_key,
            {
                "fallback_level": 0,
                "attempts_at_level": 0,
                "total_attempts": 0,
                "started_wall_time": time.time(),
            },
        )
        per_level_maximum = max(
            0,
            int(os.environ.get("G1_SEGMENT_RETRY_ATTEMPTS_PER_LEVEL", "2")),
        )
        maximum_fallback_levels = max(
            0,
            int(os.environ.get("G1_SEGMENT_RETRY_MAX_FALLBACK_LEVELS", "1")),
        )
        maximum_total_attempts = max(
            0,
            int(os.environ.get("G1_SEGMENT_RETRY_MAX_TOTAL_ATTEMPTS", "4")),
        )
        maximum_wall_time_s = max(
            0.0,
            float(os.environ.get("G1_SEGMENT_RETRY_MAX_WALL_TIME_S", "180")),
        )
        elapsed_wall_time_s = max(
            0.0, time.time() - float(policy["started_wall_time"])
        )
        boundary_valid, boundary_reason = self._live_segment_boundary_is_valid(
            request_key
        )
        exhausted_reason = ""
        if not boundary_valid:
            exhausted_reason = boundary_reason
        elif int(policy["total_attempts"]) >= maximum_total_attempts:
            exhausted_reason = (
                "global segment retry budget exhausted; full episode reset required"
            )
        elif maximum_wall_time_s and elapsed_wall_time_s >= maximum_wall_time_s:
            exhausted_reason = "segment retry wall-clock deadline exhausted"

        if exhausted_reason:
            state["segment_retry_history"].append(
                {
                    "request_key": request_key,
                    "retry": int(policy["total_attempts"]),
                    "launched": False,
                    "error": error,
                    "reason": exhausted_reason,
                    "fallback_level": int(policy["fallback_level"]),
                    "checkpoint_id": int(
                        state.get("active_segment_checkpoint_id", -1)
                    ),
                }
            )
            return False

        if int(policy["attempts_at_level"]) >= per_level_maximum:
            if int(policy["fallback_level"]) >= maximum_fallback_levels:
                state["segment_retry_history"].append(
                    {
                        "request_key": request_key,
                        "retry": int(policy["total_attempts"]),
                        "launched": False,
                        "error": error,
                        "reason": "all bounded fallback levels exhausted; full episode reset required",
                        "fallback_level": int(policy["fallback_level"]),
                        "checkpoint_id": int(
                            state.get("active_segment_checkpoint_id", -1)
                        ),
                    }
                )
                return False
            previous_level = int(policy["fallback_level"])
            policy["fallback_level"] = previous_level + 1
            policy["attempts_at_level"] = 0
            state["segment_retry_history"].append(
                {
                    "request_key": request_key,
                    "retry": int(policy["total_attempts"]),
                    "launched": False,
                    "error": error,
                    "reason": "falling back one logical planning boundary",
                    "fallback_from": previous_level,
                    "fallback_to": int(policy["fallback_level"]),
                    "checkpoint_id": int(
                        state.get("active_segment_checkpoint_id", -1)
                    ),
                }
            )

        retry_index = int(policy["total_attempts"]) + 1
        fallback_level = int(policy["fallback_level"])
        try:
            if request_key == "approach":
                request_kwargs = self._build_pick_motion_request_kwargs(state)
            else:
                runtime_scene_metadata = self._write_runtime_scene_metadata(
                    state["scene_metadata_path"],
                    output_tag=(
                        f"pick_place_place_attempt_{int(state['attempt_index']):03d}_"
                        f"segment_retry_{retry_index:02d}"
                    ),
                )
                request_kwargs = self._build_place_motion_request_kwargs(
                    state,
                    runtime_scene_metadata,
                )
            request_kwargs = dict(request_kwargs)
            request_kwargs["seed"] = int(request_kwargs.get("seed", 42)) + retry_index
            # A fallback level rebuilds the segment from the same verified live
            # physical boundary with progressively more planning margin.  It
            # never rewinds qpos or replays an already completed physical step.
            if fallback_level > 0:
                request_kwargs["kimodo_diffusion_steps"] = int(
                    request_kwargs.get("kimodo_diffusion_steps", 100)
                ) + 25 * fallback_level
                request_kwargs["num_transition_frames"] = int(
                    request_kwargs.get("num_transition_frames", 30)
                ) + 15 * fallback_level
        except Exception as exc:
            state["segment_retry_history"].append(
                {
                    "request_key": request_key,
                    "retry": retry_index,
                    "launched": False,
                    "error": error,
                    "reason": f"retry request preparation failed: {exc}",
                    "fallback_level": fallback_level,
                    "checkpoint_id": int(
                        state.get("active_segment_checkpoint_id", -1)
                    ),
                }
            )
            return False

        policy["attempts_at_level"] = int(policy["attempts_at_level"]) + 1
        policy["total_attempts"] = retry_index
        counts[request_key] = retry_index
        state["segment_attempt"] = int(state.get("segment_attempt", 0)) + 1
        retry_event = {
            "request_key": request_key,
            "retry": retry_index,
            "attempt_at_level": int(policy["attempts_at_level"]),
            "fallback_level": fallback_level,
            "launched": True,
            "error": error,
            "reason": boundary_reason,
            "checkpoint_id": int(state.get("active_segment_checkpoint_id", -1)),
            "control_step": int(getattr(self, "timer", 0)),
            "simulation_time_s": (
                float(self.data.time) if hasattr(self, "data") else None
            ),
            "seed": int(request_kwargs["seed"]),
        }
        state["segment_retry_history"].append(retry_event)
        state[f"{request_key}_request_kwargs"] = request_kwargs
        logger.warning(
            "Retrying failed {} motion segment from live physical checkpoint {} "
            "(level {}, attempt {}/{}, total {}/{}); MuJoCo state is unchanged. "
            "Original error: {}",
            request_key,
            retry_event["checkpoint_id"],
            fallback_level,
            int(policy["attempts_at_level"]),
            per_level_maximum,
            retry_index,
            maximum_total_attempts,
            error,
        )
        self._start_motion_request_thread(request_key, request_kwargs)
        return True

    def _segment_recovery_replay_metadata(self) -> dict[str, Any]:
        state = self._segment_recovery_state()
        if state is None:
            return {}
        return {
            "enabled": config_bool(
                os.environ.get("G1_SEGMENT_RETRY_ENABLED", True)
            ),
            "state_restore_used": False,
            "physical_continuity_required": True,
            "maximum_episode_attempts": max(
                1,
                int(os.environ.get("G1_ROLLOUT_MAX_EPISODE_ATTEMPTS", "3")),
            ),
            "episode_retry_exhausted": bool(
                state.get("episode_retry_exhausted", False)
            ),
            "retry_counts": dict(state.get("segment_retry_counts", {})),
            "retry_policies": copy.deepcopy(
                state.get("segment_retry_policies", {})
            ),
            "retry_history": copy.deepcopy(
                state.get("segment_retry_history", [])
            ),
            "checkpoints": copy.deepcopy(state.get("segment_checkpoints", [])),
        }
