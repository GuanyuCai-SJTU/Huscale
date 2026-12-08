"""RuntimeCore behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class RuntimeCoreMixin:
    @staticmethod
    def _runtime_profile_enabled() -> bool:
        return os.environ.get("G1_RUNTIME_PROFILE", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    def _report_runtime_profile(self, samples, control_steps, elapsed_s):
        if not samples:
            return
        summary = {}
        for name, values in samples.items():
            if not values:
                continue
            array = np.asarray(values, dtype=np.float64) * 1e3
            summary[name] = {
                "mean_ms": round(float(array.mean()), 3),
                "p50_ms": round(float(np.percentile(array, 50)), 3),
                "p95_ms": round(float(np.percentile(array, 95)), 3),
                "max_ms": round(float(array.max()), 3),
            }
        summary["throughput"] = {
            "control_steps": int(control_steps),
            "wall_s": round(float(elapsed_s), 3),
            "control_hz": round(float(control_steps / max(elapsed_s, 1e-9)), 3),
            "physics_hz": round(
                float(control_steps * int(getattr(self, "decimation", 1)) / max(elapsed_s, 1e-9)),
                3,
            ),
        }
        logger.info("G1_RUNTIME_PROFILE {}", json.dumps(summary, sort_keys=True))

    def routing(self, cfg_policies: List[URCIPolicyObs]):
        """
            Usage: Input a list of Policy, and the robot can switch between them.

            - Policies are indexed by integers (Pid), 0 to len(cfg_policies)-1.
            - special pid:
                - -2: Reset the robot.
                - 0: Default policy, should be stationary.
                    - The Robot will switch to this policy once the motion tracking is Done or being Reset.
            - Switching Mechanism:
                - The instance (MuJoCo or Real) should implement the Pid control logic. It can be changed at any time.
                - When the instance want to Reset the robot, it should set the pid to -2.
        """
        self._pid_size = len(cfg_policies)

        # 只在需要时更新motion_libs（如果策略数量与现有motion_libs数量不匹配）
        if len(self.motion_libs) != len(cfg_policies):
            logger.info(f"Updating motion_libs: {len(self.motion_libs)} -> {len(cfg_policies)}")
            self._make_motionlib(cfg_policies)
        else:
            logger.info(f"Using existing motion_libs: {len(self.motion_libs)}")

        self._check_init()
        self.start_initial_pick_place_motion_request()
        self.cmd[3]=self.rpy[2]
        cur_pid = -1
        profile_enabled = self._runtime_profile_enabled()
        profile_interval = max(1, int(os.environ.get("G1_RUNTIME_PROFILE_INTERVAL_STEPS", "250")))
        profile_samples = {
            "update_obs": [],
            "rollout_record": [],
            "obs_export": [],
            "lowlevel_onnx": [],
            "apply_action": [],
            "post_control": [],
            "loop_total": [],
        }
        profile_started_at = time.perf_counter()
        profile_steps = 0

        # try:
        while True:
            t1 = time.time()
            profile_loop_started = time.perf_counter()

            # Task 10 builds its carry/pedal motion from the live closed-loop
            # endpoint of the grasp segment.  Do not advance MuJoCo while that
            # asynchronous request is in flight: advancing here both inserts a
            # long planning hold into the rollout and invalidates the state
            # from which motion 2 was authored.
            if self._pick_place_simulation_pause_active():
                time.sleep(0.01)
                continue

            if cur_pid != self._ref_pid or self._ref_pid == -2:
                if self._ref_pid == -2:
                    self._finalize_groot_spatial_rollout_recording(success=False, reason="reset")
                    self.Reset()
                    self._ref_pid = 0
                    t1 = time.time()
                    ...


                self._ref_pid %= self._pid_size
                assert self._ref_pid >= 0 and self._ref_pid < self._pid_size, f"Invalid policy id: {self._ref_pid}"
                # self.TrySaveMotionFile(pid=cur_pid)
                logger.info(f"Switch to the policy {self._ref_pid}")


                cur_pid = self._ref_pid
                self.SetObsCfg(cfg_policies[cur_pid][0])
                policy_fn = cfg_policies[cur_pid][1]
                if self.SWITCH_EMA:
                    self.old_act = self.act.copy()
                # print('Debug: ',self.Obs()['actor_obs'])
                # breakpoint()


                # breakpoint()

            pause_after_observation_update = False
            with self._runtime_state_lock:
                profile_stage_started = time.perf_counter()
                self.UpdateObs()
                if profile_enabled:
                    profile_samples["update_obs"].append(time.perf_counter() - profile_stage_started)
                # _update_pick_place_sequence() can enter warmup_to_place from
                # inside UpdateObs().  Catch that transition in the same loop
                # iteration so not even one post-capture action is applied.
                pause_after_observation_update = self._pick_place_simulation_pause_active()
                # A failure gate may request termination from inside
                # UpdateObs. Do not apply one more policy action to an already
                # invalid state; exit cleanly so recordings are finalized.
                if getattr(self, "_stop_requested", False):
                    self._finalize_groot_spatial_rollout_recording(
                        success=None,
                        reason="stop_requested",
                    )
                    break
                if not pause_after_observation_update:
                    profile_stage_started = time.perf_counter()
                    self._record_groot_spatial_rollout_step()
                    if profile_enabled:
                        profile_samples["rollout_record"].append(time.perf_counter() - profile_stage_started)

                    profile_stage_started = time.perf_counter()
                    policy_obs = self.Obs()
                    if profile_enabled:
                        profile_samples["obs_export"].append(time.perf_counter() - profile_stage_started)
                    profile_stage_started = time.perf_counter()
                    action = policy_fn(policy_obs)[0]
                    if profile_enabled:
                        profile_samples["lowlevel_onnx"].append(time.perf_counter() - profile_stage_started)
                # print(f"action: {action}")

                    if self.BYPASS_ACT: action = np.zeros_like(action)

                # if self.SWITCH_EMA and self.timer <10:
                #     self.old_act = self.old_act * 0.9 + action * 0.1
                #     action = self.old_act

                    profile_stage_started = time.perf_counter()
                    self.ApplyAction(action)
                    if profile_enabled:
                        profile_samples["apply_action"].append(time.perf_counter() - profile_stage_started)
            if pause_after_observation_update:
                time.sleep(0.01)
                continue
            if getattr(self, "_stop_requested", False):
                self._finalize_groot_spatial_rollout_recording(success=None, reason="stop_requested")
                if getattr(self, "_terminal_status_active", False):
                    print("", flush=True)
                    self._terminal_status_active = False
                logger.info("Stop requested. Exiting URCI loop.")
                break

            profile_post_started = time.perf_counter()
            auto_reset_reason = self.get_auto_reset_reason()
            if auto_reset_reason is not None:
                completion_snapshot = getattr(
                    self, "_gripper_schedule_completion_last_result", None
                )
                if isinstance(completion_snapshot, dict):
                    logger.error(
                        "Physical auto-reset snapshot at phase {:.6f}: {}",
                        float(getattr(self, "ref_motion_phase", -1.0)),
                        json.dumps(
                            completion_snapshot,
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    )
                self._finalize_groot_spatial_rollout_recording(success=False, reason=f"auto_reset_{auto_reset_reason}")
                state = getattr(self, "_pick_place_sequence", {}) or {}
                stop_on_auto_reset = config_bool(
                    state.get(
                        "stop_on_auto_reset",
                        os.environ.get("PICK_PLACE_STOP_ON_AUTO_RESET", False),
                    )
                )
                if stop_on_auto_reset:
                    logger.warning(
                        f"Auto reset triggered at phase {float(getattr(self, 'ref_motion_phase', -1.0)):.6f}: "
                        f"{auto_reset_reason}. Stopping URCI loop because "
                        "PICK_PLACE_STOP_ON_AUTO_RESET is enabled."
                    )
                    if getattr(self, "_terminal_status_active", False):
                        print("", flush=True)
                        self._terminal_status_active = False
                    break
                if getattr(self, "_pick_place_sequence_enabled", False):
                    logger.warning(
                        f"Auto reset triggered at phase {float(getattr(self, 'ref_motion_phase', -1.0)):.6f}: "
                        f"{auto_reset_reason}. Resetting robot and restarting the current pick-place attempt."
                    )
                else:
                    logger.warning(
                        f"Auto reset triggered at phase {float(getattr(self, 'ref_motion_phase', -1.0)):.6f}: "
                        f"{auto_reset_reason}. Resetting robot and switching to the next motion."
                    )
                    self.next_task()
                self._ref_pid = -2
                continue


            # self.TrySaveMotionStep()

            if self.motion_len > 0 and self.ref_motion_phase > 1.0:
                if self._should_hold_after_motion_end():
                    t2 = time.time()
                else:
                # self.Reset()
                    if self._ref_pid == 0:
                        self._ref_pid = -2
                    else:
                        self._ref_pid = 0
                    # self.TrySaveMotionFile(pid=cur_pid)
                    logger.info("Motion End. Switch to the Default Policy")
                    t2 = time.time()
            else:
                t2 = time.time()
            if profile_enabled:
                profile_samples["post_control"].append(time.perf_counter() - profile_post_started)
            # print(f"t2-t1 = {(t2-t1)*1e3} ms")
            # Headless simulation normally runs as fast as possible.  A VLA
            # rollout must preserve the low-level 50 Hz timing, otherwise the
            # asynchronous policy has no chance to return between command
            # boundaries and the test is not a closed-loop evaluation.
            realtime_vla = (
                getattr(self, "_groot_spatial_vla_controller", None) is not None
                and os.environ.get("GROOT_SPATIAL_VLA_REALTIME", "0").strip().lower()
                in {"1", "true", "yes", "on"}
            )
            if self.REAL or realtime_vla:
            # if True:
                # print(f"t2-t1 = {(t2-t1)*1e3} ms")
                remain_dt = self.dt - (t2-t1)
                if remain_dt > 0:
                    time.sleep(remain_dt)
                else:
                    logger.warning(f"Warning! delay = {t2-t1} longer than policy_dt = {self.dt} , skip sleeping")
            if profile_enabled:
                profile_samples["loop_total"].append(time.perf_counter() - profile_loop_started)
                profile_steps += 1
                if profile_steps >= profile_interval:
                    profile_elapsed = time.perf_counter() - profile_started_at
                    self._report_runtime_profile(profile_samples, profile_steps, profile_elapsed)
                    for values in profile_samples.values():
                        values.clear()
                    profile_steps = 0
                    profile_started_at = time.perf_counter()
        if profile_enabled and profile_steps:
            self._report_runtime_profile(
                profile_samples,
                profile_steps,
                time.perf_counter() - profile_started_at,
            )
        controller = getattr(self, "_groot_spatial_vla_controller", None)
        if controller is not None:
            controller.close()
        if bool(getattr(self, "is_recording", False)):
            recording_finalizer = getattr(self, "finalize_recording", None)
            if callable(recording_finalizer):
                video_path = recording_finalizer()
                if video_path is not None:
                    logger.info(
                        "Finalized closed-loop recording when the URCI loop exited: {}",
                        video_path,
                    )
        replay_finalizer = getattr(self, "finalize_replay_capture", None)
        if callable(replay_finalizer):
            replay_finalizer(reason="routing_exit")
        # except RobotExitException as e:
        #     self.TrySaveMotionFile(pid=cur_pid)
        #     raise e
        # ...

    def _reset(self):
        raise NotImplementedError("Not implemented")

    def get_auto_reset_reason(self) -> Optional[str]:
        reason = getattr(self, "_pending_auto_reset_reason", None)
        if reason is not None:
            self._pending_auto_reset_reason = None
            state = getattr(self, "_pick_place_sequence", None)
            if isinstance(state, dict):
                state["last_reset_reason"] = str(reason)
        return reason

    def _flush_terminal_status_line(self):
        if getattr(self, "_terminal_status_active", False):
            print("", flush=True)
            self._terminal_status_active = False

    def request_auto_reset(self, reason: str):
        if not reason:
            return
        if getattr(self, "_pending_auto_reset_reason", None) is None:
            self._flush_terminal_status_line()
            logger.warning(f"Scheduling automatic reset: {reason}")
            self._pending_auto_reset_reason = str(reason)
            state = getattr(self, "_pick_place_sequence", None)
            if isinstance(state, dict):
                state["last_reset_reason"] = str(reason)
            maximum_episode_attempts = max(
                1,
                int(os.environ.get("G1_ROLLOUT_MAX_EPISODE_ATTEMPTS", "3")),
            )
            current_episode_attempt = int(
                (state or {}).get(
                    "attempt_index",
                    getattr(self, "_pick_place_attempt_index", 0),
                )
            )
            if current_episode_attempt + 1 >= maximum_episode_attempts:
                if isinstance(state, dict):
                    state["episode_retry_exhausted"] = True
                    state["maximum_episode_attempts"] = maximum_episode_attempts
                logger.warning(
                    "Rollout episode budget exhausted after {}/{} attempts; "
                    "stopping instead of scheduling another reset.",
                    current_episode_attempt + 1,
                    maximum_episode_attempts,
                )
                self._stop_requested = True
                return
            # Diagnostic rollouts explicitly retain failures. Flush the
            # buffered close trajectory here, before a failed-contact reset
            # can stall a subsequent offscreen image read. Formal collection
            # remains success-only and therefore does not take this path.
            if (
                getattr(self, "_groot_spatial_rollout_enabled", False)
                and not getattr(self, "_groot_spatial_rollout_success_only", True)
            ):
                self._finalize_groot_spatial_rollout_recording(
                    success=False,
                    reason=f"auto_reset_{reason}",
                )
            if getattr(self, "_pick_place_sequence_enabled", False) and config_bool(
                (state or {}).get(
                    "stop_on_auto_reset",
                    os.environ.get("PICK_PLACE_STOP_ON_AUTO_RESET", False),
                )
            ):
                logger.warning(
                    "Skipping reset snapshot because PICK_PLACE_STOP_ON_AUTO_RESET is enabled."
                )
                self._stop_requested = True
                return
            if getattr(self, "_gripper_schedule_enabled", False) and config_bool(
                os.environ.get("GRIPPER_SCHEDULE_STOP_ON_AUTO_RESET", False)
            ):
                logger.warning(
                    "Skipping reset snapshot because GRIPPER_SCHEDULE_STOP_ON_AUTO_RESET is enabled."
                )
                self._stop_requested = True
                return
            snapshot_saver = getattr(self, "save_recording_snapshot", None)
            if callable(snapshot_saver):
                state = getattr(self, "_pick_place_sequence", None)
                attempt_index = int(state.get("attempt_index", -1)) + 1 if isinstance(state, dict) else None
                stage_name = str(state.get("stage", "reset")) if isinstance(state, dict) else "reset"
                suffix_parts = ["reset"]
                if attempt_index is not None and attempt_index > 0:
                    suffix_parts.append(f"attempt{attempt_index:03d}")
                if stage_name:
                    suffix_parts.append(stage_name)
                suffix_parts.append(str(reason))
                snapshot_suffix = "_".join(suffix_parts)
                try:
                    snapshot_path = snapshot_saver(snapshot_suffix)
                    if snapshot_path is not None:
                        logger.info(f"Saved reset snapshot video to {snapshot_path}")
                except Exception as exc:
                    logger.warning(f"Failed to save reset snapshot video: {exc}")

    def _should_hold_after_motion_end(self) -> bool:
        # A saved-reference evaluation is one episode. Let its recorder sample
        # the terminal reference and stop, rather than the interactive motion
        # browser resetting one control tick before the recording budget.
        if config_bool(os.environ.get("G1_SAVED_REF_SINGLE_EPISODE", False)):
            return True
        return bool(
            getattr(self, "_post_motion_hand_sequence_enabled", False)
            or getattr(self, "_pick_place_sequence_enabled", False)
            or getattr(self, "_interactive_task_sequence_enabled", False)
            or getattr(self, "_groot_spatial_vla_controller", None) is not None
        )
