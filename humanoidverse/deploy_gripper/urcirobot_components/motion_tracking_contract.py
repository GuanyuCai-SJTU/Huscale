"""Hard runtime contract for pure-physics, reference-only G1 tasks."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *


def _numeric_values(value: object) -> list[float]:
    if value is None or str(value).strip() == "":
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(item) for item in value]
    text = str(value).strip().strip("[]")
    if not text:
        return []
    return [float(item.strip()) for item in text.split(",") if item.strip()]


class MotionTrackingContractMixin:
    """Reject runtime shortcuts that are not authored motion references."""

    def _validate_pure_motion_tracking_contract(self) -> None:
        enabled = config_bool(
            os.environ.get("G1_PURE_MOTION_TRACKING_ONLY", True)
        )
        self._pure_motion_tracking_contract_enabled = enabled
        self._pure_motion_tracking_contract_violations: list[str] = []
        if not enabled or not bool(getattr(self, "_is_g1_hand", False)):
            return

        if not bool(getattr(self, "is_motion_tracking", False)):
            self._pure_motion_tracking_contract_violations.append(
                "controller log_task_name is not motion_tracking"
            )

        forbidden_flags = (
            "PICK_PLACE_GRASP_CONSTRAINT_ENABLED",
            "GRIPPER_SCHEDULE_GRASP_CONSTRAINT_ENABLED",
            "PICK_PLACE_CLOSE_JOINT_PID_ENABLED",
            "WRIST_REFERENCE_PID_WORLD_FRAME_TRACKING_ENABLED",
            "WRIST_REFERENCE_PID_SITE_TRACKING_ENABLED",
        )
        for name in forbidden_flags:
            if config_bool(os.environ.get(name, False)):
                self._pure_motion_tracking_contract_violations.append(
                    f"{name}=true"
                )

        if int(os.environ.get("PICK_PLACE_PRE_GRASP_ALIGN_STEPS", "0")) > 0:
            self._pure_motion_tracking_contract_violations.append(
                "PICK_PLACE_PRE_GRASP_ALIGN_STEPS uses a runtime keypoint override"
            )
        if int(os.environ.get("ROUNDTRIP_PLACE_MAX_CORRECTIONS", "0")) > 0:
            self._pure_motion_tracking_contract_violations.append(
                "ROUNDTRIP_PLACE_MAX_CORRECTIONS enables runtime correction refs"
            )
        if float(
            os.environ.get("ROUNDTRIP_LEFT_VIRTUAL_CAPTURE_DISTANCE_M", "0")
        ) > 0.0:
            self._pure_motion_tracking_contract_violations.append(
                "ROUNDTRIP_LEFT_VIRTUAL_CAPTURE_DISTANCE_M enables virtual capture"
            )

        wrist_offset = _numeric_values(
            os.environ.get("WRIST_REFERENCE_PID_TARGET_OFFSET")
        )
        if wrist_offset and max(abs(value) for value in wrist_offset) > 1.0e-9:
            self._pure_motion_tracking_contract_violations.append(
                "WRIST_REFERENCE_PID_TARGET_OFFSET is nonzero; author it in the motion ref"
            )

        reference_overrides_enabled = config_bool(
            OmegaConf.select(
                self.cfg,
                "deploy.reference_overrides.enabled",
                default=False,
            )
        )
        if reference_overrides_enabled:
            self._pure_motion_tracking_contract_violations.append(
                "deploy.reference_overrides.enabled=true"
            )

        if self._pure_motion_tracking_contract_violations:
            raise RuntimeError(
                "Pure G1 motion-tracking contract rejected runtime compensation: "
                + "; ".join(self._pure_motion_tracking_contract_violations)
            )
        logger.info(
            "Pure G1 motion-tracking contract passed: whole-body commands come "
            "from motion references; physical constraints and runtime correction "
            "overrides are disabled."
        )

    def _motion_tracking_contract_replay_metadata(self) -> dict[str, Any]:
        return {
            "enabled": bool(
                getattr(self, "_pure_motion_tracking_contract_enabled", False)
            ),
            "passed": not bool(
                getattr(self, "_pure_motion_tracking_contract_violations", [])
            ),
            "violations": list(
                getattr(self, "_pure_motion_tracking_contract_violations", [])
            ),
            "whole_body_command_source": "motion_reference_tracking_policy",
            "object_state_writes": False,
            "physics_checkpoint_restore": False,
        }
