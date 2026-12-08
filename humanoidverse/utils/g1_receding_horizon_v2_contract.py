"""Versioned time and observation contract for the G1 receding-horizon v2 tracker.

This module is intentionally independent from the legacy fixed-window/counter
runtime.  Training, export, and the future v2 deployment chain import these
constants instead of inferring shapes from a legacy checkpoint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


LOWLEVEL_POLICY_ABI = "g1_spatial_receding_horizon_v2"
REFERENCE_DT_S = 0.02
VLA_PREDICTION_HORIZON = 60
TRACKER_WINDOW_HORIZON = 10
SUPPORTED_TRACKER_WINDOW_HORIZONS = (10, 20, 30)
VLA_QUERY_INTERVAL_STEPS = 20
VLA_QUERY_RATE_HZ = 1.0 / (REFERENCE_DT_S * VLA_QUERY_INTERVAL_STEPS)
NOMINAL_INFERENCE_LATENCY_STEPS = 20
TRACKER_FIRST_REFERENCE_OFFSET_STEPS = 0
TRACKER_WINDOW_INCLUDES_CURRENT = True
MOTION_TIME_ADVANCE_REQUIRED = True
MOTION_ADVANCE_SEMANTICS = "observation_future_only_v1"

NUM_KEYPOINTS = 6
KEY_POSITION_DIM = NUM_KEYPOINTS * 3
KEY_ROTATION_DIM = NUM_KEYPOINTS * 4
FUTURE_REFERENCE_ROW_DIM = KEY_POSITION_DIM * 2 + KEY_ROTATION_DIM

G1_POLICY_DOF = 23
CURRENT_OBSERVATION_ROW_DIM = (
    3  # base angular velocity
    + 3  # projected gravity
    + G1_POLICY_DOF  # joint position
    + G1_POLICY_DOF  # joint velocity
    + G1_POLICY_DOF  # previous action
    + KEY_ROTATION_DIM  # live local key rotation
)
HISTORY_OBSERVATION_ROW_DIM = 3 + 3 + 3 * G1_POLICY_DOF

FORBIDDEN_V2_ACTOR_OBSERVATIONS = frozenset(
    {"control_counter", "reasoning_time", "ref_motion_phase"}
)


def vla_prediction_horizon_for_tracker_horizon(tracker_horizon: int) -> int:
    """Keep the original 31-tick query-to-activation latency budget."""

    tracker_horizon = int(tracker_horizon)
    if tracker_horizon not in SUPPORTED_TRACKER_WINDOW_HORIZONS:
        raise ValueError(
            "unsupported obs.future_ref_steps / receding-v2 tracker horizon "
            f"{tracker_horizon}; expected one of {SUPPORTED_TRACKER_WINDOW_HORIZONS}"
        )
    return VLA_PREDICTION_HORIZON + tracker_horizon - TRACKER_WINDOW_HORIZON


def lowlevel_policy_abi_for_tracker_horizon(tracker_horizon: int) -> str:
    """Return a fail-closed ABI name while preserving the original 60/10 ABI."""

    tracker_horizon = int(tracker_horizon)
    vla_horizon = vla_prediction_horizon_for_tracker_horizon(tracker_horizon)
    if tracker_horizon == TRACKER_WINDOW_HORIZON:
        return LOWLEVEL_POLICY_ABI
    return f"g1_spatial_receding_horizon_v2_{vla_horizon}x{tracker_horizon}"


@dataclass(frozen=True)
class G1RecedingHorizonV2Contract:
    lowlevel_policy_abi: str = LOWLEVEL_POLICY_ABI
    reference_dt_s: float = REFERENCE_DT_S
    vla_prediction_horizon: int = VLA_PREDICTION_HORIZON
    tracker_window_horizon: int = TRACKER_WINDOW_HORIZON
    vla_query_interval_steps: int = VLA_QUERY_INTERVAL_STEPS
    vla_query_rate_hz: float = VLA_QUERY_RATE_HZ
    nominal_inference_latency_steps: int = NOMINAL_INFERENCE_LATENCY_STEPS
    tracker_first_reference_offset_steps: int = TRACKER_FIRST_REFERENCE_OFFSET_STEPS
    tracker_window_includes_current: bool = TRACKER_WINDOW_INCLUDES_CURRENT
    motion_time_advance_required: bool = MOTION_TIME_ADVANCE_REQUIRED
    motion_advance_semantics: str = MOTION_ADVANCE_SEMANTICS
    future_reference_row_dim: int = FUTURE_REFERENCE_ROW_DIM
    current_observation_row_dim: int = CURRENT_OBSERVATION_ROW_DIM
    history_observation_row_dim: int = HISTORY_OBSERVATION_ROW_DIM

    @property
    def vla_span_s(self) -> float:
        return (self.vla_prediction_horizon - 1) * self.reference_dt_s

    @property
    def tracker_span_s(self) -> float:
        return (self.tracker_window_horizon - 1) * self.reference_dt_s

    @property
    def max_full_window_query_age_steps(self) -> int:
        return self.vla_prediction_horizon - self.tracker_window_horizon

    @property
    def max_query_to_activation_latency_steps(self) -> int:
        return (
            self.vla_prediction_horizon
            - self.tracker_window_horizon
            - self.vla_query_interval_steps
            + 1
        )

    @property
    def max_query_to_activation_latency_s(self) -> float:
        return self.max_query_to_activation_latency_steps * self.reference_dt_s

    @property
    def nominal_inference_latency_s(self) -> float:
        return self.nominal_inference_latency_steps * self.reference_dt_s

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            {
                "vla_span_s": self.vla_span_s,
                "tracker_span_s": self.tracker_span_s,
                "max_full_window_query_age_steps": self.max_full_window_query_age_steps,
                "max_query_to_activation_latency_steps": self.max_query_to_activation_latency_steps,
                "max_query_to_activation_latency_s": self.max_query_to_activation_latency_s,
                "nominal_inference_latency_s": self.nominal_inference_latency_s,
                "tracker_reference_offsets_s": (
                    dense_reference_offsets(self.tracker_window_horizon)
                    * self.reference_dt_s
                ).tolist(),
                "forbidden_actor_observations": sorted(FORBIDDEN_V2_ACTOR_OBSERVATIONS),
                "onnx_inputs": {
                    "actor_obs_current": [1, 1, CURRENT_OBSERVATION_ROW_DIM],
                    "actor_obs_past": [1, 10, HISTORY_OBSERVATION_ROW_DIM],
                    "actor_obs_future": [
                        1,
                        self.tracker_window_horizon,
                        FUTURE_REFERENCE_ROW_DIM,
                    ],
                },
            }
        )
        return result


CONTRACT = G1RecedingHorizonV2Contract()


def contract_for_tracker_horizon(
    tracker_horizon: int,
) -> G1RecedingHorizonV2Contract:
    tracker_horizon = int(tracker_horizon)
    return G1RecedingHorizonV2Contract(
        lowlevel_policy_abi=lowlevel_policy_abi_for_tracker_horizon(
            tracker_horizon
        ),
        vla_prediction_horizon=vla_prediction_horizon_for_tracker_horizon(
            tracker_horizon
        ),
        tracker_window_horizon=tracker_horizon,
    )


def _select(config: Any, path: str) -> Any:
    value = config
    for part in path.split("."):
        if isinstance(value, dict):
            if part not in value:
                raise ValueError(f"Missing v2 configuration field: {path}")
            value = value[part]
        else:
            if not hasattr(value, part):
                raise ValueError(f"Missing v2 configuration field: {path}")
            value = getattr(value, part)
    return value


def validate_training_config(config: Any) -> None:
    """Fail closed before constructing a simulator with a mixed v1/v2 ABI."""

    tracker_horizon = int(_select(config, "obs.future_ref_steps"))
    contract = contract_for_tracker_horizon(tracker_horizon)
    checks = {
        "obs.lowlevel_policy_abi": contract.lowlevel_policy_abi,
        "obs.future_ref_steps": contract.tracker_window_horizon,
        "obs.future_ref_stride_lowlevel_steps": 1,
        "obs.vla_prediction_horizon": contract.vla_prediction_horizon,
        "obs.vla_query_interval_steps": VLA_QUERY_INTERVAL_STEPS,
        "obs.future_ref_first_offset_lowlevel_steps": TRACKER_FIRST_REFERENCE_OFFSET_STEPS,
        "obs.future_ref_includes_current": TRACKER_WINDOW_INCLUDES_CURRENT,
    }
    for path, expected in checks.items():
        actual = _select(config, path)
        if actual != expected:
            raise ValueError(f"{path}={actual!r}; expected v2 value {expected!r}")

    reference_dt_s = float(_select(config, "obs.reference_dt_s"))
    if not np.isclose(reference_dt_s, REFERENCE_DT_S, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"obs.reference_dt_s={reference_dt_s}; expected {REFERENCE_DT_S}"
        )
    if bool(_select(config, "domain_rand.motion_time_advance")) is not MOTION_TIME_ADVANCE_REQUIRED:
        raise ValueError("v2 requires randomized domain_rand.motion_time_advance")
    # Curriculum magnitudes and timing are training hyperparameters, not part
    # of the neural-network ABI.  Validate their relationships without pinning
    # a particular experiment's values into the v2 contract.
    advance_degree = float(_select(config, "domain_rand.advance_degree"))
    if not np.isfinite(advance_degree) or not 0.0 <= advance_degree < 1.0:
        raise ValueError(
            "domain_rand.advance_degree must be finite and in [0, 1)"
        )

    def _validated_nonnegative_range(path: str) -> tuple[float, float]:
        values = list(_select(config, path))
        if len(values) != 2:
            raise ValueError(f"{path} must contain exactly [minimum, maximum]")
        low, high = (float(values[0]), float(values[1]))
        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError(f"{path} must contain finite values")
        if low < 0.0 or high < low:
            raise ValueError(
                f"{path} must satisfy 0 <= minimum <= maximum; got {values!r}"
            )
        return low, high

    _interval_low, interval_high = _validated_nonnegative_range(
        "domain_rand.advance_interval_s"
    )
    if interval_high <= 0.0:
        raise ValueError(
            "domain_rand.advance_interval_s must allow a positive interval"
        )

    advance_low, advance_high = _validated_nonnegative_range(
        "domain_rand.advance_range"
    )
    advance_initial = float(
        _select(config, "domain_rand.advance_initial_degree")
    )
    if (
        not np.isfinite(advance_initial)
        or not advance_low <= advance_initial <= advance_high
    ):
        raise ValueError(
            "domain_rand.advance_initial_degree must lie within "
            f"domain_rand.advance_range; got {advance_initial!r} versus "
            f"[{advance_low}, {advance_high}]"
        )

    apply_low, apply_high = _validated_nonnegative_range(
        "domain_rand.appaly_advance_range"
    )
    apply_initial = float(
        _select(config, "domain_rand.appaly_advance_interval")
    )
    if (
        not np.isfinite(apply_initial)
        or not apply_low <= apply_initial <= apply_high
    ):
        raise ValueError(
            "domain_rand.appaly_advance_interval must lie within "
            f"domain_rand.appaly_advance_range; got {apply_initial!r} versus "
            f"[{apply_low}, {apply_high}]"
        )

    actor_obs = {str(name) for name in _select(config, "obs.obs_dict.actor_obs")}
    forbidden = sorted(actor_obs.intersection(FORBIDDEN_V2_ACTOR_OBSERVATIONS))
    if forbidden:
        raise ValueError(f"v2 actor observation contains forbidden timing fields: {forbidden}")

    required = {
        "future_dif_local_key_pos",
        "future_local_key_pos",
        "future_local_key_rot",
    }
    missing = sorted(required.difference(actor_obs))
    if missing:
        raise ValueError(f"v2 actor observation is missing future reference fields: {missing}")

    try:
        phase_embed_type = str(_select(config, "algo.config.phase_embed.type"))
    except ValueError:
        phase_embed_type = "Original"
    if phase_embed_type != "Original":
        raise ValueError(
            "v2 forbids phase embedding; algo.config.phase_embed.type must be Original"
        )


def validate_control_dt(control_dt_s: float) -> None:
    if not np.isclose(float(control_dt_s), REFERENCE_DT_S, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"v2 control dt is {float(control_dt_s):.9f}s; expected {REFERENCE_DT_S:.9f}s"
        )


def dense_reference_offsets(
    horizon: int = TRACKER_WINDOW_HORIZON,
) -> np.ndarray:
    horizon = int(horizon)
    vla_prediction_horizon_for_tracker_horizon(horizon)
    return TRACKER_FIRST_REFERENCE_OFFSET_STEPS + np.arange(
        horizon, dtype=np.int64
    )


def sample_dense_window(
    values: np.ndarray,
    start_index: int,
    horizon: int = TRACKER_WINDOW_HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact 50 Hz rows and endpoint-pad only a genuinely missing tail."""

    values = np.asarray(values)
    if values.ndim < 1 or values.shape[0] < 1:
        raise ValueError("v2 trajectory must contain at least one row")
    if not np.isfinite(values).all():
        raise ValueError("v2 trajectory contains non-finite values")
    start = max(0, int(start_index))
    indices = start + dense_reference_offsets(horizon)
    valid = indices < values.shape[0]
    clipped = np.minimum(indices, values.shape[0] - 1)
    return np.asarray(values[clipped]).copy(), valid
