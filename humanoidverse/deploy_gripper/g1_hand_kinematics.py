"""Shared kinematic invariants for articulated G1 hand references."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


G1_THUMB_OPPOSITION_JOINT_TOKEN = "_hand_thumb_0_joint"


def is_g1_thumb_opposition_joint(joint_name: str) -> bool:
    """Return whether a joint rotates/opposes the thumb rather than curling it."""
    return G1_THUMB_OPPOSITION_JOINT_TOKEN in str(joint_name).strip().lower()


def g1_hand_inward_close_position(
    joint_name: str,
    *,
    open_position: float,
    lower_limit: float,
    upper_limit: float,
) -> float | None:
    """Return the G1 mechanical endpoint that curls one digit inward.

    The two thumb flexion axes do not share the same numeric sign on a given
    hand.  In particular, thumb joint 1 must move toward the palm using the
    *opposite* range endpoint from the legacy hand configuration.  Encoding
    the physical rule here keeps browser preview and rollout targets aligned.

    ``None`` means that the joint is not one of the articulated hand digits
    owned by this helper (for example a wrist joint).
    """

    name = str(joint_name).strip().lower()
    if "_hand_" not in name or "_wrist_" in name:
        return None
    if is_g1_thumb_opposition_joint(name):
        return float(open_position)
    is_left = name.startswith("left_")
    is_right = name.startswith("right_")
    if not (is_left or is_right):
        return None
    if "_hand_thumb_1_joint" in name or "_hand_thumb_2_joint" in name:
        return float(upper_limit if is_left else lower_limit)
    if any(
        token in name
        for token in (
            "_hand_index_0_joint",
            "_hand_index_1_joint",
            "_hand_middle_0_joint",
            "_hand_middle_1_joint",
        )
    ):
        return float(lower_limit if is_left else upper_limit)
    return None


def enforce_g1_inward_hand_close_targets(
    dof_names: Sequence[str],
    open_q: np.ndarray,
    contact_q: np.ndarray,
    closed_q: np.ndarray,
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project contact/closed targets onto the physical inward-close branch.

    Contact targets retain their authored magnitude but receive the correct
    inward sign.  Full-close targets reach the MJCF mechanical endpoint.
    Thumb joint 0 remains exactly at the open/default opposition angle.
    """

    names = tuple(str(name) for name in dof_names)
    arrays = tuple(
        np.asarray(values, dtype=np.float64)
        for values in (
            open_q,
            contact_q,
            closed_q,
            lower_limits,
            upper_limits,
        )
    )
    if any(values.shape != (len(names),) for values in arrays):
        raise ValueError(
            "G1 hand target/limit arrays must be one-dimensional and match "
            "dof_names"
        )
    open_values, contact_values, closed_values, lowers, uppers = arrays
    contact_result = contact_values.copy()
    closed_result = closed_values.copy()
    for index, name in enumerate(names):
        endpoint = g1_hand_inward_close_position(
            name,
            open_position=float(open_values[index]),
            lower_limit=float(lowers[index]),
            upper_limit=float(uppers[index]),
        )
        if endpoint is None:
            continue
        if is_g1_thumb_opposition_joint(name):
            contact_result[index] = open_values[index]
            closed_result[index] = open_values[index]
            continue
        available = abs(float(endpoint) - float(open_values[index]))
        requested = min(
            abs(float(contact_values[index]) - float(open_values[index])),
            available,
        )
        direction = np.sign(float(endpoint) - float(open_values[index]))
        contact_result[index] = float(open_values[index]) + direction * requested
        closed_result[index] = endpoint
    return contact_result, closed_result


def preserve_g1_thumb_opposition_during_close(
    dof_names: Sequence[str],
    open_q: np.ndarray,
    contact_q: np.ndarray,
    closed_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep thumb opposition fixed while retaining ordinary thumb flexion.

    G1 thumb joint 0 rotates the whole thumb ray.  Closing a hand must not
    interpolate that joint toward a second opposition angle; only thumb joints
    1 and 2 curl inward.  Contact and closed targets are therefore projected
    onto the configured open/default opposition value.  Index/middle joints
    and both thumb flexion joints are left byte-for-byte unchanged.
    """
    names = tuple(str(name) for name in dof_names)
    open_values = np.asarray(open_q, dtype=np.float64)
    contact_values = np.asarray(contact_q, dtype=np.float64).copy()
    closed_values = np.asarray(closed_q, dtype=np.float64).copy()
    if not (
        open_values.shape
        == contact_values.shape
        == closed_values.shape
        == (len(names),)
    ):
        raise ValueError(
            "G1 hand target arrays must be one-dimensional and match dof_names"
        )
    for index, name in enumerate(names):
        if is_g1_thumb_opposition_joint(name):
            contact_values[index] = open_values[index]
            closed_values[index] = open_values[index]
    return contact_values, closed_values


def project_g1_hand_targets_to_physical_close_branch(
    dof_names: Sequence[str],
    desired_q: np.ndarray,
    open_q: np.ndarray,
    closed_q: np.ndarray,
) -> np.ndarray:
    """Project direct VLA hand targets onto the physical G1 close branch.

    Spatial GR00T predicts absolute hand-joint positions, so this function does
    not reconstruct a scalar closure command.  It only enforces the same hand
    kinematics used by the digua collection runtime: every flexion joint stays
    between its open pose and mirrored inward-close endpoint, while the thumb
    opposition joint (``thumb_0``) remains exactly at its open pose.
    """

    names = tuple(str(name) for name in dof_names)
    desired = np.asarray(desired_q, dtype=np.float64)
    open_values = np.asarray(open_q, dtype=np.float64)
    closed_values = np.asarray(closed_q, dtype=np.float64)
    if not (
        desired.shape
        == open_values.shape
        == closed_values.shape
        == (len(names),)
    ):
        raise ValueError(
            "G1 direct hand target arrays must be one-dimensional and match "
            "dof_names"
        )
    if not (
        np.isfinite(desired).all()
        and np.isfinite(open_values).all()
        and np.isfinite(closed_values).all()
    ):
        raise ValueError("G1 direct hand target arrays must be finite")

    result = desired.copy()
    for index, name in enumerate(names):
        normalized = name.strip().lower()
        if "_hand_" not in normalized or "_wrist_" in normalized:
            continue
        if is_g1_thumb_opposition_joint(normalized):
            result[index] = open_values[index]
            continue
        lower = min(float(open_values[index]), float(closed_values[index]))
        upper = max(float(open_values[index]), float(closed_values[index]))
        result[index] = np.clip(result[index], lower, upper)
    return result
