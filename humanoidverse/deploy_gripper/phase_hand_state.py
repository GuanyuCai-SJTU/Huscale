"""Only explicit hand phases may change the latched gripper command."""
from __future__ import annotations

import math


def phase_hand_commands(phase):
    kind = str(phase.get("phase_type", "spatial_motion"))
    if kind not in {"spatial_motion", "hold", "open_hand", "close_hand"}:
        raise ValueError(f"Unsupported hand phase type {kind!r}")
    commands = {"left": "hold", "right": "hold"}
    if kind in {"spatial_motion", "hold"}:
        return commands
    for side in commands:
        value = str(phase.get("hands", {}).get(side, "hold")).strip().lower()
        if value not in {"open", "closed", "close", "hold"}:
            raise ValueError(f"Unsupported {side} hand state {value!r}")
        if kind == "open_hand" and value == "open":
            commands[side] = "open"
        elif kind == "close_hand" and value in {"close", "closed"}:
            commands[side] = "closed"
    return commands


def resolve_phase_hand_targets(phase, previous):
    values = list(map(float, previous))
    if len(values) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("Previous hand closure must contain two finite values in [0, 1]")
    commands = phase_hand_commands(phase)
    return [values[i] if commands[side] == "hold" else float(commands[side] == "closed")
            for i, side in enumerate(("left", "right"))]


def task_segment_entry_hand_targets(project):
    """Use explicit earlier task events to seed an IK segment's browser preview."""
    timeline = project.get("task_timeline", {})
    current = [0.0, 0.0]
    for segment in timeline.get("segments", []):
        if segment.get("segment_id") == timeline.get("active_segment_id"):
            break
        for phase in segment.get("timeline", {}).get("keyframes", []):
            current = resolve_phase_hand_targets(phase, current)
    return current
