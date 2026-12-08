"""Keep non-grasping hands on the canonical calibration finger PD profile.

This only selects the existing physical PD/effort configuration. It does not
change finger targets, wrists, body policy, IK, or any physical state.
"""
from pathlib import Path
import yaml


def restore_native_hand_control(robot, sides):
    sides = tuple(sides)
    if any(side not in {"left", "right"} for side in sides):
        raise ValueError(f"Invalid native interaction hand sides: {sides!r}")
    path = Path(__file__).resolve().parents[1] / "config/robot/g1/g1_23dof_gripper.yaml"
    cfg = yaml.safe_load(path.read_text())["robot"]["extra_control"]
    indices = {name: i for i, name in enumerate(cfg["dof_names"])}
    changed = []
    for i, name in enumerate(robot.extra_control_dof_names):
        if not any(name.startswith(f"{side}_hand_") for side in sides):
            continue
        j = indices[name]
        robot.extra_control_kp[i] = float(cfg["stiffness"]["hand"])
        robot.extra_control_kd[i] = float(cfg["damping"]["hand"])
        for field in ("effort_limit", "open_effort_limit", "closed_effort_limit"):
            getattr(robot, "extra_control_" + field)[i] = float(cfg[field + "_list"][j])
        changed.append(name)
    return {"source": str(path), "sides": list(sides), "joints": changed}
