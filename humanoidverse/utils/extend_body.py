from __future__ import annotations

from typing import Iterable, List, Sequence


IDENTITY_QUAT_WXYZ = [1.0, 0.0, 0.0, 0.0]
ADAM_PRO_OMNIPICKER_LEFT_HAND_CURRENT_ROT_CORRECTION_WXYZ = [0.0, 0.0, 0.0, 1.0]


def resolve_current_extend_rot_corrections_wxyz(
    extend_configs: Iterable,
    humanoid_type: str | None = None,
) -> List[Sequence[float]]:
    corrections: List[Sequence[float]] = []
    for extend_config in extend_configs:
        if "current_rot_correction" in extend_config and extend_config["current_rot_correction"] is not None:
            correction = extend_config["current_rot_correction"]
        elif humanoid_type == "adam_pro_omnipicker" and extend_config["joint_name"] == "left_hand":
            correction = ADAM_PRO_OMNIPICKER_LEFT_HAND_CURRENT_ROT_CORRECTION_WXYZ
        else:
            correction = IDENTITY_QUAT_WXYZ
        corrections.append(correction)
    return corrections
