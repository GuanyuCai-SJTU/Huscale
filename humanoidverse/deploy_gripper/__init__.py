from __future__ import annotations

__all__ = ["URCIRobot", "ObsCfg", "URCIPolicyObs", "CfgType"]


def __getattr__(name: str):
    if name in __all__:
        from .urcirobot import CfgType, ObsCfg, URCIPolicyObs, URCIRobot

        exports = {
            "URCIRobot": URCIRobot,
            "ObsCfg": ObsCfg,
            "URCIPolicyObs": URCIPolicyObs,
            "CfgType": CfgType,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
