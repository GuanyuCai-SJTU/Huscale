"""MuJoCo runtime contracts measured from certified Digua previews.

The bottle and articulated-object previews intentionally use different
contact-solver settings.  Collection and VLA closed-loop rollout must select
the contract belonging to the terminal atomic interaction instead of forcing
one global profile over the complete six-task suite.
"""

from __future__ import annotations

from typing import Any

import mujoco


DIGUA_BOTTLE_PREVIEW_RUNTIME_PROFILE = (
    "g1_digua_bottle_preview_final_20260922_v1"
)
DIGUA_NATIVE_PREVIEW_RUNTIME_PROFILE = (
    "g1_digua_native_preview_final_20260922_v1"
)
# Backward-compatible name used by the v2 checkpoint validator.  It describes
# the default profile only; the prepared task may select another certified
# preview profile before the MuJoCo model is compiled.
DIGUA_PREVIEW_RUNTIME_PROFILE = DIGUA_BOTTLE_PREVIEW_RUNTIME_PROFILE

DIGUA_PREVIEW_MUJOCO_CONTRACT: dict[str, Any] = {
    "sim_fps": 400,
    "control_decimation": 8,
    "timestep": 0.0025,
    "integrator": "Euler",
    "solver": "Newton",
    "cone": "elliptic",
    "jacobian": "dense",
    "iterations": 120,
    "ls_iterations": 80,
    "noslip_iterations": 12,
    "ccd_iterations": 100,
    "tolerance": 1.0e-8,
    "ls_tolerance": 1.0e-2,
    "noslip_tolerance": 1.0e-6,
    "ccd_tolerance": 1.0e-6,
    "impratio": 12.0,
    "nativeccd_disabled": False,
    "multiccd_disabled": False,
}

DIGUA_NATIVE_PREVIEW_MUJOCO_CONTRACT: dict[str, Any] = {
    "sim_fps": 400,
    "control_decimation": 8,
    "timestep": 0.0025,
    "integrator": "Euler",
    "solver": "Newton",
    "cone": "pyramidal",
    "jacobian": "auto",
    "iterations": 100,
    "ls_iterations": 50,
    "noslip_iterations": 0,
    "ccd_iterations": 35,
    "tolerance": 1.0e-8,
    "ls_tolerance": 1.0e-2,
    "noslip_tolerance": 1.0e-6,
    "ccd_tolerance": 1.0e-6,
    "impratio": 1.0,
    "nativeccd_disabled": False,
    "multiccd_disabled": False,
}

DIGUA_PREVIEW_MUJOCO_CONTRACTS: dict[str, dict[str, Any]] = {
    DIGUA_BOTTLE_PREVIEW_RUNTIME_PROFILE: DIGUA_PREVIEW_MUJOCO_CONTRACT,
    DIGUA_NATIVE_PREVIEW_RUNTIME_PROFILE: DIGUA_NATIVE_PREVIEW_MUJOCO_CONTRACT,
}


def apply_mujoco_runtime_profile(
    model: mujoco.MjModel, profile: str
) -> dict[str, Any]:
    """Apply one measured preview profile and fail closed on any mismatch."""

    try:
        expected = DIGUA_PREVIEW_MUJOCO_CONTRACTS[str(profile)]
    except KeyError as exc:
        raise ValueError(f"Unsupported G1 MuJoCo runtime profile: {profile!r}") from exc

    option = model.opt
    option.timestep = float(expected["timestep"])
    option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    option.cone = (
        mujoco.mjtCone.mjCONE_ELLIPTIC
        if expected["cone"] == "elliptic"
        else mujoco.mjtCone.mjCONE_PYRAMIDAL
    )
    option.jacobian = (
        mujoco.mjtJacobian.mjJAC_DENSE
        if expected["jacobian"] == "dense"
        else mujoco.mjtJacobian.mjJAC_AUTO
    )
    option.iterations = int(expected["iterations"])
    option.ls_iterations = int(expected["ls_iterations"])
    option.noslip_iterations = int(expected["noslip_iterations"])
    option.ccd_iterations = int(expected["ccd_iterations"])
    option.tolerance = float(expected["tolerance"])
    option.ls_tolerance = float(expected["ls_tolerance"])
    option.noslip_tolerance = float(expected["noslip_tolerance"])
    option.ccd_tolerance = float(expected["ccd_tolerance"])
    option.impratio = float(expected["impratio"])

    # Both certified profiles use native and multi-contact CCD.  These are
    # disable bits in MuJoCo, so parity requires clearing them explicitly.
    option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)

    actual = inspect_mujoco_runtime_contract(model)
    mismatches = {
        key: (expected[key], actual[key])
        for key in expected
        if key not in {"sim_fps", "control_decimation"}
        and actual[key] != expected[key]
    }
    if mismatches:
        raise RuntimeError(
            f"Failed to apply G1 MuJoCo runtime profile {profile!r}: {mismatches}"
        )
    return actual


def apply_digua_preview_mujoco_contract(model: mujoco.MjModel) -> dict[str, Any]:
    """Backward-compatible wrapper for the final bottle-preview profile."""

    return apply_mujoco_runtime_profile(
        model, DIGUA_BOTTLE_PREVIEW_RUNTIME_PROFILE
    )


def inspect_mujoco_runtime_contract(model: mujoco.MjModel) -> dict[str, Any]:
    """Return stable, serializable values for provenance and runtime audits."""

    option = model.opt
    return {
        "timestep": float(option.timestep),
        "integrator": "Euler"
        if int(option.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER)
        else str(int(option.integrator)),
        "solver": "Newton"
        if int(option.solver) == int(mujoco.mjtSolver.mjSOL_NEWTON)
        else str(int(option.solver)),
        "cone": "elliptic"
        if int(option.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
        else "pyramidal",
        "jacobian": (
            "dense"
            if int(option.jacobian) == int(mujoco.mjtJacobian.mjJAC_DENSE)
            else "auto"
            if int(option.jacobian) == int(mujoco.mjtJacobian.mjJAC_AUTO)
            else "sparse"
        ),
        "iterations": int(option.iterations),
        "ls_iterations": int(option.ls_iterations),
        "noslip_iterations": int(option.noslip_iterations),
        "ccd_iterations": int(option.ccd_iterations),
        "tolerance": float(option.tolerance),
        "ls_tolerance": float(option.ls_tolerance),
        "noslip_tolerance": float(option.noslip_tolerance),
        "ccd_tolerance": float(option.ccd_tolerance),
        "impratio": float(option.impratio),
        "nativeccd_disabled": bool(
            int(option.disableflags)
            & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        ),
        "multiccd_disabled": bool(
            int(option.disableflags)
            & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        ),
    }
