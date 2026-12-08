"""Scene assets, object frames, bindings, and grasp authoring for G1 IK."""


from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterable
import xml.etree.ElementTree as ET

import joblib
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.g1_motion_layout import (  # noqa: E402
    POLICY_DOF_NAMES,
    VLA_PICKER_DOF_INDEX,
    VLA_PICKER_DOF_NAMES,
    WRIST_DOF_NAMES,
    _build_pose_aa,
    _split_full_dof,
)
from scripts.retarget_npz_to_motionlib_pkl import (  # noqa: E402
    find_foot_geom_ids,
    geom_world_bottom_z,
)

from scripts.g1_interactive_ik_project import *  # noqa: F401,F403

def interaction_frame_by_name(
    project: dict[str, Any], frame_name: str
) -> dict[str, Any]:
    for frame in project.get("interaction_frames", []):
        if str(frame.get("name")) == str(frame_name):
            return frame
    raise ValueError(f"Missing interaction frame {frame_name!r}")


def object_frame_by_name(project: dict[str, Any], object_name: str) -> dict[str, Any]:
    ensure_object_frames(project)
    for frame in project["object_frames"]:
        if str(frame.get("name")) == str(object_name):
            return frame
    raise ValueError(f"Missing object rigid frame {object_name!r}")


def object_binding_base_frame(
    project: dict[str, Any], object_name: str
) -> dict[str, Any]:
    """Return the immutable asset-base frame for a selected interaction part.

    A drawer, handle, lever, or door leaf may move after contact.  Its saved
    robot keypoint target must therefore be expressed in the top-level asset
    body frame, never in that articulated child frame.
    """

    target = object_frame_by_name(project, object_name)
    declared = str(target.get("binding_base_object_name", "")).strip()
    if declared:
        return object_frame_by_name(project, declared)
    body_name = str(target.get("mjcf_body_name") or "").strip()
    if not body_name:
        # Metadata-only and free semantic objects have no articulated child
        # hierarchy; their own rigid frame is the only available base.
        return target
    model = mujoco.MjModel.from_xml_path(str(project["scene"]["mjcf_path"]))
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, body_name
    )
    if body_id < 0:
        raise ValueError(
            f"Binding object {object_name!r} maps to missing MJCF body {body_name!r}"
        )
    root_id = int(body_id)
    while int(model.body_parentid[root_id]) > 0:
        root_id = int(model.body_parentid[root_id])
    root_name = str(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_id) or ""
    )
    if root_id == int(body_id):
        target["binding_base_object_name"] = str(target["name"])
        target["binding_base_mjcf_body_name"] = root_name
        return target
    for candidate in project["object_frames"]:
        if str(candidate.get("mjcf_body_name") or "") == root_name:
            target["binding_base_object_name"] = str(candidate["name"])
            target["binding_base_mjcf_body_name"] = root_name
            return candidate
    raise ValueError(
        f"Articulated binding object {object_name!r} belongs to asset base "
        f"{root_name!r}, but that base is absent from project.object_frames"
    )


def update_object_frame_pose(
    project: dict[str, Any],
    object_name: str,
    *,
    position: Any,
    quaternion_wxyz: Any,
    resolve_links: bool = True,
) -> int:
    """Update one rigid object pose and optionally rebuild every linked target.

    The stored link remains ``T_asset_base_keypoint``.  Robot root changes are
    deliberately absent from this calculation, so relocating either the
    robot or the object cannot reinterpret the authored attachment.
    """

    target = object_frame_by_name(project, object_name)
    permissions = target.get("operation_permissions")
    if isinstance(permissions, dict) and not bool(
        permissions.get("pose_edit", False)
    ):
        raise PermissionError(
            f"Object {object_name!r} is not an editable physical asset root: "
            f"{permissions.get('reason_zh', '')}"
        )
    target["position"] = np.asarray(position, dtype=np.float64).reshape(3).tolist()
    target["quaternion_wxyz"] = normalize_wxyz(quaternion_wxyz).tolist()
    return resolve_linked_keypoint_poses(project) if resolve_links else 0


def mjcf_object_body_properties(
    model: mujoco.MjModel, object_frame: dict[str, Any]
) -> dict[str, Any]:
    """Describe whether one authored object is fixed, free, or unmapped."""

    body_name = str(object_frame.get("mjcf_body_name") or "")
    body_id = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_name
        else -1
    )
    if body_id < 0:
        return {
            "mapped": False,
            "body_name": body_name,
            "body_id": -1,
            "mobility": "unmapped",
            "mobility_zh": "无 MJCF 刚体映射",
            "is_free": False,
            "is_fixed": False,
            "free_joint_id": None,
            "mass_kg": None,
            "geom_count": 0,
            "is_asset_root": False,
            "pose_editable": False,
            "binding_allowed": True,
            "stability_check_allowed": False,
            "operation_reason_zh": "仅语义/元数据目标，可绑定关键点但不能修改物理位姿",
        }
    joint_address = int(model.body_jntadr[body_id])
    joint_count = int(model.body_jntnum[body_id])
    joint_ids = tuple(range(joint_address, joint_address + joint_count))
    free_joint_id = next(
        (
            joint_id
            for joint_id in joint_ids
            if int(model.jnt_type[joint_id])
            == int(mujoco.mjtJoint.mjJNT_FREE)
        ),
        None,
    )
    if free_joint_id is not None:
        mobility = "free"
        mobility_zh = "自由刚体"
    elif joint_count == 0:
        mobility = "fixed"
        mobility_zh = "固定刚体"
    else:
        mobility = "articulated"
        mobility_zh = "关节约束刚体"
    geom_count = int(np.count_nonzero(model.geom_bodyid == body_id))
    is_asset_root = int(model.body_parentid[body_id]) == 0
    pose_editable = bool(is_asset_root)
    if pose_editable:
        operation_reason_zh = "场景物理根资产，可修改初始位姿并检查物理稳定性"
    else:
        operation_reason_zh = (
            "资产内部关节/子刚体，只可作为交互绑定目标；"
            "请移动其所属根资产或通过关节状态配置"
        )
    return {
        "mapped": True,
        "body_name": body_name,
        "body_id": int(body_id),
        "mobility": mobility,
        "mobility_zh": mobility_zh,
        "is_free": mobility == "free",
        "is_fixed": mobility == "fixed",
        "free_joint_id": None if free_joint_id is None else int(free_joint_id),
        "mass_kg": float(model.body_mass[body_id]),
        "geom_count": geom_count,
        "is_asset_root": is_asset_root,
        "pose_editable": pose_editable,
        "binding_allowed": True,
        "stability_check_allowed": pose_editable,
        "operation_reason_zh": operation_reason_zh,
    }


def annotate_object_frame_permissions(
    model: mujoco.MjModel, object_frames: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Attach explicit authoring permissions derived from the current MJCF."""

    result: list[dict[str, Any]] = []
    for source in object_frames:
        frame = copy.deepcopy(source)
        properties = mjcf_object_body_properties(model, frame)
        frame["operation_permissions"] = {
            "pose_edit": bool(properties["pose_editable"]),
            "keypoint_binding": bool(properties["binding_allowed"]),
            "physical_stability_check": bool(
                properties["stability_check_allowed"]
            ),
            "reason_zh": str(properties["operation_reason_zh"]),
        }
        frame["physical_asset_root"] = bool(properties["is_asset_root"])
        result.append(frame)
    return result


def _absolute_mjcf_asset_file_paths(source_path: Path) -> Path:
    """Create an expanded temporary MJCF with absolute asset file paths."""

    # Compile/save first so nested <include> trees are flattened while MuJoCo
    # still resolves every relative path against its original source files.
    source_model = mujoco.MjModel.from_xml_path(str(source_path))
    with tempfile.NamedTemporaryFile(
        suffix=".xml", prefix="g1_import_asset_expanded_", delete=False
    ) as expanded_handle:
        expanded_path = Path(expanded_handle.name)
    try:
        mujoco.mj_saveLastXML(str(expanded_path), source_model)
        tree = ET.parse(expanded_path)
    finally:
        expanded_path.unlink(missing_ok=True)
    root = tree.getroot()
    compiler = root.find("compiler")
    meshdir = source_path.parent
    texturedir = source_path.parent
    if compiler is not None:
        if compiler.get("meshdir"):
            meshdir = Path(str(compiler.get("meshdir")))
            if not meshdir.is_absolute():
                meshdir = source_path.parent / meshdir
        if compiler.get("texturedir"):
            texturedir = Path(str(compiler.get("texturedir")))
            if not texturedir.is_absolute():
                texturedir = source_path.parent / texturedir
    for element in root.findall(".//asset/*"):
        file_value = element.get("file")
        if not file_value:
            continue
        file_path = Path(file_value)
        if not file_path.is_absolute():
            base = (
                meshdir
                if element.tag == "mesh"
                else texturedir
                if element.tag == "texture"
                else source_path.parent
            )
            file_path = base / file_path
        file_path = file_path.expanduser().resolve()
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Imported MJCF asset file is missing: {file_path}"
            )
        element.set("file", str(file_path))
    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", prefix="g1_import_asset_", delete=False
    )
    temporary_path = Path(handle.name)
    try:
        tree.write(handle, encoding="unicode", xml_declaration=False)
    finally:
        handle.close()
    return temporary_path


def import_mjcf_asset_into_project(
    project: dict[str, Any],
    *,
    asset_mjcf_path: Path | str,
    display_name: str = "",
) -> dict[str, Any]:
    """Attach a standalone MJCF asset and make it part of this Task scene.

    The generated scene is project-local and becomes the project's canonical
    source scene, so editor restart, preview and physical rollout all load the
    same asset inventory. Existing authored object poses remain project-owned.
    """

    asset_path = Path(asset_mjcf_path).expanduser().resolve()
    if not asset_path.is_file():
        raise FileNotFoundError(asset_path)
    source_scene = Path(project["scene"]["mjcf_path"]).expanduser().resolve()
    if not source_scene.is_file():
        raise FileNotFoundError(source_scene)
    imports = project.setdefault("scene", {}).setdefault("asset_imports", [])
    import_index = len(imports) + 1
    prefix = f"userasset_{import_index:03d}_"
    label = str(display_name).strip() or asset_path.stem
    temporary_asset = _absolute_mjcf_asset_file_paths(asset_path)
    try:
        child = mujoco.MjSpec.from_file(str(temporary_asset))
        child_model = child.compile()
        child_body_names = {
            mujoco.mj_id2name(child_model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
            for index in range(int(child_model.nbody))
        }
        if "pelvis" in child_body_names:
            raise ValueError(
                "导入路径看起来包含另一台机器人；这里只允许导入独立场景资产 MJCF"
            )
        if int(child_model.nbody) <= 1:
            raise ValueError("导入 MJCF 没有可加入场景的 body")
        parent = mujoco.MjSpec.from_file(str(source_scene))
        mount_name = f"{prefix}mount"
        mount = parent.worldbody.add_frame(name=mount_name)
        parent.attach(child, prefix=prefix, frame=mount)
        parent.compile()
        output_dir = Path(project["project_path"]).expanduser().resolve().parent / "scene_assets"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "scene_with_imported_assets.xml"
        with tempfile.NamedTemporaryFile(
            suffix=".xml", prefix=".scene_with_imported_assets_", dir=output_dir,
            delete=False,
        ) as output_handle:
            temporary_output = Path(output_handle.name)
        try:
            parent.to_file(str(temporary_output))
            validation_model = mujoco.MjModel.from_xml_path(str(temporary_output))
            os.replace(temporary_output, output_path)
        finally:
            temporary_output.unlink(missing_ok=True)
    finally:
        temporary_asset.unlink(missing_ok=True)

    old_frames = {
        str(frame.get("name", "")): copy.deepcopy(frame)
        for frame in project.get("object_frames", [])
        if isinstance(frame, dict)
    }
    data = mujoco.MjData(validation_model)
    mujoco.mj_forward(validation_model, data)
    metadata: dict[str, Any] = {}
    metadata_path = project.get("scene", {}).get("metadata_path")
    if metadata_path and Path(metadata_path).is_file():
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    discovered = discover_object_frames(validation_model, data, metadata)
    merged: list[dict[str, Any]] = []
    imported_names: list[str] = []
    for frame in discovered:
        name = str(frame.get("name", ""))
        if name in old_frames:
            merged.append(old_frames[name])
            continue
        if str(frame.get("mjcf_body_name", "")).startswith(prefix):
            frame["display_name"] = f"{label} / {name.removeprefix(prefix)}"
            frame["imported_asset_source_path"] = str(asset_path)
            frame["imported_asset_prefix"] = prefix
            imported_names.append(name)
        merged.append(frame)
    project["scene"].setdefault("base_mjcf_path", str(source_scene))
    project["scene"]["mjcf_path"] = str(output_path)
    project["scene"]["object_rigid_frame_version"] = OBJECT_RIGID_FRAME_VERSION
    project["object_frames"] = annotate_object_frame_permissions(
        validation_model, merged
    )
    record = {
        "import_index": import_index,
        "display_name": label,
        "source_mjcf_path": str(asset_path),
        "prefix": prefix,
        "mount_frame_name": mount_name,
        "generated_scene_mjcf_path": str(output_path),
        "discovered_object_names": imported_names,
    }
    imports.append(record)
    save_project(project)
    return copy.deepcopy(record)


_MJCF_NAMED_REFERENCE_ATTRIBUTES = frozenset(
    {
        "body",
        "body1",
        "body2",
        "joint",
        "joint1",
        "joint2",
        "geom",
        "geom1",
        "geom2",
        "site",
        "site1",
        "site2",
        "tendon",
        "objname",
        "refname",
        "camera",
        "light",
        "target",
    }
)


def _project_scene_tree_with_absolute_assets(
    project: dict[str, Any],
) -> tuple[ET.ElementTree, Path]:
    source_scene = Path(project["scene"]["mjcf_path"]).expanduser().resolve()
    if not source_scene.is_file():
        raise FileNotFoundError(source_scene)
    temporary = _absolute_mjcf_asset_file_paths(source_scene)
    try:
        tree = ET.parse(temporary)
    finally:
        temporary.unlink(missing_ok=True)
    return tree, source_scene


def _world_root_body_element(
    root: ET.Element, body_name: str
) -> tuple[ET.Element, ET.Element]:
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("MJCF has no worldbody")
    for body in worldbody.findall("body"):
        if str(body.get("name", "")) == str(body_name):
            if body_name == "pelvis":
                raise ValueError("机器人 pelvis 不能作为场景资产复制或删除")
            return worldbody, body
    raise ValueError(
        f"Only a direct world-root physical asset can be changed: {body_name!r}"
    )


def _element_named_references(element: ET.Element) -> set[str]:
    references: set[str] = set()
    for item in element.iter():
        for attribute, value in item.attrib.items():
            if attribute in _MJCF_NAMED_REFERENCE_ATTRIBUTES and value:
                references.add(str(value))
    return references


def _rename_mjcf_element_names(
    element: ET.Element, *, prefix: str
) -> dict[str, str]:
    name_map: dict[str, str] = {}
    for item in element.iter():
        old_name = str(item.get("name", ""))
        if old_name:
            name_map[old_name] = f"{prefix}{old_name}"
    for item in element.iter():
        old_name = str(item.get("name", ""))
        if old_name:
            item.set("name", name_map[old_name])
        for attribute, value in tuple(item.attrib.items()):
            if attribute in _MJCF_NAMED_REFERENCE_ATTRIBUTES and value in name_map:
                item.set(attribute, name_map[value])
    return name_map


def _remove_keyframes_after_scene_topology_change(root: ET.Element) -> None:
    # qpos/ctrl arrays in existing keyframes have topology-dependent lengths.
    # The interactive authoring and physical rollout paths initialize from
    # MotionLib, not MJCF keyframes, so retaining stale arrays is unsafe.
    keyframe = root.find("keyframe")
    if keyframe is not None:
        root.remove(keyframe)


def _write_project_local_scene_atomically(
    project: dict[str, Any],
    *,
    tree: ET.ElementTree,
    previous_scene_path: Path,
) -> tuple[Path, mujoco.MjModel]:
    output_dir = (
        Path(project["project_path"]).expanduser().resolve().parent
        / "scene_assets"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "scene_with_authored_assets.xml"
    with tempfile.NamedTemporaryFile(
        suffix=".xml",
        prefix=".scene_with_authored_assets_",
        dir=output_dir,
        delete=False,
    ) as output_handle:
        temporary_output = Path(output_handle.name)
    try:
        tree.write(temporary_output, encoding="unicode", xml_declaration=False)
        validation_model = mujoco.MjModel.from_xml_path(str(temporary_output))
        os.replace(temporary_output, output_path)
    finally:
        temporary_output.unlink(missing_ok=True)
    project.setdefault("scene", {}).setdefault(
        "base_mjcf_path", str(previous_scene_path)
    )
    project["scene"]["mjcf_path"] = str(output_path)
    project["scene"]["object_rigid_frame_version"] = OBJECT_RIGID_FRAME_VERSION
    return output_path, validation_model


def _refresh_project_object_frames_from_compiled_scene(
    project: dict[str, Any],
    *,
    model: mujoco.MjModel,
    frame_overrides: dict[str, dict[str, Any]] | None = None,
    excluded_object_names: set[str] | None = None,
) -> None:
    old_frames = {
        str(frame.get("name", "")): copy.deepcopy(frame)
        for frame in project.get("object_frames", [])
        if isinstance(frame, dict)
    }
    old_frames_by_body = {
        str(frame.get("mjcf_body_name", "")): copy.deepcopy(frame)
        for frame in old_frames.values()
        if str(frame.get("mjcf_body_name", ""))
    }
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    metadata: dict[str, Any] = {}
    metadata_path = project.get("scene", {}).get("metadata_path")
    if metadata_path and Path(metadata_path).is_file():
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    discovered = discover_object_frames(model, data, metadata)
    merged: list[dict[str, Any]] = []
    merged_names: set[str] = set()
    excluded = {str(name) for name in (excluded_object_names or set())}
    for frame in discovered:
        name = str(frame.get("name", ""))
        body_name = str(frame.get("mjcf_body_name", ""))
        if name in excluded or body_name in excluded:
            continue
        selected = (
            old_frames[name]
            if name in old_frames
            else old_frames_by_body[body_name]
            if body_name in old_frames_by_body
            else copy.deepcopy(frame)
        )
        selected_name = str(selected.get("name", ""))
        if selected_name in merged_names:
            continue
        merged.append(selected)
        merged_names.add(selected_name)
    if frame_overrides:
        by_name = {str(frame.get("name", "")): frame for frame in merged}
        for name, override in frame_overrides.items():
            if name in by_name:
                by_name[name].update(copy.deepcopy(override))
    project["object_frames"] = annotate_object_frame_permissions(model, merged)


def _unlink_deleted_object_from_task(
    project: dict[str, Any],
    object_name: str,
    *,
    removed_interaction_names: Iterable[str] = (),
) -> int:
    """Remove instance-local bindings without deleting shared templates."""

    unlinked = 0
    removed_targets = {str(name) for name in removed_interaction_names}
    segments = project.get("task_timeline", {}).get("segments", [])
    timeline_holders = [project]
    timeline_holders.extend(
        segment
        for segment in segments
        if isinstance(segment, dict) and str(segment.get("segment_type")) == "ik"
    )
    seen: set[int] = set()
    for holder in timeline_holders:
        if str(holder.get("selected_interaction_frame", "")) in removed_targets:
            holder["selected_interaction_frame"] = ""
        timeline = holder.get("timeline", {})
        if id(timeline) in seen:
            continue
        seen.add(id(timeline))
        for phase in timeline.get("keyframes", []):
            if str(phase.get("linked_interaction_frame", "")) in removed_targets:
                phase["linked_interaction_frame"] = ""
            if str(phase.get("linked_object_name", "")) == object_name:
                phase["linked_object_name"] = ""
            for pose in phase.get("poses", {}).values():
                if str(pose.get("linked_object_name", "")) != object_name:
                    continue
                if bool(pose.get("link_enabled", False)):
                    unlinked += 1
                pose["link_enabled"] = False
                pose["linked_object_name"] = ""
                pose.pop("global_binding_id", None)
                pose.pop("object_category", None)
                pose.pop("link_frame_kind", None)
            compensation = phase.get("runtime_compensation")
            if isinstance(compensation, dict):
                linked_keypoints = {
                    str(keypoint)
                    for keypoint, pose in phase.get("poses", {}).items()
                    if bool(pose.get("link_enabled", False))
                }
                compensation["keypoints"] = [
                    name
                    for name in compensation.get("keypoints", [])
                    if name in linked_keypoints
                ]
                compensation["enabled"] = bool(compensation["keypoints"])
    return unlinked


def duplicate_project_asset(
    project: dict[str, Any],
    *,
    object_name: str,
    display_name: str = "",
    position_offset_m: Any = (0.20, 0.0, 0.0),
) -> dict[str, Any]:
    """Duplicate one editable world-root asset into the canonical Task MJCF."""

    source_frame = object_frame_by_name(project, object_name)
    permissions = source_frame.get("operation_permissions", {})
    if not bool(permissions.get("pose_edit", False)):
        raise ValueError("Only an editable physical root asset can be duplicated")
    tree, source_scene = _project_scene_tree_with_absolute_assets(project)
    root = tree.getroot()
    worldbody, source_body = _world_root_body_element(
        root, str(source_frame.get("mjcf_body_name") or object_name)
    )
    scene = project.setdefault("scene", {})
    copy_index = int(scene.get("asset_copy_counter", 0)) + 1
    existing_names = {
        str(item.get("name", "")) for item in project.get("object_frames", [])
    }
    while True:
        prefix = f"copy_{copy_index:03d}_"
        candidate = f"{prefix}{source_body.get('name')}"
        if candidate not in existing_names:
            break
        copy_index += 1
    cloned_body = copy.deepcopy(source_body)
    name_map = _rename_mjcf_element_names(cloned_body, prefix=prefix)
    new_body_name = str(cloned_body.get("name"))
    source_position = np.asarray(source_frame["position"], dtype=np.float64)
    offset = np.asarray(position_offset_m, dtype=np.float64).reshape(3)
    new_position = source_position + offset
    new_quaternion = normalize_wxyz(source_frame["quaternion_wxyz"])
    cloned_body.set("pos", " ".join(f"{value:.17g}" for value in new_position))
    cloned_body.set(
        "quat", " ".join(f"{value:.17g}" for value in new_quaternion)
    )
    worldbody.append(cloned_body)
    _remove_keyframes_after_scene_topology_change(root)
    output_path, validation_model = _write_project_local_scene_atomically(
        project, tree=tree, previous_scene_path=source_scene
    )
    label = str(display_name).strip() or (
        f"{source_frame.get('display_name', object_name)} 副本 {copy_index}"
    )
    frame_override = {
        "display_name": label,
        "object_type": source_frame.get("object_type", "mjcf_asset_root"),
        "position": new_position.tolist(),
        "quaternion_wxyz": new_quaternion.tolist(),
        "cloned_from_object_name": object_name,
        "asset_copy_index": copy_index,
    }
    _refresh_project_object_frames_from_compiled_scene(
        project,
        model=validation_model,
        frame_overrides={new_body_name: frame_override},
    )
    scene["asset_copy_counter"] = copy_index
    scene.setdefault("object_pose_overrides", {})[new_body_name] = {
        "position": new_position.tolist(),
        "quaternion_wxyz": new_quaternion.tolist(),
        "mjcf_body_name": new_body_name,
    }

    copied_interaction_names: list[str] = []
    source_rotation = wxyz_to_matrix(source_frame["quaternion_wxyz"])
    new_rotation = wxyz_to_matrix(new_quaternion)
    for target in list(project.get("interaction_frames", [])):
        if str(target.get("object_name", "")) != object_name:
            continue
        copied_target = copy.deepcopy(target)
        old_target_name = str(target.get("name", ""))
        old_site_name = str(target.get("site_name", ""))
        new_site_name = name_map.get(old_site_name, f"{prefix}{old_site_name}")
        copied_target["name"] = (
            f"site:{new_site_name}"
            if str(target.get("source", "")) == "mjcf_site" and old_site_name
            else name_map.get(old_target_name, f"{prefix}{old_target_name}")
        )
        if old_site_name:
            copied_target["site_name"] = new_site_name
        target_position = np.asarray(target["position"], dtype=np.float64)
        target_rotation = wxyz_to_matrix(target["quaternion_wxyz"])
        relative_position = source_rotation.T @ (target_position - source_position)
        relative_rotation = source_rotation.T @ target_rotation
        copied_target["position"] = (
            new_position + new_rotation @ relative_position
        ).tolist()
        copied_target["quaternion_wxyz"] = matrix_to_wxyz(
            new_rotation @ relative_rotation
        ).tolist()
        copied_target["object_name"] = new_body_name
        copied_target["display_name"] = (
            f"{label} / {target.get('display_name', old_target_name)}"
        )
        copied_target["cloned_from_interaction_frame"] = old_target_name
        project.setdefault("interaction_frames", []).append(copied_target)
        copied_interaction_names.append(str(copied_target["name"]))
    project.pop("solution", None)
    record = {
        "operation": "duplicate",
        "source_object_name": object_name,
        "new_object_name": new_body_name,
        "display_name": label,
        "prefix": prefix,
        "position_offset_m": offset.tolist(),
        "generated_scene_mjcf_path": str(output_path),
        "copied_interaction_frame_names": copied_interaction_names,
    }
    scene.setdefault("asset_instance_operations", []).append(copy.deepcopy(record))
    save_project(project)
    return record


def delete_project_asset(
    project: dict[str, Any], *, object_name: str
) -> dict[str, Any]:
    """Delete one editable asset instance from this Task, never its source file."""

    source_frame = object_frame_by_name(project, object_name)
    permissions = source_frame.get("operation_permissions", {})
    if not bool(permissions.get("pose_edit", False)):
        raise ValueError("Only an editable physical root asset can be deleted")
    body_name = str(source_frame.get("mjcf_body_name") or object_name)
    tree, source_scene = _project_scene_tree_with_absolute_assets(project)
    root = tree.getroot()
    worldbody, source_body = _world_root_body_element(root, body_name)
    removed_names = {
        str(item.get("name"))
        for item in source_body.iter()
        if item.get("name")
    }
    worldbody.remove(source_body)

    # Remove global MJCF records whose named references point into the deleted
    # subtree. Repeat because an actuator may reference a removed tendon.
    dependent_names = set(removed_names)
    for section_name in (
        "tendon",
        "equality",
        "contact",
        "actuator",
        "sensor",
        "custom",
    ):
        section = root.find(section_name)
        if section is None:
            continue
        for element in list(section):
            if not (_element_named_references(element) & dependent_names):
                continue
            element_name = str(element.get("name", ""))
            if element_name:
                dependent_names.add(element_name)
            section.remove(element)
    _remove_keyframes_after_scene_topology_change(root)
    output_path, validation_model = _write_project_local_scene_atomically(
        project, tree=tree, previous_scene_path=source_scene
    )

    removed_interaction_names = [
        str(item.get("name", ""))
        for item in project.get("interaction_frames", [])
        if str(item.get("object_name", "")) == object_name
    ]
    project["interaction_frames"] = [
        item
        for item in project.get("interaction_frames", [])
        if str(item.get("object_name", "")) != object_name
    ]
    selected_interaction = str(project.get("selected_interaction_frame", ""))
    if selected_interaction in removed_interaction_names:
        remaining = project.get("interaction_frames", [])
        project["selected_interaction_frame"] = (
            str(remaining[0]["name"]) if remaining else ""
        )
    unlinked_binding_count = _unlink_deleted_object_from_task(
        project,
        object_name,
        removed_interaction_names=removed_interaction_names,
    )
    scene = project.setdefault("scene", {})
    scene.setdefault("object_pose_overrides", {}).pop(object_name, None)
    for import_record in scene.get("asset_imports", []):
        names = import_record.get("discovered_object_names", [])
        if isinstance(names, list) and object_name in names:
            import_record["discovered_object_names"] = [
                name for name in names if str(name) != object_name
            ]
            import_record["partially_or_fully_deleted"] = True
    _refresh_project_object_frames_from_compiled_scene(
        project,
        model=validation_model,
        excluded_object_names={object_name, body_name, *removed_names},
    )
    project.pop("solution", None)
    record = {
        "operation": "delete",
        "deleted_object_name": object_name,
        "deleted_mjcf_body_name": body_name,
        "generated_scene_mjcf_path": str(output_path),
        "removed_interaction_frame_names": removed_interaction_names,
        "unlinked_binding_count": int(unlinked_binding_count),
        "external_source_files_deleted": False,
    }
    scene.setdefault("asset_instance_operations", []).append(copy.deepcopy(record))
    save_project(project)
    return record


def apply_object_frame_pose_to_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_frame: dict[str, Any],
) -> dict[str, Any]:
    """Apply an authored object-root pose to an isolated/preview MuJoCo state."""

    properties = mjcf_object_body_properties(model, object_frame)
    if not bool(properties["mapped"]):
        return properties
    if not bool(properties["is_asset_root"]):
        raise PermissionError(
            f"MJCF body {properties['body_name']!r} is not a scene asset root"
        )
    body_id = int(properties["body_id"])
    position = np.asarray(object_frame["position"], dtype=np.float64).reshape(3)
    quaternion = normalize_wxyz(object_frame["quaternion_wxyz"])
    free_joint_id = properties["free_joint_id"]
    if free_joint_id is not None:
        qpos_address = int(model.jnt_qposadr[int(free_joint_id)])
        data.qpos[qpos_address : qpos_address + 3] = position
        data.qpos[qpos_address + 3 : qpos_address + 7] = quaternion
        dof_address = int(model.jnt_dofadr[int(free_joint_id)])
        data.qvel[dof_address : dof_address + 6] = 0.0
    else:
        parent_id = int(model.body_parentid[body_id])
        mujoco.mj_forward(model, data)
        parent_position = np.asarray(data.xpos[parent_id], dtype=np.float64)
        parent_rotation = np.asarray(data.xmat[parent_id], dtype=np.float64).reshape(
            3, 3
        )
        model.body_pos[body_id] = parent_rotation.T @ (
            position - parent_position
        )
        local_rotation = parent_rotation.T @ wxyz_to_matrix(quaternion)
        model.body_quat[body_id] = matrix_to_wxyz(local_rotation)
    mujoco.mj_forward(model, data)
    return properties


def apply_object_frame_poses_to_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_frames: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Replay every authored scene-object pose into one preview state.

    Robot-reference preview updates reset ``data.qpos`` to ``model.qpos0``.
    Free scene assets therefore need to be replayed after every such reset.
    Fixed/articulated bodies are applied first so their support geometry is in
    place before free bodies are positioned.  This mutates only the supplied
    editor/validation model and data; rollout state is never passed here.
    """

    frames = list(object_frames)
    mapped = [
        frame
        for frame in frames
        if bool(mjcf_object_body_properties(model, frame)["mapped"])
        and bool(mjcf_object_body_properties(model, frame)["is_asset_root"])
    ]
    mapped.sort(
        key=lambda frame: bool(
            mjcf_object_body_properties(model, frame)["is_free"]
        )
    )
    result: dict[str, dict[str, Any]] = {}
    for frame in mapped:
        result[str(frame["name"])] = apply_object_frame_pose_to_mujoco(
            model, data, frame
        )
    return result


def _load_runtime_source_mjcf(
    source: Path,
) -> tuple[mujoco.MjModel, dict[str, Any] | None]:
    """Load a scene with an explicit, opt-in legacy path-prefix rebase.

    Generated scene pools can outlive the host on which they were built.  A
    flattened MJCF may therefore contain absolute mesh/texture paths rooted in
    that host's checkout even though the same assets exist in the active
    workspace.  Keep the authored MJCF immutable and rebase only the in-memory
    XML passed to MuJoCo.  Both variables are required so an incomplete
    deployment fails closed instead of silently changing asset resolution.
    """

    source_prefix = os.environ.get("G1_MJCF_SOURCE_PREFIX", "").strip()
    target_prefix = os.environ.get("G1_MJCF_TARGET_PREFIX", "").strip()
    if not source_prefix and not target_prefix:
        return mujoco.MjModel.from_xml_path(str(source)), None
    if not source_prefix or not target_prefix:
        raise ValueError(
            "G1_MJCF_SOURCE_PREFIX and G1_MJCF_TARGET_PREFIX must be set together"
        )
    if source_prefix == target_prefix:
        raise ValueError("MJCF source and target path prefixes must differ")
    target_root = Path(target_prefix).expanduser().resolve()
    if not target_root.is_dir():
        raise FileNotFoundError(f"MJCF target path prefix does not exist: {target_root}")

    source_text = source.read_text(encoding="utf-8")
    replacement_count = source_text.count(source_prefix)
    if replacement_count == 0:
        return mujoco.MjModel.from_xml_path(str(source)), {
            "source_prefix": source_prefix,
            "target_prefix": str(target_root),
            "replacement_count": 0,
        }
    rebased_text = source_text.replace(source_prefix, str(target_root))
    return mujoco.MjModel.from_xml_string(rebased_text), {
        "source_prefix": source_prefix,
        "target_prefix": str(target_root),
        "replacement_count": replacement_count,
    }


def write_runtime_mjcf_with_object_poses(
    *,
    source_mjcf_path: Path | str,
    output_mjcf_path: Path | str,
    object_frames: Iterable[dict[str, Any]],
    ego_camera_profile: dict[str, Any] | None = None,
    position_tolerance_m: float = (
        RUNTIME_MJCF_POSE_ROUNDTRIP_POSITION_TOLERANCE_M
    ),
    rotation_tolerance_deg: float = (
        RUNTIME_MJCF_POSE_ROUNDTRIP_ROTATION_TOLERANCE_DEG
    ),
) -> dict[str, Any]:
    """Write a standalone runtime MJCF with authored asset initial poses.

    This is an initialization-only operation performed before MuJoCo rollout
    starts. It does not mutate live simulation state. World poses are converted
    into each body's parent-local MJCF ``pos``/``quat`` so free-joint ``qpos0``
    and fixed assets compile at the authored locations.
    """

    source = Path(source_mjcf_path).expanduser().resolve()
    output = Path(output_mjcf_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    frames = [copy.deepcopy(frame) for frame in object_frames]
    model, path_rebase = _load_runtime_source_mjcf(source)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    records: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    skipped: list[str] = []
    non_root_objects: list[str] = []
    for frame in frames:
        properties = mjcf_object_body_properties(model, frame)
        if not bool(properties["mapped"]):
            skipped.append(str(frame.get("name", "")))
            continue
        if not bool(properties["is_asset_root"]):
            non_root_objects.append(str(frame.get("name", "")))
            continue
        body_id = int(properties["body_id"])
        depth = 0
        cursor = body_id
        while cursor > 0:
            depth += 1
            cursor = int(model.body_parentid[cursor])
        records.append((depth, frame, properties))
    records.sort(key=lambda item: item[0])

    applied: list[str] = []
    for _depth, frame, properties in records:
        body_id = int(properties["body_id"])
        parent_id = int(model.body_parentid[body_id])
        target_position = np.asarray(frame["position"], dtype=np.float64).reshape(3)
        target_quaternion = normalize_wxyz(frame["quaternion_wxyz"])
        parent_position = np.asarray(data.xpos[parent_id], dtype=np.float64)
        parent_rotation = np.asarray(
            data.xmat[parent_id], dtype=np.float64
        ).reshape(3, 3)
        model.body_pos[body_id] = parent_rotation.T @ (
            target_position - parent_position
        )
        model.body_quat[body_id] = matrix_to_wxyz(
            parent_rotation.T @ wxyz_to_matrix(target_quaternion)
        )
        free_joint_id = properties["free_joint_id"]
        if free_joint_id is not None:
            address = int(model.jnt_qposadr[int(free_joint_id)])
            data.qpos[address : address + 3] = target_position
            data.qpos[address + 3 : address + 7] = target_quaternion
        mujoco.mj_forward(model, data)
        applied.append(str(frame["name"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveLastXML(str(output), model)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"MuJoCo did not write runtime MJCF: {output}")

    # All authored task scenes need the same robot-mounted camera contract for
    # synchronized VLA data collection.  This is a visual-only child of the
    # torso and therefore cannot change dynamics or the authored object poses.
    xml_tree = ET.parse(output)
    xml_root = xml_tree.getroot()
    torso = next(
        (
            body
            for body in xml_root.iter("body")
            if body.get("name") == "torso_link"
        ),
        None,
    )
    if torso is None:
        raise ValueError("Runtime G1 MJCF has no torso_link for the ego camera")
    ego_camera = next(
        (
            camera
            for camera in xml_root.iter("camera")
            if camera.get("name") == "groot_ego_view"
        ),
        None,
    )
    if ego_camera is None:
        ego_camera = ET.SubElement(
            torso,
            "camera",
            {
                "name": "groot_ego_view",
                "pos": "0.05 0 0.38",
                "xyaxes": "0 -1 0 0.258819 0 0.965926",
                "fovy": "90",
            },
        )
    applied_camera_profile = None
    if ego_camera_profile is not None:
        profile = copy.deepcopy(ego_camera_profile)
        if profile.get("schema") != "g1_ego_camera_orientation_override_v1":
            raise ValueError("Unsupported ego camera profile schema")
        if profile.get("camera_name", "groot_ego_view") != "groot_ego_view":
            raise ValueError("Task camera profile may only configure groot_ego_view")
        pitch_deg = float(profile["downward_pitch_deg"])
        if not math.isfinite(pitch_deg) or not 0.0 <= pitch_deg <= 60.0:
            raise ValueError("Ego camera downward pitch must be in [0, 60] degrees")
        pitch = math.radians(pitch_deg)
        yaw_offset_deg = float(profile.get("yaw_offset_deg", 0.0))
        if not math.isfinite(yaw_offset_deg) or abs(yaw_offset_deg) > 20.0:
            raise ValueError("Task ego camera yaw offset must be within +/-20 degrees")
        yaw_offset = math.radians(yaw_offset_deg)
        position = np.asarray(
            profile.get("position", [0.05, 0.0, 0.38]), dtype=np.float64
        ).reshape(3)
        if (
            not np.isfinite(position).all()
            or not 0.05 <= position[0] <= 0.20
            or abs(position[1]) > 1e-9
            or not 0.30 <= position[2] <= 0.50
        ):
            raise ValueError("Task ego camera position is outside the bounded torso mount envelope")
        # Task3 may move the visual-only camera forward within a tightly
        # bounded torso envelope to prevent the chest from occluding the low
        # pedal. Intrinsics, optical X axis, and dynamics stay unchanged.
        ego_camera.set("pos", " ".join(f"{value:.9f}" for value in position))
        ego_camera.set("fovy", "90")
        # ``mj_saveLastXML`` serializes an existing camera orientation as a
        # quaternion. MJCF permits exactly one orientation representation, so
        # discard it (and every alternate form) before writing ``xyaxes``.
        for orientation_attribute in ("quat", "axisangle", "euler", "zaxis"):
            ego_camera.attrib.pop(orientation_attribute, None)
        camera_x_axis = (
            math.sin(yaw_offset),
            -math.cos(yaw_offset),
            0.0,
        )
        camera_y_axis = (
            math.sin(pitch) * math.cos(yaw_offset),
            math.sin(pitch) * math.sin(yaw_offset),
            math.cos(pitch),
        )
        ego_camera.set(
            "xyaxes",
            " ".join(
                f"{value:.9f}" for value in (*camera_x_axis, *camera_y_axis)
            ),
        )
        applied_camera_profile = {
            **profile,
            "downward_pitch_deg": pitch_deg,
            "yaw_offset_deg": yaw_offset_deg,
            "position": position.tolist(),
            "fovy_deg": 90.0,
            "physics_abi_changed": False,
        }
    # Persist both cases: a task-specific override and the canonical camera
    # that was injected into legacy task MJCFs which did not already contain
    # ``groot_ego_view``.  Previously this write lived inside the override
    # branch, so Tasks 1/2/4/5/6 silently lost an injected camera.
    ET.indent(xml_tree, space="  ")
    xml_tree.write(output, encoding="unicode")

    validation_model = mujoco.MjModel.from_xml_path(str(output))
    validation_data = mujoco.MjData(validation_model)
    mujoco.mj_forward(validation_model, validation_data)
    maximum_position_error = 0.0
    maximum_rotation_error = 0.0
    for _depth, frame, _properties in records:
        body_name = str(frame.get("mjcf_body_name") or "")
        body_id = mujoco.mj_name2id(
            validation_model, mujoco.mjtObj.mjOBJ_BODY, body_name
        )
        if body_id < 0:
            raise ValueError(
                f"Runtime MJCF lost authored object body {body_name!r}"
            )
        position_error = float(
            np.linalg.norm(
                validation_data.xpos[body_id]
                - np.asarray(frame["position"], dtype=np.float64)
            )
        )
        actual_quaternion = normalize_wxyz(validation_data.xquat[body_id])
        target_quaternion = normalize_wxyz(frame["quaternion_wxyz"])
        rotation_error = math.degrees(
            2.0
            * math.acos(
                float(
                    np.clip(
                        abs(float(np.dot(actual_quaternion, target_quaternion))),
                        0.0,
                        1.0,
                    )
                )
            )
        )
        maximum_position_error = max(maximum_position_error, position_error)
        maximum_rotation_error = max(maximum_rotation_error, rotation_error)
    if maximum_position_error > float(position_tolerance_m):
        raise ValueError(
            "Runtime MJCF object-pose position validation failed: "
            f"{maximum_position_error:.9f} m > {position_tolerance_m:.9f} m"
        )
    if maximum_rotation_error > float(rotation_tolerance_deg):
        raise ValueError(
            "Runtime MJCF object-pose rotation validation failed: "
            f"{maximum_rotation_error:.9f} deg > "
            f"{rotation_tolerance_deg:.9f} deg"
        )
    return {
        "source_mjcf_path": str(source),
        "runtime_mjcf_path": str(output),
        "source_path_rebase": path_rebase,
        "applied_object_names": applied,
        "unmapped_object_names": skipped,
        "non_asset_root_object_names": non_root_objects,
        "maximum_position_error_m": maximum_position_error,
        "maximum_rotation_error_deg": maximum_rotation_error,
        "position_tolerance_m": float(position_tolerance_m),
        "rotation_tolerance_deg": float(rotation_tolerance_deg),
        "ego_camera_name": "groot_ego_view",
        "ego_camera_profile": applied_camera_profile,
        "initialization_only": True,
        "live_rollout_state_mutated": False,
    }


def validate_object_pose_physical_stability(
    *,
    mjcf_path: Path | str,
    object_frames: Iterable[dict[str, Any]],
    object_name: str,
    duration_s: float = 1.0,
    max_translation_m: float = 0.005,
    max_rotation_deg: float = 3.0,
    max_final_linear_speed_m_s: float = 0.02,
    max_final_angular_speed_rad_s: float = 0.20,
) -> dict[str, Any]:
    """Release one free object in an isolated scene and test pose stability.

    All non-selected generalized coordinates are restored after every physics
    step. This keeps the unpowered robot and unrelated free props from falling
    while preserving their collision geometry as static support. The isolated
    model/data are discarded and never become rollout state.
    """

    frames = [copy.deepcopy(frame) for frame in object_frames]
    selected = next(
        (frame for frame in frames if str(frame.get("name")) == str(object_name)),
        None,
    )
    if selected is None:
        raise ValueError(f"Missing object rigid frame {object_name!r}")
    model = mujoco.MjModel.from_xml_path(str(Path(mjcf_path).expanduser().resolve()))
    data = mujoco.MjData(model)
    # Fixed assets define the support geometry and must be placed before free
    # bodies. Metadata-only objects are intentionally ignored.
    apply_object_frame_poses_to_mujoco(model, data, frames)
    properties = mjcf_object_body_properties(model, selected)
    base = {
        "object_name": str(object_name),
        "body_name": str(properties["body_name"]),
        "mobility": str(properties["mobility"]),
        "mobility_zh": str(properties["mobility_zh"]),
        "isolated_simulation": True,
        "rollout_simulation_time_advanced": False,
        "duration_s": 0.0,
    }
    if not bool(properties["mapped"]):
        return {
            **base,
            "available": False,
            "stable": None,
            "warning": "该条目没有 MJCF 刚体映射，无法执行物理稳定性检查。",
        }
    if bool(properties["is_fixed"]):
        return {
            **base,
            "available": True,
            "stable": True,
            "stability_source": "fixed_constraint",
            "warning": "",
        }
    if str(properties["mobility"]) != "free":
        return {
            **base,
            "available": False,
            "stable": None,
            "warning": "关节约束物体需要任务专用关节状态检查，未按自由刚体释放。",
        }

    free_joint_id = int(properties["free_joint_id"])
    qpos_address = int(model.jnt_qposadr[free_joint_id])
    dof_address = int(model.jnt_dofadr[free_joint_id])
    initial_position = data.qpos[qpos_address : qpos_address + 3].copy()
    initial_quaternion = normalize_wxyz(
        data.qpos[qpos_address + 3 : qpos_address + 7]
    )
    held_qpos = data.qpos.copy()
    held_qvel = data.qvel.copy()
    selected_qpos = np.zeros(model.nq, dtype=bool)
    selected_qpos[qpos_address : qpos_address + 7] = True
    selected_qvel = np.zeros(model.nv, dtype=bool)
    selected_qvel[dof_address : dof_address + 6] = True
    step_count = max(1, int(math.ceil(float(duration_s) / model.opt.timestep)))
    max_translation = 0.0
    max_rotation = 0.0
    finite = True
    for _ in range(step_count):
        if model.nu:
            data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        data.qpos[~selected_qpos] = held_qpos[~selected_qpos]
        data.qvel[~selected_qvel] = held_qvel[~selected_qvel]
        mujoco.mj_forward(model, data)
        position = data.qpos[qpos_address : qpos_address + 3]
        quaternion = normalize_wxyz(
            data.qpos[qpos_address + 3 : qpos_address + 7]
        )
        translation = float(np.linalg.norm(position - initial_position))
        rotation = math.degrees(
            2.0
            * math.acos(
                float(
                    np.clip(
                        abs(float(np.dot(quaternion, initial_quaternion))),
                        0.0,
                        1.0,
                    )
                )
            )
        )
        max_translation = max(max_translation, translation)
        max_rotation = max(max_rotation, rotation)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            finite = False
            break
    final_position = data.qpos[qpos_address : qpos_address + 3].copy()
    final_quaternion = normalize_wxyz(
        data.qpos[qpos_address + 3 : qpos_address + 7]
    )
    final_translation = float(np.linalg.norm(final_position - initial_position))
    final_rotation = math.degrees(
        2.0
        * math.acos(
            float(
                np.clip(
                    abs(float(np.dot(final_quaternion, initial_quaternion))),
                    0.0,
                    1.0,
                )
            )
        )
    )
    final_linear_speed = float(
        np.linalg.norm(data.qvel[dof_address : dof_address + 3])
    )
    final_angular_speed = float(
        np.linalg.norm(data.qvel[dof_address + 3 : dof_address + 6])
    )
    stable = bool(
        finite
        and max_translation <= float(max_translation_m)
        and max_rotation <= float(max_rotation_deg)
        and final_linear_speed <= float(max_final_linear_speed_m_s)
        and final_angular_speed <= float(max_final_angular_speed_rad_s)
    )
    return {
        **base,
        "available": True,
        "stable": stable,
        "stability_source": "isolated_free_body_release",
        "duration_s": float(step_count * model.opt.timestep),
        "max_translation_m": max_translation,
        "final_translation_m": final_translation,
        "max_rotation_deg": max_rotation,
        "final_rotation_deg": final_rotation,
        "final_linear_speed_m_s": final_linear_speed,
        "final_angular_speed_rad_s": final_angular_speed,
        # Diagnostic result of this discarded, isolated simulation. Callers may
        # author it as a new scene initial pose, then validate that pose afresh;
        # it must never replace state in a running physical rollout.
        "final_object_pose": {
            "position": final_position.tolist(),
            "quaternion_wxyz": final_quaternion.tolist(),
        } if finite else None,
        "translation_limit_m": float(max_translation_m),
        "rotation_limit_deg": float(max_rotation_deg),
        "warning": (
            ""
            if stable
            else "释放后物体不能保持当前设定位姿，请调整高度、姿态或支撑关系。"
        ),
    }


def canonical_object_category(object_frame: dict[str, Any]) -> str:
    """Return a stable cross-task category for one rigid interaction object."""

    text = " ".join(
        str(object_frame.get(name, "")).lower()
        for name in ("name", "object_type", "mjcf_body_name")
    )
    aliases = (
        ("bottle", ("bottle", "pantene", "shampoo")),
        ("open_box", ("open_box", "drop_box", "basket", "container", "box")),
        ("drawer", ("drawer", "storage_door")),
        ("door_handle", ("door_handle", "handle", "lever")),
        ("pedal", ("pedal", "foot_press")),
        ("trash_bin", ("trash", "bin", "garbage")),
        ("door", ("door",)),
        ("table", ("table", "desk")),
    )
    for category, tokens in aliases:
        if any(token in text for token in tokens):
            return category
    fallback = str(object_frame.get("object_type", "object")).strip().lower()
    normalized = "_".join(part for part in fallback.replace("-", "_").split("_") if part)
    return normalized or "object"


def load_global_keypoint_binding_library(
    path: Path = GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
) -> dict[str, Any]:
    """Load the cross-task object-relative keypoint template library."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        return {
            "schema": GLOBAL_KEYPOINT_BINDING_LIBRARY_SCHEMA,
            "records": [],
        }
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if payload.get("schema") != GLOBAL_KEYPOINT_BINDING_LIBRARY_SCHEMA:
        raise ValueError(
            f"Unsupported global keypoint binding schema: {payload.get('schema')}"
        )
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Global keypoint binding library records must be a list")
    return payload


def save_global_keypoint_binding_library(
    library: dict[str, Any],
    path: Path = GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
) -> Path:
    """Atomically validate and save the shared binding library."""

    if library.get("schema") != GLOBAL_KEYPOINT_BINDING_LIBRARY_SCHEMA:
        raise ValueError("Global keypoint binding library schema mismatch")
    records = library.get("records")
    if not isinstance(records, list):
        raise ValueError("Global keypoint binding library records must be a list")
    seen: set[str] = set()
    for record in records:
        binding_id = str(record.get("binding_id", "")).strip()
        if not binding_id or binding_id in seen:
            raise ValueError(f"Invalid or duplicate global binding id: {binding_id!r}")
        seen.add(binding_id)
        if str(record.get("keypoint", "")) not in KEYPOINT_ORDER:
            raise ValueError(f"Invalid global binding keypoint: {record.get('keypoint')!r}")
        normalize_wxyz(record["relative_quaternion_wxyz"])
        position = np.asarray(record["relative_position"], dtype=np.float64).reshape(3)
        if not np.isfinite(position).all():
            raise ValueError("Global binding relative position must be finite")
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.", suffix=".tmp", dir=str(resolved.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(_jsonable(library), stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Validate the exact bytes before replacing the shared source.
        reloaded = json.loads(temporary.read_text(encoding="utf-8"))
        if reloaded.get("schema") != GLOBAL_KEYPOINT_BINDING_LIBRARY_SCHEMA:
            raise ValueError("Temporary global binding library failed reload validation")
        os.replace(temporary, resolved)
    finally:
        if temporary.exists():
            temporary.unlink()
    return resolved


def global_keypoint_binding_options(
    project: dict[str, Any],
    *,
    object_name: str,
    keypoint: str,
    path: Path = GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
) -> list[dict[str, Any]]:
    target = object_frame_by_name(project, object_name)
    category = canonical_object_category(target)
    return [
        copy.deepcopy(record)
        for record in load_global_keypoint_binding_library(path)["records"]
        if str(record.get("object_category")) == category
        and str(record.get("keypoint")) == str(keypoint)
    ]


from scripts.g1_shared_binding_sync import serialized_shared_edit


@serialized_shared_edit
def save_current_keypoint_binding_globally(
    project: dict[str, Any],
    *,
    keyframe_index: int,
    keypoint: str,
    object_name: str,
    display_name: str,
    replan_attempts: int,
    path: Path = GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
) -> dict[str, Any]:
    """Bind the current pose and upsert a shared template without compensation."""

    ensure_phase_schema(project)
    phase = project["timeline"]["keyframes"][int(keyframe_index)]
    pose = phase["poses"][str(keypoint)]
    pose["constrained"] = True
    pose["linked_object_name"] = str(object_name)
    pose["interaction_object_name"] = str(object_name)
    update_keypoint_object_link_from_world(project, int(keyframe_index), str(keypoint))
    target = object_frame_by_name(project, object_name)
    category = canonical_object_category(target)
    label = str(display_name).strip() or (
        f"{category} / {keypoint} / {phase['label']}"
    )
    library = load_global_keypoint_binding_library(path)
    existing = next(
        (
            item
            for item in library["records"]
            if str(item.get("display_name")) == label
            and str(item.get("object_category")) == category
            and str(item.get("keypoint")) == str(keypoint)
        ),
        None,
    )
    if existing is None:
        digest = hashlib.sha256(
            f"{category}|{keypoint}|{label}|{time.time_ns()}".encode("utf-8")
        ).hexdigest()[:16]
        existing = {"binding_id": f"binding_{digest}"}
        library["records"].append(existing)
    existing.update(
        {
            "display_name": label,
            "object_category": category,
            "keypoint": str(keypoint),
            "relative_position": copy.deepcopy(pose["link_relative_position"]),
            "relative_quaternion_wxyz": copy.deepcopy(
                pose["link_relative_quaternion_wxyz"]
            ),
            "binding_frame_kind": ASSET_BASE_LINK_FRAME_KIND,
            "orientation_enabled": bool(pose.get("orientation_enabled", False)),
            "source_task_profile": str(
                project.get("task_profile", {}).get("profile_id", "custom")
            ),
            "source_project_path": str(project.get("project_path", "")),
            "source_phase_label": str(phase["label"]),
            "sync_revision": str(time.time_ns()),
        }
    )
    pose["global_binding_id"] = str(existing["binding_id"])
    pose["object_category"] = category
    # Saving a reusable SE(3) binding does not authorize runtime correction.
    # Keep only the user's attempt-budget preference; explicit Phase-local
    # keypoint selection is handled independently by the editor.
    phase["runtime_compensation"]["replan_attempts"] = max(
        1, int(replan_attempts)
    )
    save_global_keypoint_binding_library(library, path)
    from scripts.g1_shared_binding_sync import publish_explicit_binding
    publish_explicit_binding(project)
    return copy.deepcopy(existing)


def apply_global_keypoint_binding(
    project: dict[str, Any],
    *,
    keyframe_index: int,
    keypoint: str,
    object_name: str,
    binding_id: str,
    replan_attempts: int,
    path: Path = GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
) -> dict[str, Any]:
    """Apply one shared object-relative template to the selected task object."""

    ensure_phase_schema(project)
    target = object_frame_by_name(project, object_name)
    category = canonical_object_category(target)
    record = next(
        (
            item
            for item in load_global_keypoint_binding_library(path)["records"]
            if str(item.get("binding_id")) == str(binding_id)
        ),
        None,
    )
    if record is None:
        raise KeyError(f"Unknown global keypoint binding: {binding_id}")
    if str(record.get("object_category")) != category:
        raise ValueError(
            f"Shared binding category {record.get('object_category')!r} does not "
            f"match selected object category {category!r}"
        )
    if str(record.get("keypoint")) != str(keypoint):
        raise ValueError(
            f"Shared binding keypoint {record.get('keypoint')!r} does not match {keypoint!r}"
        )
    phase = project["timeline"]["keyframes"][int(keyframe_index)]
    pose = phase["poses"][str(keypoint)]
    interaction_position = np.asarray(target["position"], dtype=np.float64)
    interaction_rotation = wxyz_to_matrix(target["quaternion_wxyz"])
    stored_relative_position = np.asarray(
        record["relative_position"], dtype=np.float64
    )
    stored_relative_rotation = wxyz_to_matrix(
        record["relative_quaternion_wxyz"]
    )
    base = object_binding_base_frame(project, object_name)
    base_position = np.asarray(base["position"], dtype=np.float64)
    base_rotation = wxyz_to_matrix(base["quaternion_wxyz"])
    if str(record.get("binding_frame_kind", "")) == ASSET_BASE_LINK_FRAME_KIND:
        base_relative_position = stored_relative_position
        base_relative_rotation = stored_relative_rotation
    else:
        # Existing shared templates were authored in the selected interaction
        # part frame. Convert them once to the asset base at application time.
        world_position = (
            interaction_position
            + interaction_rotation @ stored_relative_position
        )
        world_rotation = interaction_rotation @ stored_relative_rotation
        base_relative_position = base_rotation.T @ (
            world_position - base_position
        )
        base_relative_rotation = base_rotation.T @ world_rotation
    pose.update(
        {
            "constrained": True,
            "link_enabled": True,
            "linked_object_name": str(base["name"]),
            "interaction_object_name": str(object_name),
            "binding_base_mjcf_body_name": base.get("mjcf_body_name"),
            "link_frame_kind": ASSET_BASE_LINK_FRAME_KIND,
            "link_relative_position": base_relative_position.tolist(),
            "link_relative_quaternion_wxyz": matrix_to_wxyz(
                base_relative_rotation
            ).tolist(),
            "orientation_enabled": bool(record.get("orientation_enabled", False)),
            "global_binding_id": str(record["binding_id"]),
            "object_category": category,
        }
    )
    # Applying a shared point only establishes the object-relative target.
    # Rollout compensation remains an explicit Phase/keypoint choice.
    phase["runtime_compensation"]["replan_attempts"] = max(
        1, int(replan_attempts)
    )
    resolve_linked_keypoint_poses(project)
    return copy.deepcopy(record)


def update_keypoint_object_link_from_world(
    project: dict[str, Any], keyframe_index: int, keypoint: str
) -> dict[str, Any]:
    """Store an authored keypoint in the selected object's asset-base frame."""

    ensure_phase_schema(project)
    keyframe = project["timeline"]["keyframes"][int(keyframe_index)]
    pose = keyframe["poses"][str(keypoint)]
    if not bool(pose.get("constrained", False)):
        raise ValueError("Only an authored/constrained keypoint can be linked")
    linked_name = str(
        pose.get("linked_object_name", keyframe.get("linked_object_name", ""))
    )
    interaction_name = str(pose.get("interaction_object_name", ""))
    if interaction_name:
        current_base_name = str(
            object_binding_base_frame(project, interaction_name)["name"]
        )
        # If linked_name is still that canonical base, retain the semantic
        # interaction child.  Otherwise the editor has just selected a new
        # object and linked_name is authoritative for this rebind.
        object_name = (
            interaction_name if linked_name == current_base_name else linked_name
        )
    else:
        object_name = linked_name
    target = object_binding_base_frame(project, object_name)
    object_position = np.asarray(target["position"], dtype=np.float64)
    object_rotation = wxyz_to_matrix(target["quaternion_wxyz"])
    keypoint_position = np.asarray(pose["position"], dtype=np.float64)
    keypoint_rotation = wxyz_to_matrix(pose["quaternion_wxyz"])
    pose["link_relative_position"] = (
        object_rotation.T @ (keypoint_position - object_position)
    ).tolist()
    pose["link_relative_quaternion_wxyz"] = matrix_to_wxyz(
        object_rotation.T @ keypoint_rotation
    ).tolist()
    pose["link_enabled"] = True
    pose["interaction_object_name"] = object_name
    pose["linked_object_name"] = str(target["name"])
    pose["binding_base_mjcf_body_name"] = target.get("mjcf_body_name")
    pose["link_frame_kind"] = ASSET_BASE_LINK_FRAME_KIND
    return pose


def resolve_linked_keypoint_poses(project: dict[str, Any]) -> int:
    """Rebuild linked targets from current immutable asset-base poses."""

    ensure_phase_schema(project)
    updated = 0
    for keyframe in project["timeline"]["keyframes"]:
        for pose in keyframe["poses"].values():
            if not bool(pose.get("link_enabled", False)):
                continue
            object_name = str(
                pose.get(
                    "linked_object_name",
                    keyframe.get("linked_object_name", ""),
                )
            )
            if not object_name:
                continue
            target = object_frame_by_name(project, object_name)
            object_position = np.asarray(target["position"], dtype=np.float64)
            object_rotation = wxyz_to_matrix(target["quaternion_wxyz"])
            relative_position = np.asarray(
                pose["link_relative_position"], dtype=np.float64
            )
            relative_rotation = wxyz_to_matrix(
                pose["link_relative_quaternion_wxyz"]
            )
            pose["position"] = (
                object_position + object_rotation @ relative_position
            ).tolist()
            pose["quaternion_wxyz"] = matrix_to_wxyz(
                object_rotation @ relative_rotation
            ).tolist()
            pose["constrained"] = True
            updated += 1
    return updated


def phase_runtime_contract(project: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the object-relative/frozen-time contract consumed by rollout."""

    from humanoidverse.deploy_gripper.phase_hand_state import phase_hand_commands
    ensure_phase_schema(project)
    handoff_offset = operation_initial_pose_handoff_duration_s(project)
    result = []
    for index, keyframe in enumerate(project["timeline"]["keyframes"]):
        end = handoff_offset + float(keyframe["time_s"])
        duration = float(keyframe["duration_s"])
        start = end - duration
        links = []
        for keypoint in KEYPOINT_ORDER:
            pose = keyframe["poses"][keypoint]
            if not bool(pose.get("link_enabled", False)):
                continue
            object_name = str(
                pose.get(
                    "linked_object_name",
                    keyframe.get("linked_object_name", ""),
                )
            )
            target = object_frame_by_name(project, object_name) if object_name else {}
            links.append(
                {
                    "keypoint": keypoint,
                    "object_name": object_name,
                    "interaction_object_name": str(
                        pose.get("interaction_object_name", object_name)
                    ),
                    "object_pose_source": str(target.get("pose_source", "")),
                    "mjcf_body_name": target.get("mjcf_body_name"),
                    "link_frame_kind": str(
                        pose.get(
                            "link_frame_kind", ASSET_BASE_LINK_FRAME_KIND
                        )
                    ),
                    "relative_position": copy.deepcopy(
                        pose["link_relative_position"]
                    ),
                    "relative_quaternion_wxyz": copy.deepcopy(
                        pose["link_relative_quaternion_wxyz"]
                    ),
                    "orientation_enabled": bool(
                        pose.get("orientation_enabled", False)
                    ),
                }
            )
        compensation = keyframe["runtime_compensation"]
        selected_compensation_keypoints = [
            str(name) for name in compensation.get("keypoints", [])
        ]
        linked_names = {str(item["keypoint"]) for item in links}
        unbound_selected = sorted(
            set(selected_compensation_keypoints) - linked_names
        )
        if unbound_selected:
            raise ValueError(
                f"Phase {keyframe['label']!r} selects rollout compensation for "
                f"unbound keypoints {unbound_selected}"
            )
        compensation["keypoints"] = [
            name for name in KEYPOINT_ORDER if name in selected_compensation_keypoints
        ]
        compensation["enabled"] = bool(compensation["keypoints"])
        result.append(
            {
                "index": index,
                "name": str(keyframe["label"]),
                "phase_type": str(keyframe["phase_type"]),
                "start_time_s": start,
                "time_s": start,
                "duration_s": duration,
                "end_time_s": end,
                "start_frame": int(round(start * CONTROL_HZ)),
                "frame": int(round(start * CONTROL_HZ)),
                "end_frame": int(round(end * CONTROL_HZ)),
                "hands": phase_hand_commands(keyframe),
                "linked_object_name": str(keyframe.get("linked_object_name", "")),
                "linked_keypoints": links,
                "runtime_compensation": copy.deepcopy(
                    keyframe["runtime_compensation"]
                ),
                **(
                    {"joint_posture_prior": copy.deepcopy(keyframe["joint_posture_prior"])}
                    if "joint_posture_prior" in keyframe
                    else {}
                ),
            }
        )
    return result


def load_or_create_project(
    *,
    project_path: Path,
    scene_mjcf_path: Path | None,
    scene_metadata_path: Path | None,
) -> dict[str, Any]:
    project_path = project_path.expanduser().resolve()
    if project_path.is_file():
        project = json.loads(project_path.read_text(encoding="utf-8"))
        if project.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported project schema: {project.get('schema')}")
        project["project_path"] = str(project_path)
        for binding in project.get("robot", {}).get("keypoint_bindings", {}).values():
            binding["editable"] = True
        for keyframe in project.get("timeline", {}).get("keyframes", []):
            for pose in keyframe.get("poses", {}).values():
                pose.setdefault("constrained", False)
        project.setdefault("solver", {}).setdefault("mode", "full_body_sparse_keypoints")
        project["solver"].setdefault("lower_body_regularization", 0.65)
        project["solver"].setdefault("root_position_regularization", 2.5)
        project["solver"].setdefault("root_rotation_regularization", 1.2)
        project["solver"].setdefault("foot_ground_clearance_m", 0.002)
        project["solver"].setdefault(
            "foot_ground_penetration_tolerance_m", 0.0005
        )
        project["solver"].setdefault("foot_ground_residual_weight", 120.0)
        project["solver"].setdefault("foot_position_weight", 40.0)
        project["solver"].setdefault(
            "foot_tilt_weight",
            float(project["solver"].get("foot_rotation_weight", 8.0)),
        )
        project["solver"].setdefault("foot_yaw_limit_deg", 15.0)
        project["solver"].setdefault("foot_yaw_limit_weight", 8.0)
        ensure_auto_route_initial_pose_contract(project)
        refresh_object_frames_from_scene(project)
        ensure_phase_schema(project)
        ensure_physical_symmetric_hand_keypoints(project)
        ensure_phase_schema(project)
        ensure_task_segment_schema(project)
        if project["task_timeline"]["segments"]:
            activate_task_segment(
                project,
                str(project["task_timeline"]["active_segment_id"]),
                sync_current=False,
            )
        resolve_linked_keypoint_poses(project)
        return project
    if scene_mjcf_path is None:
        raise ValueError("--scene is required when creating a new project")
    project = create_project(
        scene_mjcf_path=scene_mjcf_path,
        scene_metadata_path=scene_metadata_path,
        project_path=project_path,
    )
    save_project(project)
    return project


def selected_interaction_frame(project: dict[str, Any]) -> dict[str, Any]:
    selected = str(project["selected_interaction_frame"])
    for frame in project["interaction_frames"]:
        if str(frame["name"]) == selected:
            return frame
    raise ValueError(f"Missing interaction frame {selected!r}")


def palm_point_local_for_hand(project: dict[str, Any], hand: str) -> np.ndarray:
    ensure_phase_schema(project)
    config = project["grasp_match"]
    values = config["palm_point_local_m_by_hand"][str(hand)]
    return np.asarray(values, dtype=np.float64).reshape(3)


def match_grasp_point(project: dict[str, Any], keyframe_index: int) -> dict[str, Any]:
    config = project["grasp_match"]
    hand = str(config["hand"])
    keypoint = f"{hand}_hand"
    target = selected_interaction_frame(project)
    target_position = np.asarray(target["position"], dtype=np.float64)
    target_position += np.asarray(config.get("task_offset_world_m", [0, 0, 0]), dtype=np.float64)
    legacy_target_quaternion = normalize_wxyz(target["quaternion_wxyz"])
    correction = normalize_wxyz(
        project.get("robot", {})
        .get(
            "legacy_target_to_hand_keypoint_quaternion_wxyz_by_hand",
            {hand: [1.0, 0.0, 0.0, 0.0]},
        )
        .get(hand, [1.0, 0.0, 0.0, 0.0])
    )
    target_quaternion = matrix_to_wxyz(
        wxyz_to_matrix(legacy_target_quaternion) @ wxyz_to_matrix(correction)
    )
    palm_point_local = palm_point_local_for_hand(project, hand)
    config["palm_point_local_m"] = palm_point_local.tolist()
    site_position = target_position - wxyz_to_matrix(target_quaternion) @ palm_point_local
    pose = project["timeline"]["keyframes"][int(keyframe_index)]["poses"][keypoint]
    pose["position"] = site_position.tolist()
    pose["quaternion_wxyz"] = target_quaternion.tolist()
    pose["orientation_enabled"] = True
    pose["constrained"] = True
    return {
        "hand": hand,
        "keypoint": keypoint,
        "interaction_position": target_position.tolist(),
        "palm_point_local_m": palm_point_local.tolist(),
        "derived_hand_site_position": site_position.tolist(),
        "quaternion_wxyz": target_quaternion.tolist(),
    }


__all__ = ['REPO_ROOT', 'interaction_frame_by_name', 'object_frame_by_name', 'object_binding_base_frame', 'update_object_frame_pose', 'mjcf_object_body_properties', 'annotate_object_frame_permissions', '_absolute_mjcf_asset_file_paths', 'import_mjcf_asset_into_project', '_MJCF_NAMED_REFERENCE_ATTRIBUTES', '_project_scene_tree_with_absolute_assets', '_world_root_body_element', '_element_named_references', '_rename_mjcf_element_names', '_remove_keyframes_after_scene_topology_change', '_write_project_local_scene_atomically', '_refresh_project_object_frames_from_compiled_scene', '_unlink_deleted_object_from_task', 'duplicate_project_asset', 'delete_project_asset', 'apply_object_frame_pose_to_mujoco', 'apply_object_frame_poses_to_mujoco', 'write_runtime_mjcf_with_object_poses', 'validate_object_pose_physical_stability', 'canonical_object_category', 'load_global_keypoint_binding_library', 'save_global_keypoint_binding_library', 'global_keypoint_binding_options', 'save_current_keypoint_binding_globally', 'apply_global_keypoint_binding', 'update_keypoint_object_link_from_world', 'resolve_linked_keypoint_poses', 'phase_runtime_contract', 'load_or_create_project', 'selected_interaction_frame', 'palm_point_local_for_hand', 'match_grasp_point']
