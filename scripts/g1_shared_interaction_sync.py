"""Save and propagate complete reusable IK interactions in asset/stance frames."""
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.g1_shared_binding_sync import SharedBindingSync, shared_library_lock, atomic_project_write

SCHEMA = "g1_shared_authored_interactions_v1"


class SharedInteractionSync(SharedBindingSync):
    def __init__(self, project, project_paths, *, library_path=None, app=None):
        from scripts.g1_interactive_ik_project import GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH
        self.binding_path = GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH
        self.template_names = self._template_names()
        path = library_path or self.binding_path.with_name("shared_authored_interactions_g1.json")
        super().__init__(project, project_paths, library_path=path, app=app)
        self.baseline = self._snapshots(project)

    def _template_names(self):
        from scripts.g1_interactive_ik_project import REPO_ROOT
        import yaml
        return {str(p["id"]) for path in (REPO_ROOT / "data/g1_task_generation/interactions").glob("*.yaml")
                for p in [yaml.safe_load(path.read_text(encoding="utf-8"))] if isinstance(p, dict) and p.get("id")}

    def _bindings(self):
        from scripts.g1_interactive_ik_scene_assets import load_global_keypoint_binding_library
        return {r["binding_id"]: r for r in load_global_keypoint_binding_library(self.binding_path)["records"]}

    def _identity(self, segment):
        if segment.get("shared_interaction_template_id") and segment.get("shared_interaction_identity_source") in ("explicit", "manipulation_hand_binding_v1"):
            return segment["shared_interaction_template_id"]
        bindings = self._bindings()
        counts = {}
        for phase in segment["timeline"]["keyframes"]:
            for keypoint, pose in phase["poses"].items():
                if not pose.get("link_enabled"):
                    continue
                record = bindings.get(pose.get("global_binding_id"), {})
                name = record.get("display_name", "").split("/")[0].strip()
                if name in self.template_names:
                    # Old calibrated tasks mix generic bottle hand bindings with
                    # cola-specific posture/foot bindings. The manipulation hand
                    # identifies the reusable action, not the supporting feet.
                    counts[name] = counts.get(name, 0) + (10 if keypoint in ("left_hand", "right_hand") else 1)
        if not counts:
            return None
        ordered = sorted(counts, key=lambda name: -counts[name])
        if len(ordered) > 1 and counts[ordered[0]] == counts[ordered[1]]:
            return None
        return ordered[0]

    def _segments(self, project):
        from scripts.g1_interactive_ik_project import sync_active_task_segment
        sync_active_task_segment(project)
        for segment in project["task_timeline"]["segments"]:
            if segment["segment_type"] == "ik":
                identity = self._identity(segment)
                if identity:
                    segment["shared_interaction_template_id"] = identity
                    segment["shared_interaction_identity_source"] = "manipulation_hand_binding_v1"
                    yield identity, segment

    @staticmethod
    def _stance(segment):
        from scripts.g1_interactive_ik_project import yaw_wxyz, wxyz_to_matrix
        start = segment["interaction_start"]
        return np.asarray(start["position"], dtype=float), wxyz_to_matrix(yaw_wxyz(float(start["yaw_rad"])))

    def pack(self, project, segment):
        from scripts.g1_interactive_ik_project import wxyz_to_matrix, matrix_to_wxyz
        from scripts.g1_interactive_ik_scene_assets import canonical_object_category, object_frame_by_name
        position, rotation = self._stance(segment)
        timeline = copy.deepcopy(segment["timeline"])
        objects = {}
        for phase in timeline["keyframes"]:
            phase.pop("time_s", None)
            phase.pop("linked_interaction_frame", None)
            phase.pop("linked_object_name", None)
            for keypoint, pose in phase["poses"].items():
                # Even non-binding authored targets are transferable in the local
                # interaction stance; never copy a task's absolute world targets.
                pose["position"] = (rotation.T @ (np.asarray(pose["position"]) - position)).tolist()
                pose["quaternion_wxyz"] = matrix_to_wxyz(rotation.T @ wxyz_to_matrix(pose["quaternion_wxyz"])).tolist()
                if pose.get("link_enabled"):
                    name = pose.get("interaction_object_name") or pose["linked_object_name"]
                    if name not in objects:
                        obj = object_frame_by_name(project, name)
                        objects[name] = {"category": canonical_object_category(obj), "binding_ids": []}
                    binding_id = pose.get("global_binding_id")
                    if binding_id and binding_id not in objects[name]["binding_ids"]:
                        objects[name]["binding_ids"].append(binding_id)
                    pose["sync_object_role"] = name
                for field in ("linked_object_name", "interaction_object_name", "binding_base_mjcf_body_name", "global_binding_revision"):
                    pose.pop(field, None)
        return {"timeline": timeline, "objects": objects,
                "handoff_duration_s": segment["handoff_duration_s"]}

    @staticmethod
    def _fingerprint(snapshot):
        snapshot = copy.deepcopy(snapshot)
        for phase in snapshot["timeline"]["keyframes"]:
            for pose in phase["poses"].values():
                if pose.get("link_enabled") or not pose.get("constrained"):
                    # FK-only preview movement and object-world movement are not edits.
                    pose.pop("position", None)
                    pose.pop("quaternion_wxyz", None)
                if not pose.get("link_enabled"):
                    pose.pop("link_relative_position", None)
                    pose.pop("link_relative_quaternion_wxyz", None)
        # Repeated schema/SLERP round trips must not publish float roundoff.
        def rounded(value):
            if isinstance(value, float): return round(value, 9)
            if isinstance(value, dict): return {k: rounded(v) for k, v in value.items()}
            if isinstance(value, list): return [rounded(v) for v in value]
            return value
        return hashlib.sha256(json.dumps(rounded(snapshot), sort_keys=True).encode()).hexdigest()

    def _snapshots(self, project):
        return {segment["segment_id"]: self._fingerprint(self.pack(project, segment))
                for _, segment in self._segments(project)}

    def _records(self):
        if self.path.is_file():
            library = json.loads(self.path.read_text(encoding="utf-8"))
            if library.get("schema") != SCHEMA:
                raise ValueError("Invalid shared interaction library schema")
        else:
            library = {"schema": SCHEMA, "records": []}
        return library, {r["template_id"]: r for r in library["records"]}

    def _object_mapping(self, project, segment, record):
        from scripts.g1_interactive_ik_scene_assets import canonical_object_category, object_frame_by_name
        existing = {}
        for phase in segment["timeline"]["keyframes"]:
            for pose in phase["poses"].values():
                if pose.get("link_enabled") and pose.get("global_binding_id"):
                    name = pose.get("interaction_object_name") or pose["linked_object_name"]
                    existing.setdefault(pose["global_binding_id"], set()).add(name)
        mapping = {}
        for source, role in record["snapshot"]["objects"].items():
            candidates = set()
            for binding_id in role["binding_ids"]:
                candidates.update(existing.get(binding_id, set()))
            candidates = {name for name in candidates if canonical_object_category(object_frame_by_name(project, name)) == role["category"]}
            if not candidates:
                same_name = [obj["name"] for obj in project["object_frames"] if obj["name"] == source and canonical_object_category(obj) == role["category"]]
                candidates = set(same_name)
            if len(candidates) != 1:
                raise ValueError(f"共享动作 {record['template_id']} 的物体映射不唯一：{source}: {sorted(candidates)}")
            mapping[source] = candidates.pop()
        return mapping

    def apply(self, project, records):
        from scripts.g1_interactive_ik_project import (
            ASSET_BASE_LINK_FRAME_KIND, wxyz_to_matrix, matrix_to_wxyz, ensure_phase_schema,
        )
        from scripts.g1_interactive_ik_scene_assets import object_binding_base_frame
        changed = []
        segments = project["task_timeline"]["segments"]
        for identity, segment in self._segments(project):
            record = records.get(identity)
            if not record or segment.get("shared_interaction_revision") == record["revision"]:
                continue
            mapping = self._object_mapping(project, segment, record)
            position, rotation = self._stance(segment)
            timeline = copy.deepcopy(record["snapshot"]["timeline"])
            for phase in timeline["keyframes"]:
                phase["linked_interaction_frame"] = segment["selected_interaction_frame"]
                phase["linked_object_name"] = next(iter(mapping.values()), project["object_frames"][0]["name"])
                for pose in phase["poses"].values():
                    pose["position"] = (position + rotation @ np.asarray(pose["position"])).tolist()
                    pose["quaternion_wxyz"] = matrix_to_wxyz(rotation @ wxyz_to_matrix(pose["quaternion_wxyz"])).tolist()
                    if pose.get("link_enabled"):
                        target = mapping[pose.pop("sync_object_role")]
                        base = object_binding_base_frame(project, target)
                        base_rotation = wxyz_to_matrix(base["quaternion_wxyz"])
                        pose.update(interaction_object_name=target, linked_object_name=base["name"],
                                    binding_base_mjcf_body_name=base.get("mjcf_body_name"), link_frame_kind=ASSET_BASE_LINK_FRAME_KIND,
                                    position=(np.asarray(base["position"]) + base_rotation @ np.asarray(pose["link_relative_position"])).tolist(),
                                    quaternion_wxyz=matrix_to_wxyz(base_rotation @ wxyz_to_matrix(pose["link_relative_quaternion_wxyz"])).tolist())
            segment["timeline"] = timeline
            segment["handoff_duration_s"] = record["snapshot"]["handoff_duration_s"]
            segment["shared_interaction_revision"] = record["revision"]
            # Normalize only this segment, preserving its scene and task context.
            view = dict(project);view["timeline"] = timeline
            ensure_phase_schema(view)
            if project["task_timeline"]["active_segment_id"] == segment["segment_id"]:
                project["timeline"] = timeline
            changed.append(segment["segment_id"])
            index = next(i for i, item in enumerate(segments) if item is segment)
            for later in segments[index:]:later.pop("solution", None)
            project.pop("solution", None)
        return changed

    def _persist_peers(self, records):
        from scripts.g1_interactive_ik_runtime import build_task_segment_plan
        source = Path(self.project["project_path"]).resolve()
        peers = []
        for path in self.project_paths:
            if path == source or not path.is_file():continue
            peer = json.loads(path.read_text(encoding="utf-8"))
            if not peer.get("task_timeline"):continue
            changed = self.apply(peer, records)
            if not changed:continue
            plan = build_task_segment_plan(copy.deepcopy(peer))
            revision = max(r["revision"] for r in records.values())
            self._backup(path, revision)
            atomic_project_write(peer, path)
            atomic_project_write(plan, Path(peer["outputs"]["directory"]) / "interactive_task_segments.json")
            peers.append(str(path))
        return peers

    @contextmanager
    def save_context(self):
        import threading
        with (self.app.lock if self.app else threading.RLock()), shared_library_lock(self.path):
            library, records = self._records()
            edits = {}
            for identity, segment in self._segments(self.project):
                snapshot = self.pack(self.project, segment)
                previous = self.baseline.get(segment["segment_id"])
                if previous is None or previous == self._fingerprint(snapshot):continue
                if identity in edits and self._fingerprint(edits[identity]["snapshot"]) != self._fingerprint(snapshot):
                    raise ValueError("同一共享动作的多个实例存在不同修改，请分次保存：" + identity)
                edits[identity] = {"template_id": identity, "revision": str(time.time_ns()),
                                   "source_project_path": self.project["project_path"],
                                   "source_segment_id": segment["segment_id"], "snapshot": snapshot}
            for identity, record in edits.items():
                records[identity] = record
            library["records"] = list(records.values())
            changed = self.apply(self.project, records)
            yield
            if edits:
                self._backup(self.path, next(iter(edits.values()))["revision"])
                atomic_project_write(library, self.path)
            peers = self._persist_peers(records)
            self.baseline = self._snapshots(self.project)
            self.last_summary = (f"共享动作已同步：{len(edits)} 套模板，更新 {len(peers)} 个复用任务（含 Phase 顺序、时长和开闭手）。" if edits else "")
            if changed:self._refresh(changed)
            if self.last_summary:print("[shared-interaction-sync]", self.last_summary, peers, flush=True)

    def _refresh(self, changed):
        if self.app:
            try:index = self.app._selected_keyframe_index()
            except (ValueError, IndexError):index = 0
            self.app.refresh_keyframe_options(index)
        super()._refresh(changed)

    def poll(self):
        import threading
        with (self.app.lock if self.app else threading.RLock()), shared_library_lock(self.path):
            _, records = self._records()
            changed = self.apply(self.project, records)
            if changed:
                current = self._snapshots(self.project)
                for segment_id in changed:self.baseline[segment_id] = current[segment_id]
                self._refresh(changed)
                if self.app:self.app._set_status(f"已同步 {len(changed)} 套共享动作（包含新增/删除 Phase）；请重新预览 IK。")
            return changed

    def publish_explicit(self):
        # Saving a shared point also saves and publishes its complete interaction.
        from scripts.g1_interactive_ik_project import save_project
        from scripts.g1_interactive_ik_runtime import export_task_segment_plan
        save_project(self.project)
        export_task_segment_plan(self.project)
