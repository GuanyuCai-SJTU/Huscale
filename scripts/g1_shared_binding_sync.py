"""Publish saved shared points and synchronize their task instances.

Only a saved edit publishes. Unsaved edits remain local. Incoming revisions
replace matching bound points, never another task's scene or compensation.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import traceback
from functools import wraps

import numpy as np

_instances = {}
_thread_lock = threading.RLock()
_lock_depth = threading.local()


@contextmanager
def shared_library_lock(path):
    """Serialize library/project writes across editor processes on Windows/Linux."""
    with _thread_lock:
        depth = getattr(_lock_depth, "depth", 0)
        if depth:
            _lock_depth.depth += 1
            try:
                yield
            finally:
                _lock_depth.depth -= 1
            return
        lock_path = Path(str(path) + ".sync.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as stream:
            if stream.seek(0, 2) == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                deadline = time.monotonic() + 30
                while True:
                    try:
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() > deadline:
                            raise TimeoutError("Shared binding save lock timed out")
                        time.sleep(.05)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX)
            _lock_depth.depth = 1
            try:
                yield
            finally:
                _lock_depth.depth = 0
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_UN)


def atomic_project_write(project, path):
    from scripts.g1_interactive_ik_project import _jsonable
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(_jsonable(project), stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _slots(project):
    from scripts.g1_interactive_ik_project import sync_active_task_segment
    sync_active_task_segment(project)
    for segment in project["task_timeline"]["segments"]:
        if segment["segment_type"] != "ik":
            continue
        for index, phase in enumerate(segment["timeline"]["keyframes"]):
            for keypoint, pose in phase["poses"].items():
                if pose.get("link_enabled") and pose.get("global_binding_id"):
                    yield (segment["segment_id"], index, keypoint), segment, phase, pose


def _payload(pose):
    from scripts.g1_interactive_ik_project import normalize_wxyz
    p = np.asarray(pose["link_relative_position"], dtype=float).reshape(3)
    q = normalize_wxyz(pose["link_relative_quaternion_wxyz"])
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Shared binding pose must be finite")
    # q and -q encode the same rotation.
    if q[np.argmax(np.abs(q))] < 0:
        q = -q
    return (str(pose["global_binding_id"]), p.tolist(), q.tolist(),
            bool(pose.get("orientation_enabled", False)))


def _same(a, b):
    return (a[0] == b[0] and a[3] == b[3]
            and np.allclose(a[1], b[1], atol=1e-10, rtol=0)
            and np.allclose(a[2], b[2], atol=1e-10, rtol=0))


def apply_revisions(project, records):
    """Apply saved asset-base SE(3) to every instance, preserving local metadata."""
    from scripts.g1_interactive_ik_project import (
        ASSET_BASE_LINK_FRAME_KIND, matrix_to_wxyz, wxyz_to_matrix,
    )
    from scripts.g1_interactive_ik_scene_assets import (
        canonical_object_category, object_binding_base_frame, object_frame_by_name,
    )
    changed = []
    first_changed_segment = None
    segments = project["task_timeline"]["segments"]
    for slot, segment, phase, pose in _slots(project):
        record = records.get(pose["global_binding_id"])
        if not record or not record.get("sync_revision"):
            continue  # Historical copies are not implicitly overwritten on upgrade.
        if pose.get("global_binding_revision") == record["sync_revision"]:
            continue
        object_name = pose.get("interaction_object_name") or pose["linked_object_name"]
        obj = object_frame_by_name(project, object_name)
        if record["keypoint"] != slot[2] or record["object_category"] != canonical_object_category(obj):
            raise ValueError(f"Shared binding category/keypoint mismatch: {slot}")
        if record.get("binding_frame_kind") != ASSET_BASE_LINK_FRAME_KIND:
            raise ValueError("Shared synchronization requires an asset-base binding")
        base = object_binding_base_frame(project, object_name)
        rotation = wxyz_to_matrix(base["quaternion_wxyz"])
        pose.update(
            link_relative_position=copy.deepcopy(record["relative_position"]),
            link_relative_quaternion_wxyz=copy.deepcopy(record["relative_quaternion_wxyz"]),
            orientation_enabled=bool(record.get("orientation_enabled", False)),
            link_frame_kind=ASSET_BASE_LINK_FRAME_KIND,
            linked_object_name=base["name"],
            binding_base_mjcf_body_name=base.get("mjcf_body_name"),
            global_binding_revision=record["sync_revision"],
            position=(np.asarray(base["position"]) + rotation @ np.asarray(record["relative_position"])).tolist(),
            quaternion_wxyz=matrix_to_wxyz(rotation @ wxyz_to_matrix(record["relative_quaternion_wxyz"])).tolist(),
        )
        changed.append(slot)
        seg_index = next(i for i, item in enumerate(segments) if item is segment)
        first_changed_segment = seg_index if first_changed_segment is None else min(first_changed_segment, seg_index)
    if first_changed_segment is not None:
        # A changed endpoint also invalidates all later reference seeds.
        for segment in segments[first_changed_segment:]:
            segment.pop("solution", None)
        project.pop("solution", None)
    return changed


class SharedBindingSync:
    def __init__(self, project, project_paths, *, library_path=None, app=None):
        from scripts.g1_interactive_ik_project import GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH
        self.project = project
        self.app = app
        self.path = Path(library_path or GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH).resolve()
        self.project_paths = sorted(set(Path(p).resolve() for p in project_paths))
        self.baseline = {(slot[0], id(phase), slot[2]): _payload(pose)
                         for slot, _, phase, pose in _slots(project)}
        self.last_summary = ""
        self.stop_event = threading.Event()
        _instances[id(project)] = self

    def close(self):
        self.stop_event.set()
        _instances.pop(id(self.project), None)

    def _records(self):
        from scripts.g1_interactive_ik_scene_assets import load_global_keypoint_binding_library
        library = load_global_keypoint_binding_library(self.path)
        return library, {r["binding_id"]: r for r in library["records"]}

    def _backup(self, path, revision):
        path = Path(path)
        if path.is_file():
            target = self.path.parent / "sync_backups" / str(revision)
            target.mkdir(parents=True, exist_ok=True)
            # Project paths can share filenames in different task directories.
            import hashlib
            prefix = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:10]
            shutil.copy2(path, target / (prefix + "_" + path.name))

    def _persist_peers(self, records):
        from scripts.g1_interactive_ik_runtime import build_task_segment_plan
        peers = []
        source = Path(self.project["project_path"]).resolve()
        for path in self.project_paths:
            if path == source or not path.is_file():
                continue
            peer = json.loads(path.read_text(encoding="utf-8"))
            if not peer.get("task_timeline"):
                continue
            slots = apply_revisions(peer, records)
            if not slots:
                continue
            plan = build_task_segment_plan(copy.deepcopy(peer))
            revision = max(str(r.get("sync_revision", "0")) for r in records.values())
            self._backup(path, revision)
            output = Path(peer["outputs"]["directory"]) / "interactive_task_segments.json"
            atomic_project_write(peer, path)
            atomic_project_write(plan, output)
            peers.append(str(path))
        return peers

    @contextmanager
    def save_context(self):
        from scripts.g1_interactive_ik_scene_assets import save_global_keypoint_binding_library
        from scripts.g1_interactive_ik_project import ASSET_BASE_LINK_FRAME_KIND
        app_lock = self.app.lock if self.app else threading.RLock()
        with app_lock, shared_library_lock(self.path):
            library, records = self._records()
            edits = {}
            for slot, _, phase, pose in _slots(self.project):
                value = _payload(pose)
                previous = self.baseline.get((slot[0], id(phase), slot[2]))
                if previous is None or _same(value, previous):
                    continue
                record = records.get(value[0])
                if record is None:
                    raise KeyError(f"Missing shared binding: {value[0]}")
                # Rebinding an unchanged template is an application, not publication.
                canonical = (value[0], record["relative_position"], record["relative_quaternion_wxyz"], bool(record.get("orientation_enabled", False)))
                if _same(value, canonical):
                    continue
                if value[0] in edits and not _same(value, edits[value[0]][0]):
                    raise ValueError("同一共享模板在当前任务中有不同修改，请先统一后保存：" + record["display_name"])
                if pose.get("link_frame_kind") != ASSET_BASE_LINK_FRAME_KIND:
                    raise ValueError("Shared publication requires an asset-base pose")
                edits[value[0]] = (value, phase["label"], slot[2])
            revision = str(time.time_ns())
            for binding_id, (value, label, keypoint) in edits.items():
                record = records[binding_id]
                if record["keypoint"] != keypoint:
                    raise ValueError("Shared publication keypoint mismatch")
                record.update(relative_position=value[1], relative_quaternion_wxyz=value[2],
                              orientation_enabled=value[3], binding_frame_kind=ASSET_BASE_LINK_FRAME_KIND,
                              sync_revision=revision, source_project_path=self.project["project_path"],
                              source_phase_label=label)
            changed = apply_revisions(self.project, records)
            yield
            if edits:
                self._backup(self.path, revision)
                save_global_keypoint_binding_library(library, self.path)
            peers = self._persist_peers(records)
            self.baseline = {(slot[0], id(phase), slot[2]): _payload(pose)
                             for slot, _, phase, pose in _slots(self.project)}
            self.last_summary = (f"共享模板已保存并同步：{len(edits)} 个修改，更新 {len(peers)} 个复用任务。" if edits else "")
            if changed:
                self._refresh(changed)
            if self.last_summary:
                print("[shared-binding-sync]", self.last_summary, peers, flush=True)

    def _refresh(self, changed):
        if not self.app:
            return
        self.app.playback_generation += 1
        self.app.playback_running = False
        self.app.phase_playback_cache = None
        self.app.phase_playback_cache_fingerprint = ""
        self.app.last_keypoint_undo = None
        self.app.refresh_keyframe_editor()
        self.app.refresh_robot()

    def poll(self):
        app_lock = self.app.lock if self.app else threading.RLock()
        with app_lock, shared_library_lock(self.path):
            _, records = self._records()
            changed = apply_revisions(self.project, records)
            if changed:
                # Update only incoming slots' baselines. Other unsaved edits stay dirty.
                for slot, _, phase, pose in _slots(self.project):
                    if slot in changed:
                        self.baseline[(slot[0], id(phase), slot[2])] = _payload(pose)
                self._refresh(changed)
                if self.app:
                    self.app._set_status(f"已同步共享模板：{len(changed)} 个复用点；请重新预览 IK。")
            return changed

    def publish_explicit(self):
        with shared_library_lock(self.path):
            _, records = self._records()
            changed = apply_revisions(self.project, records)
            self._persist_peers(records)
            for slot, _, phase, pose in _slots(self.project):
                if slot in changed:
                    self.baseline[(slot[0], id(phase), slot[2])] = _payload(pose)

    def start(self):
        def run():
            while not self.stop_event.wait(.5):
                try:
                    self.poll()
                except Exception as exc:
                    traceback.print_exc()
                    if self.app:
                        self.app._set_status("共享模板同步失败：" + str(exc), error=True)
                    self.stop_event.wait(2)
        threading.Thread(target=run, name="shared-binding-sync", daemon=True).start()


@contextmanager
def project_save_context(project):
    instance = _instances.get(id(project))
    if instance is None:
        yield
    else:
        with instance.save_context():
            yield


@contextmanager
def project_export_context(project):
    instance = _instances.get(id(project))
    if instance is None:
        yield
    else:
        app_lock = instance.app.lock if instance.app else threading.RLock()
        with app_lock, shared_library_lock(instance.path):
            instance.poll()
            yield


def publish_explicit_binding(project):
    instance = _instances.get(id(project))
    if instance:
        instance.publish_explicit()


def serialized_shared_edit(function):
    @wraps(function)
    def wrapped(project, *args, **kwargs):
        from scripts.g1_interactive_ik_project import GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH
        with shared_library_lock(kwargs.get("path", GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH)):
            return function(project, *args, **kwargs)
    return wrapped


def attach_shared_binding_sync(app):
    previous = getattr(app, "shared_binding_sync", None)
    if previous:
        previous.close()
    configured = os.environ.get("G1_SHARED_BINDING_PROJECTS_JSON")
    if configured:
        paths = json.loads(configured)
    else:
        from scripts.g1_interactive_ik_project import REPO_ROOT
        paths = [p for p in (REPO_ROOT / "data/g1_interactive_ik_projects").rglob("*.json")
                 if "shared" not in p.parts and "outputs" not in p.parts]
        paths += list(Path(app.project["project_path"]).parent.glob("*.json"))
    from scripts.g1_shared_interaction_sync import SharedInteractionSync
    library = os.environ.get("G1_SHARED_INTERACTION_LIBRARY_PATH")
    app.shared_binding_sync = SharedInteractionSync(
        app.project, paths, library_path=Path(library) if library else None, app=app
    )
    app.shared_binding_sync.poll()
    app.shared_binding_sync.start()
