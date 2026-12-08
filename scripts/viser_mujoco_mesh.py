"""Build lightweight, body-local Viser meshes from a compiled MuJoCo model."""

from collections.abc import Iterable

import mujoco
import numpy as np
import trimesh


def _local_geom_mesh(model: mujoco.MjModel, geom_id: int) -> trimesh.Trimesh | None:
    kind = model.geom_type[geom_id]
    size = model.geom_size[geom_id]
    geom = mujoco.mjtGeom
    if kind == geom.mjGEOM_MESH:
        mesh_id = int(model.geom_dataid[geom_id])
        if mesh_id < 0:
            return None
        v0, nv = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
        f0, nf = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
        if nv == 0 or nf == 0:
            return None
        return trimesh.Trimesh(
            vertices=model.mesh_vert[v0:v0 + nv].copy(),
            faces=model.mesh_face[f0:f0 + nf].copy(),
            process=False,
        )
    if kind == geom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size)
    if kind in (geom.mjGEOM_SPHERE, geom.mjGEOM_ELLIPSOID):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.apply_scale(size if kind == geom.mjGEOM_ELLIPSOID else float(size[0]))
        return mesh
    if kind == geom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=float(size[0]), height=2 * float(size[1]), sections=24)
    if kind == geom.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(radius=float(size[0]), height=2 * float(size[1]), count=(12, 24))
    # The compact viewer already represents terrain and other unsupported
    # geometry with scene bounds, and does not draw a mesh for the floor.
    return None


def merge_body_geoms(model: mujoco.MjModel, geom_ids: Iterable[int]) -> trimesh.Trimesh | None:
    """Pack supported geoms of one body into a colored, body-local mesh."""
    meshes = []
    for geom_id in geom_ids:
        mesh = _local_geom_mesh(model, geom_id)
        if mesh is None:
            continue
        # MuJoCo stores compiled mesh vertices in the geom frame. The asset
        # compiler's centering transform is already composed into geom_quat/pos.
        rot = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, model.geom_quat[geom_id])
        pose = np.eye(4)
        pose[:3, :3] = rot.reshape(3, 3)
        pose[:3, 3] = model.geom_pos[geom_id]
        mesh.apply_transform(pose)
        rgba = model.geom_rgba[geom_id]
        material = int(model.geom_matid[geom_id])
        if material >= 0 and np.allclose(rgba, (0.5, 0.5, 0.5, 1.0)):
            rgba = model.mat_rgba[material]
        color = np.clip(np.rint(255 * rgba), 0, 255).astype(np.uint8)
        mesh.visual.vertex_colors = np.broadcast_to(color, (len(mesh.vertices), 4)).copy()
        meshes.append(mesh)
    if not meshes:
        return None
    return trimesh.util.concatenate(meshes)
