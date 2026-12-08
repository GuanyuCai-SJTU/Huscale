"""FP64 CUDA forward kinematics for the dense IK Jacobian.

The static robot tree and output buffers live on one GPU across requests.
One CUDA thread evaluates one whole robot pose. This supports independent
finite-difference samples. The optimizer and physics gates stay on the CPU.
"""
import mujoco
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation


@wp.kernel(enable_backward=False)
def _forward(
    xyz: wp.array(dtype=wp.vec3d), quat: wp.array(dtype=wp.quatd),
    dof: wp.array2d(dtype=wp.float64),
    parent: wp.array(dtype=wp.int32), body_pos: wp.array(dtype=wp.vec3d),
    body_quat: wp.array(dtype=wp.quatd), joint: wp.array(dtype=wp.int32),
    anchor: wp.array(dtype=wp.vec3d), axis: wp.array(dtype=wp.vec3d),
    ref: wp.array(dtype=wp.float64), frame_body: wp.array(dtype=wp.int32),
    frame_pos: wp.array(dtype=wp.vec3d), frame_quat: wp.array(dtype=wp.quatd),
    positions: wp.array2d(dtype=wp.vec3d), rotations: wp.array2d(dtype=wp.quatd),
    out_pos: wp.array2d(dtype=wp.vec3d), out_quat: wp.array2d(dtype=wp.quatd),
):
    sample = wp.tid()
    positions[sample, 0] = xyz[sample]
    rotations[sample, 0] = quat[sample]
    for b in range(1, parent.shape[0]):
        p = parent[b]
        r = rotations[sample, p] * body_quat[b]
        x = positions[sample, p] + wp.quat_rotate(rotations[sample, p], body_pos[b])
        if joint[b] >= 0:
            angle = dof[sample, joint[b]] - ref[b]
            rotated = r * wp.quat_from_axis_angle(axis[b], angle)
            x = x + wp.quat_rotate(r, anchor[b]) - wp.quat_rotate(rotated, anchor[b])
            r = rotated
        positions[sample, b] = x
        rotations[sample, b] = r
    for f in range(frame_body.shape[0]):
        b = frame_body[f]
        r = rotations[sample, b]
        out_pos[sample, f] = positions[sample, b] + wp.quat_rotate(r, frame_pos[f])
        out_quat[sample, f] = r * frame_quat[f]


class BatchedRobotFK:
    """Fixed-size reusable CUDA workspace. Reject unsupported MJCF topology."""

    def __init__(self, model, bindings, dof_names, *, batch_size, device="cuda:0"):
        if batch_size < 1 or not bindings:
            raise ValueError("Positive batch size and at least one binding required")
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("Batched FK requires a CUDA device")
        self.batch_size = batch_size
        self.dof_count = len(dof_names)
        dof_index = {name: i for i, name in enumerate(dof_names)}
        if len(dof_index) != len(dof_names):
            raise ValueError("Duplicate controlled joint names")
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in dof_names]
        if not joint_ids or min(joint_ids) < 0:
            raise ValueError("Missing controlled robot joints")
        root = int(model.jnt_bodyid[joint_ids[0]])
        while root and not any(int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
                               for j in range(int(model.body_jntadr[root]),
                                              int(model.body_jntadr[root] + model.body_jntnum[root]))):
            root = int(model.body_parentid[root])
        if not root or int(model.body_jntnum[root]) != 1:
            raise ValueError("Expected one robot free root")
        bodies = [root]
        for b in range(root + 1, model.nbody):
            if int(model.body_parentid[b]) in bodies:
                bodies.append(b)
        index = {b: i for i, b in enumerate(bodies)}
        if any(int(model.jnt_bodyid[j]) not in index for j in joint_ids):
            raise ValueError("Controlled joints must share one robot free root")
        parents, joints, refs, axes, anchors = [-1], [-1], [0.], [[0., 0., 1.]], [[0., 0., 0.]]
        for b in bodies[1:]:
            parents.append(index[int(model.body_parentid[b])])
            count, j = int(model.body_jntnum[b]), int(model.body_jntadr[b])
            if count > 1 or (count and int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE)):
                raise ValueError("Only fixed / single-hinge robot bodies supported")
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) if count else None
            joints.append(dof_index.get(name, -1))
            # Uncontrolled finger hinges stay at qpos0, hence zero ref-relative angle.
            refs.append(float(model.qpos0[int(model.jnt_qposadr[j])]) if count else 0.)
            axes.append(model.jnt_axis[j].copy() if count else [0., 0., 1.])
            anchors.append(model.jnt_pos[j].copy() if count else [0., 0., 0.])
        frame_bodies, frame_positions, frame_quats = [], [], []
        for binding in bindings:
            kind = binding['kind']
            name = binding.get('name', f"geom_id:{binding.get('id')}")
            if kind == 'body':
                b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                pos, quat = np.zeros(3), np.array([1., 0., 0., 0.])
            elif kind == 'site':
                f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
                if f < 0:
                    raise ValueError(f"Missing site {name}")
                b, pos, quat = int(model.site_bodyid[f]), model.site_pos[f], model.site_quat[f]
            elif kind == 'mesh_geom':
                matches = [g for g in range(model.ngeom)
                           if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)
                           and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])) == name]
                if not matches:
                    raise ValueError(f"Missing mesh geom {name}")
                f = matches[0]
                b, pos, quat = int(model.geom_bodyid[f]), model.geom_pos[f], model.geom_quat[f]
            elif kind == 'geom_id':
                # Internal stable-IK use needs every collision geom under both
                # feet, including unnamed primitive geoms.  IDs are immutable
                # for one compiled MjModel and avoid inventing public names.
                f = int(binding['id'])
                if f < 0 or f >= int(model.ngeom):
                    raise ValueError(f"Invalid geom id {f}")
                b, pos, quat = int(model.geom_bodyid[f]), model.geom_pos[f], model.geom_quat[f]
            else:
                raise ValueError(f"Unsupported binding {kind}")
            if b not in index:
                raise ValueError(f"Frame {name} is not on the controlled robot")
            frame_bodies.append(index[b])
            frame_positions.append(pos + Rotation.from_quat(np.roll(quat, -1)).apply(binding.get('local_position', [0., 0., 0.])))
            frame_quats.append(np.roll(quat, -1))

        def array(value, dtype):
            return wp.array(np.asarray(value), dtype=dtype, device=self.device)
        self.static = [array(parents, wp.int32), array(model.body_pos[bodies], wp.vec3d),
                       array(model.body_quat[bodies][:, [1, 2, 3, 0]], wp.quatd),
                       array(joints, wp.int32), array(anchors, wp.vec3d), array(axes, wp.vec3d),
                       array(refs, wp.float64), array(frame_bodies, wp.int32),
                       array(frame_positions, wp.vec3d), array(frame_quats, wp.quatd)]
        self.inputs = [wp.zeros(batch_size, dtype=wp.vec3d, device=self.device),
                       wp.zeros(batch_size, dtype=wp.quatd, device=self.device),
                       wp.zeros((batch_size, len(dof_names)), dtype=wp.float64, device=self.device)]
        self.workspace = [wp.empty((batch_size, len(bodies)), dtype=t, device=self.device)
                          for t in (wp.vec3d, wp.quatd)]
        self.outputs = [wp.empty((batch_size, len(bindings)), dtype=t, device=self.device)
                        for t in (wp.vec3d, wp.quatd)]

    def upload(self, xyz, quaternion_wxyz, dof):
        arrays = [np.asarray(a, dtype=np.float64) for a in (xyz, quaternion_wxyz, dof)]
        expected = [(self.batch_size, 3), (self.batch_size, 4), (self.batch_size, self.dof_count)]
        if any(a.shape != shape or not np.isfinite(a).all() for a, shape in zip(arrays, expected)):
            raise ValueError("Non-finite or incorrectly shaped FK input")
        norm = np.linalg.norm(arrays[1], axis=1, keepdims=True)
        if (norm < 1e-12).any():
            raise ValueError("Zero root quaternion")
        arrays[1] = (arrays[1] / norm)[:, [1, 2, 3, 0]]
        for target, value in zip(self.inputs, arrays):
            target.assign(np.ascontiguousarray(value))

    def launch(self):
        wp.launch(_forward, dim=self.batch_size, inputs=[*self.inputs, *self.static,
                  *self.workspace, *self.outputs], device=self.device)

    def download(self):
        return self.outputs[0].numpy(), self.outputs[1].numpy()[:, :, [3, 0, 1, 2]]
