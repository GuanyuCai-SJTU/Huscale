"""Automatic torso pitch for SONIC navigation, plus orientation utilities."""
from functools import lru_cache
import math
import os
import numpy as np
from scipy.spatial.transform import Rotation

TORSO_PITCH_RAD = math.radians(float(os.environ.get('G1_REFERENCE_TORSO_PITCH_DEG','8.0')))
if not 0<=TORSO_PITCH_RAD<=math.radians(9):raise ValueError('Reference torso pitch must be in [0,9] degrees')


def torso_pitch(matrix):
    r = np.asarray(matrix)
    return np.arctan2(-r[..., 2, 0], np.hypot(r[..., 0, 0], r[..., 1, 0]))


def pitch_only_error(target, quaternion_wxyz, roll_target=None, roll_limit_rad=None):
    q = np.asarray(quaternion_wxyz)
    r = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
    error = float(target) - torso_pitch(r)
    result = np.zeros((len(r), 3)); result[:, 1] = error
    if roll_target is not None:
        result[:, 0] = float(roll_target)-np.arctan2(r[:,2,1], r[:,2,2])
    elif roll_limit_rad is not None:
        limit=float(roll_limit_rad)
        if not 0<limit<math.pi/2:raise ValueError('Torso roll limit must be between zero and pi/2')
        roll=np.arctan2(r[:,2,1],r[:,2,2])
        result[:,0]=np.clip(roll,-limit,limit)-roll
    return result[0] if q.ndim == 1 else result


@lru_cache(maxsize=8)
def _model(path):
    import mujoco
    return mujoco.MjModel.from_xml_path(str(path))


def upright_waist_trajectory(root_quat_xyzw, joints, names, mjcf_path, *, preserve_first=True):
    """Generate waist pitch from reference-only FK, leaving root and legs intact."""
    import mujoco
    model = _model(str(mjcf_path)); data = mujoco.MjData(model)
    names = list(names); q = np.asarray(joints).copy(); before = q.copy()
    index = names.index('waist_pitch_joint')
    ids = {n:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']}
    body = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'torso_link')
    assert body >= 0 and min(ids.values()) >= 0
    root = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    adr = int(model.jnt_qposadr[root]); waist_adr=int(model.jnt_qposadr[ids['waist_pitch_joint']])
    lo,hi=model.jnt_range[ids['waist_pitch_joint']]
    initial_pitch=[]; final_pitch=[]
    for frame,quat in enumerate(root_quat_xyzw):
        data.qpos[:]=model.qpos0;data.qpos[adr+3:adr+7]=np.asarray(quat)[[3,0,1,2]]
        for name,jid in ids.items():data.qpos[model.jnt_qposadr[jid]]=q[frame,names.index(name)]
        mujoco.mj_kinematics(model,data);initial_pitch.append(float(torso_pitch(data.xmat[body].reshape(3,3))))
        for _ in range(3):
            value=float(data.qpos[waist_adr]);p=float(torso_pitch(data.xmat[body].reshape(3,3)))
            data.qpos[waist_adr]=value+1e-4;mujoco.mj_kinematics(model,data)
            derivative=(float(torso_pitch(data.xmat[body].reshape(3,3)))-p)/1e-4
            if abs(derivative)<.1:raise ValueError('Degenerate torso pitch FK')
            data.qpos[waist_adr]=np.clip(value+(TORSO_PITCH_RAD-p)/derivative,lo,hi);mujoco.mj_kinematics(model,data)
        q[frame,index]=data.qpos[waist_adr]
    if preserve_first and len(q)>1:
        u=np.clip(np.arange(len(q))/25.,0,1);blend=u**3*(10-15*u+6*u*u)
        q[:,index]+=(before[0,index]-q[0,index])*(1-blend)
        q[0]=before[0]
    return q,{'target_torso_pitch_deg':math.degrees(TORSO_PITCH_RAD),'reference_only':True,'root_and_legs_unchanged':True,'max_waist_change_deg':float(np.degrees(np.max(np.abs(q[:,index]-before[:,index])))),'maximum_initial_backward_pitch_deg':float(np.degrees(min(initial_pitch))),'first_frame_preserved':bool(preserve_first)}


def upright_motion_file(path, motion_mjcf_path):
    import joblib
    from scripts.append_grasp_ik_motion_segment import _build_pose_aa_from_root_and_dof
    bundle=joblib.load(path);m=bundle['constrained_motion']
    from scripts.g1_motion_layout import POLICY_DOF_NAMES
    q,report=upright_waist_trajectory(m['root_rot'],m['dof'],m.get('dof_names',POLICY_DOF_NAMES),motion_mjcf_path)
    m['dof']=q;m['pose_aa']=_build_pose_aa_from_root_and_dof(root_rot_xyzw=m['root_rot'],dof=q,mjcf_path=motion_mjcf_path).astype(np.asarray(m['pose_aa']).dtype)
    m['upright_torso_reference']=report;joblib.dump(bundle,path)
    return report

