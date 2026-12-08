"""Opt-in collection-only sensor noise and speed-gated physical force pulses.

Never changes MuJoCo state, reference trajectories, task gates or actuator PD.
Sensor perturbations are applied only to copied tracker observations; authoritative
replay, reference anchors and camera extrinsics remain unchanged.
"""
from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT = dict(
    schema="tracker_collection_disturbance_v1", joint_position_std_rad=.010,
    joint_velocity_std_rad_s=.12, gyro_std_rad_s=.06, orientation_std_rad=.018,
    linear_velocity_std_m_s=.025, clip_std=3., observation_probability=1.,
    push_force_range_n=[12.,36.], push_interval_s=[2.,4.],
    push_duration_s=[.12,.28], reference_speed_deadband_m_s=.05,
    reference_speed_full_m_s=.40, yaw_lever_arm_m=.25,
)


def configuration():
    raw=os.environ.get("G1_COLLECTION_TRACKER_DISTURBANCE_JSON", "")
    if not raw:
        return None
    supplied=json.loads(raw)
    unknown=set(supplied)-set(DEFAULT)
    if unknown:
        raise ValueError(f"Unknown disturbance settings: {sorted(unknown)}")
    cfg={**DEFAULT,**supplied}
    if cfg['schema']!=DEFAULT['schema'] or cfg['observation_probability']!=1.:
        raise ValueError("Collection noise must remain enabled at every observation")
    for key in ('joint_position_std_rad','joint_velocity_std_rad_s','gyro_std_rad_s',
                'orientation_std_rad','linear_velocity_std_m_s','clip_std','yaw_lever_arm_m'):
        if not math.isfinite(cfg[key]) or cfg[key]<=0:
            raise ValueError(f"Invalid positive scale: {key}")
    for key in ('push_force_range_n','push_interval_s','push_duration_s'):
        lo,hi=cfg[key]
        if not 0<lo<=hi or not np.isfinite([lo,hi]).all():
            raise ValueError(f"Invalid interval: {key}")
    if not 0<cfg['reference_speed_deadband_m_s']<cfg['reference_speed_full_m_s']:
        raise ValueError('Static speed deadband must be positive and below full-speed scale')
    if cfg['push_force_range_n'][1]>60 or cfg['orientation_std_rad']>.06:
        raise ValueError('Above exploratory physical/sensor envelope; validate a separate profile')
    return cfg


def force_scale(speed, cfg):
    return float(np.clip((speed-cfg['reference_speed_deadband_m_s'])/
        (cfg['reference_speed_full_m_s']-cfg['reference_speed_deadband_m_s']),0.,1.))


class TrackerDisturbance:
    def __init__(self,cfg,seed,output=None):
        self.cfg=cfg
        self.rng=np.random.default_rng(np.random.SeedSequence([int(seed),20261020]))
        self.noise_time=None;self.noise_cache={}
        self.ref_sample=None;self.speed=0.
        self.next_push=float(self.rng.uniform(*cfg['push_interval_s']))
        self.pulse=None;self.last_force=np.zeros(6)
        self.peak=0.;self.static_peak=0.;self.total_peak=0.;self.push_pulses=0
        self.observation_ticks=0;self.noise_calls=0;self.static_noise_calls=0
        self.control_rows=0;self.static_push_violations=0
        self.output=Path(output) if output else None
        self.stream=None
        if self.output:
            self.output.mkdir(parents=True,exist_ok=True)
            self.atomic('tracker_disturbance_profile.json',dict(config=cfg,seed=int(seed),
                truth_mutation=False,anchor_noise=False,force_units='N',force_frame='world',
                noise_frame='IMU/body for orientation and gyro; joint radians',
                reference_speed='pelvis XY plus yaw_lever_arm*abs(yaw_rate), not measured speed'))
            self.stream=(self.output/'tracker_disturbance_trace.csv').open('w',buffering=1)
            self.stream.write('sim_time,reference_speed_m_s,force_peak_n,stationary_force_peak_n,noise_calls\n')
            atexit.register(self.close)

    def atomic(self,name,data):
        path=self.output/name;pending=path.with_suffix('.pending')
        pending.write_text(json.dumps(data,indent=2)+'\n');pending.replace(path)

    def update_reference(self,robot):
        if getattr(robot,'ref_root_pos',None) is None or getattr(robot,'ref_root_rot',None) is None:
            self.speed=0.;return
        t=float(robot.data.time)
        pos=np.asarray(robot.ref_root_pos.detach().cpu()).reshape(-1,3)[0,:2]
        q=np.asarray(robot.ref_root_rot.detach().cpu()).reshape(-1,4)[0]
        yaw=float(Rotation.from_quat(q).as_euler('xyz')[2])
        sample=(t,pos.copy(),yaw)
        if self.ref_sample is not None and t>self.ref_sample[0]+1e-9:
            dt=t-self.ref_sample[0]
            v=np.linalg.norm(pos-self.ref_sample[1])/dt
            omega=abs(math.atan2(math.sin(yaw-self.ref_sample[2]),math.cos(yaw-self.ref_sample[2])))/dt
            self.speed=float(math.hypot(v,self.cfg['yaw_lever_arm_m']*omega))
            self.ref_sample=sample
        elif self.ref_sample is None:
            self.ref_sample=sample

    def noise(self,key,value,t):
        key=key.removesuffix('_noise')
        if self.noise_time!=t:
            self.noise_time=t;self.noise_cache={};self.observation_ticks+=1
        if key in self.noise_cache:
            return value.new_tensor(self.noise_cache[key])
        stds={'dof_pos':self.cfg['joint_position_std_rad'],
            'dof_vel':self.cfg['joint_velocity_std_rad_s'],
            'base_ang_vel':self.cfg['gyro_std_rad_s'],
            'base_lin_vel':self.cfg['linear_velocity_std_m_s']}
        if key not in stds and key not in ('projected_gravity','base_quat'):
            return value
        x=value.detach().cpu().numpy().copy()
        if key in ('projected_gravity','base_quat'):
            if '__orientation' not in self.noise_cache:
                z=np.clip(self.rng.standard_normal(3),-self.cfg['clip_std'],self.cfg['clip_std'])
                self.noise_cache['__orientation']=z*self.cfg['orientation_std_rad']
            r=Rotation.from_rotvec(self.noise_cache['__orientation'])
            if key=='projected_gravity':x=r.inv().apply(x.reshape(-1,3)).reshape(x.shape)
            else:x=(Rotation.from_quat(x.reshape(-1,4))*r).as_quat().reshape(x.shape)
        else:
            x=x+stds[key]*np.clip(self.rng.standard_normal(x.shape),-self.cfg['clip_std'],self.cfg['clip_std'])
        self.noise_calls+=1
        self.static_noise_calls+=force_scale(self.speed,self.cfg)==0
        self.noise_cache[key]=x
        return value.new_tensor(x)

    def force(self,t,speed):
        scale=force_scale(speed,self.cfg)
        if scale==0:
            # Stop immediately, even in the middle of a pulse. Never defer a
            # waiting pulse to the first moving frame after a static hold.
            self.pulse=None
            self.next_push=max(self.next_push,t+.1)
            return np.zeros(6)
        if self.pulse is None and t>=self.next_push:
            duration=float(self.rng.uniform(*self.cfg['push_duration_s']))
            angle=float(self.rng.uniform(-math.pi,math.pi))
            magnitude=float(self.rng.uniform(*self.cfg['push_force_range_n']))
            self.pulse=(t,duration,magnitude,np.array([math.cos(angle),math.sin(angle)]))
            self.next_push=t+float(self.rng.uniform(*self.cfg['push_interval_s']))
            self.push_pulses+=1
        force=np.zeros(6)
        if self.pulse:
            start,duration,magnitude,direction=self.pulse
            phase=(t-start)/duration
            if phase>=1:self.pulse=None
            elif phase>=0:force[:2]=direction*magnitude*scale*math.sin(math.pi*phase)
        return force

    def before_physics(self,robot):
        self.last_force=self.force(float(robot.data.time),self.speed)
        magnitude=float(np.linalg.norm(self.last_force[:3]))
        self.peak=max(self.peak,magnitude);self.total_peak=max(self.total_peak,magnitude)
        if force_scale(self.speed,self.cfg)==0:
            self.static_peak=max(self.static_peak,magnitude)
            self.static_push_violations+=magnitude>1e-12
        robot.data.xfrc_applied[robot.model.body('pelvis').id]+=self.last_force

    def after_physics(self,robot):
        robot.data.xfrc_applied[robot.model.body('pelvis').id]-=self.last_force

    def finish_control(self,robot):
        self.control_rows+=1
        if self.stream:
            self.stream.write(f'{robot.data.time:.6f},{self.speed:.8f},{self.peak:.8f},{self.static_peak:.8f},{self.noise_calls}\n')
        self.peak=self.static_peak=0.
        if self.control_rows%100==0:self.save_summary()

    def save_summary(self):
        if self.output:
            self.atomic('tracker_disturbance_summary.json',dict(control_rows=self.control_rows,
                observation_ticks=self.observation_ticks,noise_calls=self.noise_calls,
                stationary_noise_calls=self.static_noise_calls,push_pulses=self.push_pulses,
                max_force_n=self.total_peak,stationary_force_violations=self.static_push_violations,
                last_reference_speed_m_s=self.speed))

    def close(self):
        self.save_summary()
        if self.stream and not self.stream.closed:self.stream.close()


def get_disturbance(robot):
    if not hasattr(robot,'_collection_disturbance'):
        cfg=configuration()
        robot._collection_disturbance=(TrackerDisturbance(cfg,
            int(os.environ.get('G1_SONIC_RANDOM_SEED','0')),
            os.environ.get('G1_INTERACTIVE_ROLLOUT_OUTPUT_DIR')) if cfg else None)
    return robot._collection_disturbance


def sensor_observation(robot,key,value):
    disturbance=get_disturbance(robot)
    if disturbance is None:return value
    disturbance.update_reference(robot)
    return disturbance.noise(key,value,float(robot.data.time))
