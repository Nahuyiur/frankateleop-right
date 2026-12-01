"""Explicit stationary holding and normal handoff; no motion target publishing.

Fault/lease-expiry release keeps the existing measured-pose/default-policy path.
Only a checked, acknowledged endpoint may retain bounded frozen compensation.
"""
import copy
import json
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def native_hold(robot):
    record = getattr(robot, '_tracking_native_hold', None)
    if record and (getattr(robot.robot, '_teleop_goal_episode', None) != record['policy_episode']
                   or not np.array_equal(np.asarray(robot.robot._teleop_accepted_joint_goal, dtype=np.float32),
                                         np.asarray(record['q_ref'], dtype=np.float32))):
        # A new native consumer has used this policy; its first new target makes
        # the RT policy fade the old frozen bias and behave as ordinary PD.
        robot._tracking_native_hold = None
        return None
    return record


def check(robot, record):
    from polymetis_pb2 import Empty
    episode = robot.robot.grpc_connection.GetEpisodeInterval(Empty(), timeout=.25)
    if episode.start != record['policy_episode'] or episode.end != -1:
        raise RuntimeError('Stationary holding policy changed')
    goal = np.asarray(robot.robot._teleop_accepted_joint_goal, dtype=np.float32)
    if not np.array_equal(goal, np.asarray(record['q_ref'], dtype=np.float32)):
        raise RuntimeError('Stationary holding target changed')
    raw = robot.get_feedback_observations(recording=True)
    age = (time.time_ns()-raw.get('state_timestamp_ns', 0))/1e9
    dq = np.asarray(raw.get('joint_velocities', []), dtype=float)
    pose = np.asarray(raw.get('ee_pos_quat', []), dtype=float)
    if (not raw.get('native_state_valid') or not -.02 <= age <= .15
            or raw.get('control_command_success_rate', 0) < .99
            or dq.shape != (7,) or pose.shape != (7,)
            or not np.isfinite(np.r_[dq, pose]).all() or np.max(np.abs(dq)) > .02):
        raise RuntimeError('Fresh stationary native feedback required for holding')
    target = np.asarray(record['eef_reference'])
    position = float(np.linalg.norm(pose[:3]-target[:3]))
    angle = float((Rotation.from_quat(target[3:]).inv()*Rotation.from_quat(pose[3:])).magnitude())
    if position > record['position_tolerance_m'] or angle > record['rotation_tolerance_rad']:
        raise RuntimeError('Stationary endpoint outside holding tolerance')
    return dict(source_ns=int(raw['state_timestamp_ns']), position_error_m=position,
                rotation_error_rad=angle, max_joint_velocity_rad_s=float(np.max(np.abs(dq))))


def freeze(robot, position_tolerance_m, rotation_tolerance_rad):
    from teleop.tracking_impedance import snapshot
    for value, limit in [(position_tolerance_m,.005),(rotation_tolerance_rad,.05)]:
        if type(value) not in (float,int) or not np.isfinite(value) or not 0 < value <= limit:
            raise ValueError('Invalid holding tolerance')
    applied = snapshot(robot)['applied']
    target = getattr(robot, '_tracking_last_target', None)
    if (not applied or not applied.get('integral') or not target
            or not getattr(robot, '_tracking_online_hz', None)
            or getattr(robot, '_tracking_had_hold', False)
            or getattr(robot, '_online_references', None)):
        raise RuntimeError('Acknowledged online endpoint required before holding')
    # Do not resurrect compensation after its original idle watchdog expired.
    if not 0 <= (time.time_ns()-target['acknowledged_ns'])/1e9 < .8:
        raise RuntimeError('Endpoint holding request arrived after its preparation window')
    record = dict(copy.deepcopy(target), policy_episode=applied['policy_episode'],
                  position_tolerance_m=float(position_tolerance_m),
                  rotation_tolerance_rad=float(rotation_tolerance_rad))
    record['measured'] = check(robot, record)
    index = robot.robot.update_current_policy({'hold_mode': torch.tensor([1.])})
    if index == -1:
        raise RuntimeError('Stationary holding update was not acknowledged')
    record.update(phase='owned_stationary', parameter_update_index=int(index), at_ns=time.time_ns())
    robot._tracking_owned_hold = record
    print(json.dumps(dict(event='tracking_hold_enter', **record)), flush=True)
    return copy.deepcopy(record)


def handoff(robot):
    from teleop.tracking_impedance import clear
    record = getattr(robot, '_tracking_owned_hold', None)
    if not record or robot.control_mode != 'ee':
        raise RuntimeError('No explicit stationary endpoint to hand off')
    measured = check(robot, record)
    index = robot.robot.update_current_policy({'hold_mode': torch.tensor([2.])})
    if index == -1:
        raise RuntimeError('Native holding handoff was not acknowledged')
    retained = copy.deepcopy(record)
    retained.update(phase='native_stationary', measured=measured, at_ns=time.time_ns(),
                    parameter_update_index=int(index),
                    tracking_record=copy.deepcopy(robot._tracking_impedance_applied))
    # Same policy, same target, same bounded frozen bias: no SetController gap or
    # measured-pose relatch. New ordinary targets trigger a 0.2s bias fade in RT.
    clear(robot)
    robot._tracking_native_hold = retained
    print(json.dumps(dict(event='tracking_hold_handoff', **{k:v for k,v in retained.items()
                                                           if k != 'tracking_record'})), flush=True)
    return copy.deepcopy({k:v for k,v in retained.items() if k != 'tracking_record'})


def adopt(robot, gains, integral, friction):
    retained = native_hold(robot)
    if not retained:
        return None
    check(robot, retained)
    previous = retained['tracking_record']
    if previous['gains'] != gains or previous.get('integral') != integral or friction is not None:
        raise RuntimeError('Native hold configuration differs; explicit controller transition required')
    index = robot.robot.update_current_policy({'hold_mode': torch.tensor([1.])})
    if index == -1:
        raise RuntimeError('Native holding adoption was not acknowledged')
    record = copy.deepcopy(previous)
    record.update(reference=dict(online_hz=robot._tracking_online_hz, accepted=0),
                  adopted_hold_ns=time.time_ns())
    robot._tracking_owned_hold = {k:v for k,v in retained.items() if k != 'tracking_record'}
    robot._tracking_native_hold = None
    return record
