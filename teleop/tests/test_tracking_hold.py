"""Offline holding lifecycle regression: TorchScript and fake feedback, no FCI."""
import copy
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_tracking_native import Model, BASELINE
from teleop.tracking_policy import TrackingHybridJointImpedanceControl
from teleop import tracking_hold as h
from teleop import tracking_impedance as ti


def policy():
    p = TrackingHybridJointImpedanceControl(
        torch.zeros(7), robot_model=Model(), integral_time_s=.3, integral_leak_s=5.,
        integral_limit_Nm=torch.ones(7), **{k:torch.tensor(v) for k,v in BASELINE.items()})
    return torch.jit.script(p)


@torch.no_grad()
def seeded():
    p = policy()
    s = dict(joint_positions=torch.zeros(7), joint_velocities=torch.zeros(7))
    p.update(dict(joint_pos_desired=torch.full((7,),.0003), target_sequence=torch.ones(1)))
    for _ in range(500):
        p(s)
    assert float(torch.linalg.vector_norm(p.integral_state)) > 0
    return p,s


@torch.no_grad()
def test_original_stream_watchdog_still_fades():
    p,s=seeded()
    for _ in range(500):p(s)
    before=p.integral_state.clone()
    for _ in range(1000):p(s)
    assert float(torch.linalg.vector_norm(p.integral_state)) < float(torch.linalg.vector_norm(before))*.01


@torch.no_grad()
def test_owned_hold_and_native_handoff_have_no_target_or_torque_step():
    p,s=seeded();p.update({'hold_mode':torch.ones(1)})
    first=p(s)['joint_torques'].clone();z=p.integral_state.clone();target=p.joint_pos_desired.clone()
    for _ in range(2500):last=p(s)['joint_torques'].clone()
    assert torch.equal(z,p.integral_state) and torch.equal(first,last)
    p.update({'hold_mode':torch.tensor([2.])})
    for _ in range(2500):last=p(s)['joint_torques'].clone()
    assert torch.equal(first,last) and torch.equal(target,p.joint_pos_desired)
    assert torch.equal(z,p.integral_state)


@torch.no_grad()
def test_new_native_target_fades_old_bias_without_integrating():
    p,s=seeded();p.update({'hold_mode':torch.tensor([2.])});p(s)
    before=p.integral_state.clone()
    p.update({'joint_pos_desired':torch.full((7,),.0005)})
    for _ in range(1000):p(s)
    assert int(p.hold_mode[0])==3
    assert float(torch.linalg.vector_norm(p.integral_state)) < float(torch.linalg.vector_norm(before))*.01


@torch.no_grad()
def test_new_owned_target_explicitly_resumes_tracking():
    p,s=seeded();p.update({'hold_mode':torch.ones(1)});p(s)
    before=p.integral_state.clone()
    p.update(dict(hold_mode=torch.zeros(1),joint_pos_desired=torch.full((7,),.0005),target_sequence=torch.tensor([2.])))
    p(s)
    assert p.idle_ticks==0 and not torch.equal(before,p.integral_state)


@pytest.fixture
def robot(monkeypatch):
    target=dict(q_ref=[0.]*7,eef_reference=[0.,0.,0.,0.,0.,0.,1.],acknowledged_ns=time.time_ns(),target_sequence=7)
    applied=dict(policy_episode=42,integral={'time_s':.3,'leak_s':5.,'limit_Nm':[1.]*7},gains=BASELINE,
                 reference={'accepted':7,'online_hz':15})
    raw=dict(state_timestamp_ns=time.time_ns(),native_state_valid=True,control_command_success_rate=1.,
             joint_velocities=[0.]*7,ee_pos_quat=target['eef_reference'])
    updates=[]
    interface=SimpleNamespace(_teleop_accepted_joint_goal=[0.]*7,_teleop_goal_episode=42,
        grpc_connection=SimpleNamespace(GetEpisodeInterval=lambda *a,**k:SimpleNamespace(start=42,end=-1)),
        update_current_policy=lambda p:updates.append(p) or len(updates))
    r=SimpleNamespace(robot=interface,control_mode='ee',_tracking_impedance_applied=applied,
        _tracking_last_target=target,_tracking_online_hz=15,_online_references=[],
        get_feedback_observations=lambda **kw:raw,_tracking_native=None)
    monkeypatch.setattr(ti,'snapshot',lambda r:{'applied':copy.deepcopy(applied)})
    return r,raw,updates


def test_freeze_handoff_and_adopt_preserve_accepted_target(robot):
    r,raw,updates=robot
    result=h.freeze(r,.001,.01)
    assert result['phase']=='owned_stationary'
    h.handoff(r)
    assert r._tracking_owned_hold is None and r._tracking_native_hold['phase']=='native_stationary'
    r._tracking_online_hz=15
    previous=r._tracking_native_hold['tracking_record']
    h.adopt(r,BASELINE,previous['integral'],None)
    assert r._tracking_native_hold is None
    assert [float(p['hold_mode'][0]) for p in updates]==[1.,2.,1.]
    assert all(set(p)=={'hold_mode'} for p in updates)
    assert r.robot._teleop_accepted_joint_goal==[0.]*7


@pytest.mark.parametrize('bad', ['old_feedback','moving','bad_fci','far','wrong_episode','pending','old_target','safety_hold'])
def test_freeze_rejects_invalid_endpoint_without_policy_update(robot,bad):
    r,raw,updates=robot
    if bad=='old_feedback':raw['state_timestamp_ns']-=1_000_000_000
    elif bad=='moving':raw['joint_velocities']=[.1]*7
    elif bad=='bad_fci':raw['control_command_success_rate']=.98
    elif bad=='far':raw['ee_pos_quat']=[.01,0.,0.,0.,0.,0.,1.]
    elif bad=='wrong_episode':r.robot.grpc_connection.GetEpisodeInterval=lambda *a,**k:SimpleNamespace(start=43,end=-1)
    elif bad=='pending':r._online_references=[1]
    elif bad=='old_target':r._tracking_last_target['acknowledged_ns']-=1_000_000_000
    elif bad=='safety_hold':r._tracking_had_hold=True
    with pytest.raises(RuntimeError):h.freeze(r,.001,.01)
    assert not updates


def test_unprepared_handoff_and_changed_target_rejected(robot):
    r,raw,updates=robot
    with pytest.raises(RuntimeError):h.handoff(r)
    h.freeze(r,.001,.01);r.robot._teleop_accepted_joint_goal=[.001]*7
    with pytest.raises(RuntimeError):h.handoff(r)
    assert len(updates)==1


def test_fault_clear_does_not_preserve_native_hold(robot):
    r,raw,updates=robot;h.freeze(r,.001,.01);h.handoff(r)
    ti.clear(r)
    assert r._tracking_owned_hold is None and r._tracking_native_hold is None


def test_native_hold_cannot_be_adopted_after_another_consumer_changed_target(robot):
    r,raw,updates=robot;h.freeze(r,.001,.01);h.handoff(r)
    r.robot._teleop_accepted_joint_goal=[.001]*7
    assert h.native_hold(r) is None and r._tracking_native_hold is None


def test_native_release_protocol_is_idempotent_only_for_completed_owner(monkeypatch):
    import pickle
    import socket
    import threading
    import zmq
    from teleop.zmq_core.robot_node import ZMQServerRobot
    from unittest.mock import Mock
    monkeypatch.setenv('MOZI_RPC_FEEDBACK','0')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    r=SimpleNamespace(get_control_mode=lambda:'ee',set_replay_mode=Mock(),_tracking_native=None)
    handoff=Mock(return_value={'phase':'native_stationary'})
    monkeypatch.setattr(h,'handoff',handoff)
    server=ZMQServerRobot(r,port,host='127.0.0.1')
    thread=threading.Thread(target=server.serve);thread.start()
    ctx=zmq.Context();client=ctx.socket(zmq.REQ);client.setsockopt(zmq.LINGER,0)
    client.connect('tcp://127.0.0.1:'+str(port))
    def call(method,token):
        client.send(pickle.dumps({'method':method,'args':{'replay_token':token}}))
        assert client.poll(2000), 'offline RPC timed out'
        return pickle.loads(client.recv())
    try:
        assert call('reserve_replay','owner-1')['ok']
        assert 'error' in call('release_tracking_hold','wrong-owner')
        assert call('release_tracking_hold','owner-1')['ok']
        assert call('release_replay','owner-1')['ok']
        assert call('release_replay','owner-1')['ok']
        handoff.assert_called_once();r.set_replay_mode.assert_not_called()
        assert 'error' in call('command_replay_joints','owner-1')
        assert call('reserve_replay','owner-2')['ok']
        assert 'error' in call('release_replay','owner-1')
        assert call('release_replay','owner-2')['ok']
        r.set_replay_mode.assert_called_once()
        assert 'error' in call('release_replay','owner-1')
    finally:
        server.stop()
        # Wake recv so shutdown does not require a fixed delay.
        client.send(pickle.dumps({'method':'get_replay_capabilities','args':{}}))
        if client.poll(2000):client.recv()
        thread.join(3);assert not thread.is_alive()
        client.close();ctx.term();server._socket.close(0);server._context.term()
