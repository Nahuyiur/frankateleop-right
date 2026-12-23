"""End-to-end parameter handoff test. Only a newly started synthetic server."""
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict

import grpc
import torch
import torchcontrol as toco
from polymetis.robot_interface import ParamDictContainer
from polymetis_pb2 import ControllerChunk, Empty, RobotClientMetadata, RobotState
from polymetis_pb2_grpc import PolymetisControllerServerStub


class CountingPolicy(toco.PolicyModule):
    def __init__(self):
        super().__init__()
        self.target = torch.nn.Parameter(torch.zeros(7))
        self.count = 0

    @torch.jit.export
    def reset(self) -> None:
        self.count = 0

    @torch.jit.export
    def update(self, values: Dict[str, torch.Tensor]) -> None:
        self.target.data.copy_(values["target"])
        self.count += 1

    def forward(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {"joint_torques": self.target + self.count * 100.0}


def encode(module):
    out = BytesIO()
    torch.jit.save(torch.jit.script(module), out)
    return out.getvalue()


def chunks(blob):
    yield ControllerChunk(torchscript_binary_chunk=blob)


def exercise(stub):
    policy = encode(CountingPolicy())
    params = encode(ParamDictContainer({"target": torch.ones(7) * 3.0}))
    invalid = encode(ParamDictContainer({"other": torch.ones(7)}))
    zeros = [0.0] * 7
    state = RobotState(joint_positions=zeros, joint_velocities=zeros,
                       motor_torques_measured=zeros, motor_torques_external=zeros)
    metadata = RobotClientMetadata(dof=7, default_controller=policy)
    stub.InitRobotClient(metadata, timeout=5)
    outputs = []

    def tick():
        state.timestamp.FromNanoseconds(time.time_ns())
        reply = stub.ControlUpdate(state, timeout=2)
        outputs.append(list(reply.joint_torques))
        return outputs[-1]

    def run_until_done(future):
        while not future.done():
            tick()
        return future.result()

    def reject(call, code):
        try:
            call()
        except grpc.RpcError as exc:
            assert exc.code() == code, exc
        else:
            raise AssertionError("unexpected success")

    tick()
    reject(lambda: stub.UpdateController(chunks(params), timeout=1),
           grpc.StatusCode.FAILED_PRECONDITION)
    run_until_done(stub.SetController.future(chunks(policy), timeout=3))
    # No tick can claim this request. A later tick must not execute it.
    reject(lambda: stub.UpdateController(chunks(params), timeout=0.08),
           grpc.StatusCode.DEADLINE_EXCEEDED)
    assert tick() == zeros
    for count in range(1, 6):
        start = len(outputs)
        reply = run_until_done(stub.UpdateController.future(chunks(params), timeout=2))
        goal = [100.0 * count + 3.0] * 7
        assert start <= reply.start < len(outputs)
        assert outputs[reply.start] == goal and outputs[reply.start - 1] != goal
        assert tick() == goal
    run_until_done(stub.TerminateController.future(Empty(), timeout=2))
    assert tick() == zeros
    run_until_done(stub.SetController.future(chunks(policy), timeout=3))
    assert tick() == zeros
    # A policy exception must not acknowledge a partially applied target.
    failed = stub.UpdateController.future(chunks(invalid), timeout=2)
    reject(lambda: run_until_done(failed), grpc.StatusCode.CANCELLED)
    reject(failed.result, grpc.StatusCode.CANCELLED)
    assert tick() == zeros
    run_until_done(stub.SetController.future(chunks(policy), timeout=3))
    run_until_done(stub.UpdateController.future(chunks(params), timeout=2))
    assert tick() == [103.0] * 7


if __name__ == "__main__":
    # A unique Unix socket ensures a port collision cannot reach a live arm.
    with tempfile.TemporaryDirectory() as tmp:
        address = "unix:" + str(Path(tmp) / "synthetic")
        server = subprocess.Popen([sys.argv[1], "-s", address, "-p", "0"],
                                  env=dict(os.environ, MOZI_NATIVE_FAULT_WINDOW="0"))
        try:
            with grpc.insecure_channel(address + ":0") as channel:
                grpc.channel_ready_future(channel).result(timeout=10)
                exercise(PolymetisControllerServerStub(channel))
        finally:
            server.terminate()
            server.wait(timeout=5)
    print("tick update RPC regression passed, hardware commands = 0")
