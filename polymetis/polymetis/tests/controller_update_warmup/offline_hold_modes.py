"""Fake robot on an isolated loopback port. Only GetMetadata touches live server."""
import concurrent.futures
import sys
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import grpc
from polymetis_pb2 import Empty, RobotState, ControllerChunk
from polymetis_pb2_grpc import PolymetisControllerServerStub

out=Path(__file__).resolve().parent
live=PolymetisControllerServerStub(grpc.insecure_channel('127.0.0.1:50051'))
metadata=live.GetRobotClientMetadata(Empty(),timeout=2) # read only
env=os.environ.copy();env.update(MOZI_FAULT_WINDOW_DIR=str(out/('poller-trace-'+str(os.getpid()))),MOZI_FAULT_TRIGGER_NAME='mozi_hold_mode_bench_5f17dc46')
log=(out/'offline-rpc-server.log').open('w')
process=subprocess.Popen(['taskset','-c','4',str(out/sys.argv[1]),'-s','127.0.0.1','-p','50151'],env=env,stdout=log,stderr=log)
stop=threading.Event();cycles=[];errors=[];seen=set();peak=[0]
try:
 channel=grpc.insecure_channel('127.0.0.1:50151');grpc.channel_ready_future(channel).result(timeout=10)
 stub=PolymetisControllerServerStub(channel);stub.InitRobotClient(metadata,timeout=10)
 q=list(map(float,(out/'q.txt').read_text().split()))
 def pump():
  os.sched_setaffinity(0,{6});next_tick=time.monotonic()
  try:
   while not stop.is_set():
    now=time.time_ns();s=RobotState(joint_positions=q,joint_velocities=[0.]*7,motor_torques_measured=[0.]*7,motor_torques_external=[0.]*7)
    s.timestamp.seconds=now//10**9;s.timestamp.nanos=now%10**9
    a=time.time_ns();stub.ControlUpdate(s,timeout=2);b=time.time_ns();cycles.append(dict(start_ns=a,end_ns=b,latency_us=(b-a)/1000))
    next_tick+=.001;stop.wait(max(0,next_tick-time.monotonic()))
  except Exception as e:errors.append(str(e));stop.set()
 def monitor():
  os.sched_setaffinity(0,{7});deadline=time.monotonic()+20
  while not stop.is_set() and time.monotonic()<deadline:
   current=[]
   for t in Path('/proc').joinpath(str(process.pid),'task').glob('*'):
    try:
     if t.joinpath('comm').read_text().strip()=='grpcpp_sync_ser':current.append(int(t.name))
    except FileNotFoundError:pass
   seen.update(current);peak[0]=max(peak[0],len(current));stop.wait(.002)
 def feedback():
  os.sched_setaffinity(0,{5})
  while not stop.wait(.02):
   try:stub.GetRobotState(Empty(),timeout=2)
   except Exception as e:errors.append(str(e));stop.set()
 workers=[threading.Thread(target=f) for f in [pump,monitor,feedback]]
 for worker in workers:worker.start()
 def chunks(path):
  data=path.read_bytes()
  return (ControllerChunk(torchscript_binary_chunk=data[i:i+1024]) for i in range(0,len(data),1024))
 stub.SetController(chunks(out/'policy.pt'),timeout=10)
 calls=[]
 for i in range(120):
  a=time.time_ns();stub.UpdateController(chunks(out/('params-'+str(min(i//24,4))+'.pt')),timeout=2);b=time.time_ns();calls.append(dict(i=i,start_ns=a,end_ns=b,latency_us=(b-a)/1000))
  stop.wait(.02)
 stop.set()
 for worker in workers:worker.join(timeout=3)
 result=dict(isolated=True,hardware_commands=0,cycles=cycles,updates=calls,errors=errors,server_pid=process.pid)
 result.update(unique_sync_threads=len(seen),peak_sync_threads=peak[0]);(out/(sys.argv[2]+'.json')).write_text(json.dumps(result));v=sorted(x['latency_us'] for x in cycles);print(json.dumps({'binary':sys.argv[1],'unique_sync_threads':len(seen),'peak_sync_threads':peak[0],'cycles':len(v),'max_rpc_us':max(v),'p99_rpc_us':v[int(.99*(len(v)-1))],'over1ms':sum(x>1000 for x in v),'errors':errors,'hardware_commands':0}))
finally:
 stop.set();process.terminate();process.wait(timeout=5);log.close()
