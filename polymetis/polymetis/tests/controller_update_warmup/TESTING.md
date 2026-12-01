# Controller update warmup regression

The native server serializes `UpdateController` and each 1 kHz forward tick with
the same mutex. TorchScript profiles/compiles the first two `update()` calls;
warming only `forward()` left a 2.15–2.19 ms second update on the right MoZI host.

The fix exercises `update()` with copies of the policy's own registered values
before activation, then restores the complete pre-warmup module state. It does
not change torque limits, gains, targets, native protection, or the 0.99 task
communication guard.

Run these tests offline with the same Polymetis environment and shared-library
paths as the backend. No test sends a robot command.

1. Run `stateful_fixture.py` to export the synthetic policy and parameters.
2. Compile `test_warmup.cpp` with C++17, `_GLIBCXX_USE_CXX11_ABI=0`, the
   `torch_isolation/include` directory and `-ltorch_server_ops`.
3. Run the resulting executable in the fixture directory. It verifies that
   construction preserves the initial target, forward/update counters and
   termination flag, and that a subsequent update is actually applied.

For host-specific latency comparison, `fixture.py` exports the current
HybridJointImpedanceControl using read-only server metadata and feedback.
`bench.cpp` links the native torch_server_ops and torchscript_pinocchio libraries
and measures parameter loading, the update under the server mutex, and the next
forward independently. Run it against old and new libraries in separate
processes. Latencies are measurements, not a hard-real-time guarantee.

2026-11-25 MoZI1 right offline result: three cold processes per library;
old second update 2151–2187 us, new first/second update 11–17 us. Stateful
regression passed. Hardware acceptance must be reported separately.

## Remaining online latency and passive trace

The first guarded zero-displacement hardware stream after the warmup patch still
hit a 2.236 ms ControlUpdate RPC and 0.98 communication rate before first target
acknowledgement. The patch removes one measured cold path; it is not full FCI
acceptance. No communication or torque threshold was relaxed.

First-parameter trace kinds: 10 RPC handler entered after priority change;
11 binary stream received; 12 parameter container loaded; 13 controller mutex
acquired. Existing kind 2 is parameter application and kind 3 first forward.
All timestamps use the existing bounded queue/background writer.

concurrent_bench.cpp tests concurrent direct forward/load/update. offline_rpc.py
starts a fake robot on isolated loopback port 50151 and sends no hardware commands;
it reads only live metadata on 50051. Its diagnostic trigger name is isolated.
Do not treat non-realtime synthetic latency as hardware acceptance.

Build note: the host's original CMake cache has an obsolete generated protobuf
header. Rebuilding the server must regenerate both C++ and gRPC files from the
current protos/polymetis.proto and consistently recompile server, run_server and
both protobuf translation units; do not mix the stale cached object files.


## Log export priority (2026-11-25)

A live zero-target stream passed 6,299 cycles at success_rate=1.0 and
ControlUpdate RPC max 0.408 ms. Exporting those historical cycles then coincided
with a 37-cycle communication reflex: GetRobotStateLog inherited FIFO 80 on CPU0,
the same priority as ControlUpdate. The export now temporarily uses the existing
RT_LOW_PRIO=40 and restores the worker priority with RAII, including cancellation.
No control/force limits or control gains change.

Stage offline_log_export.py next to the existing q.txt, run_server.logprio and
shared libraries in the isolated fixture directory. The script only reads live
metadata; all ControlUpdate and log RPCs target the synthetic server at 50151.
Functional test exported 6,299 rows, cancelled a second stream and successfully
read state afterwards. This non-RT synthetic check is not hardware acceptance.
Hardware acceptance must separately verify target streaming AND historical-log
export during a guarded stationary hold. Keep the native fault-window evidence.

## Slow control handler timing (2026-11-25)

A live 2 mm upward retest after 91 successful zero-target updates failed at revision 92: one native RPC took 2.004337 ms, with success rate 0.98. The parameter was applied before the delayed first forward; current evidence does not distinguish state parsing, mutex wait, inference or scheduling.

Policy trace kind 20 now records monotonic entry/state-ready/locked/forwarded/completed times only for handlers exceeding 500 us. This is a diagnostic recording threshold, not a safety threshold. All parameter updates emit phases 10--13; every record includes pthread identity. The bounded queue performs file I/O only in the existing background thread.

`trace_fields.cpp` accepts an output directory, emits a phase and a synthetic timing record, and verifies queue acceptance; inspect the flushed JSON for the supplied timestamps, nonzero thread identity and zero dropped records. Build with C++17, pthread and the include directory. This check passed, and isolated synthetic log export/cancel/followup passed (6299 rows, no errors, no hardware commands). Twelve fresh-thread inference entries were below 154 us; this offline test did not reproduce the live delay. Hardware acceptance remains pending.

## Termination cold path, 2026-12-01
The first two calls to is_terminated() were not warmed before ControlUpdate activation. A guarded hold test recorded first two native RPCs of 743.575 and 1087.599 us and FCI dropping to 0.98. Handlers spent about 322/355 us after forward. Three isolated C++ runs with the actual TrackingHybrid policy measured 309.477–322.209 us for first termination calls, then about 1.5 us. Warming is_terminated along with update/forward reduced those calls to 1.301–1.733 us. No warmup outputs reach the robot; restore the full module backup. The stateful fixture checks termination counters as well as target/update/forward state restoration. This addresses measured startup overhead, not every network/scheduling fault. Native hardware acceptance remains separate; FCI and freshness guards are unchanged.

## Controller mutex priority inheritance, 2026-12-01
A live alignment run stopped at FCI 0.97. The fifth plan's parameter revision 510 held the controller mutex for 2071 us; ControlUpdate waited 1943 us and native RPC took 2398 us. The active policy was already warm. UpdateController runs FIFO40, control workers FIFO80, on the same CPU0; std::mutex did not inherit priority. This establishes the blocking boundary, not whether the original 2071 us consisted of CPU work or preemption.

The controller mutex now uses PTHREAD_PRIO_INHERIT. Its constructor fails if the required protocol cannot be installed. Targets, gains, torque/FCI/freshness guards and cancellation behavior are unchanged. New policy trace kind21 logs locked/completed monotonic timestamps and thread CPU timestamps for each update; non-CPU elapsed time can now be distinguished from computation. It uses the existing bounded asynchronous queue.

Compile test_priority_inheritance.cpp with C++17, pthreads, and the include directory, then run on an unused CPU4 with FIFO permission. It creates only synthetic threads, no robot connection. Three trials: ordinary lock 8112-8148 us, inheritance lock 104.7-107.2 us. Also run an isolated fake-robot server on loopback50151 with TrackingHybrid policy and streamed/held/native-held mode changes; 120 parameter updates completed and emitted 120 kind21 records with zero drops. This is functional and scheduling regression coverage, not a guarantee of permanent hardware latency.
