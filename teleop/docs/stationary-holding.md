# Explicit stationary holding

`hold_tracking_target` requires the current replay owner, a fully acknowledged
online endpoint, no pending reference, matching live policy/accepted joint goal,
fresh valid native feedback, FCI >= 0.99, joint speed <= 0.02 rad/s and the caller's
existing pose tolerances. It must arrive within 0.8 seconds of the final target.
It changes a policy mode parameter, never the target or gripper. Mode 1 freezes
the already bounded integral state and uses zero desired velocity. It neither
resends trajectory points nor continues integrating while the planner is idle.

Normal `release_tracking_hold` rechecks stationarity and transfers the same
policy/target/frozen compensation to native hold (mode 2), then releases its
reservation. The old owner's following ROS `release_replay` is idempotent; any
new reservation invalidates that completion token, and old motion commands are
always rejected. This keeps the existing ROS worker and failure watchdog intact.
Ordinary cancellation, lease expiry and `release_replay` still clear tracking
and restore the previous measured-pose/default-policy exit.

A new native consumer's changed joint target enters mode 3: the frozen bias
fades with the existing 0.2-second constant and the policy becomes ordinary PD.
A new matching owned tracking configuration can adopt a still-valid native
hold without restarting the policy; its first published target explicitly
resumes tracking mode 0. Mismatched gains or compensation require an explicit
controller transition. Streaming mode's original one-second idle decay remains.

The source changes do not alter gravity/payload, gains, integral caps, joint/IK
limits, gripper settings, FCI thresholds, or force protections. Normal release
means native stationary holding, not motor disable. Stop/fault behavior and
pose precision before/after handoff need separate hardware validation.

`tracking_hold_enter` and `tracking_hold_handoff` log accepted target, episode,
source time, measured pose errors and acknowledged mode-update index. Logging
is outside the realtime policy loop. These events do not claim a directly
measured integral torque. Offline tests use fake feedback and an ephemeral ZMQ
server with no robot client.

## Right-arm RPC worker retention
The first guarded hardware check stopped at FCI 0.98 before the first trajectory target. The right server still used gRPC default MAX_POLLERS=2; retain up to 8 idle workers as previously validated on the left. No scheduling priority or control thresholds change. Two isolated 120-update A/B runs reduced distinct worker IDs from 27/100 to 3/4; ordinary-scheduler latency varied and does not establish realtime acceptance. The isolated new-policy fixture exercised streamed/owned/native/ordinary modes with no hardware commands. Holding precision still requires hardware validation.
