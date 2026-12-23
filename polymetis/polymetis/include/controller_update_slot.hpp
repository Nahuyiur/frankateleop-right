#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

namespace mozi {
// service_mtx_ serializes producers and keeps the controller and its loaded
// param_dict_input_ alive until the consumer finishes. No queue of stale goals.
// The control tick never waits for a producer, even if it stops after publish.
class ControllerUpdateSlot {
public:
  using Clock = std::chrono::steady_clock;
  enum class State { Idle, Pending, Applying, Applied, Inactive, Expired, Failed };
  static_assert(std::atomic<State>::is_always_lock_free, "lock-free handoff required");

  // UpdateController only. On withdrawal the loaded input can be reused
  // immediately. Once claimed, wait for the consumer to release that input.
  template <class Cancelled>
  State submit(Clock::time_point deadline, Cancelled cancelled, uint64_t &index) {
    deadline_ = deadline;
    state_.store(State::Pending, std::memory_order_release);
    for (;;) {
      auto state = state_.load(std::memory_order_acquire);
      if (state == State::Pending) {
        if (Clock::now() >= deadline || cancelled()) {
          if (state_.compare_exchange_strong(state, State::Idle))
            return State::Expired;
          continue;
        }
      } else if (state != State::Applying) {
        if (state == State::Applied)
          index = index_;
        return state;
      }
      // Only the lower-priority RPC sleeps. No notifications or syscalls
      // from the control thread, including on ticks that consume an update.
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }

  // ControlUpdate only, under the existing controller lifecycle mutex.
  bool claim(bool running) noexcept {
    State pending = State::Pending;
    if (state_.load(std::memory_order_relaxed) != pending ||
        !state_.compare_exchange_strong(pending, State::Applying))
      return false;
    if (!running || Clock::now() >= deadline_) {
      finish(running ? State::Expired : State::Inactive);
      return false;
    }
    return true;
  }

  void finish(State result, uint64_t index = 0) noexcept {
    index_ = index;
    state_.store(result, std::memory_order_release);
  }

private:
  std::atomic<State> state_{State::Idle};
  Clock::time_point deadline_;
  uint64_t index_ = 0;
};
} // namespace mozi
