#include "controller_update_slot.hpp"
#include <cassert>
#include <future>
#include <iostream>

using Slot = mozi::ControllerUpdateSlot;
using State = Slot::State;
using namespace std::chrono_literals;

// Suspend the producer immediately after publication. The control thread
// must be able to consume and complete the update while it is suspended.
void handoff(Slot &slot, State expected) {
  std::promise<void> posted, resume;
  auto gate = resume.get_future();
  uint64_t index = 999;
  auto rpc = std::async(std::launch::async, [&] {
    return slot.submit(Slot::Clock::now() + 2s, [&] {
      posted.set_value();
      gate.wait();
      return true; // late cancellation must not undo a claimed update
    }, index);
  });
  assert(posted.get_future().wait_for(1s) == std::future_status::ready);
  const bool active = expected != State::Inactive;
  assert(slot.claim(active) == active);
  assert(!slot.claim(true));
  if (active)
    slot.finish(expected, 123);
  assert(!slot.claim(true));
  resume.set_value();
  assert(rpc.get() == expected);
  assert(index == (expected == State::Applied ? 123 : 999));
}

int main() {
  Slot slot;
  uint64_t index = 999;
  assert(!slot.claim(true));
  assert(slot.submit(Slot::Clock::now() - 1ms, [] { return false; }, index)
         == State::Expired);
  assert(!slot.claim(true));
  assert(slot.submit(Slot::Clock::now() + 1s, [] { return true; }, index)
         == State::Expired);
  assert(!slot.claim(true));
  assert(index == 999);
  handoff(slot, State::Applied);
  handoff(slot, State::Inactive);
  handoff(slot, State::Failed);
  handoff(slot, State::Applied);
  std::cout << "controller update slot passed\n";
}
