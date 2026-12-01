#pragma once
#include <pthread.h>
#include <system_error>

namespace mozi {
// Protect a controller shared by low-priority parameter RPCs and the realtime
// control RPC. POSIX priority inheritance prevents unrelated medium-priority
// workers from delaying the lock owner while the control thread waits.
class PriorityInheritanceMutex {
  pthread_mutex_t mutex_;
public:
  PriorityInheritanceMutex() {
    pthread_mutexattr_t attr;
    int rc = pthread_mutexattr_init(&attr);
    if (rc) throw std::system_error(rc, std::generic_category(), "mutexattr_init");
    rc = pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    if (!rc) rc = pthread_mutex_init(&mutex_, &attr);
    pthread_mutexattr_destroy(&attr);
    if (rc) throw std::system_error(rc, std::generic_category(), "priority inheritance mutex");
  }
  ~PriorityInheritanceMutex() { pthread_mutex_destroy(&mutex_); }
  PriorityInheritanceMutex(const PriorityInheritanceMutex&) = delete;
  PriorityInheritanceMutex& operator=(const PriorityInheritanceMutex&) = delete;
  void lock() {
    int rc = pthread_mutex_lock(&mutex_);
    if (rc) throw std::system_error(rc, std::generic_category(), "mutex_lock");
  }
  void unlock() { pthread_mutex_unlock(&mutex_); }
};
}
