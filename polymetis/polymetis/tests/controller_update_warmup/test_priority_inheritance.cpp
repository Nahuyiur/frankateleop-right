#include "priority_inheritance_mutex.hpp"
#include <pthread.h>
#include <semaphore.h>
#include <sched.h>
#include <time.h>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <thread>
#include <atomic>
#include <cerrno>
uint64_t ns(clockid_t clock){timespec t{};clock_gettime(clock,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
void priority(int p){sched_param s{};s.sched_priority=p;int r=pthread_setschedparam(pthread_self(),SCHED_FIFO,&s);if(r){std::cerr<<"priority error "<<r<<std::endl;std::exit(2);}}
void wait(sem_t& s){while(sem_wait(&s)&&errno==EINTR){}}
void burn(uint64_t duration){auto end=ns(CLOCK_THREAD_CPUTIME_ID)+duration;while(ns(CLOCK_THREAD_CPUTIME_ID)<end){}}
template<class Mutex> double run(){
 Mutex mutex;sem_t held,go_low,go_medium,go_high;for(auto s:{&held,&go_low,&go_medium,&go_high})sem_init(s,0,0);
 double delay=0;
 std::thread low([&]{priority(40);mutex.lock();sem_post(&held);wait(go_low);burn(100000);mutex.unlock();});
 wait(held);
 std::thread medium([&]{priority(60);wait(go_medium);burn(8000000);});
 std::thread high([&]{priority(80);wait(go_high);auto start=ns(CLOCK_MONOTONIC);mutex.lock();delay=(ns(CLOCK_MONOTONIC)-start)/1000.;mutex.unlock();});
 sem_post(&go_low);sem_post(&go_medium);sem_post(&go_high);
 low.join();medium.join();high.join();for(auto s:{&held,&go_low,&go_medium,&go_high})sem_destroy(s);
 return delay;
}
int main(){cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(4,&mask);if(sched_setaffinity(0,sizeof(mask),&mask))return 3;priority(90);
 for(int i=0;i<3;++i){double baseline=run<std::mutex>(),candidate=run<mozi::PriorityInheritanceMutex>();std::cout<<"{\"baseline_wait_us\":"<<baseline<<",\"pi_wait_us\":"<<candidate<<"}"<<std::endl;if(baseline<5000||candidate>2000)return 4;}
}
