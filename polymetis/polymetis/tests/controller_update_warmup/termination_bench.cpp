#include "torch_server_ops.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>
#include <cmath>
using Clock=std::chrono::steady_clock;
double us(Clock::time_point s){return std::chrono::duration<double,std::micro>(Clock::now()-s).count();}
int main(){
 std::ifstream f("policy.pt",std::ios::binary),qf("q.txt");
 std::vector<char> model{std::istreambuf_iterator<char>(f),{}};
 std::vector<float> q(7),z(7,0);for(auto&v:q)qf>>v;
 TorchRobotState state(7);state.update_state(1,0,q,z,z,z);
 TorchScriptedController c(model.data(),model.size(),state);
 for(int i=0;i<15;i++){
  auto s=Clock::now();auto torque=c.forward(state);double forward=us(s);
  s=Clock::now();bool terminated=c.is_terminated();double termination=us(s);
  if(terminated)return 2;for(auto v:torque)if(!std::isfinite(v))return 3;
  std::cout<<"{\"i\":"<<i<<",\"forward_us\":"<<forward<<",\"termination_us\":"<<termination<<"}"<<std::endl;
 }
}
