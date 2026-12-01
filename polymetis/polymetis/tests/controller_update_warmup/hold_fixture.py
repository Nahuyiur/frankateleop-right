from pathlib import Path
import torch,json
from polymetis import RobotInterface
from polymetis.robot_interface import ParamDictContainer
from teleop.tracking_policy import TrackingHybridJointImpedanceControl
out=Path(__file__).parent
robot=RobotInterface(ip_address='127.0.0.1') # constructor only reads metadata; no control method
q=robot.get_joint_positions()
policy=TrackingHybridJointImpedanceControl(q,robot.Kq_default,robot.Kqd_default,robot.Kx_default,robot.Kxd_default,robot.robot_model,ignore_gravity=robot.use_grav_comp,integral_time_s=.3,integral_leak_s=5.,integral_limit_Nm=[2.5,2.5,2.5,2.5,1.5,1.,1.])
torch.jit.save(torch.jit.script(policy),str(out/'policy.pt'))
for mode in [0,1,2,3,4]:
 params={'hold_mode':torch.tensor([float(min(mode,2))])}
 if mode==0:params.update(joint_pos_desired=q,joint_vel_desired=torch.zeros(7),target_sequence=torch.tensor([1.]))
 if mode==3:params={'joint_pos_desired':q+.0001}
 if mode==4:params={'joint_pos_desired':q,'joint_vel_desired':torch.zeros(7),'target_sequence':torch.tensor([2.]),'hold_mode':torch.tensor([0.])}
 torch.jit.save(torch.jit.script(ParamDictContainer(params)),str(out/('params-'+str(mode)+'.pt')))
(out/'q.txt').write_text(' '.join(str(x) for x in q.tolist()))
print(json.dumps({'fixture':'TrackingHybridJointImpedanceControl','hardware_commands':0,'modes':[0,1,2,3,0]}))
