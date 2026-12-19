import numpy as np, mujoco
from rebot_pingpong_real.robot.sim_bus import SimArmParams, build_sim_arm_model
D='logs/real/20261219_154449/'
m=np.load(D+'motor_log.npz'); f=np.load(D+'frame_log.npz',allow_pickle=True)
fn=f['frame_number']
inf=float('inf')
p=SimArmParams(kp=[45,45,45,105.27,247.73,200.0],kd=[5,5,5,4.9,4.9,1.42],effort_limit=[28,28,28,10,10,10],armature=[0.032]*3+[0.0018]*3)
model=build_sim_arm_model(p); d=mujoco.MjData(model)
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for hit in [5525,6262,7186]:
    i0=np.where(fn==hit-11)[0][0]; i1=np.where(fn==hit+1)[0][0]
    ta,tb=f['t_capture'][i0]-0.03,f['t_capture'][i1]
    sel=np.where((m['t']>=ta)&(m['t']<=tb))[0]
    d.qpos[:]=m['q'][sel[0]]; d.qvel[:]=m['dq'][sel[0]]; d.ctrl[:]=m['target'][sel[0]]; mujoco.mj_forward(model,d)
    t=m['t'][sel[0]]; out=[]
    for k in sel:
        d.ctrl[:]=m['target'][k]
        while t<m['t'][k]+ (m['t'][min(k+1,len(m['t'])-1)]-m['t'][k]):
            mujoco.mj_step(model,d); t+=model.opt.timestep
        out.append((m['t'][k]-f['t_capture'][np.where(fn==hit-11)[0][0]],m['q'][k],d.qpos.copy(),m['target'][k]))
    print('== hit',hit,' (q real | q sim-replay | target) for joints 3,4 ; times rel. to first policy frame')
    for o in out[::40]: print('%.3f'%o[0],'j3 real %.3f sim %.3f tgt %.3f | j4 real %.3f sim %.3f tgt %.3f'%(o[1][2],o[2][2],o[3][2],o[1][3],o[2][3],o[3][3]))
    q=np.array([o[1] for o in out]);s=np.array([o[2] for o in out]);tg=np.array([o[3] for o in out])
    print('rms err sim-vs-real j3 %.4f j4 %.4f | real-vs-target rms j3 %.3f ; j3 final real %.3f sim %.3f tgt %.3f'%(np.sqrt(((q-s)[:,2]**2).mean()),np.sqrt(((q-s)[:,3]**2).mean()),np.sqrt(((q-tg)[:,2]**2).mean()),q[-1,2],s[-1,2],tg[-1,2]))

print('\n--- j4 dq at policy-frame times: real (logged frame_log dq) vs sim replay')
for hit in [5525,6262]:
    i0=np.where(fn==hit-10)[0][0]; i1=np.where(fn==hit)[0][0]
    ta=f['t_capture'][i0]-0.03; tb=f['t_capture'][i1]
    sel=np.where((m['t']>=ta)&(m['t']<=tb))[0]
    d.qpos[:]=m['q'][sel[0]]; d.qvel[:]=m['dq'][sel[0]]; d.ctrl[:]=m['target'][sel[0]]; mujoco.mj_forward(model,d)
    t=m['t'][sel[0]]; sim_dq=[]; real_dq=[]; tt=[]
    for k in sel:
        d.ctrl[:]=m['target'][k]
        tn=m['t'][min(k+1,len(m['t'])-1)]
        while t<tn: mujoco.mj_step(model,d); t+=model.opt.timestep
        sim_dq.append(d.qvel[3]); real_dq.append(m['dq'][k,3]); tt.append(m['t'][k])
    sim_dq=np.array(sim_dq); real_dq=np.array(real_dq); tt=np.array(tt)
    ft=f['t_capture'][i0:i1+1]
    idx=[np.argmin(abs(tt-x-0.011)) for x in ft]
    print('hit',hit,'real dq4 @frames',real_dq[idx].round(1)); print('        sim dq4 @frames ',sim_dq[idx].round(1))
    print('  500Hz real dq4 std %.2f sim %.2f ; real q4 pk-pk %.3f sim %.3f'%(real_dq.std(),sim_dq.std(),np.ptp(m['q'][sel,3]),0))
