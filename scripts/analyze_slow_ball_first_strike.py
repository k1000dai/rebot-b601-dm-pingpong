import sys, importlib.util, numpy as np
from pathlib import Path
sys.path.insert(0,'scripts')
spec=importlib.util.spec_from_file_location('ev','scripts/eval_policy_robustness.py'); ev=importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
import mjlab.tasks.registry as reg
orig=reg.load_env_cfg
SPAWN=dict(x=0.514,y=-0.05,z=0.838,vz=-0.385)
def patched(task, play=False):
    c=orig(task, play=play)
    p=c.events['reset_ball'].params
    p['base_pos']=(SPAWN['x'],SPAWN['y'],SPAWN['z']); p['xy_range']=(0.0,0.0); p['z_range']=(0.0,0.0)
    p['vel_xy_range']=(0.0,0.0); p['vel_z_range']=(SPAWN['vz'],SPAWN['vz'])
    return c
reg.load_env_cfg=patched
ck=Path(sys.argv[1]); tag=sys.argv[2]
for name,(x,y,z,vz) in {'b802':(0.514,-0.05,0.838,-0.385),'b1725':(0.546,-0.059,0.914,-0.355),'b2442':(0.554,-0.117,0.816,-0.388)}.items():
    SPAWN.update(x=x,y=y,z=z,vz=vz)
    for cond in ['play','dr2']:
        ev.evaluate(ck, ev.CONDITIONS[cond], 8, 1, 'cuda', trace_path=Path(sys.argv[3])/f'{name}_{cond}.npz')
