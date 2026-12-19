"""Rebuild the policy observations of a real run from frame_log.npz and probe the policy offline.

  uv run python scripts/analyze_policy_sensitivity.py logs/real/<run>   (checkpoint from model.txt)

1. Replays the logged observations through the checkpoint and checks the logged actions are reproduced.
2. Jacobian d action / d obs term (per term, physical units) for the wrist joints.
3. Counterfactuals: replace joint_vel / paddle_lin_vel / last action by smoothed or zero versions and
   report how much the frame-to-frame alternation of the joint4 action changes.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch
from rebot_pingpong_real.config import PROJECT_ROOT
from rebot_pingpong_real.perception.types import BallState
from rebot_pingpong_real.policy.loader import TrainedPolicy
from rebot_pingpong_real.policy.observation import ObservationBuilder
from rebot_pingpong_real.robot.kinematics import ArmKinematics

run = Path(sys.argv[1])
ck = PROJECT_ROOT / (run / "model.txt").read_text().strip()
pol = TrainedPolicy(ck); b = ObservationBuilder(pol.spec); K = ArmKinematics()
f = np.load(run / "frame_log.npz", allow_pickle=True)
idx = np.where(f["active"] & f["ran_policy"])[0]
print("checkpoint", ck, "| obs dim", b.dim, "| frames", len(idx), "| terms", {k: (s.start, s.stop) for k, s in b.slices.items()})

def ball_of(i):
  return BallState(stamp_capture=0, stamp_output=0, valid=True, segment_id=0, hit_event=False, n_obs=3,
                   pos=f["ball_pos"][i], vel=f["ball_vel"][i])

# obs per frame, and the previous applied action
obs, prev = [], np.zeros(6)
last_act = {}
for i in idx:
  p = K.paddle(f["q"][i], f["dq"][i])
  last_act[i] = prev.copy()
  o = b.build(f["q"][i], f["dq"][i], p, ball_of(i), prev, int(f["lost_frames"][i]))
  obs.append(o); prev = f["action"][i].copy()
obs = np.array(obs)
act = np.array([pol(o) for o in obs])
err = np.abs(act - f["action"][idx]).max(1)
print("1. reproduction: max|action - logged| median %.2e  p99 %.2e  (fraction > 1e-3: %.3f)" % (np.median(err), np.percentile(err, 99), (err > 1e-3).mean()))

# 2. Jacobian
x = torch.tensor(obs, dtype=torch.float32, requires_grad=True)
from tensordict import TensorDict
def run_model(xx):
  return pol.model(TensorDict({"actor": xx}, batch_size=[xx.shape[0]]))
out = run_model(x)
print("model output shape", tuple(out.shape))
J = []
for j in range(out.shape[1]):
  g, = torch.autograd.grad(out[:, j].sum(), x, retain_graph=True); J.append(g.numpy())
J = np.array(J)  # (act, frames, obs)
names = {"joint_pos": "q-home [rad]", "joint_vel": "dq [rad/s]", "ball_state_camera": "ball rel+vel", "paddle_pos": "paddle pos [m]",
         "paddle_normal": "paddle normal", "paddle_lin_vel": "paddle vel [m/s]", "actions": "last action", "ball_obs_age": "age"}
print("2. mean |d action_j / d obs| per term (obs units as given to the net; joint_vel and paddle_lin_vel in physical units)")
for jn in (2, 3, 4, 5):
  row = []
  for t, sl in b.slices.items():
    row.append("%s=%.3f" % (t, np.abs(J[jn][:, sl]).mean()))
  print("   action j%d:" % (jn + 1), "  ".join(row))
sl = b.slices
print("   action j4 wrt dq4 (own joint) %.3f | wrt last action j4 %.3f | wrt paddle_lin_vel z %.3f  (std of dq4 in log %.2f rad/s)" % (
  np.abs(J[3][:, sl["joint_vel"].start + 3]).mean(), np.abs(J[3][:, sl["actions"].start + 3]).mean(),
  np.abs(J[3][:, sl["paddle_lin_vel"].start + 2]).mean(), f["dq"][idx][:, 3].std()))

# 3. counterfactuals on the logged states (open loop: states stay the logged ones)
def alt(a):  # mean |second difference| of the action = alternation measure, over consecutive frames
  seq = np.where(np.diff(f["frame_number"][idx]) == 1)[0]
  d2 = np.abs(a[seq[:-1] + 2] - 2 * a[seq[:-1] + 1] + a[seq[:-1]]) if len(seq) > 2 else np.array([0])
  ok = np.diff(seq) == 1
  return np.abs(a[seq[:-1][ok] + 2] - 2 * a[seq[:-1][ok] + 1] + a[seq[:-1][ok]]).mean(0)
def counterfactual(name, edit):
  o = obs.copy(); edit(o); a = np.array([pol(r) for r in o])
  print("   %-34s  alternation (mean|2nd diff|) j3..j6: %s | mean|a-a_logged| %s" % (name, np.round(alt(a)[2:], 3), np.round(np.abs(a - act).mean(0)[2:], 3)))
print("3. counterfactuals (logged states, policy outputs recomputed). baseline alternation:", np.round(alt(act)[2:], 3))
dq_sl, pv_sl, ac_sl = sl["joint_vel"], sl["paddle_lin_vel"], sl["actions"]
scale_dq = pol.spec.obs_terms[[t.name for t in pol.spec.obs_terms].index("joint_vel")].scale
def zero(s): 
  def e(o): o[:, s] = 0
  return e
def smooth(s, k=4):
  def e(o):
    c = o[:, s].copy()
    for n in range(len(o)): o[n, s] = c[max(0, n - k + 1):n + 1].mean(0)
  return e
counterfactual("joint_vel := 0", zero(dq_sl))
counterfactual("joint_vel := 4-frame moving avg", smooth(dq_sl))
counterfactual("paddle_lin_vel := 0", zero(pv_sl))
counterfactual("paddle_lin_vel := 4-frame avg", smooth(pv_sl))
def both(o): zero(dq_sl)(o); zero(pv_sl)(o)
counterfactual("joint_vel & paddle_lin_vel := 0", both)
counterfactual("last action := 0", zero(ac_sl))
def sm_ac(o): smooth(ac_sl)(o)
counterfactual("last action := 4-frame avg", sm_ac)
