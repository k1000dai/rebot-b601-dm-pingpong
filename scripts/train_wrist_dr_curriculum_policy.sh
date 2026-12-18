#!/usr/bin/env bash
# Variant of train_wrist_dr_curriculum.sh that can train the recurrent (GRU) actor and
# change the frame drop rate / paddle mount tilt (2026-12-17). With the defaults
# (POLICY=mlp DROP_RATE=0.1 MOUNT_TILT=5.0) it runs exactly what
# train_wrist_dr_curriculum.sh runs. One run per action_rate_l2 weight (sequential).
#
#   POLICY=gru bash scripts/train_wrist_dr_curriculum_policy.sh
#   POLICY=gru ARATES="-0.1" DROP_RATE=0.2 MOUNT_TILT=10.0 bash scripts/train_wrist_dr_curriculum_policy.sh
#
# Extra settings (environment variables):
#   POLICY      mlp | gru     mlp: task Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM
#                             gru: task Mjlab-PingPong-Bounce-Wrist-DR-Recurrent-Rebot-B601-DM
#                                  (GRU 256 x 1 actor, MLP critic, see rl_cfg.make_recurrent)
#   ARATES      space separated action_rate_l2 weights           default "-0.05 -0.1 -0.5"
#   DROP_RATE   frame drop rate of every episode                  default 0.1
#   BURST_STAY  P(drop | previous frame dropped)                  default 0.3
#   MOUNT_TILT  paddle mount tilt std per axis [deg]              default 5.0 (task default)
#   HOLD_OBS    True: decide frame drops before the observations and repeat the last
#               ball state on dropped frames (hold_obs_on_frame_drop, actions.py);
#               needed so that a recurrent actor sees what the real robot sees.
#               default False (original behavior, no extra argument)
# Run names: <RUN_ID>_<policy>_drop<D>_bounce<B>_arate<A>_mount<M>[_hold]
#
# Original description:
# Wrist DR task from scratch with a bounce direction scatter curriculum, one run per
# action_rate_l2 weight (runs one after another).
#
# Every run (task Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM, from scratch):
#   bounce direction std   : curriculum, 0 deg until CURRICULUM_START, then linear to
#                            BOUNCE_MAX deg at CURRICULUM_END, then kept
#                            (--env.curriculum.bounce-dir-std.params.*)
#   frame drops            : 10 % in every episode (range (0.1, 0.1)); after a dropped
#                            frame the next one is dropped with probability 0.3
#                            (mean burst 1.4 frames)
#   camera latency         : task default (10..40 ms)
#   everything else        : task default (post-hit blind 3..5 steps, ball error 3 cm /
#                            0.3 m/s, paddle mount tilt 5 deg, ...)
# Grid:
#   action_rate_l2 weight  : -0.05 -0.1 -0.5   (--env.rewards.action-rate-l2.weight)
#
# Usage (from the repository root):
#   bash scripts/train_wrist_dr_curriculum.sh
#   ITER=5000 CURRICULUM_END=4000 NUM_ENVS=4096 bash scripts/train_wrist_dr_curriculum.sh
#   RUN_ID=<id of an interrupted set> bash scripts/train_wrist_dr_curriculum.sh   # resume
#     (finished runs are skipped; an interrupted run starts again from scratch)
#
# Settings (environment variables):
#   ITER              iterations of each run                         default 3000
#   BOUNCE_MAX        final bounce direction std [deg]               default 10.0
#   CURRICULUM_START  iteration where the std starts to rise         default 500
#   CURRICULUM_END    iteration where it reaches BOUNCE_MAX          default 2500
#   NUM_STEPS         rollout steps per env per iteration            default 32
#                     (--agent.num-steps-per-env; the curriculum converts env steps
#                     to iterations with it)
#   NUM_ENVS          parallel simulated environments                default 2048
#   GPU_IDS           GPU(s) passed to --gpu-ids (Python list)       default [0]
#   EXPERIMENT        experiment name (logs/rsl_rl/<EXPERIMENT>/)    default rebot_b601_dm_pingpong_wrist_dr_curriculum
#   RUN_ID            name of this set of runs                       default current date and time
#   PLOT_INTERVAL     seconds between plot updates while training    default 600
#   LOG_ROOT          root of the training logs                      default logs/rsl_rl
#   GRID_ROOT         root of the console logs / summaries           default logs/grid
#
# Outputs:
#   logs/rsl_rl/<EXPERIMENT>/<date>_<RUN_ID>_bounce<max>_arate<w>_mount5.0/
#       checkpoints, TensorBoard logs (Curriculum/bounce_dir_std = current std,
#       Episode_Metrics/hits_per_episode), params/env.yaml, reward_curves.png
#   logs/grid/<RUN_ID>/  console log of every run, summary.tsv, comparison PNGs

set -u
cd "$(dirname "$0")/.."

POLICY="${POLICY:-mlp}"
case "${POLICY}" in
  mlp) TASK="Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM"
       DEFAULT_EXPERIMENT="rebot_b601_dm_pingpong_wrist_dr_curriculum" ;;
  gru) TASK="Mjlab-PingPong-Bounce-Wrist-DR-Recurrent-Rebot-B601-DM"
       DEFAULT_EXPERIMENT="rebot_b601_dm_pingpong_wrist_dr_curriculum_recurrent" ;;
  *) echo "POLICY must be mlp or gru (got ${POLICY})"; exit 2 ;;
esac
DROP_RATE="${DROP_RATE:-0.1}"
BURST_STAY="${BURST_STAY:-0.3}"
MOUNT_TILT="${MOUNT_TILT:-5.0}"
HOLD_OBS="${HOLD_OBS:-False}"
ITER="${ITER:-5000}"
BOUNCE_MAX="${BOUNCE_MAX:-10.0}"
CURRICULUM_START="${CURRICULUM_START:-500}"
CURRICULUM_END="${CURRICULUM_END:-5000}"
NUM_STEPS="${NUM_STEPS:-32}"
NUM_ENVS="${NUM_ENVS:-2048}"
GPU_IDS="${GPU_IDS:-[0]}"
EXPERIMENT="${EXPERIMENT:-${DEFAULT_EXPERIMENT}}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
PLOT_INTERVAL="${PLOT_INTERVAL:-600}"

read -r -a ARATES <<< "${ARATES:--0.05 -0.1 -0.5}"

if [ "${CURRICULUM_END}" -gt "${ITER}" ]; then
  echo "Warning: CURRICULUM_END (${CURRICULUM_END}) > ITER (${ITER}): the std never reaches ${BOUNCE_MAX} deg"
fi

CURR="--env.curriculum.bounce-dir-std.params"
COMMON_ARGS=(
  --agent.resume False
  --agent.num-steps-per-env "${NUM_STEPS}"
  # Bounce direction scatter curriculum (overrides bounce_dir_std_deg).
  "${CURR}.enabled" True
  "${CURR}.start-deg" 0.0
  "${CURR}.end-deg" "${BOUNCE_MAX}"
  "${CURR}.start-iter" "${CURRICULUM_START}"
  "${CURR}.end-iter" "${CURRICULUM_END}"
  "${CURR}.steps-per-iter" "${NUM_STEPS}"
  # Frame drops: DROP_RATE in every episode, P(drop | previous frame dropped) = BURST_STAY.
  --env.actions.joint-pos.frame-drop-rate-range "(${DROP_RATE}, ${DROP_RATE})"
  --env.actions.joint-pos.frame-drop-burst-stay "${BURST_STAY}"
  # Paddle tilt in the gripper, std per axis [deg].
  --env.events.paddle-mount.params.tilt-std-deg "${MOUNT_TILT}"
)
HOLD_TAG=""
if [ "${HOLD_OBS}" = "True" ]; then
  COMMON_ARGS+=(--env.actions.joint-pos.hold-obs-on-frame-drop True)
  HOLD_TAG="_hold"
fi

LOG_ROOT="${LOG_ROOT:-logs/rsl_rl}"
GRID_ROOT="${GRID_ROOT:-logs/grid}"
EXP_DIR="${LOG_ROOT}/${EXPERIMENT}"
GRID_DIR="${GRID_ROOT}/${RUN_ID}"
SUMMARY="${GRID_DIR}/summary.tsv"
mkdir -p "${GRID_DIR}"
[ -f "${SUMMARY}" ] || printf "run_name\texit_code\tminutes\trun_dir\n" > "${SUMMARY}"

plot_run() {  # $1: run dir, $2: "quiet" to not report failures (no data logged yet)
  uv run python scripts/plot_training_rewards.py run "$1" > /dev/null 2>&1 \
    || [ "${2:-}" = quiet ] || echo "  (reward plot failed for $1)"
}

run_dir_of() {  # $1: console log -> run dir printed by mjlab
  grep -m1 -oP "Logging experiment in directory: \K\S+" "$1" 2>/dev/null
}

# Ctrl+C / kill: stop the running training too (background jobs ignore SIGINT).
train_pid=""
plotter_pid=""
stop_plotter() {  # Kill the plot loop and its sleep (else the sleep lingers).
  [ -z "${plotter_pid}" ] && return
  pkill -P "${plotter_pid}" 2>/dev/null
  kill "${plotter_pid}" 2>/dev/null
  wait "${plotter_pid}" 2>/dev/null
  plotter_pid=""
}
on_signal() {
  echo "Interrupted: stopping the current run (finished runs are kept; resume with RUN_ID=${RUN_ID})"
  stop_plotter
  [ -n "${train_pid}" ] && kill -INT "${train_pid}" 2>/dev/null && wait "${train_pid}" 2>/dev/null
  exit 130
}
trap on_signal INT TERM

# train <label> <run name> [extra train args...]
# Sets RUN_CODE (exit code) and RUN_DIR; writes <run name>.done when it succeeds.
train() {
  local label="$1" name="$2"
  shift 2
  local console="${GRID_DIR}/${name}.log"
  echo "${label} ${name}: started $(date '+%F %T')"
  local start
  start=$(date +%s)

  uv run train "${TASK}" \
    --env.scene.num-envs "${NUM_ENVS}" \
    --agent.max-iterations "${ITER}" \
    --agent.experiment-name "${EXPERIMENT}" \
    --agent.run-name "${name}" \
    --log-root "${LOG_ROOT}" \
    --gpu-ids "${GPU_IDS}" \
    "$@" \
    > "${console}" 2>&1 &
  train_pid=$!

  # Update the reward plot of this run every PLOT_INTERVAL seconds while it trains.
  (
    while kill -0 "${train_pid}" 2>/dev/null; do
      sleep "${PLOT_INTERVAL}"
      rd=$(run_dir_of "${console}")
      [ -n "${rd}" ] && kill -0 "${train_pid}" 2>/dev/null && plot_run "${rd}" quiet
    done
  ) &
  plotter_pid=$!

  wait "${train_pid}"
  RUN_CODE=$?
  stop_plotter
  train_pid=""

  local minutes=$(( ($(date +%s) - start) / 60 ))
  RUN_DIR=$(run_dir_of "${console}")
  [ -n "${RUN_DIR}" ] && plot_run "${RUN_DIR}"
  printf "%s\t%s\t%s\t%s\n" "${name}" "${RUN_CODE}" "${minutes}" "${RUN_DIR:-?}" >> "${SUMMARY}"
  if [ "${RUN_CODE}" -eq 0 ]; then
    echo "${RUN_DIR}" > "${GRID_DIR}/${name}.done"
    echo "${label} ${name}: finished in ${minutes} min -> ${RUN_DIR}"
  else
    echo "${label} ${name}: FAILED (exit ${RUN_CODE}), see ${console}"
  fi
}

total=${#ARATES[@]}
echo "Set ${RUN_ID}: policy ${POLICY}, ${TASK}, ${total} runs x ${ITER} it from scratch, ${NUM_ENVS} envs, GPU ${GPU_IDS}"
echo "Bounce std 0 -> ${BOUNCE_MAX} deg over iterations ${CURRICULUM_START}..${CURRICULUM_END};" \
  "frame drops ${DROP_RATE} (burst stay ${BURST_STAY}), mount tilt ${MOUNT_TILT} deg, hold obs ${HOLD_OBS}"
echo "Logs: ${EXP_DIR}/  Summary: ${GRID_DIR}/"

i=0
for a in "${ARATES[@]}"; do
  i=$((i + 1))
  # Name pattern bounce<B>_arate<A>_mount<M> lets plot_training_rewards.py grid compare
  # the runs (B = final std of the curriculum, M = the task's paddle mount tilt).
  name="${RUN_ID}_${POLICY}_drop${DROP_RATE}_bounce${BOUNCE_MAX}_arate${a}_mount${MOUNT_TILT}${HOLD_TAG}"
  if [ -f "${GRID_DIR}/${name}.done" ]; then
    echo "[${i}/${total}] ${name}: already finished, skipped"
    continue
  fi
  train "[${i}/${total}]" "${name}" "${COMMON_ARGS[@]}" \
    --env.rewards.action-rate-l2.weight "${a}"
  [ "${RUN_CODE}" -ne 0 ] && echo "  continuing with the next run"

  # Comparison of the runs so far (refreshed after every run).
  uv run python scripts/plot_training_rewards.py grid "${EXP_DIR}" \
    --match "${RUN_ID}" --out-dir "${GRID_DIR}" > /dev/null 2>&1 \
    || echo "  (comparison plot failed)"
done

echo "Set ${RUN_ID} done $(date '+%F %T'). Summary: ${SUMMARY}"
column -t -s $'\t' "${SUMMARY}"
