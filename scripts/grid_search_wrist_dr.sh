#!/usr/bin/env bash
# Two-stage grid search for the wrist DR task, one run after another.
#
# Stage 1 (1 run, from scratch): weak domain randomization
#   bounce direction std 1 deg, paddle mount tilt 1 deg, action_rate_l2 -0.01,
#   frame drops 0..10 %, blind 1..2 steps after each hit,
#   ball measurement error / latency as in the base task (2 cm, 0.2 m/s, 10..30 ms).
#
# Stage 2 (12 runs, each fine-tuned from the last stage-1 checkpoint): the DR task's
#   own frame drops (10..30 %), post-hit blind (3..5 steps) and measurement error
#   (3 cm, 0.3 m/s, 10..40 ms), plus the grid
#     bounce direction std [deg]  : 5.0 8.0 12.0   (--env.actions.joint-pos.bounce-dir-std-deg)
#     action_rate_l2 weight       : -0.01 -0.05    (--env.rewards.action-rate-l2.weight)
#     paddle mount tilt std [deg] : 5.0 10.0       (--env.events.paddle-mount.params.tilt-std-deg)
#
# Usage (from the repository root):
#   bash scripts/grid_search_wrist_dr.sh
#   STAGE2_ITER=5000 NUM_ENVS=4096 bash scripts/grid_search_wrist_dr.sh
#   GRID_ID=<id of an interrupted grid> bash scripts/grid_search_wrist_dr.sh   # resume
#
# Settings (environment variables):
#   STAGE1_ITER    iterations of stage 1                            default 3000
#   STAGE2_ITER    additional iterations of each stage-2 run        default 3000
#                  (a stage-2 run continues the iteration count: 3000 -> 6000)
#   NUM_ENVS       parallel simulated environments                  default 2048
#   GPU_IDS        GPU(s) passed to --gpu-ids (Python list syntax)  default [0]
#   EXPERIMENT     experiment name (logs/rsl_rl/<EXPERIMENT>/)      default rebot_b601_dm_pingpong_wrist_dr_grid
#   GRID_ID        name of this grid (part of every run name)       default current date and time
#   PLOT_INTERVAL  seconds between reward plot updates while training  default 600
#   LOG_ROOT       root of the training logs                        default logs/rsl_rl
#   GRID_ROOT      root of the per-grid console logs / summaries    default logs/grid
#
# Outputs:
#   logs/rsl_rl/<EXPERIMENT>/<date>_<GRID_ID>_stage1_small_dr/          stage 1
#   logs/rsl_rl/<EXPERIMENT>/<date>_<GRID_ID>_bounce.._arate.._mount../  stage 2 runs
#       (checkpoints, TensorBoard logs, params/env.yaml, reward_curves.png updated
#       during training)
#   logs/grid/<GRID_ID>/  console log of every run, summary.tsv, grid comparison PNGs

set -u
cd "$(dirname "$0")/.."

TASK="Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM"
STAGE1_ITER="${STAGE1_ITER:-3000}"
STAGE2_ITER="${STAGE2_ITER:-3000}"
NUM_ENVS="${NUM_ENVS:-2048}"
GPU_IDS="${GPU_IDS:-[0]}"
EXPERIMENT="${EXPERIMENT:-rebot_b601_dm_pingpong_wrist_dr_grid}"
GRID_ID="${GRID_ID:-$(date +%Y%m%d-%H%M%S)}"
PLOT_INTERVAL="${PLOT_INTERVAL:-600}"

# Stage 1: weak DR (tuples in Python syntax, as mjlab's command line expects).
BALL="--env.observations.actor.terms.ball-state-camera.params"
STAGE1_ARGS=(
  --env.actions.joint-pos.bounce-dir-std-deg 1.0
  --env.events.paddle-mount.params.tilt-std-deg 1.0
  --env.rewards.action-rate-l2.weight -0.01
  --env.actions.joint-pos.frame-drop-rate-range "(0.0, 0.1)"
  --env.actions.joint-pos.post-hit-drop-steps "(1, 2)"
  "${BALL}.latency-range" "(0.010, 0.030)"
  "${BALL}.pos-bias-std" 0.02
  "${BALL}.pos-noise-std" 0.02
  "${BALL}.vel-noise-std" 0.2
)

# Stage 2 grid (everything else: the DR task's defaults).
BOUNCES=(5.0 8.0 12.0)
ARATES=(-0.01 -0.05)
MOUNTS=(5.0 10.0)

LOG_ROOT="${LOG_ROOT:-logs/rsl_rl}"
GRID_ROOT="${GRID_ROOT:-logs/grid}"
EXP_DIR="${LOG_ROOT}/${EXPERIMENT}"
GRID_DIR="${GRID_ROOT}/${GRID_ID}"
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

last_checkpoint() {  # $1: run dir -> file name of the highest-numbered model_<n>.pt
  ls "$1" 2>/dev/null | grep -E '^model_[0-9]+\.pt$' | sort -t_ -k2 -n | tail -1
}

# Ctrl+C / kill: stop the running training too (background jobs ignore SIGINT).
train_pid=""
plotter_pid=""
on_signal() {
  echo "Interrupted: stopping the current run (finished runs are kept; resume with GRID_ID=${GRID_ID})"
  [ -n "${plotter_pid}" ] && kill "${plotter_pid}" 2>/dev/null
  [ -n "${train_pid}" ] && kill -INT "${train_pid}" 2>/dev/null && wait "${train_pid}" 2>/dev/null
  exit 130
}
trap on_signal INT TERM

# train <label> <run name> <iterations> [extra train args...]
# Sets RUN_CODE (exit code) and RUN_DIR; writes <run name>.done when it succeeds.
train() {
  local label="$1" name="$2" iters="$3"
  shift 3
  local console="${GRID_DIR}/${name}.log"
  echo "${label} ${name}: started $(date '+%F %T')"
  local start
  start=$(date +%s)

  uv run train "${TASK}" \
    --env.scene.num-envs "${NUM_ENVS}" \
    --agent.max-iterations "${iters}" \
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
  kill "${plotter_pid}" 2>/dev/null
  wait "${plotter_pid}" 2>/dev/null
  train_pid=""
  plotter_pid=""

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

total=$(( ${#BOUNCES[@]} * ${#ARATES[@]} * ${#MOUNTS[@]} ))
echo "Grid ${GRID_ID}: ${TASK}, stage 1 ${STAGE1_ITER} it + ${total} stage-2 runs x ${STAGE2_ITER} it," \
  "${NUM_ENVS} envs, GPU ${GPU_IDS}"
echo "Logs: ${EXP_DIR}/  Summary: ${GRID_DIR}/"

# ---- Stage 1 ----------------------------------------------------------------------
s1_name="${GRID_ID}_stage1_small_dr"
if [ -f "${GRID_DIR}/${s1_name}.done" ]; then
  s1_dir=$(cat "${GRID_DIR}/${s1_name}.done")
  echo "[stage 1] ${s1_name}: already finished, skipped (${s1_dir})"
else
  train "[stage 1]" "${s1_name}" "${STAGE1_ITER}" --agent.resume False "${STAGE1_ARGS[@]}"
  if [ "${RUN_CODE}" -ne 0 ]; then
    echo "Stage 1 failed; stage 2 needs its checkpoint. Fix the problem and rerun with GRID_ID=${GRID_ID}."
    exit 1
  fi
  s1_dir="${RUN_DIR}"
fi
s1_ckpt=$(last_checkpoint "${s1_dir}")
if [ -z "${s1_ckpt}" ]; then
  echo "No checkpoint in ${s1_dir}; cannot start stage 2."
  exit 1
fi
echo "[stage 2] fine-tuning from ${s1_dir}/${s1_ckpt}"

# ---- Stage 2 ----------------------------------------------------------------------
i=0
for b in "${BOUNCES[@]}"; do
  for a in "${ARATES[@]}"; do
    for m in "${MOUNTS[@]}"; do
      i=$((i + 1))
      name="${GRID_ID}_bounce${b}_arate${a}_mount${m}"
      if [ -f "${GRID_DIR}/${name}.done" ]; then
        echo "[stage 2 ${i}/${total}] ${name}: already finished, skipped"
        continue
      fi
      # The checkpoint is looked up in logs/rsl_rl/<EXPERIMENT>/, where stage 1 is.
      train "[stage 2 ${i}/${total}]" "${name}" "${STAGE2_ITER}" \
        --agent.resume True \
        --agent.load-run "$(basename "${s1_dir}")" \
        --agent.load-checkpoint "${s1_ckpt}" \
        --env.actions.joint-pos.bounce-dir-std-deg "${b}" \
        --env.rewards.action-rate-l2.weight "${a}" \
        --env.events.paddle-mount.params.tilt-std-deg "${m}"
      [ "${RUN_CODE}" -ne 0 ] && echo "  continuing with the next run"

      # Grid comparison so far (refreshed after every run).
      uv run python scripts/plot_training_rewards.py grid "${EXP_DIR}" \
        --match "${GRID_ID}" --out-dir "${GRID_DIR}" > /dev/null 2>&1 \
        || echo "  (grid plot failed)"
    done
  done
done

echo "Grid ${GRID_ID} done $(date '+%F %T'). Summary: ${SUMMARY}"
column -t -s $'\t' "${SUMMARY}"
