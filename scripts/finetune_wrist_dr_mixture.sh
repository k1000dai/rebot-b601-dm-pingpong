#!/usr/bin/env bash
# Fine-tune the wrist DR task with a bounce scatter mixture and a forward paddle tilt,
# one run after another.
#
# Every run is fine-tuned from the last checkpoint of one run of the bounce-wide grid
# (scripts/grid_search_wrist_dr_bounce_wide.sh):
#   <date>_<GRID_ID>_bounce15.0_arate-0.05_mount10.0
# with the DR task's own frame drops, post-hit blind and measurement error, plus
#   bounce direction scatter: per hit, std drawn from {1, 10, 20} deg, tilt |N(0, std)|
#     (--env.actions.joint-pos.bounce-dir-std-mix-deg / -probs). The probability of a
#     large scatter (10 or 20 deg, split equally) is the grid:
#       big 1/4: 1 deg 3/4,  10 deg 1/8,  20 deg 1/8
#       big 1/6: 1 deg 5/6,  10 deg 1/12, 20 deg 1/12
#       big 1/8: 1 deg 7/8,  10 deg 1/16, 20 deg 1/16
#   paddle mount: always tilted forward (face normal toward +x, a ball dropped from
#     above bounces away from the robot) by U(5, 15) deg per episode, no roll
#     (--env.events.paddle-mount.params.forward-tilt-range-deg, tilt-std-deg 0)
#   action_rate_l2 weight -0.05 (as in the base run)
#
# Usage (from the repository root):
#   bash scripts/finetune_wrist_dr_mixture.sh
#   ITER=5000 NUM_ENVS=4096 bash scripts/finetune_wrist_dr_mixture.sh
#   GRID_ID=<id of an interrupted grid> bash scripts/finetune_wrist_dr_mixture.sh   # resume
#
# Settings (environment variables):
#   ITER           additional iterations of each run                default 3000
#                  (a run continues the iteration count of the base: e.g. 8000 -> 11000)
#   BASE_RUN       end of the base run's folder name                default bounce15.0_arate-0.05_mount10.0
#                  (must match exactly one folder in logs/rsl_rl/<EXPERIMENT>/; if the
#                  bounce-wide grid was run more than once, add its GRID_ID in front:
#                  BASE_RUN=<GRID_ID>_bounce15.0_arate-0.05_mount10.0)
#   BASE_CKPT      checkpoint of the base run                       default its highest-numbered model_<n>.pt
#   NUM_ENVS       parallel simulated environments                  default 2048
#   GPU_IDS        GPU(s) passed to --gpu-ids (Python list syntax)  default [0]
#   EXPERIMENT     experiment name (logs/rsl_rl/<EXPERIMENT>/)      default rebot_b601_dm_pingpong_wrist_dr_grid
#                  (must be the base run's experiment: mjlab looks for the checkpoint there)
#   GRID_ID        name of this grid (part of every run name)       default current date and time
#   PLOT_INTERVAL  seconds between reward plot updates while training  default 600
#   LOG_ROOT       root of the training logs                        default logs/rsl_rl
#   GRID_ROOT      root of the per-grid console logs / summaries    default logs/grid
#
# Outputs:
#   logs/rsl_rl/<EXPERIMENT>/<date>_<GRID_ID>_mixbig<1of4|1of6|1of8>_fwd5-15/  runs
#       (checkpoints, TensorBoard logs, params/env.yaml, reward_curves.png updated
#       during training)
#   logs/grid/<GRID_ID>/  console log of every run, summary.tsv, grid comparison PNGs

set -u
cd "$(dirname "$0")/.."

TASK="Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM"
ITER="${ITER:-3000}"
BASE_RUN="${BASE_RUN:-bounce15.0_arate-0.05_mount10.0}"
BASE_CKPT="${BASE_CKPT:-}"
NUM_ENVS="${NUM_ENVS:-2048}"
GPU_IDS="${GPU_IDS:-[0]}"
EXPERIMENT="${EXPERIMENT:-rebot_b601_dm_pingpong_wrist_dr_grid}"
GRID_ID="${GRID_ID:-$(date +%Y%m%d-%H%M%S)}"
PLOT_INTERVAL="${PLOT_INTERVAL:-600}"

# Grid: probability of a large bounce scatter -> "<label> <p(1 deg)> <p(10 deg)> <p(20 deg)>".
# Everything else: the DR task's defaults.
MIXES=(
  "1of4 0.75 0.125 0.125"
  "1of6 0.8333333333 0.08333333333 0.08333333333"
  "1of8 0.875 0.0625 0.0625"
)
MIX_STD_DEG="1.0 10.0 20.0"
FORWARD_TILT_DEG="5.0 15.0"
ARATE=-0.05

LOG_ROOT="${LOG_ROOT:-logs/rsl_rl}"
GRID_ROOT="${GRID_ROOT:-logs/grid}"
EXP_DIR="${LOG_ROOT}/${EXPERIMENT}"
GRID_DIR="${GRID_ROOT}/${GRID_ID}"
SUMMARY="${GRID_DIR}/summary.tsv"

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

# ---- Base run ---------------------------------------------------------------------
mapfile -t base_matches < <(find "${EXP_DIR}" -mindepth 1 -maxdepth 1 -type d -name "*_${BASE_RUN}" | sort)
if [ "${#base_matches[@]}" -ne 1 ]; then
  echo "Expected exactly one folder named *_${BASE_RUN} in ${EXP_DIR}/, found ${#base_matches[@]}:"
  printf '  %s\n' "${base_matches[@]}"
  echo "Set BASE_RUN to a longer part of the folder name."
  exit 1
fi
base_dir="${base_matches[0]}"
base_ckpt="${BASE_CKPT:-$(last_checkpoint "${base_dir}")}"
if [ -z "${base_ckpt}" ] || [ ! -f "${base_dir}/${base_ckpt}" ]; then
  echo "No checkpoint ${base_ckpt:-model_<n>.pt} in ${base_dir}."
  exit 1
fi

mkdir -p "${GRID_DIR}"
[ -f "${SUMMARY}" ] || printf "run_name\texit_code\tminutes\trun_dir\n" > "${SUMMARY}"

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

total=${#MIXES[@]}
echo "Grid ${GRID_ID}: ${TASK}, ${total} runs x ${ITER} it, ${NUM_ENVS} envs, GPU ${GPU_IDS}"
echo "Fine-tuning from ${base_dir}/${base_ckpt}"
echo "Logs: ${EXP_DIR}/  Summary: ${GRID_DIR}/"

i=0
for mix in "${MIXES[@]}"; do
  read -r label p1 p10 p20 <<< "${mix}"
  i=$((i + 1))
  name="${GRID_ID}_mixbig${label}_fwd5-15"
  if [ -f "${GRID_DIR}/${name}.done" ]; then
    echo "[${i}/${total}] ${name}: already finished, skipped"
    continue
  fi
  # The checkpoint is looked up in logs/rsl_rl/<EXPERIMENT>/, where the base run is.
  # shellcheck disable=SC2086  # MIX_STD_DEG / FORWARD_TILT_DEG: one argument per value
  train "[${i}/${total}]" "${name}" "${ITER}" \
    --agent.resume True \
    --agent.load-run "$(basename "${base_dir}")" \
    --agent.load-checkpoint "${base_ckpt}" \
    --env.actions.joint-pos.bounce-dir-std-deg 0.0 \
    --env.actions.joint-pos.bounce-dir-std-mix-deg ${MIX_STD_DEG} \
    --env.actions.joint-pos.bounce-dir-std-mix-probs "${p1}" "${p10}" "${p20}" \
    --env.rewards.action-rate-l2.weight "${ARATE}" \
    --env.events.paddle-mount.params.tilt-std-deg 0.0 \
    --env.events.paddle-mount.params.forward-tilt-range-deg ${FORWARD_TILT_DEG}
  [ "${RUN_CODE}" -ne 0 ] && echo "  continuing with the next run"

  # Grid comparison so far (refreshed after every run).
  uv run python scripts/plot_training_rewards.py grid "${EXP_DIR}" \
    --match "${GRID_ID}" --out-dir "${GRID_DIR}" > /dev/null 2>&1 \
    || echo "  (grid plot failed)"
done

echo "Grid ${GRID_ID} done $(date '+%F %T'). Summary: ${SUMMARY}"
column -t -s $'\t' "${SUMMARY}"
