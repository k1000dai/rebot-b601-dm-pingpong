#!/usr/bin/env bash
# Grid search over a post-hit horizontal ball speed penalty for the wrist DR task, one run
# after another.
#
# The new reward term post_hit_hvel (mdp.post_hit_ball_hvel_l2) is |v_xy|^2 of the ball
# right after each hit, before the random bounce direction scatter: it discourages
# sending the ball sideways. Re-centering a ball also needs some horizontal speed, so
# the weights are small and compared here.
#
# Every run is fine-tuned from the last checkpoint of one run of the previous grid
# (scripts/grid_search_wrist_dr.sh, grid 20261208-001537):
#   <date>_20261208-001537_bounce12.0_arate-0.05_mount10.0
# with the DR task's own frame drops, post-hit blind and measurement error, plus
#   bounce direction std [deg]  : 10.0 15.0 20.0        (--env.actions.joint-pos.bounce-dir-std-deg)
#   post-hit hvel penalty weight: -1.0 -3.0 -10.0       (--env.rewards.post-hit-hvel.weight)
#   action_rate_l2 weight       : -0.05                 (--env.rewards.action-rate-l2.weight)
#   paddle mount tilt std [deg] : 10.0                  (--env.events.paddle-mount.params.tilt-std-deg)
# 9 runs.
#
# Usage (from the repository root):
#   bash scripts/grid_search_wrist_dr_hvel.sh
#   ITER=3000 NUM_ENVS=4096 bash scripts/grid_search_wrist_dr_hvel.sh
#   GRID_ID=<id of an interrupted grid> bash scripts/grid_search_wrist_dr_hvel.sh   # resume
#
# Settings (environment variables):
#   ITER           additional iterations of each run                default 2000
#                  (a run continues the iteration count of the base: e.g. 6000 -> 8000)
#   BASE_RUN       end of the base run's folder name                default 20261208-001537_bounce12.0_arate-0.05_mount10.0
#                  (must match exactly one folder in logs/rsl_rl/<EXPERIMENT>/)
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
#   logs/rsl_rl/<EXPERIMENT>/<date>_<GRID_ID>_bounce.._arate.._mount.._hvel../  runs
#       (checkpoints, TensorBoard logs, params/env.yaml, reward_curves.png updated
#       during training)
#   logs/grid/<GRID_ID>/  console log of every run, summary.tsv, grid comparison PNGs

set -u
cd "$(dirname "$0")/.."

TASK="Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM"
ITER="${ITER:-2000}"
BASE_RUN="${BASE_RUN:-20261208-001537_bounce12.0_arate-0.05_mount10.0}"
BASE_CKPT="${BASE_CKPT:-}"
NUM_ENVS="${NUM_ENVS:-2048}"
GPU_IDS="${GPU_IDS:-[0]}"
EXPERIMENT="${EXPERIMENT:-rebot_b601_dm_pingpong_wrist_dr_grid}"
GRID_ID="${GRID_ID:-$(date +%Y%m%d-%H%M%S)}"
PLOT_INTERVAL="${PLOT_INTERVAL:-600}"

# Grid (everything else: the DR task's defaults).
BOUNCES=(10.0 15.0 20.0)
HVELS=(-1.0 -3.0 -10.0)
ARATES=(-0.05)
MOUNTS=(10.0)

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

total=$(( ${#BOUNCES[@]} * ${#HVELS[@]} * ${#ARATES[@]} * ${#MOUNTS[@]} ))
echo "Grid ${GRID_ID}: ${TASK}, ${total} runs x ${ITER} it, ${NUM_ENVS} envs, GPU ${GPU_IDS}"
echo "Fine-tuning from ${base_dir}/${base_ckpt}"
echo "Logs: ${EXP_DIR}/  Summary: ${GRID_DIR}/"

i=0
for b in "${BOUNCES[@]}"; do
  for h in "${HVELS[@]}"; do
    for a in "${ARATES[@]}"; do
      for m in "${MOUNTS[@]}"; do
        i=$((i + 1))
        name="${GRID_ID}_bounce${b}_arate${a}_mount${m}_hvel${h}"
        if [ -f "${GRID_DIR}/${name}.done" ]; then
          echo "[${i}/${total}] ${name}: already finished, skipped"
          continue
        fi
        # The checkpoint is looked up in logs/rsl_rl/<EXPERIMENT>/, where the base run is.
        train "[${i}/${total}]" "${name}" "${ITER}" \
          --agent.resume True \
          --agent.load-run "$(basename "${base_dir}")" \
          --agent.load-checkpoint "${base_ckpt}" \
          --env.actions.joint-pos.bounce-dir-std-deg "${b}" \
          --env.rewards.action-rate-l2.weight "${a}" \
          --env.events.paddle-mount.params.tilt-std-deg "${m}" \
          --env.rewards.post-hit-hvel.weight "${h}"
        [ "${RUN_CODE}" -ne 0 ] && echo "  continuing with the next run"

        # Grid comparison so far (refreshed after every run).
        uv run python scripts/plot_training_rewards.py grid "${EXP_DIR}" \
          --match "${GRID_ID}" --out-dir "${GRID_DIR}" > /dev/null 2>&1 \
          || echo "  (grid plot failed)"
      done
    done
  done
done

echo "Grid ${GRID_ID} done $(date '+%F %T'). Summary: ${SUMMARY}"
column -t -s $'\t' "${SUMMARY}"
