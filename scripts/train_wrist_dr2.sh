#!/usr/bin/env bash
# Wrist DR2 task (conditions of 2026-12-18, docs/env_conditions_20261218.md) from
# scratch with the bounce direction scatter curriculum, one run per target bounce
# height (runs one after another; start two copies with HEIGHTS="0.22" and
# HEIGHTS="0.40" to run them side by side).
#
# Every run (task Mjlab-PingPong-Bounce-Wrist-DR2-Rebot-B601-DM, MLP, from scratch):
#   ball position error    : bias 1 cm, fit noise 0.5 cm (velocity error from it)
#   paddle mount tilt      : 0
#   frame drops            : 10 % (burst stay 0.3), post-hit blind 3..5 steps
#   camera latency         : 10..40 ms
#   action_rate_l2 weight  : -0.5
#   bounce direction std   : curriculum 0 -> BOUNCE_MAX deg over CURRICULUM_START..END
# Grid:
#   target bounce height   : HEIGHTS [m above the paddle]
#                            (--env.rewards.ball-bounce-height.params.target-height)
#
# Usage (from the repository root):
#   bash scripts/train_wrist_dr2.sh
#   HEIGHTS="0.40" RUN_ID=<id> bash scripts/train_wrist_dr2.sh
#   RUN_ID=<id of an interrupted set> bash scripts/train_wrist_dr2.sh   # resume
#   # Fine-tune a finished run with a wider bounce scatter (10 -> 20 deg):
#   JOINTS=all HEIGHTS=0.22 FINETUNE_RUN=<run dir name> BOUNCE_START=10 BOUNCE_MAX=20 \
#     CURRICULUM_START=5000 CURRICULUM_END=8000 ITER=4000 RUN_ID=<id> bash scripts/train_wrist_dr2.sh
#
# Settings (environment variables):
#   JOINTS            wrist (joint3-6, Wrist-DR2) or all (joint1-6,  default wrist
#                     AllJoints-DR2; experiment ..._all_joints_dr2)
#   HEIGHTS           target bounce heights [m]                      default "0.22 0.40"
#   HEIGHT_STD        width of the height reward kernel [m]          default 0.14 (task)
#   BOUNCE_START      bounce direction std before CURRICULUM_START   default 0.0
#   FINETUNE_RUN      run dir name (in EXPERIMENT) to start from     default "" (scratch)
#   FINETUNE_CKPT     checkpoint file in it                          default model_4999.pt
#                     The runner restores common_step_counter from the checkpoint, so
#                     CURRICULUM_START/END count total iterations (a fine-tune of
#                     model_4999.pt starts at 5000; ITER more iterations follow).
#   ITER, BOUNCE_MAX, CURRICULUM_START, CURRICULUM_END, NUM_STEPS, NUM_ENVS, GPU_IDS,
#   EXPERIMENT (default rebot_b601_dm_pingpong_wrist_dr2), RUN_ID, PLOT_INTERVAL,
#   LOG_ROOT, GRID_ROOT: as in scripts/train_wrist_dr_curriculum.sh
#
# Outputs:
#   logs/rsl_rl/<EXPERIMENT>/<date>_<RUN_ID>_height<h>/  checkpoints, TensorBoard,
#       params/env.yaml, reward_curves.png
#   logs/grid/<RUN_ID>/  console log of every run, summary.tsv

set -u
cd "$(dirname "$0")/.."

JOINTS="${JOINTS:-wrist}"
case "${JOINTS}" in
  wrist) TASK="Mjlab-PingPong-Bounce-Wrist-DR2-Rebot-B601-DM"
         DEFAULT_EXPERIMENT="rebot_b601_dm_pingpong_wrist_dr2" ;;
  all)   TASK="Mjlab-PingPong-Bounce-AllJoints-DR2-Rebot-B601-DM"
         DEFAULT_EXPERIMENT="rebot_b601_dm_pingpong_all_joints_dr2" ;;
  *) echo "JOINTS must be wrist or all (got ${JOINTS})"; exit 2 ;;
esac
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
HEIGHT_STD="${HEIGHT_STD:-}"
BOUNCE_START="${BOUNCE_START:-0.0}"
FINETUNE_RUN="${FINETUNE_RUN:-}"
FINETUNE_CKPT="${FINETUNE_CKPT:-model_4999.pt}"

read -r -a HEIGHTS <<< "${HEIGHTS:-0.22 0.40}"

# The fine-tune continues the checkpoint's iteration counter (model_<N>.pt -> N + 1),
# so compare with the total iteration at the end (before 2026-12-19 this compared with
# ITER alone and warned wrongly on fine-tunes; the 2026-12-18 stage-2 runs did reach
# 20 deg at iteration 8000, see TensorBoard Curriculum/bounce_dir_std).
START_IT=0
if [ -n "${FINETUNE_RUN}" ]; then
  n="${FINETUNE_CKPT#model_}"; n="${n%.pt}"
  START_IT=$(( n + 1 ))
fi
if [ "${CURRICULUM_END}" -gt "$(( START_IT + ITER ))" ]; then
  echo "Warning: CURRICULUM_END (${CURRICULUM_END}) > last iteration ($(( START_IT + ITER ))): the std never reaches ${BOUNCE_MAX} deg"
fi

CURR="--env.curriculum.bounce-dir-std.params"
if [ -n "${FINETUNE_RUN}" ]; then
  if [ ! -f "${LOG_ROOT:-logs/rsl_rl}/${EXPERIMENT}/${FINETUNE_RUN}/${FINETUNE_CKPT}" ]; then
    echo "Checkpoint not found: ${LOG_ROOT:-logs/rsl_rl}/${EXPERIMENT}/${FINETUNE_RUN}/${FINETUNE_CKPT}"
    exit 2
  fi
  RESUME_ARGS=(--agent.resume True --agent.load-run "^${FINETUNE_RUN}\$"
               --agent.load-checkpoint "^${FINETUNE_CKPT}\$")
else
  RESUME_ARGS=(--agent.resume False)
fi
COMMON_ARGS=(
  "${RESUME_ARGS[@]}"
  --agent.num-steps-per-env "${NUM_STEPS}"
  "${CURR}.enabled" True
  "${CURR}.start-deg" "${BOUNCE_START}"
  "${CURR}.end-deg" "${BOUNCE_MAX}"
  "${CURR}.start-iter" "${CURRICULUM_START}"
  "${CURR}.end-iter" "${CURRICULUM_END}"
  "${CURR}.steps-per-iter" "${NUM_STEPS}"
)
STD_TAG=""
if [ -n "${HEIGHT_STD}" ]; then
  COMMON_ARGS+=(--env.rewards.ball-bounce-height.params.std "${HEIGHT_STD}")
  STD_TAG="_hstd${HEIGHT_STD}"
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

total=${#HEIGHTS[@]}
echo "Set ${RUN_ID}: ${TASK}, ${total} runs x ${ITER} it from ${FINETUNE_RUN:-scratch}, ${NUM_ENVS} envs, GPU ${GPU_IDS}"
echo "Bounce std ${BOUNCE_START} -> ${BOUNCE_MAX} deg over iterations ${CURRICULUM_START}..${CURRICULUM_END}; heights ${HEIGHTS[*]} m"
echo "Logs: ${EXP_DIR}/  Summary: ${GRID_DIR}/"

i=0
for h in "${HEIGHTS[@]}"; do
  i=$((i + 1))
  name="${RUN_ID}_${JOINTS}_height${h}${STD_TAG}"
  if [ -f "${GRID_DIR}/${name}.done" ]; then
    echo "[${i}/${total}] ${name}: already finished, skipped"
    continue
  fi
  train "[${i}/${total}]" "${name}" "${COMMON_ARGS[@]}" \
    --env.rewards.ball-bounce-height.params.target-height "${h}"
  [ "${RUN_CODE}" -ne 0 ] && echo "  continuing with the next run"
done

echo "Set ${RUN_ID} done $(date '+%F %T'). Summary: ${SUMMARY}"
column -t -s $'\t' "${SUMMARY}"
