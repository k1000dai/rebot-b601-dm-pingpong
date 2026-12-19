#!/usr/bin/env bash
# Wrist / all-joints DR3 task (2026-12-19, docs/gain_occlusion_report_20261219.md):
# DR2 + stiff wrist gains (zeta 1 at the MIT limits) + link4/link6 hull contact removed
# + ball occlusion within 5 cm above the paddle (curriculum 0 -> OCC_MAX) + lost-ball
# extrapolation rule + ball_obs_age observation. Same two-stage use as train_wrist_dr2.sh.
#
# Every run (task Mjlab-PingPong-Bounce-{Wrist,AllJoints}-DR3-Rebot-B601-DM, MLP):
#   everything of DR2 (ball error, 10 % drops, post-hit blind, latency, action_rate -0.5)
#   bounce direction std   : curriculum BOUNCE_START -> BOUNCE_MAX over CURRICULUM_START..END
#   near-paddle occlusion  : curriculum OCC_START_P -> OCC_MAX over OCC_START..OCC_END
#
# Usage (from the repository root):
#   # stage 1 (scratch, 5000 it, bounce 0 -> 10 deg over 500..5000, occlusion 0 -> 0.9 over 500..3000)
#   JOINTS=wrist RUN_ID=<id> bash scripts/train_wrist_dr3.sh
#   # stage 2 (fine-tune to bounce 20 deg; occlusion stays at 0.9)
#   JOINTS=wrist FINETUNE_RUN=<run dir name> BOUNCE_START=10 BOUNCE_MAX=20 \
#     CURRICULUM_START=5000 CURRICULUM_END=8000 ITER=4000 RUN_ID=<id> bash scripts/train_wrist_dr3.sh
#
# Settings (environment variables) on top of train_wrist_dr2.sh's:
#   OCC_MAX           occlusion probability at the end of its curriculum   default 0.9
#   OCC_START_P       occlusion probability before OCC_START               default 0.0
#                     (with FINETUNE_RUN: default OCC_MAX)
#   OCC_START, OCC_END  occlusion curriculum iterations (total)            default 500, 3000
#   EXTRA_ARGS        more train arguments (e.g. reward weights), appended as is
#   TAG               suffix of the run name (to tell EXTRA_ARGS variants apart)
#   HEIGHTS           default "0.22" (one run)
# CURRICULUM_* / OCC_* count total iterations: a fine-tune of model_4999.pt starts at
# 5000 (common_step_counter is restored from the checkpoint).

set -u
cd "$(dirname "$0")/.."

JOINTS="${JOINTS:-wrist}"
case "${JOINTS}" in
  wrist) TASK="Mjlab-PingPong-Bounce-Wrist-DR3-Rebot-B601-DM"
         DEFAULT_EXPERIMENT="rebot_b601_dm_pingpong_wrist_dr3" ;;
  all)   TASK="Mjlab-PingPong-Bounce-AllJoints-DR3-Rebot-B601-DM"
         DEFAULT_EXPERIMENT="rebot_b601_dm_pingpong_all_joints_dr3" ;;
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

read -r -a HEIGHTS <<< "${HEIGHTS:-0.22}"
OCC_MAX="${OCC_MAX:-0.9}"
OCC_START="${OCC_START:-500}"
OCC_END="${OCC_END:-3000}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
TAG="${TAG:-}"
if [ -n "${FINETUNE_RUN}" ]; then
  OCC_START_P="${OCC_START_P:-${OCC_MAX}}"
else
  OCC_START_P="${OCC_START_P:-0.0}"
fi

# Total iteration at the end of this run: the fine-tune continues the checkpoint's
# counter (model_<N>.pt -> starts at N + 1).
START_IT=0
if [ -n "${FINETUNE_RUN}" ]; then
  n="${FINETUNE_CKPT#model_}"; n="${n%.pt}"
  START_IT=$(( n + 1 ))
fi
END_IT=$(( START_IT + ITER ))
if [ "${CURRICULUM_END}" -gt "${END_IT}" ]; then
  echo "Warning: CURRICULUM_END (${CURRICULUM_END}) > last iteration (${END_IT}): the std never reaches ${BOUNCE_MAX} deg"
fi
if [ "${OCC_END}" -gt "${END_IT}" ]; then
  echo "Warning: OCC_END (${OCC_END}) > last iteration (${END_IT}): occlusion never reaches ${OCC_MAX}"
fi

CURR="--env.curriculum.bounce-dir-std.params"
OCC="--env.curriculum.near-paddle-occlusion.params"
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
  "${OCC}.enabled" True
  "${OCC}.start-value" "${OCC_START_P}"
  "${OCC}.end-value" "${OCC_MAX}"
  "${OCC}.start-iter" "${OCC_START}"
  "${OCC}.end-iter" "${OCC_END}"
  "${OCC}.steps-per-iter" "${NUM_STEPS}"
)
if [ -n "${EXTRA_ARGS}" ]; then
  read -r -a _extra <<< "${EXTRA_ARGS}"
  COMMON_ARGS+=("${_extra[@]}")
fi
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
echo "Occlusion ${OCC_START_P} -> ${OCC_MAX} over iterations ${OCC_START}..${OCC_END}; extra args: ${EXTRA_ARGS:-none}"
echo "Logs: ${EXP_DIR}/  Summary: ${GRID_DIR}/"

i=0
for h in "${HEIGHTS[@]}"; do
  i=$((i + 1))
  name="${RUN_ID}_${JOINTS}_height${h}${STD_TAG}${TAG}"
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
