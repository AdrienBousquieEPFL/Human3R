#!/bin/bash
#SBATCH --job-name=eval-compare
#SBATCH --account=digital_human_jobs
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/slurm_output__%x-%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=afairley@proton.me
#SBATCH --gpus=2080ti:1
#SBATCH --mem=48G
#SBATCH --exclude=studgpu-node21,studgpu-node29

# Generic A/B eval runner for the post_optimization refactor.
#
# Required env (--export=ALL,...):
#   OPT=baseline|optimized       which condition to run
#
# Optional env:
#   EVAL_DATASET=custom|emdb2|3dpw|emdb1|rich   (default: custom -> uses seq_list)
#   SEQ_LIST=eval/global_human/seq_list.txt     (default; ignored unless custom)
#   RUN_NAME=eval                               (default; the timestamped output
#                                                dir is <ts>_<RUN_NAME>/<OPT>/)
#   OUTPUT_ROOT=/work/courses/digital_human/team8/evaluations  (default)
#   MAX_FRAMES=                                 (smoke test; truncates each seq)
#   RESUME_DIR=                                 (continue a prior run)
#   EVAL_HH_SDF=0|1                             (also compute VSMPL-SDF hh metric)
#   EXTRA_OPT_FLAGS="--opt_hh_weight 0"         (free-form extras passed to
#                                                run_seq_list.sh, e.g. to disable
#                                                one term or override weights)
#
# Examples:
#   # A/B on the smoke seq_list
#   sbatch --export=ALL,OPT=baseline,RUN_NAME=smoke_ab,SEQ_LIST=eval/global_human/seq_list_smoke.txt eval_compare_job.sh
#   sbatch --export=ALL,OPT=optimized,RUN_NAME=smoke_ab,SEQ_LIST=eval/global_human/seq_list_smoke.txt eval_compare_job.sh
#
#   # selfpen-only on EMDB2 (disable humhum term since EMDB is single-person anyway)
#   sbatch --export=ALL,OPT=optimized,EVAL_DATASET=emdb2,RUN_NAME=emdb2_selfpen,EXTRA_OPT_FLAGS='--opt_hh_weight 0' eval_compare_job.sh
#
# Output layout (the timestamp is shared across OPT=baseline and OPT=optimized
# IF you submit them within the same minute; otherwise each gets its own
# timestamp -- pass RESUME_DIR explicitly if you need them to share a parent):
#   <OUTPUT_ROOT>/<YYYY-MM-DD_HH-MM>_<RUN_NAME>/<OPT>/
#       <tag>__<seq>/summary.txt        per-sequence
#       summary.txt                     top-level rollup

set -euo pipefail
set -x

echo "HOST: $(hostname)"
echo "STARTING AT $(date)"

. /etc/profile.d/modules.sh
module add cuda/12.4

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate digihum

cd "$HOME/Human3R"

# Reduce CUDA fragmentation; mitigates OOMs on long 3DPW sequences.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OPT="${OPT:?must set OPT=baseline|optimized}"
EVAL_DATASET="${EVAL_DATASET:-custom}"
SEQ_LIST="${SEQ_LIST:-eval/global_human/seq_list.txt}"
RUN_NAME="${RUN_NAME:-eval}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/work/courses/digital_human/team8/evaluations}"
MAX_FRAMES="${MAX_FRAMES:-}"
RESUME_DIR="${RESUME_DIR:-}"
EVAL_HH_SDF="${EVAL_HH_SDF:-0}"
EXTRA_OPT_FLAGS="${EXTRA_OPT_FLAGS:-}"

case "$OPT" in
    baseline)   OPT_FLAGS=(--no-optimize) ;;
    optimized)  OPT_FLAGS=(--optimize)    ;;
    *) echo "ERROR: OPT must be baseline|optimized, got: $OPT"; exit 1 ;;
esac

# Lay the two conditions out as siblings under one timestamped parent so that
# scripts/compare_eval_summaries.py can point at both. Each sbatch invocation
# computes its own timestamp; pass RESUME_DIR=<existing-parent> if you need
# the baseline + optimized halves to share a single parent.
if [ -n "$RESUME_DIR" ]; then
    parent="${RESUME_DIR%/}"
else
    ts="$(date +%Y-%m-%d_%H-%M)"
    parent="${OUTPUT_ROOT%/}/${ts}_${RUN_NAME}"
fi
output_dir="${parent}/${OPT}"
mkdir -p "$output_dir"

echo "OPT:         $OPT"
echo "EVAL_DATASET:$EVAL_DATASET"
echo "SEQ_LIST:    $SEQ_LIST"
echo "OUTPUT:      $output_dir"

DATASET_FLAGS=(--eval_dataset "$EVAL_DATASET")
if [ "$EVAL_DATASET" = "custom" ]; then
    DATASET_FLAGS+=(--seq_list "$SEQ_LIST")
fi

EXTRA=()
[ -n "$MAX_FRAMES" ]  && EXTRA+=(--max_frames "$MAX_FRAMES")
[ "$EVAL_HH_SDF" = "1" ] && EXTRA+=(--eval_hh_sdf)
# shellcheck disable=SC2206  -- splitting EXTRA_OPT_FLAGS on whitespace is intentional
EXTRA_OPT=($EXTRA_OPT_FLAGS)

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src bash eval/global_human/run_seq_list.sh \
    "${DATASET_FLAGS[@]}" \
    --run_name "$OPT" \
    --output "$parent" \
    --resume_dir "$output_dir" \
    --skip_existing \
    "${OPT_FLAGS[@]}" \
    "${EXTRA[@]}" \
    "${EXTRA_OPT[@]}"

echo "FINISHED $(date)"
echo "Output:    $output_dir"
echo "Compare:   python scripts/compare_eval_summaries.py ${parent}/baseline/summary.txt ${parent}/optimized/summary.txt"
