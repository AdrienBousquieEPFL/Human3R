#!/bin/bash
#SBATCH --job-name=validate-demo
#SBATCH --account=digital_human_jobs
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/slurm_output__%x-%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=afairley@proton.me
#SBATCH --gpus=2080ti:1
#SBATCH --mem=48G
#SBATCH --exclude=studgpu-node21

# Runs demo.py twice on examples/GoodMornin1.mp4 (once with --no-optimize, once
# with --optimize) to validate the post_optimization refactor. Each run saves
# per-frame artifacts AND a scene.pkl bundle so view_demo_job.sh can launch the
# viewer afterwards without re-running inference.
#
# Outputs (on /work/scratch — home has no space):
#   /work/scratch/afairley/runs/GoodMornin1_no_opt/
#       (smpl_baseline/ only, no smpl_optimized/)
#   /work/scratch/afairley/runs/GoodMornin1_opt/
#       (smpl_baseline/ + smpl_optimized/, viewer overlay enabled)

set -euo pipefail
set -x

echo "HOST: $(hostname)"
echo "STARTING AT $(date)"

. /etc/profile.d/modules.sh
module add cuda/12.4

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate digihum

cd "$HOME/Human3R"

OUT_BASE="/work/scratch/afairley/runs"
mkdir -p "$OUT_BASE"

COMMON_ARGS=(
    --model_path src/human3r_672S.pth
    --size 512
    --seq_path examples/GoodMornin1.mp4
    --subsample 1
    --use_ttt3r
    --vis_threshold 2
    --downsample_factor 1
    --reset_interval 100
    --save
    --save_scene
    --no_viewer
)

echo "=== Pass 1/2: --no-optimize ==="
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u demo.py \
    "${COMMON_ARGS[@]}" \
    --no-optimize \
    --output_dir "${OUT_BASE}/GoodMornin1_no_opt"

echo "=== Pass 2/2: --optimize ==="
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u demo.py \
    "${COMMON_ARGS[@]}" \
    --optimize \
    --output_dir "${OUT_BASE}/GoodMornin1_opt"

echo "=== Output check ==="
ls -la "${OUT_BASE}/GoodMornin1_no_opt/" "${OUT_BASE}/GoodMornin1_opt/" || true
echo "no_opt smpl_baseline  frames: $(ls "${OUT_BASE}/GoodMornin1_no_opt/smpl_baseline"  2>/dev/null | wc -l)"
echo "opt    smpl_baseline  frames: $(ls "${OUT_BASE}/GoodMornin1_opt/smpl_baseline"     2>/dev/null | wc -l)"
echo "opt    smpl_optimized frames: $(ls "${OUT_BASE}/GoodMornin1_opt/smpl_optimized"    2>/dev/null | wc -l)"

echo "FINISHED AT $(date)"
