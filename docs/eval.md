# Datasets

We evaluate human reconstruction quality on 3 datasets listed below. Please download the datasets from their official sources.

- [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) 
- [EMDB](https://eth-ait.github.io/emdb/)
- [RICH](https://rich.is.tue.mpg.de/)

We follow [Multi-HMR](https://github.com/naver/multi-hmr) to prepare **3DPW** dataset, execute:

```bash
python -m eval.dataset.prepare_3dpw "create_annots()"
```
Processed 3DPW annotations will be saved to the `eval/global_human/annots/` directory.

We follow [GVHMR](https://github.com/zju3dv/GVHMR) to prepare **EMDB** dataset.

We follow [GVHMR](https://github.com/zju3dv/GVHMR) to prepare **RICH** dataset,
please download the following files and place them into the `eval/global_human/annots/RICH/` directory:
- SMPL Annotations: `hmr4d_support/rich_test_labels.pt` (via [GoogleDrive](https://drive.google.com/file/d/17fbG1IsN6DfF_KwYWR2FbNZFKvs9waVb/view?usp=drive_link))
- Camera Ground-Truth: `resource/cam2params.pt` (via [Github](https://github.com/zju3dv/GVHMR/blob/088caff492aa38c2d82cea363b78a3c65a83118f/hmr4d/dataset/rich/resource/cam2params.pt))

We also evaluate generic 3D reconstruction (camera Pose and video depth estimation), please follow [MonST3R](https://github.com/Junyi42/monst3r/blob/main/data/evaluation_script.md) and [Spann3R](https://github.com/HengyiWang/spann3r/blob/main/docs/data_preprocess.md) to download, and follow [TTT3R](https://github.com/Inception3D/TTT3R/blob/main/eval/eval.md) to prepare **TUM-dynamics** and **Bonn** datasets.


# Evaluation

### Human Reconstruction
Results will be saved to `eval_results/global_human/*`.

```bash
# You may need to change [--num_processes] to the number of your gpus

# Local human mesh reconstruction - evaluated on 3DPW, EMDB1
CUDA_VISIBLE_DEVICES=0 bash eval/global_human/run.sh

# Global human motion estimation - evaluated on EMDB2
CUDA_VISIBLE_DEVICES=0 bash eval/global_human/run_emdb2.sh

# Global human motion estimation - evaluated on RICH
CUDA_VISIBLE_DEVICES=0 bash eval/global_human/run_rich.sh
```

### Camera Pose Estimation
Results will be saved to `eval_results/relpose/*`.

```bash
CUDA_VISIBLE_DEVICES=0 bash eval/relpose/run.sh # You may need to change [--num_processes] to the number of your gpus and choose sequence length in datasets=('tum_1000')
```

### Video Depth Estimation
Results will be saved to `eval_results/video_depth/*`.

```bash
CUDA_VISIBLE_DEVICES=0 bash eval/video_depth/run.sh # You may need to change [--num_processes] to the number of your gpus and choose sequence length in datasets=('bonn_500')
```

# Post-Optimization & Penetration Evaluation (ours)

Our post-optimization is evaluated on its effect on **physical plausibility**.
Every run writes a per-sequence and an aggregate `summary.txt` that, in addition
to the standard accuracy metrics, reports:

- **Self-Penetration** (per human): `N-Collisions`, `N-Faces-Coll`, buffer/face
  fractions — colliding triangles *within* one body.
- **Human–Human Penetration** (per pair): `N-Collisions`, `N-Faces-Coll` —
  colliding triangles *between* people.
- **Human–Human SDF Penetration** (per frame): `Total Depth (mm)`,
  `Intersection Ratio %` — VolumetricSMPL signed-distance penetration.

> **Dependencies:** the `N-Collisions` / `N-Faces-Coll` metrics need
> **torch-mesh-isect** (see the install note in the [README](../README.md)); the
> SDF metrics need **VolumetricSMPL** (already installed for the demo). Pass
> `--no_eval_hh_sdf` to skip the SDF metric.

### A/B run: baseline vs. optimized

Run the eval twice into sibling folders — once `--no-optimize` (baseline = raw
Human3R) and once `--optimize` (our refinement) — then compare. The example uses
3DPW; swap `--eval_dataset` for `emdb1` / `emdb2` / `rich`, or use
`--eval_dataset custom --seq_list_file <file>` for a tagged list. The reported
numbers use `human3r_672S.pth` (download it as in the
[README](../README.md#download) / [inference.md](inference.md)).

```bash
PARENT=eval_results/global_human/ab_3dpw    # any output dir
CKPT=src/human3r_672S.pth                    # checkpoint you downloaded

# Baseline (no optimization)
accelerate launch --num_processes 1 --main_process_port 29551 \
    eval/global_human/launch.py --weights $CKPT --output_dir $PARENT/baseline \
    --eval_dataset 3dpw --size 512 --reset_interval 50 --use_ttt3r \
    --no-optimize --eval_hh_sdf

# Optimized (human-human + self-penetration losses)
accelerate launch --num_processes 1 --main_process_port 29551 \
    eval/global_human/launch.py --weights $CKPT --output_dir $PARENT/optimized \
    --eval_dataset 3dpw --size 512 --reset_interval 50 --use_ttt3r \
    --optimize --eval_hh_sdf

# Side-by-side comparison (baseline / optimized / Δ, with ✓/✗ per metric)
python scripts/compare_eval_summaries.py \
    $PARENT/baseline/summary.txt $PARENT/optimized/summary.txt
```

**Ablating a single loss term.** Both losses share one Adam loop; set a weight to
`0` to disable just that term: `--optimize --opt_selfpen_weight 0` (human–human
only) or `--optimize --opt_hh_weight 0` (self-penetration only). Other parameters:
`--opt_pose_prior_weight`, `--opt_transl_prior_weight`, `--opt_max_iters`,
`--opt_lr`.

### Convenience wrappers (cluster)

`eval/global_human/run_seq_list.sh` wraps the command above with defaults, and
`eval_compare_job.sh` is a SLURM submitter that runs the baseline + optimized
pair. **Note:** both hardcode team-cluster paths (the checkpoint under
`/work/courses/...` and `output_root`), so external users should prefer the
`accelerate launch` commands above, or edit those paths first.
