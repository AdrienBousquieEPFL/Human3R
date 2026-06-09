#!/bin/bash

set -e

seq_list_file="eval/global_human/seq_list.txt"
run_name="eval"
save_replay=0
optimize=0
eval_hh_sdf=1
max_frames=""
eval_dataset="custom"
output_root="/work/courses/digital_human/team8/evaluations"
resume_dir=""
skip_existing=0
# Joint post-optimization weight passthroughs. Empty means "let launch.py use
# its default" (3e3 hh, 1e3 selfpen, 1e2 pose_prior, 1.0 transl_prior, 100
# iters, 5e-3 lr, 1e-6 converge_below). Override e.g. --opt_hh_weight 0 to
# disable just the humhum term, --opt_selfpen_weight 0 to disable selfpen.
opt_max_iters=""
opt_lr=""
opt_hh_weight=""
opt_selfpen_weight=""
opt_pose_prior_weight=""
opt_transl_prior_weight=""
opt_converge_below=""

show_help() {
    cat <<EOF
Usage: $0 [options]

Options (all optional, both '--key value' and '--key=value' work):
  --eval_dataset <name> launch.py --eval_dataset value. 'custom' (default)
                        reads sequences from --seq_list; named datasets
                        ('3dpw', 'emdb1', 'emdb2', 'rich') use their built-in
                        test split from metadata.py and ignore --seq_list.
  --seq_list <file>     tagged sequence list (default: $seq_list_file).
                        Only used with --eval_dataset custom.
  --run_name <name>     suffix appended to the timestamped run dir
                        (default: $run_name)
  --output <dir>        parent dir for the run; the run lands at
                        <output>/<YYYY-MM-DD_HH-MM>_<run_name>/
                        (default: $output_root)
  --save_replay         write <sample>/replay.pkl for use with replay.py
                        (default: off)
  --no_save_replay      disable replay.pkl writing
  --optimize            run joint post-optimization (human-human + self-
                        penetration) on SMPL-X poses before metric
                        computation. Both losses share one Adam loop; set
                        --opt_hh_weight 0 or --opt_selfpen_weight 0 to
                        disable either term independently (default: off).
  --no-optimize         alias for --no_optimize
  --no_optimize         disable post-optimization
  --eval_hh_sdf         compute the VolumetricSMPL-SDF-based human-human
                        intersection metrics (hh_sdf_*). On by default
                        (the volume is attached for the optimizer anyway).
  --no_eval_hh_sdf      disable the SDF-based hh metric
  --opt_max_iters <N>   max Adam iters per frame
  --opt_lr <f>          Adam learning rate
  --opt_hh_weight <f>   weight on human-human term (0 disables)
  --opt_selfpen_weight <f>      weight on per-body self-penetration term (0 disables)
  --opt_pose_prior_weight <f>   weight on 6D rotation prior
  --opt_transl_prior_weight <f> weight on L2 translation prior
  --opt_converge_below <f>      stop a frame's loop once (hh+selfpen) < this
  --max_frames <N>      truncate each sequence to the first N frames (smoke test)
  --resume_dir <dir>    reuse an existing run dir as --output_dir instead of
                        creating a fresh timestamped one. Combine with
                        --skip_existing to continue a partially-done run.
  --skip_existing       skip sequences whose <tag>__<seq>/summary.txt already
                        exists in the output dir.
  -h, --help            show this message

<seq_list.txt> lists tagged sequences, one per line (--eval_dataset custom):
    emdb:P2/19_indoor_walk_off_mvs
    video:GoodMornin1
Blank lines and '#' comments are ignored.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --seq_list)        seq_list_file="$2"; shift 2 ;;
        --seq_list=*)      seq_list_file="${1#*=}"; shift ;;
        --run_name)        run_name="$2"; shift 2 ;;
        --run_name=*)      run_name="${1#*=}"; shift ;;
        --output)          output_root="$2"; shift 2 ;;
        --output=*)        output_root="${1#*=}"; shift ;;
        --save_replay)     save_replay=1; shift ;;
        --no_save_replay)  save_replay=0; shift ;;
        --optimize)        optimize=1; shift ;;
        --no-optimize|--no_optimize)  optimize=0; shift ;;
        --eval_hh_sdf)     eval_hh_sdf=1; shift ;;
        --no_eval_hh_sdf)  eval_hh_sdf=0; shift ;;
        --opt_max_iters)            opt_max_iters="$2"; shift 2 ;;
        --opt_max_iters=*)          opt_max_iters="${1#*=}"; shift ;;
        --opt_lr)                   opt_lr="$2"; shift 2 ;;
        --opt_lr=*)                 opt_lr="${1#*=}"; shift ;;
        --opt_hh_weight)            opt_hh_weight="$2"; shift 2 ;;
        --opt_hh_weight=*)          opt_hh_weight="${1#*=}"; shift ;;
        --opt_selfpen_weight)       opt_selfpen_weight="$2"; shift 2 ;;
        --opt_selfpen_weight=*)     opt_selfpen_weight="${1#*=}"; shift ;;
        --opt_pose_prior_weight)    opt_pose_prior_weight="$2"; shift 2 ;;
        --opt_pose_prior_weight=*)  opt_pose_prior_weight="${1#*=}"; shift ;;
        --opt_transl_prior_weight)  opt_transl_prior_weight="$2"; shift 2 ;;
        --opt_transl_prior_weight=*) opt_transl_prior_weight="${1#*=}"; shift ;;
        --opt_converge_below)       opt_converge_below="$2"; shift 2 ;;
        --opt_converge_below=*)     opt_converge_below="${1#*=}"; shift ;;
        --max_frames)      max_frames="$2"; shift 2 ;;
        --max_frames=*)    max_frames="${1#*=}"; shift ;;
        --eval_dataset)    eval_dataset="$2"; shift 2 ;;
        --eval_dataset=*)  eval_dataset="${1#*=}"; shift ;;
        --resume_dir)      resume_dir="$2"; shift 2 ;;
        --resume_dir=*)    resume_dir="${1#*=}"; shift ;;
        --skip_existing)   skip_existing=1; shift ;;
        -h|--help)         show_help; exit 0 ;;
        *)
            echo "Unknown argument: $1"
            echo
            show_help
            exit 1
            ;;
    esac
done

# seq_list is only required for --eval_dataset custom; named datasets
# (3dpw, emdb1, emdb2, rich) read their sequences from metadata.py.
if [ "$eval_dataset" = "custom" ] && [ ! -f "$seq_list_file" ]; then
    echo "seq_list_file not found: $seq_list_file"
    echo
    show_help
    exit 1
fi

ckpt_name='human3r_672S'
model_weights="/work/courses/digital_human/team8/human3r/checkpoints/${ckpt_name}.pth"

if [ -n "$resume_dir" ]; then
    output_dir="${resume_dir%/}"
    if [ ! -d "$output_dir" ]; then
        echo "resume_dir does not exist: $output_dir"
        exit 1
    fi
else
    ts="$(date +%Y-%m-%d_%H-%M)"
    output_dir="${output_root%/}/${ts}_${run_name}"
fi
echo "$output_dir"

extra_args=()
if [ "$save_replay" = "1" ]; then
    extra_args+=(--save_replay)
fi
if [ "$optimize" = "1" ]; then
    extra_args+=(--optimize)
else
    extra_args+=(--no-optimize)
fi
if [ "$eval_hh_sdf" = "1" ]; then
    extra_args+=(--eval_hh_sdf)
fi
# Weight overrides: only forwarded if explicitly set on the command line.
# Empty values mean "use launch.py defaults".
[ -n "$opt_max_iters" ]            && extra_args+=(--opt_max_iters            "$opt_max_iters")
[ -n "$opt_lr" ]                   && extra_args+=(--opt_lr                   "$opt_lr")
[ -n "$opt_hh_weight" ]            && extra_args+=(--opt_hh_weight            "$opt_hh_weight")
[ -n "$opt_selfpen_weight" ]       && extra_args+=(--opt_selfpen_weight       "$opt_selfpen_weight")
[ -n "$opt_pose_prior_weight" ]    && extra_args+=(--opt_pose_prior_weight    "$opt_pose_prior_weight")
[ -n "$opt_transl_prior_weight" ]  && extra_args+=(--opt_transl_prior_weight  "$opt_transl_prior_weight")
[ -n "$opt_converge_below" ]       && extra_args+=(--opt_converge_below       "$opt_converge_below")
if [ -n "$max_frames" ]; then
    extra_args+=(--max_frames "$max_frames")
fi
if [ "$skip_existing" = "1" ]; then
    extra_args+=(--skip_existing)
fi

dataset_args=(--eval_dataset "$eval_dataset")
if [ "$eval_dataset" = "custom" ]; then
    dataset_args+=(--seq_list_file "$seq_list_file")
fi

accelerate launch --num_processes 1 --main_process_port 29551 eval/global_human/launch.py \
    --weights "$model_weights" \
    --output_dir "$output_dir" \
    "${dataset_args[@]}" \
    --size 512 \
    --reset_interval 50 \
    --use_ttt3r \
    "${extra_args[@]}"
    # --save
    # --vis
