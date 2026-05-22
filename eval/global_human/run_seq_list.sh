#!/bin/bash

set -e

seq_list_file="eval/global_human/seq_list.txt"
run_name="eval"
save_replay=0
opt_selfpen=0
output_root="/work/courses/digital_human/team8/evaluations"

show_help() {
    cat <<EOF
Usage: $0 [options]

Options (all optional, both '--key value' and '--key=value' work):
  --seq_list <file>     tagged sequence list (default: $seq_list_file)
  --run_name <name>     suffix appended to the timestamped run dir
                        (default: $run_name)
  --output <dir>        parent dir for the run; the run lands at
                        <output>/<YYYY-MM-DD_HH-MM>_<run_name>/
                        (default: $output_root)
  --save_replay         write <sample>/replay.pkl for use with replay.py
                        (default: on)
  --no_save_replay      disable replay.pkl writing
  --opt_selfpen         run VolumetricSMPL post-process optimization on
                        SMPL-X poses (scope=all) before metric computation
                        (default: off)
  --no_opt_selfpen      disable selfpen post-process
  -h, --help            show this message

<seq_list.txt> lists tagged sequences, one per line:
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
        --opt_selfpen)     opt_selfpen=1; shift ;;
        --no_opt_selfpen)  opt_selfpen=0; shift ;;
        -h|--help)         show_help; exit 0 ;;
        *)
            echo "Unknown argument: $1"
            echo
            show_help
            exit 1
            ;;
    esac
done

if [ ! -f "$seq_list_file" ]; then
    echo "seq_list_file not found: $seq_list_file"
    echo
    show_help
    exit 1
fi

ckpt_name='human3r_672S'
model_weights="/work/courses/digital_human/team8/human3r/checkpoints/${ckpt_name}.pth"

ts="$(date +%Y-%m-%d_%H-%M)"
output_dir="${output_root%/}/${ts}_${run_name}"
echo "$output_dir"

extra_args=()
if [ "$save_replay" = "1" ]; then
    extra_args+=(--save_replay)
fi
if [ "$opt_selfpen" = "1" ]; then
    extra_args+=(--opt_selfpen --selfpen_scope all)
fi

accelerate launch --num_processes 1 --main_process_port 29551 eval/global_human/launch.py \
    --weights "$model_weights" \
    --output_dir "$output_dir" \
    --eval_dataset custom \
    --seq_list_file "$seq_list_file" \
    --size 512 \
    --reset_interval 50 \
    --use_ttt3r \
    "${extra_args[@]}"
    # --save
    # --vis
