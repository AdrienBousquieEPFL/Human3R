#!/bin/bash

set -e

seq_list_file="${1:-eval/global_human/seq_list.txt}"
run_name="${2:-eval}"

if [ ! -f "$seq_list_file" ]; then
    echo "seq_list_file not found: $seq_list_file"
    echo
    echo "Usage: $0 [seq_list.txt] [run_name]"
    echo "  defaults to eval/global_human/seq_list.txt and run_name=eval"
    echo
    echo "  <seq_list.txt> lists tagged sequences, one per line:"
    echo "    emdb:P2/19_indoor_walk_off_mvs"
    echo "    video:GoodMornin1"
    echo "  Blank lines and '#' comments are ignored."
    exit 1
fi

ckpt_name='human3r_672S'
model_weights="/work/courses/digital_human/team8/human3r/checkpoints/${ckpt_name}.pth"

ts="$(date +%Y-%m-%d_%H-%M)"
output_dir="/work/courses/digital_human/team8/evaluations/${ts}_${run_name}"
echo "$output_dir"

accelerate launch --num_processes 1 --main_process_port 29551 eval/global_human/launch.py \
    --weights "$model_weights" \
    --output_dir "$output_dir" \
    --eval_dataset custom \
    --seq_list_file "$seq_list_file" \
    --size 512 \
    --reset_interval 50 \
    --use_ttt3r
    # --save
    # --vis
