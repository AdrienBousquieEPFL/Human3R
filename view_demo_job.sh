#!/bin/bash
#SBATCH --job-name=cluster-tunnel
#SBATCH --account=digital_human_jobs
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/slurm_output__%x-%j.out
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=afairley@proton.me
#SBATCH --gpus=2080ti:1
#SBATCH --mem=36G

# Loads a scene.pkl saved by demo.py --save_scene and serves it through the
# viser viewer on a port that the local 'cluster-tunnel' alias forwards to.
# Job-name 'cluster-tunnel' is mandatory -- the laptop side looks it up by name.
#
# Usage:
#   sbatch --export=ALL,OUT_DIR=/work/scratch/afairley/runs/GoodMornin1_opt view_demo_job.sh
#
# OUT_DIR must contain scene.pkl. After the refactor scene.pkl already bundles
# both baseline and optimized SMPL verts, so a plain replay.py with
# --compare_initial_smpl shows the overlay -- no separate opt_dir needed.
#
# Optional env overrides: VIS_PORT (default 8080).

set -euo pipefail
set -x

echo "HOST: $(hostname)"
echo "STARTING AT $(date)"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate digihum

cd "$HOME/Human3R"

if [[ -z "${OUT_DIR:-}" ]]; then
    echo "ERROR: set OUT_DIR via --export=ALL,OUT_DIR=..."
    exit 1
fi
if [[ ! -f "${OUT_DIR}/scene.pkl" ]]; then
    echo "ERROR: missing ${OUT_DIR}/scene.pkl (run validate_demo_job.sh first with --save_scene)."
    exit 1
fi

VIS_PORT="${VIS_PORT:-8080}"
echo "OUT_DIR:  $OUT_DIR"
echo "VIS_PORT: $VIS_PORT"

# Launch the viser viewer in the background. Binds to localhost:$VIS_PORT on
# this compute node; the cluster-tunnel sshd below forwards laptop traffic to it.
PYTHONPATH=src python -u replay.py \
    --scene "${OUT_DIR}/scene.pkl" \
    --port "$VIS_PORT" \
    --device cpu \
    --compare_initial_smpl &

VIS_PID=$!
echo "Viser PID: $VIS_PID"
echo "Once connected, view at: http://localhost:${VIS_PORT}"
echo "Port-forward with: ssh -L ${VIS_PORT}:localhost:${VIS_PORT} cluster-tunnel"

# --- cluster-tunnel SSH server ----------------------------------------------
# Keeps the job alive and advertises its port via the job's SLURM Comment so
# the local 'cluster-tunnel' alias can find it. Lifted verbatim from
# humhum_vis_job.sh -- this is the team's established pattern.
TUNNEL_HOME="$HOME/.config/cluster-tunnel"
TUNNEL_CACHE="$HOME/.cache/cluster-tunnel"

mkdir -p "$TUNNEL_HOME" "$TUNNEL_CACHE"
chmod 700 "$TUNNEL_HOME" "$TUNNEL_CACHE"

if [ ! -f "$TUNNEL_HOME/ssh_host_ed25519_key" ]; then
    cluster-tunnel config >/dev/null
fi

PORT="$(
    python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)"

scontrol update "JobId=$SLURM_JOB_ID" "Comment=$PORT"

SETENV="$(
    env | awk -F= '
        /^(CUDA|SLURM|NVIDIA)/ { print }
        /^PATH=/ { print }
        /^LD_LIBRARY_PATH=/ { print }
    ' | while IFS='=' read -r key value; do
        case "$value" in
            *[!A-Za-z0-9_.,:\/@%+=-]*)
                ;;
            *)
                printf '%s=%s ' "$key" "$value"
                ;;
        esac
    done | sed 's/[[:space:]]*$//'
)"

echo "Starting cluster tunnel on $(hostname -s):$PORT"

ARGS=(
    -D -e
    -p "$PORT"
    -f /dev/null
    -o "PidFile=$TUNNEL_CACHE/sshd.pid"
    -o "PrintLastLog=no"
    -o "PasswordAuthentication=no"
    -o "KbdInteractiveAuthentication=no"
    -o "Subsystem=sftp /usr/lib/openssh/sftp-server"
    -h "$TUNNEL_HOME/ssh_host_ed25519_key"
)

if [ -n "$SETENV" ]; then
    ARGS+=(-o "SetEnv=$SETENV")
fi

exec /usr/sbin/sshd "${ARGS[@]}"
