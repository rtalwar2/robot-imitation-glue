#!/bin/bash
# resume_gpulab.sh <run>   resume a GPULab training run from its last checkpoint (lerobot --resume=true; the data
# order and optimizer/scheduler state resume exactly). Needs a running gateway (see submit_gpulab.sh).
# The job runs the plug entry point (/project_ghent/plugs/start_plugs_training.sh) with --resume=true added, via
# /project_ghent/wipe_force_sim/resume_training.sh (uploaded by this script), on <run>'s
# checkpoints/last/pretrained_model/train_config.json.
# Used 2026-11-18 for wf_c_100: its node (gpulab13A) lost its GPU at step ~105k (CUDA unspecified launch failure).
set -eo pipefail
[ -n "$GW_HOST" ] && [ -n "$GW_PORT" ] || { echo "GW_HOST/GW_PORT not set -- start a gateway first"; exit 1; }
RUN="$1"; HERE=$(cd "$(dirname "$0")" && pwd); G=$HERE/generated; mkdir -p "$G"
PG=/project_ghent/wipe_force_sim
P="$HOME/Downloads/login_ilabt_imec_be_rtalwar@ugent.be.pem"; export GPULAB_CERT="$P"
R() { ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -i "$P" -p $GW_PORT -o ProxyCommand="ssh -o BatchMode=yes -o IdentitiesOnly=yes -i '$P' fffrtalwaru@bastion.ilabt.imec.be -W %h:%p" root@$GW_HOST "$@" 2>&1 | { grep -v -E 'ksshaskpass|QDBus' || true; }; }
GPU_MODELS=${GPU_MODELS:-'["5090", "H200 NVL", "A40"]'}
R "cat > $PG/resume_training.sh && chmod a+rx $PG/resume_training.sh" <<'SH'
#!/bin/bash
# resume_training.sh <run>: start_plugs_training.sh with --resume=true, from the run's last checkpoint
set -eo pipefail
sed 's|lerobot-train --config_path="$1"|lerobot-train --config_path="$1" --resume=true|' \
  /project_ghent/plugs/start_plugs_training.sh > /tmp/resume_plugs_training.sh
grep -q -- '--resume=true' /tmp/resume_plugs_training.sh || { echo "could not add --resume=true"; exit 1; }
exec bash /tmp/resume_plugs_training.sh lerobot /project_ghent/wipe_force_sim/outputs/$1/checkpoints/last/pretrained_model/train_config.json
SH
echo "resuming $RUN from: $(R "readlink $PG/outputs/$RUN/checkpoints/last")"
cat > $G/job_${RUN}_resume.json <<JSON
{
  "name": "${RUN}_resume",
  "request": {
    "docker": {
      "image": "ramantalwarnr2/mt-lerobot:py312-cu128",
      "command": "bash $PG/resume_training.sh $RUN",
      "environment": {}, "portMappings": [],
      "storage": [{"hostPath": "/project_ghent", "containerPath": "/project_ghent"}]
    },
    "resources": {"gpus": 1, "gpuModel": $GPU_MODELS, "cpus": 6, "cpuMemoryGb": 32},
    "scheduling": {"maxDuration": "3 days", "minDuration": "1 day"},
    "extra": {"emailOnEnd": ["raman.talwar@ugent.be"]}
  }
}
JSON
~/.local/bin/gpulab-cli submit --project phd-raman-talwar < $G/job_${RUN}_resume.json
