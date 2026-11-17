#!/bin/bash
# submit_gpulab.sh <run>   e.g. wf_100, wf_c_100, wf_imp_100, wf_imp_c_100 (configs/<run>.json from make_configs.py)
# Uploads the run's dataset + config to /project_ghent/wipe_force_sim and submits the GPULab training job, run by the
# plug pipeline's entry point (/project_ghent/plugs/start_plugs_training.sh lerobot <config>: the plugs lerobot fork
# copy, which has relative_actions_reference_key). Needs a running upload gateway (gpulab skill, bottle/gateway.sh):
#   eval "$(bash ~/.claude/skills/gpulab/bottle/gateway.sh)"
set -eo pipefail
[ -n "$GW_HOST" ] && [ -n "$GW_PORT" ] || { echo "GW_HOST/GW_PORT not set -- start a gateway first"; exit 1; }
RUN="$1"; HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE"); G=$HERE/generated; mkdir -p "$G"
PG=/project_ghent/wipe_force_sim
P="$HOME/Downloads/login_ilabt_imec_be_rtalwar@ugent.be.pem"; export GPULAB_CERT="$P"
R() { ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -i "$P" -p $GW_PORT -o ProxyCommand="ssh -o BatchMode=yes -o IdentitiesOnly=yes -i '$P' fffrtalwaru@bastion.ilabt.imec.be -W %h:%p" root@$GW_HOST "$@" 2>&1 | { grep -v -E 'ksshaskpass|QDBus' || true; }; }
# 2026-11-17: everything but the 4090 node (cluster 5, CPU-starved) was booked; the small 320x180 images decode
# cheaply, so 6 CPUs and the 4090 are accepted.
GPU_MODELS=${GPU_MODELS:-'["H200 NVL", "5090", "PRO 6000", "A40", "5080", "PRO 4500", "4090"]'}
CPUS=${CPUS:-6}
CFG=$HERE/configs/$RUN.json; [ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
DS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset']['repo_id'])" "$CFG")
python3 - "$CFG" "$G/$RUN.json" "$PG" <<'PY'
import json, sys
c, pg = json.load(open(sys.argv[1])), sys.argv[3]
c["dataset"]["root"] = f"{pg}/datasets/{c['dataset']['repo_id']}"
c["output_dir"] = f"{pg}/outputs/{c['job_name']}"
c["num_workers"] = 6
json.dump(c, open(sys.argv[2], "w"), indent=2)
print("config:", c["dataset"]["root"], "->", c["output_dir"], "| steps", c["steps"], "| action", c["policy"]["output_features"]["action"]["shape"])
PY
R "mkdir -p $PG/configs $PG/datasets $PG/outputs && chmod a+rwX $PG $PG/configs $PG/datasets $PG/outputs"
# Never overwrite a dataset in place: a running job reading it dies with "Stale file handle" (bottle, 2026-10-15).
if [ "$(R "test -d $PG/datasets/$DS && echo EXISTS")" = EXISTS ]; then
  echo "dataset $DS already on /project_ghent, not re-uploading"
else
  (cd $REPO/datasets/wipe_force_sim && tar cf - --exclude=images $DS) | R "tar xf - -C $PG/datasets && chmod -R a+rwX $PG/datasets/$DS"
  echo "uploaded $DS: $(R "du -sh $PG/datasets/$DS | cut -f1")"
fi
tar czf - -C $G $RUN.json | R "tar xzf - -C $PG/configs && chmod a+rw $PG/configs/*"
cat > $G/job_$RUN.json <<JSON
{
  "name": "$RUN",
  "request": {
    "docker": {
      "image": "ramantalwarnr2/mt-lerobot:py312-cu128",
      "command": "bash /project_ghent/plugs/start_plugs_training.sh lerobot $PG/configs/$RUN.json",
      "environment": {}, "portMappings": [],
      "storage": [{"hostPath": "/project_ghent", "containerPath": "/project_ghent"}]
    },
    "resources": {"gpus": 1, "gpuModel": $GPU_MODELS, "cpus": $CPUS, "cpuMemoryGb": 32},
    "scheduling": {"maxDuration": "3 days", "minDuration": "1 day"},
    "extra": {"emailOnEnd": ["raman.talwar@ugent.be"]}
  }
}
JSON
~/.local/bin/gpulab-cli submit --project phd-raman-talwar < $G/job_$RUN.json
