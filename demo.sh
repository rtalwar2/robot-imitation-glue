#!/usr/bin/env bash
# The never-ending Volvo demo (Atlas volvo-demo next step 0a0): ./demo.sh
# Starts the fingertip publisher, dashboard server, kiosk and Rerun server (demo_loop keeps them up), then loops:
# tray -> pick -> that type's locked recipe -> stick back -> tray. Ctrl-C: stop after this plug; twice: stop now.
set -u
cd "$(dirname "$(readlink -f "$0")")"
export HF_HUB_OFFLINE=1
# fds: the default soft limit 1024 ran out in the dashboard (2026-12-14); the hard limit is 524288, no sudo needed
ulimit -Sn 65536 2>/dev/null || true
LOG=outputs/plugs/demo
mkdir -p "$LOG"

if pgrep -f "plugs\.demo_loop" > /dev/null; then
  echo "the demo already runs (pid $(pgrep -f 'plugs\.demo_loop' | tr '\n' ' ')): stop it first (Ctrl-C in its terminal)"
  exit 1
fi
if pgrep -f "plugs\.plug_tool_insert" > /dev/null; then
  echo "a plug_tool_insert run is going (pid $(pgrep -f 'plugs\.plug_tool_insert' | tr '\n' ' ')): let it finish or stop it first"
  exit 1
fi

# fresh services: demo_loop starts them again within seconds
PATTERNS=("plugs\.finger_ipc publish" "demo_dashboard\.serve" "firefox --kiosk --no-remote --profile")
for p in "${PATTERNS[@]}"; do pkill -f "$p"; done
sleep 3
for p in "${PATTERNS[@]}"; do pkill -9 -f "$p"; done  # the dashboard server waits for the kiosk's open stream

# logs over 50 MB start empty (the dashboard log once reached 17.7 GB of "waiting for writer" lines)
for f in outputs/plugs/demo_dashboard.log "$LOG/supervisor.log"; do
  size=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$size" -gt $((50 * 1024 * 1024)) ]; then
    echo "$f was $((size / 1024 / 1024)) MB: truncated"
    : > "$f"
  fi
done

# the screen stays on during the demo (no blanking, lock or banners)
RUN=/run/user/$(id -u)
if [ -S "$RUN/bus" ]; then
  export DBUS_SESSION_BUS_ADDRESS=unix:path=$RUN/bus
  gsettings set org.gnome.desktop.session idle-delay 0
  gsettings set org.gnome.desktop.screensaver lock-enabled false
  gsettings set org.gnome.desktop.notifications show-banners false
fi

while true; do
  .venv/bin/python -u -m robot_imitation_glue.ur5station.plugs.demo_loop "$@" 2>&1 | tee -ia "$LOG/supervisor.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] && break
  echo "demo_loop exited with $rc: starting it again in 5 s (Ctrl-C: stop)"
  sleep 5 || break
done
