#!/usr/bin/env bash
# Kiosk launcher for the public-demo monitor: the dashboard server (if not up) + full-screen Firefox.
#   ./robot_imitation_glue/demo_dashboard/run_kiosk.sh [DISPLAY]   (default :0, the built-in screen; the HDMI monitor got :1)
# With the demo running --dashboard, the server is already spawned; this script only opens the browser.
set -euo pipefail
PORT="${DEMO_DASHBOARD_PORT:-8088}"
DISP="${1:-:0}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY="$HOME/robot-imitation-glue-volvo/.venv/bin/python"

if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
  echo "starting the dashboard server on :${PORT}"
  mkdir -p "$REPO/outputs/plugs"
  cd "$REPO"
  nohup setsid "$PY" -u -m robot_imitation_glue.demo_dashboard.serve --port "$PORT" \
    >> "$REPO/outputs/plugs/demo_dashboard.log" 2>&1 < /dev/null &
  for _ in $(seq 1 50); do curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null && break; sleep 0.3; done
fi

export DISPLAY="$DISP"
exec firefox --kiosk "http://127.0.0.1:${PORT}/"
