#!/usr/bin/env bash
# usage: repro/run_all.sh [method ...]   (default: every repro/<method>/ with a run.sh)
# a failing method is logged and skipped, the batch continues
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
echo "logs: $PWD/logs"

if [ $# -gt 0 ]; then methods=("$@"); else methods=($(ls -d */ | tr -d / | grep -v logs)); fi

for m in "${methods[@]}"; do
  if [ ! -f "$m/run.sh" ]; then
    echo "[$(date +%T)] $m skipped: no $PWD/$m/run.sh"
    continue
  fi
  log="logs/$m.log"
  echo "[$(date +%T)] $m -> $log"
  if (bash "$m/setup.sh" && bash "$m/run.sh") > "$log" 2>&1; then
    echo "[$(date +%T)] $m OK"
  else
    echo "[$(date +%T)] $m FAILED (exit $?), see $log"
    echo "{\"status\": \"blocked\", \"reason\": \"script failed, see logs/$m.log\"}" > "$m/result_failed.json"
  fi
done
