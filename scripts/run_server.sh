#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$(command -v "${TIMBRU_PYTHON:-python}")" || {
  printf 'Activate the Python environment or set TIMBRU_PYTHON to its executable.\n' >&2
  exit 1
}
phase="${1:-}"
case "$phase" in
  smoke|dev|eval) shift ;;
  *) printf 'Usage: bash scripts/run_server.sh smoke|dev|eval [--config PATH] [--manifest PATH] [runner options]\n' >&2; exit 2 ;;
esac
if [[ ! -x "$python_bin" ]]; then
  printf 'Python environment not found: %s\n' "$python_bin" >&2
  exit 1
fi
cd "$project_root"
export PATH="$(dirname -- "$python_bin"):$PATH"
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
run_id="${phase}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
run_dir="$project_root/outputs/$run_id"
mkdir -p "$project_root/outputs"
mkdir "$run_dir"
nohup "$python_bin" -u scripts/run_experiment.py --phase "$phase" --run-dir "$run_dir" "$@" \
  > "$run_dir/run.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$run_dir/pid"
printf 'Run directory: %s\nPID: %s\n' "$run_dir" "$(cat "$run_dir/pid")"
