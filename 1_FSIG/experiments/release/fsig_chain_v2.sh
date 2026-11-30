#!/usr/bin/env bash
# Run v2 FSIG release jobs one after another. Usage: nohup bash 1_FSIG/experiments/release/fsig_chain_v2.sh babies metfaces &
set -uo pipefail
# activate the FSIG env if conda is available (CONDA_ENV=unidad by default)
# conda is often not on PATH in non-interactive shells (nohup / cron): look in the usual places
if ! command -v conda >/dev/null 2>&1; then
  for c in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda; do
    [[ -f "$c/etc/profile.d/conda.sh" ]] && { source "$c/etc/profile.d/conda.sh"; break; }
  done
fi
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)"; conda activate "${CONDA_ENV:-unidad}"; fi
command -v torchrun >/dev/null 2>&1 || { echo "[chain] torchrun not found: activate the FSIG environment first"; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"   # repo root
RUNS_ROOT="${RUNS_ROOT:-$REPO/1_FSIG/checkpoint_path}"
cd "$REPO"
for ds in "$@"; do
  log="$RUNS_ROOT/chain_v2_${ds}.log"
  echo "[chain] $(date -Is) start $ds -> $log"
  bash 1_FSIG/experiments/release/fsig_release_v2.sh "$ds" > "$log" 2>&1
  rc=$?
  echo "[chain] $(date -Is) end $ds rc=$rc"
  [[ $rc -ne 0 ]] && { echo "[chain] stopping: $ds failed"; exit $rc; }
done
echo "[chain] $(date -Is) all done"
