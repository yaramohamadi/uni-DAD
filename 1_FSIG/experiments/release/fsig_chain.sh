#!/usr/bin/env bash
# Run the FSIG release jobs one after another on a single GPU.
# Usage: nohup bash 1_FSIG/experiments/release/fsig_chain.sh babies metfaces > chain.log 2>&1 &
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
  for mode in train eval; do
    log="$RUNS_ROOT/chain_${ds}_${mode}.log"
    echo "[chain] $(date -Is) start $ds $mode -> $log"
    bash 1_FSIG/experiments/release/fsig_release.sh "$ds" "$mode" > "$log" 2>&1
    rc=$?
    echo "[chain] $(date -Is) end $ds $mode rc=$rc"
    if [[ $rc -ne 0 ]]; then echo "[chain] stopping: $ds $mode failed"; exit $rc; fi
  done
done
echo "[chain] $(date -Is) all done"
