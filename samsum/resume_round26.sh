#!/usr/bin/env bash
# Resume the Round 26 pipeline in the background. Finished steps and finished
# simulation cells are skipped; the compute budget continues from budget.json.
# Pass --retry-failed to clear markers of steps recorded as failed or partial.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/${ROUND26_OUT:-outputs/samsum/round26}"
if [[ "${1:-}" == "--retry-failed" && -f "$OUT/failed_steps.txt" ]]; then
  while read -r n _; do [[ -n "$n" ]] && rm -f "$OUT/stages/${n}_"*.done; done < "$OUT/failed_steps.txt"
fi
exec bash "$ROOT/samsum/run_round26.sh"
