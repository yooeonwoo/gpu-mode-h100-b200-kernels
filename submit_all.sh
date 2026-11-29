#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

case "${1:-}" in
  --dry-run) dry_run=true ;;
  '') dry_run=false ;;
  *) echo "Usage: $0 [--dry-run]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "Usage: $0 [--dry-run]" >&2; exit 2; fi

cli="${POPCORN_CLI:-popcorn}"
if [[ -z "${POPCORN_CLI:-}" ]] && ! command -v popcorn >/dev/null 2>&1; then
  if command -v popcorn-cli >/dev/null 2>&1; then cli=popcorn-cli
  else cli="$HOME/.local/bin/popcorn-cli"; fi
fi
for mode in test benchmark leaderboard; do
  for board in histogram_v2 prefixsum_v2 grayscale_v2; do
    file="submissions/$board/submission.py"
    cmd=("$cli" submit --no-tui --mode "$mode" "$file")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ $dry_run == false ]]; then "${cmd[@]}"; fi
  done
done
