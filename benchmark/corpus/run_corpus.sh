#!/usr/bin/env bash
# Run the whole corpus, one fresh `forge julia` process per system, then aggregate.
#
#   benchmark/corpus/run_corpus.sh OUT_PREFIX [--profile DIR] [SYSTEM ...]
#
# Writes OUT_PREFIX.json (aggregate), OUT_PREFIX.md (table) and OUT_PREFIX.d/ (per-system
# files and logs). At most JOBS (default 6) systems run at once, so timings are not
# distorted by CPU oversubscription; set JOBS=1 for the quietest numbers.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$here"
prefix="$1"; shift
profile=""
if [ "${1:-}" = "--profile" ]; then profile="$2"; shift 2; fi
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  mapfile -t names < <(grep -o '^SYSTEMS\["[a-z0-9_]*"\]' "$here/systems.jl" | sed 's/SYSTEMS\["\(.*\)"\]/\1/')
fi
dir="$prefix.d"
mkdir -p "$dir"
export here project dir profile
printf '%s\n' "${names[@]}" | xargs -P "${JOBS:-6}" -I{} bash -c \
  'forge julia --project="$project" "$here/run_system.jl" {} "$dir/{}.json" ${profile:+"$profile"} > "$dir/{}.log" 2>&1 || echo "FAILED {} (see $dir/{}.log)"'
forge julia --project="$project" "$here/aggregate.jl" "$dir" "$prefix.json" "$prefix.md"
