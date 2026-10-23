#!/usr/bin/env bash
# Run the corpus, one fresh `forge julia` process per system, then aggregate.
#
#   benchmark/corpus/run_corpus.sh OUT_PREFIX [--profile DIR] [SYSTEM ...]
#
# Writes OUT_PREFIX.json (aggregate), OUT_PREFIX.md (table) and OUT_PREFIX.d/ (per-system
# files and logs). Light systems run up to LIGHT_JOBS (default 8) at a time; the memory-heavy
# ones (HEAVY below) run one at a time, after the light ones. Before every launch the script
# waits until MemAvailable is at least MIN_AVAIL_GB (default 12). CORPUS_SCALE (see
# systems.jl) shrinks the heavy grids. Set LIGHT_JOBS=1 for the quietest timings.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="${CORPUS_PROJECT:-$here}"   # CORPUS_PROJECT: alternative environment (e.g. a masters stack)
prefix="$1"; shift
profile=""
if [ "${1:-}" = "--profile" ]; then profile="$2"; shift 2; fi
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  mapfile -t names < <(grep -o '^SYSTEMS\["[a-z0-9_]*"\]' "$here/systems.jl" | sed 's/SYSTEMS\["\(.*\)"\]/\1/')
fi
HEAVY=" heat3d_dirichlet brusselator2d brusselator2d_large grayscott2d_neumann "
light=(); heavy=()
for n in "${names[@]}"; do
  if [[ "$HEAVY" == *" $n "* ]]; then heavy+=("$n"); else light+=("$n"); fi
done
dir="$prefix.d"
mkdir -p "$dir"
export here project dir profile
export MIN_AVAIL_KB=$(( ${MIN_AVAIL_GB:-12} * 1024 * 1024 ))

run_one() {
  while [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -lt "$MIN_AVAIL_KB" ]; do sleep 10; done
  # Julia's profiler segfaults now and then (exit 139); retry, resuming the profile pass.
  for attempt in $(seq "${CORPUS_ATTEMPTS:-4}"); do
    if [ $attempt -gt 1 ]; then export CORPUS_RETRY=1; fi
    forge julia --project="$project" "$here/run_system.jl" "$1" "$dir/$1.json" ${profile:+"$profile"} >> "$dir/$1.log" 2>&1 && return
  done
  echo "FAILED $1 (see $dir/$1.log)"
}
export -f run_one

[ ${#light[@]} -gt 0 ] && printf '%s\n' "${light[@]}" | xargs -P "${LIGHT_JOBS:-8}" -I{} bash -c 'run_one {}'
for n in "${heavy[@]}"; do run_one "$n"; done
forge julia --project="$project" "$here/aggregate.jl" "$dir" "$prefix.json" "$prefix.md"
