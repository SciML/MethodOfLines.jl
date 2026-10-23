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
#
# Admission is serialised under a lock and each admitted run reserves an estimate
# (LIGHT_GB, default 4; HEAVY_GB, default 10) that later admissions subtract from MemAvailable,
# and the gate is re-checked before every retry. Exit status is non-zero, and nothing is
# aggregated, if any system fails all its attempts or leaves no result file.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="${CORPUS_PROJECT:-$here}"   # CORPUS_PROJECT: alternative environment (e.g. a masters stack)
prefix="$1"; shift
profile=""
if [ "${1:-}" = "--profile" ]; then profile="$2"; shift 2; fi
mapfile -t known < <(grep -o '^SYSTEMS\["[a-z0-9_]*"\]' "$here/systems.jl" | sed 's/SYSTEMS\["\(.*\)"\]/\1/')
names=("$@")
[ ${#names[@]} -eq 0 ] && names=("${known[@]}")
for n in "${names[@]}"; do
  [[ " ${known[*]} " == *" $n "* ]] || { echo "unknown system '$n'; known: ${known[*]}" >&2; exit 2; }
done
HEAVY=" heat3d_dirichlet brusselator2d brusselator2d_large grayscott2d_neumann "
light=(); heavy=()
for n in "${names[@]}"; do
  if [[ "$HEAVY" == *" $n "* ]]; then heavy+=("$n"); else light+=("$n"); fi
done
dir="$prefix.d"
mkdir -p "$dir"
# Without CORPUS_RETRY (resume mode) a stale result or failure marker must not survive into this run.
for n in "${names[@]}"; do
  rm -f "$dir/$n.failed"
  [ -n "${CORPUS_RETRY:-}" ] || rm -f "$dir/$n.json"
done
export here project dir profile HEAVY
export MIN_AVAIL_KB=$(( ${MIN_AVAIL_GB:-12} * 1024 * 1024 ))
export LIGHT_KB=$(( ${LIGHT_GB:-4} * 1024 * 1024 )) HEAVY_KB=$(( ${HEAVY_GB:-10} * 1024 * 1024 ))

# Block until MemAvailable minus the reservations of running systems leaves MIN_AVAIL_GB free,
# then reserve this system's estimate (released by release()). The check and the reservation
# happen under one lock so concurrent workers cannot all pass the same check.
admit() {
  local need=$LIGHT_KB reserved avail
  [[ "$HEAVY" == *" $1 "* ]] && need=$HEAVY_KB
  while true; do
    exec 9> "$dir/.admit.lock"; flock 9
    reserved=$(cat "$dir"/.resv.* 2>/dev/null | awk '{s+=$1} END {print s+0}')
    avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    if [ $(( avail - reserved - need )) -ge "$MIN_AVAIL_KB" ]; then
      echo "$need" > "$dir/.resv.$1"; exec 9>&-; return
    fi
    exec 9>&-; sleep 10
  done
}
release() { rm -f "$dir/.resv.$1"; }

run_one() {
  local name=$1 attempt
  # Julia's profiler segfaults now and then (exit 139); retry, resuming the profile pass.
  for attempt in $(seq "${CORPUS_ATTEMPTS:-4}"); do
    admit "$name"
    local retry_env=()
    [ "$attempt" -gt 1 ] && retry_env=(CORPUS_RETRY=1)
    if env "${retry_env[@]}" forge julia --project="$project" "$here/run_system.jl" "$name" "$dir/$name.json" ${profile:+"$profile"} >> "$dir/$name.log" 2>&1; then
      release "$name"; return 0
    fi
    release "$name"
  done
  echo "FAILED $name (see $dir/$name.log)" >&2
  touch "$dir/$name.failed"
  return 1
}
export -f admit release run_one

fail=0
if [ ${#light[@]} -gt 0 ]; then
  printf '%s\n' "${light[@]}" | xargs -d '\n' -n1 -P "${LIGHT_JOBS:-8}" bash -c 'run_one "$1"' _ || fail=1
fi
for n in "${heavy[@]}"; do run_one "$n" || fail=1; done
for n in "${names[@]}"; do
  [ -f "$dir/$n.json" ] && [ ! -f "$dir/$n.failed" ] || { echo "missing result for $n" >&2; fail=1; }
done
if [ $fail -ne 0 ]; then echo "corpus incomplete; not aggregating" >&2; exit 1; fi
forge julia --project="$project" "$here/aggregate.jl" "$dir" "$prefix.json" "$prefix.md"
