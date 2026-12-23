#!/usr/bin/env bash
# Run the corpus, one fresh `julia` process per system, then aggregate. Linux only.
#
#   benchmark/corpus/run_corpus.sh OUT_PREFIX [--profile DIR] [SYSTEM ...]
#
# Writes OUT_PREFIX.json (aggregate), OUT_PREFIX.md (table) and OUT_PREFIX.d/ (per-system
# files and logs). Systems run one at a time by default. With LIGHT_JOBS=N the light ones run
# up to N at a time (a few GiB of memory each) and the memory-heavy ones (HEAVY below) still
# run one at a time, after them; timings are quietest with the default. CORPUS_SCALE (see
# systems.jl) shrinks the heavy grids.
#
# Exit status is non-zero, and nothing is aggregated, if any system fails all its attempts, has
# a phase that threw (run_system.jl exits 3; allow expected errors with
# CORPUS_ALLOW_ERRORS=phase1,phase2), or leaves no result file.
#
# Every run starts from scratch and owns its outputs: OUT_PREFIX.d, OUT_PREFIX.json,
# OUT_PREFIX.md and the profile directory must not exist yet, and a system may be named only
# once, else nothing is run. To rerun or add systems, use new paths. Within a run, a system
# whose process crashes is retried up to CORPUS_ATTEMPTS (4) times; the retry measures again and
# keeps only the profile phases already completed.
#
# The end-to-end column is one measured symbolic_discretize-to-solve run of the explicit ODE
# pipeline in its own fresh process. Test the retry and report logic (no PDE solves) with:
#   julia --project=benchmark/corpus benchmark/corpus/test.jl
#
# The project environment is not committed with a manifest. Set it up once from the repository
# root, developing this checkout (run_system.jl refuses to run against any other MethodOfLines):
#   julia --project=benchmark/corpus -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="${CORPUS_PROJECT:-$here}"   # CORPUS_PROJECT: alternative environment (e.g. with dependencies developed)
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
twice=$(printf '%s\n' "${names[@]}" | sort | uniq -d)
[ -z "$twice" ] || { echo "system named twice: ${twice//$'\n'/ }" >&2; exit 2; }
dir="$prefix.d"
# `mkdir` without -p claims a directory: it fails if an earlier or a concurrent run has it.
mkdir -p "$(dirname "$dir")" ${profile:+"$(dirname "$profile")"}
mkdir "$dir" || { echo "choose another OUT_PREFIX" >&2; exit 2; }
if [ -n "$profile" ] && ! mkdir "$profile"; then
  rmdir "$dir"
  echo "choose another profile directory" >&2
  exit 2
fi
# Checked after the claims, so a profile directory named like an aggregate file is caught too.
for f in "$prefix.json" "$prefix.md"; do
  [ ! -e "$f" ] || {
    rmdir ${profile:+"$profile"} "$dir"
    echo "$f exists: remove it or choose other paths" >&2
    exit 2
  }
done
export here project dir profile

run_one() {
  local name=$1 attempt
  # Julia's profiler segfaults now and then (exit 139); retry, continuing the profile pass.
  for attempt in $(seq "${CORPUS_ATTEMPTS:-4}"); do
    local retry=()
    [ "$attempt" -gt 1 ] && retry=(--retry)
    local rc=0
    julia --project="$project" "$here/run_system.jl" "$name" "$dir/$name.json" ${profile:+"$profile"} "${retry[@]}" >> "$dir/$name.log" 2>&1 || rc=$?
    [ $rc -eq 0 ] && return 0
    [ $rc -eq 3 ] && break   # a phase threw: deterministic, recorded in the JSON, not worth retrying
  done
  echo "FAILED $name (see $dir/$name.log)" >&2
  return 1
}
export -f run_one

fail=0
if [ ${#light[@]} -gt 0 ]; then
  printf '%s\n' "${light[@]}" | xargs -d '\n' -n1 -P "${LIGHT_JOBS:-1}" bash -c 'run_one "$1"' _ || fail=1
fi
for n in "${heavy[@]}"; do run_one "$n" || fail=1; done
for n in "${names[@]}"; do
  [ -f "$dir/$n.json" ] || { echo "missing result for $n" >&2; fail=1; }
done
if [ $fail -ne 0 ]; then echo "corpus incomplete; not aggregating" >&2; exit 1; fi
julia --project="$project" "$here/aggregate.jl" "$dir" "$prefix.json" "$prefix.md"
