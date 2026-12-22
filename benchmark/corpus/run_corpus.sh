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
# CORPUS_RETRY=1 resumes an earlier run. A system's timings, profiles, completion and crash
# markers are reused only if its recorded identity (state.jl: source contents including
# uncommitted edits, commit, environment, Julia, system, CORPUS_SCALE, CORPUS_STACK, threads)
# matches; otherwise they are replaced. Aggregation fails if the results in OUT_PREFIX.d, including
# systems not requested this time, differ in anything but the system.
#
# The end-to-end column is one measured symbolic_discretize-to-solve run of the explicit ODE
# pipeline in its own fresh process. Test the resume and report logic (no PDE solves) with:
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
dir="$prefix.d"
mkdir -p "$dir"
for n in "${names[@]}"; do rm -f "$dir/$n.failed"; done
# Without CORPUS_RETRY (resume mode) no result or profile of an earlier run may survive into this
# one, including those of systems not requested now: aggregate.jl and hotspots.jl read them all.
# Only the exact names the harness writes are removed (phases as PROFILED in state.jl).
if [ -z "${CORPUS_RETRY:-}" ]; then
  for n in "${known[@]}"; do
    rm -f "$dir/$n.failed" "$dir/$n.json" "$dir/$n.identity"
    [ -z "$profile" ] && continue
    rm -f "${profile:?}/$n.profile-identity"
    for ph in discretize dae_problem mtkcompile ode_problem solve; do
      rm -f "${profile:?}/$n-$ph"{.txt,.json,-allocs.txt,-rss.json,.inprogress,-skipped.txt}
    done
  done
fi
export here project dir profile

run_one() {
  local name=$1 attempt
  # Julia's profiler segfaults now and then (exit 139); retry, resuming the profile pass.
  for attempt in $(seq "${CORPUS_ATTEMPTS:-4}"); do
    local retry_env=()
    [ "$attempt" -gt 1 ] && retry_env=(CORPUS_RETRY=1)
    local rc=0
    env "${retry_env[@]}" julia --project="$project" "$here/run_system.jl" "$name" "$dir/$name.json" ${profile:+"$profile"} >> "$dir/$name.log" 2>&1 || rc=$?
    [ $rc -eq 0 ] && return 0
    [ $rc -eq 3 ] && break   # a phase threw: deterministic, recorded in the JSON, not worth retrying
  done
  echo "FAILED $name (see $dir/$name.log)" >&2
  touch "$dir/$name.failed"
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
# Includes failures an earlier run left for systems not resumed now: their results are in $dir.
for n in "${known[@]}"; do
  [ ! -f "$dir/$n.failed" ] || { echo "failed result for $n" >&2; fail=1; }
done
if [ $fail -ne 0 ]; then echo "corpus incomplete; not aggregating" >&2; exit 1; fi
julia --project="$project" "$here/aggregate.jl" "$dir" "$prefix.json" "$prefix.md"
