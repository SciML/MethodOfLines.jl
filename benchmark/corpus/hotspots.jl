# Rank functions by total warm wall across the corpus, from the profile JSONs written by
# `run_system.jl ... PROFILE_DIR`. Frames are merged by (owning package, function name) wherever they live.
#
#   forge julia --project=benchmark/corpus benchmark/corpus/hotspots.jl PROFILE_DIR OUT.md [TOP=40]
#
# Seconds are per-call wall of the warm phases (discretize, dae_problem, mtkcompile,
# ode_problem, solve), summed over systems. discretize contains dae_problem, so inclusive
# numbers of frames under both are counted in both; compare rows, not totals.

using JSON

function main(dir, out, top = 40)
    incl = Dict{String, Float64}()
    self = Dict{String, Float64}()
    where_ = Dict{String, Tuple{Float64, String}}()   # best (largest) location per function
    systems = Dict{String, Set{String}}()
    phase_sum = Dict{String, Float64}()
    for f in readdir(dir; join = true)
        endswith(f, ".json") || continue
        base = splitext(basename(f))[1]
        sysname, phase = match(r"^(.*)-([a-z_]+)$", base).captures
        d = JSON.parsefile(f)
        phase_sum[phase] = get(phase_sum, phase, 0.0) + d["wall_s"]
        best = Dict{String, Tuple{Float64, String}}()
        for (k, v) in d["inclusive_s"]
            pkg, fn, loc = split(k, "|"; limit = 3)
            key = "$pkg|$fn"
            if v > get(best, key, (0.0, ""))[1]
                best[key] = (v, loc)
            end
        end
        for (key, (v, loc)) in best
            incl[key] = get(incl, key, 0.0) + v
            push!(get!(systems, key, Set{String}()), sysname)
            v > get(where_, key, (0.0, ""))[1] && (where_[key] = (v, loc))
        end
        for (k, v) in d["self_s"]
            pkg, fn, loc = split(k, "|"; limit = 3)
            key = "$pkg|$fn"
            self[key] = get(self, key, 0.0) + v
            v > get(where_, key, (0.0, ""))[1] && (where_[key] = (v, loc))
        end
    end
    row(key, v) = (p = split(key, "|"); "| `$(p[2])` | $(p[1]) | $(where_[key][2]) | $(round(v; digits = 3)) | $(length(get(systems, key, ()))) |")
    open(out, "w") do io
        println(
            io, "Warm wall seconds per call, summed over the corpus; phase totals: ",
            join(["$k $(round(v; digits = 2)) s" for (k, v) in sort(collect(phase_sum))], ", "), "\n"
        )
        for (title, d) in (("Inclusive (function and everything it calls)", incl), ("Self (function body only, excluding callees)", self))
            println(io, "### $title\n\n| function | package | file:line (dominant call site) | seconds | systems |\n|---|---|---|---|---|")
            for (k, v) in first(sort(collect(d); by = last, rev = true), top)
                println(io, row(k, v))
            end
            println(io)
        end
    end
    return
end

main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 40)
