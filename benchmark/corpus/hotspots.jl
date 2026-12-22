# Rank functions by total warm wall across the corpus, from the profile JSONs written by
# `run_system.jl ... PROFILE_DIR`. Frames are merged by (owning package, function name) wherever they live.
#
#   julia --project=benchmark/corpus benchmark/corpus/hotspots.jl PROFILE_DIR OUT.md [TOP=40]
#
# Seconds are per-call wall of the warm phases (discretize, dae_problem, mtkcompile,
# ode_problem, solve), summed over systems. discretize contains dae_problem, so inclusive
# numbers of frames under both are counted in both; compare rows, not totals.

using JSON

include("state.jl")

# MOL = this package; MTK = the symbolic stack; ODE = problem construction and solvers.
function group(pkg)
    pkg == "MethodOfLines" && return "MOL"
    pkg in ("ModelingToolkit", "ModelingToolkitBase", "Symbolics", "SymbolicUtils", "SymbolicIndexingInterface", "TermInterface", "DomainSets", "PDEBase") && return pkg == "PDEBase" ? "MOL" : "MTK"
    (startswith(pkg, "OrdinaryDiffEq") || pkg in ("SciMLBase", "DiffEqBase", "RecursiveArrayTools", "DiffEqCallbacks")) && return "ODE"
    return pkg == "Base" ? "Base" : "other"
end

function main(dir, out, top = 40)
    incl = Dict{String, Float64}()
    self = Dict{String, Float64}()
    where_ = Dict{String, Tuple{Float64, String}}()   # best (largest) location per function
    systems = Dict{String, Set{String}}()
    phase_sum = Dict{String, Float64}()
    by_group = Dict{Tuple{String, String}, Float64}()   # (phase, group) -> self seconds
    top_by_phase = Dict{String, Dict{String, Float64}}()   # phase -> function -> inclusive seconds
    files = readdir(dir; join = true)
    # Every reported system, identified or not: an unrecorded run is not the same workload.
    matches = [match(r"^(.*)-[a-z_]+(?<!-rss)(\.json|-skipped\.txt)$", basename(f)) for f in files]
    reported = unique(m.captures[1] for m in matches if m !== nothing)
    check_workloads(
        map(reported) do name
            record = joinpath(dir, "$name.profile-identity")
            isfile(record) ? JSON.parsefile(record) : nothing
        end
    )
    for f in files
        (endswith(f, ".json") && !endswith(f, "-rss.json")) || continue
        base = splitext(basename(f))[1]
        sysname, phase = match(r"^(.*)-([a-z_]+)$", base).captures
        d = JSON.parsefile(f)
        phase_sum[phase] = get(phase_sum, phase, 0.0) + d["wall_s"]
        # Inclusive time per function: profiles written by current code carry `inclusive_fn_s`
        # (a function counted once per sample). Older profiles only have per-line entries, so
        # sum the lines of a function, capped at the phase wall time (recursion double counts).
        fn_incl = Dict{String, Float64}()
        loc_of = Dict{String, Tuple{Float64, String}}()
        for (k, v) in d["inclusive_s"]
            pkg, fn, loc = split(k, "|"; limit = 3)
            key = "$pkg|$fn"
            fn_incl[key] = get(fn_incl, key, 0.0) + v
            v > get(loc_of, key, (0.0, ""))[1] && (loc_of[key] = (v, loc))
        end
        if haskey(d, "inclusive_fn_s")
            fn_incl = Dict{String, Float64}(d["inclusive_fn_s"])
        else
            for k in keys(fn_incl)
                fn_incl[k] = min(fn_incl[k], d["wall_s"])
            end
        end
        for (key, v) in fn_incl
            incl[key] = get(incl, key, 0.0) + v
            push!(get!(Set{String}, systems, key), sysname)
            haskey(loc_of, key) && v > get(where_, key, (0.0, ""))[1] && (where_[key] = (v, loc_of[key][2]))
        end
        pf = get!(Dict{String, Float64}, top_by_phase, phase)
        for (key, v) in fn_incl
            pf[key] = get(pf, key, 0.0) + v
        end
        for (k, v) in d["self_s"]
            pkg, fn, loc = split(k, "|"; limit = 3)
            by_group[(phase, group(pkg))] = get(by_group, (phase, group(pkg)), 0.0) + v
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
        println(io, "### Self seconds per warm call by owner (summed over systems)\n\n| phase | MOL | MTK | ODE | Base | other |\n|---|---|---|---|---|---|")
        for ph in sort(unique(first.(keys(by_group))))
            println(io, "| $ph | ", join([round(get(by_group, (ph, g), 0.0); digits = 2) for g in ("MOL", "MTK", "ODE", "Base", "other")], " | "), " |")
        end
        println(io)
        skipped = filter(endswith("-skipped.txt"), files)
        if !isempty(skipped)
            println(io, "### Skipped phases (missing from the rankings below unless a CPU profile survived)\n\n| system | phase | reason |\n|---|---|---|")
            for f in skipped
                sysname, phase = match(r"^(.*)-([a-z_]+)-skipped\.txt$", basename(f)).captures
                println(io, "| $sysname | $phase | $(read(f, String)) |")
            end
            println(io)
        end
        for ph in sort(collect(keys(top_by_phase)))
            println(io, "### Top inclusive frames in $ph (summed over systems; Base/Core wrappers dropped)\n\n| function | package | seconds |\n|---|---|---|")
            rows = [(k, v) for (k, v) in top_by_phase[ph] if !startswith(k, "Base|") && !startswith(k, "other|")]
            for (k, v) in first(sort(rows; by = last, rev = true), 12)
                p = split(k, "|")
                println(io, "| `$(p[2])` | $(p[1]) | $(round(v; digits = 2)) |")
            end
            println(io)
        end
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

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 40)
