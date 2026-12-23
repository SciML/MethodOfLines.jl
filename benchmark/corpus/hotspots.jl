# Rank functions by total warm wall across the corpus, from the profile JSONs written by
# `run_corpus.sh OUT_DIR --profile`, in OUT_DIR/profiles. Frames are merged by (owning package, function name) wherever they live.
#
#   julia --project=benchmark/corpus benchmark/corpus/hotspots.jl OUT_DIR/profiles OUT.md [TOP=40]
#
# Seconds are per-call wall of the warm phases (discretize, dae_problem, mtkcompile,
# ode_problem, solve), summed over systems. discretize contains dae_problem, so inclusive
# numbers of frames under both are counted in both; compare rows, not totals.

using JSON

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
    # seconds per location of each function, of inclusive and of self time
    where_incl = Dict{String, Dict{String, Float64}}()
    where_self = Dict{String, Dict{String, Float64}}()
    add!(where_, key, loc, v) = (l = get!(Dict{String, Float64}, where_, key); l[loc] = get(l, loc, 0.0) + v)
    systems_incl = Dict{String, Set{String}}()
    systems_self = Dict{String, Set{String}}()
    by_group = Dict{Tuple{String, String}, Float64}()   # (phase, group) -> self seconds
    top_by_phase = Dict{String, Dict{String, Float64}}()   # phase -> function -> inclusive seconds
    files = readdir(dir; join = true)
    skipped = NTuple{3, String}[]   # (system, phase, reason)
    for f in filter(endswith("-skipped.txt"), files)
        sysname, phase = match(r"^(.*)-([a-z_]+)-skipped\.txt$", basename(f)).captures
        push!(skipped, (sysname, phase, read(f, String)))
    end
    for f in files
        (endswith(f, ".json") && !endswith(f, "-rss.json")) || continue
        base = splitext(basename(f))[1]
        d = JSON.parsefile(f)
        haskey(d, "samples") || continue   # a result file, not a profile
        sysname, phase = match(r"^(.*)-([a-z_]+)$", base).captures
        d["samples"] == 0 && push!(skipped, (sysname, phase, "no CPU samples: the phase is too short to profile"))
        # Inclusive time per function counts a function once per sample; its location is the
        # line with the most inclusive time over all profiles.
        fn_incl = d["inclusive_fn_s"]
        for (k, v) in d["inclusive_s"]
            pkg, fn, loc = split(k, '\t')
            add!(where_incl, "$pkg\t$fn", loc, v)
        end
        for (key, v) in fn_incl
            incl[key] = get(incl, key, 0.0) + v
            push!(get!(Set{String}, systems_incl, key), sysname)
        end
        pf = get!(Dict{String, Float64}, top_by_phase, phase)
        for (key, v) in fn_incl
            pf[key] = get(pf, key, 0.0) + v
        end
        for (k, v) in d["self_s"]
            pkg, fn, loc = split(k, '\t')
            by_group[(phase, group(pkg))] = get(by_group, (phase, group(pkg)), 0.0) + v
            key = "$pkg\t$fn"
            self[key] = get(self, key, 0.0) + v
            add!(where_self, key, loc, v)
            push!(get!(Set{String}, systems_self, key), sysname)
        end
    end
    cell(s) = replace(s, "|" => "\\|")   # a `|` in a name would end its table cell
    row(where_, systems, key, v) = (p = split(key, '\t'); "| `$(cell(p[2]))` | $(p[1]) | $(cell(findmax(where_[key])[2])) | $(round(v; digits = 3)) | $(length(get(systems, key, ()))) |")
    open(out, "w") do io
        println(io, "Warm wall seconds per call, shared out by the samples that have a Julia frame, summed over the profiled systems.\n")
        println(io, "### Self seconds per warm call by owner (summed over systems)\n\n| phase | MOL | MTK | ODE | Base | other |\n|---|---|---|---|---|---|")
        for ph in sort(unique(first.(keys(by_group))))
            println(io, "| $ph | ", join([round(get(by_group, (ph, g), 0.0); digits = 2) for g in ("MOL", "MTK", "ODE", "Base", "other")], " | "), " |")
        end
        println(io)
        if !isempty(skipped)
            println(io, "### Skipped phases (missing from the rankings below unless a CPU profile survived)\n\n| system | phase | reason |\n|---|---|---|")
            for (sysname, phase, reason) in skipped
                println(io, "| $sysname | $phase | $reason |")
            end
            println(io)
        end
        for ph in sort(collect(keys(top_by_phase)))
            println(io, "### Top inclusive frames in $ph (summed over systems; Base and `other` frames dropped)\n\n| function | package | seconds |\n|---|---|---|")
            rows = [(k, v) for (k, v) in top_by_phase[ph] if !startswith(k, "Base\t") && !startswith(k, "other\t")]
            for (k, v) in first(sort(rows; by = last, rev = true), 12)
                p = split(k, '\t')
                println(io, "| `$(cell(p[2]))` | $(p[1]) | $(round(v; digits = 2)) |")
            end
            println(io)
        end
        rankings = (
            ("Inclusive (function and everything it calls)", incl, where_incl, systems_incl),
            ("Self (own code and the native code it calls, excluding Julia callees)", self, where_self, systems_self),
        )
        for (title, d, where_, systems) in rankings
            println(io, "### $title\n\n| function | package | file:line (dominant line) | seconds | systems |\n|---|---|---|---|---|")
            for (k, v) in first(sort(collect(d); by = last, rev = true), top)
                println(io, row(where_, systems, k, v))
            end
            println(io)
        end
    end
    return
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 40)
