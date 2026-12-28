# Combine per-system JSON files into one result file and a markdown table.
#
#   julia --project=benchmark/corpus benchmark/corpus/aggregate.jl RESULT_DIR OUT.json [OUT.md]

using JSON

const WALL_PHASES = ["discretize", "symbolic_discretize", "dae_problem", "mtkcompile", "ode_problem", "rhs_first_call", "solve"]
# End-to-end is the measured `pipeline` phase (symbolic_discretize through the explicit ODE
# solve, in its own fresh process), not a sum of the separately timed phases.
e2e(d, which) = (c = cell(d, "pipeline", which); c === nothing ? nothing : c["wall_s"])
const RHS_PHASES = ["rhs_discretize", "rhs_ode"]

function load_dir(dir)
    systems = Dict{String, Any}()
    for f in sort(readdir(dir; join = true))
        endswith(f, ".json") || continue
        d = JSON.parsefile(f)
        haskey(d, "system") || continue
        haskey(systems, d["system"]) && error("$dir has more than one result for $(d["system"])")
        systems[d["system"]] = d
    end
    # developed checkouts all have the version `#local`: only the commit tells them apart
    allequal((d["meta"]["julia"], d["meta"]["versions"], d["meta"]["mol_checkout_sha"]) for d in values(systems)) ||
        error("$dir mixes results from different Julia or package versions, or checkout commits")
    return systems
end

fmt(x) = x === nothing ? "-" : x < 0.01 ? string(round(x; sigdigits = 2)) : string(round(x; digits = x < 10 ? 2 : 1))
cell(d, ph, which) = (p = get(get(d, "phases", Dict()), ph, nothing); p === nothing ? nothing : get(p, which, nothing))

function markdown(systems)
    names = sort(collect(keys(systems)))
    io = IOBuffer()
    versions = systems[names[1]]["meta"]["versions"]
    println(io, "Versions: ", join(["$k $v" for (k, v) in sort(collect(versions))], ", "), "; Julia ", systems[names[1]]["meta"]["julia"])
    for (title, which) in (("cold (first call; only end-to-end has its own process), wall seconds", "cold"), ("warm (second call), wall seconds", "warm"))
        println(io, "\n### $title\n")
        println(io, "| system | unknowns (`discretize`) | **end-to-end** | ", join(WALL_PHASES, " | "), " |")
        println(io, "|", join(fill("---", length(WALL_PHASES) + 3), "|"), "|")
        for n in names
            d = systems[n]
            vals = [(c = cell(d, ph, which); c === nothing ? nothing : c["wall_s"]) for ph in WALL_PHASES]
            e = e2e(d, which)
            println(io, "| $n | $(something(d["meta"]["n_unknowns"], "-")) | **$(fmt(e))** | ", join(fmt.(vals), " | "), " |")
        end
    end
    println(io, "\n### Allocations of the warm call (MiB)\n")
    println(io, "| system | ", join(WALL_PHASES, " | "), " |")
    println(io, "|", join(fill("---", length(WALL_PHASES) + 1), "|"), "|")
    for n in names
        vals = [(c = cell(systems[n], ph, "warm"); c === nothing ? nothing : c["bytes"] / 2^20) for ph in WALL_PHASES]
        println(io, "| $n | ", join(fmt.(vals), " | "), " |")
    end
    println(io, "\n### Steady-state RHS (BenchmarkTools median, microseconds; allocations per call)\n")
    println(io, "| system | ", join(["$p us | $p allocs" for p in RHS_PHASES], " | "), " |")
    println(io, "|", join(fill("---", 2 * length(RHS_PHASES) + 1), "|"), "|")
    for n in names
        row = String[]
        for p in RHS_PHASES
            c = get(get(systems[n], "phases", Dict()), p, nothing)
            push!(row, c === nothing ? "-" : fmt(c["median_ns"] / 1000), c === nothing ? "-" : string(c["allocs"]))
        end
        println(io, "| $n | ", join(row, " | "), " |")
    end
    println(io, "\n### Peak RSS while each phase ran (MiB); CORPUS_SCALE\n")
    rss_phases = ["pipeline"; WALL_PHASES; RHS_PHASES]
    println(io, "| system | scale | ", join(rss_phases, " | "), " | max of phases |")
    println(io, "|", join(fill("---", length(rss_phases) + 3), "|"), "|")
    for n in names
        d = systems[n]
        vals = [(c = get(get(d, "phases", Dict()), p, nothing); c === nothing ? nothing : get(c, "peak_rss_mb", nothing)) for p in rss_phases]
        m = d["meta"]
        println(io, "| $n | $(get(m, "scale", 1)) | ", join(fmt.(vals), " | "), " | $(fmt(get(m, "peak_rss_mb", nothing))) |")
    end
    errs = [(n, k, v) for n in names for (k, v) in systems[n]["errors"]]
    if !isempty(errs)
        println(io, "\n### Errors\n")
        for (n, k, v) in errs
            println(io, "- $n / $k: `", replace(first(v, 200), "\n" => " "), "`")
        end
    end
    return String(take!(io))
end

function main(dir, out_json, out_md = nothing)
    systems = load_dir(dir)
    isempty(systems) && error("no result files in $dir")
    open(io -> JSON.print(io, Dict("systems" => systems), 1), out_json, "w")
    md = markdown(systems)
    out_md === nothing ? print(md) : write(out_md, md)
    return
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
