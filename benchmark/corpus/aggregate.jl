# Combine per-system JSON files into one result file and a markdown table.
#
#   forge julia --project=benchmark/corpus benchmark/corpus/aggregate.jl RESULT_DIR OUT.json [OUT.md]

using JSON

const WALL_PHASES = ["discretize", "symbolic_discretize", "dae_problem", "mtkcompile", "ode_problem", "rhs_first_call", "solve"]
# Full stack, fresh process: PDESystem -> discretize -> mtkcompile -> ODEProblem -> solve.
# symbolic_discretize and dae_problem are parts of discretize and are not added again.
const E2E_PHASES = ["discretize", "mtkcompile", "ode_problem", "rhs_first_call", "solve"]
function e2e(d, which)
    # rhs_first_call is absent from results that predate it; treat it as optional.
    vals = [cell(d, ph, which) for ph in E2E_PHASES if ph != "rhs_first_call" || haskey(d["phases"], ph)]
    any(isnothing, vals) && return nothing
    return sum(v["wall_s"] for v in vals)
end
const RHS_PHASES = ["rhs_discretize", "rhs_ode"]

function load_dir(dir)
    systems = Dict{String, Any}()
    for f in sort(readdir(dir; join = true))
        endswith(f, ".json") || continue
        d = JSON.parsefile(f)
        haskey(d, "system") && (systems[d["system"]] = d)
    end
    return systems
end

fmt(x) = x === nothing ? "-" : x < 0.01 ? string(round(x; sigdigits = 2)) : string(round(x; digits = x < 10 ? 2 : 1))
cell(d, ph, which) = (p = get(get(d, "phases", Dict()), ph, nothing); p === nothing ? nothing : get(p, which, nothing))

function markdown(systems)
    names = sort(collect(keys(systems)))
    io = IOBuffer()
    versions = Dict()
    for n in names
        merge!(versions, systems[n]["meta"]["versions"])
    end
    println(io, "Versions: ", join(["$k $v" for (k, v) in sort(collect(versions))], ", "), "; Julia ", systems[names[1]]["meta"]["julia"])
    for (title, which) in (("cold (first call in a fresh process), wall seconds", "cold"), ("warm (second call), wall seconds", "warm"))
        println(io, "\n### $title\n")
        println(io, "| system | unknowns | **end-to-end** | ", join(WALL_PHASES, " | "), " |")
        println(io, "|", join(fill("---", length(WALL_PHASES) + 3), "|"), "|")
        totals = zeros(length(WALL_PHASES))
        e2e_total = 0.0
        for n in names
            d = systems[n]
            vals = [(c = cell(d, ph, which); c === nothing ? nothing : c["wall_s"]) for ph in WALL_PHASES]
            for (i, v) in enumerate(vals)
                v === nothing || (totals[i] += v)
            end
            e = e2e(d, which)
            e === nothing || (e2e_total += e)
            println(io, "| $n | $(d["meta"]["n_unknowns"]) | **$(fmt(e))** | ", join(fmt.(vals), " | "), " |")
        end
        println(io, "| **total** | | **$(fmt(e2e_total))** | ", join(["**$(fmt(t))**" for t in totals], " | "), " |")
    end
    println(io, "\n### Allocations of the warm call (MiB) and GC share\n")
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
    println(io, "\n### Peak RSS per phase (MiB; HWM reset at the start of each phase); size scale and profiling pass peak\n")
    rss_phases = [WALL_PHASES; RHS_PHASES]
    println(io, "| system | scale | ", join(rss_phases, " | "), " | overall | profiling pass |")
    println(io, "|", join(fill("---", length(rss_phases) + 4), "|"), "|")
    for n in names
        d = systems[n]
        vals = [(c = get(get(d, "phases", Dict()), p, nothing); c === nothing ? nothing : get(c, "peak_rss_mb", nothing)) for p in rss_phases]
        m = d["meta"]
        println(io, "| $n | $(get(m, "scale", 1)) | ", join(fmt.(vals), " | "), " | $(fmt(get(m, "peak_rss_mb", nothing))) | $(fmt(get(m, "profile_peak_rss_mb", nothing))) |")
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
