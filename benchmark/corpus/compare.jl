# Compare two aggregated result files: ratios new/old, flagging changes beyond THRESHOLD.
#
#   julia --project=benchmark/corpus benchmark/corpus/compare.jl OLD.json NEW.json [THRESHOLD=0.05]
#
# Ratio > 1 means NEW is slower or allocates more. Exit status 1 if any metric regressed, if a
# metric or system measured in OLD is missing from NEW, if a system's number of unknowns differs
# (it is then not compared), or if NEW recorded errors. END-TO-END is the measured `pipeline`
# phase and is shown as MISSING, never summed, for files without it. So is the total of any
# metric that a compared system lacks on either side.

using JSON

const WALL_PHASES = ["discretize", "symbolic_discretize", "dae_problem", "mtkcompile", "ode_problem", "rhs_first_call", "solve"]
# End-to-end is the measured `pipeline` phase; files that predate it have no such number.
const E2E_METRICS = ["END-TO-END cold s", "END-TO-END warm s"]
const RHS_PHASES = ["rhs_discretize", "rhs_ode"]

# A metric's value is `nothing` if its phase is there, or threw, but was not measured.
function metrics(sys)
    m = Dict{String, Union{Float64, Nothing}}(k => nothing for k in E2E_METRICS)
    errors = get(sys, "errors", Dict())
    for ph in WALL_PHASES
        p = get(sys["phases"], ph, nothing)
        p === nothing && !haskey(errors, ph) && continue
        for which in ("cold", "warm")
            t = p === nothing ? nothing : p[which]
            m["$ph $which s"] = t === nothing ? nothing : t["wall_s"]
        end
        t = p === nothing ? nothing : p["warm"]
        m["$ph warm bytes"] = t === nothing ? nothing : t["bytes"]
    end
    pipeline = get(sys["phases"], "pipeline", nothing)
    for (which, k) in zip(("cold", "warm"), E2E_METRICS)
        pipeline === nothing || pipeline[which] === nothing || (m[k] = pipeline[which]["wall_s"])
    end
    for ph in RHS_PHASES
        p = get(sys["phases"], ph, nothing)
        p === nothing && !haskey(errors, ph) && continue
        m["$ph median ns"] = p === nothing ? nothing : p["median_ns"]
        m["$ph allocs"] = p === nothing ? nothing : p["allocs"]
    end
    return m
end

function main(old_file, new_file, threshold = 0.05)
    old = JSON.parsefile(old_file)["systems"]
    new = JSON.parsefile(new_file)["systems"]
    regressions = 0
    missing_count = 0
    totals_old = Dict{String, Float64}()
    totals_new = Dict{String, Float64}()
    unmeasured = Set{String}()   # metrics some compared system lacks on a side
    println(rpad("system", 28), rpad("metric", 28), lpad("old", 14), lpad("new", 14), lpad("ratio", 9), "  flag")
    for name in sort(collect(keys(new))), (ph, msg) in get(new[name], "errors", Dict())
        println(rpad(name, 28), rpad("ERROR in NEW: $ph", 28), "  ", first(replace(string(msg), "\n" => " "), 100))
        missing_count += 1
    end
    for name in sort(collect(intersect(keys(old), keys(new))))
        a, b = old[name]["meta"]["n_unknowns"], new[name]["meta"]["n_unknowns"]
        if a !== nothing && b !== nothing && a != b
            println(rpad(name, 28), rpad("DIFFERENT SIZE", 28), lpad(string(a), 14), lpad(string(b), 14), "  unknowns, not compared")
            missing_count += 1
            continue
        end
        mo, mn = metrics(old[name]), metrics(new[name])
        for k in sort(collect(union(keys(mo), keys(mn))))
            a, b = get(mo, k, nothing), get(mn, k, nothing)
            if a === nothing || b === nothing
                push!(unmeasured, k)
                if a !== nothing
                    println(rpad(name, 28), rpad(k, 28), lpad(string(round(a; sigdigits = 4)), 14), lpad("MISSING", 14), "  MISSING in NEW")
                    missing_count += 1
                elseif k in E2E_METRICS
                    println(rpad(name, 28), rpad(k, 28), lpad("MISSING", 14), "  MISSING in OLD", b === nothing ? " and NEW" : "")
                end
                continue
            end
            totals_old[k] = get(totals_old, k, 0.0) + a
            totals_new[k] = get(totals_new, k, 0.0) + b
            ratio = a == 0 ? (b == 0 ? 1.0 : Inf) : b / a
            flag = ratio > 1 + threshold ? "REGRESSION" : ratio < 1 - threshold ? "improved" : ""
            flag == "REGRESSION" && (regressions += 1)
            # skip the quiet rows to keep the table readable
            isempty(flag) && !startswith(k, "END-TO-END") && continue
            println(rpad(name, 28), rpad(k, 28), lpad(string(round(a; sigdigits = 4)), 14), lpad(string(round(b; sigdigits = 4)), 14), lpad(string(round(ratio; digits = 3)), 9), "  ", flag)
        end
    end
    println("\nTotals over systems present in both files (sum of each metric):")
    for k in sort(collect(union(keys(totals_old), unmeasured)))
        if k in unmeasured
            println(rpad("TOTAL", 28), rpad(k, 28), lpad("MISSING", 14))
            continue
        end
        a, b = totals_old[k], totals_new[k]
        ratio = a == 0 ? (b == 0 ? 1.0 : Inf) : b / a
        flag = ratio > 1 + threshold ? "REGRESSION" : ratio < 1 - threshold ? "improved" : ""
        println(rpad("TOTAL", 28), rpad(k, 28), lpad(string(round(a; sigdigits = 4)), 14), lpad(string(round(b; sigdigits = 4)), 14), lpad(string(round(ratio; digits = 3)), 9), "  ", flag)
    end
    for name in setdiff(keys(old), keys(new))
        println("only in OLD: $name (MISSING in NEW)")
        missing_count += 1
    end
    for name in setdiff(keys(new), keys(old))
        println("only in NEW: $name")
    end
    println("\n$regressions per-system metric(s) regressed by more than $(round(Int, 100threshold))%")
    println("$missing_count missing or errored measurement(s) in NEW")
    return regressions == 0 && missing_count == 0 ? 0 : 1
end

abspath(PROGRAM_FILE) == @__FILE__() && exit(main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.05))
