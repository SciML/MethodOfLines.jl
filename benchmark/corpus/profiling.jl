# Flat profiles of the warm phases. For each phase writes
#   DIR/<system>-<phase>.txt   Profile.print(format = :flat, sortedby = :count)
#   DIR/<system>-<phase>.json  per-function self and inclusive sample counts, scaled to
#                              seconds per call by the phase's warm wall time
#   DIR/<system>-<phase>-allocs.txt  allocation profile (types and call sites by bytes)

using Profile

const PROFILED = ("discretize", "dae_problem", "mtkcompile", "ode_problem", "solve")
const PROFILE_SECONDS = 2.0      # sample for at least this long per phase
const PROFILE_MAX_REPS = 50

function profile_phases(system, dir, calls, phases)
    mkpath(dir)
    Profile.init(n = 20_000_000, delay = 0.001)
    for ph in PROFILED
        haskey(calls, ph) || continue
        f = calls[ph]
        wall = something(phases[ph]["warm"], phases[ph]["cold"]).wall_s
        reps = clamp(ceil(Int, PROFILE_SECONDS / wall), 1, PROFILE_MAX_REPS)
        GC.gc()
        Profile.clear()
        Profile.@profile for _ in 1:reps
            f()
        end
        base = joinpath(dir, "$system-$ph")
        open(base * ".txt", "w") do io
            println(io, "# $system $ph: $reps calls, warm wall $(round(wall; digits = 4)) s per call")
            Profile.print(IOContext(io, :displaysize => (100, 240)); format = :flat, sortedby = :count, mincount = max(2, reps), noisefloor = 0)
        end
        write_function_counts(base * ".json", wall)
        alloc_profile(base * "-allocs.txt", f)
    end
    return
end

# Owning package of a source file: the `packages/<Name>/<slug>` depot component, the
# in-repo MethodOfLines checkout, or Base/stdlib/Julia.
function owner(file)
    f = string(file)
    m = match(r"/packages/([^/]+)/", f)
    m !== nothing && return m.captures[1]
    occursin("MethodOfLines", f) && return "MethodOfLines"
    return (occursin("/julia/", f) || startswith(f, "./") || occursin("/base/", f)) ? "Base" : "other"
end

# Self and inclusive samples per (function, file:line), as seconds per call.
function write_function_counts(path, wall)
    data, lidict = Profile.retrieve()
    self = Dict{String, Int}()
    incl = Dict{String, Int}()
    total = 0
    seen = Set{String}()
    first_in_sample = true
    leaf = true
    for ip in data
        if ip == 0   # sample separator
            empty!(seen); leaf = true
            continue
        end
        infos = get(lidict, ip, nothing)
        infos === nothing && continue
        for fi in infos
            fi.from_c && continue
            key = string(owner(fi.file), "|", fi.func, "|", basename(string(fi.file)), ":", fi.line)
            if leaf
                self[key] = get(self, key, 0) + 1
                total += 1
                leaf = false
            end
            if !(key in seen)
                push!(seen, key)
                incl[key] = get(incl, key, 0) + 1
            end
        end
    end
    total == 0 && (total = 1)
    scale(d) = Dict(k => v / total * wall for (k, v) in d)
    open(path, "w") do io
        JSON.print(io, Dict("wall_s" => wall, "samples" => total, "self_s" => scale(self), "inclusive_s" => scale(incl)))
    end
    return
end

function alloc_profile(path, f)
    f()   # warm
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = 0.05 f()
    res = Profile.Allocs.fetch()
    by_type = Dict{String, Int}()
    by_site = Dict{String, Int}()
    for a in res.allocs
        by_type[string(a.type)] = get(by_type, string(a.type), 0) + a.size
        site = "?"
        for fr in a.stacktrace
            fr.from_c && continue
            file = string(fr.file)
            if occursin("MethodOfLines", file) || occursin("Symbolics", file) || occursin("SymbolicUtils", file) || occursin("ModelingToolkit", file)
                site = string(fr.func, " ", basename(file), ":", fr.line)
                break
            end
        end
        by_site[site] = get(by_site, site, 0) + a.size
    end
    open(path, "w") do io
        println(io, "# sampled allocations (sample_rate 0.05), bytes scaled by 1/0.05")
        for (title, d) in (("by type", by_type), ("by first MOL/Symbolics/SU/MTK frame", by_site))
            println(io, "\n## ", title)
            for (k, v) in first(sort(collect(d); by = last, rev = true), 40)
                println(io, rpad(round(Int, v / 0.05), 14), k)
            end
        end
    end
    return
end
