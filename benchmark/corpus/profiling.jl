# Flat profiles of the warm phases. For each phase writes
#   DIR/<system>-<phase>.txt   Profile.print(format = :flat, sortedby = :count)
#   DIR/<system>-<phase>.json  per-function self and inclusive sample counts, scaled to
#                              seconds per call by the phase's warm wall time
#   DIR/<system>-<phase>-allocs.txt  allocation profile (types and call sites by bytes)

#   DIR/<system>-<phase>-skipped.txt why the phase has no (complete) profile
# Needs state.jl; the caller clears files of a different run (`claim_profiles!`) first.

using Profile

const MOL_SRC = joinpath(dirname(dirname(@__DIR__)), "src", "")   # the checkout run_system.jl requires
const PROFILE_PEAK_RSS = Ref(0.0)   # max VmHWM over all profiling intervals of this process
const PROFILE_SECONDS = 2.0      # sample for at least this long per phase
const PROFILE_MAX_REPS = 50
# Profile.Allocs keeps a stack trace per sampled allocation, so its memory grows with the
# number of allocations of the profiled call. Skip phases that allocate more than this per
# call and size the sample rate so about ALLOC_TARGET_SAMPLES allocations are recorded.
const ALLOC_MAX_BYTES = 8 * 2^30
const ALLOC_TARGET_SAMPLES = 50_000

# Peak resident set since the last reset (clear_refs "5" resets VmHWM), in MiB.
function peak_rss_mb()
    for l in eachline("/proc/self/status")
        startswith(l, "VmHWM:") && return parse(Int, split(l)[2]) / 1024
    end
    return NaN
end
reset_peak_rss() = try
    write("/proc/self/clear_refs", "5")
catch
end

function profile_phases(system, dir, calls, phases)
    mkpath(dir)
    Profile.init(n = 20_000_000, delay = 0.001)
    # Only a resume (CORPUS_RETRY) may reuse profiles and crash markers from an earlier attempt.
    resume = haskey(ENV, "CORPUS_RETRY")
    for ph in PROFILED
        haskey(calls, ph) || continue
        # Profiling can segfault in the Julia runtime; a retry resumes after the phases already written.
        if resume && isfile(joinpath(dir, "$system-$ph-allocs.txt"))
            # Completed in an earlier attempt: keep its recorded peaks in this process's max.
            rss = joinpath(dir, "$system-$ph-rss.json")
            if isfile(rss)
                for v in values(JSON.parsefile(rss))
                    PROFILE_PEAK_RSS[] = max(PROFILE_PEAK_RSS[], v)
                end
            end
            continue
        end
        # A marker survives a crash; a phase that crashed twice is skipped rather than retried forever.
        marker = joinpath(dir, "$system-$ph.inprogress")
        crashes = resume && isfile(marker) ? parse(Int, read(marker, String)) : 0
        if crashes >= 2
            left = isfile(joinpath(dir, "$system-$ph.json")) ? "no allocation profile" : "no CPU or allocation profile"
            reason = "profiler crashed on this phase $crashes times; $left"
            write(joinpath(dir, "$system-$ph-skipped.txt"), reason)
            write(joinpath(dir, "$system-$ph-allocs.txt"), "# skipped: $reason\n")
            continue
        end
        write(marker, string(crashes + 1))
        f = calls[ph]
        warm = phases[ph]["warm"]
        wall = something(warm, phases[ph]["cold"]).wall_s
        reps = clamp(ceil(Int, PROFILE_SECONDS / wall), 1, PROFILE_MAX_REPS)
        GC.gc()
        Profile.clear()
        reset_peak_rss()
        elapsed = @elapsed Profile.@profile for _ in 1:reps
            f()
        end
        # Without a warm timing, scale by the profiled (warm) calls, not by the cold one.
        warm === nothing && (wall = elapsed / reps)
        base = joinpath(dir, "$system-$ph")
        data, lidict = Profile.retrieve()
        data = awake_samples(data)
        open(base * ".txt", "w") do io
            println(io, "# $system $ph: $reps calls, warm wall $(round(wall; digits = 4)) s per call")
            Profile.print(IOContext(io, :displaysize => (100, 240)), data, lidict; format = :flat, sortedby = :count, mincount = max(2, reps), noisefloor = 0)
        end
        write_function_counts(base * ".json", wall, data, lidict)
        cpu_rss = peak_rss_mb()
        PROFILE_PEAK_RSS[] = max(PROFILE_PEAK_RSS[], cpu_rss)
        reset_peak_rss()
        bytes = something(phases[ph]["warm"], phases[ph]["cold"]).bytes
        if bytes > ALLOC_MAX_BYTES
            write(base * "-allocs.txt", "# skipped: warm call allocates $(round(bytes / 2^30; digits = 1)) GiB (> cap)\n")
        else
            alloc_profile(base * "-allocs.txt", f, bytes)
        end
        PROFILE_PEAK_RSS[] = max(PROFILE_PEAK_RSS[], peak_rss_mb())
        write(base * "-rss.json", """{"cpu_profile_peak_rss_mb": $cpu_rss, "alloc_profile_peak_rss_mb": $(peak_rss_mb())}\n""")
        rm(marker)
    end
    return
end

# Owning package of a source file: the `packages/<Name>/<slug>` depot component, the
# loaded MethodOfLines source directory, or Base/stdlib/Julia.
function owner(file)
    f = string(file)
    m = match(r"/packages/([^/]+)/", f)
    m !== nothing && return m.captures[1]
    startswith(f, MOL_SRC) && return "MethodOfLines"
    return (occursin("/julia/", f) || startswith(f, "./") || occursin("/base/", f)) ? "Base" : "other"
end

# `data` without the samples of sleeping threads: idle scheduler time is not part of the
# profiled call, and counting it would take time away from the frames that did the work.
function awake_samples(data)
    keep = trues(length(data))
    first_of_block = 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        # the recorded sleep state is 1 for a running and 2 for a sleeping thread
        data[i - Profile.META_OFFSET_SLEEPSTATE] == 2 && (keep[first_of_block:i] .= false)
        first_of_block = i + 1
    end
    return data[keep]
end

# Self and inclusive samples per (function, file:line), as seconds per call.
function write_function_counts(path, wall, data, lidict)
    self = Dict{String, Int}()
    incl = Dict{String, Int}()
    incl_fn = Dict{String, Int}()   # per function (any line), counted once per sample
    total = 0
    seen = Set{String}()
    seen_fn = Set{String}()
    first_in_sample = true
    leaf = true
    for ip in data
        if ip == 0   # sample separator
            empty!(seen); empty!(seen_fn); leaf = true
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
            fn_key = string(owner(fi.file), "|", fi.func)
            if !(fn_key in seen_fn)
                push!(seen_fn, fn_key)
                incl_fn[fn_key] = get(incl_fn, fn_key, 0) + 1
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
        JSON.print(io, Dict("wall_s" => wall, "samples" => total, "self_s" => scale(self), "inclusive_s" => scale(incl), "inclusive_fn_s" => scale(incl_fn)))
    end
    return
end

function alloc_profile(path, f, bytes)
    # ~100 bytes per allocation on average is a rough guide; clamp to [0.0005, 0.05].
    rate = clamp(ALLOC_TARGET_SAMPLES / (bytes / 100), 0.0005, 0.05)
    f()   # warm
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = rate f()
    res = Profile.Allocs.fetch()
    by_type = Dict{String, Int}()
    by_site = Dict{String, Int}()
    for a in res.allocs
        by_type[string(a.type)] = get(by_type, string(a.type), 0) + a.size
        site = "?"
        for fr in a.stacktrace
            fr.from_c && continue
            file = string(fr.file)
            if startswith(file, MOL_SRC) || occursin("Symbolics", file) || occursin("SymbolicUtils", file) || occursin("ModelingToolkit", file)
                site = string(fr.func, " ", basename(file), ":", fr.line)
                break
            end
        end
        by_site[site] = get(by_site, site, 0) + a.size
    end
    open(path, "w") do io
        println(io, "# sampled allocations (sample_rate $rate), bytes scaled by 1/rate")
        for (title, d) in (("by type", by_type), ("by first MOL/Symbolics/SU/MTK frame", by_site))
            println(io, "\n## ", title)
            for (k, v) in first(sort(collect(d); by = last, rev = true), 40)
                println(io, rpad(round(Int, v / rate), 14), k)
            end
        end
    end
    return
end
