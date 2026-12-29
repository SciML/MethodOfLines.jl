# Flat profiles of the warm phases. For each phase writes
#   DIR/<system>-<phase>.txt   Profile.print(format = :flat, sortedby = :count)
#   DIR/<system>-<phase>.json  per-function self and inclusive sample counts, scaled to
#                              seconds per call by the phase's warm wall time
#   DIR/<system>-<phase>-allocs.txt  allocation profile (types and call sites by bytes)
#   DIR/<system>-<phase>-skipped.txt why the phase has no (complete) profile

using JSON, Profile

const PROFILED = ("discretize", "dae_problem", "mtkcompile", "ode_problem", "solve")
const PROFILE_SECONDS = 2.0      # sample for at least this long per phase
const PROFILE_MAX_REPS = 50
# Profile.Allocs keeps a stack trace per sampled allocation, so its memory grows with the
# number of allocations of the profiled call. Skip phases that allocate more than this per
# call and size the sample rate so about ALLOC_TARGET_SAMPLES allocations are recorded.
const ALLOC_MAX_BYTES = 8 * Int64(2)^30
const ALLOC_TARGET_SAMPLES = 50_000

commit(path) = try
    readchomp(`git -C $path rev-parse HEAD`)
catch
    "unknown"
end

# What of a package was measured: its resolved tree, or for a developed one (which has none)
# its checkout's commit. Not the tracked revision, which may be a branch name.
revision(info) = first(info.tree_hash === nothing ? commit(info.source) : info.tree_hash, 7)

# Peak resident set since the last reset (clear_refs "5" resets VmHWM), in MiB.
function peak_rss_mb()
    for l in eachline("/proc/self/status")
        startswith(l, "VmHWM:") && return parse(Int, split(l)[2]) / 1024
    end
    return NaN
end
reset_peak_rss() = write("/proc/self/clear_refs", "5")

# Julia flag giving a child the same thread pools. Julia 1.10 and 1.11 reject a zero
# interactive count; 1.12 on adds an interactive thread unless the count is given.
function thread_flag(default = Threads.nthreads(:default), interactive = Threads.nthreads(:interactive))
    return interactive > 0 || VERSION >= v"1.12" ? "--threads=$default,$interactive" : "--threads=$default"
end

# A crash or failure leaves the old file or a whole new one. A directory is never replaced.
function write_atomic(write_to, path)
    partial, io = mktemp(dirname(abspath(path)))
    try
        try
            write_to(io)
        finally
            close(io)
        end
        # rename(2) itself: Julia 1.10's `mv(force = true)` removes the destination first.
        systemerror("rename to $path", ccall(:rename, Cint, (Cstring, Cstring), partial, path) != 0)
    finally
        rm(partial; force = true)
    end
    return
end

# Every file `profile_phases` can write for `system`.
profile_names(system) = ["$system-$ph$suffix" for ph in PROFILED for suffix in (".json", ".txt", "-skipped.txt", "-allocs.txt", ".inprogress")]

# `retry`: an earlier attempt of this run crashed; keep the phases it completed.
function profile_phases(system, dir, calls, phases; retry = false, buffer = 20_000_000)
    mkpath(dir)
    Profile.init(n = buffer, delay = 0.001)
    for ph in PROFILED
        haskey(calls, ph) || continue
        # Profiling can segfault in the Julia runtime; a retry continues after the phases already written.
        if retry && isfile(joinpath(dir, "$system-$ph-allocs.txt"))
            continue
        end
        # A marker survives a crash; a phase that crashed twice is skipped rather than retried forever.
        marker = joinpath(dir, "$system-$ph.inprogress")
        crashes = retry && isfile(marker) ? parse(Int, read(marker, String)) : 0
        if crashes >= 2
            left = isfile(joinpath(dir, "$system-$ph.json")) ? "no allocation profile" : "no CPU or allocation profile"
            reason = "profiler crashed on this phase $crashes times; $left"
            write_atomic(io -> print(io, reason), joinpath(dir, "$system-$ph-skipped.txt"))
            write_atomic(io -> println(io, "# skipped: ", reason), joinpath(dir, "$system-$ph-allocs.txt"))
            continue
        end
        write_atomic(io -> print(io, crashes + 1), marker)
        f = calls[ph]
        warm = phases[ph]["warm"]
        wall = something(warm, phases[ph]["cold"]).wall_s
        reps = clamp(ceil(Int, PROFILE_SECONDS / wall), 1, PROFILE_MAX_REPS)
        GC.gc()
        Profile.clear()
        elapsed = @elapsed Profile.@profile for _ in 1:reps
            f()
        end
        # Without a warm timing, scale by the profiled (warm) calls, not by the cold one.
        warm === nothing && (wall = elapsed / reps)
        base = joinpath(dir, "$system-$ph")
        # A full buffer holds only the start of the calls, which would rank as the whole.
        if Profile.is_buffer_full()
            write_atomic(io -> print(io, "the profile buffer filled before the calls ended: no CPU profile"), base * "-skipped.txt")
            stale = (".txt", ".json")
        else
            data, lidict = Profile.retrieve()
            data = awake_samples(data)
            write_atomic(base * ".txt") do io
                println(io, "# $system $ph: $reps calls, warm wall $(round(wall; digits = 4)) s per call")
                Profile.print(IOContext(io, :displaysize => (100, 240)), data, lidict; format = :flat, sortedby = :count, mincount = max(2, reps), noisefloor = 0)
            end
            write_function_counts(base * ".json", wall, data, lidict)
            stale = ("-skipped.txt",)
        end
        # An earlier attempt may have left the other outcome.
        foreach(suffix -> isfile(base * suffix) && rm(base * suffix), stale)
        bytes = something(phases[ph]["warm"], phases[ph]["cold"]).bytes
        # The allocation report marks the phase complete, so it gets its name only after
        # everything else of the phase is on disk.
        write_atomic(base * "-allocs.txt") do io
            if bytes > ALLOC_MAX_BYTES
                println(io, "# skipped: the $(warm === nothing ? "cold" : "warm") call allocates $(round(bytes / 2^30; digits = 1)) GiB (> cap)")
            else
                alloc_profile(io, f, bytes)
            end
        end
        rm(marker)
    end
    return
end

const OWNERS = Dict{String, String}()

# Owning package of a source file: Base for Julia's own sources (stdlibs included), else the
# name in the nearest `Project.toml` above it (depot and path-developed packages alike).
owner(file) = get!(() -> find_owner(string(file)), OWNERS, string(file))

function find_owner(f)
    # Matched on the layout, not on `Sys.BINDIR`: frames can carry the build machine's paths.
    (startswith(f, "./") || occursin(r"/share/julia/(base|stdlib|Compiler)/|/julia/stdlib/", f)) && return "Base"
    dir = dirname(f)
    while isabspath(dir) && dir != dirname(dir)
        projects = filter(isfile, joinpath.(dir, ("JuliaProject.toml", "Project.toml")))
        if !isempty(projects)
            name = match(r"^name *= *\"([^\"]+)\""m, read(first(projects), String))
            return name === nothing ? "other" : String(name.captures[1])
        end
        dir = dirname(dir)
    end
    return (occursin("/julia/", f) || occursin("/base/", f)) ? "Base" : "other"
end

# `data` without the samples of sleeping threads: idle scheduler time is not part of the
# profiled call, and counting it would take time away from the frames that did the work.
# This reads Profile's private record layout; test.jl runs it on a live profile.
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

# Self and inclusive samples per (function, file:line), as seconds per call. The fields of a key
# are tab-separated: function names may contain any punctuation.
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
            key = string(owner(fi.file), "\t", fi.func, "\t", basename(string(fi.file)), ":", fi.line)
            if leaf
                self[key] = get(self, key, 0) + 1
                total += 1
                leaf = false
            end
            fn_key = string(owner(fi.file), "\t", fi.func)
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
    scale(d) = Dict(k => v / total * wall for (k, v) in d)
    write_atomic(path) do io
        JSON.print(io, Dict("wall_s" => wall, "samples" => total, "self_s" => scale(self), "inclusive_s" => scale(incl), "inclusive_fn_s" => scale(incl_fn)))
    end
    return
end

function alloc_profile(io, f, bytes)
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
            pkg = owner(file)
            if pkg in ("MethodOfLines", "Symbolics", "SymbolicUtils") || startswith(pkg, "ModelingToolkit")
                site = string(fr.func, " ", basename(file), ":", fr.line)
                break
            end
        end
        by_site[site] = get(by_site, site, 0) + a.size
    end
    println(io, "# $(length(res.allocs)) sampled allocations (sample_rate $rate), bytes scaled by 1/rate")
    for (title, d) in (("by type", by_type), ("by first MOL/Symbolics/SU/MTK frame", by_site))
        println(io, "\n## ", title)
        for (k, v) in first(sort(collect(d); by = last, rev = true), 40)
            println(io, rpad(round(Int64, v / rate), 14), k)
        end
    end
    return
end
