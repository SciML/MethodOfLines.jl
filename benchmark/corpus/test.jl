# Tests of the harness's retry/resume state and reports; no PDE is built or solved.
#
#   julia --project=benchmark/corpus benchmark/corpus/test.jl

using JSON, Profile, Test

module Aggregate
    include("aggregate.jl")
end
module Compare
    include("compare.jl")
end
module Hotspots
    include("hotspots.jl")
end

timing(s) = Dict("wall_s" => s, "bytes" => 100, "gc_s" => 0.0)
phase(s) = Dict("cold" => timing(s), "warm" => timing(s))
function result(; discretize = 9.0, pipeline = 20.0)
    phases = Dict{String, Any}(
        "discretize" => phase(discretize), "mtkcompile" => phase(8.0),
        "ode_problem" => phase(5.0), "solve" => phase(7.0)
    )
    pipeline === nothing || (phases["pipeline"] = phase(pipeline))
    meta = Dict("n_unknowns" => 10, "versions" => Dict(), "julia" => "1")
    return Dict("system" => "s", "meta" => meta, "phases" => phases, "errors" => Dict())
end

# Exit status and printed table of compare.jl for two one-system results.
function compare(dir, old, new)
    files = map((("old.json", old), ("new.json", new))) do (name, r)
        path = joinpath(dir, name)
        open(io -> JSON.print(io, Dict("systems" => Dict("s" => r))), path, "w")
        path
    end
    out = joinpath(dir, "compare.txt")
    code = open(io -> redirect_stdout(() -> Compare.main(files...), io), out, "w")
    return code, read(out, String)
end
rows(text) = filter(contains("END-TO-END"), split(text, '\n'))

@testset "end-to-end is the measured pipeline" begin
    mktempdir() do dir
        base, slower = result(), result(discretize = 18.0)
        for which in ("cold", "warm")
            @test Aggregate.e2e(base, which) == Aggregate.e2e(slower, which) == 20.0
            @test Aggregate.e2e(result(pipeline = nothing), which) === nothing
        end
        code, text = compare(dir, base, slower)
        @test code == 1   # the isolated `discretize` phase did regress
        @test length(rows(text)) == 4
        @test !any(contains("REGRESSION"), rows(text))

        code, text = compare(dir, base, result(pipeline = 30.0))
        @test code == 1
        @test all(contains("REGRESSION"), rows(text))

        # a historical OLD file is reported, not summed from its phases
        code, text = compare(dir, result(pipeline = nothing), base)
        @test code == 0
        @test all(contains("MISSING in OLD"), rows(text))
        @test compare(dir, base, result(pipeline = nothing))[1] == 1

        md = Aggregate.markdown(Dict("s" => result(), "old" => result(pipeline = nothing)))
        @test contains(md, "| old | 10 | **-** |")
        @test contains(md, "| **total** | | **-** |")
    end
end

include("state.jl")
include("profiling.jl")

# A checkout with one source file, and the identity of a run in it.
function identity_in(root; system = "s", scale = 1.0)
    return run_identity(system; scale, checkout = root, project = joinpath(root, "Project.toml"))
end
function checkout(dir)
    mkpath(joinpath(dir, "src"))
    write(joinpath(dir, "src", "a.jl"), "a = 1\n")
    write(joinpath(dir, "Project.toml"), "[deps]\n")
    return dir
end

@testset "run identity" begin
    mktempdir() do dir
        root = checkout(dir)
        base = identity_in(root)
        @test identity_in(root) == base
        mkpath(joinpath(root, "benchmark", "corpus", "out.d"))   # outputs are not source
        write(joinpath(root, "benchmark", "corpus", "out.d", "s.json"), "{}")
        @test identity_in(root) == base
        @test identity_in(root; system = "other") != base
        @test identity_in(root; scale = 0.5) != base
        write(joinpath(root, "src", "a.jl"), "a = 2\n")   # uncommitted edit
        @test identity_in(root)["source"] != base["source"]
        write(joinpath(root, "Manifest.toml"), "julia_version = \"1\"\n")
        @test identity_in(root)["environment"] != base["environment"]
        @test haskey(base, "threads") && haskey(base, "julia")
    end
end

@testset "pipeline process threads" begin
    show = "print(Threads.nthreads(:default), ',', Threads.nthreads(:interactive))"
    for (default, interactive) in ((1, 0), (2, 1))
        flag = thread_flag(default, interactive)
        @test readchomp(`$(Base.julia_cmd()) --startup-file=no $flag -e $show`) == "$default,$interactive"
    end
end

@testset "idle samples are not attributed" begin
    # A sample block is: instruction pointers, thread, task, clock, sleep state (1 running,
    # 2 sleeping), 0, 0.
    block(ip, state) = UInt64[ip, 1, 7, 99, state, 0, 0]
    frame(name) = [Base.StackTraces.StackFrame(name, :a, 1)]
    lidict = Dict{UInt64, Vector{Base.StackTraces.StackFrame}}(1000 => frame(:work), 2000 => frame(:poptask))
    data = [block(1000, 1); block(2000, 2); block(1000, 1); block(2000, 2)]
    mktempdir() do dir
        path = joinpath(dir, "p.json")
        write_function_counts(path, 3.0, awake_samples(data), lidict)
        d = JSON.parsefile(path)
        @test d["samples"] == 2
        @test only(values(d["self_s"])) == 3.0
        @test !any(contains("poptask"), keys(d["inclusive_s"]))
    end
end

calls() = Dict{String, Function}("mtkcompile" => () -> sum(rand(10^6)), "solve" => () -> sum(rand(10^6)))
timings() = Dict{String, Any}(
    ph => Dict{String, Any}("cold" => (; wall_s = 0.01, bytes = 8000), "warm" => (; wall_s = 0.01, bytes = 8000))
        for ph in keys(calls())
)

@testset "resume" begin
    mktempdir() do dir
        root = checkout(joinpath(dir, "checkout"))
        out, prof = joinpath(dir, "s.json"), joinpath(dir, "profiles")
        artifact(suffix) = joinpath(prof, "s-mtkcompile" * suffix)
        kept_files = ["s-mtkcompile" * x for x in (".json", "-allocs.txt")]

        function attempt(value; resume, identity = identity_in(root))
            claim_results!(out, identity; resume)
            claim_profiles!(prof, "s", identity; resume)
            write_result(out, Dict("meta" => Dict("identity" => identity), "value" => value, "errors" => Dict()))
            return JSON.parsefile(out)["value"]
        end

        @test attempt(1; resume = false) == 1
        profile_phases("s", prof, calls(), timings())
        write(artifact(".inprogress"), "1")
        foreach(f -> write(joinpath(prof, f), "first"), kept_files)

        # unchanged retry: first successful timing, profiles and marker survive
        @test attempt(2; resume = true) == 1
        @test all(f -> read(joinpath(prof, f), String) == "first", kept_files)
        @test isfile(artifact(".inprogress"))

        # changed scale, then changed source: everything is replaced
        for (value, change) in ((3, () -> nothing), (4, () -> write(joinpath(root, "src", "a.jl"), "a = 2\n")))
            change()
            foreach(f -> write(joinpath(prof, f), "stale"), kept_files)
            write(artifact(".inprogress"), "2")
            @test attempt(value; resume = true, identity = identity_in(root; scale = 0.5)) == value
            @test !any(f -> isfile(joinpath(prof, f)), kept_files)
            @test !isfile(artifact(".inprogress"))
        end

        # a fresh (not resumed) run of the same workload also replaces them
        @test attempt(5; resume = false, identity = identity_in(root; scale = 0.5)) == 5

        # another system written to the same output path is not reused
        other = identity_in(root; system = "other")
        claim_results!(out, other; resume = false)
        write_result(out, Dict("meta" => Dict("identity" => other), "value" => 6, "errors" => Dict()))
        @test attempt(7; resume = true, identity = identity_in(root; scale = 0.5)) == 7

        # a result with errors is replaced by the retry
        meta = Dict("identity" => other)
        write_result(joinpath(dir, "e.json"), Dict("meta" => meta, "errors" => Dict("solve" => "boom")))
        @test !complete_result(joinpath(dir, "e.json"))
        write_result(joinpath(dir, "e.json"), Dict("meta" => meta, "errors" => Dict()))
        @test complete_result(joinpath(dir, "e.json"))
    end
end

@testset "reports reject mixed workloads" begin
    mktempdir() do dir
        root = checkout(joinpath(dir, "checkout"))
        results, prof = joinpath(dir, "results"), joinpath(dir, "profiles")
        mkpath(results)
        mkpath(prof)
        for (name, scale) in (("a", 1.0), ("b", 0.5))
            r = result()
            r["system"] = name
            r["meta"]["identity"] = identity_in(root; system = name, scale)
            open(io -> JSON.print(io, r), joinpath(results, "$name.json"), "w")
            claim_profiles!(prof, name, r["meta"]["identity"]; resume = false)
            write(joinpath(prof, "$name-solve.json"), "{}")
        end
        @test_throws "different workloads" Aggregate.main(results, joinpath(dir, "all.json"), joinpath(dir, "all.md"))
        @test_throws "different workloads" Hotspots.main(prof, joinpath(dir, "hot.md"))
    end
end

@testset "hotspot report rejects unidentified beside identified" begin
    mktempdir() do dir
        d = Dict("wall_s" => 1.0, "inclusive_s" => Dict(), "self_s" => Dict())
        foreach(name -> open(io -> JSON.print(io, d), joinpath(dir, "$name-solve.json"), "w"), ("a", "b"))
        report = joinpath(dir, "hot.md")
        Hotspots.main(dir, report)   # a directory from before identities were recorded
        claim!(joinpath(dir, "b.profile-identity"), String[], Dict("system" => "b"); resume = true)
        @test_throws "different workloads" Hotspots.main(dir, report)
    end
end

@testset "hotspot report" begin
    mktempdir() do dir
        prof = joinpath(dir, "profiles")
        mkpath(prof)
        write(joinpath(prof, "s-mtkcompile.inprogress"), "2")
        claim_profiles!(prof, "s", Dict("system" => "s"); resume = false)
        write(joinpath(prof, "s-mtkcompile.inprogress"), "2")
        withenv("CORPUS_RETRY" => "1") do
            profile_phases("s", prof, calls(), timings())
        end
        report = joinpath(dir, "hot.md")
        Hotspots.main(prof, report)
        text = read(report, String)
        @test contains(text, "| s | mtkcompile | profiler crashed on this phase 2 times; no CPU or allocation profile |")
        @test contains(text, "solve 0.01 s")

        # repeated functions across two systems: counted once per system, summed per phase
        two = joinpath(dir, "two")
        mkpath(two)
        frames = Dict("MethodOfLines|f|a.jl:1" => 1.0, "MethodOfLines|f|a.jl:2" => 2.0, "Symbolics|g|b.jl:1" => 0.5)
        for (name, scale) in (("x", 1), ("y", 2))
            d = Dict(k => scale * v for (k, v) in frames)
            open(joinpath(two, "$name-solve.json"), "w") do io
                JSON.print(io, Dict("wall_s" => 4.0 * scale, "inclusive_s" => d, "self_s" => d))
            end
        end
        Hotspots.main(two, report)
        text = read(report, String)
        @test contains(text, "solve 12.0 s")
        @test contains(text, "| `f` | MethodOfLines | a.jl:2 | 9.0 | 2 |")
        @test contains(text, "| `g` | Symbolics | b.jl:1 | 1.5 | 2 |")
        @test findfirst("| `f` |", text)[1] < findfirst("| `g` |", text)[1]
    end
end
