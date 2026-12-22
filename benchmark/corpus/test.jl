# Tests of the harness's runner, crash retry and reports; no PDE is built or solved.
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
phase(s) = Dict{String, Any}("cold" => timing(s), "warm" => timing(s))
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
        @test count(contains("MISSING in OLD"), rows(text)) == 2
        @test all(contains("MISSING"), rows(text))
        @test compare(dir, base, result(pipeline = nothing))[1] == 1

        md = Aggregate.markdown(Dict("s" => result(), "old" => result(pipeline = nothing)))
        @test contains(md, "| old | 10 | **-** |")
        @test contains(md, "| **total** | | **-** |")
    end
end

include("profiling.jl")

@testset "pipeline process threads" begin
    show = "print(Threads.nthreads(:default), ',', Threads.nthreads(:interactive))"
    for (default, interactive) in ((1, 0), (2, 0), (2, 1))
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
timings(calls) = Dict{String, Any}(
    ph => Dict{String, Any}("cold" => (; wall_s = 0.01, bytes = 8000), "warm" => (; wall_s = 0.01, bytes = 8000))
        for ph in keys(calls)
)

@testset "a crashed profile phase is redone, a completed one kept" begin
    mktempdir() do dir
        file(suffix) = joinpath(dir, "s-mtkcompile" * suffix)
        n = Ref(0)
        # 50 CPU repetitions and the allocation warm-up pass, then the allocation profile fails
        crashing = Dict{String, Function}("mtkcompile" => () -> (n[] += 1) > 51 && error("crash"))
        @test_throws "crash" profile_phases("s", dir, crashing, timings(crashing))
        @test !isfile(file("-allocs.txt")) && isfile(file(".inprogress"))

        profile_phases("s", dir, calls(), timings(calls()); retry = true)
        @test isfile(file("-allocs.txt")) && isfile(file("-rss.json")) && !isfile(file(".inprogress"))

        write(file("-allocs.txt"), "kept")
        profile_phases("s", dir, calls(), timings(calls()); retry = true)
        @test read(file("-allocs.txt"), String) == "kept"

        write(joinpath(dir, "other-solve.json"), "{}")
        clear_profiles!(dir, "s")
        @test readdir(dir) == ["other-solve.json"]
    end
end

@testset "a file is written whole or not at all" begin
    mktempdir() do dir
        path = joinpath(dir, "report")
        @test_throws "crash" write_atomic(path) do io
            print(io, "half")
            flush(io)
            error("crash")
        end
        @test !ispath(path)
        write_atomic(io -> print(io, "whole"), path)
        @test read(path, String) == "whole"
    end
end

# run_corpus.sh with a `julia` that records its arguments, crashes on each first attempt at a
# system and writes a result on the retry.
@testset "runner" begin
    mktempdir() do dir
        write(
            joinpath(dir, "julia"), raw"""
            #!/bin/sh
            echo "$*" >> "$STUB_LOG"
            case "$2" in
                *run_system.jl) case "$*" in *--retry) echo '{}' > "$4" ;; *) exit 139 ;; esac ;;
            esac
            """
        )
        chmod(joinpath(dir, "julia"), 0o755)
        log, script = joinpath(dir, "calls"), joinpath(@__DIR__, "run_corpus.sh")
        function runner(args...)
            err = IOBuffer()
            cmd = addenv(`bash $script $args`, "PATH" => "$dir:$(ENV["PATH"])", "STUB_LOG" => log)
            code = run(pipeline(ignorestatus(cmd); stdout = devnull, stderr = err)).exitcode
            calls = isfile(log) ? readlines(log) : String[]
            rm(log; force = true)
            return code, calls, String(take!(err))
        end
        prefix, prof = joinpath(dir, "r"), joinpath(dir, "profiles")
        mkpath(prof)   # an empty directory is fine

        code, ran, _ = withenv("CORPUS_RETRY" => "1") do
            runner(prefix, "--profile", prof, "heat1d_dirichlet_neumann")
        end
        @test code == 0
        @test length(ran) == 3   # crashed attempt, retry, aggregation
        @test !contains(ran[1], "--retry") && endswith(ran[2], "profiles --retry")

        code, ran, message = runner(prefix, "heat1d_dirichlet_neumann")
        @test code == 2 && isempty(ran) && contains(message, "r.d is not empty")

        write(joinpath(prof, "old-solve.json"), "{}")
        code, ran, message = runner(joinpath(dir, "new"), "--profile", prof)
        @test code == 2 && isempty(ran) && contains(message, "profiles is not empty")

        write(joinpath(dir, "new.json"), "{}")
        code, ran, message = runner(joinpath(dir, "new"))
        @test code == 2 && isempty(ran) && contains(message, "new.json exists")
    end
end

@testset "a result directory holds each system once" begin
    mktempdir() do dir
        for name in ("s.json", "old.json")
            open(io -> JSON.print(io, result()), joinpath(dir, name), "w")
        end
        @test_throws "more than one result for s" Aggregate.main(dir, joinpath(dir, "all"), joinpath(dir, "md"))
    end
end

@testset "a missing time is not a total" begin
    skipped = result()
    skipped["phases"]["solve"]["warm"] = nothing
    for systems in (Dict("s" => skipped), Dict("s" => skipped, "t" => result()))
        cold, warm = split(Aggregate.markdown(systems), "### warm")
        @test contains(cold, "| **total** |") && !contains(cold, "**0.0**")
        row = only(filter(startswith("| **total**"), split(warm, '\n')))
        @test endswith(row, "| **-** |")   # solve, the last column
        @test contains(row, "**$(length(systems) * 8)") || contains(row, "**$(length(systems) * 8.0)")
    end
    # a phase that does not apply to one system does not make the column's total missing
    with_dae = result()
    with_dae["phases"]["dae_problem"] = phase(2.0)
    @test Aggregate.total(Dict("s" => with_dae, "t" => result()), "dae_problem", "cold") == 2.0
    # one that is absent because an earlier one threw does
    failed = result()
    delete!(failed["phases"], "solve")
    failed["errors"] = Dict("mtkcompile" => "boom")
    @test Aggregate.total(Dict("s" => failed, "t" => result()), "solve", "cold") === nothing

    mktempdir() do dir
        files = map((("old", result()), ("new", skipped))) do (name, r)
            path = joinpath(dir, "$name.json")
            systems = Dict("s" => r, "t" => merge(result(), Dict("system" => "t")))
            open(io -> JSON.print(io, Dict("systems" => systems)), path, "w")
            path
        end
        out = joinpath(dir, "compare.txt")
        @test open(io -> redirect_stdout(() -> Compare.main(files...), io), out, "w") == 1
        totals = filter(startswith("TOTAL"), readlines(out))
        @test all(contains("MISSING"), filter(contains("solve warm"), totals))
        @test count(contains("solve warm"), totals) == 2
        @test !contains(only(filter(contains("solve cold"), totals)), "MISSING")
    end
end

@testset "frames are attributed to their package" begin
    mktempdir() do dir
        source(parts...) = (path = joinpath(dir, parts...); mkpath(dirname(path)); write(path, ""); path)
        for (folder, toml) in (("some-checkout", "name = \"ModelingToolkit\"\n"), ("env", "[deps]\n"))
            write(joinpath(mkpath(joinpath(dir, folder)), "Project.toml"), toml)
        end
        @test owner(source("some-checkout", "src", "a.jl")) == "ModelingToolkit"
        @test owner(source("env", "a.jl")) == "other"
        write(joinpath(mkpath(joinpath(dir, "julia-project")), "JuliaProject.toml"), "name = \"Symbolics\"\n")
        @test owner(source("julia-project", "src", "a.jl")) == "Symbolics"
        @test owner("/home/x/.julia/packages/Symbolics/abc12/src/a.jl") == "Symbolics"
        @test owner("./promotion.jl") == "Base"
        @test owner(pathof(Profile)) == "Base"
        @test owner(@__FILE__) == "other"   # the harness, not MethodOfLines
        @test owner(joinpath(dirname(dirname(@__DIR__)), "src", "MethodOfLines.jl")) == "MethodOfLines"
    end
end

@testset "a profile without samples says so" begin
    mktempdir() do dir
        lidict = Dict{UInt64, Vector{Base.StackTraces.StackFrame}}()
        write_function_counts(joinpath(dir, "s-solve.json"), 1.0e-6, UInt64[], lidict)
        @test JSON.parsefile(joinpath(dir, "s-solve.json"))["samples"] == 0
        Hotspots.main(dir, joinpath(dir, "hot.md"))
        @test contains(read(joinpath(dir, "hot.md"), String), "| s | solve | no CPU samples")
    end
end

@testset "hotspot report" begin
    mktempdir() do dir
        prof = joinpath(dir, "profiles")
        mkpath(prof)
        write(joinpath(prof, "s-mtkcompile.inprogress"), "2")
        profile_phases("s", prof, calls(), timings(calls()); retry = true)
        report = joinpath(dir, "hot.md")
        Hotspots.main(prof, report)
        text = read(report, String)
        @test contains(text, "| s | mtkcompile | profiler crashed on this phase 2 times; no CPU or allocation profile |")
        @test contains(text, "solve 0.01 s")

        # repeated functions across two systems: counted once per system, summed per phase
        two = joinpath(dir, "two")
        mkpath(two)
        frames = Dict("MethodOfLines\tf\ta.jl:1" => 1.0, "MethodOfLines\tf\ta.jl:2" => 2.0, "Symbolics\t||\tb.jl:1" => 0.5)
        for (name, scale) in (("x", 1), ("y", 2))
            d = Dict(k => scale * v for (k, v) in frames)
            incl_fn = Dict("MethodOfLines\tf" => 3.0 * scale, "Symbolics\t||" => 0.5 * scale)
            open(joinpath(two, "$name-solve.json"), "w") do io
                JSON.print(io, Dict("wall_s" => 4.0 * scale, "samples" => 7, "inclusive_fn_s" => incl_fn, "inclusive_s" => d, "self_s" => d))
            end
        end
        Hotspots.main(two, report)
        text = read(report, String)
        @test contains(text, "solve 12.0 s")
        @test contains(text, "| `f` | MethodOfLines | a.jl:2 | 9.0 | 2 |")
        @test contains(text, "| `\\|\\|` | Symbolics | b.jl:1 | 1.5 | 2 |")
        @test findfirst("| `f` |", text)[1] < findfirst("| `\\|\\|` |", text)[1]
    end
end
