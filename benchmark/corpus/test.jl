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
    meta = Dict("n_unknowns" => 10, "versions" => Dict(), "julia" => "1", "mol_checkout_sha" => "a")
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
        @test length(rows(text)) == 2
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

@testset "a package is identified by what was resolved or checked out" begin
    mktempdir() do dir
        git(args...) = run(pipeline(`git -C $dir -c user.name=t -c user.email=t@t -c commit.gpgsign=false $args`; stdout = devnull))
        git("init")
        developed = (; tree_hash = nothing, source = dir, git_revision = nothing)
        git("commit", "--allow-empty", "-m", "a")
        first_commit = revision(developed)
        git("commit", "--allow-empty", "-m", "b")
        @test revision(developed) == commit(dir)[1:7] != first_commit
        # a tracked branch name does not stand in for the resolved tree
        @test revision((; tree_hash = "0123456789abcdef", source = dir, git_revision = "main")) == "0123456"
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
        @test isfile(file("-allocs.txt")) && !isfile(file(".inprogress"))
        @test JSON.parsefile(file(".json"))["samples"] > 0   # a live profile survives `awake_samples`

        write(file("-allocs.txt"), "kept")
        profile_phases("s", dir, calls(), timings(calls()); retry = true)
        @test read(file("-allocs.txt"), String) == "kept"
    end
end

@testset "a profile that filled the buffer is not ranked" begin
    mktempdir() do dir
        # what an earlier attempt may have written is replaced, whichever outcome it had
        write(joinpath(dir, "s-solve.json"), "{}")
        write(joinpath(dir, "s-solve.txt"), "stale")
        profile_phases("s", dir, calls(), timings(calls()); buffer = 100)
        for ph in ("mtkcompile", "solve")
            @test !isfile(joinpath(dir, "s-$ph.json")) && !isfile(joinpath(dir, "s-$ph.txt"))
            @test contains(read(joinpath(dir, "s-$ph-skipped.txt"), String), "buffer filled")
            @test isfile(joinpath(dir, "s-$ph-allocs.txt"))
        end
        cold = Dict{String, Any}("solve" => Dict{String, Any}("cold" => (; wall_s = 0.01, bytes = 10 * Int64(2)^30), "warm" => nothing))
        profile_phases("s", dir, Dict{String, Function}("solve" => calls()["solve"]), cold)
        @test isfile(joinpath(dir, "s-solve.json")) && !isfile(joinpath(dir, "s-solve-skipped.txt"))
        @test startswith(read(joinpath(dir, "s-solve-allocs.txt"), String), "# skipped: the cold call allocates 10.0 GiB")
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
        # the staged file vanishes, so publication fails: the old file stays
        @test_throws SystemError write_atomic(path) do io
            foreach(f -> f == "report" || rm(joinpath(dir, f)), readdir(dir))
        end
        @test read(path, String) == "whole"
        write_atomic(io -> print(io, "new"), path)
        @test read(path, String) == "new"
        empty = mkdir(joinpath(dir, "empty"))
        full = mkdir(joinpath(dir, "full"))
        write(joinpath(full, "sentinel"), "mine")
        for target in (empty, full)
            @test_throws SystemError write_atomic(io -> print(io, "x"), target)
        end
        @test isdir(empty) && read(joinpath(full, "sentinel"), String) == "mine"
        @test sort(readdir(dir)) == ["empty", "full", "report"]   # no staged file is left
    end
end

@testset "a directory where a profile file goes is kept" begin
    only_solve() = Dict{String, Function}("solve" => calls()["solve"])
    # the crash marker, the allocation report, and the report of a phase given up on
    for (suffix, crashed) in ((".inprogress", false), ("-allocs.txt", false), ("-allocs.txt", true))
        mktempdir() do dir
            target = mkdir(joinpath(dir, "s-solve" * suffix))
            write(joinpath(target, "sentinel"), "mine")
            crashed && write(joinpath(dir, "s-solve.inprogress"), "2")
            @test_throws SystemError profile_phases("s", dir, only_solve(), timings(only_solve()); retry = crashed)
            @test read(joinpath(target, "sentinel"), String) == "mine"
        end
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
        out, name = joinpath(dir, "r"), "heat1d_dirichlet_neumann"

        code, ran, _ = withenv("CORPUS_RETRY" => "1") do
            runner(out, "--profile", name)
        end
        @test code == 0
        @test length(ran) == 3   # crashed attempt, retry, aggregation
        @test !contains(ran[1], "--retry") && endswith(ran[2], "r/profiles --retry")
        @test isfile(joinpath(out, "systems", "$name.json"))
        @test endswith(ran[3], "$out/systems $out/corpus.json $out/corpus.md")

        # anything already at OUT_DIR is refused and left alone
        file, empty, link, target = joinpath.(dir, ("file", "empty", "link", "target"))
        write(file, "mine")
        mkpath(empty)
        symlink(target, link)   # dangling
        for existing in (out, file, empty, link, link * "/")
            code, ran, message = runner(existing, name)
            @test code == 2 && isempty(ran) && contains(message, "another OUT_DIR")
        end
        @test read(file, String) == "mine" && isempty(readdir(empty)) && !ispath(target)

        code, ran, message = withenv("LIGHT_JOBS" => "2") do
            runner(joinpath(dir, "twice"), name, name)
        end
        @test code == 2 && isempty(ran) && contains(message, "named twice")
        @test !ispath(joinpath(dir, "twice"))
    end
end

# The real run_system.jl, copied into a fake checkout, with stubs for the packages it loads.
@testset "only this checkout's MethodOfLines is measured" begin
    mktempdir() do dir
        package(path, name, body = "") =
            (mkpath(joinpath(path, "src")); write(joinpath(path, "src", "$name.jl"), "module $name\n$body\nend\n"))
        stubs = joinpath(dir, "stubs")
        # every package loaded before the guard, so that nothing real has to compile
        package(joinpath(stubs, "BenchmarkTools"), "BenchmarkTools", "export @benchmark\nmacro benchmark(args...) end")
        package(joinpath(stubs, "Profile"), "Profile", "macro profile(a...) end\nmodule Allocs\nmacro profile(a...) end\nend")
        for name in ("JSON", "Pkg", "SciMLBase", "ModelingToolkit")
            package(joinpath(stubs, name), name)
        end
        package(joinpath(stubs, "OrdinaryDiffEqSSPRK"), "OrdinaryDiffEqSSPRK", "const SSPRK33 = nothing")
        checkout = joinpath(dir, "MethodOfLines")
        script = joinpath(mkpath(joinpath(checkout, "benchmark", "corpus")), "run_system.jl")
        cp(joinpath(@__DIR__, "run_system.jl"), script)
        nested = joinpath(checkout, ".forge", "other")
        package(checkout, "MethodOfLines")
        package(joinpath(nested, "MethodOfLines"), "MethodOfLines")
        # the error of the script with MethodOfLines found in `parent`
        function failure(parent, args...)
            err = IOBuffer()
            cmd = addenv(
                `$(Base.julia_cmd()) --startup-file=no --project=$dir $script $args`,
                "JULIA_LOAD_PATH" => join([stubs, parent], ':'),
                "JULIA_DEPOT_PATH" => join([joinpath(dir, "depot"); DEPOT_PATH], ':')
            )
            run(pipeline(ignorestatus(cmd); stdout = devnull, stderr = err))
            return String(take!(err))
        end
        @test contains(failure(nested), "not from this checkout")
        @test contains(failure(dir), "systems.jl")   # past the guard: the fake checkout has no systems

        # a run that dies keeps the result already at its output path
        cp(joinpath(@__DIR__, "profiling.jl"), joinpath(dirname(script), "profiling.jl"))
        write(joinpath(dirname(script), "systems.jl"), "const SYSTEMS = Dict(\"s\" => () -> error(\"died\"))\n")
        out = joinpath(dir, "s.json")
        write(out, "earlier")
        @test contains(failure(dir, "s", out), "died")
        @test read(out, String) == "earlier"

        # OUT.json may not be one of the profile files, however its directory is spelled
        profiles = mkdir(joinpath(dir, "profiles"))
        symlink(profiles, joinpath(dir, "alias"))
        for folder in (profiles, joinpath(dir, "alias")), file in ("s-solve.json", "s-solve.inprogress")
            out = joinpath(folder, file)
            write(out, "earlier")
            @test contains(failure(dir, "s", out, profiles), "one of the profile files")
            @test read(out, String) == "earlier"
        end
        @test contains(failure(dir, "s", joinpath(profiles, "s.json"), profiles), "died")   # any other name runs
    end
end

@testset "a result directory holds each system once" begin
    mktempdir() do dir
        for name in ("s.json", "old.json")
            open(io -> JSON.print(io, result()), joinpath(dir, name), "w")
        end
        @test_throws "more than one result for s" Aggregate.main(dir, joinpath(dir, "all"), joinpath(dir, "md"))
        other = result()
        other["system"], other["meta"]["julia"] = "t", "2"
        open(io -> JSON.print(io, other), joinpath(dir, "old.json"), "w")
        @test_throws "different Julia or package versions" Aggregate.main(dir, joinpath(dir, "all"), joinpath(dir, "md"))
        other["meta"]["julia"], other["meta"]["mol_checkout_sha"] = "1", "b"
        open(io -> JSON.print(io, other), joinpath(dir, "old.json"), "w")
        @test_throws "checkout commits" Aggregate.main(dir, joinpath(dir, "all"), joinpath(dir, "md"))
    end
end

@testset "a system of unknown size is not compared" begin
    unsized = result()
    unsized["meta"]["n_unknowns"] = nothing
    mktempdir() do dir
        for (old, new) in ((unsized, result(pipeline = 1.0)), (result(), unsized))
            code, text = compare(dir, old, new)
            @test code == 1
            @test contains(text, "not compared") && isempty(rows(text))
        end
    end
end

@testset "a time missing from NEW fails the comparison" begin
    skipped = result()
    skipped["phases"]["solve"]["warm"] = nothing
    mktempdir() do dir
        code, text = compare(dir, result(), skipped)
        @test code == 1
        @test count(contains("MISSING in NEW"), split(text, '\n')) == 2   # warm seconds and bytes
        @test !contains(text, "TOTAL")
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
        # a depot package, and a developed one below an unrelated `packages` directory
        for (parts, name) in ((("share", "julia", "packages", "Symbolics", "abc12"), "Symbolics"), (("packages", "work", "checkout"), "ModelingToolkit"))
            write(joinpath(mkpath(joinpath(dir, parts...)), "Project.toml"), "name = \"$name\"\n")
            @test owner(source(parts..., "src", "a.jl")) == name
        end
        # a Julia installed below a directory called `packages`
        @test owner("/opt/packages/julias/julia-1.12/share/julia/stdlib/v1.12/Profile/src/Profile.jl") == "Base"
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
        @test contains(text, "| solve |")
        # a result file in the same directory is not a profile
        open(io -> JSON.print(io, result()), joinpath(prof, "heat.json"), "w")
        open(io -> JSON.print(io, result()), joinpath(prof, "after-fix.json"), "w")
        Hotspots.main(prof, report)
        @test read(report, String) == text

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
        @test contains(text, "| `f` | MethodOfLines | a.jl:2 | 9.0 | 2 |")
        @test contains(text, "| `\\|\\|` | Symbolics | b.jl:1 | 1.5 | 2 |")
        @test findfirst("| `f` |", text)[1] < findfirst("| `\\|\\|` |", text)[1]

        # a location is weighed over all profiles, not by its largest single one
        spread = joinpath(dir, "spread")
        mkpath(spread)
        for (name, loc, v) in (("x", "a.jl:1", 3.0), ("y", "a.jl:1", 3.0), ("z", "b.jl:2", 4.0))
            counts = Dict("MethodOfLines\th\t$loc" => v)
            d = Dict("wall_s" => v, "samples" => 7, "inclusive_fn_s" => Dict("MethodOfLines\th" => v), "inclusive_s" => counts, "self_s" => counts)
            open(io -> JSON.print(io, d), joinpath(spread, "$name-solve.json"), "w")
        end
        Hotspots.main(spread, report)
        @test count("| `h` | MethodOfLines | a.jl:1 | 10.0 | 3 |", read(report, String)) == 2

        # each ranking names the line that dominates its own measure
        apart = joinpath(dir, "apart")
        mkpath(apart)
        d = Dict(
            "wall_s" => 4.0, "samples" => 7, "inclusive_fn_s" => Dict("MethodOfLines\tg" => 3.0),
            "inclusive_s" => Dict("MethodOfLines\tg\tcallees.jl:3" => 3.0, "MethodOfLines\tg\tbody.jl:4" => 1.0),
            "self_s" => Dict("MethodOfLines\tg\tbody.jl:4" => 1.0)
        )
        open(io -> JSON.print(io, d), joinpath(apart, "x-solve.json"), "w")
        # in `w` the function is only a caller: that counts for inclusive time, not for self time
        caller = merge(d, Dict("self_s" => Dict{String, Float64}()))
        open(io -> JSON.print(io, caller), joinpath(apart, "w-solve.json"), "w")
        Hotspots.main(apart, report)
        inclusive, self_time = split(read(report, String), "### Self (")
        @test contains(inclusive, "| `g` | MethodOfLines | callees.jl:3 | 6.0 | 2 |")
        @test contains(self_time, "| `g` | MethodOfLines | body.jl:4 | 1.0 | 1 |")
    end
end
