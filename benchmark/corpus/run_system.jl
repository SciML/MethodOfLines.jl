# Measure one corpus system in this (fresh) process and write one JSON file.
#
#   julia --project=benchmark/corpus benchmark/corpus/run_system.jl NAME OUT.json [PROFILE_DIR]
#
# The end-to-end number is the `pipeline` phase (symbolic_discretize through solve), measured
# by a second fresh process before anything here has compiled its stages.
#
# Every phase runs twice: the first call ("cold") includes compilation of whatever that
# phase has not yet compiled in this process, the second ("warm") is steady state. Phases
# run in order, so a phase's cold number only contains the compilation not already paid
# by an earlier phase (symbolic_discretize and dae_problem are warm after `discretize`).
# With PROFILE_DIR, flat profiles of the warm phases are written there as well.

using BenchmarkTools, JSON, Profile, Pkg
using SciMLBase, ModelingToolkit, MethodOfLines
using OrdinaryDiffEqSSPRK: SSPRK33

# The benchmark must exercise this checkout, not a registered MethodOfLines (`[sources]` in
# Project.toml is ignored before Julia 1.11): refuse to run against anything else.
const CHECKOUT = dirname(dirname(@__DIR__))
startswith(abspath(pathof(MethodOfLines)), CHECKOUT * "/") || error(
    "MethodOfLines is loaded from $(pathof(MethodOfLines)), not from this checkout ($CHECKOUT). ",
    "Run `Pkg.develop(path = \".\")` in the benchmark/corpus project from the repository root first."
)
include("systems.jl")
include("state.jl")
include("profiling.jl")

current_identity(name) = run_identity(
    name; scale = SCALE, checkout = CHECKOUT, project = Base.active_project(),
    dev_paths = [d.source for d in values(Pkg.dependencies()) if d.is_tracking_path && d.name != "MethodOfLines"],
    stack = get(ENV, "CORPUS_STACK", "registered")
)

const SKIP_WARM_AFTER_S = 300.0   # do not repeat a phase whose first call took longer

stats(t) = (;
    wall_s = t.time, bytes = t.bytes, gc_s = t.gctime,
    # @timed reports compilation time from Julia 1.11 on.
    compile_s = get(t, :compile_time, nothing), recompile_s = get(t, :recompile_time, nothing),
)

const PHASES = Dict{String, Any}()
const ERRORS = Dict{String, String}()
const WARM_CALLS = Dict{String, Function}()

# Run `f` twice, record both timings, and return the first result (nothing on error).
function phase!(name, f)
    try
        GC.gc()
        reset_peak_rss()
        # The barrier keeps inference of `f` from running before the timer starts.
        t1 = @timed Base.inferencebarrier(f)()
        entry = Dict{String, Any}("cold" => stats(t1), "warm" => nothing)
        if t1.time < SKIP_WARM_AFTER_S
            GC.gc()
            entry["warm"] = stats(@timed Base.inferencebarrier(f)())
        end
        entry["peak_rss_mb"] = peak_rss_mb()
        PHASES[name] = entry
        WARM_CALLS[name] = f
        println(
            stderr, "  $name: cold $(round(t1.time; digits = 3)) s, warm ",
            entry["warm"] === nothing ? "skipped" : "$(round(entry["warm"].wall_s; digits = 3)) s"
        )
        return t1.value
    catch e
        ERRORS[name] = first(sprint(showerror, e), 2000)
        println(stderr, "  $name FAILED: ", first(ERRORS[name], 300))
        return nothing
    end
end

function rhs_phase!(name, prob)
    prob === nothing && return
    try
        u0 = copy(prob.u0)
        p = prob.p
        f = prob.f   # assigned once: a second assignment would box it in the closure
        if prob isa SciMLBase.DAEProblem
            du0 = copy(prob.du0)
            res = similar(u0)
            call = () -> f(res, du0, u0, p, 0.0)
        else
            du = similar(u0)
            call = () -> f(du, u0, p, 0.0)
        end
        reset_peak_rss()
        call()
        b = @benchmark $call() samples = 200 evals = 1 seconds = 3
        PHASES[name] = Dict(
            "median_ns" => median(b).time, "min_ns" => minimum(b).time,
            "allocs" => b.allocs, "bytes" => b.memory, "samples" => length(b.times), "peak_rss_mb" => peak_rss_mb(),
        )
        WARM_CALLS[name] = call
        println(stderr, "  $name: median $(round(median(b).time / 1.0e3; digits = 2)) us, allocs $(b.allocs)")
    catch e
        ERRORS[name] = first(sprint(showerror, e), 2000)
        println(stderr, "  $name FAILED: ", first(ERRORS[name], 300))
    end
    return
end

function package_versions()
    keep = (
        "MethodOfLines", "ModelingToolkit", "ModelingToolkitBase", "Symbolics", "SymbolicUtils",
        "PDEBase", "SciMLBase", "DiffEqBase", "OrdinaryDiffEqCore", "OrdinaryDiffEqSSPRK", "SymbolicIndexingInterface",
    )
    return Dict(d.name => string(d.version, "#", first(something(d.git_revision, d.tree_hash, "local"), 7)) for (_, d) in Pkg.dependencies() if d.name in keep && d.version !== nothing)
end

# A short fixed-step solve: five steps of `dt`.
function short_solve(prob, tspan, dt)
    short = remake(prob; tspan = (tspan[1], tspan[1] + 5dt))
    sol = solve(short, SSPRK33(); dt, adaptive = false, save_everystep = false)
    SciMLBase.successful_retcode(sol) || error("solve returned $(sol.retcode)")
    return sol
end

# The complete explicit ODE pipeline.
function explicit_ode(pdesys, disc, dt)
    sys, tspan = symbolic_discretize(pdesys, disc)
    return short_solve(ODEProblem(mtkcompile(sys), nothing, tspan), tspan, dt)
end

# Entry point of the pipeline process: time only the pipeline.
function measure_pipeline(name, out)
    (; pdesys, disc, dt) = SYSTEMS[name]()
    phase!("pipeline", () -> explicit_ode(pdesys, disc, dt))
    open(io -> JSON.print(io, Dict("phases" => PHASES, "errors" => ERRORS)), out, "w")
    return
end

# Run `measure_pipeline` in a fresh process and record what it measured here.
function fresh_pipeline!(name, out)
    tmp = out * ".pipeline"
    threads = "$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive))"
    run(`$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=$threads $(@__FILE__) $name $tmp --pipeline`)
    d = JSON.parsefile(tmp)
    rm(tmp)
    merge!(PHASES, d["phases"])
    merge!(ERRORS, d["errors"])
    return
end

function main(name, out, profile_dir)
    haskey(SYSTEMS, name) || error("unknown system $name; known: $(sort(collect(keys(SYSTEMS))))")
    println(stderr, "== $name")
    flush(stderr)   # before the pipeline process appends to the same log
    # Only a resume (CORPUS_RETRY) of the same run may reuse what an earlier attempt wrote.
    resume = haskey(ENV, "CORPUS_RETRY")
    identity = current_identity(name)
    claim_results!(out, name, identity; resume)
    profile_dir === nothing || claim_profiles!(profile_dir, name, identity; resume)
    complete_result(out) || fresh_pipeline!(name, out)
    (; pdesys, disc, dt) = SYSTEMS[name]()

    prob = phase!("discretize", () -> discretize(pdesys, disc))
    sys_tspan = phase!("symbolic_discretize", () -> symbolic_discretize(pdesys, disc))
    sys_tspan === nothing && return finish(name, out, identity, prob, nothing, profile_dir)
    sys, tspan = sys_tspan

    # `discretize` builds a DAEProblem straight from the symbolic system; staggered
    # grids go through mtkcompile inside `discretize` instead, so there is no such phase.
    dae_called = prob isa SciMLBase.DAEProblem
    dae_called && phase!("dae_problem", () -> MethodOfLines._dae_problem(sys, tspan, disc))

    simp = phase!("mtkcompile", () -> mtkcompile(sys))
    odeprob = simp === nothing ? nothing : phase!("ode_problem", () -> ODEProblem(simp, nothing, tspan))

    if odeprob !== nothing
        # The MTK-generated RHS compiles on its first call; keep that out of the solve phase.
        u0, p = copy(odeprob.u0), odeprob.p
        du = similar(u0)
        phase!("rhs_first_call", () -> odeprob.f(du, u0, p, tspan[1]))
        phase!("solve", () -> short_solve(odeprob, tspan, dt))
    end
    rhs_phase!("rhs_discretize", prob)
    rhs_phase!("rhs_ode", odeprob)
    return finish(name, out, identity, prob, odeprob, profile_dir)
end

function finish(name, out, identity, prob, odeprob, profile_dir)
    meta = Dict(
        "julia" => string(VERSION), "threads" => Threads.nthreads(),
        "n_unknowns" => prob === nothing ? nothing : length(prob.u0),
        "problem_type" => prob === nothing ? nothing : string(nameof(typeof(prob))),
        "large" => name in LARGE, "scale" => SCALE, "stack" => get(ENV, "CORPUS_STACK", "registered"),
        "mol_path" => dirname(dirname(pathof(MethodOfLines))), "mol_checkout_sha" => identity["sha"], "identity" => identity, "peak_rss_mb" => maximum(
            (p["peak_rss_mb"] for p in values(PHASES) if haskey(p, "peak_rss_mb")); init = 0.0
        ), "versions" => package_versions(),
    )
    # A retry (after a profiler segfault) keeps the first attempt's timings, unless that attempt
    # recorded errors: then this attempt's complete result replaces it.
    write_result(out, Dict("system" => name, "meta" => meta, "phases" => PHASES, "errors" => ERRORS))
    if profile_dir !== nothing
        reset_peak_rss()
        profile_phases(name, profile_dir, WARM_CALLS, PHASES)
        # Rewrite the result with the profiling pass's own peak (the max over every CPU and
        # Allocs interval, which profiling.jl resets between) so it never hides in the phase numbers.
        d = JSON.parsefile(out)
        d["meta"]["profile_peak_rss_mb"] = max(
            peak_rss_mb(), PROFILE_PEAK_RSS[], get(d["meta"], "profile_peak_rss_mb", 0.0)
        )
        open(io -> JSON.print(io, d, 1), out, "w")
    end
    # Exit 3 when a phase threw so the scheduler records a failure; CORPUS_ALLOW_ERRORS
    # (comma-separated phase names) lists errors that are expected for a system.
    allowed = split(get(ENV, "CORPUS_ALLOW_ERRORS", ""), ',')
    unexpected = [ph for ph in keys(ERRORS) if !(ph in allowed)]
    isempty(unexpected) || (println(stderr, "phases failed: ", join(unexpected, ", ")); exit(3))
    return
end

if length(ARGS) >= 3 && ARGS[3] == "--pipeline"
    measure_pipeline(ARGS[1], ARGS[2])
else
    main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? ARGS[3] : nothing)
end
