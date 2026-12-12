# Packages and inclusions
using ModelingToolkit, MethodOfLines, LinearAlgebra, Test, OrdinaryDiffEq, NonlinearSolve,
    DomainSets
using ModelingToolkit: Differential
using SciMLBase
using OrdinaryDiffEqLowOrderRK: Euler
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

@testset "Test 00a: Test solution interface, time dependent" begin
    # Parameters, variables, and derivatives
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)

    # 1D PDE and boundary conditions
    eq = Dt(u(t, x, y)) ~ -Dx(u(t, x, y)) + Dy(u(t, x, y))

    asf(x, y) = (0.5 / (0.2 * sqrt(2.0 * 3.1415))) * exp(-(x + y - 1.0)^2 / (2.0 * 0.2^2))
    bcs = [
        u(0, x, y) ~ asf(x, y),
        u(t, 0, y) ~ u(t, 2, y),
        u(t, x, 0) ~ u(t, x, 2),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(0.0, 2.0),
        x ∈ Interval(0.0, 2.0),
        y ∈ Interval(0.0, 2.0),
    ]

    # PDE system
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    # Method of lines discretization
    dx = dy = 2 / 8
    order = 1
    discretization = MOLFiniteDifference(
        [x => dx, y => dy], t; advection_scheme = WENOScheme()
    )
    # explicitly specify upwind order

    prob = ode_discretize(pdesys, discretization)

    using OrdinaryDiffEq
    sol = solve(prob, FBDF(), saveat = 0.1)

    grid = get_discrete(pdesys, discretization)

    traditional_sol = zeros(Float64, length(sol.t), 9, 9)

    solu = sol.original_sol[grid[u(t, x, y)]]

    for t_i in 1:length(sol.t)
        for x_i in 2:9
            for y_i in 2:9
                traditional_sol[t_i, x_i, y_i] = solu[t_i][x_i, y_i]
            end
        end
    end
    #periodic BCs are unknown to ODE, and thus to sol.original_sol
    # so replace here
    traditional_sol[:, :, 1] = traditional_sol[:, :, end]
    traditional_sol[:, 1, :] = traditional_sol[:, end, :]
    traditional_sol[:, 1, 1] .= 0.0 #corners pinned to zero

    @test sol[u(t, x, y)] == traditional_sol
    @test sol[u(t, x, y), 2, :, :] == traditional_sol[2, :, :]
    @test sol[x, 2:3] == sol[x][2:3]
    # `end` would ask the solution for the field's axes.
    @test_throws "cannot be resolved" sol[u(t, x, y), end, :, :]
    # Host states are wrapped in place, without a copy.
    @test MethodOfLines.host_solution(sol.original_sol) === sol.original_sol

    @test sol(pi / 2, pi / 2, pi / 2; dv = u(t, x, y)) isa Float64
    @test sol(pi / 2, pi / 2, :) isa Vector{Vector{Float64}}
    @test sol(pi / 2, :, :)[1] isa Matrix{Float64}

    @test sol[t] == sol.t
    @test (sol[x] == sol[y])
    @test (sol[y] isa StepRangeLen)
end

@testset "Test 00b: Test solution interface, time independent" begin
    @parameters x y
    @variables u(..)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dxx(u(x, y)) + Dyy(u(x, y)) ~ 0
    dx = 1 / 8
    dy = 1 / 8

    bcs = [
        u(0, y) ~ x * y,
        u(1, y) ~ x * y,
        u(x, 0) ~ x * y,
        u(x, 1) ~ x * y,
    ]

    # Space and time domains
    domains = [
        x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0),
    ]

    @named pdesys = PDESystem([eq], bcs, domains, [x, y], [u(x, y)])

    # Note that we pass in `nothing` for the time variable `t` here since we
    # are creating a stationary problem without a dependence on time, only space.
    discretization = MOLFiniteDifference([x => dx, y => dy], nothing, approx_order = 2)

    prob = discretize(pdesys, discretization)
    sol = NonlinearSolve.solve(prob, NewtonRaphson())

    grid = get_discrete(pdesys, discretization)

    solu = map(d -> sol.original_sol[d], grid[u(x, y)])

    @test sol[u(x, y)] == solu
    @test MethodOfLines.host_solution(sol.original_sol) === sol.original_sol

    @test sol(pi / 4, pi / 4, dv = u(x, y)) isa Float64
    @test sol(pi / 4, :)[1] isa Vector{Float64}

    @test (sol[x] == sol[y])
    @test (sol[y] isa StepRangeLen)
end

@testset "Test 00c: Colon arguments follow the variable's argument order" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    # Time last, and a time domain longer than the space domain.
    eq = Dt(u(x, t)) ~ Dxx(u(x, t))
    bcs = [u(x, 0) ~ cos(x), u(0, t) ~ exp(-t), u(1, t) ~ exp(-t) * cos(1)]
    domains = [t ∈ Interval(0.0, 2.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(x, t)])
    sol = solve(discretize(pdesys, MOLFiniteDifference([x => 0.1], t)); saveat = 0.1)

    @test sol(:, :; dv = u(x, t)) == sol[u(x, t)]
    @test sol(:, 0.5; dv = u(x, t)) == sol(sol[x], 0.5; dv = u(x, t))
    @test sol(0.5, :)[1] == sol(sol[x], 0.5; dv = u(x, t))
end

include("array_observables.jl")

# Every stored grid value of the wrapper, and the interpolant at the grid points, equal the
# raw solution's value for that discrete variable, whether it is an unknown or observed.
function wrapper_matches_raw(prob; solve_kwargs...)
    raw = solve(prob; wrap = Val(false), solve_kwargs...)
    sol = SciMLBase.wrap_sol(raw)
    s = sol.disc_data.discretespace
    for u in s.ū
        discu = s.discvars[u]
        stored = sol[Num(u)]
        for I in CartesianIndices(discu)
            expected = raw[discu[I]]
            ndims(discu) == 0 || @test stored[:, I] ≈ expected atol = 1.0e-12
        end
    end
    return sol
end

@testset "Test 10: wrapped values equal the raw solution" begin
    @parameters t x y
    @variables u(..) Ez(..) Hx(..) Hy(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    heat_eqs = [Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))]
    heat_bcs = [
        u(0, x, y) ~ sin(pi * x) * sin(pi * y), u(t, 0, y) ~ 0, u(t, 1, y) ~ 0,
        u(t, x, 0) ~ 0, u(t, x, 1) ~ y * t,
    ]
    domains = [t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named heat = PDESystem(heat_eqs, heat_bcs, domains, [t, x, y], [u(t, x, y)])
    disc = MOLFiniteDifference([x => 0.125, y => 0.125], t)

    # every grid point an unknown
    sol = wrapper_matches_raw(DAEProblem(heat, disc); saveat = 0.002)
    xs, ys = sol[x], sol[y]
    @test sol(sol.t[end], xs, ys; dv = u(t, x, y)) ≈ sol[u(t, x, y)][end, :, :]
    # boundary points eliminated into observed equations
    sys, tspan = symbolic_discretize(heat, disc)
    wrapper_matches_raw(ODEProblem(mtkcompile(sys), nothing, tspan), saveat = 0.002)

    # staggered, per-direction alignment
    X = (t, x, y)
    tm_eqs = [
        Dt(Ez(X...)) ~ Dx(Hy(X...)) - Dy(Hx(X...)), Dt(Hx(X...)) ~ -Dy(Ez(X...)),
        Dt(Hy(X...)) ~ Dx(Ez(X...)),
    ]
    tm_bcs = [
        Ez(0, x, y) ~ sin(pi * x) * sin(pi * y), Hx(0, x, y) ~ 0, Hy(0, x, y) ~ 0,
        Ez(t, 0, y) ~ 0, Ez(t, 1, y) ~ 0, Ez(t, x, 0) ~ 0, Ez(t, x, 1) ~ 0,
    ]
    @named tm = PDESystem(tm_eqs, tm_bcs, domains, [t, x, y], [Ez(X...), Hx(X...), Hy(X...)])
    tmdisc = MOLFiniteDifference(
        [x => 0.125, y => 0.125], t; grid_align = MethodOfLines.StaggeredGrid(),
        edge_aligned_var = [Hx(X...) => y, Hy(X...) => x]
    )
    wrapper_matches_raw(DAEProblem(tm, tmdisc); saveat = 0.002)
end

@testset "Test 11: wrapped steady state values equal the raw solution" begin
    @parameters x y
    @variables u(..)
    Dx, Dy = Differential(x), Differential(y)
    eqs = [Dx(Dx(u(x, y))) + Dy(Dy(u(x, y))) ~ -sin(pi * x) * sin(pi * y)]
    bcs = [u(0, y) ~ 0, u(1, y) ~ 0, u(x, 0) ~ 0, u(x, 1) ~ x]
    @named pdesys = PDESystem(
        eqs, bcs, [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)], [x, y], [u(x, y)]
    )
    prob = discretize(pdesys, MOLFiniteDifference([x => 0.125, y => 0.125]))
    raw = solve(prob, NewtonRaphson(); wrap = Val(false))
    sol = SciMLBase.wrap_sol(raw)
    discu = sol.disc_data.discretespace.discvars[sol.disc_data.discretespace.ū[1]]
    @test [raw[discu[I]] for I in CartesianIndices(discu)] ≈ sol[u(x, y)] atol = 1.0e-12
end

@testset "Test 12: interpolation when only the final time is saved" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ cos(x), u(t, 0) ~ exp(-t), u(t, 1) ~ exp(-t) * cos(1)]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    prob = ode_discretize(pdesys, MOLFiniteDifference([x => 0.1], t))
    full = solve(prob, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10)
    for kwargs in ((; save_on = false, save_start = false), (; saveat = [1.0]), (; save_everystep = false, save_start = false))
        sol = solve(prob, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10, kwargs...)
        @test length(sol.t) == 1
        @test sol(1.0, 0.3) ≈ full(1.0, 0.3) atol = 1.0e-6
        @test sol(1.0, 0.3; dv = u(t, x)) ≈ full(1.0, 0.3; dv = u(t, x)) atol = 1.0e-6
        @test sol(1.0, :) ≈ full(1.0, :) atol = 1.0e-6
        @test_throws ArgumentError sol(0.5, 0.3)
        @test size(sol(Float64[], :; dv = u(t, x))) == (0, 11)
        @test sol([1.0], :; dv = u(t, x)) ≈ full([1.0], :; dv = u(t, x)) atol = 1.0e-6
        @test sol(:, :; dv = u(t, x)) ≈ full([1.0], :; dv = u(t, x)) atol = 1.0e-6
        @test_throws MethodError sol(fill(1.0, 2, 3), 0.3; dv = u(t, x))
        @test_throws MethodError sol(fill(1.0), 0.3; dv = u(t, x))
    end
end

@testset "Test 12a: a single saved time with a field of time only" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    eqs = [Dt(u(t, x)) ~ (Differential(x)^2)(u(t, x)) + v(t), Dt(v(t)) ~ -v(t)]
    bcs = [u(0, x) ~ 0, v(0) ~ 1, u(t, 0) ~ 0, u(t, 1) ~ 0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t)])
    prob = ode_discretize(pdesys, MOLFiniteDifference([x => 0.1], t))
    full = solve(prob, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10)
    sol = solve(prob, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10, saveat = [1.0])
    @test sol(1.0, 0.3) ≈ full(1.0, 0.3) atol = 1.0e-6
    @test sol(1.0; dv = v(t)) ≈ full(1.0; dv = v(t)) atol = 1.0e-6
    @test_throws MethodError sol(1.0, 0.3; dv = v(t))
end

@testset "Test 12b: a single saved integer time" begin
    @parameters t x
    @variables u(..)
    eq = Differential(t)(u(t, x)) ~ (Differential(x)^2)(u(t, x))
    bcs = [u(0, x) ~ 1, u(t, 0) ~ 1, u(t, 1) ~ 1]
    domains = [t ∈ Interval(0, 1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    prob = ode_discretize(pdesys, MOLFiniteDifference([x => 0.1], t))
    sol = solve(prob, Euler(); dt = 1, save_start = false, save_everystep = false)
    @test eltype(sol.t) <: Integer
    @test sol(1, 0.3) ≈ [1.0]
end

@testset "Test 13: a single saved time on a staggered grid extrapolates in space only" begin
    @parameters t x y
    @variables Ez(..) Hx(..) Hy(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    X = (t, x, y)
    eqs = [
        Dt(Ez(X...)) ~ Dx(Hy(X...)) - Dy(Hx(X...)), Dt(Hx(X...)) ~ -Dy(Ez(X...)),
        Dt(Hy(X...)) ~ Dx(Ez(X...)),
    ]
    bcs = [
        Ez(0, x, y) ~ sin(pi * x) * sin(pi * y), Hx(0, x, y) ~ 0, Hy(0, x, y) ~ 0,
        Ez(t, 0, y) ~ 0, Ez(t, 1, y) ~ 0, Ez(t, x, 0) ~ 0, Ez(t, x, 1) ~ 0,
    ]
    domains = [t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named tm = PDESystem(eqs, bcs, domains, [t, x, y], [Ez(X...), Hx(X...), Hy(X...)])
    disc = MOLFiniteDifference(
        [x => 0.125, y => 0.125], t; grid_align = MethodOfLines.StaggeredGrid(),
        edge_aligned_var = [Hx(X...) => y, Hy(X...) => x]
    )
    prob = DAEProblem(tm, disc)
    full = solve(prob; saveat = [0.0, 0.002])
    for t0 in (0.0, 0.002)
        sol = solve(prob; saveat = [t0])
        for dv in (Ez(X...), Hx(X...), Hy(X...))
            for (xp, yp) in ((0.0, 0.0), (0.3, 0.0), (1.0, 1.0), (0.5, 0.3))
                @test isfinite(sol(t0, xp, yp; dv))
                @test sol(t0, xp, yp; dv) ≈ full(t0, xp, yp; dv) atol = 1.0e-6
            end
        end
    end
end

@testset "Test 14: the integrator's solution is wrapped with SciMLBase.wrap_sol" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sin(pi * x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    prob = discretize(pdesys, MOLFiniteDifference([x => 10], t))

    integ = init(prob)
    step!(integ, 0.1, true)
    # `init` leaves the unwrapped solution in `integ.sol`, which knows nothing of the PDE variables.
    @test integ.sol isa SciMLBase.AbstractDAESolution
    @test_throws "not present in the system" integ.sol[u(t, x)]
    @test_throws "not present in the system" integ.sol[x]

    wrapped = SciMLBase.wrap_sol(integ.sol)
    @test wrapped isa SciMLBase.PDETimeSeriesSolution
    @test size(wrapped[u(t, x)]) == (length(integ.sol.t), 10)
    @test wrapped[x] == solve(prob)[x]
    @test wrapped[t] == integ.sol.t

    # Run to the end: the wrapped solution equals the one `solve` returns.
    full = init(prob)
    solve!(full)
    @test SciMLBase.wrap_sol(full.sol)[u(t, x)] == solve(prob)[u(t, x)]
end

@testset "Test 15: saved states of unequal length are read as `sol[i, :]` reads them" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sin(pi * x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    prob = discretize(pdesys, MOLFiniteDifference([x => 10], t))
    sol = solve(prob; saveat = 0.5)
    raw = sol.original_sol
    n = length(prob.u0)
    solution(states) = SciMLBase.build_solution(
        raw.prob, raw.alg, raw.t, states;
        retcode = raw.retcode, calculate_error = false, wrap = Val(false)
    )
    wrapped_field(states) = SciMLBase.wrap_sol(solution(states), sol.disc_data)[u(t, x)]

    # Each state holds its own indices, so a grid value names the state entry it reads.
    states = [collect(1.0:n) for _ in raw.t]
    indices = Int.(wrapped_field(states))
    pop!(states[end])
    # RecursiveArrayTools 4.6 pads the short state with zero; earlier versions throw.
    reference = try
        [solution(states)[i, :] for i in 1:n]
    catch err
        err
    end
    if reference isa Exception
        @test_throws typeof(reference) wrapped_field(states)
    else
        @test wrapped_field(states) ==
            [reference[indices[I]][I[1]] for I in CartesianIndices(indices)]
    end
end
