# Tests for problem construction. The default DAE path preserves symbolic array equations;
# the compiled ODE path is checked both for numerical agreement and explicit-RK support.

using MethodOfLines, ModelingToolkit, OrdinaryDiffEq, DomainSets, Symbolics
using SciMLBase
using LinearAlgebra: I
using DiffEqBase: BrownFullBasicInit, ShampineCollocationInit
using OrdinaryDiffEqRosenbrock: Rodas4
using ModelingToolkit: get_eqs
import ModelingToolkitBase
using SymbolicUtils: symtype
using Test

function isarrayeq(eq)
    function isarr(x)
        u = Symbolics.unwrap(x)
        return !(u isa AbstractArray) && symtype(u) <: AbstractArray
    end
    return isarr(eq.lhs) || isarr(eq.rhs)
end

mol_disc(dxs, t; kwargs...) = MOLFiniteDifference(dxs, t; kwargs...)

# Solve the same system both ways and return the discretized values of `u` at the final
# time, indexed identically, plus the DAE problem for structural checks.
function solve_both(pdesys, dxs, t, u; disc_kwargs = (;), tol = 1.0e-10)
    disc = mol_disc(dxs, t; disc_kwargs...)
    prob_dae = discretize(pdesys, disc)
    @test prob_dae isa SciMLBase.DAEProblem
    sol_dae = solve(prob_dae; reltol = tol, abstol = tol)
    sys, tspan = symbolic_discretize(pdesys, disc)
    prob_ode = ODEProblem(mtkcompile(sys), nothing, tspan)
    sol_ode = solve(prob_ode, Rodas4(); reltol = tol, abstol = tol)
    nx = ndims(get_discrete(pdesys, disc)[u])
    final(sol) = sol[u][end, ntuple(_ -> Colon(), nx)...]
    return prob_dae, sol_dae, final(sol_dae), final(sol_ode)
end

@testset "1D heat, Dirichlet BCs" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    n = 21

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = mol_disc([x => n], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    # one array-valued unknown whose elements are the discrete grid values
    @test length(unknowns(sys)) == 1
    @test isequal(collect(Symbolics.wrap(only(unknowns(sys)))), get_discrete(pdesys, disc)[u(t, x)])
    @test isempty(MethodOfLines.brown_init_offenders(complete(sys)))
    # the guard is not vacuous: this system does carry initialization equations
    @test !isempty(ModelingToolkit.initialization_equations(complete(sys)))

    prob, sol, dae_vals, ode_vals = solve_both(pdesys, [x => n], t, u(t, x))
    @test SciMLBase.successful_retcode(sol)
    # the solution is wrapped, so it is indexed by `u(t, x)` and interpolates like the
    # `discretize` path rather than being indexed by the discretized variables
    @test sol isa SciMLBase.PDETimeSeriesSolution
    @test sol(0.1, 0.5)[1] ≈ sinpi(0.5) * exp(-pi^2 * 0.1) rtol = 1.0e-2
    @test any(isarrayeq, get_eqs(prob.f.sys))
    @test prob.kwargs[:initializealg] isa BrownFullBasicInit
    # interior points are differential, the two boundaries algebraic
    @test count(prob.differential_vars) == n - 2

    xs = range(0.0, 1.0, length = n)
    exact = @. sinpi(xs) * exp(-pi^2 * 0.1)
    @test maximum(abs, dae_vals .- exact) < 1.0e-3
    @test dae_vals ≈ ode_vals rtol = 1.0e-6
end

@testset "sparse Jacobian pattern" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    n = 21

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    disc = mol_disc([x => n], t)

    # earlier releases read the pattern from the right-hand sides only, which are zero here
    if pkgversion(ModelingToolkitBase) >= v"1.85.1"
        prob = discretize(pdesys, disc; sparse = true, fallback = false)
        @test prob isa SciMLBase.DAEProblem
        # three entries for an inner point and one for each boundary point
        @test length(prob.f.jac_prototype.nzval) == 3 * (n - 2) + 2
        sol = solve(prob; reltol = 1.0e-10, abstol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)
        dense = solve(discretize(pdesys, disc); reltol = 1.0e-10, abstol = 1.0e-10)
        @test sol[u(t, x)][end, :] ≈ dense[u(t, x)][end, :] rtol = 1.0e-6
    end
end

@testset "1D advection" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    n = 41

    eq = Dt(u(t, x)) + Dx(u(t, x)) ~ 0
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = mol_disc([x => n], t)
    @test isempty(MethodOfLines.brown_init_offenders(complete(first(symbolic_discretize(pdesys, disc)))))

    _, sol, dae_vals, ode_vals = solve_both(pdesys, [x => n], t, u(t, x))
    @test SciMLBase.successful_retcode(sol)
    @test dae_vals ≈ ode_vals rtol = 1.0e-6
end

@testset "2D diffusion" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    n = 11

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    disc = mol_disc([x => n, y => n], t)
    @test isempty(MethodOfLines.brown_init_offenders(complete(first(symbolic_discretize(pdesys, disc)))))

    _, sol, dae_vals, ode_vals = solve_both(
        pdesys, [x => n, y => n], t, u(t, x, y); tol = 1.0e-8
    )
    @test SciMLBase.successful_retcode(sol)
    @test dae_vals ≈ ode_vals rtol = 1.0e-5
end

@testset "Brusselator, periodic BCs" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    n = 8
    α = 10.0
    brusselator_f(x, y) = (((x - 0.3)^2 + (y - 0.6)^2) <= 0.1^2) * 5.0

    eqs = [
        Dt(u(t, x, y)) ~ 1.0 + v(t, x, y) * u(t, x, y)^2 - 4.4 * u(t, x, y) +
            α * (Dxx(u(t, x, y)) + Dyy(u(t, x, y))) + brusselator_f(x, y),
        Dt(v(t, x, y)) ~ 3.4 * u(t, x, y) - v(t, x, y) * u(t, x, y)^2 +
            α * (Dxx(v(t, x, y)) + Dyy(v(t, x, y))),
    ]
    bcs = [
        u(0, x, y) ~ 22 * (y * (1 - y))^(3 / 2),
        v(0, x, y) ~ 27 * (x * (1 - x))^(3 / 2),
        u(t, 0, y) ~ u(t, 1, y), u(t, x, 0) ~ u(t, x, 1),
        v(t, 0, y) ~ v(t, 1, y), v(t, x, 0) ~ v(t, x, 1),
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, x, y)])

    disc = mol_disc([x => n, y => n], t)
    @test isempty(MethodOfLines.brown_init_offenders(complete(first(symbolic_discretize(pdesys, disc)))))

    _, sol, dae_vals, ode_vals = solve_both(
        pdesys, [x => n, y => n], t, u(t, x, y); tol = 1.0e-8
    )
    @test SciMLBase.successful_retcode(sol)
    @test dae_vals ≈ ode_vals rtol = 1.0e-5
end

@testset "PDAE with an algebraic variable" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    n = 11

    eqs = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t, x),
        v(t, x) ~ u(t, x)^2,
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0, x) ~ sinpi(x)^2,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)])

    disc = mol_disc([x => n], t)
    sys = complete(first(symbolic_discretize(pdesys, disc)))
    # `v` is algebraic: its initial condition is a guess for the consistent-initialization
    # solve on either path, not a constraint, so no initialization equation is emitted for
    # it and BrownFullBasicInit remains applicable.
    @test isempty(MethodOfLines.brown_init_offenders(sys))

    prob, sol, dae_vals, ode_vals = solve_both(pdesys, [x => n], t, u(t, x))
    @test SciMLBase.successful_retcode(sol)
    @test dae_vals ≈ ode_vals rtol = 1.0e-6
end

@testset "wave equation with a Dt initial condition is rejected" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dtt = Differential(t)^2
    Dxx = Differential(x)^2
    n = 11

    eq = Dtt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [
        u(0, x) ~ sinpi(x), Dt(u(0, x)) ~ 0.0,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = mol_disc([x => n], t)
    offenders = MethodOfLines.brown_init_offenders(
        complete(first(symbolic_discretize(pdesys, disc)))
    )
    @test !isempty(offenders)
    @test all(o -> occursin("time derivative", last(o)), offenders)

    err = try
        DAEProblem(pdesys, disc)
        nothing
    catch e
        e
    end
    @test err isa MethodOfLines.BrownFullBasicInitUnsafeError
    msg = sprint(showerror, err)
    @test occursin("discretize(pdesys, disc)", msg)
    @test occursin("BrownFullBasicInit", msg)
    @test occursin(string(first(first(offenders))), msg)

    fallback_prob = discretize(pdesys, disc)
    @test fallback_prob isa SciMLBase.ODEProblem
    @test SciMLBase.successful_retcode(
        solve(fallback_prob, Rodas4(); reltol = 1.0e-8, abstol = 1.0e-8)
    )
    @test_throws MethodOfLines.BrownFullBasicInitUnsafeError discretize(
        pdesys, disc; fallback = false
    )

    # an explicit `initializealg` overrides the safety gate; the system is then rejected
    # for being second order in time, which no initialization algorithm can fix
    err2 = try
        DAEProblem(pdesys, disc; initializealg = ShampineCollocationInit())
        nothing
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("order 2", err2.msg)
end

@testset "user-supplied initializealg wins" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    n = 21

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = mol_disc([x => n], t)
    prob = DAEProblem(pdesys, disc; initializealg = ShampineCollocationInit())
    @test prob.kwargs[:initializealg] isa ShampineCollocationInit
    @test SciMLBase.successful_retcode(
        solve(prob; reltol = 1.0e-8, abstol = 1.0e-8)
    )
end

@testset "explicit Runge–Kutta ODE path" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = MOLFiniteDifference([x => 11], t)
    sys, tspan = symbolic_discretize(pdesys, disc)
    prob = ODEProblem(mtkcompile(sys), nothing, tspan)
    @test prob isa SciMLBase.ODEProblem
    @test SciMLBase.successful_retcode(solve(prob, Tsit5()))
end

# The predicate's algebraic-variable and coupled-unknown branches are unreachable from what
# MethodOfLines currently emits: PDEBase only writes an initialization equation for a
# variable whose time-derivative order in the system exceeds the order of its initial
# condition, which makes the variable differential by construction. They are checked here
# on hand-built systems so the guard is known to discriminate rather than only to accept.
@testset "safety predicate branches" begin
    @independent_variables τ
    @variables a(τ) b(τ)
    D = Differential(τ)
    eqs = [D(a) ~ -a + b, b ~ 2a]
    build(init) = complete(
        System(eqs, τ, [a, b], []; initialization_eqs = init, name = :sys)
    )

    @test isempty(MethodOfLines.brown_init_offenders(build([a ~ 1.0])))

    algebraic = MethodOfLines.brown_init_offenders(build([b ~ 1.0]))
    @test length(algebraic) == 1
    @test occursin("algebraic rather than differential", last(only(algebraic)))

    coupled = MethodOfLines.brown_init_offenders(build([a ~ b]))
    @test length(coupled) == 1
    @test occursin("relates", last(only(coupled)))

    derivative = MethodOfLines.brown_init_offenders(build([D(a) ~ 0.0]))
    @test length(derivative) == 1
    @test occursin("time derivative", last(only(derivative)))
end

@testset "discretized system carries its own tspan" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.7), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sys, tspan = symbolic_discretize(pdesys, mol_disc([x => 11], t))
    # the tuple is still returned; the system now carries the span as well
    @test tspan == (0.0, 0.7)
    @test ModelingToolkitBase.get_tspan(sys) == (0.0, 0.7)
    @test ODEProblem(mtkcompile(sys), nothing).tspan == (0.0, 0.7)
end

@testset "stationary discretization has no tspan" begin
    @parameters x
    @variables u(..)
    Dxx = Differential(x)^2

    @named pdesys = PDESystem(
        [Dxx(u(x)) ~ 0.0], [u(0.0) ~ 0.0, u(1.0) ~ 1.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )

    sys, tspan = symbolic_discretize(pdesys, MOLFiniteDifference([x => 11]))
    @test tspan === nothing
    @test ModelingToolkitBase.get_tspan(sys) === nothing
end

@testset "initial conditions and initialization stay array valued" begin
    @parameters t x y
    @variables u(..) ϕ(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ x + 10y,
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
    sys, _ = symbolic_discretize(pdesys, mol_disc([x => 0.25, y => 0.25], t))
    U = only(unknowns(sys))
    # one pair per initial condition, holding the values on the whole grid
    u0 = getmetadata(sys, ModelingToolkit.ProblemTypeCtx, nothing).u0
    @test isequal(first(only(u0)), U)
    @test last(only(u0)) == [xv + 10yv for xv in 0:0.25:1, yv in 0:0.25:1]
    # one equation fixing the differentiated interior, none for the walls
    ieq = only(ModelingToolkit.initialization_equations(sys))
    @test isequal(ieq.lhs, U[2:4, 2:4])
    @test isempty(MethodOfLines.brown_init_offenders(complete(sys)))

    # an edge-aligned variable's initial condition is sampled at its staggered points
    eqs = [Dt(u(t, x)) + Dx(ϕ(t, x)) ~ 0, Dt(ϕ(t, x)) + Dx(u(t, x)) ~ 0]
    bcs = [u(0, x) ~ 0.0, ϕ(0, x) ~ x, Dx(u(t, 1.0)) ~ 0.0, ϕ(t, 0.0) ~ 0.0]
    @named staggered = PDESystem(
        eqs, bcs, [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)], [t, x],
        [u(t, x), ϕ(t, x)]
    )
    disc = MOLFiniteDifference(
        [x => 0.25], t; grid_align = MethodOfLines.StaggeredGrid(), edge_aligned_var = ϕ(t, x)
    )
    sys, _ = symbolic_discretize(staggered, disc)
    u0 = Dict(getmetadata(sys, ModelingToolkit.ProblemTypeCtx, nothing).u0)
    Φ = only(filter(v -> occursin("ϕ", string(v)), unknowns(sys)))
    @test u0[Φ] == collect(0:0.25:1) .+ 0.125
end

@testset "safety predicate on slices" begin
    @independent_variables τ
    @variables a(τ)[1:3]
    D = Differential(τ)
    eqs = [D(a[2:3]) ~ -a[2:3], a[1] ~ 0.0]
    build(init) = complete(
        System(eqs, τ, [a], []; initialization_eqs = init, name = :sys)
    )
    @test isempty(MethodOfLines.brown_init_offenders(build([a[2:3] ~ [1.0, 2.0]])))
    algebraic = MethodOfLines.brown_init_offenders(build([a[1:2] ~ [1.0, 2.0]]))
    @test occursin("algebraic rather than differential", last(only(algebraic)))
    coupled = MethodOfLines.brown_init_offenders(build([a[3] ~ a[1]]))
    @test occursin("relates", last(only(coupled)))
end

@testset "block vectors add no method ambiguity" begin
    ambiguities = detect_ambiguities(MethodOfLines)
    @test !any(ms -> any(m -> occursin("BlockVector", string(m.sig)), ms), ambiguities)
end

@testset "residual rows are aligned with the unknowns" begin
    @parameters t x y z
    @variables u(..) v(..) p(..)
    Dt = Differential(t)
    Dx, Dy, Dz = Differential(x), Differential(y), Differential(z)
    h = 1 / 6

    function dae_problem(eqs, bcs, ivs, dvs, dxs; kwargs...)
        domains = [s ∈ Interval(0.0, 1.0) for s in ivs]
        @named pdesys = PDESystem(eqs, bcs, domains, ivs, dvs)
        return discretize(pdesys, MOLFiniteDifference(dxs, t; kwargs...); fallback = false)
    end
    # How many residuals do not change with the unknown in their own position.
    function zero_diagonal(prob, w = zeros(length(prob.u0)))
        N = length(w)
        F(w) = (r = zeros(N); prob.f(r, zeros(N), w, prob.p, 0.0); r)
        r0 = F(w)
        return count(i -> F([j == i ? w[j] + 1 : w[j] for j in 1:N])[i] == r0[i], 1:N)
    end

    heat1D(w) = Dt(w) ~ Dx(Dx(w))
    dirichlet_neumann = [u(0, x) ~ 0.0, u(t, 0) ~ 0.0, Dx(u(t, 1)) ~ 0.0]
    @testset "1D, order $order" for order in (2, 4)
        prob = dae_problem(
            heat1D(u(t, x)), dirichlet_neumann, [t, x], [u(t, x)], [x => h];
            approx_order = order
        )
        @test zero_diagonal(prob) == 0
    end
    @testset "1D periodic" begin
        prob = dae_problem(
            heat1D(u(t, x)), [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)], [t, x], [u(t, x)], [x => h]
        )
        @test zero_diagonal(prob) == 0
    end
    @testset "a dense stencil's boundary equations stay on their own side" for flip in (false, true)
        neumann = [Dx(u(t, 0)) ~ 0.0, Dx(u(t, 1)) ~ 0.0]
        @named pdesys = PDESystem(
            heat1D(u(t, x)), [u(0, x) ~ 0.0; flip ? reverse(neumann) : neumann],
            [s ∈ Interval(0.0, 1.0) for s in (t, x)], [t, x], [u(t, x)]
        )
        discretization = PseudospectralDiscretization([x => ChebyshevCollocation(9)], t)
        prob = discretize(pdesys, discretization; fallback = false)
        residual(w) = (r = zeros(9); prob.f(r, zeros(9), w, prob.p, 0.0); r)
        diagonal(i) = residual([j == i ? 1.0 : 0.0 for j in 1:9])[i]
        # the first and last diagonal elements of the 9 point differentiation matrix on [0, 1]
        @test abs(diagonal(1)) ≈ abs(diagonal(9)) ≈ 43
    end
    @testset "a dense stencil's coefficient lacks a dimension of the grid" begin
        # with one interior point in `y`, one row of the operator in `y` discretizes the PDE
        U, V = u(t, x, y), v(t, x)
        @named pdesys = PDESystem(
            [Dt(U) ~ Dx(Dx(U)) + Dy(V * Dy(U)), Dt(V) ~ Dx(Dx(V))],
            [
                u(0, x, y) ~ 0.0, u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0, u(t, x, 0) ~ 0.0,
                Dy(u(t, x, 1)) ~ 0.0, v(0, x) ~ 1.0, v(t, 0) ~ 1.0, Dx(v(t, 1)) ~ 0.0,
            ],
            [s ∈ Interval(0.0, 1.0) for s in (t, x, y)], [t, x, y], [U, V]
        )
        grid = [x => ChebyshevCollocation(4), y => ChebyshevCollocation(3)]
        prob = discretize(pdesys, PseudospectralDiscretization(grid, t); fallback = false)
        @test zero_diagonal(prob, ones(16)) == 0
        # along the first direction of a grid of (x, y), which a function of `y` lacks
        row = MethodOfLines.SpectralApply{1, (1, 3)}([1.0 2.0 3.0])
        layers(region) = map(last ∘ first, MethodOfLines.end_slices((1, region), row))
        @test layers(CartesianIndices((3, 3))) ==
            (CartesianIndices((1:1, 1:3)), CartesianIndices((3:3, 1:3)))
        @test layers(CartesianIndices((3,))) == layers(CartesianIndices(())) == ()
    end
    @testset "1D, elliptic second variable with Neumann boundaries" begin
        prob = dae_problem(
            [Dt(u(t, x)) ~ Dx(Dx(u(t, x))) + v(t, x), 0 ~ Dx(Dx(v(t, x))) - v(t, x) + u(t, x)],
            [dirichlet_neumann; Dx(v(t, 0)) ~ 0.0; Dx(v(t, 1)) ~ 0.0],
            [t, x], [u(t, x), v(t, x)], [x => h]
        )
        @test zero_diagonal(prob) == 0
    end

    bcs2D(w) = [
        w(t, 0, y) ~ 0.0, Dx(w(t, 1, y)) ~ 0.0, Dy(w(t, x, 0)) ~ 0.0, w(t, x, 1) ~ 0.0,
    ]
    lap2D(w) = Dx(Dx(w)) + Dy(Dy(w))
    @testset "2D, two variables" begin
        U, V = u(t, x, y), v(t, x, y)
        prob = dae_problem(
            [Dt(U) ~ lap2D(U) + V, 0 ~ lap2D(V) - V + U],
            [u(0, x, y) ~ 0.0; bcs2D(u); bcs2D(v)], [t, x, y], [U, V], [x => h, y => 1 / 4]
        )
        @test zero_diagonal(prob) == 0
        # the array equations survive, one per unknown, and the residual writes to an
        # output of another element type and to one it is given as a view
        @test length(get_eqs(prob.f.sys)) == 2
        N = length(prob.u0)
        w = sinpi.((1:N) ./ N)
        r, r32, padded = zeros(N), zeros(Float32, N), zeros(N + 2)
        prob.f(r, zeros(N), w, prob.p, 0.0)
        prob.f(r32, zeros(N), w, prob.p, 0.0)
        prob.f(view(padded, 2:(N + 1)), zeros(N), w, prob.p, 0.0)
        @test r32 == Float32.(r)
        @test padded == [0.0; r; 0.0]
        @test prob.f(zeros(N), w, prob.p, 0.0) == r
        # Symbolics' own code generator also compiles the merged equations. `V`'s has no
        # time derivative, which could not be passed as an argument.
        unks = ModelingToolkit.unknowns(prob.f.sys)
        n = N ÷ 2
        elliptic = any(prob.differential_vars[1:n]) ? 2 : 1
        rhs = get_eqs(prob.f.sys)[elliptic].rhs
        rows = ((elliptic - 1) * n + 1):(elliptic * n)
        args = [reshape(w[1:n], size(unks[1])), reshape(w[(n + 1):end], size(unks[2]))]
        @testset "build_function, cse = $cse" for cse in (false, true)
            oop, iip = Symbolics.build_function(rhs, unks..., t; expression = Val(false), cse)
            out = zeros(n)
            iip(out, args..., 0.0)
            @test out ≈ r[rows]
            @test oop(args..., 0.0) ≈ r[rows]
        end
        @test length(Symbolics.scalarize(rhs)) == n
    end
    @testset "a constraint determines an unknown with one grid dimension" begin
        @variables a(t)[1:5] b(t)[1:5]
        eqs = [a ~ zeros(5), Dt(a) ~ b]
        @named sys = System(eqs, t, [a, b], [])
        aligned = MethodOfLines.align_equations(complete(sys), t)
        @test isequal(get_eqs(aligned), reverse(eqs))
    end
    @testset "the search leaves a slice for each constraint" begin
        @variables a(t)[1:2] b(t)[1:3]
        eqs = [a ~ zeros(2), b[2] ~ b[1], Dt(a) ~ b[2:3]]
        @named sys = System(eqs, t, [a, b], [])
        aligned = MethodOfLines.align_equations(complete(sys), t)
        # `b[2] ~ b[1]` has to determine `b[1]` for `a ~ zeros(2)` to determine `b[2:3]`
        @test isequal(get_eqs(aligned), eqs[[3, 2, 1]])
    end
    @testset "a box of free elements does not overlap an assigned slice" begin
        @variables a(t)[1:3, 1:2]
        # the free elements span a 2 x 2 box as large as their number, but do not fill it
        eqs = [
            Dt(a[2:2, 1:1]) ~ zeros(1, 1), Dt(a[3:3, 2:2]) ~ zeros(1, 1),
            zeros(2, 2) ~ ones(2, 2), 0 ~ 2.0,
        ]
        @named sys = System(eqs, t, [a], [])
        @test isequal(get_eqs(MethodOfLines.align_equations(sys, t)), eqs)
        mask = falses(3, 2)
        mask[2, 1] = mask[3, 2] = true
        @test MethodOfLines.free_box(mask) === nothing
        interior = trues(64, 64, 64)
        interior[2:63, 2:63, 2:63] .= false
        @test MethodOfLines.free_box(interior) == CartesianIndices((2:63, 2:63, 2:63))
        @test (@allocated MethodOfLines.free_box(interior)) < 10_000
    end
    @testset "slices whose integer index drops a dimension" begin
        @variables a(t)[1:2, 1:3]
        eqs = [a[i, 1:3] ~ fill(Float64(i), 3) for i in 1:2]
        @named sys = System(eqs, t, [a], [])
        aligned = only(get_eqs(MethodOfLines.align_equations(sys, t)))
        oop, _ = Symbolics.build_function(aligned.rhs, a; expression = Val(false))
        @test oop(zeros(2, 3)) == repeat(1.0:2, 3)
        rows = Symbolics.scalarize(aligned.rhs)
        @test Symbolics.value.(Symbolics.jacobian(rows, vec(collect(a)))) == -I
    end
    fusion = isdefined(SymbolicUtils.Code, :is_elementwise_call) &&
        isdefined(Symbolics, :CodegenFunctionOptions) &&
        hasfield(Symbolics.CodegenFunctionOptions, :fuse_broadcasts)
    fusion && @testset "a merged residual inside another fused broadcast" begin
        @variables a(t)[1:2, 1:3]
        eqs = [a[i:i, 1:3] ~ fill(Float64(i), 1, 3) for i in 1:2]
        @named sys = System(eqs, t, [a], [])
        rhs = Symbolics.unwrap(only(get_eqs(MethodOfLines.align_equations(sys, t))).rhs)
        residual = repeat(1.0:2, 3)
        for (ex, value) in ((rhs, residual), (2 * rhs, 2 .* residual), (rhs + 2 * rhs, 3 .* residual))
            ir = SymbolicUtils.IRStructure{SymbolicUtils.SymReal}()
            oop, _ = Symbolics.codegen_function(ir, ex, [a]; fuse_broadcasts = true)
            @test Base.invokelatest(eval(oop), zeros(2, 3)) == value
        end
    end
    fusion && @testset "fused residual allocates no array of the size of the grid" begin
        U = u(t, x, y)
        problem(n) = dae_problem(
            Dt(U) ~ lap2D(U), [u(0, x, y) ~ 0.0; bcs2D(u)], [t, x, y], [U],
            [x => 1 / n, y => 1 / n]
        )
        function allocated(prob; kwargs...)
            sys = prob.f.sys
            f = ModelingToolkitBase.DAEFunction(sys; kwargs...)
            N = length(prob.u0)
            r, eager, du, w = zeros(N), zeros(N), sinpi.((1:N) ./ N), cospi.((1:N) ./ N)
            prob.f(eager, du, w, prob.p, 0.0)
            f(r, du, w, prob.p, 0.0)
            @test r ≈ eager
            measure(f, r, du, w, p) = @allocated f(r, du, w, p, 0.0)
            measure(f, r, du, w, prob.p)
            return measure(f, r, du, w, prob.p)
        end
        # a term both boundaries of an edge share is computed once, into an edge; the grid
        # of 65 x 65 points would take 34 kB
        @test allocated(problem(64); fuse_broadcasts = true) < 65^2 * sizeof(Float64)
    end
    @testset "writing $n blocks does not allocate" for n in (3, 40, 125)
        place = MethodOfLines.PlaceBlocks(
            (n, 3), ntuple(i -> CartesianIndices((i:i, 1:3)), n)
        )
        blocks = ntuple(i -> fill(Float64(i), 1, 3), n)
        # as generated code calls it: one argument per block, into a view of the output
        args = [:(blocks[$i]) for i in 1:n]
        write! = @eval function (out, place, blocks)
            copyto!(view(out, 1:$(3n)), MethodOfLines.place_blocks(place, $(args...)))
            return nothing
        end
        measure(write!, out, place, blocks) = @allocated write!(out, place, blocks)
        out = zeros(3n)
        Base.invokelatest(measure, write!, out, place, blocks)
        @test Base.invokelatest(measure, write!, out, place, blocks) == 0
        @test out == repeat(1.0:n, 3)
        residuals = MethodOfLines.place_blocks(place, blocks...)
        @test residuals == out
        @test copyto!(fill(-1.0, 3n + 2), residuals) == [out; -1.0; -1.0]
        @test_throws BoundsError copyto!(zeros(3n - 1), residuals)
        @test copyto!(PermutedDimsArray(zeros(3n), (1,)), residuals) == out
    end
    @testset "a lazy block is evaluated in the output" begin
        place = MethodOfLines.PlaceBlocks((4, 4), (CartesianIndices((4, 4)),))
        A, B = reshape(1.0:16, 4, 4) .* 1, fill(0.5, 4, 4)
        residuals(place, A, B) = MethodOfLines.place_blocks(place, MethodOfLines.lazy_broadcast(+, A, B))
        write!(out, place, A, B) = (copyto!(view(out, 1:16), residuals(place, A, B)); nothing)
        measure(out, place, A, B) = @allocated write!(out, place, A, B)
        out = zeros(16)
        measure(out, place, A, B)
        @test measure(out, place, A, B) == 0
        @test out == vec(A + B) == residuals(place, A, B)
        @test eltype(residuals(place, Float32.(A), fill(1, 4, 4))) == Float32
        for T in (Real, Any)
            @test collect(residuals(place, T[a for a in A], T[b for b in B])) == out
        end
        # the sum of two ranges is a range, not a `Broadcasted`
        @test MethodOfLines.lazy_broadcast(+, 1:3, 1:3) == 2:2:6
    end
    @testset "blocks of different element types keep their values however they are written" begin
        place = MethodOfLines.PlaceBlocks(
            (2, 2), (CartesianIndices((1:1, 1:2)), CartesianIndices((2:2, 1:2)))
        )
        # not a `Float32`, the type the elements promote to
        n = 2^24 + 1
        lazy = MethodOfLines.lazy_broadcast(+, fill(n - 1, 1, 2), fill(1, 1, 2))
        for block in (fill(n, 1, 2), lazy)
            blocks = (block, zeros(Float32, 1, 2))
            residuals = MethodOfLines.place_blocks(place, blocks...)
            fused = Base.Broadcast.broadcasted(place, blocks...)
            @test collect(residuals) == [n, 0, n, 0]
            @test copyto!(zeros(4), residuals) == [n, 0, n, 0]
            @test copyto!(zeros(4), fused) == [n, 0, n, 0]
            @test copy(fused) == [n, 0, n, 0]
        end
    end
    @testset "2D Stokes: a constraint that does not read the unknown it determines" begin
        U, V, P = u(t, x, y), v(t, x, y), p(t, x, y)
        walls(w, lid) = [
            w(0, x, y) ~ 0.0, w(t, 0, y) ~ 0.0, w(t, 1, y) ~ 0.0, w(t, x, 0) ~ 0.0,
            w(t, x, 1) ~ lid,
        ]
        prob = dae_problem(
            [Dt(U) ~ lap2D(U) - Dx(P), Dt(V) ~ lap2D(V) - Dy(P), Dx(U) + Dy(V) ~ 0],
            [
                walls(u, 1.0); walls(v, 0.0); p(0, x, y) ~ 0.0; Dx(p(t, 0, y)) ~ 0.0;
                Dx(p(t, 1, y)) ~ 0.0; Dy(p(t, x, 0)) ~ 0.0; p(t, x, 1) ~ 0.0
            ],
            [t, x, y], [U, V, P], [x => h, y => h]
        )
        # only the pressure's 5 x 5 interior, which its own equation does not contain
        @test zero_diagonal(prob) == 25
    end
    @testset "2D, dense stencil with a Neumann value that varies along the boundary" begin
        U = u(t, x, y)
        @named pdesys = PDESystem(
            Dt(U) ~ lap2D(U),
            [
                u(0, x, y) ~ 0.0, Dx(u(t, 0, y)) ~ sinpi(y), Dx(u(t, 1, y)) ~ sinpi(y),
                u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
            ],
            [s ∈ Interval(0.0, 1.0) for s in (t, x, y)], [t, x, y], [U]
        )
        grid = [x => ChebyshevCollocation(7), y => ChebyshevCollocation(7)]
        prob = discretize(pdesys, PseudospectralDiscretization(grid, t); fallback = false)
        @test zero_diagonal(prob) == 0
        @test prob.differential_vars == [1 < i < 7 && 1 < j < 7 for i in 1:7 for j in 1:7]
    end
    @testset "2D periodic" begin
        U = u(t, x, y)
        prob = dae_problem(
            Dt(U) ~ lap2D(U),
            [
                u(0, x, y) ~ 0.0, u(t, 0, y) ~ u(t, 1, y), u(t, x, 0) ~ 0.0,
                Dy(u(t, x, 1)) ~ 0.0,
            ],
            [t, x, y], [U], [x => h, y => h]
        )
        @test zero_diagonal(prob) == 0
    end
    @testset "3D nonlinear Laplacian" begin
        U = u(t, x, y, z)
        K = 1 + U^2
        prob = dae_problem(
            Dt(U) ~ Dx(K * Dx(U)) + Dy(K * Dy(U)) + Dz(K * Dz(U)) + 1.0,
            [
                u(0, x, y, z) ~ 0.0, u(t, 0, y, z) ~ 0.0, Dx(u(t, 1, y, z)) ~ 0.0,
                Dy(u(t, x, 0, z)) ~ 0.0, Dy(u(t, x, 1, z)) ~ 0.0,
                Dz(u(t, x, y, 0)) ~ 0.0, Dz(u(t, x, y, 1)) ~ 0.0,
            ],
            [t, x, y, z], [U], [x => h, y => h, z => h]
        )
        @test zero_diagonal(prob, sin.(1:(7^3))) == 0
        # the interior is differential, whatever row its equation is in
        interior = vec([all(i -> 1 < i < 7, Tuple(I)) for I in CartesianIndices((7, 7, 7))])
        @test prob.differential_vars == interior
    end
end
