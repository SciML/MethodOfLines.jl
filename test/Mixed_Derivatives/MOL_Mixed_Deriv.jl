using ModelingToolkit, MethodOfLines, LinearAlgebra, Test, OrdinaryDiffEq, DomainSets,
    NonlinearSolve
using SciMLBase
using ModelingToolkit: Differential

# Broken in MTK - second-order time derivatives cause order lowering in mtkcompile,
# creating uˍt variables without initial conditions in the u0 map.
# This is a PDEBase issue that needs to be fixed upstream.
@testset "Test 00: Dtt(u) + Dtx(u(t,x)) - Dxx(u(t,x)) ~ Dxx(x)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dtt = Differential(t)^2
    Dxx = Differential(x)^2
    Dtx = Differential(t) * Differential(x)

    assf(t, x) = sinpi(2 * (t + (1 + sqrt(5)) * x / 2)) +
        cospi(2 * (t + (1 - sqrt(5)) * x / 2))
    aDtf(t, x) = 2pi * cospi(2 * (t + (1 + sqrt(5)) * x / 2)) -
        2pi * sinpi(2 * (t + (1 - sqrt(5)) * x / 2))
    # Where asf(t, x) ~ 0, NonlinearSolved
    xmin = -0.1118033987645
    xmax = 0.33541019624

    eq = [Dtt(u(t, x)) + Dtx(u(t, x)) - Dxx(u(t, x)) ~ Dxx(x)]

    bcs = [
        u(1.0e-9, x) ~ assf(1.0e-9, x),
        Dt(u(1.0e-9, x)) ~ aDtf(1.0e-9, x),
        u(t, xmin) ~ 0,
        u(t, xmax) ~ 0,
    ]

    domain = [
        t ∈ Interval(1.0e-9, 1.0),
        x ∈ Interval(xmin, xmax),
    ]

    @named pdesys = PDESystem(eq, bcs, domain, [t, x], [u(t, x)])

    dx = (xmax - xmin) / 20
    discretization = MOLFiniteDifference([x => dx], t, advection_scheme = WENOScheme())

    @test_broken begin
        prob = discretize(pdesys, discretization)
        sol = solve(prob, FBDF())

        xdisc = sol[x]
        tdisc = sol[t]
        usol = sol[u(t, x)]

        asol = [assf(t, x) for t in tdisc, x in xdisc]
        usol ≈ asol
    end
end

@testset "Test 01: Dt(u) ~ Dxy(u)" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxxy = Differential(x)^2 * Differential(y)

    eq = [Dt(u(t, x, y)) ~ Dxxy(u(t, x, y))]

    bcs = [
        u(0, x, y) ~ sinpi(x + y),
        u(t, 0, y) ~ sinpi(y),
        u(t, 1, y) ~ sinpi(1 + y),
        u(t, x, 0) ~ sinpi(x),
        u(t, x, 1) ~ sinpi(x + 1),
    ]

    domain = [
        t ∈ Interval(0.0, 1.0),
        x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0),
    ]

    @named pdesys = PDESystem(eq, bcs, domain, [t, x, y], [u(t, x, y)])

    dx = 0.1
    dy = 0.1
    discretization = MOLFiniteDifference([x => dx, y => dy], t)

    prob = discretize(pdesys, discretization, advection_scheme = WENOScheme())
    sol = solve(prob; saveat = 0.1)
    @test SciMLBase.successful_retcode(sol)
end

# g = x^2 y + 2t + 1 solves Dt(u) = Dxxy(u) exactly (Dxxy g = 2), so every discrete right-hand side at
# the initial condition is 2 up to roundoff. Nine points per axis give seven interior points, enough for
# the five interior taps that corner extrapolation needs; the precompile workload uses this same fixture.
@testset "Dt(u) ~ Dxxy(u) manufactured solution, corner extrapolation" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxxy = Differential(x)^2 * Differential(y)

    g(t, x, y) = x^2 * y + 2t + 1
    eq = [Dt(u(t, x, y)) ~ Dxxy(u(t, x, y))]
    bcs = [
        u(0, x, y) ~ g(0, x, y),
        u(t, 0, y) ~ g(t, 0, y),
        u(t, 1, y) ~ g(t, 1, y),
        u(t, x, 0) ~ g(t, x, 0),
        u(t, x, 1) ~ g(t, x, 1),
    ]
    domain = [
        t ∈ Interval(0.0, 0.1),
        x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domain, [t, x, y], [u(t, x, y)])

    n = 9
    sys, tspan = symbolic_discretize(pdesys, MOLFiniteDifference([x => n, y => n], t))
    prob = ODEProblem(mtkcompile(sys), nothing, tspan)
    @test length(prob.u0) == (n - 2)^2

    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, first(tspan))
    # the mixed stencil's coefficients scale like h^-3, so does its roundoff
    h = 1 / (n - 1)
    @test maximum(abs, du .- 2) < 1.0e3 * eps() * h^-3
end

@testset "Mixed steady state problem" begin
    @parameters x y
    @variables u(..)
    Dx = Differential(x)
    Dy = Differential(y)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxy = Differential(x) * Differential(y)

    eq = [Dxx(u(x, y)) + Dyy(u(x, y)) + Dxy(u(x, y)) ~ 1]

    bcs = [
        u(0, y) ~ 0,
        #Dx(u(0, y)) ~ y,
        u(1, y) ~ y,
        #Dx(u(1, y)) ~ y,
        u(x, 0) ~ 0,
        #Dy(u(x, 0)) ~ x,
        u(x, 1) ~ x,        #Dy(u(x, 1)) ~ x
    ]

    domain = [
        x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0),
    ]

    analytic_u(x, y) = x * y

    @named pdesys = PDESystem(eq, bcs, domain, [x, y], [u(x, y)])

    dx = 0.1
    dy = 0.08

    disc = MOLFiniteDifference([x => 20, y => 20], approx_order = 2)

    prob = discretize(pdesys, disc)

    sol = solve(prob, NewtonRaphson())

    @test SciMLBase.successful_retcode(sol)

    grid = range(0.0, 1.0, length = 20)
    @test sol[x] ≈ grid
    @test sol[y] ≈ grid

    solu = sol[u(x, y)]
    exact = [analytic_u(xi, yi) for xi in grid, yi in grid]
    @test maximum(abs, (solu .- exact)[2:(end - 1), 2:(end - 1)]) < sqrt(eps(Float64))
end

# The pointwise path only builds mixed derivative rules for equations that contain one, so
# every way of writing one has to be detected. Stationary systems are discretized pointwise.
@testset "Mixed derivative detection" begin
    @parameters x y
    @variables u(..)
    Dx = Differential(x)
    Dy = Differential(y)
    U = u(x, y)

    domain = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    bcs = [u(0, y) ~ 0, u(1, y) ~ y, u(x, 0) ~ 0, u(x, 1) ~ x]
    disc = MOLFiniteDifference([x => 8, y => 8], approx_order = 2)
    function discretized_derivatives(eq)
        @named pdesys = PDESystem(eq, bcs, domain, [x, y], [U])
        sys, _ = symbolic_discretize(pdesys, disc)
        return count(e -> occursin("Differential", string(e)), equations(sys))
    end

    mixed = [
        Dx(Dy(U)),
        Dy(Dx(U)),
        (Dx * Dy)(U),
        (Dx^2 * Dy)(U),
        (Dx * Dy^2)(U),
        (Dx^2 * Dy^2)(U),
        x * y * Dx(Dy(U)),
        U * Dy(Dx(U)),
        sin(1 + Dx(Dy(U))^2),
    ]
    @testset "$term" for term in mixed
        @test discretized_derivatives((Dx^2)(U) + (Dy^2)(U) + term ~ 1) == 0
        @test discretized_derivatives((Dx^2)(U) + (Dy^2)(U) ~ term) == 0
    end
end

@testset "Wave Equation u_tt ~ u_xx" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dtt = Differential(t)^2
    Dxx = Differential(x)^2

    eq = [Dtt(u(t, x)) ~ Dxx(u(t, x))]

    bcs = [
        u(0, x) ~ sinpi(x),
        Dt(u(0, x)) ~ 0,
        u(t, 0) ~ 0,
        u(t, 1) ~ 0,
    ]

    domain = [
        t ∈ Interval(0.0, 1.0),
        x ∈ Interval(0.0, 1.0),
    ]

    analytic_u(t, x) = sinpi(x) * cospi(t)

    @named pdesys = PDESystem(eq, bcs, domain, [t, x], [u(t, x)])

    dx = 0.01

    disc = MOLFiniteDifference([x => dx], t)

    prob = discretize(pdesys, disc)

    sol = solve(prob, FBDF(), saveat = 0.1)

    xdisc = sol[x]
    tdisc = sol[t]
    usol = sol[u(t, x)]

    asol = [analytic_u(t, x) for t in tdisc, x in xdisc]

    @test usol ≈ asol atol = 1.0e-2
end

# `Dx(Dy(Dx(u)))` needs an auxiliary variable for `Dx(u)`, which has to be substituted
# inside the outer derivatives; before, `transform_pde_system!` never returned.
@testset "Nested mixed derivative Dx(Dy(Dx(u))) is discretized (#779)" begin
    @parameters x y
    @variables u(..)
    Dx = Differential(x)
    Dy = Differential(y)
    Dxx = Dx^2
    Dyy = Dy^2

    eq = Dxx(u(x, y)) + Dyy(u(x, y)) + Dx(Dy(Dx(u(x, y)))) ~ 1
    bcs = [u(0, y) ~ 0, u(1, y) ~ y, u(x, 0) ~ 0, u(x, 1) ~ x]
    domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [x, y], [u(x, y)])

    disc = MOLFiniteDifference([x => 9, y => 9])
    sys, _ = @test_logs (:warn,) match_mode = :any symbolic_discretize(pdesys, disc)
    @test sys isa ModelingToolkit.System

    @testset "Auxiliary substitution reuses shared expressions" begin
        function auxiliary_rewrite_allocations(depth)
            forcing = x
            for _ in 1:depth
                forcing = sin(forcing) + cos(forcing)
            end
            mol = MethodOfLines
            vmap = mol.VariableMap(pdesys, disc)
            equations = [Dx(Dy(Dx(u(x, y)))) ~ forcing]
            boundaries = copy(bcs)
            orders = Dict(iv => mol.d_orders(iv, boundaries) for iv in mol.all_ivs(vmap))
            boundarymap = mol.PDEBase.parse_bcs(boundaries, vmap, orders)
            inner_derivative = mol.unwrap(Dx(u(x, y)))
            allocated = @test_logs (:warn,) match_mode = :any begin
                @allocated mol.create_aux_variable!(
                    equations, boundaries, boundarymap, vmap, inner_derivative
                )
            end
            auxiliary = mol.diff2term(inner_derivative)
            @test isequal(first(equations), Dx(Dy(auxiliary)) ~ forcing)
            return allocated
        end

        auxiliary_rewrite_allocations(4)
        small = auxiliary_rewrite_allocations(12)
        large = auxiliary_rewrite_allocations(16)
        @test large < 4 * small
    end

    @parameters t
    @variables v(..)
    Dt = Differential(t)
    eq1 = Dt(v(t, x)) + Dx(Dt(Dx(v(t, x)))) ~ 0
    bcs1 = [v(0, x) ~ x, v(t, 0) ~ 0, v(t, 1) ~ 1]
    domains1 = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys1 = PDESystem(eq1, bcs1, domains1, [t, x], [v(t, x)])
    sys1, _ = @test_logs (:warn,) match_mode = :any symbolic_discretize(
        pdesys1, MOLFiniteDifference([x => 9], t)
    )
    @test sys1 isa ModelingToolkit.System
end

@testset "Mixed derivative with coefficient when untransformed (#783)" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)

    c(x) = 1 + cos(x) / 2
    u_exact(t, x, y) = exp(-t) * sin(x) * cos(y)
    forcing(t, x, y) = -u_exact(t, x, y) +
        exp(-t) * sin(y) * ((1 + cos(x) / 2) * cos(x) - sin(x)^2 / 2)

    eq = [Dt(u(t, x, y)) ~ Dx(c(x) * Dy(u(t, x, y))) + forcing(t, x, y)]

    # Periodic BCs disable system transformation automatically
    bcs_periodic = [
        u(0, x, y) ~ u_exact(0, x, y),
        u(t, 0, y) ~ u(t, 2pi, y),
        u(t, x, 0) ~ u(t, x, 2pi),
    ]
    domain_periodic = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 2pi), y ∈ Interval(0.0, 2pi)]
    @named pdesys_periodic = PDESystem(eq, bcs_periodic, domain_periodic, [t, x, y], [u(t, x, y)])

    for scheme in (UpwindScheme(), WENOScheme())
        disc = MOLFiniteDifference([x => 17, y => 17], t; advection_scheme = scheme)
        prob = discretize(pdesys_periodic, disc)
        sol = solve(prob; saveat = 0.2)
        @test SciMLBase.successful_retcode(sol)
        xdisc = sol[x]
        ydisc = sol[y]
        tdisc = sol[t]
        usol = sol[u(t, x, y)]
        asol = [u_exact(ti, xi, yi) for ti in tdisc, xi in xdisc, yi in ydisc]
        @test maximum(abs, usol .- asol) < 0.02
    end

    # Explicit should_transform = false with Dirichlet BCs on a parabolic mixed-derivative PDE
    eq_dirichlet = [
        Dt(u(t, x, y)) ~ (Dx^2)(u(t, x, y)) + (Dy^2)(u(t, x, y)) +
            Dx(c(x) * Dy(u(t, x, y))) + forcing(t, x, y) + 2 * u_exact(t, x, y),
    ]
    bcs_dirichlet = [
        u(0, x, y) ~ u_exact(0, x, y),
        u(t, 0, y) ~ u_exact(t, 0, y),
        u(t, 1, y) ~ u_exact(t, 1, y),
        u(t, x, 0) ~ u_exact(t, x, 0),
        u(t, x, 1) ~ u_exact(t, x, 1),
    ]
    domain_dirichlet = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys_dirichlet = PDESystem(eq_dirichlet, bcs_dirichlet, domain_dirichlet, [t, x, y], [u(t, x, y)])

    prob_f = discretize(pdesys_dirichlet, MOLFiniteDifference([x => 11, y => 11], t; should_transform = false))
    sol_f = solve(prob_f; saveat = 0.2)
    @test SciMLBase.successful_retcode(sol_f)
    asol_f = [u_exact(ti, xi, yi) for ti in sol_f[t], xi in sol_f[x], yi in sol_f[y]]
    @test maximum(abs, sol_f[u(t, x, y)] .- asol_f) < 0.01

    nested_forcing(t, x, y) = -u_exact(t, x, y) -
        exp(-t) * sin(y) * (sin(x) + sin(x) * cos(x))
    eq_nested = [Dt(u(t, x, y)) ~ Dx(c(x) * Dx(Dy(u(t, x, y)))) + nested_forcing(t, x, y)]
    @named pdesys_nested = PDESystem(
        eq_nested, bcs_dirichlet, domain_dirichlet, [t, x, y], [u(t, x, y)]
    )
    prob_nested = discretize(
        pdesys_nested, MOLFiniteDifference([x => 11, y => 11], t; should_transform = false)
    )
    sol_nested = solve(prob_nested; saveat = 0.2)
    @test SciMLBase.successful_retcode(sol_nested)
    asol_nested = [
        u_exact(ti, xi, yi) for ti in sol_nested[t], xi in sol_nested[x], yi in sol_nested[y]
    ]
    @test maximum(abs, sol_nested[u(t, x, y)] .- asol_nested) < 0.01
end

@testset "Mixed derivative in a flux with two same-axis derivatives (WENO)" begin
    @parameters t x y
    @variables u(..) w(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    U = u(t, x, y)
    W = w(t, x, y)
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 2pi), y ∈ Interval(0.0, 2pi)]
    disc = MOLFiniteDifference([x => 17, y => 17], t; advection_scheme = WENOScheme())

    flux = Dx(Dx(U) * Dx(Dy(U)))
    bcs = [u(0, x, y) ~ sin(x) * cos(y), u(t, 0, y) ~ u(t, 2pi, y), u(t, x, 0) ~ u(t, x, 2pi)]
    @named original = PDESystem([Dt(U) ~ flux], bcs, domains, [t, x, y], [U])
    @named expanded = PDESystem(
        [Dt(U) ~ expand_derivatives(flux)], bcs, domains, [t, x, y], [U]
    )
    sys_original, _ = symbolic_discretize(original, disc)
    sys_expanded, _ = symbolic_discretize(expanded, disc)
    @test isequal(equations(sys_original), equations(sys_expanded))

    u_exact(t, x, y) = exp(-t) * sin(x) * cos(y)
    forcing(t, x, y) = -u_exact(t, x, y) -
        exp(-t) * cos(y)^3 * (cos(x)^3 - 2 * cos(x) * sin(x)^2)
    eqs = [
        Dt(U) ~ Dx(Dx(U) * Dx(W) * (Dy^2)(W)) + forcing(t, x, y),
        Dt(W) ~ 0,
    ]
    bcs = [
        u(0, x, y) ~ u_exact(0, x, y), w(0, x, y) ~ cos(x) * cos(y),
        u(t, 0, y) ~ u(t, 2pi, y), u(t, x, 0) ~ u(t, x, 2pi),
        w(t, 0, y) ~ w(t, 2pi, y), w(t, x, 0) ~ w(t, x, 2pi),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [U, W])
    sol = solve(discretize(pdesys, disc); saveat = 0.05)
    @test SciMLBase.successful_retcode(sol)
    asol = [u_exact(ti, xi, yi) for ti in sol[t], xi in sol[x], yi in sol[y]]
    @test maximum(abs, sol[U] .- asol) < 0.01
end
