# 1D Non-Linear Diffusion tests
# See doi:10.1016/j.camwa.2006.12.077

# TODO: Add more complex tests.

# Packages and inclusions
using ModelingToolkit, MethodOfLines, LinearAlgebra, Test, OrdinaryDiffEq, DomainSets
using SciMLBase
using ModelingToolkit: Differential, mtkcompile
using StableRNGs

# Tests
@testset "Test 00: Dt(u(t,x)) ~ Dx(u(t,x)^(-1) * Dx(u(t,x)))" begin
    # Variables, parameters, and derivatives
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0
    c = 1.0
    a = 1.0

    # Analytic solution
    analytic_sol_func(t, x) = 2.0 * (c + t) / (a + x)^2

    # Equation
    eq = Dt(u(t, x)) ~ Dx(u(t, x)^(-1) * Dx(u(t, x)))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x) ~ analytic_sol_func(t_min, x),
        u(t, x_min) ~ analytic_sol_func(t, x_min),
        u(t, x_max) ~ analytic_sol_func(t, x_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    # PDE system
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    # Method oflines discretization
    dx = 0:0.01:2
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)

    @test SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]
    @test asf ≈ sol′[end, :] atol = 0.1

    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="analytic solution")
    #plot!(r_space, sol′, label="numeric solution")
    #savefig("plots/MOL_NonLinear_Diffusion_1D_Test00.png")

end

# @testset "Test 01: Dt(u(t,x)) ~ Dx(u(t,x) * Dx(u(t,x)))" begin
#     # Variables, parameters, and derivatives
#     @parameters t x
#     @variables u(..)
#     Dx = Differential(x)
#     Dt = Differential(t)
#     t_min = 0.0
#     t_max = 2.0
#     x_min = 0.0
#     x_max = 2.0
#     c = 1.0
#     a = 1.0

#     # Analytic solution
#     analytic_sol_func(t, x) = 2.0 * (c + t) / (a + x)^2

#     # Equation
#     eq = Dt(u(t, x)) ~ Dx(u(t, x) * Dx(u(t, x)))

#     # Initial and boundary conditions
#     bcs = [u(t_min, x) ~ analytic_sol_func(t_min, x),
#         u(t, x_min) ~ analytic_sol_func(t, x_min),
#         u(t, x_max) ~ analytic_sol_func(t, x_max)]

#     # Space and time domains
#     domains = [t ∈ Interval(t_min, t_max),
#         x ∈ Interval(x_min, x_max)]

#     # PDE system
#     @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

#     # Method of lines discretization
#     dx = 0.01
#     discretization = MOLFiniteDifference([x => dx], t)
#     prob = SciMLBase.discretize(pdesys, discretization)

#     # Solution of the ODE system
#     using OrdinaryDiffEq
#     sol = solve(prob, Rosenbrock32())

#     # Test against exact solution
#     # Test against exact solution
#     r_space = sol[x]
#     asf = [analytic_sol_func(sol[t][end], x) for x in r_space]

#     sol′ = sol[u(t, x)][end, :]
#     @test asf ≈ sol′ atol = 0.1

#     # Plots
#     #using Plots
#     #plot(r_space, asf, seriestype = :scatter,label="analytic solution")
#     #plot!(r_space, sol′, label="numeric solution")
#     #savefig("plots/MOL_NonLinear_Diffusion_1D_Test00.png")

# end

@testset "Test 01a: Dt(u(t,x)) ~ Dx(u(t,x)^2 * Dx(u(t,x)))" begin

    # Variables, parameters, and derivatives
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0
    c = 50.0
    h = 0.5

    # Analytic solution
    analytic_sol_func(t, x) = 0.5 * (x + h) / sqrt(c - t)

    # Equation
    eq = Dt(u(t, x)) ~ Dx(u(t, x)^2 * Dx(u(t, x)))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x) ~ analytic_sol_func(t_min, x),
        u(t, x_min) ~ analytic_sol_func(t, x_min),
        u(t, x_max) ~ analytic_sol_func(t, x_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    # PDE system
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    # Method of lines discretization
    dx = 0:0.01:2
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    discretization = MOLFiniteDifference([x => dx], t, approx_order = 2)
    prob = SciMLBase.discretize(pdesys, discretization)

    #disco = MOLFiniteDifference_original([x=>dx],t)
    #prob_orig = discretize_original(pdesys,disco)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)

    @test SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]
    @test asf ≈ sol′[end, :] atol = 0.1
    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="analytic solution")
    #plot!(r_space, sol′, label="numeric solution")
    #savefig("MOL_NonLinear_Diffusion_1D_Test01.png")

end

@testset "Test 01b: Dt(u(t,x)) ~ Dx(u(t,x)^2 * Dx(u(t,x))), order 4" begin

    # Variables, parameters, and derivatives
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0
    c = 50.0
    h = 0.5

    # Analytic solution
    analytic_sol_func(t, x) = 0.5 * (x + h) / sqrt(c - t)

    # Equation
    eq = Dt(u(t, x)) ~ Dx(u(t, x)^2 * Dx(u(t, x)))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x) ~ analytic_sol_func(t_min, x),
        u(t, x_min) ~ analytic_sol_func(t, x_min),
        u(t, x_max) ~ analytic_sol_func(t, x_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    # PDE system
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    # Method of lines discretization
    dx = 0:0.01:2
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    discretization = MOLFiniteDifference([x => dx], t, approx_order = 4)
    prob = SciMLBase.discretize(pdesys, discretization)

    #disco = MOLFiniteDifference_original([x=>dx],t)
    #prob_orig = discretize_original(pdesys,disco)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)

    @test SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]
    @test asf ≈ sol′[end, :] atol = 0.1
    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="analytic solution")
    #plot!(r_space, sol′, label="numeric solution")
    #savefig("MOL_NonLinear_Diffusion_1D_Test01.png")

end

# @testset "Test 01c: Dt(u(t,x)) ~ Dx(u(t,x)^3 * Dx(u(t,x)))" begin

#     # Variables, parameters, and derivatives
#     @parameters t x
#     @variables u(..)
#     Dx = Differential(x)
#     Dt = Differential(t)
#     t_min = 0.0
#     t_max = 2.0
#     x_min = 0.0
#     x_max = 2.0
#     c = 50.0
#     h = 0.50

#     # Analytic solution
#     analytic_sol_func(t, x) = 0.5 * (x + h) / sqrt(c - t)

#     # Equation
#     eq = Dt(u(t, x)) ~ Dx(u(t, x)^3 * Dx(u(t, x)))

#     # Initial and boundary conditions
#     bcs = [u(t_min, x) ~ analytic_sol_func(t_min, x),
#         u(t, x_min) ~ analytic_sol_func(t, x_min),
#         u(t, x_max) ~ analytic_sol_func(t, x_max)]

#     # Space and time domains
#     domains = [t ∈ Interval(t_min, t_max),
#         x ∈ Interval(x_min, x_max)]

#     # PDE system
#     @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

#     # Method of lines discretization
#     dx = 0.01
#     discretization = MOLFiniteDifference([x => dx], t)
#     prob = SciMLBase.discretize(pdesys, discretization)

#     # Solution of the ODE system
#     using OrdinaryDiffEq
#     sol = solve(prob, Rosenbrock32())

#     # Test against exact solution
#     # Test against exact solution
#     r_space = sol[x]
#     asf = [analytic_sol_func(sol[t][end], x) for x in r_space]

#     sol′ = sol[u(t, x)]
#     @test asf ≈ sol′ atol = 0.1

#     # Plots
#     #using Plots
#     #plot(r_space, asf, seriestype = :scatter,label="analytic solution")
#     #plot!(r_space, sol′, label="numeric solution")
#     #savefig("MOL_NonLinear_Diffusion_1D_Test01.png")

# end

@testset "Test 02: Dt(u(t,x)) ~ Dx(1. / (1. + u(t,x)^2) * Dx(u(t,x))) Neumann BCs" begin

    # Variables, parameters, and derivatives
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 0.8

    # Analytic solution
    analytic_sol_func(t, x) = tan(x)
    analytic_deriv_func(t, x) = sec(x)^2

    # Equation
    eq = Dt(u(t, x)) ~ Dx(1.0 / (1.0 + u(t, x)^2) * Dx(u(t, x)))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x) ~ analytic_sol_func(t_min, x),
        Dx(u(t, x_min)) ~ analytic_deriv_func(t, x_min),
        Dx(u(t, x_max)) ~ analytic_deriv_func(t, x_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    # PDE system
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    # Method of lines discretization
    dx = 0:0.01:0.8
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)
    @test SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]

    m = max(asf..., sol′[end, :]...)
    @test asf / m ≈ sol′[end, :] / m atol = 0.16 # the difference occurs when tan(x) goes to infinite

    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="Analytic solution")
    #plot!(r_space, sol′, label="Numeric solution")
    #savefig("MOL_NonLinear_Diffusion_1D_Test02.png")

end

@testset "Test 02a: Dt(u(t,x)) ~ Dx(1. / (u(t,x)^2 + 1.) * Dx(u(t,x)))" begin

    # Variables, parameters, and derivatives
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 0.8

    # Analytic solution
    analytic_sol_func(t, x) = tan(x)

    # Equation
    eq = Dt(u(t, x)) ~ Dx(1.0 / (u(t, x)^2 + 1.0) * Dx(u(t, x)))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x) ~ analytic_sol_func(t_min, x),
        u(t, x_min) ~ analytic_sol_func(t, x_min),
        u(t, x_max) ~ analytic_sol_func(t, x_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    # PDE system
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    # Method of lines discretization
    dx = 0:0.01:0.8
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)

    @test SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]

    m = max(asf..., sol′[end, :]...)
    @test asf / m ≈ sol′[end, :] / m atol = 0.16 # the difference occurs when tan(x) goes to infinite

    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="Analytic solution")
    #plot!(r_space, sol′, label="Numeric solution")
    #savefig("MOL_NonLinear_Diffusion_1D_Test02.png")

end

@testset "Test 03: Dt(u(t,x)) ~ Dx(1. / (u(t,x)^2 - 1.) * Dx(u(t,x)))" begin

    # Variables, parameters, and derivatives
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0

    # Analytic solution
    analytic_sol_func(t, x) = -coth(x) #
    #analytic_deriv_func(t,x) = csch(x)^2

    # Equation
    eq = Dt(u(t, x)) ~ Dx(1.0 / (u(t, x)^2 - 1.0) * Dx(u(t, x)))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x) ~ analytic_sol_func(t_min, x),
        u(t, x_min) ~ analytic_sol_func(t, x_min),
        u(t, x_max) ~ analytic_sol_func(t, x_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    # PDE system
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    # Method of lines discretization
    dx = 0:0.01:2
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)

    @test_broken SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]
    @test asf ≈ sol′[end, :] atol = 0.1

    m = max(asf..., sol′[end, :]...)
    @test asf / m ≈ sol′[end, :] / m atol = 0.16 # the difference occurs when tan(x) goes to infinite

    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="Analytic solution")
    #plot!(r_space, sol′, label="Numeric solution")
    #savefig("MOL_NonLinear_Diffusion_1D_Test03.png")
end

@testset "Test 03a: Dt(u(t,x)) ~ Dx(1. / (-1. + u(t,x)^2) * Dx(u(t,x)))" begin

    # Variables, parameters, and derivatives
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0

    # Analytic solution
    analytic_sol_func(t, x) = -coth(x)

    # Equation
    eq = Dt(u(t, x)) ~ Dx(1.0 / (-1.0 + u(t, x)^2) * Dx(u(t, x)))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x) ~ analytic_sol_func(t_min, x),
        u(t, x_min) ~ analytic_sol_func(t, x_min),
        u(t, x_max) ~ analytic_sol_func(t, x_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    # PDE system
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    # Method of lines discretization
    dx = 0:0.01:2
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)

    @test_broken SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]

    m = max(asf..., sol′[end, :]...)
    @test asf / m ≈ sol′[end, :] / m atol = 0.16 # the difference occurs when tan(x) goes to infinite

    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="Analytic solution")
    #plot!(r_space, sol′, label="Numeric solution")
    #savefig("MOL_NonLinear_Diffusion_1D_Test03.png")

end

# Spacings h, 2h, h, 2h, ... on [0, 1], as in the nonuniform nonlinear-laplacian report.
# `3m * h = 1`, and the final assignment removes the accumulated roundoff.
function alternating_laplacian_grid(m)
    h = 1 / (3m)
    grid = [0.0; cumsum(repeat([h, 2h], m))]
    grid[end] = 1.0
    return grid
end

function nonlinear_laplacian_problem(pdesys, time, iv, grid; approx_order = 2)
    disc = MOLFiniteDifference([iv => grid], time; approx_order = approx_order)
    sys, tspan = symbolic_discretize(pdesys, disc)
    return ODEProblem(mtkcompile(sys), nothing, tspan)
end

function nonlinear_laplacian_rhs(prob, state = prob.u0)
    if SciMLBase.isinplace(prob.f)
        out = similar(state)
        prob.f(out, state, prob.p, 0.0)
        return out
    end
    return prob.f(state, prob.p, 0.0)
end

function nonlinear_laplacian_rhs_error(pdesys, time, iv, grid; approx_order = 2, exact)
    prob = nonlinear_laplacian_problem(pdesys, time, iv, grid; approx_order)
    du = nonlinear_laplacian_rhs(prob)
    @test all(xi -> 0 <= xi <= 1, prob.u0)
    errs = [abs(du[i] - exact(prob.u0[i])) for i in eachindex(du, prob.u0)]
    return maximum(errs)
end

@testset "Nonuniform nonlinear Laplacian right-hand side order" begin
    # u = x. Then Dx(x^2 * Dx(u)) = 2x and Dx(exp(x) * Dx(u)) = exp(x).
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    bcs = [u(0.0, x) ~ x, u(t, 0.0) ~ 0.0, u(t, 1.0) ~ 1.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named quad = PDESystem(
        Dt(u(t, x)) ~ Dx(x^2 * Dx(u(t, x))), bcs, domains, [t, x], [u(t, x)]
    )
    @named exponential = PDESystem(
        Dt(u(t, x)) ~ Dx(exp(x) * Dx(u(t, x))), bcs, domains, [t, x], [u(t, x)]
    )

    # A quadratic flux sampled at the faces is differentiated exactly by any
    # stencil of at least three points. The tolerance is roundoff, far below the
    # first-order error h/2 of the two-point face difference on this grid
    # (about 1.7e-2 at m = 10, where h = 1/30).
    quad_exact(xi) = 2xi
    alternating = alternating_laplacian_grid(10)
    uniform = collect(range(0.0, 1.0; length = 21))
    @test nonlinear_laplacian_rhs_error(quad, t, x, uniform; exact = quad_exact) < 1.0e-8
    @test nonlinear_laplacian_rhs_error(quad, t, x, alternating; exact = quad_exact) <
        1.0e-8
    @test nonlinear_laplacian_rhs_error(
        quad, t, x, alternating; approx_order = 4, exact = quad_exact
    ) < 1.0e-8

    # exp(x) is not a low-degree polynomial. Halving h must reduce the interior
    # error by more than 3. A first-order scheme reduces it by about 2, and a
    # second-order scheme by about 4. The window drops the one-sided nodes.
    function window_error(grid)
        prob = nonlinear_laplacian_problem(exponential, t, x, grid)
        du = nonlinear_laplacian_rhs(prob)
        errs = [
            abs(du[i] - exp(prob.u0[i]))
                for i in eachindex(du, prob.u0) if 0.2 <= prob.u0[i] <= 0.8
        ]
        @test !isempty(errs)
        return maximum(errs)
    end
    e = [window_error(alternating_laplacian_grid(m)) for m in (8, 16, 32)]
    @test e[1] / e[2] > 3
    @test e[2] / e[3] > 3

    # Equally spaced vector grids must retain the order-four half-offset accuracy
    # of the corresponding range grid.
    @named cubic = PDESystem(
        Dt(u(t, x)) ~ Dx((1 + x^3) * Dx(u(t, x))), bcs, domains, [t, x], [u(t, x)]
    )
    uniform_ranges = [0.0:(1 / n):1.0 for n in (16, 32, 64)]
    multiplied_grids = [collect(0:n) .* (1 / n) for n in (20, 40, 80)]
    for grid in Iterators.flatten((uniform_ranges, map(collect, uniform_ranges), multiplied_grids))
        prob = nonlinear_laplacian_problem(cubic, t, x, grid; approx_order = 4)
        du = nonlinear_laplacian_rhs(prob)
        interior = [
            abs(du[i] - 3 * prob.u0[i]^2)
                for i in eachindex(du, prob.u0) if 0.2 <= prob.u0[i] <= 0.8
        ]
        @test !isempty(interior)
        @test maximum(interior) < 1.0e-8
    end
end

@testset "Nonuniform Dirichlet diffusion spectrum" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    bcs = [u(0.0, x) ~ sinpi(x), u(t, 0.0) ~ 0.0, u(t, 1.0) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]

    cases = (
        ([1, 3, 4, 6, 3, 6, 1, 1, 2, 4], 1 + 30exp(-300 * (x - 29 / 31)^2)),
        ([1, 2, 1, 16, 1, 8, 2, 8, 8, 2], 1 + 20exp(-5000 * (x - 1 / 14)^2)),
        # The compact correction is invertible on this grid but gives a negative face weight.
        ([1, 5, 10, 9, 4, 3, 8, 1, 7, 9], 1 + x),
    )
    for (steps, diffusivity) in cases
        @named pdesys = PDESystem(
            Dt(u(t, x)) ~ Dx(diffusivity * Dx(u(t, x))), bcs, domains, [t, x], [u(t, x)]
        )
        grid = cumsum([0; steps]) ./ sum(steps)
        prob = nonlinear_laplacian_problem(pdesys, t, x, grid; approx_order = 4)
        n = length(prob.u0)
        basis = Matrix{eltype(prob.u0)}(I, n, n)
        operator = reduce(hcat, [nonlinear_laplacian_rhs(prob, e) for e in eachcol(basis)])
        @test n == length(grid) - 2
        @test maximum(real, eigvals(operator)) < 0
    end

    @named quadratic_state = PDESystem(
        Dt(u(t, x)) ~ Dx((1 + x) * Dx(u(t, x))),
        [u(0.0, x) ~ x^2, u(t, 0.0) ~ 0.0, u(t, 1.0) ~ 1.0],
        domains, [t, x], [u(t, x)]
    )
    steps = [3, 2, 3, 2, 3, 4, 3, 2, 3, 2]
    irregular = cumsum([0; steps]) ./ sum(steps)
    for grid in (alternating_laplacian_grid(10), irregular)
        prob = nonlinear_laplacian_problem(quadratic_state, t, x, grid; approx_order = 4)
        @test maximum(abs, nonlinear_laplacian_rhs(prob) .- (2 .+ 4 .* sqrt.(prob.u0))) < 1.0e-8
    end
end
