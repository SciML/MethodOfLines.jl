# 2D diffusion problem

# Packages and inclusions
using ModelingToolkit, MethodOfLines, LinearAlgebra, Test, OrdinaryDiffEq, DomainSets
import SciMLBase
using ModelingToolkit: Differential
using SymbolicIndexingInterface: variable_index
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

# Tests
@testset "Test 00: Dt(u(t,x,y)) ~ Dxx(u(t,x,y)) + Dyy(u(t,x,y))" begin

    # Variables, parameters, and derivatives
    @parameters t x y
    @variables u(..)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0
    y_min = 0.0
    y_max = 2.0
    dx = 0.1
    dy = 0.2
    order = 4

    # Analytic solution
    analytic_sol_func(t, x, y) = exp(x + y) * cos(x + y + 4t)

    # Equation
    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))

    # Initial and boundary conditions
    bcs = [
        u(t_min, x, y) ~ analytic_sol_func(t_min, x, y),
        u(t, x_min, y) ~ analytic_sol_func(t, x_min, y),
        u(t, x_max, y) ~ analytic_sol_func(t, x_max, y),
        u(t, x, y_min) ~ analytic_sol_func(t, x, y_min),
        u(t, x, y_max) ~ analytic_sol_func(t, x, y_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
        y ∈ Interval(y_min, y_max),
    ]

    # Space and time domains
    @named pdesys = PDESystem([eq], bcs, domains, [t, x, y], [u(t, x, y)])

    # Test against exact solution
    Nx = floor(Int64, (x_max - x_min) / dx) + 1
    Ny = floor(Int64, (y_max - y_min) / dy) + 1

    # Method of lines discretization
    discretization = MOLFiniteDifference([x => dx, y => dy], t; approx_order = order)
    prob = SciMLBase.discretize(pdesys, discretization)
    sol = solve(prob)
    r_space_x = sol[x]
    r_space_y = sol[y]
    asf = [analytic_sol_func(t_max, X, Y) for X in r_space_x, Y in r_space_y]
    asf[1, 1] = asf[1, end] = asf[end, 1] = asf[end, end] = 0.0

    # Test against exact solution
    sol′ = sol[u(t, x, y)]
    @test asf ≈ sol′[end, :, :] atol = 0.4

    #Plot
    #using Plots
    #heatmap(sol′)
    #savefig("MOL_Linear_Diffusion_2D_Test00.png")
end

@testset "Test 01: Dt(u(t,x,y)) ~ Dx( a(x,y,u) * Dx(u(t,x,y))) + Dy( a(x,y,u) * Dy(u(t,x,y)))" begin

    # Variables, parameters, and derivatives
    @parameters t x y
    @variables u(..)
    Dx = Differential(x)
    Dy = Differential(y)
    Dt = Differential(t)
    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0
    y_min = 0.0
    y_max = 2.0

    # Analytic solution
    analytic_sol_func(t, x, y) = exp(x + y) * cos(x + y + 4t)

    # Equation
    eq = Dt(u(t, x, y)) ~
        Dx(
        (u(t, x, y)^2 / exp(x + y)^2 + sin(x + y + 4t)^2)^0.5 *
            Dx(u(t, x, y))
    ) +
        Dy(
        (u(t, x, y)^2 / exp(x + y)^2 + sin(x + y + 4t)^2)^0.5 *
            Dy(u(t, x, y))
    )

    # Initial and boundary conditions
    bcs = [
        u(t_min, x, y) ~ analytic_sol_func(t_min, x, y),
        u(t, x_min, y) ~ analytic_sol_func(t, x_min, y),
        u(t, x_max, y) ~ analytic_sol_func(t, x_max, y),
        u(t, x, y_min) ~ analytic_sol_func(t, x, y_min),
        u(t, x, y_max) ~ analytic_sol_func(t, x, y_max),
    ]

    # Space and time domains
    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
        y ∈ Interval(y_min, y_max),
    ]

    # Space and time domains
    @named pdesys = PDESystem([eq], bcs, domains, [t, x, y], [u(t, x, y)])

    # Method of lines discretization
    dx = 0.1
    dy = 0.2
    discretization = MOLFiniteDifference([x => dx, y => dy], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    sol = solve(prob)
    r_space_x = sol[x]
    r_space_y = sol[y]
    asf = [analytic_sol_func(t_max, X, Y) for X in r_space_x, Y in r_space_y]
    asf[1, 1] = asf[1, end] = asf[end, 1] = asf[end, end] = 0.0

    m = max(asf...)
    sol′ = sol[u(t, x, y)]

    @test asf / m ≈ sol′[end, :, :] / m atol = 0.4 # TODO: use lower atol when g(x) is improved in MOL_discretize.jl

    #Plot
    #using Plots
    #heatmap(sol′)
    #savefig("MOL_NonLinear_Diffusion_2D_Test01.png")

end

# u(t, x, y) = exp(-t) sin(x) solves ∂ₜu = ∂ₓ((2 + cos x) ∂ₓu) + f with periodic x.
# The array-form half-offset interpolant must use the translated seam coordinate.
@testset "Periodic x Dx((2+cos(x))*Dx(u)) converges at second order" begin
    @parameters t x y
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    U = u(t, x, y)
    f = exp(-t) * (sin(x) + sin(2x))
    exact(t, x, y) = exp(-t) * sin(x)
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 2π), y ∈ Interval(0.0, 1.0)]
    bcs = [
        u(0, x, y) ~ sin(x),
        u(t, 0, y) ~ u(t, 2π, y),
        u(t, x, 0) ~ exp(-t) * sin(x),
        u(t, x, 1) ~ exp(-t) * sin(x),
    ]
    rhs = Dx((2 + cos(x)) * Dx(U))

    function max_error(N)
        @named pdesys = PDESystem([Dt(U) ~ rhs + f], bcs, domains, [t, x, y], [U])
        disc = MOLFiniteDifference([x => 2π / N, y => 1 / N], t)
        sol = solve(SciMLBase.discretize(pdesys, disc); abstol = 1.0e-8, reltol = 1.0e-8)
        @test SciMLBase.successful_retcode(sol)
        xs = sol[x]
        ys = sol[y]
        return maximum(abs.(sol[U][end, :, :] .- [exact(0.2, X, Y) for X in xs, Y in ys]))
    end

    e = [max_error(N) for N in (8, 16, 32)]
    @test e[1] / e[2] > 3
    @test e[2] / e[3] > 3
end

@testset "Periodic x diffusion conserves mass across a coefficient jump" begin
    @parameters t x y
    @variables u(..)
    U = u(t, x, y)
    Dx = Differential(x)
    eq = Differential(t)(U) ~ Dx((1 + x) * Dx(U))
    initial(x, y) = 2 + (1 + y) * sinpi(2x)
    bcs = [
        u(0, x, y) ~ initial(x, y),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ initial(x, 0),
        u(t, x, 1) ~ initial(x, 1),
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem([eq], bcs, domains, [t, x, y], [U])
    dx = 1 / 16
    disc = MOLFiniteDifference([x => dx, y => 1 / 4], t)
    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)

    nodes = get_discrete(pdesys, disc)[U]
    indices = Int[variable_index(prob, node) for node in nodes[2:end, 3]]
    @test dx * sum(du[indices]) ≈ 0.0 atol = 1.0e-12
end
