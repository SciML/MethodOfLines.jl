# 1D Non-Linear Diffusion tests
# See doi:10.1016/j.camwa.2006.12.077

# TODO: Add more complex tests.

# Packages and inclusions
using ModelingToolkit, MethodOfLines, LinearAlgebra, Test, OrdinaryDiffEq, DomainSets
using SciMLBase
using ModelingToolkit: Differential
using SymbolicIndexingInterface: variable_index
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))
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

    # Method of lines discretization
    dx = 0.01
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
#     t_min= 0.
#     t_max = 2.
#     x_min = 0.
#     x_max = 2.
#     c = 1.0
#     a = 1.0

#     # Analytic solution
#     analytic_sol_func(t,x) = 2.0 * (c + t) / (a + x)^2

#     # Equation
#     eq = Dt(u(t,x)) ~ Dx(u(t,x) * Dx(u(t,x)))

#     # Initial and boundary conditions
#     bcs = [u(t_min,x) ~ analytic_sol_func(t_min,x),
#            u(t,x_min) ~ analytic_sol_func(t,x_min),
#            u(t,x_max) ~ analytic_sol_func(t,x_max)]

#     # Space and time domains
#     domains = [t ∈ Interval(t_min,t_max),
#                x ∈ Interval(x_min,x_max)]

#     # PDE system
#     @named pdesys = PDESystem([eq],bcs,domains,[t,x],[u(t,x)])

#     # Method of lines discretization
#     dx = 0.01
#     discretization = MOLFiniteDifference([x=>dx],t)
#     prob = SciMLBase.discretize(pdesys,discretization)

#     # Solution of the ODE system
#     using OrdinaryDiffEq
#     sol = solve(prob,Rosenbrock32())

#     # Test against exact solution
#     r_space = sol[x]
#     asf = [analytic_sol_func(sol[t][end],x) for x in r_space]

#     sol′ = sol[u(t, x)][end, :]
#     @test asf ≈ sol′ atol=0.1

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
    dx = 0.01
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
    dx = 0.01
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
#     t_min= 0.
#     t_max = 2.
#     x_min = 0.
#     x_max = 2.
#     c = 50.0
#     h = 0.50

#     # Analytic solution
#     analytic_sol_func(t,x) = 0.5 * (x + h) / sqrt(c - t)

#     # Equation
#     eq = Dt(u(t,x)) ~ Dx(u(t,x)^3 * Dx(u(t,x)))

#     # Initial and boundary conditions
#     bcs = [u(t_min,x) ~ analytic_sol_func(t_min,x),
#            u(t,x_min) ~ analytic_sol_func(t,x_min),
#            u(t,x_max) ~ analytic_sol_func(t,x_max)]

#     # Space and time domains
#     domains = [t ∈ Interval(t_min,t_max),
#                x ∈ Interval(x_min,x_max)]

#     # PDE system
#     @named pdesys = PDESystem([eq],bcs,domains,[t,x],[u(t,x)])

#     # Method of lines discretization
#     dx = 0.01
#     discretization = MOLFiniteDifference([x=>dx],t)
#     prob = SciMLBase.discretize(pdesys,discretization)

#     # Solution of the ODE system
#     using OrdinaryDiffEq
#     sol = solve(prob,Rosenbrock32())

#     # Test against exact solution
#     r_space = x_min:dx:x_max
#     asf = [analytic_sol_func(t_max,x) for x in r_space]
#     Nx = floor(Int64, (x_max - x_min) / dx) + 1
#     @variables u(t)[1:Nx]
#     sol′ = [sol[u[i]][end] for i in 1:Nx]
#     @test asf ≈ sol′ atol=0.01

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
    x_max = 2.0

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
    dx = 0.01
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
    x_max = 2.0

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
    dx = 0.01
    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)
    @test SciMLBase.successful_retcode(sol)

    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], xd) for xd in x_disc]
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
    dx = 0.01
    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)
    @test_broken SciMLBase.successful_retcode(sol)
    return # don't run the rest of the test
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
    dx = 0.01
    discretization = MOLFiniteDifference([x => dx], t)
    prob = SciMLBase.discretize(pdesys, discretization)

    # Solution of the ODE system
    using OrdinaryDiffEq
    sol = solve(prob)
    @test_broken SciMLBase.successful_retcode(sol)
    return #don't run later tests
    # Test against exact solution
    x_disc = sol[x]
    t_disc = sol[t]
    asf = [analytic_sol_func(t_disc[end], x) for x in x_disc]
    sol′ = sol[u(t, x)]

    m = max(asf..., sol′[end, :]...)
    @test_broken asf / m ≈ sol′[end, :] / m atol = 0.16 # the difference occurs when tan(x) goes to infinite

    # Plots
    #using Plots
    #plot(r_space, asf, seriestype = :scatter,label="Analytic solution")
    #plot!(r_space, sol′, label="Numeric solution")
    #savefig("MOL_NonLinear_Diffusion_1D_Test03.png")
end

# u(t, x) = exp(-t) sin(x) solves ∂ₜu = ∂ₓ((2 + cos x) ∂ₓu) + f on [0, 2π].
# Periodic wrapping must evaluate c at the half-point h/2 across the seam, not at
# the midpoint of the untranslated endpoint coordinates.
@testset "Periodic Dx((2+cos(x))*Dx(u)) converges at second order" begin
    @parameters t x
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    U = u(t, x)
    f = exp(-t) * (sin(x) + sin(2x))
    exact(t, x) = exp(-t) * sin(x)
    domains = [t ∈ Interval(0.0, 0.5), x ∈ Interval(0.0, 2π)]
    rhs = Dx((2 + cos(x)) * Dx(U))

    function max_error(bcs, N)
        @named pdesys = PDESystem([Dt(U) ~ rhs + f], bcs, domains, [t, x], [U])
        disc = MOLFiniteDifference([x => 2π / N], t)
        prob = SciMLBase.discretize(pdesys, disc)
        sol = solve(prob; abstol = 1.0e-10, reltol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)
        return maximum(abs.(sol[U][end, :] .- exact.(0.5, sol[x])))
    end

    periodic_bcs = [u(0, x) ~ sin(x), u(t, 0) ~ u(t, 2π)]
    dirichlet_bcs = [u(0, x) ~ sin(x), u(t, 0) ~ 0.0, u(t, 2π) ~ 0.0]

    e_per = [max_error(periodic_bcs, N) for N in (16, 32, 64)]
    e_dir = [max_error(dirichlet_bcs, N) for N in (16, 32)]

    # Second-order: the error drops by about 4 when h is halved. First-order seam
    # coefficients only drop by about 2, and the seam residual grows like 1/h.
    @test e_per[1] / e_per[2] > 3
    @test e_per[2] / e_per[3] > 3
    @test e_dir[1] / e_dir[2] > 3
end

@testset "Periodic nonlinear diffusion conserves mass across a coefficient jump" begin
    @parameters t x
    @variables u(..)
    U = u(t, x)
    Dx = Differential(x)
    eq = Differential(t)(U) ~ Dx((1 + x) * Dx(U))
    bcs = [u(0, x) ~ 2 + sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [U])
    dx = 1 / 16
    disc = MOLFiniteDifference([x => dx], t)
    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)

    nodes = get_discrete(pdesys, disc)[U]
    indices = Int[variable_index(prob, node) for node in nodes[2:end]]
    @test dx * sum(du[indices]) ≈ 0.0 atol = 1.0e-12
end
