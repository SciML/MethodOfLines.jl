using MethodOfLines, ModelingToolkit, LinearAlgebra, Test, OrdinaryDiffEq, DomainSets
import SciMLBase

@testset "Test 00: Test simple integration case (0 .. x), no transformation" begin
    # test integrals
    @parameters t, x
    @variables integrand(..) cumuSum(..)
    Dt = Differential(t)
    Dx = Differential(x)
    xmin = 0.0
    xmax = 2.0 * pi

    Ix = Integral(x in DomainSets.ClosedInterval(xmin, x)) # basically cumulative sum from 0 to x

    eqs = [
        cumuSum(t, x) ~ Ix(integrand(t, x))
        integrand(t, x) ~ t * cos(x)
    ]

    bcs = [
        cumuSum(0, x) ~ 0.0,
        integrand(0, x) ~ 0.0,
    ]

    domains = [
        t ∈ Interval(0.0, 1.0),
        x ∈ Interval(xmin, xmax),
    ]

    @named pde_system = PDESystem(
        eqs, bcs, domains, [t, x], [integrand(t, x), cumuSum(t, x)]
    )

    asf(t, x) = t * sin(x)

    disc = MOLFiniteDifference([x => 120], t)

    prob = discretize(pde_system, disc)

    sol = solve(prob)

    xdisc = sol[x]
    tdisc = sol[t]

    cumuSumsol = sol[cumuSum(t, x)]

    exact = [asf(t_, x_) for t_ in tdisc, x_ in xdisc]

    @test cumuSumsol ≈ exact atol = 0.36
end

@testset "Test 00: Test simple integration case (0 .. x), with sys transformation" begin
    # test integrals
    @parameters t, x
    @variables integrand(..) cumuSum(..)
    Dt = Differential(t)
    Dx = Differential(x)
    xmin = 0.0
    xmax = 2.0 * pi

    Ix = Integral(x in DomainSets.ClosedInterval(xmin, x)) # basically cumulative sum from 0 to x

    eqs = [cumuSum(t, x) ~ Ix(t * cos(x))]

    bcs = [cumuSum(0, x) ~ 0.0]

    domains = [
        t ∈ Interval(0.0, 1.0),
        x ∈ Interval(xmin, xmax),
    ]

    @named pde_system = PDESystem(
        eqs, bcs, domains, [t, x], [integrand(t, x), cumuSum(t, x)]
    )

    asf(t, x) = t * sin(x)

    disc = MOLFiniteDifference([x => 120], t)

    @test_broken discretize(pde_system, disc) isa DAEProblem
    # prob = discretize(pde_system, disc)
    # sol = solve(prob, Tsit5())

    # xdisc = sol[x]
    # tdisc = sol[t]

    # cumuSumsol = sol[cumuSum(t, x)]

    # exact = [asf(t_, x_) for t_ in tdisc, x_ in xdisc]

    # @test cumuSumsol ≈ exact atol = 0.36
end

@testset "Lower running integral with an irrational lower endpoint" begin
    @parameters t x
    @variables u(..)
    lower = Integral(x in DomainSets.ClosedInterval(π, x))
    eqs = [Differential(t)(u(t, x)) + lower(u(t, x)) ~ x - π]
    bcs = [u(0, x) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ DomainSets.ClosedInterval{Real}(π, 4.0)]
    @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => 9], t; should_transform = false)

    @test begin
        discrete, _ = symbolic_discretize(system, disc)
        count(eq -> occursin("axis_cumsum", string(eq)), ModelingToolkit.get_eqs(discrete)) == 1
    end
end

@testset "Test 01: Test integration over whole domain, (xmin .. xmax)" begin
    # test integrals
    @parameters t, x
    @variables integrand(..) cumuSum(..)
    Dt = Differential(t)
    Dx = Differential(x)
    xmin = 0.0
    xmax = 2.0 * pi

    Ix = Integral(x in DomainSets.ClosedInterval(xmin, xmax)) # integral over domain

    eqs = [
        cumuSum(t) ~ Ix(integrand(t, x))
        integrand(t, x) ~ t * cos(x)
    ]

    bcs = [
        cumuSum(0) ~ 0.0,
        integrand(0, x) ~ 0.0,
    ]

    domains = [
        t ∈ Interval(0.0, 1.0),
        x ∈ Interval(xmin, xmax),
    ]

    @named pde_system = PDESystem(eqs, bcs, domains, [t, x], [integrand(t, x), cumuSum(t)])

    asf(t) = 0.0

    disc = MOLFiniteDifference([x => 120], t)

    prob = discretize(pde_system, disc)

    sol = solve(prob)

    xdisc = sol[x]
    tdisc = sol[t]

    cumuSumsol = sol[cumuSum(t)]

    exact = [asf(t_) for t_ in tdisc]

    @test cumuSumsol ≈ exact atol = 0.3
end

@testset "Test 02: Test integration with arbitrary limits, (a .. b)" begin
    # test integrals
    @parameters t, x
    @variables integrand(..) cumuSum(..)
    Dt = Differential(t)
    Dx = Differential(x)
    xmin = 0.0
    xmax = 2.0 * pi

    Ix = Integral(x in DomainSets.ClosedInterval(0.5, 3.0)) # integral over interval

    eqs = [
        cumuSum(t) ~ Ix(integrand(t, x))
        integrand(t, x) ~ t * cos(x)
    ]

    bcs = [
        cumuSum(0) ~ 0.0,
        integrand(0, x) ~ 0.0,
    ]

    domains = [
        t ∈ Interval(0.0, 1.0),
        x ∈ Interval(xmin, xmax),
    ]

    @named pde_system = PDESystem(eqs, bcs, domains, [t, x], [integrand(t, x), cumuSum(t)])

    asf(t, x) = t * sin(x)

    disc = MOLFiniteDifference([x => 120], t)

    @test_broken discretize(pde_system, disc) isa DAEProblem
    # prob = discretize(pde_system, disc)
    # sol = solve(prob, Tsit5(), saveat=0.1)

    # xdisc = sol[x]
    # tdisc = sol[t]

    # cumuSumsol = sol[cumuSum(t)]

    # exact = [asf(t_, 3.0) - asf(t_, 0.5) for t_ in tdisc]

    # @test cumuSumsol ≈ exact atol = 0.36
end

@testset "Test 03: Partial integro-differential equation with time derivative, with sys transformation" begin
    # Equation: ∂u/∂t + u(t,x) + ∫₀ˣ u(t,ξ) dξ = x + x²/2 * (1 - exp(-t - τ))   with τ = 0.2 (alternatively τ = 0)
    # On domain: x ∈ [0,2] and t ∈ [0,1]
    # Initial condition: u(0,x) = x * (1 - exp(-τ))
    # Boundary condition: u(t,0) = 0
    # Analytical solution: u(t,x) = x * (1 - exp(-t - τ))

    @parameters t, x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    tmax = 1.0
    xmin = 0.0
    xmax = 2.0

    Ix_0_to_x = Integral(x in DomainSets.ClosedInterval(xmin, x)) # basically cumulative sum from 0 to x

    eqs = [Dt(u(t, x)) + u(t, x) + Ix_0_to_x(u(t, x)) ~ x + x^2 / 2 * (1 - exp(-t - 0.2))]
    bcs = [
        u(0, x) ~ x * (1 - exp(-0.2)),   # Initial condition
        u(t, 0) ~ 0.0,
    ]                   # Boundary condition
    domains = [
        t ∈ Interval(0.0, tmax),
        x ∈ Interval(xmin, xmax),
    ]
    @named pde_system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])

    # Discretize and compute numerical solution
    disc = MOLFiniteDifference([x => 50], t)
    prob = discretize(pde_system, disc)
    sol = solve(prob; saveat = 0.1)
    @test SciMLBase.successful_retcode(sol)
    @test sol[t][end] == tmax

    # Extract numerical solution at grid points
    xdisc = sol[x]
    tdisc = sol[t]
    usol = sol[u(t, x)]

    # Calculate analytical solution at grid points
    analytical_solution(t, x) = x * (1 - exp(-t - 0.2))
    exact = [analytical_solution(t_, x_) for t_ in tdisc, x_ in xdisc]

    # Compare numerical and analytical solutions
    @test usol ≈ exact atol = 0.1

    # # Create animated plot
    # using Plots  # Add this import
    # anim = @animate for (i, t_val) in enumerate(tdisc)
    #     plot(xdisc, usol[i, :],
    #          label="Numerical",
    #          linewidth=2,
    #          xlabel="x",
    #          ylabel="u(t,x)",
    #          title="Solution at t = $(round(t_val, digits=3))",
    #          ylim=(0, maximum(usol)*1.1),
    #          xlim=(xmin, xmax))

    #     plot!(xdisc, exact[i, :],
    #           label="Analytical",
    #           linewidth=2,
    #           linestyle=:dash)

    # end
    # gif(anim, "integro_diff_solution.gif", fps=10) # Save the animation
end

@testset "Test 03b: Mirrored version of: Partial integro-differential equation with time derivative, with sys transformation" begin
    # Original equation: ∂u/∂t + u(t,x) + ∫₀ˣ u(t,ξ) dξ = x + x²/2 * (1 - exp(-t - τ))   with τ = 0
    #   Mirrored version with transformation y = -x, x = -y:
    # Equation:          ∂u/∂t + u(t,y) + ∫_y ^⁰ u(t,ξ) dξ = -y + y²/2 * (1 - exp(-t))
    # On domain:         y ∈ [-2, 0] and t ∈ [0,1]
    # Initial condition: u(0,y) = 0
    # Boundary condition: u(t,0) = 0
    # Analytical solution: u(t,y) = -y * (1 - exp(-t))

    @parameters t, y
    @variables u(..)
    Dt = Differential(t)
    Dy = Differential(y)
    tmax = 1.0
    ymin = -2.0
    ymax = 0.0

    # Integral from y to 0 (note the reversed limits)
    Iy_to_0 = Integral(y in DomainSets.ClosedInterval(y, ymax))

    eqs = [Dt(u(t, y)) + u(t, y) + Iy_to_0(u(t, y)) ~ -y + y^2 / 2 * (1 - exp(-t))]
    bcs = [
        u(0, y) ~ 0.0,   # Initial condition
        u(t, 0) ~ 0.0,
    ]   # Boundary condition (at y = 0, which corresponds to x = 0)
    domains = [
        t ∈ Interval(0.0, tmax),
        y ∈ Interval(ymin, ymax),
    ]
    @named pde_system = PDESystem(eqs, bcs, domains, [t, y], [u(t, y)])

    # Discretize and compute numerical solution
    disc = MOLFiniteDifference([y => 50], t)
    prob = discretize(pde_system, disc)
    sol = solve(prob; saveat = 0.1)
    @test SciMLBase.successful_retcode(sol)
    @test sol[t][end] == tmax

    # Extract numerical solution at grid points
    ydisc = sol[y]
    tdisc = sol[t]
    usol = sol[u(t, y)]

    # Calculate analytical solution at grid points
    # Since u(t,x) = x * (1 - exp(-t)) and y = -x, then u(t,y) = -y * (1 - exp(-t))
    analytical_solution(t, y) = -y * (1 - exp(-t))
    exact = [analytical_solution(t_, y_) for t_ in tdisc, y_ in ydisc]

    # Compare numerical and analytical solutions
    @test usol ≈ exact atol = 0.1

    # # Create animated plot
    # using Plots  # Add this import
    # anim = @animate for (i, t_val) in enumerate(tdisc)
    #     plot(ydisc, usol[i, :],
    #          label="Numerical",
    #          linewidth=2,
    #          xlabel="y",
    #          ylabel="u(t,y)",
    #          title="Solution at t = $(round(t_val, digits=3))",
    #          ylim=(0, maximum(usol)*1.1),
    #          xlim=(ymin, ymax))

    #     plot!(ydisc, exact[i, :],
    #           label="Analytical",
    #           linewidth=2,
    #           linestyle=:dash)
    # end
    # gif(anim, "integro_diff_solution.gif", fps=10) # Save the animation
end

@testset "Test 04: PIDE with spatial derivative and source term - domain [0, 4π]" begin
    # Equation:  ∂u/∂t = ∂u/∂x - u(t,x) - ∫₀ˣ u(t,ξ) dξ + h(x,t)
    #      where h(x,t) = -sin(x)sin(t) + sin(x)cos(t) - cos(x)cos(t) + cos(t)(1 - cos(x))
    # On domain: x ∈ [0,L]=[0,2π] and t ∈ [0,T]=[0,1]
    # Initial condition: u(0,x) = sin(x)
    # Boundary conditions: u(t,0) = 0, u(t,2π) = sin(2π)cos(t) = 0
    # Analytical solution: u(t,x) = sin(x)cos(t)

    @parameters t, x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    tmax = 1.0
    xmin = 0.0
    xmax = 4π

    I0_to_x = Integral(x in DomainSets.ClosedInterval(xmin, x)) # integral from 0 to x

    # Source term h(x,t) that admits the analytical solution
    h(x, t) = -sin(x) * sin(t) + sin(x) * cos(t) - cos(x) * cos(t) + cos(t) * (1 - cos(x))

    # PIDE: ∂u/∂t = ∂u/∂x - u(t,x) - ∫₀ˣ u(t,ξ) dξ + h(x,t)
    eqs = [Dt(u(t, x)) ~ Dx(u(t, x)) - u(t, x) - I0_to_x(u(t, x)) + h(x, t)]
    bcs = [
        u(0, x) ~ sin(x),              # Initial condition
        u(t, 0) ~ 0.0,                 # Boundary condition at x = 0
        u(t, xmax) ~ sin(xmax) * cos(t),  # Boundary condition at x = 4π (sin(4π) = 0)
    ]
    domains = [
        t ∈ Interval(0.0, tmax),
        x ∈ Interval(xmin, xmax),
    ]
    @named pde_system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])

    # Discretize and compute numerical solution
    disc = MOLFiniteDifference([x => 200], t)
    prob = discretize(pde_system, disc)
    sol = solve(prob; saveat = 0.1)
    @test SciMLBase.successful_retcode(sol)
    @test sol[t][end] == tmax

    # Extract numerical solution at grid points
    xdisc = sol[x]
    tdisc = sol[t]
    usol = sol[u(t, x)]

    # Calculate analytical solution at grid points
    analytical_solution(t, x) = sin(x) * cos(t)
    exact = [analytical_solution(t_, x_) for t_ in tdisc, x_ in xdisc]

    # Compare numerical and analytical solutions
    @test usol ≈ exact atol = 0.36

    # # Create animated plot
    # using Plots  # Add this import
    # anim = @animate for (i, t_val) in enumerate(tdisc)
    #     plot(xdisc, usol[i, :],
    #          label="Numerical",
    #          linewidth=2,
    #          xlabel="x",
    #          ylabel="u(t,x)",
    #          title="PIDE Solution [0,4π] at t = $(round(t_val, digits=3))",
    #          ylim=(-1.1, 1.1),
    #          xlim=(xmin, xmax))

    #     plot!(xdisc, exact[i, :],
    #           label="Analytical",
    #           linewidth=2,
    #           linestyle=:dash)

    # end
    # gif(anim, "pide_solution_4pi.gif", fps=10) # Save the animation
end


@testset "Test 04b: PIDE with spatial derivative and source term - mirrored domain [-4π, 0]" begin
    # Mirrored version with transformation y = -x, so x = -y
    # Original equation:    ∂u/∂t =  ∂u/∂x - u(t,x) - ∫₀ˣ u(t,ξ) dξ + h(x,t)
    # Transformed equation: ∂u/∂t = -∂u/∂y - u(t,y) - ∫ₓ⁰ u(t,η) dη + h(-y,t)
    # where h(-y,t) = -sin(-y)sin(t) + sin(-y)cos(t) - cos(-y)cos(t) + cos(t)(1 - cos(-y))
    #               = sin(y)sin(t) - sin(y)cos(t) - cos(y)cos(t) + cos(t)(1 - cos(y))
    # On domain: y ∈ [-4π, 0] and t ∈ [0,1]
    # Initial condition: u(0,y) = sin(-y) = -sin(y)
    # Boundary conditions: u(t,0) = 0, u(t,-4π) = sin(-(-4π))cos(t) = sin(4π)cos(t) = 0
    # Analytical solution: u(t,y) = sin(-y)cos(t) = -sin(y)cos(t)

    @parameters t, y
    @variables u(..)
    Dt = Differential(t)
    Dy = Differential(y)
    tmax = 1.0
    ymin = -4π
    ymax = 0.0

    # Integral from y to 0 (note the reversed limits)
    Iy_to_0 = Integral(y in DomainSets.ClosedInterval(y, ymax))

    # Source term h(-y,t) transformed for y coordinate
    h_transformed(y, t) = sin(y) * sin(t) - sin(y) * cos(t) - cos(y) * cos(t) + cos(t) * (1 - cos(y))

    # PIDE: ∂u/∂t = -∂u/∂y - u(t,y) - ∫ʸ⁰ u(t,η) dη + h(-y,t)
    eqs = [Dt(u(t, y)) ~ -Dy(u(t, y)) - u(t, y) - Iy_to_0(u(t, y)) + h_transformed(y, t)]
    bcs = [
        u(0, y) ~ -sin(y),             # Initial condition: u(0,y) = sin(-y) = -sin(y)
        u(t, 0) ~ 0.0,                 # Boundary condition at y = 0
        u(t, ymin) ~ -sin(ymin) * cos(t), # Boundary condition at y = -4π (sin(-4π) = 0)
    ]
    domains = [
        t ∈ Interval(0.0, tmax),
        y ∈ Interval(ymin, ymax),
    ]
    @named pde_system = PDESystem(eqs, bcs, domains, [t, y], [u(t, y)])

    # Discretize and compute numerical solution
    disc = MOLFiniteDifference([y => 200], t)
    prob = discretize(pde_system, disc)
    sol = solve(prob; saveat = 0.1)
    @test SciMLBase.successful_retcode(sol)
    @test sol[t][end] == tmax

    # Extract numerical solution at grid points
    ydisc = sol[y]
    tdisc = sol[t]
    usol = sol[u(t, y)]

    # Calculate analytical solution at grid points
    # Analytical solution: u(t,y) = sin(-y)cos(t) = -sin(y)cos(t)
    analytical_solution(t, y) = -sin(y) * cos(t)
    exact = [analytical_solution(t_, y_) for t_ in tdisc, y_ in ydisc]

    # Compare numerical and analytical solutions
    @test usol ≈ exact atol = 0.36

    # # Create animated plot
    # using Plots  # Add this import
    # anim = @animate for (i, t_val) in enumerate(tdisc)
    #     plot(ydisc, usol[i, :],
    #          label="Numerical",
    #          linewidth=2,
    #          xlabel="y",
    #          ylabel="u(t,y)",
    #          title="PIDE Solution [-4π,0] at t = $(round(t_val, digits=3))",
    #          ylim=(-1.1, 1.1),
    #          xlim=(ymin, ymax))

    #     plot!(ydisc, exact[i, :],
    #           label="Analytical",
    #           linewidth=2,
    #           linestyle=:dash)

    # end
    # gif(anim, "pide_solution_mirrored_4pi.gif", fps=10) # Save the animation
end

@testset "Upper-bound integrals on $alignment grids" for (alignment, grid, grid_align) in (
        ("nonuniform", [0.0, 0.06, 0.17, 0.23, 0.39, 0.54, 0.75, 0.91, 1.0], center_align),
        ("edge-aligned", 0.25, edge_align),
    )
    @testset "Integrate $integrand" for (integrand, intercept, slope) in (
            ("1", 1.0, 0.0), ("x", 0.0, 1.0), ("1 + 2x", 1.0, 2.0),
        )
        @parameters t x
        @variables u(..)
        Dt = Differential(t)
        Dxx = Differential(x)^2
        integrate = Integral(x in DomainSets.ClosedInterval(x, 1.0))
        profile(x) = intercept + slope * x
        exact_integral = intercept * (1 - x) + slope * (1 - x^2) / 2

        eqs = [Dt(u(t, x)) ~ Dxx(u(t, x)) + integrate(u(t, x)) - exact_integral]
        bcs = [u(0, x) ~ profile(x), u(t, 0) ~ profile(0), u(t, 1) ~ profile(1)]
        domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
        @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
        disc = MOLFiniteDifference([x => grid], t; grid_align)
        sol = solve(discretize(system, disc); abstol = 1.0e-10, reltol = 1.0e-10)

        @test sol[t][end] == 0.1
        @test maximum(abs, sol[u(t, x)][end, :] .- profile.(sol[x])) < 1.0e-8
    end
end

@testset "Nonuniform PDE without an integral" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    eqs = [Dt(u(t, x)) ~ 0]
    bcs = [u(0, x) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => [0.0, 0.1, 0.25, 0.3, 0.55, 0.8, 0.94, 1.0]], t)
    sol = solve(discretize(system, disc))

    @test sol[t][end] == 0.1
    @test all(==(1.0), sol[u(t, x)])
end

@testset "PDE coupled to a time-only variable" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eqs = [Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t), Dt(v(t)) ~ -v(t)]
    bcs = [u(0, x) ~ 0.0, v(0) ~ 1.0, u(t, 0) ~ 1 - exp(-t), u(t, 1) ~ 1 - exp(-t)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t)])
    disc = MOLFiniteDifference([x => 0.25], t)
    sol = solve(discretize(system, disc); abstol = 1.0e-10, reltol = 1.0e-10)

    @test sol[t][end] == 0.1
    @test maximum(abs, sol[u(t, x)][end, :] .- (1 - exp(-0.1))) < 1.0e-8
    @test sol[v(t)][end] ≈ exp(-0.1) atol = 1.0e-8
end

@testset "Upper-bound integral without spatial boundary conditions" begin
    @parameters t x
    @variables u(..)
    tmax = 0.1
    integrate = Integral(x in DomainSets.ClosedInterval(x, 1.0))
    eqs = [Differential(t)(u(t, x)) + integrate(u(t, x)) ~ 1 - x]
    bcs = [u(0, x) ~ 1.0]
    domains = [t ∈ Interval(0.0, tmax), x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])

    @testset "Edge-aligned grid" begin
        disc = MOLFiniteDifference([x => 0.25], t; grid_align = edge_align)
        sol = solve(discretize(system, disc); abstol = 1.0e-10, reltol = 1.0e-10)

        @test SciMLBase.successful_retcode(sol)
        @test sol[t][end] == tmax
        @test sol[x][end] == 1.125
        @test maximum(abs, sol[u(t, x)][end, :] .- 1) < 1.0e-10
    end

    @testset "Staggered grid" begin
        disc = MOLFiniteDifference(
            [x => 0.25], t; grid_align = MethodOfLines.StaggeredGrid(),
            edge_aligned_var = [],
        )
        @test_throws ArgumentError("Upper-bound running integrals are not supported on StaggeredGrid.") discretize(system, disc)
    end
end

@testset "Unsupported upper-bound integrals" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]

    @testset "Upper interval form" for should_transform in (true, false)
        for interval in (
                DomainSets.OpenInterval(x, 1.0),
                DomainSets.Interval{:open, :closed}(x, 1.0),
                DomainSets.Interval{:closed, :open}(x, 1.0),
                DomainSets.ClosedInterval(x, 0.75),
                DomainSets.ClosedInterval(x + 0.1, 1.0),
                DomainSets.ClosedInterval(x, x + 0.1),
            )
            integrate = Integral(x in interval)
            @named system = PDESystem(
                [Dt(u(t, x)) + integrate(u(t, x)) ~ 1 - x],
                [u(0, x) ~ 1.0], domains, [t, x], [u(t, x)]
            )
            disc = MOLFiniteDifference([x => 0.25], t; should_transform)
            @test_throws ArgumentError("Upper-bound running integrals require ClosedInterval(x, xmax) with x the spatial integration variable and xmax its physical upper boundary.") discretize(system, disc)
        end
    end

    integrate = Integral(x in DomainSets.ClosedInterval(x, 1.0))
    domains_2d = [domains; y ∈ Interval(0.0, 1.0)]
    bcs = [u(0, x, y) ~ x, u(t, x, 0) ~ x + integrate(u(t, x, y))]
    @named boundary_system = PDESystem(
        [Dt(u(t, x, y)) ~ (Differential(y)^2)(u(t, x, y))],
        bcs, domains_2d, [t, x, y], [u(t, x, y)]
    )
    @testset "Boundary condition on $grid_align" for grid_align in (
            center_align, edge_align, MethodOfLines.StaggeredGrid(),
        )
        disc = MOLFiniteDifference([x => 0.25, y => 0.25], t; grid_align, edge_aligned_var = [])
        @test_throws ArgumentError("Upper-bound running integrals are not supported in boundary conditions.") symbolic_discretize(boundary_system, disc)
    end

    @named multidimensional_system = PDESystem(
        [Dt(u(t, x, y)) + integrate(u(t, x, y)) ~ 1 - x],
        [u(0, x, y) ~ 1.0], domains_2d, [t, x, y], [u(t, x, y)]
    )
    disc = MOLFiniteDifference([x => 0.25, y => 0.25], t)
    @test_throws ArgumentError("Upper-bound running integrals require a one-dimensional time-dependent PDE.") symbolic_discretize(multidimensional_system, disc)

    @named stationary_system = PDESystem(
        [u(x) + integrate(u(x)) ~ 2 - x],
        [], [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    @test_throws ArgumentError("Upper-bound running integrals require a one-dimensional time-dependent PDE.") symbolic_discretize(stationary_system, MOLFiniteDifference([x => 0.25]))
end

@testset "Upper-bound integrals reject unsupported endpoints and integrands" begin
    @parameters t x
    @variables u(..) v(..) f(..)
    Dt = Differential(t)
    upper = Integral(x in DomainSets.ClosedInterval(x, 1.0))
    bad_lower_limit = Integral(x in DomainSets.ClosedInterval(f(x), 1.0))
    bad_upper_limit = Integral(x in DomainSets.ClosedInterval(x, f(x)))
    form_error = ArgumentError("Upper-bound running integrals require ClosedInterval(x, xmax) with x the spatial integration variable and xmax its physical upper boundary.")
    field_error = ArgumentError("Upper-bound running integrals require a single dependent field called with all independent variables in their declared order, such as u(t, x).")
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    bcs = [u(0, x) ~ 1.0, v(0) ~ 1.0]
    @testset "$label (should_transform = $should_transform)" for (label, term, expected) in (
                ("time-only field", upper(v(t)), field_error),
                ("function in lower endpoint", bad_lower_limit(u(t, x)), form_error),
                ("time-literal field", upper(u(0, x)), field_error),
                ("compound integrand", upper(2 * u(t, x)), field_error),
                ("function in upper endpoint", bad_upper_limit(u(t, x)), form_error),
            ), should_transform in (true, false)
        eqs = [Dt(u(t, x)) + term ~ 1 - x, Dt(v(t)) ~ -v(t)]
        @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t)])
        disc = MOLFiniteDifference([x => 0.25], t; should_transform)
        @test_throws expected discretize(system, disc)
    end
end

@testset "Spatial derivatives containing an upper running integral" begin
    @parameters t x
    @variables u(..)
    upper = Integral(x in DomainSets.ClosedInterval(x, 1.0))(u(t, x))
    bcs = [u(0, x) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]

    @testset "$label with should_transform=$should_transform" for (label, operand) in (
                ("Direct derivative", upper),
                ("Derivative of a product", u(t, x) * upper),
            ), should_transform in (true, false)
        eqs = [Differential(t)(u(t, x)) ~ Differential(x)(operand)]
        @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
        disc = MOLFiniteDifference([x => 9], t; should_transform)
        @test_throws ArgumentError("Spatial derivatives of expressions containing an upper-bound running integral are not supported. Define the integral in a separate equation for an auxiliary field and differentiate that field.") discretize(system, disc)
    end
end

@testset "Upper-bound integral follows the declared independent-variable order" begin
    @parameters t x
    @variables u(..)
    tmax = 0.1
    upper = Integral(x in DomainSets.ClosedInterval(x, 1.0))
    eqs = [Differential(t)(u(x, t)) + upper(u(x, t)) ~ 1 - x]
    bcs = [u(x, 0) ~ 1.0]
    domains = [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, tmax)]
    @named system = PDESystem(eqs, bcs, domains, [x, t], [u(x, t)])
    disc = MOLFiniteDifference([x => 0.25], t; should_transform = false)
    sol = solve(discretize(system, disc))
    @test SciMLBase.successful_retcode(sol)
    @test sol[t][end] == tmax
    @test maximum(abs, sol[u(x, t)] .- 1) < 1.0e-10
end

@testset "Upper-bound integrals require a spatial equation" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    upper = Integral(x in DomainSets.ClosedInterval(x, 1.0))
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(
        [Dt(u(t, x)) ~ 0.0, Dt(v(t)) ~ upper(u(t, x))],
        [u(0, x) ~ 1.0, v(0) ~ 1.0], domains, [t, x], [u(t, x), v(t)]
    )
    for should_transform in (true, false)
        disc = MOLFiniteDifference([x => 0.25], t; should_transform)
        @test_throws ArgumentError("Upper-bound running integrals require an equation with a spatial axis.") discretize(system, disc)
    end
end

@testset "Upper-bound integrals in initial-condition metadata" begin
    @parameters t x
    @variables u(..)
    upper = Integral(x in DomainSets.ClosedInterval(x, 1.0))
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(
        [Differential(t)(u(t, x)) ~ 0.0], [u(0, x) ~ 1.0],
        domains, [t, x], [u(t, x)]; initial_conditions = Dict(u(t, x) => upper(u(t, x)))
    )
    for should_transform in (true, false)
        disc = MOLFiniteDifference([x => 0.25], t; should_transform)
        @test_throws ArgumentError("Upper-bound running integrals are not supported in initial conditions.") discretize(system, disc)
    end
end

@testset "Upper integral with physical endpoint $xmax" for (xmin, xmax) in ((0.0, π), (0, 1 // 3))
    @parameters t x
    @variables u(..)
    tmax = 0.1
    upper = Integral(x in DomainSets.ClosedInterval(x, xmax))
    eqs = [Differential(t)(u(t, x)) + upper(u(t, x)) ~ Float64(xmax) - x]
    bcs = [u(0, x) ~ 1.0]
    domains = [t ∈ Interval(0.0, tmax), x ∈ Interval(xmin, xmax)]
    @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => 9], t)

    @test begin
        sol = solve(discretize(system, disc))
        SciMLBase.successful_retcode(sol) && sol[t][end] == tmax &&
            maximum(abs, sol[u(t, x)] .- 1) < 1.0e-10
    end
end

@testset "Upper integral with a different numeric endpoint $limit" for limit in (0.5, 1 // 2, nextfloat(1.0))
    @parameters t x
    @variables u(..)
    upper = Integral(x in DomainSets.ClosedInterval(x, limit))
    eqs = [Differential(t)(u(t, x)) + upper(u(t, x)) ~ 1 - x]
    bcs = [u(0, x) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => 9], t)
    @test_throws ArgumentError("Upper-bound running integrals require ClosedInterval(x, xmax) with x the spatial integration variable and xmax its physical upper boundary.") discretize(system, disc)
end

@testset "Upper integral on either side of a Pair condition" begin
    @parameters t x
    @variables u(..)
    upper = Integral(x in DomainSets.ClosedInterval(x, 1.0))
    integral = upper(u(0, x))
    eqs = [Differential(t)(u(t, x)) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    disc = MOLFiniteDifference([x => 9], t)

    for bc in (u(0, x) => integral, integral => u(0, x))
        @named system = PDESystem(eqs, [bc], domains, [t, x], [u(t, x)])
        @test_throws ArgumentError("Upper-bound running integrals are not supported in boundary conditions.") discretize(system, disc)
    end
end

@testset "Edge-aligned upper integral with $cells cells" for (cells, xmax) in ((28, 0.1), (9, 0.12))
    @testset "Profile $label" for (label, intercept, slope) in (("1", 1.0, 0.0), ("x", 0.0, 1.0))
        @parameters t x
        @variables u(..)
        tmax = 0.01
        upper = Integral(x in DomainSets.ClosedInterval(x, xmax))
        profile(x) = intercept + slope * x
        integral = intercept * (xmax - x) + slope * (xmax^2 - x^2) / 2
        eqs = [Differential(t)(u(t, x)) + upper(u(t, x)) ~ integral]
        bcs = [u(0, x) ~ profile(x)]
        domains = [t ∈ Interval(0.0, tmax), x ∈ Interval(0.0, xmax)]
        @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
        disc = MOLFiniteDifference([x => cells], t; grid_align = edge_align)

        @test begin
            sol = solve(discretize(system, disc); abstol = 1.0e-12, reltol = 1.0e-12)
            SciMLBase.successful_retcode(sol) && sol[t][end] == tmax &&
                maximum(abs, sol[u(t, x)][end, :] .- profile.(sol[x])) < 1.0e-9
        end
    end
end

@testset "Upper integral rejects a mixed-precision near miss $limit" for limit in (1 + 1 // 10^18, big"1.000000000000000000000001")
    @parameters t x
    @variables u(..)
    upper = Integral(x in DomainSets.ClosedInterval(x, limit))
    eqs = [Differential(t)(u(t, x)) + upper(u(t, x)) ~ 1 - x]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(eqs, [u(0, x) ~ 1.0], domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => 9], t)
    @test_throws ArgumentError("Upper-bound running integrals require ClosedInterval(x, xmax) with x the spatial integration variable and xmax its physical upper boundary.") discretize(system, disc)
end

@testset "Upper integral rejects an initial-time or boundary reference" begin
    @parameters t x
    @variables u(..)
    xmax = 0.1
    upper = Integral(x in DomainSets.ClosedInterval(x, xmax))
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, xmax)]
    bcs = [u(0, x) ~ 1.0]
    for (reference, grid_align) in ((u(0.0, x), center_align), (u(t, xmax), edge_align))
        eqs = [Differential(t)(u(t, x)) + upper(u(t, x)) + reference ~ xmax - x + 1]
        @named system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x)])
        disc = MOLFiniteDifference([x => 28], t; grid_align)
        @test_throws ArgumentError("Upper-bound running integrals do not support initial-time or fixed-coordinate dependent variable references in the same equation.") discretize(system, disc)
    end
end
