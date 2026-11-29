using DomainSets: Interval
using LinearAlgebra: I
using MethodOfLines
using ModelingToolkit
using OrdinaryDiffEqLowOrderRK: Euler
using SciMLBase: ODEProblem, solve, successful_retcode
using SymbolicIndexingInterface: variable_index
using Test
include(joinpath(@__DIR__, "..", "shared", "heat_ports.jl"))
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

function ppm_grid_order(pdesys, disc, prob, x, u)
    grid = get_discrete(pdesys, disc)
    indices = [variable_index(prob, node) for node in grid[u]]
    evolved = findall(!isnothing, indices)
    return grid[x][evolved], Int[indices[i] for i in evolved]
end

@testset "Uniform-grid PPM" begin
    @testset "Constant cell averages" begin
        am, ap, _ = MethodOfLines.ppm_interp(1, 2, 3, 4, 5, ones(5), 0.0625)
        @test am ≈ 1
        @test ap ≈ 1
    end

    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    dx = 1 / 16
    dt = dx / 2
    jump = 0.5 + dx / 2
    domains = [t ∈ Interval(0.0, dt), x ∈ Interval(0.0, 1.0)]

    for velocity in (1.0, -1.0)
        @testset "Conservative step with velocity $velocity" begin
            exact(_, t, x) = (1 + sign(velocity * (x - jump - velocity * t))) / 2
            initial = exact(nothing, 0, x)
            left = velocity > 0 ? 0.0 : 1.0
            right = 1.0 - left
            bcs = [u(0, x) ~ initial, u(t, 0) ~ left, u(t, 1) ~ right]
            # The leftward case has a negative coefficient on the time derivative.
            eq = velocity > 0 ? (Dt(u(t, x)) ~ -velocity * Dx(u(t, x))) :
                (-2 * Dt(u(t, x)) ~ 2 * velocity * Dx(u(t, x)))
            @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
            spacing = velocity > 0 ? 17 : dx
            disc = MOLFiniteDifference([x => spacing], t; advection_scheme = PPMScheme(velocity * dt))
            prob = discretize(pdesys, disc; analytic = [u(t, x) => exact])

            rhs = similar(prob.u0)
            prob.f(rhs, prob.u0, prob.p, first(prob.tspan))
            updated = prob.u0 .+ dt .* rhs
            @test minimum(updated) >= -1.0e-12
            @test maximum(updated) <= 1.0 + 1.0e-12
            # Both steps have zero inflow and unit outflow.
            @test dx * sum(updated .- prob.u0) ≈ -dt

            xs, indices = ppm_grid_order(pdesys, disc, prob, x, u(t, x))
            @test length(indices) == length(updated)
            translated = @. clamp(0.5 + velocity * (xs - jump - velocity * dt) / dx, 0.0, 1.0)
            @test updated[indices] ≈ translated
        end
    end

    for velocity in (1.0, -1.0), cells_from_inflow in (2, 3)
        @testset "Pulse $cells_from_inflow cells from inflow at velocity $velocity" begin
            distance = cells_from_inflow * dx
            center = velocity > 0 ? distance : 1 - distance
            exact(t, x) = max(0.0, 1 - abs(x - center - velocity * t) / dx)
            eq = Dt(u(t, x)) ~ -velocity * Dx(u(t, x))
            bcs = [u(0, x) ~ exact(0, x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
            pulse_domains = [t ∈ Interval(0.0, dx), x ∈ Interval(0.0, 1.0)]
            @named pdesys = PDESystem(eq, bcs, pulse_domains, [t, x], [u(t, x)])
            disc = MOLFiniteDifference([x => 17], t; advection_scheme = PPMScheme(dx))
            prob = ode_discretize(pdesys, disc)
            sol = solve(prob, Euler(); dt = dx, adaptive = false, wrap = Val(false))
            @test successful_retcode(sol)
            @test sol.t == [0.0, dx]

            xs, indices = ppm_grid_order(pdesys, disc, prob, x, u(t, x))
            @test length(indices) == 13
            updated = sol.u[end][indices]
            @test maximum(updated) <= 1 + 1.0e-12
            @test dx * sum(updated) <= dx + 1.0e-12
            # At unit Courant, both the parabolic and donor-cell flux sweep one cell.
            @test updated ≈ exact.(dx, xs) atol = 1.0e-12
        end
    end

    @testset "Fixed-step Euler transports a smooth bump" begin
        spacing = 1 / 32
        timestep = spacing / 2
        t_end = 8timestep
        exact(t, x) = max(0.0, 1 - ((x - t - 0.375) / 0.2)^2)^3
        eq = Dt(u(t, x)) ~ -Dx(u(t, x))
        bcs = [u(0, x) ~ exact(0, x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
        bump_domains = [t ∈ Interval(0.0, t_end), x ∈ Interval(0.0, 1.0)]
        @named pdesys = PDESystem(eq, bcs, bump_domains, [t, x], [u(t, x)])
        disc = MOLFiniteDifference([x => spacing], t; advection_scheme = PPMScheme(timestep))
        prob = ode_discretize(pdesys, disc)
        sol = solve(prob, Euler(); dt = timestep, adaptive = false, wrap = Val(false))
        @test successful_retcode(sol)
        @test sol.t == collect(0:timestep:t_end)
        xs, indices = ppm_grid_order(pdesys, disc, prob, x, u(t, x))
        # Check the maximum error over the evolved profile against exact translation.
        @test maximum(abs.(sol.u[end][indices] .- exact.(t_end, xs))) < 0.06
    end

    @testset "Minimum PPM grid for explicit Euler" begin
        eq = Dt(u(t, x)) ~ -Dx(u(t, x))
        bcs = [u(0, x) ~ 1 + x, u(t, 0) ~ 1 - t, u(t, 1) ~ 2 - t]
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
        for count in (6, 7)
            disc = MOLFiniteDifference([x => count], t; advection_scheme = PPMScheme(dt))
            @test_throws "PPMScheme requires at least 8 grid points" symbolic_discretize(pdesys, disc)
        end
        disc = MOLFiniteDifference([x => 8], t; advection_scheme = PPMScheme(dt))
        prob = ode_discretize(pdesys, disc)
        @test prob.f.mass_matrix == I
        _, indices = ppm_grid_order(pdesys, disc, prob, x, u(t, x))
        @test length(indices) == 4
        rhs = similar(prob.u0)
        prob.f(rhs, prob.u0, prob.p, first(prob.tspan))
        # The first evolved cell receives the prescribed nonzero inflow.
        @test rhs[first(indices)] ≈ -2

        short = MOLFiniteDifference([x => 9], t; advection_scheme = PPMScheme(dt), approx_order = 8)
        @test_throws "PPMScheme requires at least 10 grid points" symbolic_discretize(pdesys, short)
        full = MOLFiniteDifference([x => 10], t; advection_scheme = PPMScheme(dt), approx_order = 8)
        @test ode_discretize(pdesys, full).f.mass_matrix == I
    end

    @testset "Unit Courant with rounding" begin
        count = 22
        velocity = 0.7
        spacing = 1 / (count - 1)
        timestep = spacing / velocity
        swept = velocity * timestep
        eq = Dt(u(t, x)) ~ -velocity * Dx(u(t, x))
        bcs = [u(0, x) ~ x, u(t, 0) ~ -velocity * t, u(t, 1) ~ 1 - velocity * t]
        unit_domains = [t ∈ Interval(0.0, timestep), x ∈ Interval(0.0, 1.0)]
        @named pdesys = PDESystem(eq, bcs, unit_domains, [t, x], [u(t, x)])
        @test swept / spacing > 1
        for Cx in (spacing, swept)
            disc = MOLFiniteDifference([x => count], t; advection_scheme = PPMScheme(Cx))
            @test last(symbolic_discretize(pdesys, disc)) == (0.0, timestep)
        end
        excessive = MOLFiniteDifference([x => count], t; advection_scheme = PPMScheme(1.01spacing))
        @test_throws "PPMScheme requires a Courant number" symbolic_discretize(pdesys, excessive)
    end

    @testset "Uniform grid from endpoints" begin
        lo, hi = 0.2, 0.9
        count = 11
        spacing = (hi - lo) / (count - 1)
        step_domains = [t ∈ Interval(0.0, spacing / 2), x ∈ Interval(lo, hi)]
        bcs = [u(0, x) ~ x, u(t, lo) ~ lo - t, u(t, hi) ~ hi - t]
        @named problem = PDESystem(Dt(u(t, x)) ~ -Dx(u(t, x)), bcs, step_domains, [t, x], [u(t, x)])
        for grid_spec in (count, 0.07)
            disc = MOLFiniteDifference([x => grid_spec], t; advection_scheme = PPMScheme(spacing / 2))
            grid = get_discrete(problem, disc)
            @test length(grid[x]) == count
            @test (first(grid[x]), last(grid[x])) == (lo, hi)
            @test step(grid[x]) ≈ spacing

            sys, tspan = symbolic_discretize(problem, disc)
            prob = ODEProblem(mtkcompile(sys), nothing, tspan)
            rhs = similar(prob.u0)
            prob.f(rhs, prob.u0, prob.p, first(prob.tspan))
            mid = variable_index(prob, grid[u(t, x)][6])
            @test rhs[mid] ≈ -1
        end
    end

    @testset "Unsupported PPM configurations" begin
        scheme = PPMScheme(dt)
        bcs = [u(0, x) ~ x, u(t, 0) ~ 0.0, u(t, 1) ~ 1.0]
        @named pdesys = PDESystem(Dt(u(t, x)) ~ -Dx(u(t, x)), bcs, domains, [t, x], [u(t, x)])
        stretched = [0.0, 0.04, 0.12, 0.25, 0.45, 0.65, 0.8, 0.92, 1.0]
        disc = MOLFiniteDifference([x => stretched], t; advection_scheme = scheme)
        @test_throws ArgumentError("PPMScheme does not support explicit grid vectors for x. Supply a uniform spacing or a point count.") symbolic_discretize(pdesys, disc)
        disc = MOLFiniteDifference([x => 0.06], t; advection_scheme = scheme)
        @test_throws "PPMScheme requires uniform spacing that divides the domain" symbolic_discretize(pdesys, disc)

        for Cx in (0.0, 2dx, NaN)
            disc = MOLFiniteDifference([x => dx], t; advection_scheme = PPMScheme(Cx))
            @test_throws ArgumentError symbolic_discretize(pdesys, disc)
        end
        disc = MOLFiniteDifference([x => dx], t; advection_scheme = scheme, grid_align = MethodOfLines.StaggeredGrid(), edge_aligned_var = [u(t, x)])
        @test_throws ArgumentError("PPMScheme does not support staggered grids.") symbolic_discretize(pdesys, disc)
        disc = MOLFiniteDifference([x => dx], t; advection_scheme = scheme, grid_align = edge_align)
        @test_throws "PPMScheme requires a center-aligned grid" symbolic_discretize(pdesys, disc)
        disc = MOLFiniteDifference([x => 5], t; advection_scheme = scheme)
        @test_throws "PPMScheme requires at least 8 grid points" symbolic_discretize(pdesys, disc)

        @parameters speed y
        @named unknown_speed = PDESystem(Dt(u(t, x)) ~ -speed * Dx(u(t, x)), bcs, domains, [t, x], [u(t, x)], [speed])
        disc = MOLFiniteDifference([x => dx], t; advection_scheme = scheme)
        @test_throws "PPMScheme requires a finite, nonzero constant advection velocity" symbolic_discretize(unknown_speed, disc)
        for eq in (Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x)), Dt(u(t, x)) ~ -x * Dx(u(t, x)))
            @named variable_speed = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
            @test_throws "PPMScheme requires a finite, nonzero constant advection velocity" symbolic_discretize(variable_speed, disc)
        end

        for order in (2, 3)
            eq = Dt(u(t, x)) ~ -Dx(u(t, x)) - (Dx^order)(u(t, x))
            @named higher_order = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
            @test_throws "PPMScheme supports only first-order derivatives in the PDE" symbolic_discretize(higher_order, disc)
        end
        @named stationary = PDESystem(Dx(u(x)) ~ 1, [u(0) ~ 0], [x ∈ Interval(0.0, 1.0)], [x], [u(x)])
        steady_disc = MOLFiniteDifference([x => dx]; advection_scheme = scheme)
        @test_throws "PPMScheme requires a time-dependent advection equation" symbolic_discretize(stationary, steady_disc)

        @named periodic = PDESystem(Dt(u(t, x)) ~ -Dx(u(t, x)), [u(0, x) ~ cospi(2x), u(t, 0) ~ u(t, 1)], domains, [t, x], [u(t, x)])
        @test_throws "PPMScheme does not support connected or periodic boundaries" symbolic_discretize(periodic, disc)
        @named port = PointPort(HeatPort; var = u(t, x), at = [x => 0.5], across = :T)
        @named port_system = PDESystem(Dt(u(t, x)) ~ -Dx(u(t, x)), bcs, domains, [t, x], [u(t, x)]; systems = [port])
        @test_throws "PPMScheme does not support PointPorts" symbolic_discretize(port_system, disc)

        @variables w(..)
        wxy = w(t, x, y)
        eq = Dt(wxy) ~ -Dx(wxy) - Differential(y)(wxy)
        spike(z) = max(0.0, 1 - abs(z - 0.5) / dx)
        bcs_2d = [w(0, x, y) ~ spike(x) * spike(y), w(t, 0, y) ~ 0.0, w(t, x, 0) ~ 0.0]
        domains_2d = [t ∈ Interval(0.0, 3 / 64), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
        @named advection_2d = PDESystem(eq, bcs_2d, domains_2d, [t, x, y], [wxy])
        disc = MOLFiniteDifference([x => dx, y => dx], t; advection_scheme = PPMScheme(3 / 64))
        @test_throws "PPMScheme requires exactly one spatial dimension" symbolic_discretize(advection_2d, disc)

        connected_eqs = [Dt(u(t, x)) ~ -Dx(u(t, x)), Dt(w(t, y)) ~ -Differential(y)(w(t, y))]
        connected_bcs = [u(0, x) ~ x, w(0, y) ~ y, u(t, 1) ~ w(t, 1), u(t, 0) ~ -t, w(t, 3) ~ 3 - t]
        connected_domains = [domains; y ∈ Interval(1.0, 3.0)]
        @named connected = PDESystem(connected_eqs, connected_bcs, connected_domains, [t, x, y], [u(t, x), w(t, y)])
        disc = MOLFiniteDifference([x => 9, y => 9], t; advection_scheme = scheme)
        @test_throws "PPMScheme does not support connected or periodic boundaries" discretize(connected, disc)

        eqs = [Dt(u(t, x)) ~ -Dx(u(t, x)), Dt(w(t, x)) ~ Dx(w(t, x))]
        @named system = PDESystem(eqs, [bcs; w(0, x) ~ x; w(t, 1) ~ 1], domains, [t, x], [u(t, x), w(t, x)])
        disc = MOLFiniteDifference([x => dx], t; advection_scheme = scheme)
        @test_throws "PPMScheme requires a single scalar advection equation" symbolic_discretize(system, disc)
    end
end
