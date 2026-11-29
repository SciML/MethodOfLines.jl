using DomainSets: Interval
using MethodOfLines
using ModelingToolkit
using SciMLBase: ODEProblem
using SymbolicIndexingInterface: variable_index
using Test
include(joinpath(@__DIR__, "..", "shared", "heat_ports.jl"))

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

            grid = get_discrete(pdesys, disc)
            indices = [variable_index(prob, node) for node in grid[u(t, x)]]
            evolved = findall(!isnothing, indices)
            @test length(evolved) == length(updated)
            xs = grid[x][evolved]
            translated = @. clamp(0.5 + velocity * (xs - jump - velocity * dt) / dx, 0.0, 1.0)
            @test updated[Int[indices[i] for i in evolved]] ≈ translated
        end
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
        @test_throws "PPMScheme requires at least 6 grid points" symbolic_discretize(pdesys, disc)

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
