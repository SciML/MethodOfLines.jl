using DomainSets: Interval
using MethodOfLines
using ModelingToolkit
using SymbolicIndexingInterface: variable_index
using Test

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

        @parameters speed y
        @named unknown_speed = PDESystem(Dt(u(t, x)) ~ -speed * Dx(u(t, x)), bcs, domains, [t, x], [u(t, x)], [speed])
        disc = MOLFiniteDifference([x => dx], t; advection_scheme = scheme)
        @test_throws "PPMScheme requires a finite, nonzero constant advection velocity" symbolic_discretize(unknown_speed, disc)

        @variables w(..)
        wxy = w(t, x, y)
        eq = Dt(wxy) ~ -Dx(wxy) - Differential(y)(wxy)
        bcs_2d = [w(0, x, y) ~ x + y, w(t, 0, y) ~ y, w(t, x, 0) ~ x]
        domains_2d = [domains; y ∈ Interval(0.0, 1.0)]
        @named stretched_2d = PDESystem(eq, bcs_2d, domains_2d, [t, x, y], [wxy])
        disc = MOLFiniteDifference([x => dx, y => stretched], t; advection_scheme = scheme)
        @test_throws ArgumentError("PPMScheme does not support explicit grid vectors for y. Supply a uniform spacing or a point count.") symbolic_discretize(stretched_2d, disc)
    end
end
