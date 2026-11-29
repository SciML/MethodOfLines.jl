using DomainSets: Interval
using MethodOfLines
using ModelingToolkit
using Test

@testset "Uniform-grid PPM" begin
    @testset "Constant cell averages" begin
        am, ap, _ = MethodOfLines.ppm_interp(1, 2, 3, 4, 5, ones(5), 0.0625)
        @test am ≈ 1
        @test ap ≈ 1
    end

    @testset "Conservative rightward step" begin
        @parameters t x
        @variables u(..)
        dx = 1 / 16
        dt = dx / 2
        jump = 0.5 + dx / 2
        exact(t, x) = (1 + sign(x - jump - t)) / 2
        exact(_, t, x) = exact(t, x)
        eq = Differential(t)(u(t, x)) ~ -Differential(x)(u(t, x))
        bcs = [u(0, x) ~ exact(0, x), u(t, 0) ~ 0.0, u(t, 1) ~ 1.0]
        domains = [t ∈ Interval(0.0, dt), x ∈ Interval(0.0, 1.0)]
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
        disc = MOLFiniteDifference([x => dx], t; advection_scheme = PPMScheme(dt))
        prob = discretize(pdesys, disc; analytic = [u(t, x) => exact])

        rhs = similar(prob.u0)
        prob.f(rhs, prob.u0, prob.p, first(prob.tspan))
        updated = prob.u0 .+ dt .* rhs
        @test minimum(updated) >= -1.0e-12
        @test maximum(updated) <= 1.0 + 1.0e-12
        # Unit speed, zero inflow and unit outflow give a mass loss of dt.
        @test dx * sum(updated .- prob.u0) ≈ -dt
    end
end
