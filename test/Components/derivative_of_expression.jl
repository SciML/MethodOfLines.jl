using ModelingToolkit, MethodOfLines, DomainSets, Test, OrdinaryDiffEq
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

@testset "Spatial derivative of an expression containing the unknown" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -Dx(x * u(t, x))
    bcs = [u(0, x) ~ 1.0, u(t, 0) ~ 1.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named sys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    prob = ode_discretize(sys, MOLFiniteDifference([x => 0.05], t))
    sol = solve(prob, Tsit5(); saveat = 0.5)
    @test SciMLBase.successful_retcode(sol)

    i = findfirst(xi -> isapprox(xi, 0.5), sol[x])
    @test sol[u(t, x)][end, i] ≈ exp(-1) atol = 0.02
end
