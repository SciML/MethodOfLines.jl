using ModelingToolkit, MethodOfLines, DomainSets, OrdinaryDiffEq, Test
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

# An initial condition that involves parameters stays symbolic in them, so that `remake`
# with new parameter values starts from the initial state those values give.
@testset "Parameters in initial conditions follow remake" begin
    @parameters t x a = 2.0 b = 0.5
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    system(ic, ps) = PDESystem(
        Dt(u(t, x)) ~ Dxx(u(t, x)), [u(0, x) ~ ic, u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        domains, [t, x], [u(t, x)], ps; name = :heat
    )
    pdesys = system(a * sinpi(x) + b * x * (1 - x), [a, b])
    reference = system(-sinpi(x) + 3 * x * (1 - x), [])
    disc = MOLFiniteDifference([x => 0.1], t)
    initial(prob, alg...) = copy(init(prob, alg...).u)
    prob = ode_discretize(pdesys, disc)
    default = initial(prob, Tsit5())
    moved = initial(remake(prob; p = [a => -1.0, b => 3.0]), Tsit5())
    @test !(moved ≈ default)
    @test moved ≈ initial(ode_discretize(reference, disc), Tsit5())
    # the `DAEProblem` of `discretize` still starts from the initial state of the default
    # parameter values after `remake`
    prob = discretize(pdesys, disc)
    default = initial(prob)
    @test default ≈ initial(discretize(system(2 * sinpi(x) + 0.5 * x * (1 - x), []), disc))
    moved = initial(remake(prob; p = [a => -1.0, b => 3.0]))
    @test moved ≈ default
    @test_broken moved ≈ initial(discretize(reference, disc))
end
