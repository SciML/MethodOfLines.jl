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
    # without `build_initializeprob = true` the `DAEProblem` of `discretize` keeps the initial
    # state of the default parameter values after `remake`
    prob = discretize(pdesys, disc)
    default = initial(prob)
    @test default ≈ initial(discretize(system(2 * sinpi(x) + 0.5 * x * (1 - x), []), disc))
    @test initial(remake(prob; p = [a => -1.0, b => 3.0])) ≈ default
end

# `D` and `c` get their value in the list, `a` has it from its declaration.
@testset "Parameters with and without a value in one list" begin
    @parameters t x D a = 2.0 c[1:2]
    @variables u(..)
    eq = Differential(t)(u(t, x)) ~ D * (Differential(x)^2)(u(t, x)) + a * c[1] * u(t, x) + c[2]
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @testset "$ps" for ps in ([D => 0.1, a, c => [3.0, 4.0]], [a, c => [3.0, 4.0], D => 0.1])
        pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)], ps; name = :heat)
        prob = discretize(pdesys, MOLFiniteDifference([x => 0.25], t))
        @test prob.ps[D] == 0.1
        @test prob.ps[a] == 2.0
        @test prob.ps[c] == [3.0, 4.0]
    end
end
