using MethodOfLines, ModelingToolkit, LinearAlgebra, Test, OrdinaryDiffEq, DomainSets
import NonlinearSolve
using Symbolics: Symbolics, @register_symbolic
using SymbolicUtils: SymbolicUtils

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

# A stationary system takes the pointwise running sum, which must be the trapezoid rule.
@testset "Test 03: Stationary running integral equals the cumulative trapezoid rule" begin
    @parameters x
    @variables integrand(..) cumuSum(..)
    xmax = 2.0 * pi
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, x))

    eqs = [cumuSum(x) ~ Ix(integrand(x)), integrand(x) ~ cos(x)]
    bcs = [cumuSum(0.0) ~ 0.0, integrand(0.0) ~ 1.0]
    domains = [x ∈ Interval(0.0, xmax)]
    @named pde_system = PDESystem(eqs, bcs, domains, [x], [integrand(x), cumuSum(x)])

    @testset "$name grid" for (name, dx) in (
            ("uniform", xmax / 32), ("nonuniform", xmax .* range(0, 1, 33) .^ 1.7),
        )
        prob = discretize(pde_system, MOLFiniteDifference([x => dx], nothing))
        sol = NonlinearSolve.solve(prob, NonlinearSolve.NewtonRaphson(); abstol = 1.0e-12)
        xs = sol[x]
        u = cos.(xs)
        trapezoid = cumsum([0.0; diff(xs) .* (u[1:(end - 1)] .+ u[2:end]) ./ 2])

        @test sol[cumuSum(x)] ≈ trapezoid atol = 1.0e-10
    end
end

@testset "Test 04: Pointwise running integral on integer grids" begin
    @parameters x
    @variables u(..)
    @named pde_system = PDESystem(
        [u(x) ~ 0], [u(0) ~ 0], [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    disc = MOLFiniteDifference([x => 0.25], nothing)
    s = MethodOfLines.construct_discrete_space(
        MethodOfLines.VariableMap(pde_system, disc), disc
    )
    v = only(keys(s.discvars))
    # integral up to the last sample, over the gaps of `grid`
    function integral(grid, samples)
        ufunc(u, I, x) = [Num(samples[i[1]]) for i in I]
        II = CartesianIndex(length(samples))
        return Symbolics.value(
            MethodOfLines._euler_integral(II, s, (1, x), v, ufunc, diff(grid))
        )
    end

    # adjacent gaps of 90 sum past `typemax(Int8)`
    @test integral(Int8[-120, -100, -10, 80], [1, 1, 1, 1]) == 200
    # the weights 2^53 and 2^53 + 1 are the same `Float64`
    @test integral(BigInt[0, big(2)^54, big(2)^54 + 2], [1, -1, 0]) == -1
    # the long interval's terms cancel only if each interval is weighted on its own
    @test integral([-2.0, 0.0, 2.0^54], [0.0, 1.0, -1.0]) == 1.0
end

struct IntegralProfile
    c::Float64
end
(p::IntegralProfile)(t) = p.c * (1 + t)
integral_profile(c) = IntegralProfile(c)
@register_symbolic integral_profile(c)::SymbolicUtils.FnType{Tuple{Real}, Real, Nothing}

@testset "Test 05: Whole domain integral inside a symbolic call operation" begin
    @parameters t x
    @variables u(..) w(..)
    Dt = Differential(t)
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, 1.0))
    eqs = [u(t, x) ~ 2x, Dt(w(t, x)) ~ integral_profile(Ix(u(t, x)))(t)]
    bcs = [w(0, x) ~ 0.0, u(t, 0.0) ~ 0.0, u(t, 1.0) ~ 2.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pde_system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), w(t, x)])

    prob = discretize(pde_system, MOLFiniteDifference([x => 0.1], t))
    sol = solve(prob; abstol = 1.0e-10, reltol = 1.0e-10)

    @test MethodOfLines.rule_eligibility(eqs[2], nothing).contains_integral
    @test !MethodOfLines.rule_eligibility(eqs[2], nothing).contains_running_integral

    # the integral of 2x over (0, 1) is 1, so w = t + t^2/2
    @test sol[w(t, x)][end, :] ≈ fill(1.5, length(sol[x])) atol = 1.0e-6
end

@testset "Running integral inside a symbolic call operation" begin
    @parameters t x
    @variables u(..) w(..)
    Dt = Differential(t)
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, x))
    eqs = [u(t, x) ~ 2x, Dt(w(t, x)) ~ integral_profile(Ix(u(t, x)))(t) + u(t, x)]
    bcs = [w(0, x) ~ 0.0, u(t, 0.0) ~ 0.0, u(t, 1.0) ~ 2.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pde_system = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), w(t, x)])

    @test MethodOfLines.rule_eligibility(eqs[2], nothing).contains_running_integral
    prob = discretize(pde_system, MOLFiniteDifference([x => 0.1], t))
    sol = solve(prob; abstol = 1.0e-10, reltol = 1.0e-10)
    @test MethodOfLines.SciMLBase.successful_retcode(sol)

    # At t=1, the integrated forcing is 1.5x^2 + 2x.
    xs = sol[x]
    @test sol[w(t, x)][end, :] ≈ 1.5 .* xs .^ 2 .+ 2 .* xs atol = 1.0e-6
end
