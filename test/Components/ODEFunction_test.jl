using ModelingToolkit, MethodOfLines, DomainSets, OrdinaryDiffEq, Test

@parameters x t a
@variables u(..)
Dx = Differential(x)
Dt = Differential(t)
x_min = 0.0
x_max = 1.0
t_min = 0.0
t_max = 6.0

function analytic_u(p, t, x)
    if p isa Vector
        p = p[1]
    else
        p = p[1][1]
    end
    return x / (t + p[1])
end
eq = Dt(u(t, x)) ~ -a * u(t, x) * Dx(u(t, x))

bcs = [
    u(0, x) ~ x,
    u(t, x_min) ~ analytic_u([1], t, x_min),
    u(t, x_max) ~ analytic_u([1], t, x_max),
]

domains = [
    t ∈ Interval(t_min, t_max),
    x ∈ Interval(x_min, x_max),
]

@named pdesys = PDESystem(
    eq, bcs, domains, [t, x], [u(t, x)], [a],
    analytic_func = [u(t, x) => analytic_u], initial_conditions = Dict(a => 1.0)
)

disc = MOLFiniteDifference([x => 30], t, advection_scheme = WENOScheme())

prob = discretize(pdesys, disc; analytic = getfield(pdesys, :analytic_func))

sol = solve(prob, FBDF())

#@test prob.f.analytic !== nothing

@testset "analytic solution is attached to the compiled problem" begin
    @parameters t x a
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eqs = [Dt(u(t, x)) ~ a * Dxx(u(t, x)), Dt(v(x, t)) ~ a * Dxx(v(x, t))]
    bcs = [
        u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(x, 0) ~ cospi(x), v(0, t) ~ exp(-a * π^2 * t), v(1, t) ~ -exp(-a * π^2 * t),
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x], [u(t, x), v(x, t)], [a];
        initial_conditions = Dict(a => 0.7)
    )
    disc = MOLFiniteDifference([x => 17], t)
    decay(p, t) = exp(-p[1][1] * π^2 * t)
    analytic = [
        u(t, x) => (p, t, x) -> decay(p, t) * sinpi(x),
        v(x, t) => (p, x, t) -> decay(p, t) * cospi(x),
    ]

    prob = discretize(pdesys, disc; analytic)
    # `discretize` records this on the system it compiles, so a second compile would lack it
    metadata = ModelingToolkit.getmetadata(prob.f.sys, ModelingToolkit.ProblemTypeCtx, nothing)
    @test metadata.metadata[] !== nothing

    f = ODEFunction(pdesys, disc; analytic)
    @test typeof(prob.f) == typeof(f)
    @test isequal(ModelingToolkit.unknowns(prob.f.sys), ModelingToolkit.unknowns(f.sys))
    @test prob.f.analytic(prob.u0, prob.p, 0.05) == f.analytic(prob.u0, prob.p, 0.05)
    # at t = 0 the analytic solution is the initial condition, in the order of the unknowns
    @test prob.f.analytic(prob.u0, prob.p, 0.0) ≈ prob.u0

    sol = solve(prob, FBDF(); abstol = 1.0e-8, reltol = 1.0e-8)
    exact = [prob.f.analytic(prob.u0, prob.p, t) for t in sol.t]
    @test sol.errors[:l∞] ≈ maximum(maximum(abs, y - z) for (y, z) in zip(sol.u, exact))
    @test sol.errors[:l∞] < 1.0e-2
end
