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

# Code generation kwargs (`jac`, `sparse`) passed to `discretize` or stored on the
# discretization are consumed by the `ODEFunction` built on the analytic path. They
# must not leak into the returned problem's `kwargs`, where `solve` would forward
# them as (unrecognized) solve keywords.
@testset "analytic discretize kwargs are not stored on the problem" begin
    analytic = getfield(pdesys, :analytic_func)

    prob_jac = discretize(pdesys, disc; analytic, jac = true)
    @test !haskey(NamedTuple(prob_jac.kwargs), :jac)
    @test prob_jac.f.jac !== nothing
    @test string(solve(prob_jac, FBDF()).retcode) == "Success"

    disc_sparse = MOLFiniteDifference(
        [x => 30], t;
        advection_scheme = WENOScheme(), jac = true, sparse = true
    )
    prob_sparse = discretize(pdesys, disc_sparse; analytic)
    @test !haskey(NamedTuple(prob_sparse.kwargs), :sparse)
    @test prob_sparse.f.jac_prototype !== nothing
    @test string(solve(prob_sparse, FBDF()).retcode) == "Success"
end
