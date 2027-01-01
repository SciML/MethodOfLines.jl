# In 1D, each equation only builds the boundary rules of the fields it or its boundary
# conditions use. Unrelated fields must not change the discretized equations.

using MethodOfLines, ModelingToolkit, DomainSets
using ModelingToolkit: get_eqs
using Test

@parameters t x
@variables u(..) v(..) w(..) c(..)
Dt = Differential(t)
Dx = Differential(x)
Dxx = Differential(x)^2

function discretized_equations(eqs, bcs, fields)
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], fields)
    sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => 0.1], t))
    return sort!(string.(get_eqs(sys)))
end

ueq = Dt(u(t, x)) ~ Dxx(u(t, x))
veq = Dt(v(t, x)) ~ Dxx(v(t, x))
weq = Dt(w(t, x)) ~ Dxx(w(t, x))
ubcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
vbcs = [v(0, x) ~ cospi(x), Dx(v(t, 0)) ~ 0.0, Dx(v(t, 1)) ~ 0.0]
wbcs = [w(0, x) ~ x, w(t, 0) + Dx(w(t, 0)) ~ 1.0, w(t, 1) ~ 1.0]

walone = discretized_equations([weq], wbcs, [w(t, x)])

@testset "Uncoupled fields" begin
    alone = vcat(
        discretized_equations([ueq], ubcs, [u(t, x)]),
        discretized_equations([veq], vbcs, [v(t, x)]),
        walone
    )
    together = discretized_equations(
        [ueq, veq, weq], vcat(ubcs, vbcs, wbcs), [u(t, x), v(t, x), w(t, x)]
    )
    @test together == sort!(alone)
end

# Here the first field and `v` use each other, so only `w` can be left out.
@testset "$name" for (name, eq, bcs, field) in (
        (
            "Equation reads another field at a boundary",
            Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t, 1), ubcs, u(t, x),
        ),
        (
            "Boundary condition reads another field",
            ueq, [u(0, x) ~ sinpi(x), u(t, 0) ~ v(t, 1), Dx(u(t, 1)) ~ Dx(v(t, 0))], u(t, x),
        ),
        (
            "Equation integrates another field",
            Dt(u(t, x)) ~ Dxx(u(t, x)) + Integral(x in DomainSets.ClosedInterval(0.0, 1.0))(v(t, x)),
            ubcs, u(t, x),
        ),
        # `c` has no boundaries, so only the equation itself names `v`.
        ("ODE reads a boundary value", Dt(c(t)) ~ v(t, 1), [c(0) ~ 0.0], c(t)),
        (
            "Periodic equation reads another field at a boundary",
            Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t, 1), [u(0, x) ~ sinpi(x), u(t, 0) ~ u(t, 1)], u(t, x),
        ),
    )
    pair = discretized_equations([eq, veq], vcat(bcs, vbcs), [field, v(t, x)])
    together = discretized_equations(
        [eq, veq, weq], vcat(bcs, vbcs, wbcs), [field, v(t, x), w(t, x)]
    )
    @test together == sort!(vcat(pair, walone))
    # Every integral and continuous field was replaced by grid values.
    @test !any(contains(r"Integral\(|\b[uvwc]\(t, "), together)
end
