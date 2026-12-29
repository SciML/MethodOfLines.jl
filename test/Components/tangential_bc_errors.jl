using ModelingToolkit, MethodOfLines, DomainSets, Symbolics, Test

@parameters t x y
@variables u(..) v(..)
Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)

const domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
heat(f) = Dt(f(t, x, y)) ~ Dx(Dx(f(t, x, y))) + Dy(Dy(f(t, x, y))) + 1.0
start(f) = [f(0, x, y) ~ 0.0, f(t, 0, y) ~ 0.0]
sides(f) = [f(t, x, 0) ~ 0.0, f(t, x, 1) ~ 0.0]

onevar(bc) = ([heat(u)], [start(u); sides(u); bc], [u(t, x, y)])
function twovar(bcs)
    return ([heat(u), heat(v)], [start(u); start(v); bcs], [u(t, x, y), v(t, x, y)])
end

function disc(
        (eqs, bcs, dvs), discretization = MOLFiniteDifference([x => 0.1, y => 0.1], t); kwargs...
    )
    @named sys = PDESystem(eqs, bcs, domains, [t, x, y], dvs)
    return discretize(sys, discretization; kwargs...)
end

function thrown_message(f)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return sprint(showerror, e)
    end
    return ""
end

@testset "Derivatives along a boundary are rejected before ModelingToolkit" begin
    normal_and_tangential = onevar(Dx(u(t, 1, y)) + 0.5 * Dy(u(t, 1, y)) ~ 0.0)
    other_variable = twovar(
        [
            sides(u); sides(v); Dx(u(t, 1, y)) + 0.3 * Dy(v(t, 1, y)) ~ 0.0
            Dx(v(t, 1, y)) ~ 0.0
        ]
    )
    both_axes = twovar(
        [
            Dx(u(t, 1, y)) + 0.3 * Dy(v(t, 1, y)) ~ 0.0
            Dy(u(t, 1, y)) + Dx(v(t, 1, y)) ~ 0.0
            Dy(v(t, x, 0)) + 0.3 * Dx(u(t, x, 0)) ~ 0.0
            Dy(u(t, x, 0)) + Dx(v(t, x, 0)) ~ 0.0
            Dy(v(t, x, 1)) + 0.3 * Dx(u(t, x, 1)) ~ 0.0
            Dy(u(t, x, 1)) + Dx(v(t, x, 1)) ~ 0.0
        ]
    )
    mixed = onevar(Dx(Dy(u(t, 1, y))) ~ 0.0)

    for system in (normal_and_tangential, other_variable, both_axes, mixed)
        for fallback in (true, false)
            msg = thrown_message(() -> disc(system; fallback))
            @test occursin("not normal to that boundary", msg)
            @test occursin("Known Limitations", msg)
        end
    end

    msg = thrown_message(() -> disc(normal_and_tangential))
    @test occursin("Differential(y", msg)
    @test occursin("u(t, 1, y)", msg)
    for discretization in (
            MOLFiniteDifference([x => 0.1, y => 0.1], t; grid_align = edge_align),
            MOLFiniteDifference([x => 0.1, y => 0.1], t; advection_scheme = WENOScheme()),
            MOLFiniteDifference(
                [x => collect(0.0:0.1:1.0) .^ 2, y => collect(0.0:0.1:1.0) .^ 2], t
            ),
            PseudospectralDiscretization([x => 12, y => 12], t),
        )
        msg = thrown_message(() -> disc(normal_and_tangential, discretization))
        @test occursin("not normal to that boundary", msg)
    end
end

@testset "Boundary conditions which still discretize" begin
    @test length(disc(onevar(Dx(u(t, 1, y)) ~ 0.0)).u0) == 121
    # time derivatives, and higher order normal derivatives
    @test disc(onevar(Dt(u(t, 1, y)) + Dx(u(t, 1, y)) ~ 0.0)) !== nothing
    @test disc(onevar(Dx(Dx(u(t, 1, y))) + Dx(u(t, 1, y)) ~ 0.0)) !== nothing
    # the coefficient removes the tangential derivative on this side
    @test disc(onevar(Dx(u(t, 1, y)) + (x - 1) * Dy(u(t, 1, y)) ~ 0.0)) !== nothing
end

# Neither of these discretizes without this check either on Symbolics 7.47.0, the lowest
# version the downgrade job resolves: a derivative is left in the discrete equations.
if pkgversion(Symbolics) > v"7.47.0"
    @testset "Boundary and initial derivatives which newer Symbolics resolves" begin
        # HermiteScheme replaces Dy(v) by a derivative partner of v
        hermite = MOLFiniteDifference(
            [x => 0.1, y => 0.1], t; advection_scheme = HermiteScheme()
        )
        partner = twovar(
            [
                sides(u); sides(v); Dx(u(t, 1, y)) + 0.3 * Dy(v(t, 1, y)) ~ 0.0
                Dx(v(t, 1, y)) ~ 0.0
            ]
        )
        @test disc(partner, hermite) !== nothing
        # spatial derivatives in an initial condition
        initial = (
            [heat(u)], [u(0, x, y) ~ Dy(x * y^2), u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0, sides(u)...],
            [u(t, x, y)],
        )
        @test disc(initial) !== nothing
    end
end
