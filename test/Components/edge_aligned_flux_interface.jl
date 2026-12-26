using DomainSets, MethodOfLines, ModelingToolkit, SciMLBase, Test

@testset "Value and flux continuity at a 1D interface" begin
    @parameters t x1 x2
    @variables u1(..) u2(..)
    Dt, D1, D2 = Differential(t), Differential(x1), Differential(x2)

    eqs = [
        Dt(u1(t, x1)) ~ (D1^2)(u1(t, x1)),
        Dt(u2(t, x2)) ~ (D2^2)(u2(t, x2)),
    ]
    bcs = [
        u1(0, x1) ~ 2x1, u2(0, x2) ~ 2x2,
        u1(t, 0) ~ 0, u2(t, 2) ~ 4,
        u1(t, 1) ~ u2(t, 1),
        D1(u1(t, 1)) ~ D2(u2(t, 1)),
    ]
    domains = [t ∈ Interval(0.0, 0.1), x1 ∈ Interval(0.0, 1.0), x2 ∈ Interval(1.0, 2.0)]

    for align in (center_align, edge_align)
        @testset "$(nameof(typeof(align)))" begin
            @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)])
            disc = MOLFiniteDifference([x1 => 0.1, x2 => 0.1], t; grid_align = align)
            sys, tspan = symbolic_discretize(pdesys, disc)
            @test tspan == (0.0, 0.1)
            if align === edge_align
                prob = ODEProblem(mtkcompile(sys), nothing, tspan)
                # A linear profile is already in steady state. Treating the two
                # off-interface ghost nodes as one point would move the solution.
                du = similar(prob.u0)
                prob.f(du, prob.u0, prob.p, first(tspan))
                @test maximum(abs, du) < 1.0e-8
            end
        end
    end
end
