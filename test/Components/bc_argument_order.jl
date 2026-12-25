using MethodOfLines, ModelingToolkit, DomainSets, Test

@testset "Coupled BC respects different argument orders (#809)" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)

    function discretize_coupled_bc(V, grid_align)
        eqs = [
            Dt(u(t, x, y)) ~ -Dx(u(t, x, y)),
            Dt(V(t, x, y)) ~ Dx(Dx(V(t, x, y))) + Dy(Dy(V(t, x, y))) - 1,
        ]
        bcs = [
            u(0, x, y) ~ x + 2y,
            u(t, 0, y) ~ 2y - t,
            V(0, x, y) ~ x + 2y,
            V(t, x, 0) ~ x - t,
            V(t, x, 1) ~ x + 2 - t,
            V(t, 0, y) ~ 2y - t,
            V(t, 1, y) ~ u(t, 1, y),
        ]
        domains = [t ∈ Interval(0.0, 0.02), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
        @named pde = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), V(t, x, y)])
        sys, _ = symbolic_discretize(
            pde, MOLFiniteDifference([x => 0.125, y => 0.125], t; grid_align = grid_align)
        )
        return sys
    end

    for align in (center_align, edge_align)
        sys = discretize_coupled_bc((t, x, y) -> v(t, y, x), align)
        eqs = ModelingToolkit.get_eqs(sys)
        coupling = filter(
            eq -> occursin("u(t)", string(eq)) && occursin("v(t)", string(eq)), eqs
        )
        @test !isempty(coupling)

        if align == center_align
            # v(t, y, x) at (y = 0.25 -> idx 3, x = 1.0 -> idx 9) must couple to u(t, x, y) at (9, 3)
            matches = filter(eq -> occursin("[3:3, 9:9]", string(eq.lhs)), coupling)
            @test length(matches) == 1
            @test occursin("[9:9, 3:3]", string(matches[1].rhs))
            @test !occursin("[3:3, 9:9]", string(matches[1].rhs))
        else
            # EdgeAlignedGrid averages boundary neighbors along x (indices 7:10) at y index 3
            matches = filter(
                eq -> occursin("[3:3, 10:10]", string(eq.lhs)) &&
                      occursin("[3:3, 9:9]", string(eq.lhs)),
                coupling
            )
            @test length(matches) == 1
            rhs_str = string(matches[1].rhs)
            @test occursin("[9:9, 3:3]", rhs_str)
            @test occursin("[10:10, 3:3]", rhs_str)
            @test !occursin("[3:3, 9:9]", rhs_str)
        end
    end
end
