using ModelingToolkit, MethodOfLines, DomainSets, Test, Symbolics, SymbolicUtils
using ModelingToolkit: get_dvs

@testset "Test 01: discretization of variables, center aligned grid" begin
    # Test centered order

    @parameters x, y, t
    @variables u(..) v(..)

    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0
    y_min = 0.0
    y_max = 2.0
    dx = 0.1
    dy = 0.2
    order = 2

    domains = [
        t ∈ Interval(t_min, t_max), x ∈ Interval(x_min, x_max), y ∈ Interval(y_min, y_max),
    ]

    pde = u(t, x, y) ~
        v(t, x, y) + Differential(x)(u(t, x, y)) +
        Differential(y)(v(t, x, y))

    bcs = [u(t_min, x, y) ~ 0, u(t_max, x, y) ~ 0, v(t_min, x, y) ~ 0, v(t_max, x, y) ~ 0]

    @named pdesys = PDESystem(pde, bcs, domains, [t, x, y], [u(t, x, y), v(t, x, y)])

    disc = MOLFiniteDifference([x => dx, y => dy], t; approx_order = order)
    depvar_ops = map(x -> operation(x.val), get_dvs(pdesys))

    v = MethodOfLines.VariableMap(pdesys, disc)

    s = MethodOfLines.construct_discrete_space(v, disc)

    discx = x_min:dx:x_max
    discy = y_min:dy:y_max

    @test s.grid[x] == discx
    @test s.grid[y] == discy

    @test s.axies[x] == s.grid[x]
    @test s.axies[y] == s.grid[y]

    #@test all([all(I[i] .∈ (collect(s.Igrid),)) for I in values(s.Iedges), i in [1,2]])

end

@testset "Test 02: discretization of variables, edge aligned grid" begin
    # Test centered order
    @parameters x, y, t
    @variables u(..) v(..)

    t_min = 0.0
    t_max = 2.0
    x_min = 0.0
    x_max = 2.0
    y_min = 0.0
    y_max = 2.0
    dx = 0.1
    dy = 0.2
    order = 2

    domains = [
        t ∈ Interval(t_min, t_max), x ∈ Interval(x_min, x_max), y ∈ Interval(y_min, y_max),
    ]

    pde = u(t, x, y) ~
        v(t, x, y) + Differential(x)(u(t, x, y)) +
        Differential(y)(v(t, x, y))
    bcs = [u(t_min, x, y) ~ 0, u(t_max, x, y) ~ 0, v(t_min, x, y) ~ 0, v(t_max, x, y) ~ 0]

    @named pdesys = PDESystem(pde, bcs, domains, [t, x, y], [u(t, x, y), v(t, x, y)])

    disc = MOLFiniteDifference(
        [x => dx, y => dy], t; approx_order = order, grid_align = edge_align
    )
    v = MethodOfLines.VariableMap(pdesys, disc)

    s = MethodOfLines.construct_discrete_space(v, disc)
    discx = (x_min - dx / 2):dx:(x_max + dx / 2)
    discy = (y_min - dy / 2):dy:(y_max + dy / 2)

    grid = Dict([x => discx, y => discy])

    @test s.grid[x] == discx
    @test s.grid[y] == discy

    @test s.axies[x] != s.grid[x]
    @test s.axies[y] != s.grid[y]

    #@test all([all(I[i] .∈ (collect(s.Igrid),)) for I in values(s.Iedges), i in [1,2]])

end

@testset "Test 03: integer-count axes preserve exact endpoints and uniformity (#752)" begin
    @parameters t x1 x2
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dxx1 = Differential(x1)^2
    Dxx2 = Differential(x2)^2

    for (d1, d2, n1, n2) in (
            ((0.0, sqrt(2)), (sqrt(2), 2 * sqrt(2)), 6, 6),
            ((0.0, 0.09), (0.09, 0.18), 12, 12),
            ((0.0, 0.1), (0.1, 0.2), 12, 12),
        )
        xm = d1[2]
        eqs = [Dt(c1(t, x1)) ~ Dxx1(c1(t, x1)), Dt(c2(t, x2)) ~ Dxx2(c2(t, x2))]
        bcs = [
            c1(0, x1) ~ 0.0, c2(0, x2) ~ 0.0,
            c1(t, d1[1]) ~ 0.0, c2(t, d2[2]) ~ 0.0,
            c1(t, xm) ~ c2(t, xm),
            Differential(x1)(c1(t, xm)) ~ Differential(x2)(c2(t, xm)),
        ]
        domains = [t ∈ Interval(0.0, 1.0), x1 ∈ Interval(d1...), x2 ∈ Interval(d2...)]
        @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [c1(t, x1), c2(t, x2)])

        disc = MOLFiniteDifference([x1 => n1, x2 => n2], t)
        v = MethodOfLines.VariableMap(pdesys, disc)
        s = MethodOfLines.construct_discrete_space(v, disc)
        @test s.axies[x1] isa StepRangeLen
        @test s.axies[x2] isa StepRangeLen
        @test length(s.axies[x1]) == n1
        @test length(s.axies[x2]) == n2
        @test first(s.axies[x1]) == d1[1] && last(s.axies[x1]) == d1[2]
        @test first(s.axies[x2]) == d2[1] && last(s.axies[x2]) == d2[2]
        @test s.dxs[x1] isa Number
        @test s.dxs[x2] isa Number

        sys, _ = symbolic_discretize(pdesys, disc)
        @test !isempty(ModelingToolkit.get_eqs(sys))

        disc_edge = MOLFiniteDifference([x1 => n1, x2 => n2], t; grid_align = edge_align)
        v_edge = MethodOfLines.VariableMap(pdesys, disc_edge)
        s_edge = MethodOfLines.construct_discrete_space(v_edge, disc_edge)
        @test s_edge.axies[x1] isa StepRangeLen
        @test length(s_edge.axies[x1]) == n1 + 1
        @test first(s_edge.axies[x1]) == d1[1] && last(s_edge.axies[x1]) == d1[2]
        @test s_edge.dxs[x1] isa Number
        @test length(s_edge.grid[x1]) == n1 + 2
        @test isapprox((s_edge.grid[x1][1] + s_edge.grid[x1][2]) / 2, d1[1]; atol = 1.0e-14)
        @test isapprox((s_edge.grid[x1][end - 1] + s_edge.grid[x1][end]) / 2, d1[2]; atol = 1.0e-14)
    end

    # Regression: EdgeAlignedGrid integer-count axes where start:step:stop would drop the right ghost node
    @parameters t x
    @variables u(..)
    for (dom, n) in (((0.0, 0.9), 7), ((0.0, 0.9), 14), ((0.0, 0.9), 50), ((0.0, 0.1), 22), ((0.0, Float64(pi)), 50))
        eq = Differential(t)(u(t, x)) ~ (Differential(x)^2)(u(t, x))
        bcs = [u(0, x) ~ 0.0, u(t, dom[1]) ~ 0.0, u(t, dom[2]) ~ 1.0]
        @named pdesys = PDESystem(eq, bcs, [t ∈ Interval(0.0, 1.0), x ∈ Interval(dom...)], [t, x], [u(t, x)])
        disc_edge = MOLFiniteDifference([x => n], t; grid_align = edge_align)
        v_edge = MethodOfLines.VariableMap(pdesys, disc_edge)
        s_edge = MethodOfLines.construct_discrete_space(v_edge, disc_edge)
        @test length(s_edge.grid[x]) == n + 2
        @test isapprox((s_edge.grid[x][1] + s_edge.grid[x][2]) / 2, dom[1]; atol = 1.0e-14)
        @test isapprox((s_edge.grid[x][end - 1] + s_edge.grid[x][end]) / 2, dom[2]; atol = 1.0e-14)
    end

    # Regression: BigFloat LinRange uniform grids stay uniform with scalar dx
    @testset "BigFloat uniform ranges" begin
        eq_bf = (Differential(x)^2)(u(x)) ~ 0
        bcs_bf = [u(BigFloat(0)) ~ BigFloat(0), u(BigFloat(1)) ~ BigFloat(1)]
        dom_bf = [x ∈ Interval(BigFloat(0), BigFloat(1))]
        @named pdesys_bf = PDESystem(eq_bf, bcs_bf, dom_bf, [x], [u(x)])

        disc_bf_center = MOLFiniteDifference([x => 5], nothing; grid_align = center_align)
        s_bf_center = MethodOfLines.construct_discrete_space(
            MethodOfLines.VariableMap(pdesys_bf, disc_bf_center), disc_bf_center
        )
        @test s_bf_center.grid[x] isa AbstractRange
        @test s_bf_center.dxs[x] isa BigFloat
        @test length(s_bf_center.grid[x]) == 5
        sys_bf_center, _ = symbolic_discretize(pdesys_bf, disc_bf_center)
        @test length(ModelingToolkit.get_eqs(sys_bf_center)) == 5

        disc_bf_edge = MOLFiniteDifference([x => BigFloat(0.25)], nothing; grid_align = edge_align)
        s_bf_edge = MethodOfLines.construct_discrete_space(
            MethodOfLines.VariableMap(pdesys_bf, disc_bf_edge), disc_bf_edge
        )
        @test s_bf_edge.grid[x] isa AbstractRange
        @test s_bf_edge.dxs[x] isa BigFloat
        @test length(s_bf_edge.grid[x]) == 6
        sys_bf_edge, _ = symbolic_discretize(pdesys_bf, disc_bf_edge)
        @test length(ModelingToolkit.get_eqs(sys_bf_edge)) == 6
    end
end
