using ModelingToolkit, MethodOfLines, LinearAlgebra, Test, OrdinaryDiffEq, DomainSets
using OrdinaryDiffEqSSPRK: SSPRK33
using SciMLBase
using ModelingToolkit: Differential
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

@parameters t x x1 x2 x3 x4
@variables u(..) u1(..) u2(..) u3(..) u4(..)

const L2_RTOL = 0.2
const MASS_RTOL = 5.0e-2

cell_widths(x::AbstractVector) = [diff(x)...; diff(x)[end]]

function l2_norm(u::AbstractVector, x::AbstractVector)
    w = cell_widths(x)
    return sqrt(sum(w .* abs2.(u)))
end

function rel_l2(u::AbstractVector, uref::AbstractVector, x::AbstractVector)
    err = l2_norm(u .- uref, x)
    ref = max(l2_norm(uref, x), eps(eltype(u)))
    return err / ref
end

function trapz_mass(u::AbstractVector, x::AbstractVector)
    dx = diff(x)
    return sum((u[1:(end - 1)] .+ u[2:end]) .* dx ./ 2)
end

function chebyshev_nodes(a, b, n::Integer)
    k = 1:n
    nodes = sort((a + b) / 2 .+ (b - a) / 2 .* cos.(π * (2k .- 1) ./ (2n)))
    nodes[1] = a
    nodes[end] = b
    return collect(nodes)
end

function symmetric_cluster_grid(a, b, n::Integer; stretch = 6.5)
    ξ = range(-1, 1, length = n)
    map = (sinh.(stretch .* ξ) ./ sinh(stretch) .+ 1) ./ 2
    x = a .+ (b - a) .* map
    x[1] = a
    x[end] = b
    return collect(x)
end

function one_sided_cluster_grid(a, b, n::Integer; ratio = 1000.0)
    m = n - 1
    r = ratio^(1 / (m - 1))
    dx = collect(r .^ (0:(m - 1)))
    dx .*= (b - a) / sum(dx)
    x = collect(a .+ [0.0; cumsum(dx)])
    x[end] = b
    return x
end

function right_cluster_grid(a, b, n::Integer; ratio = 1000.0)
    m = n - 1
    r = ratio^(1 / (m - 1))
    dx = reverse(collect(r .^ (0:(m - 1))))
    dx .*= (b - a) / sum(dx)
    x = collect(a .+ [0.0; cumsum(dx)])
    x[end] = b
    return x
end

stretching_ratio(x::AbstractVector) = maximum(diff(x)) / minimum(diff(x))

function advection_timestep(x::AbstractVector, v::Real)
    return 0.25 * minimum(abs, diff(x)) / abs(v)
end

function translating_sine_exact(x, t, v, L)
    return sin.(2π .* (x .- v .* t) ./ L)
end

function solve_periodic_advection(;
        xgrid,
        v,
        tspan = (0.0, 0.4),
        u0,
        u_exact,
        saveat = nothing,
        advection_scheme = UpwindScheme(),
    )
    xgrid = collect(xgrid)
    L = xgrid[end] - xgrid[1]
    t0, tf = tspan
    saveat = isnothing(saveat) ? [tf] : saveat
    x0, xL = xgrid[1], xgrid[end]

    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -v * Dx(u(t, x))
    bcs = [
        u(t0, x) ~ u0(x),
        u(t, x0) ~ u(t, xL),
    ]
    domains = [t ∈ Interval(t0, tf), x ∈ Interval(x0, xL)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = MOLFiniteDifference([x => xgrid], t; advection_scheme)
    prob = ode_discretize(pdesys, disc)
    dt = advection_timestep(xgrid, v)
    sol = solve(prob, SSPRK33(); dt = dt, saveat = saveat, adaptive = false)
    return sol, disc, prob, L
end

function interface_aligned_grids(;
        n1 = 51,
        n2 = 51,
        L1 = 0.5,
        L2 = 0.5,
        x1_builder = right_cluster_grid,
        x2_builder = one_sided_cluster_grid,
        ratio = 500.0,
    )
    x1grid = x1_builder(0.0, L1, n1; ratio = ratio)
    x2grid = x2_builder(L1, L1 + L2, n2; ratio = ratio)
    @assert isapprox(x1grid[end], x2grid[1]; rtol = 0, atol = eps(eltype(x1grid)))
    return x1grid, x2grid
end

function solve_multi_domain_interface_advection(;
        x1grid,
        x2grid,
        v,
        tspan = (0.0, 0.3),
        u0,
        u_exact,
        saveat = nothing,
        v2 = nothing,
        advection_scheme = UpwindScheme(),
    )
    x1grid = collect(x1grid)
    x2grid = collect(x2grid)
    v2 = isnothing(v2) ? v : v2
    L = x1grid[end] - x1grid[1] + x2grid[end] - x2grid[1]
    t0, tf = tspan
    saveat = isnothing(saveat) ? [tf] : saveat

    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [
        Dt(u1(t, x1)) ~ -v * Dx1(u1(t, x1)),
        Dt(u2(t, x2)) ~ -v2 * Dx2(u2(t, x2)),
    ]
    bcs = [
        u1(t0, x1) ~ u0(x1),
        u2(t0, x2) ~ u0(x2),
        u1(t, x1grid[end]) ~ u2(t, x2grid[1]),
    ]
    if v >= 0
        push!(bcs, u1(t, x1grid[1]) ~ u_exact(x1grid[1], t))
        push!(bcs, Dx2(u2(t, x2grid[end])) ~ 0.0)
    else
        push!(bcs, u2(t, x2grid[end]) ~ u_exact(x2grid[end], t))
        push!(bcs, Dx1(u1(t, x1grid[1])) ~ 0.0)
    end
    domains = [
        t ∈ Interval(t0, tf),
        x1 ∈ Interval(x1grid[1], x1grid[end]),
        x2 ∈ Interval(x2grid[1], x2grid[end]),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)],
    )

    disc = MOLFiniteDifference(
        [x1 => x1grid, x2 => x2grid], t; advection_scheme,
    )
    prob = ode_discretize(pdesys, disc)
    dt = min(advection_timestep(x1grid, max(abs(v), abs(v2))), advection_timestep(x2grid, max(abs(v), abs(v2))))
    sol = solve(prob, SSPRK33(); dt = dt, saveat = saveat, adaptive = false)
    return sol, disc, prob, L
end

function solve_chained_interface_advection(;
        grids,
        v,
        tspan = (0.0, 0.1),
        u0,
        u_exact,
        saveat = nothing,
    )
    @assert v > 0 "chained inflow is set up for positive wind"
    grids = collect.(grids)
    xivs = (x1, x2, x3, x4)
    uops = (u1, u2, u3, u4)
    t0, tf = tspan
    saveat = isnothing(saveat) ? [tf] : saveat

    Dt = Differential(t)
    Dxs = (Differential(x1), Differential(x2), Differential(x3), Differential(x4))

    eqs = [Dt(uops[k](t, xivs[k])) ~ -v * Dxs[k](uops[k](t, xivs[k])) for k in 1:4]
    bcs = reduce(vcat, [[uops[k](t0, xivs[k]) ~ u0(xivs[k])] for k in 1:4])
    for k in 1:3
        push!(bcs, uops[k](t, grids[k][end]) ~ uops[k + 1](t, grids[k + 1][1]))
    end
    push!(bcs, uops[1](t, grids[1][1]) ~ u_exact(grids[1][1], t))
    push!(bcs, Dxs[4](uops[4](t, grids[4][end])) ~ 0.0)

    domains = vcat(
        t ∈ Interval(t0, tf),
        [xivs[k] ∈ Interval(grids[k][1], grids[k][end]) for k in 1:4],
    )
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, xivs...], [uops[k](t, xivs[k]) for k in 1:4],
    )

    disc = MOLFiniteDifference(
        [xivs[k] => grids[k] for k in 1:4], t;
        advection_scheme = UpwindScheme(),
    )
    prob = ode_discretize(pdesys, disc)
    dt = minimum(advection_timestep(g, v) for g in grids)
    sol = solve(prob, SSPRK33(); dt = dt, saveat = saveat, adaptive = false)
    return sol, disc, prob
end

function build_mismatch_interface_system(;
        tspan = (0.0, 0.2),
        u0 = x -> sin(2π * x),
    )
    t0, = tspan
    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [
        Dt(u1(t, x1)) ~ -Dx1(u1(t, x1)),
        Dt(u2(t, x2)) ~ -Dx2(u2(t, x2)),
    ]
    bcs = [
        u1(t0, x1) ~ u0(x1),
        u2(t0, x2) ~ u0(x2),
        u1(t, 0.5) ~ u2(t, 0.5),
        u1(t, 0.0) ~ 0.0,
        u2(t, 1.0) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(tspan...),
        x1 ∈ Interval(0.0, 0.5),
        x2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)],
    )
    return pdesys
end

@testset "Mismatched nonuniform interface coordinates reject discretization" begin
    L = 1.0
    u0 = x -> sin(2π * x / L)

    x1grid = one_sided_cluster_grid(0.0, 0.5, 51; ratio = 200.0)
    x2grid = one_sided_cluster_grid(0.55, 1.0, 51; ratio = 200.0)

    @test x1grid[end] ≈ 0.5
    @test x2grid[1] ≈ 0.55
    @test !isapprox(x1grid[end], x2grid[1])

    pdesys = build_mismatch_interface_system(; u0 = u0)
    disc = MOLFiniteDifference(
        [x1 => x1grid, x2 => x2grid], t;
        advection_scheme = UpwindScheme(),
    )

    @test_throws ArgumentError get_discrete(pdesys, disc)
    # The validation must fire on the real user entry point, not just get_discrete.
    @test_throws ArgumentError ode_discretize(pdesys, disc)
end

@testset "Mismatched scalar step size rejects vector interface pairing" begin
    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [
        Dt(u1(t, x1)) ~ -Dx1(u1(t, x1)),
        Dt(u2(t, x2)) ~ -Dx2(u2(t, x2)),
    ]
    bcs = [
        u1(0.0, x1) ~ 0.0,
        u2(0.0, x2) ~ 0.0,
        u1(t, 0.5) ~ u2(t, 0.5),
        u1(t, 0.0) ~ 0.0,
        u2(t, 1.0) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.2),
        x1 ∈ Interval(0.0, 0.5),
        x2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)],
    )

    x2grid = symmetric_cluster_grid(0.5, 1.0, 41; stretch = 5.0)
    disc = MOLFiniteDifference(
        [x1 => 0.01, x2 => x2grid], t; advection_scheme = UpwindScheme(),
    )

    @test_throws ArgumentError get_discrete(pdesys, disc)
    @test_throws ArgumentError ode_discretize(pdesys, disc)
end

@testset "Cross-domain periodic ring topology rejects discretization" begin
    x1grid = one_sided_cluster_grid(0.0, 0.5, 31; ratio = 50.0)
    x2grid = one_sided_cluster_grid(0.5, 1.0, 31; ratio = 50.0)

    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [
        Dt(u1(t, x1)) ~ -Dx1(u1(t, x1)),
        Dt(u2(t, x2)) ~ -Dx2(u2(t, x2)),
    ]
    bcs = [
        u1(0.0, x1) ~ sin(2π * x1),
        u2(0.0, x2) ~ sin(2π * x2),
        u1(t, 0.5) ~ u2(t, 0.5),
        u2(t, 1.0) ~ u1(t, 0.0),
    ]
    domains = [
        t ∈ Interval(0.0, 0.1),
        x1 ∈ Interval(0.0, 0.5),
        x2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)],
    )
    disc = MOLFiniteDifference(
        [x1 => x1grid, x2 => x2grid], t;
        advection_scheme = UpwindScheme(),
    )

    @test_throws ArgumentError ode_discretize(pdesys, disc)
end

@testset "UpwindScheme order > 1 on nonuniform interface fails gracefully" begin
    pdesys = build_mismatch_interface_system(; u0 = x -> sin(2π * x))
    x1grid = one_sided_cluster_grid(0.0, 0.5, 21; ratio = 50.0)
    x2grid = one_sided_cluster_grid(0.5, 1.0, 21; ratio = 50.0)
    disc = MOLFiniteDifference(
        [x1 => x1grid, x2 => x2grid], t; advection_scheme = UpwindScheme(2),
    )

    @test_throws ArgumentError ode_discretize(pdesys, disc)
end

@testset "UpwindScheme order > 1 on nonuniform periodic wrap fails gracefully" begin
    # Same-variable periodic wraps have b.x == b.x2, so they bypass the
    # mismatched-dx gate; the order guard must still fire for them.
    xgrid = symmetric_cluster_grid(0.0, 1.0, 41; stretch = 5.0)
    Dt = Differential(t)
    Dx = Differential(x)
    eq = Dt(u(t, x)) ~ -Dx(u(t, x))
    bcs = [
        u(0.0, x) ~ sin(2π * x),
        u(t, 0.0) ~ u(t, 1.0),
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference(
        [x => xgrid], t; advection_scheme = UpwindScheme(2),
    )

    @test_throws ArgumentError ode_discretize(pdesys, disc)
end

@testset "Nonuniform interface grids route to AbstractVector topology" begin
    tspan = (0.0, 0.2)
    u0 = x -> sin(2π * x)
    x1grid = right_cluster_grid(0.0, 0.5, 61; ratio = 50.0)
    x2grid = one_sided_cluster_grid(0.5, 1.0, 51; ratio = 50.0)
    @test isapprox(x1grid[end], x2grid[1])

    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [
        Dt(u1(t, x1)) ~ -Dx1(u1(t, x1)),
        Dt(u2(t, x2)) ~ -Dx2(u2(t, x2)),
    ]
    bcs = [
        u1(0.0, x1) ~ u0(x1),
        u2(0.0, x2) ~ u0(x2),
        u1(t, x1grid[end]) ~ u2(t, x2grid[1]),
        u1(t, x1grid[1]) ~ u0(x1grid[1]),
        Dx2(u2(t, x2grid[end])) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(tspan...),
        x1 ∈ Interval(x1grid[1], x1grid[end]),
        x2 ∈ Interval(x2grid[1], x2grid[end]),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)],
    )

    disc = MOLFiniteDifference(
        [x1 => x1grid, x2 => x2grid], t;
        advection_scheme = UpwindScheme(),
    )
    vmap = MethodOfLines.VariableMap(pdesys, disc)
    s = MethodOfLines.construct_discrete_space(vmap, disc)

    for (xi, g) in ((x1, x1grid), (x2, x2grid))
        @test s.grid[xi] === g
        @test s.grid[xi] isa AbstractVector
        @test !(s.grid[xi] isa StepRangeLen)
        @test s.dxs[xi] isa Vector
        @test length(s.dxs[xi]) == length(g) - 1
        @test s.dxs[xi] ≈ diff(g)
    end

    prob = ode_discretize(pdesys, disc)
    @test prob isa SciMLBase.ODEProblem
end

@testset "Periodic advection on nonuniform grid" begin
    L = 1.0
    v = 1.0
    tspan = (0.0, 0.4)
    u0 = x -> sin(2π * x / L)
    u_exact = (x, t) -> translating_sine_exact(x, t, v, L)
    xgrid = symmetric_cluster_grid(0.0, L, 121; stretch = 5.0)

    sol, = solve_periodic_advection(;
        xgrid, v, tspan, u0, u_exact,
    )
    xs = sol[x]
    u_num = sol[u(t, x)][end, :]
    u_ref = u_exact(xs, tspan[2])

    @test all(isfinite, u_num)
    @test !any(isnan, u_num)
    @test rel_l2(u_num, u_ref, xs) < L2_RTOL
end

@testset "Periodic advection with negative wind on chebyshev grid" begin
    L = 1.0
    v = -2.0
    tspan = (0.0, 0.4)
    xgrid = chebyshev_nodes(0.0, L, 121)
    u0 = x -> sin(2π * x / L)
    u_exact = (x, t) -> translating_sine_exact(x, t, v, L)

    @test stretching_ratio(xgrid) >= 20.0

    sol, = solve_periodic_advection(;
        xgrid, v, tspan, u0, u_exact,
    )
    xs = sol[x]
    u_num = sol[u(t, x)][end, :]
    u_ref = u_exact(xs, tspan[2])

    @test all(isfinite, u_num)
    @test !any(isnan, u_num)
    @test rel_l2(u_num, u_ref, xs) < L2_RTOL
end

@testset "Periodic mass conservation on clustered grid" begin
    L = 1.0
    xgrid = symmetric_cluster_grid(0.0, L, 141; stretch = 6.0)
    σ = 0.04
    μ = 0.5
    v = 0.6
    tshort = 0.08
    u0 = x -> exp(-((x - μ)^2) / (2σ^2))
    gaussian_exact = (x, t) -> exp.(-((x .- μ .- v .* t) .^ 2) ./ (2σ^2))

    sol, = solve_periodic_advection(;
        xgrid, v, tspan = (0.0, tshort), u0,
        u_exact = gaussian_exact,
    )
    xs = sol[x]
    m0 = trapz_mass(u0.(xs), xs)
    mT = trapz_mass(sol[u(t, x)][end, :], xs)
    @test isapprox(mT, m0; rtol = MASS_RTOL)
end

@testset "Cross-domain upwind routing with opposed interface clustering" begin
    L = 1.0
    v = 1.0
    tspan = (0.0, 0.25)
    u0 = x -> sin(2π * x / L)
    u_exact = (x, t) -> translating_sine_exact(x, t, v, L)

    x1grid, x2grid = interface_aligned_grids(; ratio = 400.0)
    @test stretching_ratio(x1grid) >= 50.0
    @test stretching_ratio(x2grid) >= 50.0
    @test isapprox(x1grid[end], x2grid[1])

    sol, = solve_multi_domain_interface_advection(;
        x1grid, x2grid, v, tspan, u0, u_exact,
    )

    sol_u1 = sol[u1(t, x1)][end, :]
    sol_u2 = sol[u2(t, x2)][end, :]
    xs1 = sol[x1]
    xs2 = sol[x2]

    @test all(isfinite, sol_u1)
    @test all(isfinite, sol_u2)
    @test !any(isnan, vcat(sol_u1, sol_u2))

    @test isapprox(sol_u1[end], sol_u2[1]; rtol = 0.05, atol = 0.05)
    @test rel_l2(sol_u1, u_exact(xs1, tspan[2]), xs1) < L2_RTOL
    @test rel_l2(sol_u2, u_exact(xs2, tspan[2]), xs2) < L2_RTOL
end

@testset "Cross-domain advection with negative wind" begin
    L = 1.0
    v = -1.2
    tspan = (0.0, 0.3)
    u0 = x -> sin(2π * x / L)
    u_exact = (x, t) -> translating_sine_exact(x, t, v, L)

    x1grid = symmetric_cluster_grid(0.0, 0.5, 71; stretch = 6.0)
    x2grid = symmetric_cluster_grid(0.5, 1.0, 71; stretch = 6.0)
    @test isapprox(x1grid[end], x2grid[1])

    sol, = solve_multi_domain_interface_advection(;
        x1grid, x2grid, v, tspan, u0, u_exact,
    )

    sol_u1 = sol[u1(t, x1)][end, :]
    sol_u2 = sol[u2(t, x2)][end, :]

    @test isapprox(sol_u1[end], sol_u2[1]; rtol = 0.05, atol = 0.05)
    @test rel_l2(sol_u1, u_exact(sol[x1], tspan[2]), sol[x1]) < L2_RTOL
    @test rel_l2(sol_u2, u_exact(sol[x2], tspan[2]), sol[x2]) < L2_RTOL
end

@testset "Interface-adjacent stencil resilience under extreme stretching" begin
    L = 1.0
    v = 1.0
    tspan = (0.0, 0.15)
    u0 = x -> sin(2π * x / L)

    configs = [
        ("interface-fine", 1000.0, right_cluster_grid, one_sided_cluster_grid),
        ("interior-fine", 1000.0, one_sided_cluster_grid, right_cluster_grid),
        ("chebyshev-x1", 1.0, (a, b, n; ratio) -> chebyshev_nodes(a, b, n), one_sided_cluster_grid),
    ]

    for (label, ratio, x1b, x2b) in configs
        @testset "$label" begin
            x1grid, x2grid = interface_aligned_grids(;
                ratio = ratio, x1_builder = x1b, x2_builder = x2b,
            )
            u_exact = (x, t) -> translating_sine_exact(x, t, v, L)
            sol, = solve_multi_domain_interface_advection(;
                x1grid, x2grid, v, tspan, u0, u_exact,
            )
            sol_u1 = sol[u1(t, x1)][end, :]
            sol_u2 = sol[u2(t, x2)][end, :]
            @test all(isfinite, sol_u1)
            @test all(isfinite, sol_u2)
            @test maximum(abs, vcat(sol_u1, sol_u2)) < 5
        end
    end
end

@testset "Multi-domain decoupling with distinct advection speeds" begin
    L = 1.0
    v1 = 1.0
    v2 = 0.4
    tspan = (0.0, 0.2)
    u0 = x -> sin(2π * x / L)

    x1grid, x2grid = interface_aligned_grids(; n1 = 45, n2 = 45, ratio = 300.0)

    t0, tf = tspan
    sol, disc, = solve_multi_domain_interface_advection(;
        x1grid, x2grid, v = v1, v2 = v2, tspan, u0,
        u_exact = (x, t) -> translating_sine_exact(x, t, v1, L),
        saveat = [t0, tf],
    )

    @test length(sol[x1]) == length(x1grid)
    @test length(sol[x2]) == length(x2grid)
    @test disc.dxs[x1] isa Vector
    @test disc.dxs[x2] isa Vector

    sol_u1 = sol[u1(t, x1)]
    sol_u2 = sol[u2(t, x2)]

    @test size(sol_u1, 1) == 2
    @test size(sol_u2, 1) == 2
    @test size(sol_u1, 2) == length(x1grid)
    @test size(sol_u2, 2) == length(x2grid)
    @test sol_u1[1, 2:(end - 1)] ≈ u0.(x1grid[2:(end - 1)]) atol = 1.0e-10
    @test sol_u2[1, 1:(end - 1)] ≈ u0.(x2grid[1:(end - 1)]) atol = 1.0e-10
    @test isapprox(sol_u1[end, end], sol_u2[end, 1]; rtol = 0.1, atol = 0.1)

    interior_u1 = sol_u1[end, 2:(end - 2)]
    interior_u2 = sol_u2[end, 3:end]
    @test all(isfinite, interior_u1)
    @test all(isfinite, interior_u2)
    @test !any(isnan, vcat(interior_u1, interior_u2))
    @test length(sol_u1[end, :]) + length(sol_u2[end, :]) == length(x1grid) + length(x2grid)
end

@testset "Four chained nonuniform interfaces" begin
    L = 1.0
    v = 1.0
    tspan = (0.0, 0.1)
    u0 = x -> sin(2π * x / L)
    u_exact = (x, t) -> translating_sine_exact(x, t, v, L)

    g1 = right_cluster_grid(0.0, 0.25, 27; ratio = 60.0)
    g2 = one_sided_cluster_grid(0.25, 0.5, 31; ratio = 40.0)
    g3 = right_cluster_grid(0.5, 0.75, 25; ratio = 80.0)
    g4 = one_sided_cluster_grid(0.75, 1.0, 29; ratio = 30.0)
    grids = (g1, g2, g3, g4)

    for k in 1:3
        @test isapprox(grids[k][end], grids[k + 1][1])
    end

    sol, disc = solve_chained_interface_advection(;
        grids, v, tspan, u0, u_exact,
    )

    sols = [
        sol[u1(t, x1)][end, :], sol[u2(t, x2)][end, :],
        sol[u3(t, x3)][end, :], sol[u4(t, x4)][end, :],
    ]

    @test all(g -> disc.dxs[g] isa Vector, (x1, x2, x3, x4))
    for (k, sk) in enumerate(sols)
        @test length(sk) == length(grids[k])
        @test all(isfinite, sk)
        @test !any(isnan, sk)
    end

    for k in 1:3
        @test isapprox(sols[k][end], sols[k + 1][1]; rtol = 0.05, atol = 0.05)
    end

    for k in 1:3
        xs = sol[(x1, x2, x3, x4)[k]]
        @test rel_l2(sols[k], u_exact(xs, tspan[2]), xs) < L2_RTOL
    end
end

@testset "Float32 interface grids resolve without promotion" begin
    Lf = 1.0f0
    vf = 1.0f0
    t0, tf = 0.0f0, 0.1f0

    x1grid = Float32.(right_cluster_grid(0.0, 0.5, 41; ratio = 100.0))
    x2grid = Float32.(one_sided_cluster_grid(0.5, 1.0, 41; ratio = 100.0))
    @test eltype(x1grid) == Float32
    @test eltype(x2grid) == Float32
    @test isapprox(x1grid[end], x2grid[1])

    twoπf = 2.0f0 * Float32(π)
    u0 = x -> sin(twoπf * x / Lf)

    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [
        Dt(u1(t, x1)) ~ -vf * Dx1(u1(t, x1)),
        Dt(u2(t, x2)) ~ -vf * Dx2(u2(t, x2)),
    ]
    bcs = [
        u1(t0, x1) ~ u0(x1),
        u2(t0, x2) ~ u0(x2),
        u1(t, x1grid[end]) ~ u2(t, x2grid[1]),
        u1(t, x1grid[1]) ~ sin(twoπf * (-vf * t) / Lf),
        Dx2(u2(t, x2grid[end])) ~ 0.0f0,
    ]
    domains = [
        t ∈ Interval(t0, tf),
        x1 ∈ Interval(x1grid[1], x1grid[end]),
        x2 ∈ Interval(x2grid[1], x2grid[end]),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)],
    )

    disc = MOLFiniteDifference(
        [x1 => x1grid, x2 => x2grid], t;
        advection_scheme = UpwindScheme(),
    )

    # The nonuniform interface routing owns the grid/step-size topology; it must
    # carry the Float32 grids through without widening them. (The ODE state
    # vector itself is promoted to Float64 by the MTK/MOL codegen for any
    # nonuniform problem, interface or not, so that is deliberately out of scope
    # here and not asserted.)
    @test eltype(disc.dxs[x1]) == Float32
    @test eltype(disc.dxs[x2]) == Float32
    @test eltype(x1grid) == Float32

    prob = ode_discretize(pdesys, disc)
    dt = Float32(min(advection_timestep(x1grid, vf), advection_timestep(x2grid, vf)))
    sol = solve(prob, SSPRK33(); dt = dt, saveat = [tf], adaptive = false)

    sol_u1 = sol[u1(t, x1)][end, :]
    sol_u2 = sol[u2(t, x2)][end, :]

    @test eltype(sol[x1]) == Float32
    @test eltype(sol[x2]) == Float32
    @test all(isfinite, sol_u1)
    @test all(isfinite, sol_u2)
    @test !any(isnan, vcat(sol_u1, sol_u2))
    @test isapprox(sol_u1[end], sol_u2[1]; rtol = 0.05, atol = 0.05)
end

@testset "Neumann outflow coexists with nonuniform upwind interface" begin
    L = 1.0
    v = 1.0
    tspan = (0.0, 0.25)
    u0 = x -> sin(2π * x / L)
    u_exact = (x, t) -> translating_sine_exact(x, t, v, L)

    x1grid, x2grid = interface_aligned_grids(; ratio = 200.0)
    @test isapprox(x1grid[end], x2grid[1])

    sol, = solve_multi_domain_interface_advection(;
        x1grid, x2grid, v, tspan, u0, u_exact,
    )

    xs2 = sol[x2]
    sol_u1 = sol[u1(t, x1)][end, :]
    sol_u2 = sol[u2(t, x2)][end, :]

    @test all(isfinite, vcat(sol_u1, sol_u2))
    @test !any(isnan, vcat(sol_u1, sol_u2))

    @test isapprox(sol_u1[end], sol_u2[1]; rtol = 0.05, atol = 0.05)
    @test rel_l2(sol_u1, u_exact(sol[x1], tspan[2]), sol[x1]) < L2_RTOL

    outflow_slope = (sol_u2[end] - sol_u2[end - 1]) / (xs2[end] - xs2[end - 1])
    @test abs(outflow_slope) < 5.0
end

function seam_rhs(pdesys, disc)
    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    return du, prob.u0
end

# u_t = c u_x on [lo, mid] and [mid, hi], by default [0, 0.5] and [0.5, 1.5], where 9 points each give
# gaps 0.0625 and 0.125; `ring` also joins x = lo to x = hi.
function wind_seam_system(c, f; ring = false, lo = 0.0, mid = 0.5, hi = 1.5)
    Dt, Dx1, Dx2 = Differential(t), Differential(x1), Differential(x2)
    eqs = [Dt(u1(t, x1)) ~ c * Dx1(u1(t, x1)), Dt(u2(t, x2)) ~ c * Dx2(u2(t, x2))]
    bcs = [u1(0.0, x1) ~ f(x1), u2(0.0, x2) ~ f(x2), u1(t, mid) ~ u2(t, mid)]
    append!(bcs, ring ? [u1(t, lo) ~ u2(t, hi)] : [u1(t, lo) ~ f(lo), u2(t, hi) ~ f(hi)])
    domains = [t ∈ Interval(0.0, 0.2), x1 ∈ Interval(lo, mid), x2 ∈ Interval(mid, hi)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)])
    return pdesys
end

@testset "First-order upwind across unequal seam gaps is exact in both wind directions" begin
    disc = MOLFiniteDifference([x1 => 9, x2 => 9], t; advection_scheme = UpwindScheme())
    for c in (1.0, -1.0)
        du, = seam_rhs(wind_seam_system(c, x -> x), disc)
        @test all(≈(c; atol = 1.0e-12), du)
    end

    # Float32 steps 0.0625 and 0.0625 + 2^-17 differ by far more than rounding, though by less than
    # sqrt(eps) relative.
    plane32 = let Dt = Differential(t), Dx1 = Differential(x1), Dx2 = Differential(x2)
        hi = 1.00006103515625f0
        eqs = [Dt(u1(t, x1)) ~ Dx1(u1(t, x1)), Dt(u2(t, x2)) ~ Dx2(u2(t, x2))]
        bcs = [
            u1(0.0, x1) ~ x1, u2(0.0, x2) ~ x2, u1(t, 0.5f0) ~ u2(t, 0.5f0),
            u1(t, 0.0f0) ~ 0.0f0, u2(t, hi) ~ hi,
        ]
        domains = [t ∈ Interval(0.0, 0.2), x1 ∈ Interval(0.0f0, 0.5f0), x2 ∈ Interval(0.5f0, hi)]
        @named line32 = PDESystem(eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)])
    end
    du, = seam_rhs(plane32, disc)
    @test all(≈(1.0; atol = 1.0e-5), du)

    # A ring whose second interval sits at 2^53: the wrapped tap is one unit past the seam, which an
    # absolute coordinate there cannot represent. The profile on [0, 4] vanishes at both joins and is 1
    # at the wrapped tap x = 1.
    let Dt = Differential(t), Dx1 = Differential(x1), Dx2 = Differential(x2), hi = 2.0^53 + 4
        f1(x) = x * (4 - x) / 3
        f2(x) = zero(x)
        @test f1(4.0) == f2(4.0) && f1(0.0) == f2(hi)
        eqs = [Dt(u1(t, x1)) ~ Dx1(u1(t, x1)), Dt(u2(t, x2)) ~ Dx2(u2(t, x2))]
        bcs = [u1(0.0, x1) ~ f1(x1), u2(0.0, x2) ~ f2(x2), u1(t, 4.0) ~ u2(t, 4.0), u1(t, 0.0) ~ u2(t, hi)]
        domains = [t ∈ Interval(0.0, 0.2), x1 ∈ Interval(0.0, 4.0), x2 ∈ Interval(4.0, hi)]
        @named farring = PDESystem(eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)])
        ringdisc = MOLFiniteDifference([x1 => 5, x2 => 5], t)
        grids = get_discrete(farring, ringdisc)
        sys, tspan = symbolic_discretize(farring, ringdisc)
        simp = mtkcompile(sys)
        prob = ODEProblem(simp, nothing, tspan)
        du = similar(prob.u0)
        prob.f(du, prob.u0, prob.p, 0.0)
        @test all(isfinite, du)
        seam = findfirst(isequal(grids[u2(t, x2)][end]), unknowns(simp))
        @test du[seam] ≈ 1.0
    end

    # Gaps h and 2h far from order one: products of the unscaled offsets under- or overflow.
    for h in (2.0^-540, 2.0^540), order in (2, 3)
        du, = seam_rhs(
            wind_seam_system(1.0, x -> x; mid = 4h, hi = 12h),
            MOLFiniteDifference([x1 => 5, x2 => 5], t; advection_scheme = UpwindScheme(order))
        )
        @test length(du) == 7
        @test all(≈(1.0; atol = 1.0e-12), du)
    end

    # Gaps h on [-4h, 0] and H on [0, 4H] so far apart that h + H rounds to h or to h + 4H/3, or that
    # products of the offsets overflow: the weights come from exact offsets.
    cases = ((2.0^27, 2.0^-27, 2), (2.0^26, 3 * 2.0^-28, 2), (2.0^-300, 2.0^300, 3), (2.0^-540, 2.0^540, 2))
    for (h, H, order) in cases
        du, = seam_rhs(
            wind_seam_system(1.0, x -> x; lo = -4h, mid = 0.0, hi = 4H),
            MOLFiniteDifference([x1 => 5, x2 => 5], t; advection_scheme = UpwindScheme(order))
        )
        @test length(du) == 7
        @test all(≈(1.0; atol = 1.0e-12), du)
    end

    # Steps 2 and 1 at 2^53, where the first two nodes past the seam are both stored at 2^53: the
    # coincident taps keep the uniform weights, as on master, instead of dividing by a zero offset.
    let a = 2.0^53
        du, = seam_rhs(
            wind_seam_system(1.0, x -> x - a; lo = a - 8, mid = a, hi = a + 4),
            MOLFiniteDifference([x1 => 5, x2 => 5], t)
        )
        @test all(isfinite, du)
    end

    # Float32 gaps 1 and 1 + 2^-13 at 1026, where an ulp of the coordinates is 2^-13.
    let Dt = Differential(t), Dx1 = Differential(x1), Dx2 = Differential(x2), hi = 1028.0f0 + 2.0f0^-12
        eqs = [Dt(u1(t, x1)) ~ Dx1(u1(t, x1)), Dt(u2(t, x2)) ~ Dx2(u2(t, x2))]
        bcs = [
            u1(0.0, x1) ~ x1 - 1024, u2(0.0, x2) ~ x2 - 1024, u1(t, 1026.0f0) ~ u2(t, 1026.0f0),
            u1(t, 1024.0f0) ~ 0.0f0, u2(t, hi) ~ hi - 1024,
        ]
        domains = [t ∈ Interval(0.0, 0.2), x1 ∈ Interval(1024.0f0, 1026.0f0), x2 ∈ Interval(1026.0f0, hi)]
        @named line1024 = PDESystem(eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)])
        du, = seam_rhs(line1024, MOLFiniteDifference([x1 => 3, x2 => 3], t))
        @test all(≈(1.0; atol = 4 * eps(Float32)), du)
    end

    # In two dimensions the interface rows are a slice of the array form, which uses the same weights.
    @parameters y
    @variables v1(..) v2(..)
    Dt, Dx1, Dx2 = Differential(t), Differential(x1), Differential(x2)
    for c in (1.0, -1.0)
        eqs = [Dt(v1(t, x1, y)) ~ c * Dx1(v1(t, x1, y)), Dt(v2(t, x2, y)) ~ c * Dx2(v2(t, x2, y))]
        bcs = [
            v1(0.0, x1, y) ~ x1, v2(0.0, x2, y) ~ x2, v1(t, 0.5, y) ~ v2(t, 0.5, y),
            v1(t, 0.0, y) ~ 0.0, v2(t, 1.5, y) ~ 1.5,
            v1(t, x1, 0.0) ~ x1, v1(t, x1, 1.0) ~ x1, v2(t, x2, 0.0) ~ x2, v2(t, x2, 1.0) ~ x2,
        ]
        domains = [
            t ∈ Interval(0.0, 0.2), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.5),
            y ∈ Interval(0.0, 1.0),
        ]
        @named plane = PDESystem(eqs, bcs, domains, [t, x1, x2, y], [v1(t, x1, y), v2(t, x2, y)])
        du, = seam_rhs(plane, MOLFiniteDifference([x1 => 9, x2 => 9, y => 5], t))
        @test length(du) == 45
        @test all(≈(c; atol = 1.0e-12), du)
    end

    # On a ring every state is differenced with the coordinates of its upwind neighbour.
    f(x) = sinpi(2x / 1.5)
    for c in (1.0, -1.0)
        pdesys = wind_seam_system(c, f; ring = true)
        grids = get_discrete(pdesys, disc)
        nodes = vcat(grids[x1], grids[x2][2:end])
        vars = vcat(grids[u1(t, x1)], grids[u2(t, x2)][2:end])
        sys, tspan = symbolic_discretize(pdesys, disc)
        simp = mtkcompile(sys)
        prob = ODEProblem(simp, nothing, tspan)
        du = similar(prob.u0)
        prob.f(du, prob.u0, prob.p, 0.0)
        @test length(du) == 16
        for (k, v) in enumerate(unknowns(simp))
            i = findfirst(isequal(v), vars)
            # x = 1.5 is x = 0, whose upper neighbour is the second node shifted by the period.
            other = c > 0 ? (i == length(nodes) ? nodes[2] + 1.5 : nodes[i + 1]) : nodes[i - 1]
            @test du[k] ≈ c * (f(other) - f(nodes[i])) / (other - nodes[i]) atol = 1.0e-12
        end
    end
end

# u_t = c u_x on x1 ∈ d1 and x2 ∈ d2, whose upper end of d1 is joined to the lower end of d2 (`ring`
# also joins the other two ends). `p` is the profile in the arclength along the joined segments.
# Every state is compared with the difference of `p` over its `order` upwind neighbours.
function check_joined_upwind(
        d1, d2, dx1, dx2, p; c = 1.0, ring = false, order = 1, rtol = 1.0e-9
    )
    Dt, Dx1, Dx2 = Differential(t), Differential(x1), Differential(x2)
    L1, L = d1[2] - d1[1], (d1[2] - d1[1]) + (d2[2] - d2[1])
    f1(x) = p(x - d1[1])
    f2(x) = p(L1 + (x - d2[1]))
    eqs = [Dt(u1(t, x1)) ~ c * Dx1(u1(t, x1)), Dt(u2(t, x2)) ~ c * Dx2(u2(t, x2))]
    bcs = [u1(0.0, x1) ~ f1(x1), u2(0.0, x2) ~ f2(x2), u1(t, d1[2]) ~ u2(t, d2[1])]
    append!(bcs, ring ? [u1(t, d1[1]) ~ u2(t, d2[2])] : [u1(t, d1[1]) ~ p(0.0), u2(t, d2[2]) ~ p(L)])
    domains = [t ∈ Interval(0.0, 0.2), x1 ∈ Interval(d1...), x2 ∈ Interval(d2...)]
    @named joined = PDESystem(eqs, bcs, domains, [t, x1, x2], [u1(t, x1), u2(t, x2)])
    disc = MOLFiniteDifference([x1 => dx1, x2 => dx2], t; advection_scheme = UpwindScheme(order))
    grids = get_discrete(joined, disc)
    sys, tspan = symbolic_discretize(joined, disc)
    simp = mtkcompile(sys)
    prob = ODEProblem(simp, nothing, tspan)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    nodes = vcat(grids[x1] .- d1[1], L1 .+ (grids[x2][2:end] .- d2[1]))
    vars = vcat(grids[u1(t, x1)], grids[u2(t, x2)][2:end])
    # On a ring the last node is the first one, so the period is `length(nodes) - 1` nodes.
    m = length(nodes) - 1
    node(i) = ring ? nodes[mod1(i, m)] + L * fld(i - 1, m) : nodes[i]
    @test length(du) == (ring ? m : m - 1)
    for (k, v) in enumerate(unknowns(simp))
        i = findfirst(isequal(v), vars)
        taps = [node(i + Int(sign(c)) * j) for j in 0:order]
        weights = MethodOfLines.calculate_weights(1, taps[1], taps)
        @test du[k] ≈ c * sum(weights .* p.(taps)) rtol = rtol atol = rtol
    end
    return
end

@testset "First-order upwind translates the partner's coordinate across a jump" begin
    wave(L) = s -> sinpi(2s / L)
    ramp(L) = s -> sinpi(2s / L) + s
    nodes = [0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0]
    short = [0.0, 0.1, 0.3, 0.35, 0.5]

    check_joined_upwind((0.0, 1.0), (0.0, 1.0), nodes, nodes, ramp(2.0))
    check_joined_upwind((0.0, 0.5), (2.0, 2.5), 0.06, 0.06, ramp(1.0))
    check_joined_upwind((0.0, 0.5), (2.0, 2.5), 0.06, 0.06, wave(1.0); ring = true)
    check_joined_upwind((0.0, 0.5), (0.5, 1.0), 0.06, 0.06, wave(1.0); ring = true)
    # 12 points end in a rounded short cell on [0, 0.09] and are uniform on [1, 1.6875].
    check_joined_upwind((0.0, 0.09), (1.0, 1.6875), 12, 12, ramp(0.7775))
    check_joined_upwind((0.0, 0.09), (1.0, 1.6875), 12, 12, wave(0.7775); ring = true)
    unit = range(0.0, 1.0; length = 9)
    check_joined_upwind((0.0, 1.0), (0.0, 1.0), unit, unit, ramp(2.0))
    # Wider stencils reach across the closing seam from either end.
    for c in (1.0, -1.0)
        check_joined_upwind(
            (0.0, 0.5), (2.0, 2.5), 0.06, 0.06, wave(1.0); c = c, ring = true, order = 2
        )
    end
end

@testset "First-order upwind across a coordinate jump at large coordinate offsets" begin
    a = 2.0^53
    # Integers are representable up to 2^53 and only even ones above it, so a tap three past a seam
    # at 2^53 has no translated coordinate. Step 3 leaves a short cell on a length of 17.
    for ring in (false, true)
        p = ring ? s -> sinpi(s / 17) : identity
        check_joined_upwind((a - 17, a), (0.0, 17.0), 3.0, 3.0, p; ring = ring)
        check_joined_upwind((0.0, 17.0), (a - 17, a), 3.0, 3.0, p; ring = ring)
    end
end

@testset "First-order upwind across a coordinate jump in two dimensions" begin
    @parameters y
    @variables v1(..) v2(..)
    Dt, Dx1, Dx2 = Differential(t), Differential(x1), Differential(x2)
    nodes = [0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0]
    eqs = [Dt(v1(t, x1, y)) ~ Dx1(v1(t, x1, y)), Dt(v2(t, x2, y)) ~ Dx2(v2(t, x2, y))]
    bcs = [
        v1(0.0, x1, y) ~ x1, v2(0.0, x2, y) ~ 1 + x2, v1(t, 1.0, y) ~ v2(t, 0.0, y),
        v1(t, 0.0, y) ~ 0.0, v2(t, 1.0, y) ~ 2.0,
        v1(t, x1, 0.0) ~ x1, v1(t, x1, 1.0) ~ x1, v2(t, x2, 0.0) ~ 1 + x2, v2(t, x2, 1.0) ~ 1 + x2,
    ]
    domains = [
        t ∈ Interval(0.0, 0.2), x1 ∈ Interval(0.0, 1.0), x2 ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0),
    ]
    @named plane = PDESystem(eqs, bcs, domains, [t, x1, x2, y], [v1(t, x1, y), v2(t, x2, y)])
    du, = seam_rhs(plane, MOLFiniteDifference([x1 => nodes, x2 => nodes, y => 5], t))
    @test length(du) == 45
    @test all(≈(1.0; atol = 1.0e-12), du)
end
