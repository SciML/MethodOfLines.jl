using ModelingToolkit, MethodOfLines, LinearAlgebra, OrdinaryDiffEq, Test
using DomainSets
using StableRNGs
using Interpolations: linear_interpolation
using SciMLBase: DAEProblem, successful_retcode
using Symbolics: @register_symbolic
#using Plots

@testset "Inviscid Burgers equation, 1D, upwind, u(0, x) ~ x" begin
    @parameters x t
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    x_min = 0.0
    x_max = 1.0
    t_min = 0.0
    t_max = 6.0

    analytic_u(t, x) = x / (t + 1)

    eq = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x))

    bcs = [
        u(0, x) ~ x,
        u(t, x_min) ~ analytic_u(t, x_min),
        u(t, x_max) ~ analytic_u(t, x_max),
    ]

    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    dx = 0.05

    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = MOLFiniteDifference([x => dx], t, advection_scheme = UpwindScheme())

    prob = discretize(pdesys, disc)

    sol = solve(prob)

    x_disc = sol[x]
    solu = sol[u(t, x)]

    # anim = @animate for (i, T) in enumerate(sol[t])
    #     plot(x_disc, solu[i], title="t = $T", xlabel="x", ylabel="u")
    # end
    # gif(anim, "burgers_upwind.gif", fps=10)

    for (i, t) in enumerate(sol.t)
        u_analytic = analytic_u.([t], x_disc)
        u_disc = solu[i, :]
        @test all(isapprox.(u_analytic, u_disc, atol = 1.0e-3))
    end
end

@testset "Inviscid Burgers equation, 1D, WENO, u(0, x) ~ x" begin
    @parameters x t
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    x_min = 0.0
    x_max = 1.0
    t_min = 0.0
    t_max = 6.0

    analytic_u(t, x) = x / (t + 1)

    eq = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x))

    bcs = [
        u(0, x) ~ x,
        u(t, x_min) ~ analytic_u(t, x_min),
        u(t, x_max) ~ analytic_u(t, x_max),
    ]

    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    dx = 0.05

    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = MOLFiniteDifference([x => dx], t, advection_scheme = WENOScheme())

    prob = discretize(pdesys, disc)

    sol = solve(prob)

    x_disc = sol[x]
    solu = sol[u(t, x)]

    # anim = @animate for (i, T) in enumerate(sol[t])
    #     plot(x_disc, solu[i], title="t = $T", xlabel="x", ylabel="u")
    # end
    # gif(anim, "burgers_weno.gif", fps=4)

    for (i, t) in enumerate(sol.t)
        u_analytic = analytic_u.([t], x_disc)
        u_disc = solu[i, :]
        @test all(isapprox.(u_analytic, u_disc, atol = 1.0e-3))
    end
end

@testset "Inviscid Burgers equation, 1D, u(0, x) ~ x, Non-Uniform" begin
    @parameters x t
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)
    x_min = 0.0
    x_max = 1.0
    t_min = 0.0
    t_max = 1.0

    analytic_u(t_, x_) = x_ / (t_ + 1.0)

    eq = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x))

    bcs = [
        u(0, x) ~ x,
        u(t, x_min) ~ analytic_u(t, x_min),
        u(t, x_max) ~ analytic_u(t, x_max),
    ]

    domains = [
        t ∈ Interval(t_min, t_max),
        x ∈ Interval(x_min, x_max),
    ]

    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dx = 0:0.05:1
    dx = collect(dx)
    dx[2:(end - 1)] .= dx[2:(end - 1)] .+
        rand(StableRNG(0), [0.001, -0.001], length(dx[2:(end - 1)]))

    disc = MOLFiniteDifference([x => dx], t, upwind_order = 1)

    prob = discretize(pdesys, disc)

    sol = solve(prob)

    x_disc = sol[x]
    solu = sol[u(t, x)]

    for (i, t_disc) in enumerate(sol.t)
        u_analytic = analytic_u.([t_disc], x_disc)
        u_disc = solu[i, :]
        @test all(isapprox.(u_analytic, u_disc, atol = 1 * 10^(-2.5)))
    end
end

#Exact solutions from: https://www.sciencedirect.com/science/article/pii/S0898122110003883
# @testset "Test 01: Burger's Equation 2D" begin
#     @parameters x y t
#     @variables u(..) v(..)
#     Dt = Differential(t)
#     Dx = Differential(x)
#     Dy = Differential(y)
#     Dxx = Differential(x)^2
#     Dyy = Differential(y)^2

#     R = 80.0

#     x_min = y_min = t_min = 0.0
#     x_max = y_max = 1.0
#     t_max = 1.0

#     u_exact(x, y, t) = 3 / 4 - 1 / (4 * (1 + exp(R * (-t - 4x + 4y) / 32)))
#     v_exact(x, y, t) = 3 / 4 + 1 / (4 * (1 + exp(R * (-t - 4x + 4y) / 32)))

#     eq = [Dt(u(x, y, t)) + u(x, y, t) * Dx(u(x, y, t)) + v(x, y, t) * Dy(u(x, y, t)) ~ (1 / R) * (Dxx(u(x, y, t)) + Dyy(u(x, y, t))),
#         Dt(v(x, y, t)) + u(x, y, t) * Dx(v(x, y, t)) + v(x, y, t) * Dy(v(x, y, t)) ~ (1 / R) * (Dxx(v(x, y, t)) + Dyy(v(x, y, t)))]

#     domains = [x ∈ Interval(x_min, x_max),
#         y ∈ Interval(y_min, y_max),
#         t ∈ Interval(t_min, t_max)]

#     bcs = [u(x, y, 0) ~ u_exact(x, y, 0),
#         u(0, y, t) ~ u_exact(0, y, t),
#         u(x, 0, t) ~ u_exact(x, 0, t),
#         u(1, y, t) ~ u_exact(1, y, t),
#         u(x, 1, t) ~ u_exact(x, 1, t), v(x, y, 0) ~ v_exact(x, y, 0),
#         v(0, y, t) ~ v_exact(0, y, t),
#         v(x, 0, t) ~ v_exact(x, 0, t),
#         v(1, y, t) ~ v_exact(1, y, t),
#         v(x, 1, t) ~ v_exact(x, 1, t)]

#     @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(x, y, t), v(x, y, t)])

#     # Method of lines discretization
#     dx = 0.1
#     dy = 0.1

#     # Try 4th approx order
#     order = 4

#     discretization = MOLFiniteDifference([x => dx, y => dy], t, approx_order=order, advection_scheme=WENOScheme())

#     # Convert the PDE problem into an ODE problem
#     prob = discretize(pdesys, discretization)

#     sol = solve(prob, FBDF())

#     Nx = floor(Int64, (x_max - x_min) / dx) + 1
#     Ny = floor(Int64, (y_max - y_min) / dy) + 1

#     # anim = @animate for k in 1:length(t)
#     #        solu′ = reshape([sol.u[k] for i in 1:Nx for j in 1:Ny],(Nx,Ny))
#     #        #solv′ = reshape([sol[v[(i-1)*Ny+j]][k] for i in 1:Nx for j in 1:Ny],(Nx,Ny))
#     #        heatmap(solu′)
#     # end
#     # gif(anim, "plots/Burgers2Dsol.gif", fps = 5)

#     solu′ = sol[u(x,y,t)]
#     solv′ = sol[v(x,y,t)]

#     t_disc = sol[t]
#     r_space_x = sol[x]
#     r_space_y = sol[y]

#     asfu = [u_exact(X,Y,T) for X in r_space_x, Y in r_space_y, T in t_disc][2:end-1, 2:end-1, :]
#     asfv = [u_exact(X,Y,T) for X in r_space_x, Y in r_space_y, T in t_disc][2:end-1, 2:end-1, :]

#     # anim = @animate for T in t
#     #        asfu = reshape([u_exact(T,r_space_x[i],r_space_y[j]) for j in 1:Ny for i in 1:Nx],(Nx,Ny))
#     #        asfv = reshape([v_exact(T,r_space_x[i],r_space_y[j]) for j in 1:Ny for i in 1:Nx],(Nx,Ny))

#     #        heatmap(asfu)
#     # end
#     # gif(anim, "plots/Burgers2Dexact.gif", fps = 5)

#     #    mu = max(asfu...)
#     #    mv = max(asfv...)
#     @test asfu ≈ solu′[2:end-1, 2:end-1, :] atol = 0.1
#     @test asfv ≈ solv′[2:end-1, 2:end-1, :] atol = 0.1
# end

@testset "2D viscous Burgers with edge-aligned WENO" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    U, V = u(t, x, y), v(t, x, y)
    R = 80
    wave(t, x, y) = 1 / (4 * (1 + exp(R * (-t - 4x + 4y) / 32)))
    u_exact(t, x, y) = 3 / 4 - wave(t, x, y)
    v_exact(t, x, y) = 3 / 4 + wave(t, x, y)
    walls(w, exact) = [
        w(0, x, y) ~ exact(0, x, y),
        w(t, 0, y) ~ exact(t, 0, y), w(t, 1, y) ~ exact(t, 1, y),
        w(t, x, 0) ~ exact(t, x, 0), w(t, x, 1) ~ exact(t, x, 1),
    ]
    @named pdesys = PDESystem(
        [Dt(w) + U * Dx(w) + V * Dy(w) ~ (Dx(Dx(w)) + Dy(Dy(w))) / R for w in (U, V)],
        [walls(u, u_exact); walls(v, v_exact)],
        [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)],
        [t, x, y], [U, V]
    )
    analytic = Dict(U => ((p, t, x, y) -> u_exact(t, x, y)), V => ((p, t, x, y) -> v_exact(t, x, y)))
    disc = MOLFiniteDifference(
        [x => 0.1, y => 0.1], t; advection_scheme = WENOScheme(), grid_align = edge_align
    )
    grid = get_discrete(pdesys, disc)
    prob = discretize(pdesys, disc; analytic)
    for alg in (Rodas5P(), FBDF()), (abstol, reltol) in ((1.0e-7, 1.0e-3), (1.0e-8, 1.0e-4))
        sol = solve(prob, alg; abstol, reltol, save_everystep = false, wrap = Val(false))
        @test successful_retcode(sol)
        @test sol.t[end] == 1
        for (w, exact) in ((U, u_exact), (V, v_exact))
            reference = [exact(1.0, xi, yi) for xi in grid[x], yi in grid[y]]
            error = abs.(sol[grid[w]][end] .- reference)
            @test maximum(error[2:(end - 1), 2:(end - 1)]) < 0.04
            @test maximum(error) < 0.08
        end
    end
end

@testset "WENO corner values on centered and edge-aligned grids" begin
    @parameters t x y
    @variables u(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    field = u(t, x, y)
    exact(t, x, y) = 1 + t + x + 2y + x * y
    analytic = Dict(field => ((p, t, x, y) -> exact(t, x, y)))
    # Only the mixed term reads the corners; without it they are still returned.
    # Grid vectors keep the corner bands one node wide with the mixed term.
    uniform, vector = 1 / 8, collect(0.0:0.125:1.0)
    dirichlet_x = [u(t, 0, y) ~ exact(t, 0, y), u(t, 1, y) ~ exact(t, 1, y)]
    neumann_x = [Dx(u(t, 0, y)) ~ 1 + y, Dx(u(t, 1, y)) ~ 1 + y]
    for (mixed, dx, x_walls) in (
                (0.0, uniform, dirichlet_x), (0.0, uniform, neumann_x), (0.8, vector, dirichlet_x),
            ), grid_align in (center_align, edge_align)
        eq = Dx(Dx(field)) + Dy(Dy(field)) + (1 - mixed)
        iszero(mixed) || (eq += mixed * Dx(Dy(field)))
        @named pdesys = PDESystem(
            Dt(field) ~ eq,
            [
                u(0, x, y) ~ exact(0, x, y);
                x_walls;
                u(t, x, 0) ~ exact(t, x, 0); u(t, x, 1) ~ exact(t, x, 1)
            ],
            [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)],
            [t, x, y], [field]
        )
        disc = MOLFiniteDifference(
            [x => dx, y => dx], t; grid_align, advection_scheme = WENOScheme()
        )
        grid = get_discrete(pdesys, disc)
        prob = discretize(pdesys, disc; analytic)
        sol = solve(prob, Rodas5P(); abstol = 1.0e-10, reltol = 1.0e-10, wrap = Val(false))
        @test successful_retcode(sol)
        reference = [exact(0.1, xi, yi) for xi in grid[x], yi in grid[y]]
        @test maximum(abs, sol[grid[field]][end] .- reference) < 1.0e-8
    end
end

@testset "WENO mixed-diffusion corners with singular or nonlinear walls" begin
    @parameters t x y
    @variables u(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    field = u(t, x, y)
    weighted = expm1(y) * u(t, 0, y) ~ exp(y) - 1
    cubic_x = u(t, 0, y)^3 ~ 1.0
    cubic_y = u(t, x, 0)^3 ~ 1.0
    linear_y = u(t, x, 0) ~ 1.0
    eq = Dt(field) ~ Dx(Dx(field)) + Dy(Dy(field)) + 0.8 * Dx(Dy(field))
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    analytic = Dict(field => ((p, t, x, y) -> 1.0))
    g = [0.0, 0.1, 0.23, 0.41, 0.55, 0.72, 0.86, 1.0]
    for (wall, lower_x, lower_y) in (
                ("weighted wall", weighted, linear_y),
                ("cubic wall", cubic_x, linear_y),
                ("two cubic walls", cubic_x, cubic_y),
            ), grid_align in (center_align, edge_align)
        @testset "$wall, $grid_align" begin
            @named pdesys = PDESystem(
                [eq], [u(0, x, y) ~ 1.0, lower_x, u(t, 1, y) ~ 1.0, lower_y, u(t, x, 1) ~ 1.0],
                domains, [t, x, y], [field]
            )
            disc = MOLFiniteDifference([x => g, y => g], t; grid_align, advection_scheme = WENOScheme())
            grid = get_discrete(pdesys, disc)
            prob = discretize(pdesys, disc; analytic)
            sol = solve(prob, Rodas5P(); abstol = 1.0e-10, reltol = 1.0e-10, wrap = Val(false))
            @test successful_retcode(sol)
            @test sol.t[end] == 0.1
            vals = sol[grid[field]][end]
            @test all(isfinite, vals)
            @test maximum(abs, vals .- 1.0) < 1.0e-12
        end
    end
end

weno_open_wall(y) = iszero(y) ? throw(DomainError(y, "open wall excludes zero")) : 1.0
@register_symbolic weno_open_wall(y)

# Sampled data that covers every face node but not the corner
const WENO_SAMPLED_WALL = linear_interpolation([0.01, 1.0], [1.0, 1.0])
weno_sampled_wall(y) = WENO_SAMPLED_WALL(y)
@register_symbolic weno_sampled_wall(y)
weno_sampled_wall(t, y) = WENO_SAMPLED_WALL(y)
@register_symbolic weno_sampled_wall(t, y)

@testset "WENO mixed-diffusion corners with unavailable wall data" begin
    @parameters t x y p
    @variables u(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    field = u(t, x, y)
    laplacian = Dx(Dx(field)) + Dy(Dy(field))
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    g = [0.0, 0.09, 0.21, 0.37, 0.51, 0.68, 0.81, 0.91, 1.0]
    analytic = Dict(field => ((p, t, x, y) -> 1.0))
    direct_x = u(t, 0, y) ~ 1.0
    direct_y = u(t, x, 0) ~ 1.0
    open_x = u(t, 0, y) ~ weno_open_wall(y)
    open_y = u(t, x, 0) ~ weno_open_wall(x)
    # Without the mixed term the corners are only returned and take the wall data; with it
    # they are read by the stencils.
    singular_x = u(t, 0, y) ~ log1p(expm1(t + y)) / (t + y)
    singular_y = u(t, x, 0) ~ log1p(expm1(t + x)) / (t + x)
    sampled_x = u(t, 0, y) ~ weno_sampled_wall(y)
    moving_x = u(t, 0, y) ~ weno_sampled_wall(t, y)
    moving_y = u(t, x, 0) ~ weno_sampled_wall(t, x)
    for (wall, lower_x, lower_y, ps) in (
                ("time-dependent pivot", (y + t) * u(t, 0, y) ~ y + log1p(expm1(t)), direct_y, []),
                ("parameter-dependent pivot", (y + p) * u(t, 0, y) ~ y + log1p(expm1(p)), direct_y, [p => 0.0]),
                ("open wall", open_x, direct_y, []),
                ("two open walls", open_x, open_y, []),
                ("direct walls", direct_x, direct_y, []),
                ("singular in time at the corner", singular_x, direct_y, []),
                ("two walls singular in time at the corner", singular_x, singular_y, []),
                ("sampled wall", sampled_x, direct_y, []),
                ("sampled time-dependent wall", moving_x, direct_y, []),
                ("two sampled time-dependent walls", moving_x, moving_y, []),
            ), grid_align in (center_align, edge_align), cross in (0.8, 0.0)
        eq = Dt(field) ~ iszero(cross) ? laplacian : laplacian + cross * Dx(Dy(field))
        @testset "$wall, $grid_align, cross=$cross" begin
            @named pdesys = PDESystem(
                [eq], [u(0, x, y) ~ 1.0, lower_x, u(t, 1, y) ~ 1.0, lower_y, u(t, x, 1) ~ 1.0],
                domains, [t, x, y], [field], ps
            )
            disc = MOLFiniteDifference([x => g, y => g], t; grid_align, advection_scheme = WENOScheme())
            grid = get_discrete(pdesys, disc)
            ode = discretize(pdesys, disc; analytic)
            rhs = similar(ode.u0)
            ode.f(rhs, ode.u0, ode.p, 0.0)
            @test maximum(abs, rhs) < 1.0e-10

            dae = discretize(pdesys, disc; fallback = false)
            @test dae isa DAEProblem
            residual = similar(dae.u0)
            dae.f(residual, zero(dae.du0), one.(dae.u0), dae.p, 0.0)
            @test maximum(abs, residual) < 1.0e-10

            options = (; abstol = 1.0e-10, reltol = 1.0e-10, wrap = Val(false))
            for sol in (solve(ode, Rodas5P(); options...), solve(dae; options...))
                @test successful_retcode(sol)
                @test sol.t[end] == 0.05
                @test maximum(abs, sol[grid[field]][end] .- 1.0) < 1.0e-10
            end
        end
    end
end
