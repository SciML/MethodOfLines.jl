using ModelingToolkit, MethodOfLines, LinearAlgebra, OrdinaryDiffEq, Test
using DomainSets
using StableRNGs
using SciMLBase: successful_retcode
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

@testset "Edge-aligned WENO for inviscid Burgers at benchmark tolerances" begin
    @parameters t x
    @variables u(..)
    Dt, Dx = Differential(t), Differential(x)
    equation = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x))
    domains = [t ∈ Interval(0.0, 6.0), x ∈ Interval(0.0, 1.0)]
    discretization = MOLFiniteDifference(
        [x => 0.01], t; advection_scheme = WENOScheme(), grid_align = edge_align
    )

    for offset in (0.0, 1.0)
        exact(time, position) = (position - offset) / (1 + time)
        bcs = [u(0, x) ~ exact(0, x), u(t, 0.0) ~ exact(t, 0.0), u(t, 1.0) ~ exact(t, 1.0)]
        @named system = PDESystem(
            equation, bcs, domains, [t, x], [u(t, x)]; analytic = u(t, x) ~ exact(t, x)
        )
        prob = discretize(system, discretization; analytic = system.analytic_func)
        for (abstol, reltol, error_bound) in ((1.0e-5, 0.1, 0.01), (1.0e-6, 0.01, 0.002))
            sol = solve(
                prob, FBDF(); abstol, reltol, save_everystep = false, maxiters = 100_000,
                wrap = Val(false), timeseries_errors = false, dense_errors = false
            )
            final_error = sol.errors === nothing ? NaN : get(sol.errors, :final, NaN)
            @test successful_retcode(sol)
            @test last(sol.t) == 6.0
            @test 0 <= final_error < error_bound
        end
    end
end

@testset "Edge-aligned higher-order WENO preserves steady accuracy" begin
    @parameters t x
    @variables u(..)
    U = u(t, x)
    Dt, Dx = Differential.((t, x))
    exact(x) = 1 + 0.01 * exp(x)
    equation = Dt(U) ~ -U * Dx(U) + exact(x) * (0.01 * exp(x))
    bcs = [u(0, x) ~ exact(x), u(t, 0) ~ exact(0), u(t, 1) ~ exact(1)]
    domain = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pde = PDESystem(equation, bcs, domain, [t, x], [U])
    disc = MOLFiniteDifference(
        [x => 32], t; advection_scheme = WENOScheme(), grid_align = edge_align, approx_order = 6
    )
    sol = solve(
        discretize(pde, disc); abstol = 1.0e-10, reltol = 1.0e-10, dtmax = 0.03, saveat = 0.25,
        maxiters = 50_000
    )
    err = maximum(abs, sol[U][end, 2:(end - 1)] .- exact.(sol[x][2:(end - 1)]))
    @test successful_retcode(sol) && last(sol.t) == 1.0
    @test err < 1.0e-6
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
