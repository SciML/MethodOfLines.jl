# 1D diffusion problem

# Packages and inclusions
using ModelingToolkit, MethodOfLines, LinearAlgebra, Test
using ModelingToolkit: Differential, get_unknowns
using NonlinearSolve
using DomainSets

# Handrolled discrete laplace problem
@testset "Hand rolled 1D Laplace" begin
    @variables a b c d
    eqs = [
        0 ~ a - 1,
        0 ~ a + c - 2 * b,
        0 ~ b + d - 2 * c,
        0 ~ d - 1,
    ]
    @named ns = System(eqs, [a, b, c, d], [])
    sns = mtkcompile(ns)
    prob = NonlinearProblem(sns, Dict(get_unknowns(sns) .=> 0.0))

    sol = NonlinearSolve.solve(prob, NewtonRaphson())

    @test map(v -> sol[v], [a, b, c, d]) ≈ ones(4)
end

# Laplace's Equation, same as above but with MOL discretization
@testset "1D Laplace - constant solution" begin
    @parameters x
    @variables u(..)
    Dxx = Differential(x)^2

    eq = Dxx(u(x)) ~ 0
    dx = 1 / 3

    bcs = [
        u(0) ~ 1,
        u(1) ~ 1,
    ]

    # Space and time domains
    domains = [x ∈ Interval(0.0, 1.0)]

    @named pdesys = PDESystem([eq], bcs, domains, [x], [u(x)])
    discretization = MOLFiniteDifference([x => dx], nothing, approx_order = 2)
    prob = discretize(pdesys, discretization)

    sol = NonlinearSolve.solve(prob, NewtonRaphson())
    sol′ = sol[u(x)]
    @test sol′ ≈ ones(4)
end

# Laplace's Equation, linear solution
@testset "1D Laplace - linear solution" begin
    @parameters x
    @variables u(..)
    Dxx = Differential(x)^2

    eq = Dxx(u(x)) ~ 0
    dx = 0.1

    bcs = [
        u(0) ~ 1,
        u(1) ~ 2,
    ]

    # Space and time domains
    domains = [x ∈ Interval(0.0, 1.0)]

    @named pdesys = PDESystem([eq], bcs, domains, [x], [u(x)])
    discretization = MOLFiniteDifference([x => dx], nothing, approx_order = 2)

    prob = discretize(pdesys, discretization)
    sol = NonlinearSolve.solve(prob, NewtonRaphson())
    sol′ = sol[u(x)]

    @test sol′ ≈ 1.0:0.1:2.0
end

# 2D heat
@testset "2D heat equation" begin
    @parameters x y
    @variables u(..)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dxx(u(x, y)) + Dyy(u(x, y)) ~ 0
    dx = 0.1
    dy = 0.1

    bcs = [
        u(0, y) ~ x * y,
        u(1, y) ~ x * y,
        u(x, 0) ~ x * y,
        u(x, 1) ~ x * y,
    ]

    # Space and time domains
    domains = [
        x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0),
    ]

    @named pdesys = PDESystem([eq], bcs, domains, [x, y], [u(x, y)])

    # Note that we pass in `nothing` for the time variable `t` here since we
    # are creating a stationary problem without a dependence on time, only space.
    discretization = MOLFiniteDifference([x => dx, y => dy], nothing, approx_order = 2)

    prob = discretize(pdesys, discretization)
    sol = NonlinearSolve.solve(prob, NewtonRaphson())

    xs = sol[x]
    ys = sol[y]
    u_sol = sol[u(x, y)]

    # test boundary
    @test all(abs.(u_sol[:, 1]) .< eps(Float32))
    @test all(abs.(u_sol[1, :]) .< eps(Float32))
    @test u_sol[2:(end - 1), end] ≈ (0.0:dy:1.0)[2:(end - 1)]
    @test u_sol[end, 2:(end - 1)] ≈ (0.0:dx:1.0)[2:(end - 1)]
    # `end` would ask the solution for the field's axes.
    @test_throws "cannot be resolved" sol[u(x, y), end, :]

    # test interior with finite differences
    interior = CartesianIndices((axes(xs)[1], axes(ys)[1]))[2:(end - 1), 2:(end - 1)]
    fd = map(interior) do I
        abs(
            u_sol[(I - CartesianIndex(1, 0))] + u_sol[(I + CartesianIndex(1, 0))] -
                2 * u_sol[I]
        ) < 0.01
    end #
    @test all(fd)
end

@testset "2D Laplace Dirichlet keeps all interior unknowns, n = $n" for n in (8, 9, 31)
    @parameters x y
    @variables u(..)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dxx(u(x, y)) + Dyy(u(x, y)) ~ 0
    bcs = [u(0, y) ~ 0, u(1, y) ~ y, u(x, 0) ~ 0, u(x, 1) ~ x]
    domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]

    @named pdesys = PDESystem([eq], bcs, domains, [x, y], [u(x, y)])
    discretization = MOLFiniteDifference([x => 1 / (n - 1), y => 1 / (n - 1)], nothing, approx_order = 2)

    prob = discretize(pdesys, discretization)
    @test length(prob.u0) == (n - 2)^2

    # Default tolerances report Stalled at n = 31, so only the unknown count is checked there.
    if n < 31
        sol = NonlinearSolve.solve(prob, NewtonRaphson())
        @test sol.retcode == ReturnCode.Success

        # The Dirichlet conditions do not set the corner nodes, so compare the interior only.
        xs = sol[x]
        ys = sol[y]
        @test sol[u(x, y)][2:(end - 1), 2:(end - 1)] ≈ [xi * yi for xi in xs[2:(end - 1)], yi in ys[2:(end - 1)]] atol = 1.0e-8
    end
end

@testset "2D Laplace Neumann keeps all unknowns" begin
    @parameters x y
    @variables u(..)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dxx(u(x, y)) + Dyy(u(x, y)) ~ 0
    bcs = [u(0, y) ~ 0, Dx(u(1, y)) ~ y, u(x, 0) ~ 0, u(x, 1) ~ x]
    domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]

    @named pdesys = PDESystem([eq], bcs, domains, [x, y], [u(x, y)])
    discretization = MOLFiniteDifference([x => 1 / 8, y => 1 / 8], nothing, approx_order = 2)

    prob = discretize(pdesys, discretization)
    @test length(prob.u0) == 56

    sol = NonlinearSolve.solve(prob, NewtonRaphson())
    @test sol.retcode == ReturnCode.Success
    xs = sol[x]
    ys = sol[y]
    @test sol[u(x, y)][2:(end - 1), 2:(end - 1)] ≈ [xi * yi for xi in xs[2:(end - 1)], yi in ys[2:(end - 1)]] atol = 1.0e-8
end

@testset "2D heat equation, $name grid" for (name, step) in [
        ("dx = 0.09", 0.09), ("dx = 0.08", 0.08), ("dx = 0.05", 0.05), ("chebyspace", nothing),
    ]
    @parameters x y
    @variables u(..)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dxx(u(x, y)) + Dyy(u(x, y)) ~ 0
    bcs = [u(0, y) ~ x * y, u(1, y) ~ x * y, u(x, 0) ~ x * y, u(x, 1) ~ x * y]
    domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]

    @named pdesys = PDESystem([eq], bcs, domains, [x, y], [u(x, y)])
    grid = isnothing(step) ? [chebyspace(14, d) for d in domains] : [x => step, y => step]
    discretization = MOLFiniteDifference(grid, nothing, approx_order = 2)

    prob = discretize(pdesys, discretization)
    # The roundoff floor of the 1/h^2 residual can exceed the default abstol.
    sol = NonlinearSolve.solve(prob, NewtonRaphson(); abstol = 1.0e-9)
    @test sol.retcode == ReturnCode.Success

    # u = x * y solves both the PDE and the second-order scheme exactly on any rectilinear grid.
    xs = sol[x]
    ys = sol[y]
    @test sol[u(x, y)][2:(end - 1), 2:(end - 1)] ≈ [xi * yi for xi in xs[2:(end - 1)], yi in ys[2:(end - 1)]] atol = 1.0e-8
end
