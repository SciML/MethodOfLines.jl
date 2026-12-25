using ModelingToolkit, MethodOfLines, DomainSets, OrdinaryDiffEq, Test
using ModelingToolkit: t_nounits as t, D_nounits as Dt

# Manufactured field u = exp(-t) sin(x) sin(y) and coefficient c = 1 + cos(x)/2.
# The divergence-form operator L = Dx(c Dy(u)) + Dy(c Dx(u)) expands to
# L = exp(-t) * (2 cos(y) (1 + cos(x)/2) cos(x) - (1/2) cos(y) sin(x)^2),
# so Dt(u) = L + f with f = Dt(u) - L. These expressions are independent of
# the discretizer.
analytic_u(τ, ξ, η) = exp(-τ) * sin(ξ) * sin(η)
function analytic_L(τ, ξ, η)
    return exp(-τ) * (
        2 * cos(η) * (1 + cos(ξ) / 2) * cos(ξ) - (1 / 2) * cos(η) * sin(ξ)^2
    )
end
analytic_f(τ, ξ, η) = -analytic_u(τ, ξ, η) - analytic_L(τ, ξ, η)

function count_zero_time_eqs(sys)
    eqs = filter(e -> occursin("Differential(t", string(e)), equations(sys))
    zero_rhs = count(
        e -> endswith(string(e), " ~ 0") && count("(u(t))[", string(e)) == 1, eqs
    )
    return length(eqs), zero_rhs
end

@testset "Divergence-form mixed derivatives are not dropped" begin
    @parameters x y
    @variables u(..)
    Dx, Dy = Differential(x), Differential(y)
    U = u(t, x, y)
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 2π), y ∈ Interval(0.0, 2π)]
    periodic = [
        u(0, x, y) ~ sin(x) * sin(y),
        u(t, 0, y) ~ u(t, 2π, y),
        u(t, x, 0) ~ u(t, x, 2π),
    ]
    disc = MOLFiniteDifference([x => 2π / 4, y => 2π / 4], t)

    @named p_div = PDESystem([Dt(U) ~ Dx(x * Dy(U))], periodic, domains, [t, x, y], [U])
    sys_div, _ = symbolic_discretize(p_div, disc)
    n_div, z_div = count_zero_time_eqs(sys_div)
    @test n_div > 0
    @test z_div == 0

    @named p_exp = PDESystem(
        [Dt(U) ~ x * Dx(Dy(U)) + Dy(U)], periodic, domains, [t, x, y], [U]
    )
    sys_exp, _ = symbolic_discretize(p_exp, disc)
    n_exp, z_exp = count_zero_time_eqs(sys_exp)
    @test n_exp > 0
    @test z_exp == 0
end

@testset "Manufactured anisotropic diffusion, periodic BCs" begin
    @parameters x y
    @variables u(..)
    Dx, Dy = Differential(x), Differential(y)
    U = u(t, x, y)
    c = 1 + cos(x) / 2
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 2π), y ∈ Interval(0.0, 2π)]
    periodic = [
        u(0, x, y) ~ analytic_u(0, x, y),
        u(t, 0, y) ~ u(t, 2π, y),
        u(t, x, 0) ~ u(t, x, 2π),
    ]
    @named pdesys = PDESystem(
        [Dt(U) ~ Dx(c * Dy(U)) + Dy(c * Dx(U)) + analytic_f(t, x, y)],
        periodic, domains, [t, x, y], [U]
    )
    disc = MOLFiniteDifference([x => 2π / 16, y => 2π / 16], t)
    sol = solve(discretize(pdesys, disc); abstol = 1.0e-8, reltol = 1.0e-8)
    numeric = sol[U][end, :, :]
    exact = [analytic_u(0.1, xi, yi) for xi in sol[x], yi in sol[y]]
    err = maximum(abs, numeric .- exact)
    # Second-order mixed differences on dx = 2π/16 have truncation error O(dx^2) ≈ 0.15.
    # Dropping the cross terms leaves an O(1) residual of the manufactured operator.
    @test err < 0.15
end

@testset "Manufactured anisotropic diffusion, should_transform = false" begin
    @parameters x y
    @variables u(..)
    Dx, Dy = Differential(x), Differential(y)
    U = u(t, x, y)
    c = 1 + cos(x) / 2
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 2π), y ∈ Interval(0.0, 2π)]
    dirichlet = [
        u(0, x, y) ~ analytic_u(0, x, y),
        u(t, 0, y) ~ analytic_u(t, 0, y),
        u(t, 2π, y) ~ analytic_u(t, 2π, y),
        u(t, x, 0) ~ analytic_u(t, x, 0),
        u(t, x, 2π) ~ analytic_u(t, x, 2π),
    ]
    @named pdesys = PDESystem(
        [Dt(U) ~ Dx(c * Dy(U)) + Dy(c * Dx(U)) + analytic_f(t, x, y)],
        dirichlet, domains, [t, x, y], [U]
    )
    disc = MOLFiniteDifference([x => 2π / 16, y => 2π / 16], t; should_transform = false)
    sol = solve(discretize(pdesys, disc); abstol = 1.0e-8, reltol = 1.0e-8)
    numeric = sol[U][end, :, :]
    exact = [analytic_u(0.1, xi, yi) for xi in sol[x], yi in sol[y]]
    err = maximum(abs, numeric .- exact)
    @test err < 0.15
end

@testset "Unexpandable registered coefficient throws" begin
    @parameters x y
    @variables u(..)
    Dx, Dy = Differential(x), Differential(y)
    U = u(t, x, y)
    @register_symbolic cfun(x)
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 2π), y ∈ Interval(0.0, 2π)]
    periodic = [
        u(0, x, y) ~ sin(x) * sin(y),
        u(t, 0, y) ~ u(t, 2π, y),
        u(t, x, 0) ~ u(t, x, 2π),
    ]
    @named pdesys = PDESystem(
        [Dt(U) ~ Dx(cfun(x) * Dy(U))], periodic, domains, [t, x, y], [U]
    )
    err = try
        symbolic_discretize(pdesys, MOLFiniteDifference([x => 2π / 4, y => 2π / 4], t))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("could not be discretized", sprint(showerror, err))
end
