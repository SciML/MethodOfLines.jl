# The corpus: each system is a function returning (; pdesys, disc, dt) where `dt` is a
# stable-enough fixed step for the short SSPRK33 solve. Sizes are chosen so mtkcompile
# stays in the minutes, not hours; "large" systems are marked in LARGE.

using ModelingToolkit, DomainSets, MethodOfLines, SciMLBase
using ModelingToolkit: Differential

include(joinpath(@__DIR__, "..", "weno", "grids.jl"))
include(joinpath(@__DIR__, "..", "weno", "problems.jl"))

const SYSTEMS = Dict{String, Function}()
# CORPUS_SCALE shrinks (or grows) the grid of the memory-heavy 2D/3D systems; it is recorded in the JSON.
const SCALE = parse(Float64, get(ENV, "CORPUS_SCALE", "1"))
scaled(n) = max(6, round(Int, n * SCALE))
const LARGE = Set(["weno_burgers1d_large", "brusselator2d_large"])

# 1D linear diffusion, Dirichlet left / Neumann right.
SYSTEMS["heat1d_dirichlet_neumann"] = function ()
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, Dx(u(t, 1.0)) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    dx = 1 / 200
    return (; pdesys, disc = MOLFiniteDifference([x => dx], t), dt = 0.2 * dx^2)
end

# 1D viscous Burgers, periodic, first-order upwind advection.
SYSTEMS["burgers1d_upwind_periodic"] = function ()
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x)) + 0.01 * Dxx(u(t, x))
    bcs = [u(0, x) ~ 1.0 + 0.25 * sinpi(x), u(t, 0.0) ~ u(t, 2.0)]
    domains = [t ∈ Interval(0.0, 0.5), x ∈ Interval(0.0, 2.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    dx = 2 / 400
    return (; pdesys, disc = MOLFiniteDifference([x => dx], t; advection_scheme = UpwindScheme()), dt = 0.1 * dx)
end

# 1D linear advection, WENO, periodic (benchmark/weno).
SYSTEMS["weno_advection1d"] = function ()
    sys = advection_system()
    n = 400
    return (; pdesys = sys.pdesys, disc = advection_discretization(sys, :uniform, n), dt = 0.2 * 2 / n)
end

# Large grid: inviscid Burgers, WENO, periodic, 4000 points.
SYSTEMS["weno_burgers1d_large"] = function ()
    sys = burgers_system()
    n = 4000
    return (; pdesys = sys.pdesys, disc = burgers_discretization(sys, :uniform, n), dt = 0.1 * 2 / n)
end

# Nonlinear diffusion with a state-dependent coefficient, Dirichlet.
SYSTEMS["nonlinear_diffusion1d"] = function ()
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    exact(t, x) = 2.0 * (1.0 + t) / (1.0 + x)^2
    eq = Dt(u(t, x)) ~ Dx(u(t, x)^(-1) * Dx(u(t, x)))
    bcs = [u(0.0, x) ~ exact(0.0, x), u(t, 0.0) ~ exact(t, 0.0), u(t, 2.0) ~ exact(t, 2.0)]
    domains = [t ∈ Interval(0.0, 0.5), x ∈ Interval(0.0, 2.0)]
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])
    dx = 0.01
    return (; pdesys, disc = MOLFiniteDifference([x => dx], t), dt = 0.1 * dx^2)
end

# 2D Brusselator, two coupled nonlinear variables, periodic in both directions.
function brusselator2d(N)
    @parameters x y t
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    ∇²(w) = Dxx(w) + Dyy(w)
    # The measured calls stay near t = 0, before the forcing switches on: its term is part of
    # the compiled right-hand side, but contributes zero there.
    forcing(x, y, t) = (((x - 0.3)^2 + (y - 0.6)^2) <= 0.1^2) * (t >= 1.1) * 5.0
    α = 10.0
    eq = [
        Dt(u(x, y, t)) ~ 1.0 + v(x, y, t) * u(x, y, t)^2 - 4.4 * u(x, y, t) +
            α * ∇²(u(x, y, t)) + forcing(x, y, t),
        Dt(v(x, y, t)) ~ 3.4 * u(x, y, t) - v(x, y, t) * u(x, y, t)^2 + α * ∇²(v(x, y, t)),
    ]
    domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 11.5)]
    bcs = [
        u(x, y, 0) ~ 22 * (y * (1 - y))^(3 / 2), v(x, y, 0) ~ 27 * (x * (1 - x))^(3 / 2),
        u(0, y, t) ~ u(1, y, t), u(x, 0, t) ~ u(x, 1, t),
        v(0, y, t) ~ v(1, y, t), v(x, 0, t) ~ v(x, 1, t),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [x, y, t], [u(x, y, t), v(x, y, t)])
    dx = 1 / N
    return (; pdesys, disc = MOLFiniteDifference([x => dx, y => dx], t; approx_order = 2), dt = 0.1 * dx^2 / α)
end
SYSTEMS["brusselator2d"] = () -> brusselator2d(scaled(32))
SYSTEMS["brusselator2d_large"] = () -> brusselator2d(scaled(64))

# 2D Gray-Scott, Neumann on all four sides, two coupled nonlinear variables.
SYSTEMS["grayscott2d_neumann"] = function ()
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    ∇²(w) = Dxx(w) + Dyy(w)
    F, k, Du, Dv = 0.04, 0.06, 2.0e-5, 1.0e-5
    eq = [
        Dt(u(t, x, y)) ~ Du * ∇²(u(t, x, y)) - u(t, x, y) * v(t, x, y)^2 + F * (1 - u(t, x, y)),
        Dt(v(t, x, y)) ~ Dv * ∇²(v(t, x, y)) + u(t, x, y) * v(t, x, y)^2 - (F + k) * v(t, x, y),
    ]
    bcs = [
        u(0, x, y) ~ 1 - exp(-100 * ((x - 0.5)^2 + (y - 0.5)^2)),
        v(0, x, y) ~ 0.25 * exp(-100 * ((x - 0.5)^2 + (y - 0.5)^2)),
        Dx(u(t, 0, y)) ~ 0, Dx(u(t, 1, y)) ~ 0, Dy(u(t, x, 0)) ~ 0, Dy(u(t, x, 1)) ~ 0,
        Dx(v(t, 0, y)) ~ 0, Dx(v(t, 1, y)) ~ 0, Dy(v(t, x, 0)) ~ 0, Dy(v(t, x, 1)) ~ 0,
    ]
    domains = [t ∈ Interval(0.0, 10.0), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y), v(t, x, y)])
    dx = 1 / scaled(40)
    return (; pdesys, disc = MOLFiniteDifference([x => dx, y => dx], t), dt = 0.1 * dx^2 / Du / 100)
end

# Third-order mixed derivative D_xxy u, Dirichlet on all sides (test/Mixed_Derivatives).
SYSTEMS["mixed_derivs2d"] = function ()
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    eq = [Dt(u(t, x, y)) ~ (Differential(x)^2 * Differential(y))(u(t, x, y))]
    bcs = [
        u(0, x, y) ~ sinpi(x + y),
        u(t, 0, y) ~ sinpi(y), u(t, 1, y) ~ sinpi(1 + y),
        u(t, x, 0) ~ sinpi(x), u(t, x, 1) ~ sinpi(x + 1),
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
    dx = 1 / 20
    return (; pdesys, disc = MOLFiniteDifference([x => dx, y => dx], t), dt = 5.0e-5)
end

# 3D linear diffusion, Dirichlet on all six faces.
SYSTEMS["heat3d_dirichlet"] = function ()
    @parameters t x y z
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dzz = Differential(z)^2
    ∇²(w) = Dxx(w) + Dyy(w) + Dzz(w)
    eq = Dt(u(t, x, y, z)) ~ ∇²(u(t, x, y, z))
    bcs = [
        u(0, x, y, z) ~ sinpi(x) * sinpi(y) * sinpi(z),
        u(t, 0, y, z) ~ 0, u(t, 1, y, z) ~ 0, u(t, x, 0, z) ~ 0,
        u(t, x, 1, z) ~ 0, u(t, x, y, 0) ~ 0, u(t, x, y, 1) ~ 0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
        z ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y, z], [u(t, x, y, z)])
    dx = 1 / scaled(14)
    return (; pdesys, disc = MOLFiniteDifference([x => dx, y => dx, z => dx], t), dt = 0.1 * dx^2 / 3)
end

# 1D staggered wave equation (rho | phi), Neumann-like row on the cell-centred variable.
SYSTEMS["staggered_wave1d"] = function ()
    @parameters t x
    @variables ρ(..) ϕ(..)
    Dt = Differential(t)
    Dx = Differential(x)
    L, a = 8.0, 5.0
    eq = [Dt(ρ(t, x)) + Dx(ϕ(t, x)) ~ 0, Dt(ϕ(t, x)) + a^2 * Dx(ρ(t, x)) ~ 0]
    bcs = [ρ(0, x) ~ exp(-x^2), ϕ(0.0, x) ~ 0.0, Dx(ρ(t, L)) ~ 0.0, ϕ(t, -L) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(-L, L)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [ρ(t, x), ϕ(t, x)])
    dx = 2L / 400
    disc = MOLFiniteDifference(
        [x => dx], t; grid_align = MethodOfLines.StaggeredGrid(), edge_aligned_var = ϕ(t, x)
    )
    return (; pdesys, disc, dt = 0.2 * dx / a)
end

# 2D Maxwell TE cavity on a Yee layout: three staggered variables.
SYSTEMS["staggered_maxwell2d"] = function ()
    @parameters t x y
    @variables Hz(..) Ex(..) Ey(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    X = (t, x, y)
    eqs = [
        Dt(Hz(X...)) ~ Dy(Ex(X...)) - Dx(Ey(X...)),
        Dt(Ex(X...)) ~ Dy(Hz(X...)),
        Dt(Ey(X...)) ~ -Dx(Hz(X...)),
    ]
    walls = [Ex(t, x, 0) ~ 0, Ex(t, x, 1) ~ 0, Ey(t, 0, y) ~ 0, Ey(t, 1, y) ~ 0]
    ics = [Hz(0, x, y) ~ cos(π * x) * cos(π * y), Ex(0, x, y) ~ 0.0, Ey(0, x, y) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(
        eqs, [ics; walls], domains, [t, x, y], [Hz(X...), Ex(X...), Ey(X...)]
    )
    dx = 1 / 30
    disc = MOLFiniteDifference(
        [x => dx, y => dx], t; grid_align = MethodOfLines.StaggeredGrid(),
        edge_aligned_var = [Hz(X...), Ex(X...) => x, Ey(X...) => y]
    )
    return (; pdesys, disc, dt = 0.2 * dx)
end

# Two-domain WENO interface (benchmark/weno), vector grids.
SYSTEMS["weno_interface1d"] = function ()
    sys = interface_system()
    n = 200
    return (; pdesys = sys.pdesys, disc = interface_discretization(sys, :uniform_vector, n), dt = 0.2 / n)
end
