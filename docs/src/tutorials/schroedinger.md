# Linear Complex PDEs

## Schrödinger Equation

MethodOfLines can solve linear complex PDEs like the Schrödinger equation:

```@example schro
using MethodOfLines, OrdinaryDiffEq, Plots, DomainSets, ModelingToolkit

@parameters t, x
@variables ψ(..)::Complex

Dt = Differential(t)
Dxx = Differential(x)^2

xmin = 0
xmax = 1

V(x) = 0.0

eq = [im * Dt(ψ(t, x)) ~ Dxx(ψ(t, x)) + V(x) * ψ(t, x)] # You must enclose complex equations in a vector, even if there is only one equation

ψ0 = x -> ((1 + im)/sqrt(2))*sinpi(2*x)

bcs = [ψ(0, x) => ψ0(x), # Initial condition must be marked with a => operator
    ψ(t, xmin) ~ 0,
    ψ(t, xmax) ~ 0]

domains = [t ∈ Interval(0, 1), x ∈ Interval(xmin, xmax)]

@named sys = PDESystem(eq, bcs, domains, [t, x], [ψ(t, x)])

disc = MOLFiniteDifference([x => 100], t)

prob = discretize(sys, disc)

sol = solve(prob; saveat = 0.01)

discx = sol[x]
disct = sol[t]

discψ = sol[ψ(t, x)]
anim = @animate for i in 1:length(disct)
    u = discψ[i, :]
    plot(discx, [real.(u), imag.(u)], ylim = (-1.5, 1.5), title = "t = $(disct[i])",
        xlabel = "x", ylabel = "ψ(t,x)", label = ["re(ψ)" "im(ψ)"], legend = :topleft)
end
gif(anim, "schroedinger.gif", fps = 10)
```

This linear Schrödinger equation works without a `::Complex` annotation. For
nonlinear PDE terms using `conj`, `abs2`, `real`, or `imag`, declare the field
with `::Complex` so Symbolics preserves those operations when constructing the
PDE. Complex initial conditions must be marked with a `=>` operator.

This represents the second from ground state of a particle in an infinite quantum well, try changing the potential `V(x)`, initial conditions and BCs, it is extremely interesting to see how the wave function evolves even for nonphysical combinations. Be sure to post interesting results on the discourse!

## Dirac Equation

For free evolution on the unit interval, connect the endpoints with periodic
boundary conditions. In natural units the two spinor components obey
``\partial_t u_1 = -\partial_x u_2 + m u_2`` and
``\partial_t u_2 = -\partial_x u_1 - m u_1``. The corresponding Dirac
Hamiltonian is Hermitian on periodic spinors, so the integral of
``|u_1|^2 + |u_2|^2`` is conserved.

Starting from ``u_1(0,x) = \cos(2\pi x)`` and ``u_2(0,x) = 0`` gives an
oscillatory mode of frequency ``\sqrt{(2\pi)^2 + m^2}``. Both initial
components agree at the endpoints.

```@example dirac
using MethodOfLines, OrdinaryDiffEq, DomainSets, ModelingToolkit, Plots

@parameters t, x
@variables u1(..) u2(..)  # Components of the Dirac spinor

Dt = Differential(t)
Dx = Differential(x)

m = 1.0  # Mass term

# Dirac equation in 1+1 dimensions (natural units: c = ħ = 1)
eqs = [
    Dt(u1(t, x)) ~ -Dx(u2(t, x)) + m * u2(t, x),
    Dt(u2(t, x)) ~ -Dx(u1(t, x)) - m * u1(t, x),
]

# Initial conditions
u1_0(x) = cospi(2 * x)
u2_0(x) = 0.0

xmin, xmax = 0, 1
bcs = [
    u1(0, x) ~ u1_0(x),
    u2(0, x) ~ u2_0(x),
    u1(t, xmin) ~ u1(t, xmax),
    u2(t, xmin) ~ u2(t, xmax),
]

domains = [t ∈ Interval(0, 1), x ∈ Interval(xmin, xmax)]

@named sys = PDESystem(eqs, bcs, domains, [t, x], [u1(t, x), u2(t, x)])

# The centered stencil wraps around the periodic grid.
centered(values, _, _, _, dx) = (values[3] - values[1]) / (2 * dx)
scheme = FunctionalScheme{3, 0}(centered, [], []; name = "Centered difference")
disc = MOLFiniteDifference([x => 100], t; advection_scheme = scheme, should_transform = false)
prob = discretize(sys, disc)
sol = solve(prob; saveat = 0.01, abstol = 1.0e-9, reltol = 1.0e-9)

discx = sol[x]
disct = sol[t]
disc_u1 = sol[u1(t, x)]
disc_u2 = sol[u2(t, x)]

anim = @animate for i in 1:length(disct)
    plot(
        discx, [disc_u1[i, :], disc_u2[i, :]]; ylim = (-1, 1), title = "t = $(disct[i])",
        xlabel = "x", ylabel = "Spinor components", label = ["u₁" "u₂"], legend = :topleft
    )
end
gif(anim, "dirac_equation.gif"; fps = 10)
```
