# [Solving PIDEs (Integrals)](@id integral)

It is also possible to solve PIDEs with MethodOfLines.jl.

Consider the following system:

```math
 \frac{\partial}{\partial t}u(t, x)+2u(t, x)+5\frac{\partial}{\partial x}[\int_0^xu(t, x)dx]=1
```

On the domain:

```math
 t \in (0, 2)
 x \in (0, 2\pi)
```

With BCs and ICs:

```math
 u(0, x)=cos(x)
 \frac{\partial}{\partial x}u(t, 0)=0
 \frac{\partial}{\partial x}u(t, 2)=0
```

We can discretize such a system like this:

```@example pide
using MethodOfLines, ModelingToolkit, OrdinaryDiffEq, DomainSets, Plots

@parameters t, x
@variables u(..) cumuSum(..)
Dt = Differential(t)
Dx = Differential(x)
xmin = 0.0
xmax = 2.0pi

# Integral limits are defined with DomainSets.ClosedInterval
Ix = Integral(x in DomainSets.ClosedInterval(xmin, x)) # basically cumulative sum from 0 to x

eq = [
    cumuSum(t, x) ~ Ix(u(t, x)), # Note wrapping the argument to the derivative with an auxiliary variable
    Dt(u(t, x)) + 2 * u(t, x) + 5 * Dx(cumuSum(t, x)) ~ 1
]
bcs = [u(0.0, x) ~ cos(x), Dx(u(t, xmin)) ~ 0.0, Dx(u(t, xmax)) ~ 0]

domains = [t ∈ Interval(0.0, 2.0), x ∈ Interval(xmin, xmax)]

@named pde_system = PDESystem(eq, bcs, domains, [t, x], [u(t, x), cumuSum(t, x)])

order = 2
discretization = MOLFiniteDifference([x => 30], t)

prob = MethodOfLines.discretize(pde_system, discretization)
sol = solve(prob; saveat = 0.1);

solu = sol[u(t, x)]

plot(sol[x], transpose(solu))
```

## Integrating from a point to the upper boundary

For a spatial domain `[0, 1]`, the following equation uses an upper running integral.
With the initial condition `u(0, x) ~ 1`, its exact solution is `u(t, x) = 1`.

```julia
Ix_to_upper = Integral(x in DomainSets.ClosedInterval(x, 1.0))
eq = Differential(t)(u(t, x)) + Ix_to_upper(u(t, x)) ~ 1 - x
```

Use `ClosedInterval(x, xmax)` with the bare spatial variable `x` and the constant
physical upper boundary `xmax`. The integrand must be a single dependent field
called with every independent variable in the order declared in the PDE, as in
`u(t, x)`. This form is supported in one-dimensional transient PDE equations
on center- and edge-aligned grids. Open or half-open intervals, compound
integrands, fixed arguments, time-only fields, staggered grids, and upper running
integrals in boundary or initial conditions are rejected.
Use the domain's own upper endpoint as written. For a rational upper endpoint, use
exact endpoints in the domain, for example `Interval(0, 1//3)`.
An equation with an upper running integral cannot also refer to a field at a fixed
time or spatial coordinate, such as `u(0, x)` or `u(t, xmax)`.

To take a spatial derivative of an upper running integral, define it in a separate
equation such as `I(t, x) ~ Ix_to_upper(u(t, x))` and differentiate `I(t, x)`.
Upper-integral assembly grows quadratically with grid size, so for large grids use
a lower running integral in the reflected coordinate `y = xmax - x`.

A whole-domain integral binds to a variable that does not carry the integration axis.
`I(t, x) ~ Ix(u(t, x))` is not substituted.

```julia
using MethodOfLines, ModelingToolkit, DomainSets, OrdinaryDiffEq, Plots

@parameters t, x
@variables integrand(..) I(..)
xmin = 0.0
xmax = 2.0 * pi

Ix = Integral(x in DomainSets.ClosedInterval(xmin, xmax))

eqs = [I(t) ~ Ix(integrand(t, x))
       integrand(t, x) ~ t * cos(x)]

bcs = [I(0) ~ 0.0,
    integrand(0, x) ~ 0.0]

domains = [t ∈ Interval(0.0, 1.0),
    x ∈ Interval(xmin, xmax)]

@named pde_system = PDESystem(eqs, bcs, domains, [t, x], [integrand(t, x), I(t)])

disc = MOLFiniteDifference([x => 120], t)

prob = discretize(pde_system, disc)

sol = solve(prob)

plot(sol[t], sol[I(t)])
```
