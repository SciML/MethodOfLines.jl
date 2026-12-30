# [Solution Retrieval - PDESolutions](@id sol)

MethodOfLines wraps the solution of its generated `DAEProblem`, `ODEProblem`, or
`NonlinearProblem` in a PDE solution object, reshaping it and providing a convenient
interface for accessing results and interpolations. Time-dependent problems use
`PDETimeSeriesSolution`; stationary problems use `PDENoTimeSolution`.

## Solution Retrieval

For example, for a `PDESystem` such as the following:

```julia
@named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v((t, x, y))])
```

after the solve:

```julia
sol = solve(prob)
```

You can access the solutions for `u` and `v` like this:

```julia
solu = sol[u(t, x, y)]
solv = sol[v(t, x, y)]
```

Note that the result in this case will be a 3D Array, dimensions matching the order that they appear
in the argument signature of the variable. The time variable must appear either first or last in the
arguments, or an error will be thrown.

## Grid Retrieval

To access the discretized axes for the independent variables, simply index the solution with the independent variable itself:

```julia
disc_t = sol[t]
disc_x = sol[x]
disc_y = sol[y]
```

## Interpolations

To access an interpolation of the solution, call the `sol` object:

```julia
#Interpolated solution of `u` at t = 0.4, x = 1.7, y = 2.6
u_interp = sol(0.4, 1.7, 2.6, dv = u(t, x, y))
```

To retrieve an interpolation in all dependent variables as a vector, leave off the `dv` argument.
Be sure to supply a value for every independent variable in the order that they appear in `sol.ivs`. The vector is in the order of `sol.dvs`.

```julia
uv_interp = sol(0.4, 1.7, 2.6)
```

## Stepping with the integrator interface

`init` and `step!` do not wrap the solution they accumulate: `integ.sol` is the plain `DAESolution`
(or `ODESolution`), which knows only the discretized unknowns, so `integ.sol[u(t, x, y)]` and
`integ.sol[x]` throw `Symbol ... is not present in the system`. Wrap the accumulated solution
with `SciMLBase.wrap_sol` whenever the PDE-level interface is wanted:

```julia
integ = init(prob)
step!(integ, 0.1, true)

sol = SciMLBase.wrap_sol(integ.sol)
sol[u(t, x, y)]   # the saved states so far, as an array over time and the grid
sol[x]
```

The wrapped fields hold the states saved up to that point and are not updated by further steps, so
call `wrap_sol` again after stepping and discard the earlier wrapper.

## Original solution

The original solver solution is stored in `sol.original_sol`.

To avoid wrapping entirely, use the `wrap` keyword argument to `solve`:

```julia

sol = solve(prob; wrap = Val(false))
```

```
> typeof(sol)
DAESolution
```

This is useful where speed is important, but the shape of the solution is not.

## Differentiation

`sol[u(t, x)]`, `sol[u(t, x), inds...]` and `sol(t, x; dv)` differentiate in reverse mode through `solve`, with SciMLSensitivity loaded, and so do their stationary forms, `sol[u(x)]` and `sol(x; dv)`. For a system with parameters `α` and `β`, a target array `data` and a starting vector `p0`:

```julia
using SciMLSensitivity, DifferentiationInterface, Mooncake
using SymbolicIndexingInterface: setp_oop

const U = u(t, x)
set_p = setp_oop(prob, [α, β])
loss(p) = sum(abs2, solve(remake(prob; p = set_p(prob, p)); saveat = 0.1)[U] .- data)
gradient(loss, AutoMooncake(), p0)
```

Symbolic expressions cannot be built inside a differentiated function, so `U` is a constant and `setp_oop` stands in for a symbolic map in `remake`. With Mooncake, `setp_oop` needs ModelingToolkitBase 1.86.4 or later. `AutoZygote()` works as well, and with fewer than about a hundred parameters forward mode, `AutoForwardDiff()`, is often faster. `sol.u` and complex-valued variables have no rule, and a gradient through them is an error. A parameter in the initial condition of a `DAEProblem` from `discretize` is not carried by `remake` unless the problem was built with `build_initializeprob = true`.
