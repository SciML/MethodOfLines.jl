# [Discretization](@id molfd)

```julia
struct MOLFiniteDifference{G} <: AbstractEquationSystemDiscretization
    dxs::Any
    time::Any
    approx_order::Int
    advection_scheme::Any
    grid_align::G
    should_transform::Bool
    useIR::Bool
    callbacks::Any
    kwargs::Any
end
```

```julia
eq = [your system of equations, see examples for possibilities]
bcs = [your boundary conditions, see examples for possibilities]

domain = [your domain, a vector of Intervals i.e. x ∈ Interval(x_min, x_max)]

@named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

discretization = MOLFiniteDifference(dxs,
                                      <your choice of continuous variable, usually time>;
                                      advection_scheme = <UpwindScheme(), WENOScheme() or HermiteScheme()>,
                                      approx_order = <Order of derivative approximation, starting from 2>,
                                      grid_align = <your grid type choice>,
                                      should_transform = <Whether to automatically transform the PDESystem (see below)>)
prob = discretize(pdesys, discretization)
```
Where `dxs` is a vector of pairs of parameters to the grid step in this dimension, i.e. `[x=>0.2, y=>0.1]`. If the value given for a dimension is a subtype of `Integer`, the domain for that variable will be discretized in to that integer number of equally spaced points.

For a non-uniform rectilinear grid, replace any or all of the step sizes with the grid you'd like to use with that variable, must be an `AbstractVector` but not an `AbstractRange`. See [Non-Uniform Rectilinear Grids](nonuniform.md) and the [WENO tutorial](@ref weno_tutorial) for worked examples.

Note that the second argument to `MOLFiniteDifference` is optional, all parameters can be discretized if all required boundary conditions are specified.

Currently, implemented options for `advection_scheme` are `UpwindScheme()`, `WENOScheme()` and `HermiteScheme()`, defaults to upwind. See [advection schemes](@ref adschemes) for more information, the [WENO tutorial](@ref weno_tutorial) for a worked comparison of the first two, and [Hermite finite differences](@ref hermite_scheme) for `HermiteScheme()`.

Currently supported options are `grid_align`: `center_align` and `edge_align`. Edge align will give better accuracy with Neumann boundary conditions. Defaults to `center_align`.

`center_align`: naive grid, starting from lower boundary, ending on upper boundary with step of `dx`

`edge_align`: offset grid, set halfway between the points that would be generated with center_align, with extra points at either end that are above and below the supremum and infimum by `dx/2`. This improves accuracy for Neumann BCs.

`should_transform`: Whether to automatically transform the system to make it compatible with MethodOfLines where possible, defaults to true. If your system has no mixed derivatives, all derivatives are purely of a dependent variable i.e. `Dx(u_aux(t,x))` not `Dx(v(t,x)*u(t,x))`, excepting nonlinear and spherical Laplacians for which this holds for the innermost derivative argument, and no expandable derivatives, this can be set to false for better discretization performance at the cost of generality, if you perform these transformations yourself.

When an auxiliary variable represents a normal derivative, automatic transformation can infer an incorrect boundary condition from the Dirichlet trace of the original variable alone. Transform the system manually when you need to specify boundary data for that auxiliary variable.

MethodOfLines generates the interior of each PDE as a single symbolic array equation over slices of the discretized variables, e.g. `D(u[2:n-1]) - (u[1:n-2] .- 2u[2:n-1] .+ u[3:n]) ./ dx^2 ~ 0`. This keeps the number of symbolic equations independent of the grid resolution and therefore scales better during symbolic processing of the `System`. Patterns without a slice representation automatically fall back to pointwise scalar equations for the affected equation.

Any unrecognized keyword arguments are passed to the generated problem constructor; see the [ModelingToolkit problem documentation](https://docs.sciml.ai/ModelingToolkit/stable/API/problems/#Dynamical-systems) for available options.

## Problem types

`discretize` returns a `DAEProblem` for a time-dependent system:

```julia

disc = MOLFiniteDifference([x => n], t)
prob = discretize(pdesys, disc)
sol = solve(prob)
```

MethodOfLines emits residuals of the form `D(u) - f ~ 0`, which are already in
implicit-DAE form. Building a `DAEProblem` therefore needs no `mtkcompile`, and the array
equations survive at the `System` level — isolating the derivative for an `ODEProblem`
is structural simplification, and it scalarizes them. ModelingToolkit's residual code
generation expands one entry per unknown, so `discretize` time and the first-call
compile of `prob.f` grow with the resolution
([MethodOfLines.jl#691](https://github.com/SciML/MethodOfLines.jl/issues/691);
[ModelingToolkit.jl#5139](https://github.com/SciML/ModelingToolkit.jl/issues/5139)).
Calling `solve(prob)` lets OrdinaryDiffEq select its default DAE algorithm.

`discretize` passes keyword arguments such as `fuse_broadcasts` through to ModelingToolkit's
code generation. With a Symbolics release that supports it, `fuse_broadcasts = true` generates each array expression of the residual
as one fused broadcast, which lowers the cost of every call of `prob.f` but makes the first
call compile much longer. It is off by default, so that a short solve does not pay for it.
On the two-dimensional Brusselator at `dx = 1/8` it measured as follows (Julia 1.12.1,
ModelingToolkit 11.47.0, Symbolics 7.49.0, SymbolicUtils 4.56.4):

| `fuse_broadcasts` | first `prob.f` call | `prob.f` per call | allocations per call |
|:----------------- | -------------------:| -----------------:| --------------------:|
| `false` (default) | 3.5 s               | 168 μs            | 1494                 |
| `true`            | 12.9 s (7.9 GiB)    | 11 μs             | 81                   |

The extra compile time was about the same, 10 to 13 s, at `dx = 1/4`, `1/8` and `1/16`, since
it depends on the form of the equations and not the number of grid points. Pass
`fuse_broadcasts = true` when the compiled residual is reused for many evaluations, more than
about 60,000 in total for the Brusselator at `dx = 1/8` (the extra 9.4 s divided by the
157 μs saved per call), and leave it off otherwise.

With ModelingToolkitBase 1.85.1 or later, `sparse = true` is another of these keywords.
ModelingToolkit then works out which entries of the Jacobian can be nonzero, and the solver stores
and factorizes a sparse matrix instead of a dense one. The solution is the same up to the
tolerances. Earlier releases miss most of these entries, and the solve stops with the return code
`InitialFailure`. Time per solve after the first one (Julia 1.13.4, ModelingToolkitBase 1.85.5,
OrdinaryDiffEqBDF 2.7.1, default solver, `abstol = reltol = 1e-6`):

| problem                                  | unknowns | default | `sparse = true` |
|:-----------------------------------------| --------:| -------:| ---------------:|
| heat equation, 51 points                 |       51 |  0.9 ms |          0.5 ms |
| heat equation, 401 points                |      401 |   33 ms |          2.9 ms |
| heat equation, 32 × 32                   |     1024 |  0.34 s |           65 ms |
| heat equation, 64 × 64                   |     4096 |    11 s |          0.29 s |
| [Brusselator](@ref brusselator), 32 × 32 |     2048 |    17 s |           2.0 s |

The first solve in a session compiles longer: for the 32 × 32 heat equation it takes 19 s
instead of 13 s. So a single solve gains from a few thousand unknowns on, and a fit with
hundreds of solves from a few hundred:

```julia
prob = discretize(pdesys, disc; sparse = true)
```

`initializealg` defaults to `BrownFullBasicInit()`, chosen only when the discretized
system's initialization equations are ones that algorithm preserves.

A few systems cannot be posed as a first-order DAE: those second order in time, and those
whose initialization equations `BrownFullBasicInit` would not honour. They fall back to
`mtkcompile` plus an `ODEProblem`, which scalarizes the array equations at the `System`
level. Pass `fallback = false` to `discretize` to make that an error instead.

Time-independent systems have no derivative to keep implicit, and discretize to a
`NonlinearProblem`.

The solution is a `PDETimeSeriesSolution` in every case, indexed and interpolated by the
`PDESystem`'s own variables: `sol[u(t, x)]`, `sol(t, x)`.

## Explicit Runge–Kutta methods and other problem types

Explicit Runge–Kutta methods such as `Tsit5()` and `SSPRK54()` solve `ODEProblem`s, not
the `DAEProblem` returned by `discretize`. To use one, start from `symbolic_discretize`,
which returns the discretized system and the time span, then compile the system into an
`ODEProblem`:

```julia
sys, tspan = symbolic_discretize(pdesys, disc)

# an ODEProblem needs `D(x) = f(x)`, so compile first
prob = ODEProblem(mtkcompile(sys), nothing, tspan)
sol = solve(prob, Tsit5())
```

The discretized system also carries the time span itself, so `tspan` can be left out and
the problem still spans the `PDESystem`'s time domain:

```julia
prob = ODEProblem(mtkcompile(sys), nothing)
```

Note that `mtkcompile` scalarizes the array equations at the `System` level, so this path
gives up the symbolic-equation-count benefit of the array form (both paths expand the
residual one entry per unknown; see
[ModelingToolkit.jl#5139](https://github.com/SciML/ModelingToolkit.jl/issues/5139)).
Prefer `discretize` unless you specifically need an `ODEProblem` or an explicit
time-stepping method.

## [Migrating to v1](@id migrating-to-v1)

- `discretize` returns a `DAEProblem` rather than an `ODEProblem` for time-dependent
  systems. Call `solve(prob)` to use the default DAE algorithm. Explicit Runge–Kutta
  methods like `Tsit5()` require the compiled `ODEProblem` path above. Solution indexing
  is unchanged.
- Discretization strategy options were removed. MethodOfLines always uses array-form
  equations with automatic pointwise fallback for unsupported patterns.
- To construct the pre-v1 compiled `ODEProblem`, use `symbolic_discretize` plus
  `mtkcompile` as above.
