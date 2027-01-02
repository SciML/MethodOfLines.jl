# [Advection Schemes](@id adschemes)

Used as a keyword argument `advection_scheme` to `MOLFiniteDifference`.

For a complete worked example comparing the schemes on steep-gradient problems, including non-uniform grids, see the [WENO tutorial](@ref weno_tutorial).

## Upwind Scheme

```julia
UpwindScheme(approx_order = 1)
```

Changes the direction of the stencil based on the sign of the coefficient of the odd order derivative to be discretized. Scheme order can be increased by changing the `approx_order` argument. For more information, see [Wikipedia](https://en.wikipedia.org/wiki/Upwind_scheme).

## WENO Scheme of Jiang and Shu

```julia
WENOScheme(; epsilon = 1e-6)
```

A more stable scheme, 5th order accurate, which is a weighted sum of several different schemes, weighted based on the curvature of the solution at the point in question. More stable and tolerant of discontinuities, at the cost of solve complexity.

`epsilon` is a quantity used to prevent vanishing denominators in the scheme, defaults to `1e-6`. Problems with a lower magnitude solution will benefit from a smaller value.

Problems which require this scheme may also benefit from a [Strong-Stability-Preserving (SSP) solver](https://docs.sciml.ai/DiffEqDocs/stable/solvers/ode_solve/#Explicit-Strong-Stability-Preserving-Runge-Kutta-Methods-for-Hyperbolic-PDEs-(Conservation-Laws)).

Problems with first order derivatives which multiply one another will need to use this scheme over the upwind scheme.

Supports only first order derivatives, other odd order derivatives are unsupported with this scheme.

On a uniform grid with a single prescribed inflow value and the default `approx_order`, the inflow extrapolation stencil needs at least six grid points. The two outflow padding points use only interior samples, so short grids can reduce the degree of the extrapolation polynomial.

Nonuniform grids are supported: when a grid vector is supplied for a spatial variable, a node-centered nonuniform WENO-5 reconstruction (4th order accurate in smooth regions) is used, with one-sided reconstructions at physical boundaries. See the [WENO tutorial](@ref weno_tutorial) for a worked example.

In 2D, WENO also fills the corners of the returned grid. With a mixed spatial derivative, whose stencils read the corners, they are extrapolated along the adjoining wall, and boundary data is not evaluated at the corner. Without one, a corner takes the value of an order-zero condition of an adjoining wall, imposed on the interpolant at the physical corner on edge-aligned grids. This needs order-zero conditions on both walls and boundary bands one node wide. At least one condition must be linear in the field, have a finite nonzero number as its coefficient at the corner, and evaluate to a finite value there at the initial time, using the parameter values of the `PDESystem`; otherwise the corner is extrapolated as well. Data that is finite at the initial time but undefined at the corner later is not detected. See [What values do the corners of my domain take?](@ref) for the cases where corners stay at 0.

Periodic and interface boundary conditions are supported on nonuniform grids. Stencils that wrap across a periodic boundary or an interface between two domains are evaluated with the exact physical coordinates of the connected grid, so no accuracy is lost at the seam. The grids on either side of an interface do not need to match when a nonuniform grid vector is supplied for both connected variables. This applies to first-order (advection) derivatives only: systems with spatial derivative orders above 1 in variables connected by a mismatched-grid interface are rejected at discretization time, since higher-order stencils are not coordinate-aware at the interface.

Specified on pages 8-9 of [this document](https://repository.library.brown.edu/studio/item/bdr:297524/PDF/)

## HermiteScheme

```julia
HermiteScheme(; deriv_var = nothing)
```

Hermite finite differences ([Fornberg 2021](@ref hermite_references)): every spatial
derivative of a variable in a direction where it has a derivative partner is approximated
from its values and the values of its first derivative at the stencil points, which about
doubles the order on the same points; other derivatives use central differences.
`HermiteScheme()` adds the first derivatives as extra unknowns by transforming the PDE
system. It applies no upwinding, so it is meant for smooth solutions. See [Hermite finite
differences](@ref hermite_scheme) for usage, boundary conditions, examples and limitations.

## FunctionalScheme

`WENOScheme` is itself implemented as a `FunctionalScheme`, a general mechanism for supplying your own advection scheme as a set of Julia functions. See the [`FunctionalScheme`](@ref) API reference and [the developer notes](devnotes.md) for how schemes are wired into the discretization.
