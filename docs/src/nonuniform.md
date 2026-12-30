# Non-Uniform Rectilinear Grids

For more information on how to use a non-uniform rectilinear grid, see the docs for [MOLFiniteDifference](@ref molfd). For a complete worked example that uses a non-uniform grid to resolve a steep moving front with the WENO advection scheme, see the [WENO tutorial](@ref weno_tutorial).

Any strictly increasing `AbstractVector` of grid points spanning the domain can be used as a grid (except a `StepRangeLen`, which denotes a uniform grid). A common choice for problems with localized features is a stretched grid that clusters points where resolution is needed, such as a `sinh`-stretched grid or one generated from a user-chosen resolution density; the tutorial linked above demonstrates both constructions.

MethodOfLines exports the function `chebyspace`, which can be used to conveniently construct a [Chebyshev grid](https://en.wikipedia.org/wiki/Chebyshev_nodes), which may prove more accurate in certain cases, especially with higher approximation order (benchmarking to come, watch this space). It takes the arguments `chebyspace(N, dom)` where `N` is the number of points, and `dom` is the domain set for the variable you want to discretize in this way.

```@example cheby
using OrdinaryDiffEq, ModelingToolkit, MethodOfLines, DomainSets

# Parameters, variables, and derivatives
@parameters t x
@variables u(..)
Dt = Differential(t)
Dxx = Differential(x)^2

# 1D PDE and boundary conditions
eq = Dt(u(t, x)) ~ Dxx(u(t, x))
bcs = [u(0, x) ~ cos(x),
    u(t, 0) ~ exp(-t),
    u(t, 1) ~ exp(-t) * cos(1)]

# Space and time domains
domains = [t ∈ Interval(0.0, 1.0),
    x ∈ Interval(0.0, 1.0)]

# PDE system
@named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

# Method of lines discretization
discx = chebyspace(100, domains[2]) # 100 point Chebyshev space, pair `x => points`
discretization = MOLFiniteDifference([discx], t)

prob = discretize(pdesys, discretization)
```

## Nonlinear Laplacians

A nonlinear Laplacian `Dx(c * Dx(u))` is built from fluxes at the midpoints between nodes, then an outer difference of those fluxes. On a uniform grid the midpoint between the two neighboring faces is the node, so the usual two-point difference is second order there. On a non-uniform grid that midpoint sits at `x_i + (h_right - h_left) / 4`. When neighboring spacings differ by `O(h)`, the offset is `O(h)` and the two-point difference is only first order at the node.

Uniform vector grids use the order-aware half-offset stencils, including when each floating-point coordinate differs from the corresponding point on the endpoint range by at most one representable step.

On unequally spaced vector grids, the nonlinear Laplacian uses a compatible midpoint gradient and node divergence. Where the grid admits the local flux correction, the gradient is exact for quadratic states and the divergence is exact for quadratic face fluxes, including at the one-sided closures. The full operator can still be first order on abruptly varying grids because it differentiates the gradient's truncation error. If the correction cannot give an invertible flux map with positive face weights, the method uses secants and the two-face divergence. The accuracy of this nonuniform flux operator is limited independently of `approx_order`.

For this nonuniform pair, the node weights are the distances between adjacent face midpoints. The weighted residuals telescope to the difference of the numerical boundary fluxes, which include the flux correction when active. For homogeneous Dirichlet boundaries, the divergence is the negative weighted transpose of the gradient. Positive diffusivity at the faces therefore gives a dissipative semidiscrete operator.
