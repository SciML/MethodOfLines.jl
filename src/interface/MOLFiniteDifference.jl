"""
    MOLFiniteDifference(dxs, time=nothing;
                        approx_order = 2, advection_scheme = UpwindScheme(),
                        grid_align = CenterAlignedGrid(), kwargs...)

A discretization algorithm.

# Arguments

- `dxs`: A vector of pairs of parameters to the grid step in this dimension, i.e.
  `[x => 0.2, y => 0.1]`. For a non-uniform rectilinear grid, replace any or all of the
  step sizes with the grid to use with that variable. It must be an `AbstractVector`,
  but not a `StepRangeLen`.
- `time`: The continuous variable, usually time. If `time = nothing`, discretization
  yields a `NonlinearProblem`. Defaults to `nothing`.

# Keywords

- `approx_order`: The order of the derivative approximation.
- `advection_scheme`: The scheme used to discretize first-order spatial derivatives
  and associated coefficients. Defaults to `UpwindScheme()`. `WENOScheme()` is more
  stable and accurate at the cost of complexity.
- `grid_align`: The grid alignment value. Use [`center_align`](@ref),
  [`edge_align`](@ref), or `StaggeredGrid()` as appropriate for the discretization.
- `edge_aligned_var`: Required with `StaggeredGrid()`. The dependent variable, or a
  collection of dependent variables, that is edge aligned. Every other dependent
  variable is center aligned. An entry `u => x` or `u => (x, y)` edge aligns `u` in
  those directions only, as a Yee grid needs (`Ex(t, x, y) => x`).
- `kwargs`: Additional keyword arguments passed to the generated problem.

# Fields

- `dxs`: A dictionary mapping each discretized independent variable to an integer
  grid size, a spacing, or an explicit grid.
- `time`: The independent variable left undiscretized, or `nothing` for a fully
  discretized system.
- `approx_order`: The requested finite-difference approximation order.
- `advection_scheme`: The scheme used for first-order spatial derivatives.
- `grid_align`: The grid alignment marker.
- `should_transform`: Whether supported symbolic transformations are applied before
  discretization.
- `useIR`: Whether ModelingToolkit's intermediate representation is used.
- `callbacks`: Symbolic discretization callbacks.
- `kwargs`: Additional keyword arguments forwarded to the generated problem.

# Example

```julia
using ModelingToolkit
using MethodOfLines

@parameters t x
discretization = MOLFiniteDifference([x => 0.1], t)
```

"""
struct MOLFiniteDifference{G} <: PDEBase.AbstractBoxDiscretization
    dxs::Any
    time::Any
    approx_order::Int
    advection_scheme::Any
    grid_align::G
    should_transform::Bool
    useIR::Bool
    callbacks::Any
    kwargs::Any
    ports::Vector{Any}
end

# Constructors. If no order is specified, both upwind and centered differences will be 2nd order
function MOLFiniteDifference(
        dxs, time = nothing; approx_order = 2,
        advection_scheme = UpwindScheme(), grid_align = CenterAlignedGrid(),
        upwind_order = nothing, should_transform = true,
        useIR = true, callbacks = [], kwargs...
    )
    if upwind_order !== nothing
        @warn "`upwind_order` no longer does anything, and will be removed in a future release. See the docs for the current interface."
    end
    if approx_order % 2 != 0
        @warn "Discretization approx_order must be even, rounding up to $(approx_order + 1)"
    end
    @assert approx_order >= 1 "approx_order must be at least 1"

    @assert (time isa Num) | (time isa Nothing) "time must be a Num, or Nothing - got $(typeof(time)). See docs for MOLFiniteDifference."

    if (
            grid_align == StaggeredGrid() &&
                !(:edge_aligned_var in keys(kwargs))
        )
        @warn "when using StaggeredGrid(), you must set 'edge_aligned_var' keyword arg"
    end

    dxs = dxs isa Dict ? dxs : Dict(dxs)

    return MOLFiniteDifference{typeof(grid_align)}(
        dxs, time, approx_order, advection_scheme, grid_align, should_transform,
        useIR, callbacks, kwargs, Any[]
    )
end

# The PointPorts of the system being discretized, set by `symbolic_discretize`.
with_ports(d::MOLFiniteDifference{G}, ports) where {G} = MOLFiniteDifference{G}(
    d.dxs, d.time, d.approx_order, d.advection_scheme, d.grid_align, d.should_transform,
    d.useIR, d.callbacks, d.kwargs, collect(Any, ports)
)

PDEBase.get_time(disc::MOLFiniteDifference) = disc.time

function supported_conditions(disc::MOLFiniteDifference)
    hermite = disc.advection_scheme isa HermiteScheme
    return PDEBase.SupportedConditions(;
        geometries = (:interval, :box), dirichlet = true, neumann = true, robin = true,
        periodic = true, interface = !hermite, time_dependent = true,
        notes = hermite ?
            "Conditions must be supplied at the edge of the domain. Rectangle domains are lowered to box conditions by `PDEBase.to_box_bcs`. `HermiteScheme` needs a center-aligned grid, and `HermiteScheme()` a time-dependent system. Interface conditions connecting different variables are not supported. Periodic conditions require a scalar grid specification (a step size or a point count) in that direction: node vectors are rejected, even equally spaced ones." :
            "Conditions must be supplied at the edge of the domain. Rectangle domains are lowered to box conditions by `PDEBase.to_box_bcs`. Interface conditions connect variables on adjacent intervals, with the interface axis in the same argument position of both variables, and disable system transformation. Both sides of an interface must use the same grid representation: use matching scalar grid specifications (equal step sizes that evenly divide each interval, or equal integer point counts on intervals of equal length so that the resulting steps match), or supply explicit node vectors on both sides. Unequal explicit node vectors are supported for first-order advection: use first-order upwinding with `UpwindScheme()` and matching physical interface coordinates, or `WENOScheme()`. Node vectors are compared by their node values, not their spacing, so equally spaced vectors on adjacent intervals are unequal. Higher spatial derivative orders are not supported on unequal grids. Periodic conditions on explicit grids (node vectors or ranges, even equally spaced ones) support first-order advection only, with first-order upwinding or `WENOScheme()` (at least seven nodes including both endpoints at the default approximation order; higher orders can increase the requirement)."
    )
end
