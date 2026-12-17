# Method of lines discretization scheme

function has_differentiated_upper_integral(ex, indvars)
    ex = safe_unwrap(ex)
    iscall(ex) || return false
    if is_spatial_differential(operation(ex), indvars)
        return has_integral(safe_unwrap(only(arguments(ex))), is_upper_running_integral)
    end
    return any(arg -> has_differentiated_upper_integral(arg, indvars), arguments(ex))
end

function PDEBase.interface_errors(
        pdesys::PDESystem, v::PDEBase.VariableMap, discretization::MOLFiniteDifference
    )
    depvars = v.ū
    indvars = v.x̄
    for x in indvars
        @assert haskey(discretization.dxs, Num(x)) || haskey(discretization.dxs, x) "Variable $x has no step size"
    end
    if !any(s -> discretization.advection_scheme isa s, [UpwindScheme, FunctionalScheme, HermiteScheme])
        throw(ArgumentError("Only `UpwindScheme()`, `FunctionalScheme()`, and `HermiteScheme()` are supported advection schemes. Got $(typeof(discretization.advection_scheme))."))
    end
    discretization.advection_scheme isa HermiteScheme && _hermite_interface_errors(v, discretization)
    return
end

function _hermite_interface_errors(v, discretization)
    scheme = discretization.advection_scheme
    scheme.automatic || _hermite_mapping_errors(scheme.deriv_var, v)
    g = discretization.grid_align
    g isa CenterAlignedGrid || throw(
        ArgumentError("HermiteScheme needs a center-aligned grid; got grid_align = $(nameof(typeof(g)))().")
    )
    return
end

function _hermite_mapping_errors(deriv_var, v)
    spatial(op) = filter(a -> !isequal(a, v.time), v.args[op])
    seen, covered = Any[], Any[]
    for (key, partner) in deriv_var
        u = key isa Tuple ? first(key) : key
        bad(msg) = throw(ArgumentError("HermiteScheme mapping $key => $partner: $msg"))
        i = findfirst(op -> _same_hermite_variable(op, u), v.depvar_ops)
        k = findfirst(op -> _same_hermite_variable(op, partner), v.depvar_ops)
        (i === nothing || k === nothing) &&
            bad("both must be dependent variables of the PDE system.")
        uop, pop = v.depvar_ops[i], v.depvar_ops[k]
        key isa Tuple && !(length(key) == 2 && any(isequal(key[2]), spatial(uop))) &&
            bad("a directional key must be (u, x) with x a spatial variable of u.")
        isequal(spatial(uop), spatial(pop)) ||
            bad("the partner must have the spatial variables of $u, in the same order.")
        isequal(uop, pop) && bad("the partner must be a different variable from $u.")
        for x in (key isa Tuple ? [key[2]] : spatial(uop))
            any(isequal((uop, x)), covered) &&
                bad("the derivative of $u in $x has more than one partner.")
            push!(covered, (uop, x))
        end
        any(isequal(pop), seen) && bad("$partner is the partner of more than one derivative.")
        push!(seen, pop)
    end
    has_upper_integral(eq) = has_integral(eq, is_upper_running_integral)
    has_upper_integral_condition(bc) = bc isa Pair ?
        any(has_upper_integral ∘ safe_unwrap, bc) : has_upper_integral(bc)
    if any(has_upper_integral_condition, get_bcs(pdesys))
        throw(ArgumentError("Upper-bound running integrals are not supported in boundary conditions."))
    end
    if any(expr -> has_upper_integral(safe_unwrap(expr)), values(pdesys.initial_conditions))
        throw(ArgumentError("Upper-bound running integrals are not supported in initial conditions."))
    end
    eqs = get_eqs(pdesys)
    if any(has_upper_integral, eqs)
        if discretization.grid_align isa StaggeredGrid
            throw(ArgumentError("Upper-bound running integrals are not supported on StaggeredGrid."))
        end
        if !(discretization.grid_align isa Union{CenterAlignedGrid, EdgeAlignedGrid})
            throw(ArgumentError("Upper-bound running integrals require a center- or edge-aligned grid."))
        end
        if v.time === nothing || length(indvars) != 1
            throw(ArgumentError("Upper-bound running integrals require a one-dimensional time-dependent PDE."))
        end
        ordered_ivs = safe_unwrap.(get_ivs(pdesys))
        for eq in eqs
            terms = upper_integral_terms(eq, term -> is_upper_running_integral(operation(term)))
            isempty(terms) && continue
            for term in terms
                issue = upper_integral_error(term, v, ordered_ivs)
                issue === nothing || throw(ArgumentError(issue))
            end
            if any(ex -> has_differentiated_upper_integral(ex, indvars), (eq.lhs, eq.rhs))
                throw(ArgumentError("Spatial derivatives of expressions containing an upper-bound running integral are not supported. Define the integral in a separate equation for an auxiliary field and differentiate that field."))
            end
            for ref in get_depvars(eq.lhs, v.depvar_ops) ∪ get_depvars(eq.rhs, v.depvar_ops)
                all(arg -> any(isequal(safe_unwrap(arg)), ordered_ivs), arguments(ref)) && continue
                throw(ArgumentError("Upper-bound running integrals do not support initial-time or fixed-coordinate dependent variable references in the same equation."))
            end
        end
    end
    return
end

# Single predicate shared by check_boundarymap and validate_interface_orders.
function mismatched_interface_dxs(b, discretization::MOLFiniteDifference)
    return discretization.dxs[Num(b.x)] != discretization.dxs[Num(b.x2)]
end

function _interface_physical_coords(b, grid1, grid2)
    if isupper(b)
        return grid1[end], grid2[1]
    else
        return grid1[1], grid2[end]
    end
end

function _interface_coords_aligned(coord1, coord2, grid1, grid2)
    scale = max(abs(grid1[end] - grid1[1]), abs(grid2[end] - grid2[1]))
    return isapprox(coord1, coord2; atol = sqrt(eps(float(one(scale)))) * scale)
end

function PDEBase.check_boundarymap(
        boundarymap, v::PDEBase.VariableMap, discretization::MOLFiniteDifference
    )
    return _check_interface_boundarymap(boundarymap, discretization)
end

# Kept for backwards compatibility with direct 2-arg calls; the PDEBase
# discretization pipeline invokes the 3-arg hook above.
function PDEBase.check_boundarymap(boundarymap, discretization::MOLFiniteDifference)
    return _check_interface_boundarymap(boundarymap, discretization)
end

function _check_interface_boundarymap(boundarymap, discretization::MOLFiniteDifference)
    bs = filter_interfaces(flatten_vardict(boundarymap))
    ascheme = discretization.advection_scheme
    for b in bs
        dx1 = discretization.dxs[Num(b.x)]
        dx2 = discretization.dxs[Num(b.x2)]
        # Order > 1 upwind stencils are wider than the dynamic interface path
        # supports. This must be checked before the mismatch gate below, which
        # would skip same-variable periodic wraps (b.x == b.x2) entirely.
        if ascheme isa UpwindScheme && ascheme.order > 1 &&
                (dx1 isa AbstractVector || dx2 isa AbstractVector)
            throw(ArgumentError("UpwindScheme(order=$(ascheme.order)) is not yet supported with interface or periodic boundary conditions on nonuniform grids, please use the default first order `UpwindScheme()`."))
        end
        mismatched_interface_dxs(b, discretization) || continue
        if dx1 isa AbstractVector && dx2 isa AbstractVector
            # NU FunctionalScheme uses exact interface coordinates (bcoord) for advection;
            # dx match waived. Non-advection orders are rejected by validate_interface_orders.
            if ascheme isa FunctionalScheme && ascheme.is_nonuniform
                continue
            end
            # Same-variable periodic wrap: there is no cross-domain interface
            # coordinate to align, so skip the alignment check.
            isequal(b.x, b.x2) && continue
            # UpwindScheme supports nonuniform grids across the interface as long as the
            # physical coordinates align at the interface boundary.
            coord1, coord2 = _interface_physical_coords(b, dx1, dx2)
            if !_interface_coords_aligned(coord1, coord2, dx1, dx2)
                throw(
                    ArgumentError(
                        "The physical coordinates at the interface between $(b.x) and $(b.x2) must match for nonuniform grids, got $coord1 and $coord2 at the interface. Please ensure the grids align at the interface boundary. Note that cross-domain periodic (ring) topologies are not supported on nonuniform grids."
                    )
                )
            end
        elseif dx1 isa AbstractVector || dx2 isa AbstractVector
            throw(ArgumentError("The interface between $(b.x) and $(b.x2) mixes a scalar step size with a nonuniform grid vector, please supply the same kind of grid on both sides."))
        else
            throw(ArgumentError("The step size of the connected variables $(b.x) and $(b.x2) must be the same."))
        end
    end
    return
end

function fresh_scheme(d::MOLFiniteDifference{G}) where {G}
    scheme = d.advection_scheme
    (scheme isa HermiteScheme && scheme.automatic) || return d
    return MOLFiniteDifference{G}(
        d.dxs, d.time, d.approx_order, HermiteScheme(), d.grid_align, d.should_transform,
        d.useIR, d.callbacks, d.kwargs, d.ports
    )
end
fresh_scheme(d) = d

"""
    get_discrete(pdesys, discretization)

Return a map from symbolic variables to the grids and discrete variables generated by `discretization`.
"""
function get_discrete(pdesys, discretization)
    discretization = fresh_scheme(discretization)
    t = get_time(discretization)
    PDEBase.cardinalize_eqs!(pdesys)

    ############################
    # System Parsing and Transformation
    ############################
    # Parse the variables in to the right form and store useful information about the system
    v = VariableMap(pdesys, discretization)
    # Check for basic interface errors
    PDEBase.interface_errors(pdesys, v, discretization)
    # Extract tspan
    tspan = t !== nothing ? v.intervals[t] : nothing
    # Find the derivative orders in the bcs
    bcorders = Dict(map(x -> x => d_orders(x, get_bcs(pdesys)), all_ivs(v)))
    # Create a map of each variable to their boundary conditions including initial conditions
    boundarymap = PDEBase.parse_bcs(get_bcs(pdesys), v, bcorders)
    # Check that the boundary map is valid
    PDEBase.check_boundarymap(boundarymap, v, discretization)

    # Transform system so that it is compatible with the discretization
    if should_transform(pdesys, discretization, boundarymap)
        pdesys = PDEBase.transform_pde_system!(v, boundarymap, pdesys, discretization)
    end

    pdeeqs = get_eqs(pdesys)
    bcs = get_bcs(pdesys)

    ############################
    # Discretization of system
    ############################
    disc_state = PDEBase.construct_disc_state(discretization)

    # Create discretized space and variables, this is called `s` throughout
    s = PDEBase.construct_discrete_space(v, discretization)

    return Dict(
        vcat(
            [Num(x) => s.grid[x] for x in s.x̄], [Num(u) => s.discvars[u] for u in s.ū]
        )
    )
end

# PDEBase rebuilds the PDESystem without its `systems` before any discretizer hook runs,
# so the PointPorts travel on the discretization instead.
function SciMLBase.symbolic_discretize(
        pdesys::PDESystem, discretization::MOLDiscretization; checks = true
    )
    discretization = fresh_scheme(discretization)
    generic(disc, checks) = invoke(
        SciMLBase.symbolic_discretize,
        Tuple{PDESystem, AbstractEquationSystemDiscretization},
        pdesys, disc; checks
    )
    ports = point_port_systems(pdesys)
    isempty(ports) && return generic(discretization, checks)
    discretization isa MOLFiniteDifference ||
        throw(ArgumentError("PointPorts are only supported with MOLFiniteDifference."))
    sys, tspan = generic(with_ports(discretization, ports), false)
    return attach_point_ports(sys, ports; checks), tspan
end

"""
    ODEFunctionExpr(pdesys, discretization)

Generate an expression for the ODE function produced by method-of-lines discretization.
"""
function ODEFunctionExpr(
        pdesys::PDESystem, discretization::MethodOfLines.MOLDiscretization
    )
    reject_point_ports(pdesys, "ODEFunctionExpr")
    sys, tspan = SciMLBase.symbolic_discretize(pdesys, discretization)
    return try
        if tspan === nothing
            @assert true "Codegen for NonlinearSystems is not yet implemented."
        else
            simpsys = mtkcompile(sys)
            return ODEFunction(simpsys; expression = Val{true})
        end
    catch e
        println("The system of equations is:")
        println(get_eqs(sys))
        println()
        println("Discretization failed, please post an issue on https://github.com/SciML/MethodOfLines.jl with the failing code and system at low point count.")
        println()
        rethrow(e)
    end
end

function SciMLBase.ODEFunction(
        pdesys::PDESystem, discretization::MethodOfLines.MOLDiscretization;
        analytic = nothing, kwargs...
    )
    reject_point_ports(pdesys, "ODEFunction")
    sys, tspan = SciMLBase.symbolic_discretize(pdesys, discretization)
    return try
        if tspan === nothing
            @assert true "Codegen for NonlinearSystems is not yet implemented."
        else
            simpsys = mtkcompile(sys)
            f_analytic = nothing
            if analytic !== nothing
                analytic = analytic isa Dict ? analytic : Dict(analytic)
                s = getmetadata(sys, ModelingToolkit.ProblemTypeCtx, nothing).discretespace
                us = get_unknowns(simpsys)
                gridlocs = get_gridloc.(us, (s,))
                f_analytic = generate_function_from_gridlocs(analytic, gridlocs, s)
            end
            return ODEFunction(
                simpsys; analytic = f_analytic, eval_module = @__MODULE__,
                discretization.kwargs..., kwargs...
            )
        end
    catch e
        println("The system of equations is:")
        println(get_eqs(sys))
        println()
        println("Discretization failed, please post an issue on https://github.com/SciML/MethodOfLines.jl with the failing code and system at low point count.")
        println()
        rethrow(e)
    end
end

"""
    generate_code(pdesys, discretization[, filename])

Write generated discretized ODE function code for `pdesys` to `filename`.
"""
function generate_code(
        pdesys::PDESystem, discretization::MethodOfLines.MOLDiscretization,
        filename = "generated_code_of_pdesys.jl"
    )
    code = ODEFunctionExpr(pdesys, discretization)
    rm(filename; force = true)
    return open(filename, "a") do io
        println(io, code)
    end
end

"""
    discretize(pdesys, discretization;
               analytic = nothing, checks = true, fallback = true, kwargs...)

Discretize `pdesys` and return a problem ready to `solve`.

For a time-dependent system this builds a `DAEProblem`. MethodOfLines emits residuals of
the form `D(u) - f ~ 0`, which are already implicit-DAE form, so no `mtkcompile` is
needed and the array (slice-form) equations survive at the `System` level. Residual
code generation expands one entry per unknown, so `discretize` time and the
first-call compile of `prob.f` grow with resolution (see MethodOfLines.jl#691;
ModelingToolkit.jl#5139). Calling `solve(prob)` selects the default DAE algorithm.

A few systems cannot be posed as a first-order DAE — those second order in time, and
those whose initialization equations `BrownFullBasicInit` would not honour. Those fall
back to `mtkcompile` plus an `ODEProblem`, which scalarizes the array equations at the
`System` level. Pass `fallback = false` to make that an error instead.

On the DAE path, pass `build_initializeprob = true` here or on the discretization to recompute parameter-dependent initial conditions when the remade problem is initialized. If `fully_determined = true` rejects an overdetermined initialization system, `discretize` can fall back to an `ODEProblem`. Pass `fallback = false` to surface the error.

Supplying `analytic` selects the compiled `ODEProblem` path because analytic solutions
are attached through the compiled `ODEFunction`.

Time-independent systems have no derivative to keep implicit and discretize to a
`NonlinearProblem` as before.

Explicit Runge–Kutta methods such as `Tsit5()` solve `ODEProblem`s, not the `DAEProblem`
returned by this method. To use one, start from `symbolic_discretize` and compile the
discretized system:

```julia
sys, tspan = symbolic_discretize(pdesys, discretization)
prob = ODEProblem(mtkcompile(sys), nothing, tspan)
sol = solve(prob, Tsit5())
```
"""
function SciMLBase.discretize(
        pdesys::PDESystem, discretization::MOLDiscretization;
        analytic = nothing, checks = true, fallback = true, kwargs...
    )
    reject_point_ports(pdesys, "discretize")
    sys, tspan = SciMLBase.symbolic_discretize(pdesys, discretization; checks = checks)
    if tspan === nothing
        return _stationary_problem(sys, discretization; kwargs...)
    end
    ode_path = analytic !== nothing
    if !ode_path
        try
            return _dae_problem(sys, tspan, discretization; kwargs...)
        catch e
            e isa InterruptException && rethrow(e)
            fallback || rethrow(e)
            @debug "Falling back to `mtkcompile` and an `ODEProblem`: $(sprint(showerror, e))"
        end
    end
    return _ode_problem(sys, tspan, pdesys, discretization; analytic, kwargs...)
end

function _stationary_problem(sys, discretization::MOLDiscretization; kwargs...)
    simpsys = mtkcompile(sys)
    PDEBase.add_metadata!(getmetadata(sys, ModelingToolkit.ProblemTypeCtx, nothing), sys)
    u0_guess = Dict(u => 1.0 for u in get_unknowns(simpsys))
    return NonlinearProblem(
        simpsys, u0_guess; discretization.kwargs..., kwargs...
    )
end

function _ode_problem(
        sys, tspan, pdesys, discretization::MOLDiscretization; analytic = nothing,
        kwargs...
    )
    simpsys = mtkcompile(sys)
    PDEBase.add_metadata!(
        getmetadata(simpsys, ModelingToolkit.ProblemTypeCtx, nothing), sys
    )
    prob = ODEProblem(simpsys, nothing, tspan; discretization.kwargs..., kwargs...)
    analytic === nothing && return prob
    f = ODEFunction(
        pdesys, discretization; analytic = analytic, discretization.kwargs..., kwargs...
    )
    return ODEProblem(
        f, prob.u0, prob.tspan, prob.p; discretization.kwargs..., kwargs...
    )
end
