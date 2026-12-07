@inline function clip_interior!!(lower, upper, s, b::PDEBase.AbstractBoundary)
    # This x2i is correct
    dim = x2i(s, depvar(b.u, s), b.x)
    @assert dim !== nothing "Internal Error: Variable $(b.x) not found in $(depvar(b.u, s)), when parsing boundary condition $(b)"
    if b isa InterfaceBoundary && isupper(b)
        return
    end
    lower[dim] = lower[dim] + !isupper(b)
    return upper[dim] = upper[dim] + isupper(b)
end

struct InteriorMap <: AbstractVarEqMapping
    var::Any
    pde::Any
    I::Any
    lower::Any
    upper::Any
    stencil_extents::Any
end

PDEBase.get_eqvar(im::InteriorMap, pde) = im.var[pde]
#to get an equal mapping, you want to associate every equation to a unique dependent variable that it's solving for
# this is tearing
# so there's u and v
# first equation has second derivative of u so we assign that one to u
# second equation, assume it has second derivative of both
# then we assign v to it because u is already assigned somewhere else.
# and use the interior based on the assignment

function derivative_chains!(chains, ex)
    iscall(ex) || return chains
    op = operation(ex)
    if op isa Differential
        vars = Any[]
        order = 0
        operand = ex
        while iscall(operand) && operation(operand) isa Differential
            d = operation(operand)
            push!(vars, d.x)
            order += d.order
            operand = arguments(operand)[1]
        end
        push!(chains, (; vars, order, operand))
        derivative_chains!(chains, operand)
    else
        for arg in arguments(ex)
            derivative_chains!(chains, arg)
        end
    end
    return chains
end

function contains_differential(ex)
    iscall(ex) || return false
    operation(ex) isa Differential && return true
    return any(contains_differential, arguments(ex))
end

function contains_depvar_op(ex, ops)
    iscall(ex) || return false
    any(isequal(operation(ex)), ops) && return true
    return any(arg -> contains_depvar_op(arg, ops), arguments(ex))
end

# Orders of the derivatives of the connected variables that the first-order upwind
# weights do not cover: order above one, nested such as `Dx(a(u) * Dx(u))`, and mixed.
function interface_non_advection_orders(pdes, b)
    ops = [operation(unwrap(b.u)), operation(unwrap(b.u2))]
    axes = [unwrap(b.x), unwrap(b.x2)]
    orders = Int[]
    for pde in pdes, ex in (pde.lhs, pde.rhs)
        for chain in derivative_chains!([], unwrap(ex))
            any(v -> any(isequal(v), axes), chain.vars) || continue
            contains_depvar_op(chain.operand, ops) || continue
            nested = contains_differential(chain.operand)
            if chain.order > 1 || nested || length(unique(chain.vars)) > 1
                push!(orders, nested ? chain.order + 1 : chain.order)
            end
        end
    end
    return sort!(unique!(orders))
end

# A scalar step that does not divide its interval makes the axis nonuniform, and the
# centered stencils cannot be built across an interface on it.
function scalar_step_ends_short(dx, xdomain)
    dx isa Number && !(dx isa Integer) || return false
    return last(xdomain[1]:dx:xdomain[2]) != xdomain[2]
end

function validate_scalar_step_cells(pdes, b, intervals, discretization)
    intervals === nothing && return
    short = filter(
        x -> scalar_step_ends_short(discretization.dxs[Num(x)], intervals[x]), unique([b.x, b.x2])
    )
    isempty(short) && return
    higher = interface_non_advection_orders(pdes, b)
    isempty(higher) && return
    axes_steps = join(("$x (step $(discretization.dxs[Num(x)]))" for x in short), ", ")
    throw(
        ArgumentError(
            "Interface $(b.eq) connects $(b.x) and $(b.x2), but the grid of $axes_steps " *
                "does not divide its interval, so it ends in a shorter cell and is " *
                "nonuniform. The derivatives of order $(higher) of the connected variables " *
                "need centered stencils that are not available across an interface on a " *
                "nonuniform grid. Use a step that divides the interval, or an integer point count."
        )
    )
end

# Only the first-order (advection) path is coordinate-aware across mismatched grids.
function validate_interface_orders(pdes, boundarymap, intervals, discretization)
    for b in filter_interfaces(flatten_vardict(boundarymap))
        validate_scalar_step_cells(pdes, b, intervals, discretization)
        mismatched_interface_dxs(b, intervals, discretization) || continue
        if interface_counts_differ_in_spacing(b, intervals, discretization)
            higher = interface_non_advection_orders(pdes, b)
            isempty(higher) || throw(
                ArgumentError(
                    interface_spacing_message(b, intervals, discretization) *
                        ", but the system contains derivatives of order $(higher) of the connected " *
                        "variables (orders above one, or mixed derivatives). Their stencils reuse " *
                        "one spacing across the interface and would be silently inaccurate. Use the " *
                        "same spacing on both sides; only first-order advection derivatives are " *
                        "supported across different spacings."
                )
            )
            continue
        end
        orders = union(d_orders(b.x, pdes), d_orders(b.x2, pdes))
        higher = filter(>(1), orders)
        if !isempty(higher)
            throw(
                ArgumentError(
                    "Interface $(b.eq) connects $(b.x) and $(b.x2) with mismatched nonuniform grids, " *
                        "but the system contains spatial derivative orders $(sort(higher)) in these variables. " *
                        "Only first-order (advection) derivatives are supported across mismatched grids: " *
                        "higher-order stencils are not coordinate-aware at the interface and would be " *
                        "silently inaccurate. Use identical step sizes for the connected variables, or " *
                        "post an issue on GitHub if you need this feature."
                )
            )
        end
    end
    return
end

function PDEBase.construct_var_equation_mapping(
        pdes::Vector{Equation}, boundarymap, s::DiscreteSpace{N, M},
        discretization::MOLDiscretization
    ) where {N, M}
    @assert length(pdes) == M "There must be the same number of equations and unknowns, got $(length(pdes)) equations and $(M) unknowns"
    validate_interface_orders(pdes, boundarymap, s.vars.intervals, discretization)
    m = buildmatrix(pdes, s)
    varmap = Dict(build_variable_mapping(m, s.ū, pdes))

    # Determine the interiors for each pde
    vlower = []
    vupper = []
    extents = []

    interior = map(pdes) do pde
        u = varmap[pde]
        boundaries = mapreduce(x -> boundarymap[operation(u)][x], vcat, s.x̄)
        n = ndims(u, s)
        lower = zeros(Int, n)
        upper = zeros(Int, n)
        # Determine thec number of points to remove from each end of the domain for each dimension
        for b in boundaries
            #@show b
            clip_interior!!(lower, upper, s, b, discretization)
        end
        push!(vlower, pde => lower)
        push!(vupper, pde => upper)
        #TODO: Allow asymmetry
        pdeorders = Dict(map(x -> x => d_orders(x, [pde]), s.x̄))

        # Add ghost points to pad stencil extents
        lowerextents,
            upperextents = calculate_stencil_extents(
            s, u, discretization, pdeorders, boundarymap
        )
        push!(extents, pde => (lowerextents, upperextents))
        lower = [max(e, l) for (e, l) in zip(lowerextents, lower)]
        upper = [max(e, u) for (e, u) in zip(upperextents, upper)]
        mindomsize = lower .+ upper .+ 1
        if any(tup -> mindomsize[tup[1]] > length(s, tup[2]), enumerate(ivs(u, s)))
            error("The domain is too small to support the requested discretization, got domain size of $(size(s)).")
        end
        validate_boundary_stencil_length(pde, u, s, pdeorders, boundarymap, discretization)
        # Don't update this x2i, it is correct.
        pde => generate_interior(lower, upper, u, s, discretization)
    end

    pdemap = [k.second => k.first for k in varmap]
    return InteriorMap(
        varmap, Dict(pdemap), Dict(interior), Dict(vlower), Dict(vupper), Dict(extents)
    )
end

validate_boundary_stencil_length(pde, u, s, pdeorders, boundarymap, discretization) = nothing

# An axis end that is not periodic or an interface is closed with one-sided stencils, which
# take derivative order + approx_order points along the axis.
function validate_boundary_stencil_length(
        pde, u, s, pdeorders, boundarymap, discretization::MOLFiniteDifference
    )
    p = discretization.approx_order
    for x in ivs(u, s)
        isempty(pdeorders[x]) && continue
        haslower, hasupper = haslowerupper(filter_interfaces(boundarymap[operation(u)][x]), x)
        haslower && hasupper && continue
        d = maximum(pdeorders[x])
        n = length(s, x)
        n >= d + p && continue
        throw(
            ArgumentError(
                "$pde has an order $d derivative in $x. At approx_order = $p its one-sided " *
                    "boundary stencil needs at least $(d + p) grid points in $x, but there are $n. " *
                    "Use a finer grid in $x or a lower approx_order."
            )
        )
    end
    return
end

function generate_interior(lower, upper, u, s, disc::MOLDiscretization)
    args = remove(arguments(u), s.time)

    ret = s.Igrid[u][
        [
            ((1 + lower[x2i(s, u, x)]):(length(s.grid[x]) - upper[x2i(s, u, x)]))
                for x in args
        ]...,
    ]
    return ret
end

function calculate_stencil_extents(s, u, discretization, orders, bcmap)
    aorder = discretization.approx_order
    advection_scheme = discretization.advection_scheme

    args = remove(arguments(u), s.time)
    lowerextents = zeros(Int, length(args))
    upperextents = zeros(Int, length(args))

    for (j, x) in enumerate(args)
        # Skip if periodic in x
        haslower, hasupper = haslowerupper(filter_interfaces(bcmap[operation(u)][x]), x)
        for dorder in filter(isodd, orders[x])
            ascheme = dorder == 1 ? advection_scheme : UpwindScheme()
            if !haslower
                lowerextents[j] = max(lowerextents[j], extent(ascheme, dorder, s.dxs[x]))
            end
            if !hasupper
                upperextents[j] = max(upperextents[j], extent(ascheme, dorder, s.dxs[x]))
            end
        end
    end
    return lowerextents, upperextents
end

function buildmatrix(pdes, s::DiscreteSpace{N, M}) where {N, M}
    m = zeros(Int, M, M)
    elegiblevars = [getvarmap(pde, s) for pde in pdes]
    u2i = Dict([u => k for (k, u) in enumerate(s.ū)])
    #@show elegiblevars, s.ū
    for (i, varmap) in enumerate(elegiblevars)
        for var in keys(varmap)
            m[i, u2i[var]] = varmap[var]
        end
    end
    return m
end

function build_variable_mapping(m, vars, pdes)
    notzero(x) = x > 0 ? 1 : 0
    varpdemap = []
    N = length(pdes)
    rows = sum(m, dims = 2)
    cols = sum(m, dims = 1)
    i = findfirst(isequal(0), rows)
    j = findfirst(isequal(0), cols)
    @assert i === nothing "Equation $(pdes[i[1]]) is not an equation for any of the dependent variables."
    @assert j === nothing "Variable $(vars[j[2]]) does not appear in any equation, therefore cannot be solved for"
    for k in 1:N
        # Check if any of the pdes only have one valid variable
        m_ones = notzero.(m)
        cols = sum(m_ones, dims = 1)
        j = findfirst(isequal(1), cols)
        if j !== nothing
            j = j[2]
            for i in 1:N
                if m[i, j] > 0
                    push!(varpdemap, pdes[i] => vars[j])
                    m[i, :] .= 0
                    m[:, j] .= 0
                    break
                end
            end
            continue
        end
        # Check if any of the variables only have one valid pde
        rows = sum(m_ones, dims = 2)
        i = findfirst(isequal(1), rows)
        if i !== nothing
            i = i[1]
            for j in 1:N
                if m[i, j] > 0
                    push!(varpdemap, pdes[i] => vars[j])
                    m[i, :] .= 0
                    m[:, j] .= 0
                    break
                end
            end
            continue
        end
        # Check if any of the variables have more than one valid pde, and pick one
        I = findmax(m)[2]
        i = I[1]
        j = I[2]
        push!(varpdemap, pdes[i] => vars[j])
        m[i, :] .= 0
        m[:, j] .= 0
    end
    @assert length(varpdemap) == N "Could not map all PDEs to variables to solve for, the system is unbalanced."
    return varpdemap
end

@inline function split(children)
    count = [child[1] for child in children]
    # if there are more than one depvars at that order, include all of them
    is = findall(a -> a == maximum(count), count)
    vars = unique(reduce(vcat, [child[2] for child in children[is]]))
    return (sum(count), vars)
end
"""
Creates a ranking of the variables in the term, based on their derivative order.
The heuristic that should work is, if there's a time derivative then use that variable, otherwise use the highest derivative for that variable. If there are two with the highest derivative, pick first from the list that hasn't been chosen for another equation
"""
function get_ranking!(varmap, term, x, s)
    if !iscall(term)
        return (0, [])
    end
    S = Symbolics
    SU = SymbolicUtils
    #@show term
    if findfirst(isequal(term), s.ū) !== nothing
        if varmap[term] < 1
            varmap[term] = 1
        end
        return (1, [term])
    else
        op = SU.operation(term)
        children = map(arg -> get_ranking!(varmap, arg, x, s), SU.arguments(term))
        count, vars = split(children)
        if op isa Differential && isequal(op.x, x)
            for var in vars
                if varmap[var] < count + op.order
                    varmap[var] = count + op.order
                end
            end
            return (op.order + count, vars)
        end
        return (count, vars)
    end
end

function getvarmap(pde, s)
    ct = 0
    ut = []
    # Create ranking for each variable
    varmap = Dict([u => 0 for u in s.ū])
    if s.time !== nothing
        l = get_ranking!(varmap, pde.lhs, s.time, s)
        r = get_ranking!(varmap, pde.rhs, s.time, s)
        for u in s.ū
            if varmap[u] > 1
                varmap[u] += div(typemax(Int), 2) #Massively weight derivatives in time
            end
        end
    end
    for x in s.x̄
        l = get_ranking!(varmap, pde.lhs, x, s)
        r = get_ranking!(varmap, pde.rhs, x, s)
    end
    return varmap
end
